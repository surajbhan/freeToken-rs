//! Continuous-batching scheduler: one worker thread owns the engine. Each
//! step it packs every decoding sequence (1 token each) plus prompt chunks
//! of newly admitted sequences (up to the engine's chunk budget) into a
//! single engine step, so weights stream once per step for everyone.

use crate::chat::Codec;
use crate::engine::{Engine, Sampler, SamplingParams, SeqWork};
use ft_llm::bpe::StreamDecoder;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{mpsc, Arc};
use std::time::Instant;
use tokio::sync::mpsc::UnboundedSender;

pub enum Event {
    Text(String),
    Done { reason: &'static str, prompt_tokens: usize, completion_tokens: usize },
    Error(String),
}

pub struct Job {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    pub tx: UnboundedSender<Event>,
}

#[derive(Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub gen_tokens: AtomicU64,
    pub active: AtomicU64,
    pub queued: AtomicU64,
    pub steps: AtomicU64,
    pub step_us: AtomicU64,
    pub prefill_tokens_step_us: AtomicU64,
    pub errors: AtomicU64,
}

impl Metrics {
    pub fn prometheus(&self, model: &str) -> String {
        let g = |a: &AtomicU64| a.load(Relaxed);
        format!(
            "# TYPE ft_requests_total counter\nft_requests_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_prompt_tokens_total counter\nft_prompt_tokens_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_generation_tokens_total counter\nft_generation_tokens_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_active_sequences gauge\nft_active_sequences{{model=\"{model}\"}} {}\n\
             # TYPE ft_queued_requests gauge\nft_queued_requests{{model=\"{model}\"}} {}\n\
             # TYPE ft_engine_steps_total counter\nft_engine_steps_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_engine_step_seconds_total counter\nft_engine_step_seconds_total{{model=\"{model}\"}} {:.6}\n\
             # TYPE ft_errors_total counter\nft_errors_total{{model=\"{model}\"}} {}\n",
            g(&self.requests),
            g(&self.prompt_tokens),
            g(&self.gen_tokens),
            g(&self.active),
            g(&self.queued),
            g(&self.steps),
            g(&self.step_us) as f64 / 1e6,
            g(&self.errors),
        )
    }
}

struct Seq {
    slot: usize,
    prompt: Vec<u32>,
    cursor: usize,
    next: u32,
    sampler: Sampler,
    generated: usize,
    max_new: usize,
    dec: StreamDecoder,
    text: String,
    sent: usize,
    stop: Vec<String>,
    holdback: usize,
    tx: UnboundedSender<Event>,
}

impl Seq {
    fn decoding(&self) -> bool {
        self.cursor >= self.prompt.len()
    }
    /// send text that can no longer be part of a stop sequence
    fn flush(&mut self, all: bool) -> bool {
        let mut end = if all { self.text.len() } else { self.text.len().saturating_sub(self.holdback) };
        while end > self.sent && !self.text.is_char_boundary(end) {
            end -= 1;
        }
        if end > self.sent {
            let s = self.text[self.sent..end].to_string();
            self.sent = end;
            return self.tx.send(Event::Text(s)).is_ok();
        }
        true
    }
}

pub fn run(mut engine: Box<dyn Engine>, codec: Arc<dyn Codec>, rx: mpsc::Receiver<Job>, metrics: Arc<Metrics>) {
    let max_batch = engine.max_batch();
    let max_seq = engine.max_seq();
    let mut free: Vec<usize> = (0..max_batch).rev().collect();
    let mut seqs: Vec<Seq> = Vec::new();
    loop {
        // admit
        loop {
            let job = if seqs.is_empty() {
                match rx.recv() {
                    Ok(j) => j,
                    Err(_) => return,
                }
            } else if free.is_empty() {
                break;
            } else {
                match rx.try_recv() {
                    Ok(j) => j,
                    Err(_) => break,
                }
            };
            metrics.queued.fetch_sub(1, Relaxed);
            if job.prompt.is_empty() || job.prompt.len() + 1 >= max_seq {
                let _ = job.tx.send(Event::Error(format!(
                    "prompt length {} exceeds context window {}",
                    job.prompt.len(),
                    max_seq
                )));
                continue;
            }
            let slot = free.pop().unwrap();
            engine.reset_slot(slot);
            metrics.prompt_tokens.fetch_add(job.prompt.len() as u64, Relaxed);
            let holdback = job.stop.iter().map(|s| s.len()).max().unwrap_or(1).saturating_sub(1);
            let max_new = job.max_new.min(max_seq - job.prompt.len() - 1);
            seqs.push(Seq {
                slot,
                prompt: job.prompt,
                cursor: 0,
                next: 0,
                sampler: Sampler::new(job.sampling),
                generated: 0,
                max_new,
                dec: StreamDecoder::default(),
                text: String::new(),
                sent: 0,
                stop: job.stop,
                holdback,
                tx: job.tx,
            });
        }
        metrics.active.store(seqs.len() as u64, Relaxed);

        // build the step
        let mut budget = engine.max_chunk().max(1);
        let mut owners = Vec::new();
        let mut work: Vec<SeqWork> = Vec::new();
        for (i, s) in seqs.iter_mut().enumerate() {
            let Seq { slot, prompt, cursor, next, sampler, .. } = s;
            if *cursor >= prompt.len() {
                work.push(SeqWork { slot: *slot, tokens: std::slice::from_ref(next), sample: Some(sampler) });
                owners.push((i, 0));
            } else if budget > 0 {
                let n = (prompt.len() - *cursor).min(budget);
                budget -= n;
                let done = *cursor + n == prompt.len();
                work.push(SeqWork {
                    slot: *slot,
                    tokens: &prompt[*cursor..*cursor + n],
                    sample: if done { Some(sampler) } else { None },
                });
                owners.push((i, n));
            }
        }
        if work.is_empty() {
            continue;
        }
        let t0 = Instant::now();
        let res = engine.step(&mut work);
        drop(work);
        metrics.steps.fetch_add(1, Relaxed);
        metrics.step_us.fetch_add(t0.elapsed().as_micros() as u64, Relaxed);
        let toks = match res {
            Ok(t) => t,
            Err(e) => {
                eprintln!("engine step failed: {e:#}");
                metrics.errors.fetch_add(1, Relaxed);
                for s in seqs.drain(..) {
                    let _ = s.tx.send(Event::Error(format!("engine error: {e}")));
                    free.push(s.slot);
                }
                continue;
            }
        };

        // apply results
        let mut finished: Vec<(usize, &'static str)> = Vec::new();
        for ((i, adv), tok) in owners.into_iter().zip(toks) {
            let s = &mut seqs[i];
            s.cursor += adv;
            let Some(tok) = tok else { continue };
            if codec.is_stop(tok) {
                finished.push((i, "stop"));
                continue;
            }
            s.generated += 1;
            metrics.gen_tokens.fetch_add(1, Relaxed);
            let piece = s.dec.push(&codec.token_bytes(tok));
            s.text.push_str(&piece);
            // stop sequences
            if let Some(cut) = s.stop.iter().filter_map(|st| s.text[s.sent.saturating_sub(st.len())..].find(st.as_str()).map(|p| p + s.sent.saturating_sub(st.len()))).min() {
                s.text.truncate(cut);
                s.flush(true);
                finished.push((i, "stop"));
                continue;
            }
            if !s.flush(false) {
                finished.push((i, "cancelled"));
                continue;
            }
            if s.generated >= s.max_new {
                finished.push((i, "length"));
                continue;
            }
            s.next = tok;
        }
        finished.sort_by(|a, b| b.0.cmp(&a.0));
        for (i, reason) in finished {
            let mut s = seqs.remove(i);
            s.flush(true);
            let _ = s.tx.send(Event::Done {
                reason,
                prompt_tokens: s.prompt.len(),
                completion_tokens: s.generated,
            });
            free.push(s.slot);
        }
        metrics.active.store(seqs.len() as u64, Relaxed);
    }
}
