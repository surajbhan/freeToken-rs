//! Continuous-batching scheduler: one worker thread owns the engine. Each
//! step it packs every decoding sequence (1 token each) plus prompt chunks
//! of newly admitted sequences (up to the engine's chunk budget) into a
//! single engine step, so weights stream once per step for everyone.

use crate::chat::Codec;
use crate::engine::{Engine, Sampler, SamplingParams, SeqWork};
use ft_llm::bpe::StreamDecoder;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use crate::promptcache::PromptStore;
use std::sync::{mpsc, Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc::UnboundedSender;

pub enum Event {
    Text(String),
    Done { reason: &'static str, prompt_tokens: usize, completion_tokens: usize, cached_tokens: usize },
    Error(String),
}

pub struct Job {
    pub prompt: Vec<u32>,
    pub max_new: usize,
    pub sampling: SamplingParams,
    pub stop: Vec<String>,
    pub tx: UnboundedSender<Event>,
    /// prompt-cache warm-up: prefill the prompt without generating and
    /// store the state under this name (Done reason "cached")
    pub store: Option<String>,
    /// prompt-cache entry the client names for this request (an agent id,
    /// OpenAI's `prompt_cache_key`): looked up first
    pub cache_key: Option<String>,
}

#[derive(Default)]
pub struct Metrics {
    pub requests: AtomicU64,
    pub prompt_tokens: AtomicU64,
    pub cached_tokens: AtomicU64,
    pub gen_tokens: AtomicU64,
    pub active: AtomicU64,
    pub queued: AtomicU64,
    pub steps: AtomicU64,
    pub step_us: AtomicU64,
    pub errors: AtomicU64,
    pub store_hits: AtomicU64,
    pub store_tokens: AtomicU64,
    pub store_stale: AtomicU64,
}

impl Metrics {
    pub fn prometheus(&self, model: &str) -> String {
        let g = |a: &AtomicU64| a.load(Relaxed);
        format!(
            "# TYPE ft_requests_total counter\nft_requests_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_prompt_tokens_total counter\nft_prompt_tokens_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_prompt_cached_tokens_total counter\nft_prompt_cached_tokens_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_generation_tokens_total counter\nft_generation_tokens_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_active_sequences gauge\nft_active_sequences{{model=\"{model}\"}} {}\n\
             # TYPE ft_queued_requests gauge\nft_queued_requests{{model=\"{model}\"}} {}\n\
             # TYPE ft_engine_steps_total counter\nft_engine_steps_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_engine_step_seconds_total counter\nft_engine_step_seconds_total{{model=\"{model}\"}} {:.6}\n\
             # TYPE ft_errors_total counter\nft_errors_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_prompt_store_hits_total counter\nft_prompt_store_hits_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_prompt_store_tokens_total counter\nft_prompt_store_tokens_total{{model=\"{model}\"}} {}\n\
             # TYPE ft_prompt_store_stale_total counter\nft_prompt_store_stale_total{{model=\"{model}\"}} {}\n",
            g(&self.requests),
            g(&self.prompt_tokens),
            g(&self.cached_tokens),
            g(&self.gen_tokens),
            g(&self.active),
            g(&self.queued),
            g(&self.steps),
            g(&self.step_us) as f64 / 1e6,
            g(&self.errors),
            g(&self.store_hits),
            g(&self.store_tokens),
            g(&self.store_stale),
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
    store: Option<String>,
    cached: usize,
}

impl Seq {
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

/// Prefix cache of one slot: the tokens its state has consumed and
/// checkpoints at earlier lengths (prompt ends). The KV cells below the
/// current length stay valid, so restoring a checkpoint only rewinds the
/// recurrent state; a new prompt that extends a previous one (multi-turn
/// chat) prefills only its new tokens.
struct SlotCache {
    hist: Vec<u32>,
    snaps: Vec<(usize, Box<dyn std::any::Any + Send>)>,
    used: u64,
}

impl SlotCache {
    /// longest reusable prefix of `prompt` (leaving >= 1 token to prefill)
    fn resume_len(&self, prompt: &[u32]) -> usize {
        let lcp = self.hist.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len().saturating_sub(1));
        let live = if lcp == self.hist.len() { lcp } else { 0 };
        let snap = self.snaps.iter().map(|s| s.0).filter(|&l| l <= lcp).max().unwrap_or(0);
        live.max(snap)
    }
    fn clear(&mut self) {
        self.hist.clear();
        self.snaps.clear();
    }
}

const SNAPS_PER_SLOT: usize = 2;

pub fn run(mut engine: Box<dyn Engine>, codec: Arc<dyn Codec>, rx: mpsc::Receiver<Job>, metrics: Arc<Metrics>, store: Arc<Mutex<PromptStore>>) {
    let max_batch = engine.max_batch();
    let max_seq = engine.max_seq();
    let mut free: Vec<usize> = (0..max_batch).rev().collect();
    let mut seqs: Vec<Seq> = Vec::new();
    let prefix_cache = std::env::var("FT_PREFIX_CACHE").map_or(true, |v| v != "0");
    let mut cache: Vec<SlotCache> = (0..max_batch).map(|_| SlotCache { hist: Vec::new(), snaps: Vec::new(), used: 0 }).collect();
    let mut clock = 0u64;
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
            if let Some(name) = &job.store {
                // already stored: nothing to prefill
                let mut st = store.lock().unwrap();
                if let Some(i) = st.find(&job.prompt) {
                    let _ = st.blob(i); // refresh its LRU position
                    let _ = job.tx.send(Event::Done { reason: "cached", prompt_tokens: job.prompt.len(), completion_tokens: 0, cached_tokens: job.prompt.len() });
                    eprintln!("ft-serve: prompt cache {name:?}: already stored ({} tokens)", job.prompt.len());
                    continue;
                }
            }
            if job.prompt.is_empty() || job.prompt.len() + 1 >= max_seq {
                let _ = job.tx.send(Event::Error(format!(
                    "prompt length {} exceeds context window {}",
                    job.prompt.len(),
                    max_seq
                )));
                continue;
            }
            // the free slot with the longest reusable prefix, else the least
            // recently used one
            let (fi, mut resume) = free
                .iter()
                .enumerate()
                .map(|(fi, &sl)| (fi, if prefix_cache { cache[sl].resume_len(&job.prompt) } else { 0 }))
                .max_by_key(|&(fi, r)| (r, std::cmp::Reverse(cache[free[fi]].used)))
                .unwrap();
            let slot = free.remove(fi);
            clock += 1;
            let c = &mut cache[slot];
            c.used = clock;
            // the persistent prompt store, when it holds a longer prefix
            let mut imported = false;
            if prefix_cache {
                let mut st = store.lock().unwrap();
                // the named entry first, else any stored prefix
                let named = match job.cache_key.as_deref().map(|k| (k, st.named(k, &job.prompt))) {
                    Some((_, Ok(hit))) => hit,
                    Some((k, Err(()))) => {
                        eprintln!("ft-serve: prompt cache {k:?}: stale (the prompt no longer starts with it)");
                        metrics.store_stale.fetch_add(1, Relaxed);
                        None
                    }
                    None => None,
                };
                if let Some((i, len)) = named.or_else(|| st.best(&job.prompt)).filter(|&(_, l)| l > resume) {
                    let t0 = Instant::now();
                    match st.blob(i).map(|b| engine.import_state(slot, &b)) {
                        Ok(Some(n)) if n == len => {
                            c.clear();
                            c.hist.extend_from_slice(st.tokens(i));
                            if let Some(snap) = engine.snapshot(slot) {
                                c.snaps.push((len, snap));
                            }
                            resume = len;
                            imported = true;
                            metrics.store_hits.fetch_add(1, Relaxed);
                            metrics.store_tokens.fetch_add(len as u64, Relaxed);
                            eprintln!("ft-serve: prompt cache hit: {len} tokens loaded in {:.1} ms", t0.elapsed().as_secs_f64() * 1e3);
                        }
                        Ok(_) => {
                            engine.reset_slot(slot);
                            c.clear();
                            resume = 0;
                        }
                        Err(e) => eprintln!("ft-serve: prompt cache read failed: {e:#}"),
                    }
                }
            }
            if !imported {
                if resume > 0 && resume < c.hist.len() {
                    // rewind to the newest checkpoint within the shared prefix
                    let i = c.snaps.iter().enumerate().filter(|(_, s)| s.0 == resume).map(|(i, _)| i).next();
                    if !i.is_some_and(|i| engine.restore(slot, c.snaps[i].1.as_ref())) {
                        resume = 0;
                    }
                }
                if resume == 0 {
                    engine.reset_slot(slot);
                    c.clear();
                } else {
                    c.hist.truncate(resume);
                    c.snaps.retain(|s| s.0 <= resume);
                }
            }
            metrics.prompt_tokens.fetch_add(job.prompt.len() as u64, Relaxed);
            metrics.cached_tokens.fetch_add(resume as u64, Relaxed);
            let holdback = job.stop.iter().map(|s| s.len()).max().unwrap_or(1).saturating_sub(1);
            let max_new = job.max_new.min(max_seq - job.prompt.len() - 1);
            seqs.push(Seq {
                slot,
                prompt: job.prompt,
                cursor: resume,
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
                store: job.store,
                cached: resume,
            });
        }
        metrics.active.store(seqs.len() as u64, Relaxed);

        // build the step
        let mut budget = engine.max_chunk().max(1);
        let mut owners = Vec::new();
        let mut work: Vec<SeqWork> = Vec::new();
        for (i, s) in seqs.iter_mut().enumerate() {
            let Seq { slot, prompt, cursor, next, sampler, store, .. } = s;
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
                    sample: if done && store.is_none() { Some(sampler) } else { None },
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
                    cache[s.slot].clear();
                    free.push(s.slot);
                }
                continue;
            }
        };

        // apply results
        let mut finished: Vec<(usize, &'static str)> = Vec::new();
        for ((i, adv), tok) in owners.into_iter().zip(toks) {
            let s = &mut seqs[i];
            // record what the slot consumed this step
            let c = &mut cache[s.slot];
            if adv > 0 {
                c.hist.extend_from_slice(&s.prompt[s.cursor..s.cursor + adv]);
            } else {
                c.hist.push(s.next);
            }
            s.cursor += adv;
            if prefix_cache && adv > 0 && s.cursor == s.prompt.len() {
                // checkpoint at the prompt end: the next turn's prompt extends it
                if let Some(snap) = engine.snapshot(s.slot) {
                    if c.snaps.len() >= SNAPS_PER_SLOT {
                        c.snaps.remove(0);
                    }
                    c.snaps.push((c.hist.len(), snap));
                }
            }
            if s.cursor == s.prompt.len() && adv > 0 {
                if let Some(name) = s.store.take() {
                    // warm-up done: store the state, generate nothing
                    let t0 = Instant::now();
                    match engine.export_state(s.slot) {
                        Some(blob) => {
                            let mb = blob.len() as f64 / 1e6;
                            match store.lock().unwrap().insert(name.clone(), s.prompt.clone(), blob) {
                                Ok(()) => {
                                    eprintln!("ft-serve: prompt cache {name:?}: stored {} tokens ({mb:.0} MB) in {:.0} ms", s.prompt.len(), t0.elapsed().as_secs_f64() * 1e3);
                                    finished.push((i, "cached"));
                                }
                                Err(e) => {
                                    let _ = s.tx.send(Event::Error(format!("prompt cache store failed: {e:#}")));
                                    finished.push((i, "error"));
                                }
                            }
                        }
                        None => {
                            let _ = s.tx.send(Event::Error("this engine does not support the prompt cache".into()));
                            finished.push((i, "error"));
                        }
                    }
                    continue;
                }
            }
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
                cached_tokens: s.cached,
            });
            free.push(s.slot);
        }
        metrics.active.store(seqs.len() as u64, Relaxed);
    }
}
