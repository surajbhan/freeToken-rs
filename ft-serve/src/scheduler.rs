//! Continuous-batching scheduler: one worker thread owns the engine. Each
//! step it packs every decoding sequence (1 token each) plus prompt chunks
//! of newly admitted sequences (up to the engine's chunk budget) into a
//! single engine step, so weights stream once per step for everyone.

use crate::chat::Codec;
use crate::engine::{Engine, Sampler, SamplingParams, SeqWork};
use ft_llm::bpe::StreamDecoder;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use crate::promptcache::{fnv, PromptStore};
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
    /// OpenAI's `prompt_cache_key` (kaman sends the agent id): names the
    /// entry self-warming saves, and saves it on first sight
    pub cache_key: Option<String>,
    /// when the request arrived (for the per-request log)
    pub queued_at: Instant,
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
    pub store_auto: AtomicU64,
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
             # TYPE ft_prompt_store_auto_total counter\nft_prompt_store_auto_total{{model=\"{model}\"}} {}\n",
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
            g(&self.store_auto),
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
    /// self-warming: save the state under this name once the prefill
    /// reaches this length (the prompt's stable prefix)
    checkpoint: Option<(usize, String)>,
    // per-request log
    key: Option<String>,
    /// where the reused prefix came from: "stored", "slot" or "none"
    reuse: &'static str,
    queued_at: Instant,
    admitted_at: Instant,
    first_token_at: Option<Instant>,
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

/// Self-warming saves a prompt's stable prefix only from this length on
/// (shorter ones prefill in well under a second)
const AUTO_WARM_MIN: usize = 512;
/// stable-prefix hashes remembered for self-warming
const AUTO_WARM_SEEN: usize = 1024;

/// Self-warming: the prompt's stable prefix, everything before its first
/// user message (an agent's system prompt and tools, and whatever the chat
/// template puts ahead of them). The message-open marker is the first chat
/// marker the prompt repeats (a BOS token appears only once); a user
/// message is one whose role, the token after the marker, reads "user".
fn stable_prefix(prompt: &[u32], is_special: impl Fn(u32) -> bool, token_bytes: impl Fn(u32) -> Vec<u8>) -> Option<usize> {
    let open = prompt.iter().copied().filter(|&t| is_special(t)).find(|&t| prompt.iter().filter(|&&u| u == t).count() > 1)?;
    let at = (0..prompt.len().saturating_sub(1)).find(|&i| prompt[i] == open && token_bytes(prompt[i + 1]).trim_ascii() == b"user")?;
    (at > 0).then_some(at)
}

pub fn run(mut engine: Box<dyn Engine>, codec: Arc<dyn Codec>, rx: mpsc::Receiver<Job>, metrics: Arc<Metrics>, store: Arc<Mutex<PromptStore>>, busy_chunk: usize) {
    let max_batch = engine.max_batch();
    let max_seq = engine.max_seq();
    let mut free: Vec<usize> = (0..max_batch).rev().collect();
    let mut seqs: Vec<Seq> = Vec::new();
    let prefix_cache = std::env::var("FT_PREFIX_CACHE").map_or(true, |v| v != "0");
    let mut cache: Vec<SlotCache> = (0..max_batch).map(|_| SlotCache { hist: Vec::new(), snaps: Vec::new(), used: 0 }).collect();
    let mut clock = 0u64;
    // self-warming: stable prefixes seen (hash -> when), to save a prefix
    // on its second sighting when the client names no cache key
    let mut seen: std::collections::HashMap<u64, u64> = std::collections::HashMap::new();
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
            let mut reuse = "none";
            if prefix_cache {
                let mut st = store.lock().unwrap();
                // any stored prefix, matched by its tokens
                if let Some((i, len)) = st.best(&job.prompt).filter(|&(_, l)| l > resume) {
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
                            reuse = "stored";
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
                    reuse = "slot";
                    c.hist.truncate(resume);
                    c.snaps.retain(|s| s.0 <= resume);
                }
            }
            // self-warming: save the stable prefix (the system prompt and
            // tools) under the hash of its tokens, so the next conversation
            // with the same prefix finds it; a changed prompt is a new hash.
            // A client naming a prompt_cache_key marks it worth saving at
            // once, else on its second sighting (not every one-off prompt).
            let mut checkpoint = None;
            if prefix_cache && job.store.is_none() {
                if let Some(at) = stable_prefix(&job.prompt, |t| codec.is_special(t), |t| codec.token_bytes(t)).filter(|&at| at >= AUTO_WARM_MIN && at > resume) {
                    let h = fnv(&job.prompt[..at]);
                    let seen_before = seen.insert(h, clock).is_some();
                    if seen.len() > AUTO_WARM_SEEN {
                        if let Some(old) = seen.iter().min_by_key(|(_, &t)| t).map(|(&k, _)| k) {
                            seen.remove(&old);
                        }
                    }
                    if (job.cache_key.is_some() || seen_before) && store.lock().unwrap().find(&job.prompt[..at]).is_none() {
                        checkpoint = Some((at, job.cache_key.clone().unwrap_or_else(|| format!("{h:016x}"))));
                    }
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
                key: job.cache_key,
                reuse: if job.store.is_some() { "warmup" } else { reuse },
                store: job.store,
                cached: resume,
                checkpoint,
                queued_at: job.queued_at,
                admitted_at: Instant::now(),
                first_token_at: None,
            });
        }
        metrics.active.store(seqs.len() as u64, Relaxed);

        // build the step
        // big prefill steps run faster per token, but stall every sequence
        // that is decoding for their duration: smaller ones while any is
        let decoding = seqs.iter().any(|s| s.cursor >= s.prompt.len());
        let mut budget = if decoding { engine.max_chunk().min(busy_chunk) } else { engine.max_chunk() }.max(1);
        let mut owners = Vec::new();
        let mut work: Vec<SeqWork> = Vec::new();
        for (i, s) in seqs.iter_mut().enumerate() {
            let Seq { slot, prompt, cursor, next, sampler, store, checkpoint, .. } = s;
            if *cursor >= prompt.len() {
                work.push(SeqWork { slot: *slot, tokens: std::slice::from_ref(next), sample: Some(sampler) });
                owners.push((i, 0));
            } else if budget > 0 {
                let mut n = (prompt.len() - *cursor).min(budget);
                if let Some((at, _)) = checkpoint {
                    if *cursor < *at {
                        n = n.min(*at - *cursor); // stop the chunk at the checkpoint
                    }
                }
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
            if adv > 0 && s.checkpoint.as_ref().is_some_and(|(at, _)| *at == s.cursor) {
                let (at, name) = s.checkpoint.take().unwrap();
                let t0 = Instant::now();
                if let Some(blob) = engine.export_state(s.slot) {
                    let mb = blob.len() as f64 / 1e6;
                    match store.lock().unwrap().insert(name.clone(), s.prompt[..at].to_vec(), blob) {
                        Ok(()) => {
                            metrics.store_auto.fetch_add(1, Relaxed);
                            eprintln!("ft-serve: prompt cache {name:?}: self-warmed {at} tokens ({mb:.0} MB) in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
                        }
                        Err(e) => eprintln!("ft-serve: prompt cache {name:?}: self-warm failed: {e:#}"),
                    }
                }
                // and a slot checkpoint there, for this slot's next turn
                if prefix_cache {
                    if let Some(snap) = engine.snapshot(s.slot) {
                        if c.snaps.len() >= SNAPS_PER_SLOT {
                            c.snaps.remove(0);
                        }
                        c.snaps.push((c.hist.len(), snap));
                    }
                }
            }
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
            s.first_token_at.get_or_insert_with(Instant::now);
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
            if s.reuse != "warmup" {
                let now = Instant::now();
                let secs = |a: Instant, b: Instant| b.saturating_duration_since(a).as_secs_f64();
                let ttft = s.first_token_at.map_or("-".to_string(), |t| format!("{:.2}s", secs(s.queued_at, t)));
                let decode = s.first_token_at.map_or(0.0, |t| secs(t, now));
                let tps = if s.generated > 1 && decode > 0.0 { (s.generated - 1) as f64 / decode } else { 0.0 };
                eprintln!(
                    "ft-serve: request key={} prompt={} reused={} ({}) prefilled={} queue={:.2}s ttft={ttft} gen={} ({tps:.1} tok/s) total={:.2}s {reason}",
                    s.key.as_deref().unwrap_or("-"),
                    s.prompt.len(),
                    s.cached,
                    s.reuse,
                    s.prompt.len() - s.cached,
                    secs(s.queued_at, s.admitted_at),
                    s.generated,
                    secs(s.queued_at, now),
                );
            }
        }
        metrics.active.store(seqs.len() as u64, Relaxed);
    }
}

#[cfg(test)]
mod warm_tests {
    use super::*;

    // 0 opens a message, 1 closes one, 2 is BOS; 3..=5 are roles
    const OPEN: u32 = 0;
    const CLOSE: u32 = 1;
    const BOS: u32 = 2;
    const SYSTEM: u32 = 3;
    const USER: u32 = 4;
    const ASSISTANT: u32 = 5;
    fn special(t: u32) -> bool {
        t <= BOS
    }
    fn bytes(t: u32) -> Vec<u8> {
        match t {
            SYSTEM => b"system".to_vec(),
            USER => b"user".to_vec(),
            ASSISTANT => b"assistant".to_vec(),
            _ => format!(" w{t}").into_bytes(),
        }
    }
    fn text(n: usize, seed: u32) -> Vec<u32> {
        (0..n as u32).map(|i| 10 + (i * 7 + seed) % 1000).collect()
    }
    fn msg(p: &mut Vec<u32>, role: u32, body: &[u32]) {
        p.extend([OPEN, role]);
        p.extend_from_slice(body);
        p.push(CLOSE);
    }
    /// a template preamble message, the system prompt, then alternating turns
    fn chat(system: &[u32], turns: &[Vec<u32>]) -> Vec<u32> {
        let mut p = Vec::new();
        msg(&mut p, SYSTEM, &text(9, 77));
        msg(&mut p, SYSTEM, system);
        for (i, t) in turns.iter().enumerate() {
            msg(&mut p, if i % 2 == 0 { USER } else { ASSISTANT }, t);
        }
        p.extend([OPEN, ASSISTANT]); // reply header
        p
    }

    #[test]
    fn the_stable_prefix_ends_at_the_first_user_message() {
        let sys = text(3000, 1);
        let first = chat(&sys, &[text(20, 5)]);
        let later = chat(&sys, &[text(20, 5), text(300, 6), text(25, 7)]);
        let other = chat(&sys, &[text(40, 8)]);
        let at = 12 + sys.len() + 3;
        assert_eq!(first[at + 1], USER);
        assert_eq!(stable_prefix(&first, special, bytes), Some(at));
        // every turn of every conversation shares it, and so its hash
        assert_eq!(stable_prefix(&later, special, bytes), Some(at));
        assert_eq!(fnv(&first[..at]), fnv(&other[..at]));
    }

    #[test]
    fn a_bos_token_is_not_the_message_marker() {
        let sys = text(100, 1);
        let mut p = vec![BOS];
        p.extend(chat(&sys, &[text(20, 5)]));
        assert_eq!(stable_prefix(&p, special, bytes), Some(1 + 12 + sys.len() + 3));
    }

    #[test]
    fn a_prompt_without_a_user_message_or_system_prompt_has_none() {
        assert_eq!(stable_prefix(&text(50, 1), special, bytes), None);
        let mut p = Vec::new();
        msg(&mut p, SYSTEM, &text(50, 1));
        p.extend([OPEN, ASSISTANT]);
        assert_eq!(stable_prefix(&p, special, bytes), None);
        // a user message first: nothing ahead of it to save
        let mut p = Vec::new();
        msg(&mut p, USER, &text(50, 1));
        p.extend([OPEN, ASSISTANT]);
        assert_eq!(stable_prefix(&p, special, bytes), None);
    }
}
