//! Engine abstraction the scheduler drives, plus token sampling.

use anyhow::Result;

#[derive(Clone, Debug)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: u64,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self { temperature: 0.0, top_p: 1.0, top_k: 0, presence_penalty: 0.0, frequency_penalty: 0.0, seed: 0 }
    }
}

/// Work for one sequence in one engine step: a prefill chunk or a single
/// decode token. `sample` is set when the step's last token should produce
/// the next token (prompt fully consumed, or decoding).
pub struct SeqWork<'a> {
    pub slot: usize,
    pub tokens: &'a [u32],
    pub sample: Option<&'a mut Sampler>,
}

pub trait Engine: Send {
    fn max_batch(&self) -> usize;
    fn max_seq(&self) -> usize;
    /// max tokens of one sequence per step (1 = no chunked prefill)
    fn max_chunk(&self) -> usize;
    fn reset_slot(&mut self, slot: usize);
    /// Run one step; returns the sampled token for each work item that
    /// asked for one.
    fn step(&mut self, work: &mut [SeqWork]) -> Result<Vec<Option<u32>>>;
    fn describe(&self) -> String;
    /// Prefix caching: checkpoint the slot's sequence state at its current
    /// length (None: not supported by this engine).
    fn snapshot(&mut self, _slot: usize) -> Option<Box<dyn std::any::Any + Send>> {
        None
    }
    /// Roll the slot back to a checkpoint it produced earlier.
    fn restore(&mut self, _slot: usize, _snap: &(dyn std::any::Any + Send)) -> bool {
        false
    }
    /// whether `export_state` / `import_state` work (prompt cache API)
    fn state_export(&self) -> bool {
        false
    }
    /// Prompt cache: serialize the slot's whole sequence state (portable to
    /// any slot and across restarts; None: not supported).
    fn export_state(&mut self, _slot: usize) -> Option<Vec<u8>> {
        None
    }
    /// Load a blob from `export_state` into a slot; returns its length in
    /// tokens (None: rejected, slot must be reset).
    fn import_state(&mut self, _slot: usize, _blob: &[u8]) -> Option<usize> {
        None
    }
}

/// Per-sequence sampler state (rng + penalty counts).
pub struct Sampler {
    pub p: SamplingParams,
    rng: u64,
    counts: std::collections::HashMap<u32, u32>,
}

impl Sampler {
    pub fn new(p: SamplingParams) -> Self {
        let seed = if p.seed == 0 {
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos() as u64 | 1
        } else {
            p.seed
        };
        Self { p, rng: seed, counts: Default::default() }
    }
    fn next_f32(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        (self.rng >> 40) as f32 / (1u64 << 24) as f32
    }
    pub fn observe(&mut self, t: u32) {
        *self.counts.entry(t).or_insert(0) += 1;
    }
    pub fn sample(&mut self, logits: &mut [f32]) -> u32 {
        if self.p.presence_penalty != 0.0 || self.p.frequency_penalty != 0.0 {
            for (&t, &c) in &self.counts {
                if let Some(l) = logits.get_mut(t as usize) {
                    *l -= self.p.presence_penalty + self.p.frequency_penalty * c as f32;
                }
            }
        }
        let t = if self.p.temperature <= 0.0 {
            ft_llm::ops::argmax(logits)
        } else {
            // top-k prefilter (bounded candidate set keeps the sort cheap)
            let k = if self.p.top_k > 0 { self.p.top_k } else { 256 }.min(logits.len());
            let mut idx: Vec<u32> = (0..logits.len() as u32).collect();
            idx.select_nth_unstable_by(k - 1, |&a, &b| logits[b as usize].partial_cmp(&logits[a as usize]).unwrap());
            idx.truncate(k);
            idx.sort_by(|&a, &b| logits[b as usize].partial_cmp(&logits[a as usize]).unwrap());
            let mx = logits[idx[0] as usize];
            let mut probs: Vec<f32> = idx.iter().map(|&i| ((logits[i as usize] - mx) / self.p.temperature).exp()).collect();
            let sum: f32 = probs.iter().sum();
            probs.iter_mut().for_each(|p| *p /= sum);
            // nucleus
            let mut cut = probs.len();
            if self.p.top_p < 1.0 {
                let mut acc = 0.0;
                for (i, p) in probs.iter().enumerate() {
                    acc += p;
                    if acc >= self.p.top_p {
                        cut = i + 1;
                        break;
                    }
                }
            }
            let total: f32 = probs[..cut].iter().sum();
            let mut r = self.next_f32() * total;
            let mut pick = idx[cut - 1];
            for i in 0..cut {
                r -= probs[i];
                if r <= 0.0 {
                    pick = idx[i];
                    break;
                }
            }
            pick
        };
        self.observe(t);
        t
    }
}

/// CPU engine for any `ft_llm::CpuModel` architecture.
pub struct CpuEngine {
    pub m: ft_llm::CpuModel,
    pub chunk: usize,
}

impl Engine for CpuEngine {
    fn max_batch(&self) -> usize {
        self.m.max_batch()
    }
    fn max_seq(&self) -> usize {
        self.m.max_seq()
    }
    fn max_chunk(&self) -> usize {
        self.chunk
    }
    fn reset_slot(&mut self, slot: usize) {
        self.m.reset(slot)
    }
    fn step(&mut self, work: &mut [SeqWork]) -> Result<Vec<Option<u32>>> {
        let mut entries = Vec::new();
        let mut want = Vec::new();
        for w in work.iter() {
            for (i, &t) in w.tokens.iter().enumerate() {
                entries.push((w.slot, t));
                want.push(w.sample.is_some() && i + 1 == w.tokens.len());
            }
        }
        let mut logits = self.m.forward(&entries, &want)?.into_iter();
        Ok(work
            .iter_mut()
            .map(|w| w.sample.as_mut().map(|s| s.sample(&mut logits.next().unwrap())))
            .collect())
    }
    fn describe(&self) -> String {
        format!(
            "cpu/{} isa={:?} threads={} bytes/token={:.2}GB",
            self.m.describe(),
            ft_cpu::isa(),
            rayon::current_num_threads(),
            self.m.step_bytes() as f64 / 1e9
        )
    }
}
