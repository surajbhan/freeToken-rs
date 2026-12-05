//! CUDA MoE-offload engine (Gemma-4 26B-A4B) behind the common Engine trait.
//! Sampling (temperature) runs on device; prefill is token-at-a-time.

use crate::chat::Codec;
use crate::engine::{Engine, SeqWork};
use anyhow::Result;
use ft_gguf::Gguf;
use ft_model::{tokenizer::Tokenizer, Model};
use std::sync::Arc;

pub struct GpuGemma4 {
    m: Model,
}

impl Engine for GpuGemma4 {
    fn max_batch(&self) -> usize {
        self.m.max_batch
    }
    fn max_seq(&self) -> usize {
        self.m.cfg.max_seq
    }
    fn max_chunk(&self) -> usize {
        1
    }
    fn reset_slot(&mut self, slot: usize) {
        self.m.reset_slot(slot)
    }
    fn step(&mut self, work: &mut [SeqWork]) -> Result<Vec<Option<u32>>> {
        let reqs: Vec<(usize, u32)> = work.iter().map(|w| (w.slot, w.tokens[0])).collect();
        let temps: Vec<f32> = work.iter().map(|w| w.sample.as_ref().map_or(0.0, |s| s.p.temperature)).collect();
        let toks = if self.m.gpu_routing {
            self.m.forward_sample_graphed(&reqs, &temps)?
        } else {
            self.m.forward_sample(&reqs, &temps)?
        };
        Ok(work
            .iter_mut()
            .zip(toks)
            .map(|(w, t)| {
                w.sample.as_mut().map(|s| {
                    s.observe(t);
                    t
                })
            })
            .collect())
    }
    fn describe(&self) -> String {
        format!("cuda/gemma4 moe-offload batch={} groute={}", self.m.max_batch, self.m.gpu_routing)
    }
}

struct GemmaCodec(Tokenizer);

impl Codec for GemmaCodec {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.0.encode_with_specials(text)
    }
    fn token_bytes(&self, id: u32) -> Vec<u8> {
        let p = &self.0.vocab[id as usize];
        if p.len() == 6 && p.starts_with("<0x") && p.ends_with('>') {
            if let Ok(b) = u8::from_str_radix(&p[3..5], 16) {
                return vec![b];
            }
        }
        p.replace('\u{2581}', " ").into_bytes()
    }
    fn is_stop(&self, id: u32) -> bool {
        id == self.0.eos || Some(id) == self.0.eot
    }
    fn bos_text(&self) -> String {
        "<bos>".into()
    }
    fn eos_text(&self) -> String {
        "<eos>".into()
    }
}

pub fn load_gemma4(g: Arc<Gguf>, batch: usize) -> Result<(Box<dyn Engine>, Arc<dyn Codec>)> {
    let tok = Tokenizer::from_gguf(&g)?;
    let ctx = cudarc::driver::CudaContext::new(crate::opt_or("gpu", 0usize))?;
    let mut m = Model::load(&g, &ctx, crate::opt_or("slots", 1024usize), crate::opt_or("fraction", 0.2f64), batch)?;
    m.gpu_routing = crate::opt_or("groute", 1usize) != 0;
    Ok((Box::new(GpuGemma4 { m }), Arc::new(GemmaCodec(tok))))
}

/// Qwen4 MoE on one GPU + CPU (ft-gpu hybrid engine): dense path and hot
/// experts on the GPU, cold experts on the CPU.
pub struct GpuQwen4 {
    m: ft_gpu::qwen4::Qwen4Gpu,
    chunk: usize,
}

impl Engine for GpuQwen4 {
    fn max_batch(&self) -> usize {
        self.m.max_batch
    }
    fn max_seq(&self) -> usize {
        self.m.max_seq
    }
    fn max_chunk(&self) -> usize {
        self.chunk
    }
    fn reset_slot(&mut self, slot: usize) {
        if let Err(e) = self.m.reset_slot(slot) {
            eprintln!("ft-serve: reset_slot({slot}) failed: {e}");
        }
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
    fn snapshot(&mut self, slot: usize) -> Option<Box<dyn std::any::Any + Send>> {
        match self.m.snapshot(slot) {
            Ok(s) => Some(Box::new(s)),
            Err(e) => {
                eprintln!("ft-serve: snapshot({slot}) failed: {e}");
                None
            }
        }
    }
    fn restore(&mut self, slot: usize, snap: &(dyn std::any::Any + Send)) -> bool {
        let Some(s) = snap.downcast_ref::<ft_gpu::qwen4::SlotSnap>() else { return false };
        match self.m.restore(slot, s) {
            Ok(()) => true,
            Err(e) => {
                eprintln!("ft-serve: restore({slot}) failed: {e}");
                false
            }
        }
    }
    fn describe(&self) -> String {
        format!("cuda+cpu/qwen4exp hybrid batch={} chunk={} {}", self.m.max_batch, self.chunk, self.m.report())
    }
}

pub fn load_qwen4(g: Arc<Gguf>, batch: usize, ctx: usize, chunk: usize) -> Result<Box<dyn Engine>> {
    // a step holds every decoding sequence (1 token each) plus at most
    // `chunk` prompt tokens shared by the sequences being admitted
    let cap = chunk + batch;
    let mut m = ft_gpu::qwen4::Qwen4Gpu::load(g, crate::opt_or("gpu", 0usize), batch, ctx, cap, crate::opt_or("cache_gb", 10.0f64))?;
    m.cache.admit_per_step = crate::opt_or("admit", 16usize);
    Ok(Box::new(GpuQwen4 { m, chunk }))
}
