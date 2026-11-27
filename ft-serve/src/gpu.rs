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
