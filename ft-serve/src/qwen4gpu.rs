//! Qwen4 (qwen4exp) on the ft-gpu engine behind the common Engine trait:
//! CUDA (one GPU + CPU experts, hybrid) or Metal (Apple silicon, unified
//! memory: every expert resident, MoE routed on the GPU).

use crate::engine::{Engine, SeqWork};
use anyhow::Result;
use ft_gguf::Gguf;
use std::sync::Arc;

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
    fn state_export(&self) -> bool {
        true
    }
    fn export_state(&mut self, slot: usize) -> Option<Vec<u8>> {
        self.m.export_state(slot).map_err(|e| eprintln!("ft-serve: export_state({slot}) failed: {e}")).ok()
    }
    fn import_state(&mut self, slot: usize, blob: &[u8]) -> Option<usize> {
        self.m.import_state(slot, blob).map_err(|e| eprintln!("ft-serve: import_state({slot}) failed: {e}")).ok()
    }
    fn describe(&self) -> String {
        let backend = if cfg!(target_os = "macos") { "metal/qwen4exp" } else { "cuda+cpu/qwen4exp hybrid" };
        format!("{backend} batch={} chunk={} {}", self.m.max_batch, self.chunk, self.m.report())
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
