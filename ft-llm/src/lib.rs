//! ft-llm: CPU model implementations (GGUF) on the ft-cpu kernels, plus the
//! tokenizers and chat formatting the OpenAI-compatible server needs.

pub mod bpe;
pub mod inkling2;
pub mod ops;
pub mod qwen35;
pub mod qwen4;

use anyhow::Result;
use std::sync::Arc;

/// Any CPU model, chosen by GGUF `general.architecture`.
pub enum CpuModel {
    Qwen35(qwen35::Qwen35),
    Inkling2(inkling2::Inkling2),
    Qwen4(qwen4::Qwen4),
}

impl CpuModel {
    pub fn supported() -> &'static str {
        "qwen35, qwen4exp, inkling2, inkling2_loop"
    }
    pub fn load(g: Arc<ft_gguf::Gguf>, max_batch: usize, max_seq: usize) -> Result<Self> {
        Ok(match g.arch() {
            "qwen35" => CpuModel::Qwen35(qwen35::Qwen35::load(g, max_batch, max_seq)?),
            "inkling2" | "inkling2_loop" => CpuModel::Inkling2(inkling2::Inkling2::load(g, max_batch, max_seq)?),
            "qwen4exp" => CpuModel::Qwen4(qwen4::Qwen4::load(g, max_batch, max_seq)?),
            a => anyhow::bail!("unsupported CPU architecture {a:?} (supported: {})", Self::supported()),
        })
    }
    /// Runs the step on a rayon worker: nested par_iters then fork
    /// in-pool instead of each injecting from (and blocking) the caller
    /// thread — hundreds of tiny parallel regions per token make that
    /// cross-thread wakeup a measurable cost.
    pub fn forward(&mut self, entries: &[(usize, u32)], want: &[bool]) -> Result<Vec<Vec<f32>>> {
        rayon::scope(|_| match self {
            CpuModel::Qwen35(m) => m.forward(entries, want),
            CpuModel::Inkling2(m) => m.forward(entries, want),
            CpuModel::Qwen4(m) => m.forward(entries, want),
        })
    }
    pub fn reset(&mut self, slot: usize) {
        match self {
            CpuModel::Qwen35(m) => m.reset_slot(slot),
            CpuModel::Inkling2(m) => m.reset_seq(slot),
            CpuModel::Qwen4(m) => m.reset_slot(slot),
        }
    }
    pub fn max_batch(&self) -> usize {
        match self {
            CpuModel::Qwen35(m) => m.slots.len(),
            CpuModel::Inkling2(m) => m.seqs.len(),
            CpuModel::Qwen4(m) => m.slots.len(),
        }
    }
    pub fn max_seq(&self) -> usize {
        match self {
            CpuModel::Qwen35(m) => m.max_seq,
            CpuModel::Inkling2(m) => m.max_seq,
            CpuModel::Qwen4(m) => m.max_seq,
        }
    }
    /// weight bytes streamed per decode token
    pub fn step_bytes(&self) -> usize {
        match self {
            CpuModel::Qwen35(m) => m.weight_bytes(),
            CpuModel::Inkling2(m) => m.active_bytes(),
            CpuModel::Qwen4(m) => m.active_bytes(),
        }
    }
    pub fn prof_report(&self) -> String {
        match self {
            CpuModel::Qwen35(_) => qwen35::prof_report(),
            CpuModel::Inkling2(_) => inkling2::prof_report(),
            CpuModel::Qwen4(_) => qwen4::prof_report(),
        }
    }
    pub fn describe(&self) -> String {
        match self {
            CpuModel::Qwen35(m) => format!("qwen35 layers={} hidden={}", m.cfg.n_layer, m.cfg.hidden),
            CpuModel::Inkling2(m) => format!(
                "inkling2 layers={} visits={} experts={}x top{}",
                m.cfg.n_layer,
                m.cfg.visits().len(),
                m.cfg.n_expert,
                m.cfg.n_used
            ),
            CpuModel::Qwen4(m) => format!(
                "qwen4exp layers={} hidden={} hc={} experts={}x top{}",
                m.cfg.n_layer, m.cfg.hidden, m.cfg.hc, m.cfg.n_expert, m.cfg.n_used
            ),
        }
    }
}
