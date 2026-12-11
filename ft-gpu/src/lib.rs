//! ft-gpu: single-GPU engine for MoE models.
//!
//! On a discrete GPU (CUDA) this is FreeToken's hybrid: dense weights,
//! KV/recurrent state and a hot expert cache live in VRAM; cold experts run
//! on the CPU from the mmap, overlapped with the GPU's work on cached ones.
//! On unified memory (Metal, Apple silicon) the GGUF mapping itself is the
//! device memory: every weight is used in place and every expert is "cached".
//!
//! Both device layers expose the same thin API (raw device addresses as u64,
//! one in-order queue, kernels by name), so the model code is shared.

pub mod qwen4;

#[cfg(not(target_os = "macos"))]
mod cuda;
#[cfg(not(target_os = "macos"))]
pub use cuda::*;

#[cfg(target_os = "macos")]
mod metal;
#[cfg(target_os = "macos")]
pub use metal::*;

use ft_cpu::WType;

/// bytes per 32-element q8 activation block (f32 d, f32 d*sum, 32 x i8)
pub const Q8B: usize = 40;

/// A kernel argument: device pointer, int or float.
#[derive(Clone, Copy)]
pub enum A {
    P(u64),
    I(i32),
    F(f32),
}

/// A weight matrix in device memory (GGUF block layout).
#[derive(Clone, Copy, Debug)]
pub struct GW {
    pub p: u64,
    pub t: WType,
    pub k: usize,
    pub rows: usize,
}

impl GW {
    pub fn bytes(&self) -> usize {
        self.t.row_bytes(self.k) * self.rows
    }
}

/// smallest batch that takes the tiled (tensor-core / simdgroup) path
/// (FT_MMT_MIN, default 32)
pub fn mmt_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FT_MMT_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(32))
}
