//! ft-cpu: CPU inference kernels for GGUF weights — AVX-512 VNNI (Xeon
//! Ice Lake+/Sapphire Rapids, Zen4+), AVX2 fallback, scalar reference —
//! and the threaded matrix-vector / small-batch matrix products built on
//! them.

pub mod dot;
pub mod quant;

pub use dot::{detect, Isa};
pub use quant::{dequant_row, QAct, WType};

use rayon::prelude::*;
use std::sync::OnceLock;

/// A 2-D weight matrix borrowed from an mmap: `rows` rows of `k` elements.
#[derive(Clone, Copy)]
pub struct WMat {
    pub t: WType,
    pub k: usize,
    pub rows: usize,
    ptr: *const u8,
    len: usize,
}
unsafe impl Send for WMat {}
unsafe impl Sync for WMat {}

impl WMat {
    /// # Safety: `data` must outlive every use of the WMat (the model keeps
    /// the GGUF mmap alive for its whole lifetime).
    pub unsafe fn new(t: WType, k: usize, rows: usize, data: &[u8]) -> Self {
        assert_eq!(data.len(), t.row_bytes(k) * rows, "weight size mismatch");
        Self { t, k, rows, ptr: data.as_ptr(), len: data.len() }
    }
    pub fn data(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
    pub fn row_bytes(&self) -> usize {
        self.t.row_bytes(self.k)
    }
    pub fn bytes(&self) -> usize {
        self.len
    }
    /// Rows `r0..r0+n` as their own matrix (one expert of a 3-D expert
    /// tensor, a head slice, ...).
    pub fn rows_view(&self, r0: usize, n: usize) -> WMat {
        assert!(r0 + n <= self.rows);
        let rb = self.row_bytes();
        WMat { t: self.t, k: self.k, rows: n, ptr: unsafe { self.ptr.add(r0 * rb) }, len: n * rb }
    }
    /// Dequantize one row (e.g. an embedding lookup).
    pub fn row_f32(&self, r: usize, out: &mut [f32]) {
        let rb = self.row_bytes();
        dequant_row(self.t, &self.data()[r * rb..(r + 1) * rb], out);
    }
}

pub fn isa() -> Isa {
    static ISA: OnceLock<Isa> = OnceLock::new();
    *ISA.get_or_init(detect)
}

struct OutPtrs(Vec<*mut f32>);
impl OutPtrs {
    fn get(&self) -> Vec<*mut f32> {
        self.0.clone()
    }
}
unsafe impl Send for OutPtrs {}
unsafe impl Sync for OutPtrs {}

/// y_b = W · x_b for every activation in `xs`; `ys[b]` has `w.rows` floats.
/// Rows are split over the rayon pool; every weight byte is read once for
/// the whole batch.
pub fn matmul(w: &WMat, xs: &[&QAct], ys: &mut [&mut [f32]]) {
    matmul_isa(isa(), w, xs, ys)
}

/// `matmul` with an explicit ISA (benchmarks / equivalence tests).
pub fn matmul_isa(isa: Isa, w: &WMat, xs: &[&QAct], ys: &mut [&mut [f32]]) {
    assert_eq!(xs.len(), ys.len());
    for (x, y) in xs.iter().zip(ys.iter()) {
        assert_eq!(x.k, w.k, "activation length != weight k");
        assert!(y.len() >= w.rows);
    }
    let rb = w.row_bytes();
    let outs = OutPtrs(ys.iter_mut().map(|y| y.as_mut_ptr()).collect());
    let threads = rayon::current_num_threads().max(1);
    // ~4 chunks per thread for balance; ≥ 64 KiB of weights per chunk
    let min_rows = (65536 / rb.max(1)).max(4);
    let chunk = (w.rows / (threads * 4)).max(min_rows).min(w.rows.max(1));
    let n_chunks = w.rows.div_ceil(chunk);
    let data = w.data();
    (0..n_chunks).into_par_iter().for_each(|c| {
        let r0 = c * chunk;
        let r1 = (r0 + chunk).min(w.rows);
        let mut o = outs.get();
        dot::rows_range(isa, w.t, data, rb, r0, r1, xs, &mut o);
    });
}

/// Convenience single-vector form.
pub fn matvec(w: &WMat, x: &QAct, y: &mut [f32]) {
    matmul(w, &[x], &mut [y]);
}

#[cfg(test)]
mod tests;
