//! CUDA device layer: raw device pointers (u64) into cudarc-owned
//! allocations, one compute stream, kernels from build-time PTX.

use crate::{mmt_min, A, GW, Q8B};
use anyhow::{bail, Result};
use cudarc::driver::{sys, CudaContext, CudaFunction, CudaSlice, CudaStream, DevicePtr, LaunchConfig, PushKernelArg};
use cudarc::nvrtc::Ptx;
use ft_cpu::WType;
use std::collections::HashMap;
use std::sync::Arc;

pub struct Dev {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    funcs: HashMap<&'static str, CudaFunction>,
    allocs: Vec<CudaSlice<u8>>,
    pub allocated: usize,
    /// host bytes used in place (unified memory only; always 0 here)
    pub mapped: usize,
    /// page-locked (cached, not write-combined) staging arena: per-step
    /// uploads/downloads go through it as truly async copies; reset on sync
    stage: *mut u8,
    stage_len: usize,
    stage_off: std::cell::Cell<usize>,
    /// q8 activation scratch for `mm` on q4_K / q6_K weights
    q8: u64,
}

// The engine thread owns the Dev (and its pinned arena) exclusively; it may
// be built on one thread and driven from another.
unsafe impl Send for Dev {}

const Q8_SCRATCH: usize = 16 << 20;

const STAGE_BYTES: usize = 96 << 20;

const KERNELS: &[&str] = &[
    "mm_q4k", "mm_q6k", "mm_bf16", "mm_f32", "pair_q4k", "pair_q6k", "rmsnorm_g", "hc_init", "hc_lo", "hc_mean",
    "hc_combine", "swiglu", "moe_reduce", "gdn_conv", "gdn_prep", "gdn_rec128", "attn_prep", "attn_fwd", "attn_fa256", "attn_prep_tq", "attn_unrot", "qsa_prep", "qsa_ring", "qsa_score", "qsa_topk", "qsa_union", "ple_gate",
    "ple_conv", "gather_rows_f32", "mmkw_q4k", "mmkw_q6k", "mmkw_bf16", "mmkw_f32", "grp_q4k", "grp_q6k",
    "scatter_rows_f32", "quant_q8", "mmq_q4k", "mmq_q6k", "grpq_q4k", "grpq_q6k", "gdn_rec_w", "mmt_q4k", "mmt_q6k", "mmt_bf16", "mmt_f32", "grpt_q4k", "grpt_q6k",
];

impl Dev {
    pub fn new(ordinal: usize) -> Result<Self> {
        let ctx = CudaContext::new(ordinal)?;
        // we order work explicitly on one stream; cudarc's per-allocation
        // event tracking would only add overhead (and breaks raw pointers)
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let ptx = include_str!(concat!(env!("OUT_DIR"), "/kernels.ptx"));
        let module = ctx.load_module(Ptx::from_src(ptx))?;
        let mut funcs = HashMap::new();
        for &k in KERNELS {
            funcs.insert(k, module.load_function(k)?);
        }
        // kernels using more than the default 48 KB of dynamic shared memory
        funcs["attn_fa256"].set_attribute(sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, FA256_SMEM as i32)?;
        let mut stage: *mut core::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { sys::cuMemHostAlloc(&mut stage, STAGE_BYTES, 0) };
        if rc != sys::CUresult::CUDA_SUCCESS {
            bail!("cuMemHostAlloc failed: {rc:?}");
        }
        let mut d = Self {
            ctx,
            stream,
            funcs,
            allocs: Vec::new(),
            allocated: 0,
            mapped: 0,
            stage: stage as *mut u8,
            stage_len: STAGE_BYTES,
            stage_off: std::cell::Cell::new(0),
            q8: 0,
        };
        d.q8 = d.alloc(Q8_SCRATCH)?;
        Ok(d)
    }

    /// Reserve `bytes` of the staging arena (syncing first when it is full).
    fn stage_take(&self, bytes: usize) -> Result<*mut u8> {
        let b = (bytes + 255) / 256 * 256;
        anyhow::ensure!(b <= self.stage_len, "staging request of {bytes} bytes too large");
        if self.stage_off.get() + b > self.stage_len {
            self.sync()?;
        }
        let o = self.stage_off.get();
        self.stage_off.set(o + b);
        Ok(unsafe { self.stage.add(o) })
    }

    /// Async upload through the pinned arena (the source may be dropped at once).
    pub fn put<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(src);
        if n == 0 {
            return Ok(());
        }
        if n > self.stage_len / 2 {
            return self.htod(dst, src);
        }
        let p = self.stage_take(n)?;
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, p, n) };
        let rc = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, p as *const _, n, self.stream.cu_stream()) };
        if rc != sys::CUresult::CUDA_SUCCESS {
            bail!("cuMemcpyHtoDAsync failed: {rc:?}");
        }
        Ok(())
    }

    /// Async download into the pinned arena; the returned handle is
    /// readable after `sync()` and until the next `sync()`.
    pub fn get(&self, src: u64, bytes: usize) -> Result<Staged> {
        let p = self.stage_take(bytes)?;
        let rc = unsafe { sys::cuMemcpyDtoHAsync_v2(p as *mut _, src, bytes, self.stream.cu_stream()) };
        if rc != sys::CUresult::CUDA_SUCCESS {
            bail!("cuMemcpyDtoHAsync failed: {rc:?}");
        }
        Ok(Staged { p, bytes })
    }

    /// Zeroed device allocation of `bytes`, returned as a raw pointer that
    /// stays valid for the Dev's lifetime.
    pub fn alloc(&mut self, bytes: usize) -> Result<u64> {
        let s = self.stream.alloc_zeros::<u8>(bytes.max(16))?;
        let (p, _g) = s.device_ptr(&self.stream);
        let p = p as u64;
        drop(_g);
        self.allocs.push(s);
        self.allocated += bytes;
        Ok(p)
    }

    pub fn upload<T: Copy>(&mut self, data: &[T]) -> Result<u64> {
        let p = self.alloc(std::mem::size_of_val(data))?;
        self.htod(p, data)?;
        Ok(p)
    }

    pub fn htod<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(src);
        if n == 0 {
            return Ok(());
        }
        let rc = unsafe { sys::cuMemcpyHtoDAsync_v2(dst, src.as_ptr() as *const _, n, self.stream.cu_stream()) };
        if rc != sys::CUresult::CUDA_SUCCESS {
            bail!("cuMemcpyHtoDAsync failed: {rc:?}");
        }
        Ok(())
    }

    /// Async copy into `dst`; call `sync` before reading it.
    pub fn dtoh<T: Copy>(&self, src: u64, dst: &mut [T]) -> Result<()> {
        let n = std::mem::size_of_val(dst);
        if n == 0 {
            return Ok(());
        }
        let rc = unsafe { sys::cuMemcpyDtoHAsync_v2(dst.as_mut_ptr() as *mut _, src, n, self.stream.cu_stream()) };
        if rc != sys::CUresult::CUDA_SUCCESS {
            bail!("cuMemcpyDtoHAsync failed: {rc:?}");
        }
        Ok(())
    }

    pub fn dtod(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        let rc = unsafe { sys::cuMemcpyDtoDAsync_v2(dst, src, bytes, self.stream.cu_stream()) };
        if rc != sys::CUresult::CUDA_SUCCESS {
            bail!("cuMemcpyDtoDAsync failed: {rc:?}");
        }
        Ok(())
    }

    /// Page-locked anonymous host memory (lives for the process). Never
    /// page-lock file-backed mmaps instead: on unpin the kernel dirty-accounts
    /// them (seen on 6.8: Dirty > MemTotal, every writer throttled until reboot).
    pub fn host_alloc(&self, bytes: usize) -> Result<&'static mut [u8]> {
        let mut p: *mut std::ffi::c_void = std::ptr::null_mut();
        let rc = unsafe { sys::cuMemHostAlloc(&mut p, bytes.max(1), 0) };
        if rc != sys::CUresult::CUDA_SUCCESS {
            bail!("cuMemHostAlloc({bytes}) failed: {rc:?}");
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(p as *mut u8, bytes) })
    }

    pub fn sync(&self) -> Result<()> {
        self.stream.synchronize()?;
        self.stage_off.set(0);
        Ok(())
    }

    pub fn launch(&self, name: &str, grid: (u32, u32, u32), block: u32, args: &[A]) -> Result<()> {
        self.launch_smem(name, grid, block, 0, args)
    }

    pub fn launch_smem(&self, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        let f = self.funcs.get(name).ok_or_else(|| anyhow::anyhow!("no kernel {name}"))?;
        let cfg = LaunchConfig { grid_dim: grid, block_dim: (block, 1, 1), shared_mem_bytes: smem };
        let mut lb = self.stream.launch_builder(f);
        // the builder keeps references, so the values must outlive launch()
        let (mut ps, mut is, mut fs) = (Vec::new(), Vec::new(), Vec::new());
        for a in args {
            match *a {
                A::P(p) => ps.push(p),
                A::I(i) => is.push(i),
                A::F(x) => fs.push(x),
            }
        }
        let (mut pi, mut ii, mut fi) = (0, 0, 0);
        for a in args {
            match a {
                A::P(_) => {
                    lb.arg(&ps[pi]);
                    pi += 1;
                }
                A::I(_) => {
                    lb.arg(&is[ii]);
                    ii += 1;
                }
                A::F(_) => {
                    lb.arg(&fs[fi]);
                    fi += 1;
                }
            }
        }
        unsafe { lb.launch(cfg)? };
        Ok(())
    }
}

/// attn_fa256 dynamic shared memory: Qs[64][264] + Ks[32][264] + Vt[256][40] halves
pub const FA256_SMEM: usize = (64 * 264 + 32 * 264 + 256 * 40) * 2;

/// A download landed in the staging arena (valid between a sync and the next).
pub struct Staged {
    p: *mut u8,
    bytes: usize,
}
impl Staged {
    pub fn copy_to<T: Copy>(&self, dst: &mut [T]) {
        let n = std::mem::size_of_val(dst).min(self.bytes);
        unsafe { std::ptr::copy_nonoverlapping(self.p, dst.as_mut_ptr() as *mut u8, n) };
    }
}

impl Dev {
    pub fn upload_w(&mut self, w: &ft_cpu::WMat) -> Result<GW> {
        let p = self.upload(w.data())?;
        Ok(GW { p, t: w.t, k: w.k, rows: w.rows })
    }

    /// Quantize X [n][k] (row stride ldx) to q8 blocks at `dst` ([n][k/32]).
    pub fn quant(&self, x: u64, ldx: usize, n: usize, k: usize, dst: u64) -> Result<()> {
        assert!(k % 32 == 0);
        self.launch("quant_q8", (k.div_ceil(256) as u32, n as u32, 1), 256, &[A::P(x), A::I(ldx as i32), A::P(dst), A::I(k as i32)])
    }

    /// Y (+)= W Q for q4_K / q6_K weights on q8 activations Q ([n][k/32]).
    pub fn mmq(&self, w: &GW, q: u64, y: u64, ldy: usize, n: usize, accumulate: bool) -> Result<()> {
        let name = match w.t {
            WType::Q4K => "mmq_q4k",
            WType::Q6K => "mmq_q6k",
            t => bail!("ft-gpu: no q8 matmul kernel for {t:?}"),
        };
        let grid = (w.rows.div_ceil(4) as u32, n.div_ceil(8) as u32, 1);
        self.launch(name, grid, 128, &[A::P(w.p), A::P(q), A::P(y), A::I(ldy as i32), A::I(w.k as i32), A::I(w.rows as i32), A::I(n as i32), A::I(accumulate as i32)])
    }

    /// Y[t][r] (+)= sum_c W[r][c] X[t][c] for t < n. Quantized weights go
    /// through int8 activations (dp4a); float weights through f32.
    pub fn mm(&self, w: &GW, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, accumulate: bool) -> Result<()> {
        // prefill-sized batches: tensor-core tiles (weights dequantized once
        // per 64 tokens instead of once per 8)
        if n >= mmt_min() && w.k % 256 == 0 && x % 16 == 0 && ldx % 4 == 0 {
            let name = match w.t {
                WType::Q4K => Some("mmt_q4k"),
                WType::Q6K => Some("mmt_q6k"),
                WType::BF16 => Some("mmt_bf16"),
                WType::F32 => Some("mmt_f32"),
                _ => None,
            };
            if let Some(name) = name {
                return self.launch(
                    name,
                    (w.rows.div_ceil(64) as u32, n.div_ceil(64) as u32, 1),
                    128,
                    &[A::P(w.p), A::P(0), A::P(0), A::P(0), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(w.k as i32), A::I(w.rows as i32), A::I(n as i32), A::I(accumulate as i32)],
                );
            }
        }
        if matches!(w.t, WType::Q4K | WType::Q6K) && std::env::var("FT_F32MM").is_err() {
            anyhow::ensure!(n * w.k / 32 * Q8B <= Q8_SCRATCH, "q8 scratch too small");
            self.quant(x, ldx, n, w.k, self.q8)?;
            return self.mmq(w, self.q8, y, ldy, n, accumulate);
        }
        // few rows over a long k: split each row's super-blocks across a
        // block's 4 warps, else one warp per row
        let kw = w.rows < 4096 && w.k >= 1024;
        let name = match (w.t, kw) {
            (WType::Q4K, false) => "mm_q4k",
            (WType::Q6K, false) => "mm_q6k",
            (WType::BF16, false) => "mm_bf16",
            (WType::F32, false) => "mm_f32",
            (WType::Q4K, true) => "mmkw_q4k",
            (WType::Q6K, true) => "mmkw_q6k",
            (WType::BF16, true) => "mmkw_bf16",
            (WType::F32, true) => "mmkw_f32",
            (t, _) => bail!("ft-gpu: no matmul kernel for {t:?}"),
        };
        assert!(w.k % 256 == 0, "k must be a multiple of 256");
        let grid = if kw { (w.rows as u32, n.div_ceil(8) as u32, 1) } else { (w.rows.div_ceil(4) as u32, n.div_ceil(8) as u32, 1) };
        self.launch(
            name,
            grid,
            128,
            &[
                A::P(w.p),
                A::P(x),
                A::I(ldx as i32),
                A::P(y),
                A::I(ldy as i32),
                A::I(w.k as i32),
                A::I(w.rows as i32),
                A::I(n as i32),
                A::I(accumulate as i32),
            ],
        )
    }

    /// Grouped tensor-core product: group g multiplies weight `wptr[g]`
    /// (rows x k, type t) with up to 32 activation rows `xr[g*32..]` of X,
    /// writing Y rows `yr[g*32..]` (-1 = empty slot).
    #[allow(clippy::too_many_arguments)]
    pub fn grpt(&self, t: WType, wptr: u64, xr: u64, yr: u64, x: u64, ldx: usize, y: u64, ldy: usize, k: usize, rows: usize, groups: usize, ng: u64) -> Result<()> {
        anyhow::ensure!(ng == 0, "device-side group counts need unified memory");
        let name = match t {
            WType::Q4K => "grpt_q4k",
            WType::Q6K => "grpt_q6k",
            t => bail!("ft-gpu: no grouped tensor-core kernel for {t:?}"),
        };
        self.launch(
            name,
            (rows.div_ceil(64) as u32, 1, groups as u32),
            128,
            &[A::P(0), A::P(wptr), A::P(xr), A::P(yr), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(k as i32), A::I(rows as i32), A::I(0), A::I(0)],
        )
    }

    /// Decode-sized expert groups (8 slots each, see `grpt`): X has `xrows`
    /// rows; here the activations go through int8 (dp4a).
    #[allow(clippy::too_many_arguments)]
    /// Grouped matmul, `slots` per group (8: grp, 32: grpt); wptr2 != 0 runs
    /// a second matrix (y2) over the same groups.
    pub fn grpn(&self, t: WType, slots: usize, wptr: u64, wptr2: u64, xr: u64, yr: u64, x: u64, ldx: usize, y: u64, y2: u64, ldy: usize, k: usize, rows: usize, groups: usize, ng: u64) -> Result<()> {
        for (w, yy) in [(wptr, y), (wptr2, y2)] {
            if w == 0 {
                continue;
            }
            match slots {
                8 => self.grp(t, w, xr, yr, x, ldx, groups * 8, yy, ldy, k, rows, groups, ng)?,
                32 => self.grpt(t, w, xr, yr, x, ldx, yy, ldy, k, rows, groups, ng)?,
                _ => anyhow::bail!("grpn: {slots} slots per group"),
            }
        }
        Ok(())
    }

    pub fn grp(&self, t: WType, wptr: u64, xr: u64, yr: u64, x: u64, ldx: usize, xrows: usize, y: u64, ldy: usize, k: usize, rows: usize, groups: usize, ng: u64) -> Result<()> {
        anyhow::ensure!(ng == 0, "device-side group counts need unified memory");
        let name = match t {
            WType::Q4K => "grpq_q4k",
            WType::Q6K => "grpq_q6k",
            t => bail!("ft-gpu: no grouped kernel for {t:?}"),
        };
        anyhow::ensure!(xrows * k / 32 * Q8B <= Q8_SCRATCH, "q8 scratch too small");
        self.quant(x, ldx, xrows, k, self.q8)?;
        self.launch(name, (rows.div_ceil(4) as u32, groups as u32, 1), 128, &[A::P(wptr), A::P(xr), A::P(yr), A::P(self.q8), A::P(y), A::I(ldy as i32), A::I(k as i32), A::I(rows as i32)])
    }

    /// Discrete GPU: weights are copied to VRAM, experts cached.
    /// Independent-dispatch windows (one stream here: no-ops).
    pub fn par_begin(&self) {}
    pub fn par_end(&self) {}

    pub fn kprof_report(&self) -> String {
        String::new()
    }

    pub fn unified(&self) -> bool {
        false
    }

    /// Unified-memory backends map host weights in place; no-op here.
    pub fn map_host(&mut self, _base: &[u8], _ranges: &[std::ops::Range<usize>]) -> Result<()> {
        Ok(())
    }

    /// Device address of host bytes mapped by `map_host` (never, here).
    pub fn addr_of(&self, _data: &[u8]) -> Option<u64> {
        None
    }

    /// Launch shape of `attn_fa256` (grid, block, dynamic shared memory):
    /// one 128-thread block per (64-row query tile, KV head).
    pub fn fa_launch(&self, n_tiles: usize, _nh: usize, nkv: usize, _longest_run: usize) -> (&'static str, (u32, u32, u32), u32, u32) {
        ("attn_fa256", (n_tiles as u32, nkv as u32, 1), 128, FA256_SMEM as u32)
    }
}
