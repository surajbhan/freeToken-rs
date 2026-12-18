//! Metal device layer (Apple silicon, unified memory).
//!
//! Same contract as the CUDA layer: device memory is addressed by raw u64
//! GPU addresses (`MTLBuffer.gpuAddress`, kept resident by one residency
//! set), work is queued in order on one command buffer and runs on `sync`.
//! Kernel arguments are packed into a C struct passed with `setBytes`; the
//! kernels dereference the addresses directly (Metal 3 bindless pointers).
//!
//! Weights are not copied: `map_host` wraps the GGUF mmap in no-copy
//! buffers and `upload_w` / `addr_of` translate host slices into them.

use crate::{A, GW};
use anyhow::{bail, Context, Result};
use ft_cpu::WType;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_foundation::NSString;
use objc2_metal::{
    MTLBarrierScope, MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLCompileOptions,
    MTLComputeCommandEncoder, MTLComputePipelineState, MTLCreateSystemDefaultDevice, MTLDevice, MTLDispatchType, MTLLibrary,
    MTLResidencySet, MTLResidencySetDescriptor, MTLResourceOptions, MTLSize,
};
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::ptr::NonNull;

type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

/// No flash-attention shared-memory reservation on Metal (see `fa_launch`).
pub const FA256_SMEM: usize = 0;

/// partial sums of the split-k GEMMs (slices x tokens x rows floats)
const SPLITK_BYTES: usize = 64 << 20;
const STAGE_BYTES: usize = 96 << 20;
/// rows per threadgroup / threads of the mv_* GEMV kernels (MV_R * MV_NSG)

/// row groups per simdgroup of the quantized GEMV (kernels.metal mv_groups)
fn mv_groups(k: usize) -> usize {
    let nsb = k / 256;
    if nsb >= 4 { 1 } else { 4 / nsb }
}

pub struct Dev {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    pipes: HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>,
    rset: Retained<ProtocolObject<dyn MTLResidencySet>>,
    /// device allocations: gpu address -> (bytes, cpu address, buffer)
    allocs: BTreeMap<u64, (usize, usize, Buf)>,
    /// zero-copy host mappings: cpu address -> (bytes, gpu address, buffer)
    maps: BTreeMap<usize, (usize, u64, Buf)>,
    cur: RefCell<Option<(Retained<ProtocolObject<dyn MTLCommandBuffer>>, Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>)>>,
    stage_gpu: u64,
    stage: *mut u8,
    stage_off: Cell<usize>,
    /// staged downloads to copy out at the next sync: (stage cpu, dst, bytes)
    pending: RefCell<Vec<(usize, usize, usize)>>,
    pub allocated: usize,
    pub mapped: usize,
    /// explicit buffer barrier after every dispatch (FT_METAL_BARRIER=1)
    barrier: bool,
    /// FT_OLDMV=1: the simple one-row-per-simdgroup GEMV kernels
    old_mv: bool,
    /// smallest n for the simdgroup-matrix kernels (FT_SG_MIN)
    sg_min: usize,
    mv_rows: usize,
    mv_threads: u32,
    /// concurrent encoder (FT_METAL_CONC, default on) and the depth of open
    /// par windows (dispatches inside one need no ordering among themselves)
    conc: bool,
    par: Cell<u32>,
    /// big-n GEMM / grouped tiles of 2x2 simdgroups (FT_MMX=0 disables)
    mmx: bool,
    /// small-batch GEMM kernels up to this many tokens (FT_MMD)
    mmd: usize,
    /// deterministic split-k for few-tile long-k GEMMs (FT_SPLITK=0
    /// disables): slices store partial sums in `pk`, a reduce adds them in
    /// order. `sk_tg`: threadgroups to aim for (FT_SPLITK_TG)
    splitk: bool,
    sk_tg: usize,
    pk: u64,
    pk_floats: usize,
    /// next free float in `pk` inside a par window (concurrent split-k
    /// GEMMs there need separate partial buffers)
    pk_off: Cell<usize>,
    /// FT_KPROF=1: run every dispatch alone and total its GPU time per kernel
    kprof: Option<RefCell<HashMap<String, (u64, f64, usize)>>>,
    ktag: RefCell<String>,
    kbytes: Cell<usize>,
}

// The engine thread owns the Dev exclusively; Metal objects are thread-safe.
unsafe impl Send for Dev {}

fn ns_err(e: &objc2_foundation::NSError) -> String {
    e.localizedDescription().to_string()
}

impl Dev {
    pub fn new(_ordinal: usize) -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().context("no Metal device")?;
        let queue = device.newCommandQueue().context("newCommandQueue")?;
        // GEMV shape: rows per simdgroup, simdgroups per threadgroup
        let envn = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        let (mv_r, mv_nsg) = (envn("FT_MV_R", 2), envn("FT_MV_NSG", 2));
        let src = include_str!("kernels.metal").replace("#define MV_R 4\n", &format!("#define MV_R {mv_r}\n")).replace("#define MV_NSG 2\n", &format!("#define MV_NSG {mv_nsg}\n"));
        let src = NSString::from_str(&src);
        let opts = MTLCompileOptions::new();
        // FT_METAL_FASTMATH=1: relaxed math (approximate exp/div; measurably
        // worse perplexity on this model, so off by default)
        #[allow(deprecated)]
        opts.setFastMathEnabled(std::env::var("FT_METAL_FASTMATH").map_or(false, |v| v == "1"));
        let t = std::time::Instant::now();
        let lib = device.newLibraryWithSource_options_error(&src, Some(&opts)).map_err(|e| anyhow::anyhow!("Metal kernel compile failed:\n{}", ns_err(&e)))?;
        let mut pipes = HashMap::new();
        for name in lib.functionNames().iter() {
            let f = lib.newFunctionWithName(&name).context("newFunctionWithName")?;
            let p = device.newComputePipelineStateWithFunction_error(&f).map_err(|e| anyhow::anyhow!("pipeline {name}: {}", ns_err(&e)))?;
            pipes.insert(name.to_string(), p);
        }
        let desc = MTLResidencySetDescriptor::new();
        let rset = device.newResidencySetWithDescriptor_error(&desc).map_err(|e| anyhow::anyhow!("residency set: {}", ns_err(&e)))?;
        queue.addResidencySet(&rset);
        eprintln!(
            "ft-gpu metal: {} ({} kernels compiled in {:.1}s, working set {:.1} GB, max buffer {:.1} GB)",
            device.name(),
            pipes.len(),
            t.elapsed().as_secs_f64(),
            device.recommendedMaxWorkingSetSize() as f64 / 1e9,
            device.maxBufferLength() as f64 / 1e9
        );
        let mut d = Self {
            device,
            queue,
            pipes,
            rset,
            allocs: BTreeMap::new(),
            maps: BTreeMap::new(),
            cur: RefCell::new(None),
            stage_gpu: 0,
            stage: std::ptr::null_mut(),
            stage_off: Cell::new(0),
            pending: RefCell::new(Vec::new()),
            allocated: 0,
            mapped: 0,
            barrier: std::env::var("FT_METAL_BARRIER").map_or(false, |v| v == "1"),
            old_mv: std::env::var("FT_OLDMV").map_or(false, |v| v == "1"),
            conc: std::env::var("FT_METAL_CONC").map_or(true, |v| v != "0"),
            par: Cell::new(0),
            mmx: std::env::var("FT_MMX").map_or(true, |v| v != "0"),
            mmd: std::env::var("FT_MMD").ok().and_then(|v| v.parse().ok()).unwrap_or(16),
            splitk: std::env::var("FT_SPLITK").map_or(true, |v| v != "0"),
            sk_tg: envn("FT_SPLITK_TG", 320),
            pk: 0,
            pk_floats: SPLITK_BYTES / 4,
            pk_off: Cell::new(0),
            mv_rows: mv_r * mv_nsg,
            mv_threads: 32 * mv_nsg as u32,
            ktag: RefCell::new(String::new()),
            kbytes: Cell::new(0),
            kprof: std::env::var("FT_KPROF").ok().filter(|v| v == "1").map(|_| RefCell::new(HashMap::new())),
            sg_min: std::env::var("FT_SG_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(3),
        };
        d.stage_gpu = d.alloc(STAGE_BYTES)?;
        d.stage = d.cpu_of(d.stage_gpu, STAGE_BYTES)? as *mut u8;
        if d.splitk {
            d.pk = d.alloc(SPLITK_BYTES)?;
        }
        Ok(d)
    }

    /// Unified memory: weights are used in place, every expert is resident.
    pub fn unified(&self) -> bool {
        true
    }

    fn resident(&self, b: &Buf) {
        self.rset.addAllocation(ProtocolObject::from_ref(&**b));
        self.rset.commit();
    }

    /// Zeroed shared allocation of `bytes`, returned as its GPU address.
    pub fn alloc(&mut self, bytes: usize) -> Result<u64> {
        let len = bytes.max(16).div_ceil(256) * 256;
        let opts = MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
        let b = self.device.newBufferWithLength_options(len, opts).with_context(|| format!("Metal alloc of {bytes} bytes"))?;
        let cpu = b.contents().as_ptr() as usize;
        unsafe { std::ptr::write_bytes(cpu as *mut u8, 0, len) };
        let gpu = b.gpuAddress();
        self.resident(&b);
        self.allocs.insert(gpu, (len, cpu, b));
        self.allocated += bytes;
        Ok(gpu)
    }

    /// CPU address of device range [p, p+bytes) (shared storage).
    fn cpu_of(&self, p: u64, bytes: usize) -> Result<usize> {
        if let Some((&g, &(len, cpu, _))) = self.allocs.range(..=p).next_back() {
            if p + bytes as u64 <= g + len as u64 {
                return Ok(cpu + (p - g) as usize);
            }
        }
        bail!("address {p:#x} (+{bytes}) is not a device allocation")
    }

    /// Wrap the host mapping `base` in zero-copy buffers covering `ranges`
    /// (byte ranges of `base`, e.g. the GPU-side tensors); a range never
    /// straddles two buffers.
    pub fn map_host(&mut self, base: &[u8], ranges: &[std::ops::Range<usize>]) -> Result<()> {
        const PAGE: usize = 16384;
        let mut rs: Vec<std::ops::Range<usize>> = ranges.to_vec();
        rs.sort_by_key(|r| r.start);
        let max = (self.device.maxBufferLength() / PAGE * PAGE).min(16 << 30);
        let b0 = base.as_ptr() as usize;
        anyhow::ensure!(b0 % PAGE == 0, "host mapping not page aligned");
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for r in rs {
            let (a, e) = (r.start / PAGE * PAGE, r.end.div_ceil(PAGE) * PAGE);
            match spans.last_mut() {
                // merge when the gap is small and the span stays under the cap
                Some(s) if a <= s.1 + (64 << 20) && e - s.0 <= max => s.1 = s.1.max(e),
                _ => spans.push((a, e)),
            }
        }
        for (a, e) in spans {
            anyhow::ensure!(e - a <= max, "tensor larger than the Metal buffer limit");
            let ptr = NonNull::new((b0 + a) as *mut c_void).unwrap();
            let opts = MTLResourceOptions::StorageModeShared | MTLResourceOptions::HazardTrackingModeUntracked;
            let b = unsafe { self.device.newBufferWithBytesNoCopy_length_options_deallocator(ptr, e - a, opts, None) }
                .with_context(|| format!("no-copy Metal buffer of {:.2} GB", (e - a) as f64 / 1e9))?;
            let gpu = b.gpuAddress();
            self.resident(&b);
            self.maps.insert(b0 + a, (e - a, gpu, b));
            self.mapped += e - a;
        }
        self.rset.requestResidency();
        Ok(())
    }

    /// GPU address of host bytes inside a `map_host` mapping.
    pub fn addr_of(&self, data: &[u8]) -> Option<u64> {
        let p = data.as_ptr() as usize;
        let (&c, &(len, gpu, _)) = self.maps.range(..=p).next_back()?;
        (p + data.len() <= c + len).then(|| gpu + (p - c) as u64)
    }

    fn encoder(&self) -> Retained<ProtocolObject<dyn MTLComputeCommandEncoder>> {
        let mut cur = self.cur.borrow_mut();
        if cur.is_none() {
            let cb = self.queue.commandBufferWithUnretainedReferences().expect("command buffer");
            // concurrent dispatch: ordering comes from the buffer barrier after
            // every dispatch outside a par_begin/par_end window
            let enc = if self.conc {
                cb.computeCommandEncoderWithDispatchType(MTLDispatchType::Concurrent).expect("compute encoder")
            } else {
                cb.computeCommandEncoder().expect("compute encoder")
            };
            *cur = Some((cb, enc));
        }
        cur.as_ref().unwrap().1.clone()
    }

    pub fn launch(&self, name: &str, grid: (u32, u32, u32), block: u32, args: &[A]) -> Result<()> {
        self.launch_smem(name, grid, block, 0, args)
    }

    pub fn launch_smem(&self, name: &str, grid: (u32, u32, u32), block: u32, smem: u32, args: &[A]) -> Result<()> {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return Ok(());
        }
        let p = self.pipes.get(name).ok_or_else(|| anyhow::anyhow!("no Metal kernel {name}"))?;
        let maxt = p.maxTotalThreadsPerThreadgroup();
        anyhow::ensure!(block as usize <= maxt, "kernel {name}: {block} threads > pipeline limit {maxt}");
        // C struct layout: pointers 8-aligned, ints/floats 4
        let mut bytes: Vec<u8> = Vec::with_capacity(16 * args.len());
        for a in args {
            match *a {
                A::P(v) => {
                    while bytes.len() % 8 != 0 {
                        bytes.push(0);
                    }
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                A::I(v) => bytes.extend_from_slice(&v.to_le_bytes()),
                A::F(v) => bytes.extend_from_slice(&v.to_le_bytes()),
            }
        }
        while bytes.len() % 8 != 0 || bytes.is_empty() {
            bytes.push(0);
        }
        let enc = self.encoder();
        enc.setComputePipelineState(p);
        unsafe {
            enc.setBytes_length_atIndex(NonNull::new(bytes.as_ptr() as *mut c_void).unwrap(), bytes.len(), 0);
            if smem > 0 {
                enc.setThreadgroupMemoryLength_atIndex(smem as usize, 0);
            }
        }
        // per-token kernels with a column loop: split the columns over grid y
        // so a few tokens still fill the GPU (the kernels stride by grid y)
        let grid = match name {
            "hc_mean" | "hc_combine" | "moe_reduce" if grid.1 == 1 => (grid.0, (64 / grid.0).clamp(1, 8), grid.2),
            _ => grid,
        };
        let g = MTLSize { width: grid.0 as usize, height: grid.1 as usize, depth: grid.2 as usize };
        let b = MTLSize { width: block as usize, height: 1, depth: 1 };
        enc.dispatchThreadgroups_threadsPerThreadgroup(g, b);
        if self.barrier || (self.conc && self.par.get() == 0) {
            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
        }
        if let Some(kp) = &self.kprof {
            let (cb, enc) = self.cur.borrow_mut().take().unwrap();
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            let dt = cb.GPUEndTime() - cb.GPUStartTime();
            let mut m = kp.borrow_mut();
            let e = m.entry(format!("{name}{}", self.ktag.borrow())).or_insert((0, 0.0, 0));
            e.0 += 1;
            e.1 += dt;
            e.2 += self.kbytes.get();
        }
        Ok(())
    }

    /// FT_KPROF=1: GPU time per kernel since the last call (and reset).
    pub fn kprof_report(&self) -> String {
        let Some(kp) = &self.kprof else { return String::new() };
        let mut v: Vec<(String, (u64, f64, usize))> = kp.borrow_mut().drain().collect();
        v.sort_by(|a, b| b.1 .1.partial_cmp(&a.1 .1).unwrap());
        let tot: f64 = v.iter().map(|x| x.1 .1).sum();
        let mut out = format!("kprof: {:.1} ms GPU total\n", tot * 1e3);
        for (n, (c, t, b)) in v.iter().take(40) {
            let bw = if *b > 0 { format!("  {:.0} GB/s", *b as f64 / t / 1e9) } else { String::new() };
            out += &format!("  {n:<40} {c:>7} x {:>8.1} us = {:>8.2} ms ({:.1}%){bw}\n", t * 1e6 / *c as f64, t * 1e3, 100.0 * t / tot);
        }
        out
    }

    /// Open a window of mutually independent dispatches (no barriers between
    /// them); par_end orders everything after it.
    pub fn par_begin(&self) {
        if self.par.get() == 0 {
            self.pk_off.set(0);
        }
        self.par.set(self.par.get() + 1);
    }

    pub fn par_end(&self) {
        let p = self.par.get();
        assert!(p > 0, "par_end without par_begin");
        self.par.set(p - 1);
        if p == 1 && self.conc {
            if let Some((_, enc)) = self.cur.borrow().as_ref() {
                enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
            }
        }
    }

    /// Run everything queued and wait; staged downloads become readable.
    pub fn sync(&self) -> Result<()> {
        let cur = self.cur.borrow_mut().take();
        if let Some((cb, enc)) = cur {
            enc.endEncoding();
            cb.commit();
            cb.waitUntilCompleted();
            if cb.status() == MTLCommandBufferStatus::Error {
                bail!("Metal command buffer failed: {}", cb.error().map(|e| ns_err(&e)).unwrap_or_default());
            }
        }
        for (src, dst, n) in self.pending.borrow_mut().drain(..) {
            unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, n) };
        }
        self.stage_off.set(0);
        Ok(())
    }

    fn idle(&self) -> bool {
        self.cur.borrow().is_none()
    }

    /// Reserve `bytes` of the staging arena (syncing first when it is full).
    fn stage_take(&self, bytes: usize) -> Result<(usize, u64)> {
        let b = bytes.div_ceil(256) * 256;
        anyhow::ensure!(b <= STAGE_BYTES, "staging request of {bytes} bytes too large");
        if self.stage_off.get() + b > STAGE_BYTES {
            self.sync()?;
        }
        let o = self.stage_off.get();
        self.stage_off.set(o + b);
        Ok((self.stage as usize + o, self.stage_gpu + o as u64))
    }

    /// In-order device copy of `bytes` (multiple of 4).
    pub fn dtod(&self, dst: u64, src: u64, bytes: usize) -> Result<()> {
        if bytes == 0 {
            return Ok(());
        }
        anyhow::ensure!(bytes % 4 == 0 && dst % 4 == 0 && src % 4 == 0, "dtod needs 4-byte alignment");
        let words = bytes / 4;
        self.launch("copy_u32", (words.div_ceil(256 * 16) as u32, 1, 1), 256, &[A::P(dst), A::P(src), A::I(words as i32)])
    }

    /// In-order upload (the source may be dropped at once).
    pub fn put<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(src);
        let mut off = 0;
        while off < n {
            let c = (n - off).min(STAGE_BYTES / 2);
            let (cpu, gpu) = self.stage_take(c)?;
            unsafe { std::ptr::copy_nonoverlapping((src.as_ptr() as *const u8).add(off), cpu as *mut u8, c) };
            self.dtod(dst + off as u64, gpu, c.div_ceil(4) * 4)?;
            off += c;
        }
        Ok(())
    }

    /// Upload; direct when nothing is queued, else in order through staging.
    pub fn htod<T: Copy>(&self, dst: u64, src: &[T]) -> Result<()> {
        let n = std::mem::size_of_val(src);
        if n == 0 {
            return Ok(());
        }
        if self.idle() {
            let cpu = self.cpu_of(dst, n)?;
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr() as *const u8, cpu as *mut u8, n) };
            return Ok(());
        }
        self.put(dst, src)
    }

    pub fn upload<T: Copy>(&mut self, data: &[T]) -> Result<u64> {
        let p = self.alloc(std::mem::size_of_val(data))?;
        self.htod(p, data)?;
        Ok(p)
    }

    /// In-order download into the staging arena, readable after `sync()`.
    pub fn get(&self, src: u64, bytes: usize) -> Result<Staged> {
        let (cpu, gpu) = self.stage_take(bytes)?;
        self.dtod(gpu, src, bytes.div_ceil(4) * 4)?;
        Ok(Staged { p: cpu as *mut u8, bytes })
    }

    /// In-order download into `dst`; call `sync` before reading it.
    pub fn dtoh<T: Copy>(&self, src: u64, dst: &mut [T]) -> Result<()> {
        let n = std::mem::size_of_val(dst);
        let mut off = 0;
        while off < n {
            let c = (n - off).min(STAGE_BYTES / 2);
            let (cpu, gpu) = self.stage_take(c)?;
            self.dtod(gpu, src + off as u64, c.div_ceil(4) * 4)?;
            self.pending.borrow_mut().push((cpu, dst.as_mut_ptr() as usize + off, c));
            off += c;
        }
        Ok(())
    }

    /// Host allocations are ordinary memory on unified-memory machines.
    pub fn host_alloc(&self, bytes: usize) -> Result<&'static mut [u8]> {
        Ok(Box::leak(vec![0u8; bytes].into_boxed_slice()))
    }

    /// Weight matrix: in place when it lies in a `map_host` mapping.
    pub fn upload_w(&mut self, w: &ft_cpu::WMat) -> Result<GW> {
        let p = match self.addr_of(w.data()) {
            Some(p) => p,
            None => self.upload(w.data())?,
        };
        Ok(GW { p, t: w.t, k: w.k, rows: w.rows })
    }

    /// Y[t][r] (+)= sum_c W[r][c] X[t][c] for t < n (f32 activations).
    pub fn mm(&self, w: &GW, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, accumulate: bool) -> Result<()> {
        if self.kprof.is_some() {
            *self.ktag.borrow_mut() = format!(" {:?} {}x{} n{}", w.t, w.rows, w.k, n);
            self.kbytes.set(w.bytes());
        }
        let r = self.mm_(w, x, ldx, y, ldy, n, accumulate);
        self.ktag.borrow_mut().clear();
        self.kbytes.set(0);
        r
    }

    fn mm_(&self, w: &GW, x: u64, ldx: usize, y: u64, ldy: usize, n: usize, accumulate: bool) -> Result<()> {
        anyhow::ensure!(w.k % 256 == 0, "k must be a multiple of 256");
        let sfx = tsfx(w.t)?;
        // simdgroup-matrix tiles from a few tokens up (FT_SG_MIN, default 3)
        // (few-row matrices keep the split-k path for small batches: the
        // 64-row tiles would leave most of the GPU idle)
        // big n: 64x64 tiles of 2x2 simdgroups (FT_MMX=0: the older 64-row
        // tiles)
        // small batches (decode steps, FT_MMD = largest n, 0 disables):
        // register-fragment MMA for k-quants, k split over the simdgroups
        let quant = matches!(w.t, WType::Q4K | WType::Q6K);
        if n >= self.sg_min && n <= self.mmd && x % 16 == 0 && ldx % 4 == 0 && (quant || w.rows >= 1024) {
            let name = if quant { format!("mmr{}_{sfx}", if w.rows >= 4096 { 16 } else { 8 }) } else { format!("mmd_{sfx}") };
            let r = if quant && w.rows < 4096 { 8 } else { 16 };
            return self.launch(
                &name,
                (w.rows.div_ceil(r) as u32, n.div_ceil(8) as u32, 1),
                128,
                &[A::P(w.p), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(w.k as i32), A::I(w.rows as i32), A::I(n as i32), A::I(accumulate as i32)],
            );
        }
        // few 64x64 output tiles over a long k (router, hyper-connection and
        // gate projections: a few hundred rows): one threadgroup per tile
        // would walk all of k alone, so slices of k go to separate
        // threadgroups and a reduce adds them in order
        if n > 16 && x % 16 == 0 && ldx % 4 == 0 && self.splitk && w.k >= 1024 {
            let tiles = w.rows.div_ceil(64) * n.div_ceil(64);
            let nch = w.k / 64;
            if tiles < 160 {
                let mut ks = (self.sk_tg / tiles).clamp(1, nch / 2);
                let off = if self.par.get() > 0 { self.pk_off.get() } else { 0 };
                while ks > 1 && off + ks * n * w.rows > self.pk_floats {
                    ks /= 2;
                }
                if ks > 1 {
                    let per = nch.div_ceil(ks);
                    let ks = nch.div_ceil(per);
                    if self.par.get() > 0 {
                        self.pk_off.set(off + ks * n * w.rows);
                    }
                    let pk = self.pk + 4 * off as u64;
                    self.launch(
                        &format!("mmsk_{sfx}"),
                        (w.rows.div_ceil(64) as u32, n.div_ceil(64) as u32, ks as u32),
                        128,
                        &[A::P(w.p), A::P(x), A::I(ldx as i32), A::P(pk), A::I(w.k as i32), A::I(w.rows as i32), A::I(n as i32), A::I(per as i32)],
                    )?;
                    if self.par.get() > 0 {
                        // inside a par window the slices must still precede the reduce
                        if let Some((_, enc)) = self.cur.borrow().as_ref() {
                            enc.memoryBarrierWithScope(MTLBarrierScope::Buffers);
                        }
                    }
                    return self.launch(
                        "splitk_reduce",
                        (w.rows.div_ceil(256) as u32, n as u32, 1),
                        256,
                        &[A::P(pk), A::P(y), A::I(ldy as i32), A::I(w.rows as i32), A::I(n as i32), A::I(ks as i32), A::I(accumulate as i32)],
                    );
                }
            }
        }
        if n > 64 && x % 16 == 0 && ldx % 4 == 0 && self.mmx {
            return self.launch(
                &format!("mmx_{sfx}"),
                (w.rows.div_ceil(64) as u32, n.div_ceil(64) as u32, 1),
                128,
                &[A::P(w.p), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(w.k as i32), A::I(w.rows as i32), A::I(n as i32), A::I(accumulate as i32)],
            );
        }
        if n >= self.sg_min && (w.rows >= 1024 || n > 16) && x % 16 == 0 && ldx % 4 == 0 {
            let tt = if n > 16 { 64 } else { 8 };
            return self.launch(
                &format!("mms{tt}_{sfx}"),
                (w.rows.div_ceil(64) as u32, n.div_ceil(tt) as u32, 1),
                128,
                &[A::P(w.p), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(w.k as i32), A::I(w.rows as i32), A::I(n as i32), A::I(accumulate as i32)],
            );
        }
        if matches!(w.t, WType::Q4K | WType::Q6K) && !self.old_mv {
            // MV_R rows per simdgroup, MV_NSG simdgroups per threadgroup
            return self.launch(
                &format!("mv_{sfx}"),
                (w.rows.div_ceil(self.mv_rows * mv_groups(w.k)) as u32, n.div_ceil(8) as u32, 1),
                self.mv_threads,
                &[A::P(w.p), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(w.k as i32), A::I(w.rows as i32), A::I(n as i32), A::I(accumulate as i32)],
            );
        }
        if matches!(w.t, WType::BF16 | WType::F32) && !self.old_mv {
            // few rows over a long k: the 4 simdgroups split k
            let ks = w.rows < 2048 && w.k >= 1024;
            let (name, grid, thr) = if ks {
                (format!("mvfk_{sfx}"), (w.rows.div_ceil(4) as u32, n.div_ceil(8) as u32, 1), 128)
            } else {
                (format!("mvf_{sfx}"), (w.rows.div_ceil(self.mv_rows) as u32, n.div_ceil(8) as u32, 1), self.mv_threads)
            };
            return self.launch(
                &name,
                grid,
                thr,
                &[A::P(w.p), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(w.k as i32), A::I(w.rows as i32), A::I(n as i32), A::I(accumulate as i32)],
            );
        }
        // few rows over a long k: split each row's super-blocks across the
        // block's 4 simdgroups, else one simdgroup per row
        let kw = w.rows < 4096 && w.k >= 1024;
        let (name, grid) = if kw {
            (format!("mmkw_{sfx}"), (w.rows as u32, n.div_ceil(8) as u32, 1))
        } else {
            (format!("mm_{sfx}"), (w.rows.div_ceil(4) as u32, n.div_ceil(8) as u32, 1))
        };
        self.launch(
            &name,
            grid,
            128,
            &[A::P(w.p), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(w.k as i32), A::I(w.rows as i32), A::I(n as i32), A::I(accumulate as i32)],
        )
    }

    /// Expert groups of 32 slots (prefill): group g multiplies weight
    /// `wptr[g]` with activation rows `xr[g*32..]` into Y rows `yr[g*32..]`.
    #[allow(clippy::too_many_arguments)]
    pub fn grpt(&self, t: WType, wptr: u64, xr: u64, yr: u64, x: u64, ldx: usize, y: u64, ldy: usize, k: usize, rows: usize, groups: usize, ng: u64) -> Result<()> {
        let name = if self.old_mv { format!("grp32_{}", tsfx(t)?) } else { format!("grps32_{}", tsfx(t)?) };
        if !self.old_mv {
            return self.launch(&name, (rows.div_ceil(64) as u32, groups as u32, 1), 128, &[A::P(wptr), A::P(xr), A::P(yr), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(k as i32), A::I(rows as i32), A::P(ng), A::P(0), A::P(0)]);
        }
        self.launch(&name, (rows.div_ceil(4) as u32, groups as u32, 1), 128, &[A::P(wptr), A::P(xr), A::P(yr), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(k as i32), A::I(rows as i32), A::P(ng), A::P(0), A::P(0)])
    }

    /// Expert groups of 8 slots (decode).
    #[allow(clippy::too_many_arguments)]
    /// Two matrices (gate, up) over the same groups and activations in one
    /// dispatch: y = w(x), y2 = w2(x).
    /// Grouped matmul with `slots` (8, 16 or 32) slots per group; with
    /// wptr2 != 0 a second matrix over the same groups (y2) in the same
    /// dispatch (gate + up).
    pub fn grpn(&self, t: WType, slots: usize, wptr: u64, wptr2: u64, xr: u64, yr: u64, x: u64, ldx: usize, y: u64, y2: u64, ldy: usize, k: usize, rows: usize, groups: usize, ng: u64) -> Result<()> {
        let (name, gx, thr) = match slots {
            8 => (format!("grpv_{}", tsfx(t)?), rows.div_ceil(self.mv_rows * mv_groups(k)), self.mv_threads),
            16 | 32 if self.mmx => (format!("grpx{slots}_{}", tsfx(t)?), rows.div_ceil(128), 128),
            16 | 32 => (format!("grps{slots}_{}", tsfx(t)?), rows.div_ceil(64), 128),
            _ => bail!("grpn: {slots} slots per group"),
        };
        let z = if wptr2 != 0 { 2 } else { 1 };
        self.launch(&name, (gx as u32, groups as u32, z), thr, &[A::P(wptr), A::P(xr), A::P(yr), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(k as i32), A::I(rows as i32), A::P(ng), A::P(wptr2), A::P(y2)])
    }

    pub fn grp(&self, t: WType, wptr: u64, xr: u64, yr: u64, x: u64, ldx: usize, _xrows: usize, y: u64, ldy: usize, k: usize, rows: usize, groups: usize, ng: u64) -> Result<()> {
        if !self.old_mv {
            let name = format!("grpv_{}", tsfx(t)?);
            return self.launch(&name, (rows.div_ceil(self.mv_rows * mv_groups(k)) as u32, groups as u32, 1), self.mv_threads, &[A::P(wptr), A::P(xr), A::P(yr), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(k as i32), A::I(rows as i32), A::P(ng), A::P(0), A::P(0)]);
        }
        let name = format!("grp8_{}", tsfx(t)?);
        self.launch(&name, (rows.div_ceil(4) as u32, groups as u32, 1), 128, &[A::P(wptr), A::P(xr), A::P(yr), A::P(x), A::I(ldx as i32), A::P(y), A::I(ldy as i32), A::I(k as i32), A::I(rows as i32), A::P(ng), A::P(0), A::P(0)])
    }

    /// Launch shape of `attn_fa256` here: one 256-thread threadgroup per
    /// (tile, query head, token of the tile).
    /// Flash attention kernel and launch shape: the simdgroup-matrix kernel
    /// (one threadgroup per tile x kv head) when tiles hold several tokens;
    /// for pure decode (one token per tile) or FT_FA_OLD=1 the per-head
    /// kernel, whose simdgroups split the keys (more parallel per token).
    pub fn fa_launch(&self, n_tiles: usize, nh: usize, nkv: usize, longest_run: usize) -> (&'static str, (u32, u32, u32), u32, u32) {
        if longest_run <= 1 || std::env::var("FT_FA_OLD").map_or(false, |v| v == "1") {
            let tpb = (64 / (nh / nkv).max(1)).max(1);
            return ("attn_fa256", (n_tiles as u32, nh as u32, tpb as u32), 256, 0);
        }
        ("attn_fa_mma", (n_tiles as u32, nkv as u32, 1), 512, 0)
    }
}

fn tsfx(t: WType) -> Result<&'static str> {
    Ok(match t {
        WType::Q4K => "q4k",
        WType::Q6K => "q6k",
        WType::BF16 => "bf16",
        WType::F32 => "f32",
        t => bail!("ft-gpu metal: no matmul kernel for {t:?}"),
    })
}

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
