//! Qwen4 MoE (`qwen4exp`) on one GPU + CPU: the dense path (hyper-
//! connection mixers, DeltaNet / gated attention, shared expert, router,
//! lm_head) runs on the GPU; routed experts run on the GPU when they are in
//! the VRAM expert cache and on the CPU (ft-cpu kernels over the mmap)
//! otherwise, overlapped with the GPU's cached-expert work. The cache is
//! refilled between steps from decayed routing frequencies.
//!
//! On unified memory (Metal) the GGUF mapping is device memory: all weights
//! are used in place and every routed expert runs on the GPU.
//!
//! Numerics mirror ft_llm::qwen4 (the CPU reference) / llama.cpp qwen4exp.

use crate::{Dev, A, GW};
use anyhow::{Context, Result};
use ft_cpu::{QAct, WMat, WType};
use ft_gguf::Gguf;
use ft_llm::qwen4::Config;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;

struct HcG {
    norm: u64,
    down: GW,
    up: GW,
    inject: bool,
}

struct LinG {
    qkvz: GW,
    ba: GW,
    conv: u64,
    dt_bias: u64,
    a: u64,
    norm: u64,
    out: GW,
}

struct AttnG {
    q: GW,
    k: GW,
    v: GW,
    o: GW,
    qn: u64,
    kn: u64,
    qsa: Option<QsaG>,
}

/// QSA indexer weights of one full-attention layer
struct QsaG {
    qp: GW,
    kp: GW,
    qn: u64,
    kn: u64,
}

/// QSA per-layer cache and step scratch
struct Qsa {
    /// [slot][max_pool][128] f16 pooled indexer keys, per QSA layer
    pooled: Vec<u64>,
    /// [slot][4][128] f32 raw keys of the last positions, per QSA layer
    ring: Vec<u64>,
    max_pool: usize,
    /// bitmap words per entry
    w: usize,
    /// pools kept per query (indexer_top_k / 4)
    top: usize,
    n_head: usize,
    qi_raw: u64,
    kr: u64,
    qi: u64,
    s: u64,
    bm: u64,
    l: u64,
    c: u64,
}

enum MixG {
    Lin(LinG),
    Attn(AttnG),
}

struct PleG {
    key: GW,
    value: GW,
    nk: u64,
    nq: u64,
    nc: u64,
    conv: u64,
}

/// Routed-expert weights of one layer on the host (mmap views).
struct ExpertsH {
    gate: WMat,
    up: WMat,
    down: WMat,
}

struct LayerG {
    hc_attn: HcG,
    hc_ffn: HcG,
    mix: MixG,
    router: GW,
    sh_gate: GW,
    sh_up: GW,
    sh_down: GW,
    sh_inp: GW,
    ple: Option<PleG>,
    eh: ExpertsH,
    /// down projection type of this layer's experts (q4_K or q6_K)
    down_t: WType,
    /// index into the per-kind state arrays
    sub: usize,
}

/// Scratch buffers sized for `cap` tokens per step.
/// key splits of attn_fd (kernels.metal FD_NS)
const FD_NS: usize = 16;

struct Scratch {
    cap: usize,
    emb: u64,
    pemb: u64,
    res: u64,
    xn: u64,
    li: u64,
    lo: u64,
    inj: u64,
    gate: u64,
    cur: u64,
    out: u64,
    big: u64,  // qkvz / Qf / ple key
    big2: u64, // conv output / ple G
    big3: u64, // ple NG
    ba: u64,
    decay: u64,
    beta: u64,
    o: u64,
    q: u64,
    kx: u64,
    vx: u64,
    val: u64,
    logits_r: u64,
    shg: u64,
    shgu: u64, // [cap][2*ffs]
    sha: u64,
    sh: u64,
    // expert pairs (cap * topk)
    gp: u64,
    up: u64,
    ap: u64,
    yp: u64,
    wg: u64,
    wu: u64,
    wd: u64,
    xrow: u64,
    prow: u64,
    g_x: u64,
    g_c: u64,
    g_p: u64,
    cpu_y: u64,
    cpu_i: u64,
    pidx: u64,
    pw: u64,
    /// GPU routing (unified memory): selected expert per pair, group count
    sel: u64,
    ngd: u64,
    rk: u64,
    // per-entry metadata
    slot: u64,
    pos: u64,
    runs: u64,
    /// attention tiles: (first entry, count) of up to 64/G entries of one sequence
    tiles: u64,
    /// flash-decoding partials (Metal): [max_batch][n_kv][FD_NS][16 + 8*256]
    fdp: u64,
    // head
    hsel: u64,
    logits: u64,
}

pub struct ExpertCache {
    /// unified memory: per layer (gate, up, down) base address of the routed
    /// expert tensors in the mapping and (gate/up, down) bytes per expert
    direct: Vec<([u64; 3], [u64; 2])>,
    slot_bytes: usize,
    gate_off: usize,
    up_off: usize,
    down_off: usize,
    base: u64,
    /// (layer, expert) -> slot
    map: Vec<Vec<i32>>,
    /// slot -> (layer, expert)
    owner: Vec<(usize, usize)>,
    /// decayed routing frequency per (layer, expert)
    freq: Vec<Vec<f32>>,
    pub hits: u64,
    pub misses: u64,
    pub admit_per_step: usize,
    /// prefill: VRAM staging slots for uncached experts streamed over PCIe
    /// (DMA from the page-locked mmap) instead of computed on the CPU
    stream_base: u64,
    pub stream_slots: usize,
    pub streamed: u64,
    /// cost model for the split: CPU seconds per (token, expert) pair
    /// (EMA of measurements) and PCIe seconds per expert
    cpu_pair_s: f64,
    pcie_exp_s: f64,
}

/// A sequence-state checkpoint of one slot (see `Qwen4Gpu::snapshot`).
pub struct SlotSnap {
    pub len: usize,
    prev: Vec<i64>,
    data: Vec<u8>,
}

impl SlotSnap {
    pub fn bytes(&self) -> usize {
        self.data.len()
    }
}

pub struct Qwen4Gpu {
    pub cfg: Config,
    dev: Dev,
    _g: Arc<Gguf>,
    embd: WMat,
    ple_table: Option<WMat>,
    layers: Vec<LayerG>,
    hc_head: HcG,
    lm_head: GW,
    inv_freq: u64,
    // per-slot state
    cstate: Vec<u64>,
    sstate: Vec<u64>,
    kc: Vec<u64>,
    vc: Vec<u64>,
    ksc: Vec<u64>,
    vsc: Vec<u64>,
    pub kv_q4: bool,
    tq_signs: u64,
    ple_hist: u64,
    pub pos: Vec<usize>,
    prev: Vec<Vec<i64>>,
    pub max_batch: usize,
    pub max_seq: usize,
    sc: Scratch,
    qsa: Option<Qsa>,
    /// runtime attention switches (initialised from FT_FA_MIN / FT_QSA)
    pub fa_min: usize,
    pub qsa_enabled: bool,
    pub cache: ExpertCache,
    pub prof: [f64; 4],
    gprof_on: bool,
    /// GQA flash-decoding for pure-decode steps (FT_FD=0 disables)
    fd: bool,
    gprof: std::cell::RefCell<[f64; 12]>,
    /// debug: when Some, the residual [n][hc*h] after every mixer and MoE
    pub dump: std::cell::RefCell<Option<Vec<Vec<f32>>>>,
}

/// FT_FA_MIN: smallest single-sequence step that uses flash attention (0 = never)
fn fa_min() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("FT_FA_MIN").ok().and_then(|v| v.parse().ok()).map(|v: usize| if v == 0 { usize::MAX } else { v }).unwrap_or(16))
}

fn wmat(g: &Gguf, name: &str) -> Result<WMat> {
    let t = g.tensor(name)?;
    let wt = WType::from_ggml(t.ggml_type).with_context(|| name.to_string())?;
    let k = t.dims[0] as usize;
    let rows: usize = t.dims[1..].iter().product::<u64>() as usize;
    Ok(unsafe { WMat::new(wt, k, rows, g.tensor_data(name)?) })
}

fn vecf(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let w = wmat(g, name)?;
    let mut v = vec![0f32; w.k * w.rows];
    for r in 0..w.rows {
        w.row_f32(r, &mut v[r * w.k..(r + 1) * w.k]);
    }
    Ok(v)
}

impl Qwen4Gpu {
    /// `cache_gb`: VRAM for the routed-expert cache; `cap`: max tokens per step.
    pub fn load(g: Arc<Gguf>, ordinal: usize, max_batch: usize, max_seq: usize, cap: usize, cache_gb: f64) -> Result<Self> {
        let cfg = Config::from_gguf(&g)?;
        let mut dev = Dev::new(ordinal)?;
        let unified = dev.unified();
        if unified {
            // weights in place; the token-embedding and PLE tables are only
            // gathered on the host (unless the lm_head is tied to the former)
            let tied = !g.tensors.contains_key("output.weight");
            let host_only = |n: &str| n == "per_layer_token_embd.weight" || (n == "token_embd.weight" && !tied);
            let ranges: Vec<std::ops::Range<usize>> =
                g.tensors.keys().filter(|n| !host_only(n)).map(|n| g.range_of(g.tensor_data(n).unwrap())).collect();
            let t = std::time::Instant::now();
            dev.map_host(g.bytes(), &ranges)?;
            eprintln!("ft-gpu qwen4: {:.1} GB of weights mapped in place ({:.1}s)", dev.mapped as f64 / 1e9, t.elapsed().as_secs_f64());
        }
        // Routed experts go to page-locked anonymous memory (so prefill can
        // DMA them at full PCIe speed; the CPU computes from the same copy)
        // and their file pages are released, so RAM use stays ~the same.
        let exp_names: Vec<String> = (0..cfg.n_layer)
            .flat_map(|l| ["gate", "up", "down"].map(|k| format!("blk.{l}.ffn_{k}_exps.weight")))
            .collect();
        let exp_bytes: usize = exp_names.iter().map(|n| g.tensor_data(n).map_or(0, |d| d.len())).sum();
        let mem_avail = std::fs::read_to_string("/proc/meminfo")
            .ok()
            .and_then(|m| m.lines().find(|l| l.starts_with("MemAvailable:")).and_then(|l| l.split_whitespace().nth(1)?.parse::<usize>().ok()))
            .map_or(0, |kb| kb * 1024);
        let want_pin = !unified && std::env::var("FT_STREAM_SLOTS").map_or(true, |v| v != "0");
        let mut pinned: HashMap<String, &'static [u8]> = HashMap::new();
        if want_pin && mem_avail > exp_bytes + (6 << 30) {
            let t = std::time::Instant::now();
            for n in &exp_names {
                let src = g.tensor_data(n)?;
                let dst = dev.host_alloc(src.len())?;
                dst.par_chunks_mut(4 << 20).zip(src.par_chunks(4 << 20)).for_each(|(d, s)| d.copy_from_slice(s));
                g.release(src);
                pinned.insert(n.clone(), dst);
            }
            eprintln!("ft-gpu qwen4: experts copied to {:.1} GB of pinned RAM in {:.1}s", exp_bytes as f64 / 1e9, t.elapsed().as_secs_f64());
        } else if want_pin {
            eprintln!(
                "ft-gpu qwen4: not enough free RAM to pin experts ({:.1} GB needed, {:.1} GB available); prefill streaming off",
                (exp_bytes + (6 << 30)) as f64 / 1e9,
                mem_avail as f64 / 1e9
            );
        }
        if std::env::var("FT_PREFAULT").map_or(true, |v| v != "0") {
            let t = std::time::Instant::now();
            let skip: Vec<_> = pinned.keys().map(|n| g.range_of(g.tensor_data(n).unwrap())).collect();
            let b = g.prefault_skip(&skip);
            eprintln!("ft-gpu qwen4: prefaulted {:.1} GB of weights into RAM in {:.1}s", b as f64 / 1e9, t.elapsed().as_secs_f64());
        }
        let ewmat = |n: &str| -> Result<WMat> {
            let w = wmat(&g, n)?;
            Ok(match pinned.get(n) {
                Some(d) => unsafe { WMat::new(w.t, w.k, w.rows, d) },
                None => w,
            })
        };
        let up_w = |dev: &mut Dev, n: &str| -> Result<GW> { dev.upload_w(&wmat(&g, n)?) };
        let up_f = |dev: &mut Dev, n: &str| -> Result<u64> { dev.upload(&vecf(&g, n)?) };
        let hc = |dev: &mut Dev, norm: &str, down: &str, di: &str, up: &str| -> Result<HcG> {
            let (down, inject) = if !di.is_empty() && g.tensors.contains_key(di) {
                (dev.upload_w(&wmat(&g, di)?)?, true)
            } else {
                (dev.upload_w(&wmat(&g, down)?)?, false)
            };
            Ok(HcG { norm: dev.upload(&vecf(&g, norm)?)?, down, up: dev.upload_w(&wmat(&g, up)?)?, inject })
        };
        // QSA: pools of 4 cells (compress ratio), indexer heads of 128
        let qsa_heads = g.arch_u64("attention.indexer.head_count").unwrap_or(0) as usize;
        let qsa_on = qsa_heads > 0
            && g.arch_u64("attention.indexer.key_length").unwrap_or(0) == 128
            && cfg.idx_top_k % 4 == 0
            && std::env::var("FT_QSA").map_or(true, |v| v != "0");
        let mut layers = Vec::new();
        let (mut n_lin, mut n_attn) = (0, 0);
        for l in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let (mix, sub) = if cfg.is_attn(l) {
                n_attn += 1;
                (
                    MixG::Attn(AttnG {
                        q: up_w(&mut dev, &p("attn_q.weight"))?,
                        k: up_w(&mut dev, &p("attn_k.weight"))?,
                        v: up_w(&mut dev, &p("attn_v.weight"))?,
                        o: up_w(&mut dev, &p("attn_output.weight"))?,
                        qn: up_f(&mut dev, &p("attn_q_norm.weight"))?,
                        kn: up_f(&mut dev, &p("attn_k_norm.weight"))?,
                        qsa: if qsa_on && g.tensors.contains_key(&p("indexer.q_proj.weight")) {
                            Some(QsaG {
                                qp: up_w(&mut dev, &p("indexer.q_proj.weight"))?,
                                kp: up_w(&mut dev, &p("indexer.k_proj.weight"))?,
                                qn: up_f(&mut dev, &p("indexer.q_norm.weight"))?,
                                kn: up_f(&mut dev, &p("indexer.k_norm.weight"))?,
                            })
                        } else {
                            None
                        },
                    }),
                    n_attn - 1,
                )
            } else {
                n_lin += 1;
                (
                    MixG::Lin(LinG {
                        qkvz: up_w(&mut dev, &p("attn_qkv_gate.weight"))?,
                        ba: up_w(&mut dev, &p("ssm_beta_alpha.weight"))?,
                        conv: up_f(&mut dev, &p("ssm_conv1d.weight"))?,
                        dt_bias: up_f(&mut dev, &p("ssm_dt.bias"))?,
                        a: up_f(&mut dev, &p("ssm_a"))?,
                        norm: up_f(&mut dev, &p("ssm_norm.weight"))?,
                        out: up_w(&mut dev, &p("ssm_out.weight"))?,
                    }),
                    n_lin - 1,
                )
            };
            let ple = if cfg.ple_layer == Some(l) {
                Some(PleG {
                    key: up_w(&mut dev, &p("ple_key.weight"))?,
                    value: up_w(&mut dev, &p("ple_value.weight"))?,
                    nk: up_f(&mut dev, &p("ple_norm_key.weight"))?,
                    nq: up_f(&mut dev, &p("ple_norm_query.weight"))?,
                    nc: up_f(&mut dev, &p("ple_norm_conv.weight"))?,
                    conv: up_f(&mut dev, &p("ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            let sh_inp_v = vecf(&g, &p("ffn_gate_inp_shexp.weight"))?;
            let sh_inp = GW { p: dev.upload(&sh_inp_v)?, t: WType::F32, k: cfg.hidden, rows: 1 };
            let eh = ExpertsH {
                gate: ewmat(&p("ffn_gate_exps.weight"))?,
                up: ewmat(&p("ffn_up_exps.weight"))?,
                down: ewmat(&p("ffn_down_exps.weight"))?,
            };
            anyhow::ensure!(eh.gate.t == WType::Q4K && eh.up.t == WType::Q4K, "expert gate/up must be q4_K");
            anyhow::ensure!(matches!(eh.down.t, WType::Q4K | WType::Q6K), "expert down must be q4_K/q6_K");
            let down_t = eh.down.t;
            layers.push(LayerG {
                hc_attn: hc(&mut dev, &p("hc_attn_norm.weight"), &p("hc_attn_down.weight"), &p("hc_attn_down_inject.weight"), &p("hc_attn_up.weight"))?,
                hc_ffn: hc(&mut dev, &p("hc_ffn_norm.weight"), &p("hc_ffn_down.weight"), &p("hc_ffn_down_inject.weight"), &p("hc_ffn_up.weight"))?,
                mix,
                router: up_w(&mut dev, &p("ffn_gate_inp.weight"))?,
                sh_gate: up_w(&mut dev, &p("ffn_gate_shexp.weight"))?,
                sh_up: up_w(&mut dev, &p("ffn_up_shexp.weight"))?,
                sh_down: up_w(&mut dev, &p("ffn_down_shexp.weight"))?,
                sh_inp,
                ple,
                eh,
                down_t,
                sub,
            });
        }
        let hc_head = hc(&mut dev, "output_hc_norm.weight", "output_hc_down.weight", "", "output_hc_up.weight")?;
        let lm_head = up_w(&mut dev, if g.tensors.contains_key("output.weight") { "output.weight" } else { "token_embd.weight" })?;
        let inv: Vec<f32> = (0..cfg.n_rot / 2).map(|i| cfg.rope_base.powf(-2.0 * i as f32 / cfg.n_rot as f32)).collect();
        let inv_freq = dev.upload(&inv)?;
        let dense_bytes = dev.allocated;

        // per-slot state
        let cd = 2 * cfg.d_state * cfg.n_kh + cfg.d_inner;
        let dv = cfg.d_inner / cfg.n_vh;
        let mut cstate = Vec::new();
        let mut sstate = Vec::new();
        for _ in 0..n_lin {
            cstate.push(dev.alloc(max_batch * (cfg.conv_k - 1) * cd * 4)?);
            sstate.push(dev.alloc(max_batch * cfg.n_vh * dv * cfg.d_state * 4)?);
        }
        // KV cache: f16, or TurboQuant 4-bit (rotated, 128 B codes + f16 scale
        // per head vector: 3.9x smaller). FT_KV=f16|q4
        let kv_q4 = cfg.head_dim == 256 && std::env::var("FT_KV").map_or(true, |v| v != "f16");
        let mut kc = Vec::new();
        let mut vc = Vec::new();
        let mut ksc = Vec::new();
        let mut vsc = Vec::new();
        let cells = max_batch * max_seq * cfg.n_kv;
        for _ in 0..n_attn {
            if kv_q4 {
                kc.push(dev.alloc(cells * 128)?);
                vc.push(dev.alloc(cells * 128)?);
                ksc.push(dev.alloc(cells * 2)?);
                vsc.push(dev.alloc(cells * 2)?);
            } else {
                kc.push(dev.alloc(cells * cfg.head_dim * 2)?);
                vc.push(dev.alloc(cells * cfg.head_dim * 2)?);
                ksc.push(0);
                vsc.push(0);
            }
        }
        eprintln!(
            "ft-gpu qwen4: KV cache {} {:.2} GB ({:.1} KB/token)",
            if kv_q4 { "turboquant-4bit" } else { "f16" },
            (n_attn * cells * if kv_q4 { 2 * 130 } else { 2 * cfg.head_dim * 2 }) as f64 / 1e9,
            (n_attn * cfg.n_kv * if kv_q4 { 2 * 130 } else { 2 * cfg.head_dim * 2 }) as f64 / 1e3
        );
        // fixed random signs of the rotation
        let mut rs = 0x9e3779b97f4a7c15u64;
        let signs: Vec<f32> = (0..256)
            .map(|_| {
                rs ^= rs << 13;
                rs ^= rs >> 7;
                rs ^= rs << 17;
                if rs & 1 == 1 { 1.0 } else { -1.0 }
            })
            .collect();
        let tq_signs = dev.upload(&signs)?;
        let n_qsa = layers.iter().filter(|l| matches!(&l.mix, MixG::Attn(a) if a.qsa.is_some())).count();
        let qsa = if n_qsa > 0 {
            let max_pool = max_seq / 4 + 1;
            let w = max_pool.div_ceil(32);
            let mut pooled = Vec::new();
            let mut ring = Vec::new();
            for _ in 0..n_attn {
                pooled.push(dev.alloc(max_batch * max_pool * 128 * 2)?);
                ring.push(dev.alloc(max_batch * 4 * 128 * 4)?);
            }
            Some(Qsa {
                pooled,
                ring,
                max_pool,
                w,
                top: cfg.idx_top_k / 4,
                n_head: qsa_heads,
                qi_raw: dev.alloc(cap * qsa_heads * 128 * 4)?,
                kr: dev.alloc(cap * 128 * 4)?,
                qi: dev.alloc(cap * qsa_heads * 128 * 4)?,
                s: dev.alloc(cap * max_pool * 4)?,
                bm: dev.alloc(cap * w * 4)?,
                l: dev.alloc(cap * max_pool * 4)?,
                c: dev.alloc(cap * 4)?,
            })
        } else {
            None
        };
        let hcd = cfg.hc * cfg.hidden;
        let ple_hist_len = (cfg.ple_conv_k.saturating_sub(1)) * cfg.ple_ngram;
        let ple_hist = dev.alloc(max_batch * ple_hist_len.max(1) * hcd * 4)?;

        // scratch
        let h = cfg.hidden;
        let topk = cfg.n_used;
        let (ff, ffs) = (cfg.n_ff_exp, cfg.n_ff_sh);
        let qkvz_w = cd + cfg.d_inner;
        let big_w = qkvz_w.max(2 * cfg.n_head * cfg.head_dim).max(hcd);
        let f = 4usize;
        let pc = cap * topk;
        // GPU routing groups leave gaps: up to pc + n_expert*32 activation rows
        let pcr = if unified { pc + cfg.n_expert * 32 } else { pc };
        let npg = if unified { pc + cfg.n_expert } else { pc };
        let mut a = |n: usize| dev.alloc(n * f);
        let sc = Scratch {
            cap,
            emb: a(cap * h)?,
            pemb: a(cap * h)?,
            res: a(cap * hcd)?,
            xn: a(cap * hcd)?,
            li: a(cap * (cfg.hc_lr + cfg.hc))?,
            lo: a(cap * cfg.hc_lr)?,
            inj: a(cap * cfg.hc)?,
            gate: a(cap * hcd)?,
            cur: a(cap * h)?,
            out: a(cap * h)?,
            big: a(cap * big_w)?,
            big2: a(cap * cd.max(hcd))?,
            big3: a(cap * hcd)?,
            ba: a(cap * 2 * cfg.n_vh)?,
            decay: a(cap * cfg.n_vh)?,
            beta: a(cap * cfg.n_vh)?,
            o: a(cap * cfg.d_inner.max(cfg.n_head * cfg.head_dim))?,
            q: a(cap * cfg.n_head * cfg.head_dim)?,
            kx: a(cap * cfg.n_kv * cfg.head_dim)?,
            vx: a(cap * cfg.n_kv * cfg.head_dim)?,
            val: a(cap * h)?,
            logits_r: a(cap * cfg.n_expert)?,
            shg: a(cap)?,
            shgu: a(cap * 2 * ffs)?,
            sha: a(cap * ffs)?,
            sh: a(cap * h)?,
            gp: a(pcr * ff)?,
            up: a(pcr * ff)?,
            ap: a(pcr * ff)?,
            yp: a(pc * h)?,
            wg: a(npg * 2)?,
            wu: a(npg * 2)?,
            wd: a(npg * 2)?,
            xrow: a(pc)?,
            prow: a(pc)?,
            g_x: a((8 * pc).max(32 * (cfg.n_expert + pc / 32 + 1)).max(pcr))?,
            g_c: a((8 * pc).max(32 * (cfg.n_expert + pc / 32 + 1)).max(pcr))?,
            g_p: a((8 * pc).max(32 * (cfg.n_expert + pc / 32 + 1)).max(pcr))?,
            cpu_y: a(pc * h)?,
            cpu_i: a(pc)?,
            pidx: a(pc)?,
            pw: a(pc)?,
            sel: a(pc)?,
            ngd: a(1)?,
            rk: a(pc)?,
            slot: a(cap)?,
            pos: a(cap)?,
            runs: a(3 * cap)?,
            tiles: a(2 * cap)?,
            fdp: a(max_batch * cfg.n_kv * FD_NS * (16 + 8 * 256))?,
            hsel: a(32 * hcd)?,
            logits: a(32 * cfg.vocab)?,
        };

        // routed-expert cache
        let e0 = &layers[0].eh;
        let gate_b = e0.gate.row_bytes() * ff;
        let down_b = layers.iter().map(|l| l.eh.down.row_bytes() * h).max().unwrap();
        let slot_bytes = (2 * gate_b + down_b + 255) / 256 * 256;
        let n_slots = if unified { 0 } else { ((cache_gb * 1e9) as usize / slot_bytes).min(cfg.n_layer * cfg.n_expert) };
        let direct: Vec<([u64; 3], [u64; 2])> = if unified {
            layers
                .iter()
                .map(|l| {
                    let a = |w: &WMat| dev.addr_of(w.data()).context("expert tensor not mapped");
                    Ok(([a(&l.eh.gate)?, a(&l.eh.up)?, a(&l.eh.down)?], [(l.eh.gate.row_bytes() * ff) as u64, (l.eh.down.row_bytes() * h) as u64]))
                })
                .collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        let base = dev.alloc(n_slots * slot_bytes)?;
        // page-lock the expert tensors (read-only mmap) for direct DMA, then
        // staging slots for prefill streaming
        let mut stream_slots: usize = if pinned.len() == exp_names.len() {
            std::env::var("FT_STREAM_SLOTS").ok().and_then(|v| v.parse().ok()).unwrap_or(64)
        } else {
            0
        };
        let mut stream_base = 0;
        let mut pcie_exp_s = 0.0;
        if stream_slots > 0 {
            stream_base = dev.alloc(stream_slots * slot_bytes)?;
            // measure PCIe cost per expert
            dev.sync()?;
            let t1 = std::time::Instant::now();
            let reps = stream_slots.min(32);
            for i in 0..reps {
                let eh = &layers[i % layers.len()].eh;
                let dst = stream_base + (i * slot_bytes) as u64;
                dev.htod(dst, eh.gate.rows_view(i * ff, ff).data())?;
                dev.htod(dst + gate_b as u64, eh.up.rows_view(i * ff, ff).data())?;
                dev.htod(dst + 2 * gate_b as u64, eh.down.rows_view(i * h, h).data())?;
            }
            dev.sync()?;
            pcie_exp_s = t1.elapsed().as_secs_f64() / reps as f64;
            eprintln!(
                "ft-gpu qwen4: {} prefill streaming slots, {:.2} ms/expert ({:.1} GB/s)",
                stream_slots,
                pcie_exp_s * 1e3,
                slot_bytes as f64 / pcie_exp_s / 1e9
            );
            if pcie_exp_s * 3.0e9 > slot_bytes as f64 {
                eprintln!("ft-gpu qwen4: PCIe too slow for streaming; off");
                stream_slots = 0;
            }
        }
        let cache = ExpertCache {
            direct,
            slot_bytes,
            gate_off: 0,
            up_off: gate_b,
            down_off: 2 * gate_b,
            base,
            map: vec![vec![-1; cfg.n_expert]; cfg.n_layer],
            owner: Vec::with_capacity(n_slots),
            freq: vec![vec![0.0; cfg.n_expert]; cfg.n_layer],
            hits: 0,
            misses: 0,
            admit_per_step: 4,
            stream_base,
            stream_slots,
            streamed: 0,
            cpu_pair_s: 15e-6,
            pcie_exp_s,
        };
        let embd = wmat(&g, "token_embd.weight")?;
        let ple_table = if cfg.ple_layer.is_some() { Some(wmat(&g, "per_layer_token_embd.weight")?) } else { None };
        let mut m = Self {
            dev,
            _g: g.clone(),
            embd,
            ple_table,
            layers,
            hc_head,
            lm_head,
            inv_freq,
            cstate,
            sstate,
            kc,
            vc,
            ksc,
            vsc,
            kv_q4,
            tq_signs,
            ple_hist,
            pos: vec![0; max_batch],
            prev: vec![vec![-1; cfg.ple_ngram.saturating_sub(1)]; max_batch],
            max_batch,
            max_seq,
            sc,
            qsa,
            fa_min: fa_min(),
            qsa_enabled: true,
            cache,
            prof: [0.0; 4],
            gprof_on: std::env::var("FT_GPROF").map_or(false, |v| v == "1"),
            fd: std::env::var("FT_FD").map_or(true, |v| v != "0"),
            dump: std::cell::RefCell::new(None),
            gprof: Default::default(),
            cfg,
        };
        // initial fill: an even share of every layer (round-robin over experts)
        let per_layer = n_slots / m.cfg.n_layer;
        let mut s = 0;
        for l in 0..m.cfg.n_layer {
            for e in 0..per_layer {
                m.place(s, l, e)?;
                s += 1;
            }
        }
        let mut l = 0;
        while s < n_slots {
            m.place(s, l, per_layer)?;
            s += 1;
            l += 1;
        }
        m.dev.sync()?;
        if unified {
            eprintln!("ft-gpu qwen4: unified memory, all {} routed experts resident; device allocations {:.2} GB", m.cfg.n_layer * m.cfg.n_expert, m.dev.allocated as f64 / 1e9);
            return Ok(m);
        }
        eprintln!(
            "ft-gpu qwen4: dense {:.2} GB, expert cache {} slots x {:.2} MB = {:.2} GB ({:.0}% of experts), total VRAM {:.2} GB",
            dense_bytes as f64 / 1e9,
            n_slots,
            slot_bytes as f64 / 1e6,
            (n_slots * slot_bytes) as f64 / 1e9,
            100.0 * n_slots as f64 / (m.cfg.n_layer * m.cfg.n_expert) as f64,
            m.dev.allocated as f64 / 1e9
        );
        Ok(m)
    }

    /// Copy expert (l, e) into cache slot s (evicting its owner).
    fn place(&mut self, s: usize, l: usize, e: usize) -> Result<()> {
        let c = &mut self.cache;
        if s < c.owner.len() {
            let (ol, oe) = c.owner[s];
            c.map[ol][oe] = -1;
            c.owner[s] = (l, e);
        } else {
            c.owner.push((l, e));
        }
        c.map[l][e] = s as i32;
        let (ff, h) = (self.cfg.n_ff_exp, self.cfg.hidden);
        let eh = &self.layers[l].eh;
        let dst = c.base + (s * c.slot_bytes) as u64;
        self.dev.htod(dst + c.gate_off as u64, eh.gate.rows_view(e * ff, ff).data())?;
        self.dev.htod(dst + c.up_off as u64, eh.up.rows_view(e * ff, ff).data())?;
        self.dev.htod(dst + c.down_off as u64, eh.down.rows_view(e * h, h).data())?;
        Ok(())
    }

    /// Between steps: swap in the hottest uncached experts for the coldest
    /// cached ones (bounded per step so admission never stalls decoding).
    fn rebalance(&mut self) -> Result<()> {
        let n = self.cache.admit_per_step;
        if n == 0 || self.cache.owner.is_empty() {
            return Ok(());
        }
        let mut hot: Vec<(f32, usize, usize)> = Vec::new();
        for (l, fr) in self.cache.freq.iter().enumerate() {
            for (e, &f) in fr.iter().enumerate() {
                if self.cache.map[l][e] < 0 && f > 0.0 {
                    hot.push((f, l, e));
                }
            }
        }
        if hot.is_empty() {
            return Ok(());
        }
        hot.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let mut cold: Vec<(f32, usize)> =
            self.cache.owner.iter().enumerate().map(|(s, &(l, e))| (self.cache.freq[l][e], s)).collect();
        cold.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        for i in 0..n.min(hot.len()).min(cold.len()) {
            let (fh, l, e) = hot[i];
            let (fc, s) = cold[i];
            if fh <= fc * 1.25 + 1e-3 {
                break;
            }
            self.place(s, l, e)?;
        }
        Ok(())
    }

    pub fn reset_slot(&mut self, s: usize) -> Result<()> {
        self.pos[s] = 0;
        self.prev[s].fill(-1);
        let c = &self.cfg;
        let cd = 2 * c.d_state * c.n_kh + c.d_inner;
        let dv = c.d_inner / c.n_vh;
        let zero = |dev: &Dev, p: u64, bytes: usize| -> Result<()> {
            let z = vec![0u8; bytes];
            dev.htod(p, &z)
        };
        for &p in &self.cstate {
            let b = (c.conv_k - 1) * cd * 4;
            zero(&self.dev, p + (s * b) as u64, b)?;
        }
        for &p in &self.sstate {
            let b = c.n_vh * dv * c.d_state * 4;
            zero(&self.dev, p + (s * b) as u64, b)?;
        }
        let hl = (c.ple_conv_k.saturating_sub(1)) * c.ple_ngram;
        let b = hl.max(1) * c.hc * c.hidden * 4;
        zero(&self.dev, self.ple_hist + (s * b) as u64, b)?;
        self.dev.sync()
    }

    /// Per-slot recurrent state regions (device pointer, bytes): conv and
    /// DeltaNet states, the PLE conv history and the QSA raw-key rings.
    /// KV cache and pooled indexer keys are position-indexed, so the cells
    /// below a sequence's length stay valid without being saved.
    fn slot_regions(&self, s: usize) -> Vec<(u64, usize)> {
        let c = &self.cfg;
        let cd = 2 * c.d_state * c.n_kh + c.d_inner;
        let dv = c.d_inner / c.n_vh;
        let mut r = Vec::new();
        for &p in &self.cstate {
            let b = (c.conv_k - 1) * cd * 4;
            r.push((p + (s * b) as u64, b));
        }
        for &p in &self.sstate {
            let b = c.n_vh * dv * c.d_state * 4;
            r.push((p + (s * b) as u64, b));
        }
        let hl = (c.ple_conv_k.saturating_sub(1)) * c.ple_ngram;
        let b = hl.max(1) * c.hc * c.hidden * 4;
        r.push((self.ple_hist + (s * b) as u64, b));
        if let Some(q) = &self.qsa {
            for &p in &q.ring {
                let b = 4 * 128 * 4;
                r.push((p + (s * b) as u64, b));
            }
        }
        r
    }

    /// Checkpoint a slot's sequence state at its current length (a few tens
    /// of MB: the recurrent states, not the KV cache).
    pub fn snapshot(&self, s: usize) -> Result<SlotSnap> {
        let regs = self.slot_regions(s);
        let mut data = vec![0u8; regs.iter().map(|r| r.1).sum()];
        let mut off = 0;
        for &(p, b) in &regs {
            self.dev.dtoh(p, &mut data[off..off + b])?;
            off += b;
        }
        self.dev.sync()?;
        Ok(SlotSnap { len: self.pos[s], prev: self.prev[s].clone(), data })
    }

    /// Roll slot `s` back to a checkpoint taken from the same slot: its KV
    /// cells below `snap.len` must not have been overwritten since.
    pub fn restore(&mut self, s: usize, snap: &SlotSnap) -> Result<()> {
        let regs = self.slot_regions(s);
        anyhow::ensure!(regs.iter().map(|r| r.1).sum::<usize>() == snap.data.len(), "snapshot layout mismatch");
        let mut off = 0;
        for &(p, b) in &regs {
            self.dev.htod(p, &snap.data[off..off + b])?;
            off += b;
        }
        self.pos[s] = snap.len;
        self.prev[s] = snap.prev.clone();
        self.dev.sync()
    }

    /// Position-indexed per-slot regions holding positions `[0, len)`: the
    /// KV cache cells and the pooled indexer keys, contiguous per slot.
    fn prefix_regions(&self, s: usize, len: usize) -> Vec<(u64, usize)> {
        let c = &self.cfg;
        let cell = if self.kv_q4 { 128 } else { c.head_dim * 2 };
        let (slot_cells, used) = (self.max_seq * c.n_kv, len * c.n_kv);
        let mut r = Vec::new();
        for i in 0..self.kc.len() {
            r.push((self.kc[i] + (s * slot_cells * cell) as u64, used * cell));
            r.push((self.vc[i] + (s * slot_cells * cell) as u64, used * cell));
            if self.kv_q4 {
                r.push((self.ksc[i] + (s * slot_cells * 2) as u64, used * 2));
                r.push((self.vsc[i] + (s * slot_cells * 2) as u64, used * 2));
            }
        }
        if let Some(q) = &self.qsa {
            let pools = len.div_ceil(4).min(q.max_pool);
            for &p in &q.pooled {
                r.push((p + (s * q.max_pool * 256) as u64, pools * 256));
            }
        }
        r
    }

    /// Tag of the slot-state layout: a blob exported by one engine imports
    /// only into an engine with the same tag (same model, KV format).
    fn layout_tag(&self) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        let mut mix = |v: u64| {
            h ^= v;
            h = h.wrapping_mul(0x100000001b3);
        };
        for (_, b) in self.slot_regions(0) {
            mix(b as u64);
        }
        for (_, b) in self.prefix_regions(0, 4) {
            mix(b as u64);
        }
        mix(self.prev.first().map_or(0, |p| p.len() as u64));
        h
    }

    /// Serialize slot `s`'s whole sequence state (recurrent states plus the
    /// KV cells of its `pos[s]` tokens) for the prompt cache: restorable
    /// into any slot of an engine with the same layout, also across
    /// restarts and context sizes.
    pub fn export_state(&self, s: usize) -> Result<Vec<u8>> {
        let len = self.pos[s];
        let regs: Vec<_> = self.slot_regions(s).into_iter().chain(self.prefix_regions(s, len)).collect();
        let prev = &self.prev[s];
        let body: usize = regs.iter().map(|r| r.1).sum();
        let mut out = Vec::with_capacity(32 + prev.len() * 8 + body);
        out.extend_from_slice(b"FTQ4");
        out.extend_from_slice(&self.layout_tag().to_le_bytes());
        out.extend_from_slice(&(len as u64).to_le_bytes());
        out.extend_from_slice(&(prev.len() as u32).to_le_bytes());
        for &p in prev {
            out.extend_from_slice(&p.to_le_bytes());
        }
        let head = out.len();
        out.resize(head + body, 0);
        let mut off = head;
        for &(p, b) in &regs {
            self.dev.dtoh(p, &mut out[off..off + b])?;
            off += b;
        }
        self.dev.sync()?;
        Ok(out)
    }

    /// Load a blob from `export_state` into slot `s`; returns its length.
    pub fn import_state(&mut self, s: usize, blob: &[u8]) -> Result<usize> {
        anyhow::ensure!(blob.len() >= 24 && &blob[..4] == b"FTQ4", "not a qwen4 state blob");
        let rd = |o: usize| u64::from_le_bytes(blob[o..o + 8].try_into().unwrap());
        anyhow::ensure!(rd(4) == self.layout_tag(), "state blob from a different model or KV format");
        let len = rd(12) as usize;
        anyhow::ensure!(len < self.max_seq, "cached prefix ({len} tokens) exceeds the context window ({})", self.max_seq);
        let np = u32::from_le_bytes(blob[20..24].try_into().unwrap()) as usize;
        let mut off = 24 + np * 8;
        anyhow::ensure!(blob.len() >= off, "truncated state blob");
        let prev: Vec<i64> = (0..np).map(|i| rd(24 + i * 8) as i64).collect();
        let regs: Vec<_> = self.slot_regions(s).into_iter().chain(self.prefix_regions(s, len)).collect();
        anyhow::ensure!(blob.len() == off + regs.iter().map(|r| r.1).sum::<usize>(), "state blob size mismatch");
        for &(p, b) in &regs {
            self.dev.htod(p, &blob[off..off + b])?;
            off += b;
        }
        self.dev.sync()?;
        self.pos[s] = len;
        self.prev[s] = prev;
        Ok(len)
    }

    fn ple_rows(&self, tok: u32, prev: &[i64]) -> Vec<usize> {
        let c = &self.cfg;
        let n_gram = c.ple_ngram;
        let mut ctx = vec![tok as i64; n_gram];
        let mut cut = false;
        for s in 1..n_gram {
            let t = if cut { -1 } else { prev[s - 1] };
            cut = cut || t < 0 || t == c.ple_eos;
            ctx[s] = if cut { c.ple_eos } else { t };
        }
        let nh = (n_gram - 1) * c.ple_per_gram;
        let mut rows = vec![0usize; nh];
        for n in 2..=n_gram {
            let mut mixed = (ctx[0] as u64).wrapping_mul(c.ple_mult[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(c.ple_mult[j]);
            }
            let base = (n - 2) * c.ple_per_gram;
            for gi in 0..c.ple_per_gram {
                let hh = base + gi;
                rows[hh] = (mixed % c.ple_voc[hh] + c.ple_off[hh]) as usize;
            }
        }
        rows
    }

    /// Debug: copy the residual of the step's `n` rows into `dump`.
    fn dump_res(&self, n: usize) -> Result<()> {
        if self.dump.borrow().is_none() {
            return Ok(());
        }
        let mut v = vec![0f32; n * self.cfg.hc * self.cfg.hidden];
        self.dev.dtoh(self.sc.res, &mut v)?;
        self.dev.sync()?;
        self.dump.borrow_mut().as_mut().unwrap().push(v);
        Ok(())
    }

    /// HC mix of `n` residual rows at `res` -> cur [n][h] (and inj [n][hc]).
    fn hc_mix(&self, w: &HcG, res: u64, n: usize, cur: u64) -> Result<()> {
        let c = &self.cfg;
        let s = &self.sc;
        let (h, hc, lr) = (c.hidden, c.hc, c.hc_lr);
        let hcd = hc * h;
        let d = &self.dev;
        d.launch("rmsnorm_g", ((n * hc) as u32, 1, 1), 256, &[A::P(res), A::I(h as i32), A::P(w.norm), A::P(s.xn), A::I(h as i32), A::I(h as i32), A::I(hc as i32), A::F(c.eps)])?;
        let ldli = w.down.rows;
        d.mm(&w.down, s.xn, hcd, s.li, ldli, n, false)?;
        d.launch("hc_lo", (n as u32, 1, 1), 256, &[A::P(s.li), A::I(ldli as i32), A::P(s.lo), A::P(s.inj), A::I(lr as i32), A::I(hc as i32), A::I(w.inject as i32), A::I(n as i32)])?;
        d.mm(&w.up, s.lo, lr, s.gate, hcd, n, false)?;
        d.launch("hc_mean", (n as u32, 1, 1), 256, &[A::P(s.xn), A::P(s.gate), A::P(cur), A::I(h as i32), A::I(hc as i32)])
    }

    /// One step over `entries` = (slot, token) — decode batch and/or prefill
    /// chunks (a slot's entries consecutive, in position order). Returns
    /// logits for entries with `want` set.
    pub fn forward(&mut self, entries: &[(usize, u32)], want: &[bool]) -> Result<Vec<Vec<f32>>> {
        let n = entries.len();
        anyhow::ensure!(n <= self.sc.cap, "step of {n} tokens exceeds capacity {}", self.sc.cap);
        let t_all = std::time::Instant::now();
        let mut tg = std::time::Instant::now();
        let c = self.cfg.clone();
        let (h, hc) = (c.hidden, c.hc);
        let hcd = h * hc;
        // positions, runs
        let mut pos = Vec::with_capacity(n);
        let mut next = self.pos.clone();
        for &(s, _) in entries {
            anyhow::ensure!(next[s] < self.max_seq, "sequence exceeds max_seq {}", self.max_seq);
            pos.push(next[s] as i32);
            next[s] += 1;
        }
        let mut runs: Vec<i32> = Vec::new();
        for (i, &(s, _)) in entries.iter().enumerate() {
            let nr = runs.len();
            if nr >= 3 && runs[nr - 3] == s as i32 {
                runs[nr - 1] += 1;
            } else {
                runs.extend_from_slice(&[s as i32, i as i32, 1]);
            }
        }
        let n_runs = runs.len() / 3;
        let max_pos = pos.iter().copied().max().unwrap_or(0) as usize;
        let tpb = (64 / (c.n_head / c.n_kv).max(1)).max(1);
        let mut tiles: Vec<i32> = Vec::new();
        let mut longest_run = 0;
        for r in runs.chunks(3) {
            let (start, len) = (r[1] as usize, r[2] as usize);
            longest_run = longest_run.max(len);
            for t0 in (0..len).step_by(tpb) {
                tiles.extend_from_slice(&[(start + t0) as i32, (len - t0).min(tpb) as i32]);
            }
        }
        let n_tiles = tiles.len() / 2;
        let slots: Vec<i32> = entries.iter().map(|&(s, _)| s as i32).collect();
        // host-side gathers: token embeddings and PLE rows
        let emb: Vec<f32> = entries
            .par_iter()
            .flat_map_iter(|&(_, t)| {
                let mut v = vec![0f32; h];
                self.embd.row_f32(t as usize, &mut v);
                v
            })
            .collect();
        let d = &self.dev;
        let s = &self.sc;
        d.put(s.emb, &emb)?;
        d.put(s.slot, &slots)?;
        d.put(s.pos, &pos)?;
        d.put(s.runs, &runs)?;
        d.put(s.tiles, &tiles)?;
        if let Some(tab) = &self.ple_table {
            let mut prev = self.prev.clone();
            let mut rows = Vec::with_capacity(n);
            for &(sl, t) in entries {
                rows.push(self.ple_rows(t, &prev[sl]));
                let pv = &mut prev[sl];
                pv.rotate_right(1);
                if !pv.is_empty() {
                    pv[0] = t as i64;
                }
            }
            self.prev = prev;
            let dd = c.ple_dim;
            let pe: Vec<f32> = rows
                .par_iter()
                .flat_map_iter(|r| {
                    let mut e = vec![0f32; r.len() * dd];
                    for (hh, &ri) in r.iter().enumerate() {
                        tab.row_f32(ri, &mut e[hh * dd..(hh + 1) * dd]);
                    }
                    e
                })
                .collect();
            self.dev.put(self.sc.pemb, &pe)?;
        }
        let d = &self.dev;
        let s = &self.sc;
        d.launch("hc_init", (n as u32, 1, 1), 256, &[A::P(s.emb), A::P(s.res), A::I(h as i32), A::I(hc as i32), A::I(n as i32)])?;

        let mut host_cur = vec![0f32; n * h];
        let mut host_logits = vec![0f32; n * c.n_expert];
        for li in 0..c.n_layer {
            let lw = &self.layers[li];
            let d = &self.dev;
            let s = &self.sc;
            if let Some(p) = &lw.ple {
                d.mm(&p.key, s.pemb, h, s.big, hcd, n, false)?;
                d.mm(&p.value, s.pemb, h, s.val, h, n, false)?;
                d.launch("ple_gate", (n as u32, 1, 1), 1024, &[A::P(s.big), A::P(s.res), A::P(s.val), A::P(p.nk), A::P(p.nq), A::P(p.nc), A::P(s.big2), A::P(s.big3), A::I(h as i32), A::I(hc as i32), A::F(c.eps)])?;
                d.launch("ple_conv", (hcd.div_ceil(256) as u32, n_runs as u32, 1), 256, &[A::P(s.big3), A::P(s.big2), A::P(s.res), A::P(s.runs), A::P(self.ple_hist), A::I(hcd as i32), A::P(p.conv), A::I(c.ple_conv_k as i32), A::I(c.ple_ngram as i32)])?;
            }
            // ---- token mixer
            self.mark(0, &mut tg);
            self.hc_mix(&lw.hc_attn, s.res, n, s.cur)?;
            self.mark(1, &mut tg);
            match &lw.mix {
                MixG::Lin(w) => self.linear_attn(w, lw.sub, n, n_runs)?,
                MixG::Attn(w) => self.full_attn(w, lw.sub, n, n_tiles, longest_run, max_pos)?,
            }
            d.launch("hc_combine", (n as u32, 1, 1), 256, &[A::P(s.res), A::P(s.out), A::P(s.inj), A::I(h as i32), A::I(hc as i32)])?;
            self.dump_res(n)?;
            let d = &self.dev;
            let s = &self.sc;
            // ---- MoE
            self.mark(if matches!(lw.mix, MixG::Lin(_)) { 2 } else { 3 }, &mut tg);
            self.hc_mix(&lw.hc_ffn, s.res, n, s.cur)?;
            self.mark(4, &mut tg);
            let t_moe = std::time::Instant::now();
            if !self.cache.direct.is_empty() {
                // unified memory: route and run every expert on the GPU, in order
                self.moe_gpu(li, n)?;
                self.mark(7, &mut tg);
                let d = &self.dev;
                let s = &self.sc;
                d.launch("hc_combine", (n as u32, 1, 1), 256, &[A::P(s.res), A::P(s.out), A::P(s.inj), A::I(h as i32), A::I(hc as i32)])?;
                self.dump_res(n)?;
                continue;
            }
            d.mm(&lw.router, s.cur, h, s.logits_r, c.n_expert, n, false)?;
            let st_l = d.get(s.logits_r, n * c.n_expert * 4)?;
            let st_c = d.get(s.cur, n * h * 4)?;
            // shared expert (queued; runs while the host routes)
            let ffs = c.n_ff_sh;
            d.mm(&lw.sh_inp, s.cur, h, s.shg, 1, n, false)?;
            d.mm(&lw.sh_gate, s.cur, h, s.shgu, 2 * ffs, n, false)?;
            d.mm(&lw.sh_up, s.cur, h, s.shgu + (ffs * 4) as u64, 2 * ffs, n, false)?;
            d.launch("swiglu", (n as u32, 1, 1), 256, &[A::P(s.shgu), A::P(s.shgu + (ffs * 4) as u64), A::I((2 * ffs) as i32), A::P(s.sha), A::I(ffs as i32), A::I(ffs as i32)])?;
            d.mm(&lw.sh_down, s.sha, ffs, s.sh, h, n, false)?;
            d.sync()?;
            st_l.copy_to(&mut host_logits[..n * c.n_expert]);
            st_c.copy_to(&mut host_cur[..n * h]);
            self.prof[1] += t_moe.elapsed().as_secs_f64();
            self.mark(5, &mut tg);
            self.moe(li, n, &host_logits, &host_cur)?;
            tg = std::time::Instant::now();
            let d = &self.dev;
            let s = &self.sc;
            d.launch("hc_combine", (n as u32, 1, 1), 256, &[A::P(s.res), A::P(s.out), A::P(s.inj), A::I(h as i32), A::I(hc as i32)])?;
            self.dump_res(n)?;
        }
        for (i, &(sl, _)) in entries.iter().enumerate() {
            self.pos[sl] = self.pos[sl].max(pos[i] as usize + 1);
        }
        // ---- head on the wanted rows, 32 at a time
        self.mark(4, &mut tg);
        let sel: Vec<i32> = (0..n).filter(|&i| want[i]).map(|i| i as i32).collect();
        let mut out = Vec::with_capacity(sel.len());
        for grp in sel.chunks(32) {
            let m = grp.len();
            let d = &self.dev;
            let s = &self.sc;
            d.put(s.xrow, grp)?;
            d.launch("gather_rows_f32", (m as u32, 1, 1), 256, &[A::P(s.res), A::P(s.xrow), A::P(s.hsel), A::I(hcd as i32)])?;
            self.hc_mix(&self.hc_head, s.hsel, m, s.cur)?;
            d.mm(&self.lm_head, s.cur, h, s.logits, c.vocab, m, false)?;
            let mut buf = vec![0f32; m * c.vocab];
            d.dtoh(s.logits, &mut buf)?;
            d.sync()?;
            for r in buf.chunks(c.vocab) {
                out.push(r.to_vec());
            }
        }
        self.dev.sync()?;
        self.mark(10, &mut tg);
        self.rebalance()?;
        self.mark(11, &mut tg);
        self.prof[0] += t_all.elapsed().as_secs_f64();
        Ok(out)
    }

    fn linear_attn(&self, w: &LinG, li: usize, n: usize, n_runs: usize) -> Result<()> {
        let c = &self.cfg;
        let d = &self.dev;
        let s = &self.sc;
        let cd = 2 * c.d_state * c.n_kh + c.d_inner;
        let qw = cd + c.d_inner;
        d.par_begin();
        d.mm(&w.qkvz, s.cur, c.hidden, s.big, qw, n, false)?;
        d.mm(&w.ba, s.cur, c.hidden, s.ba, 2 * c.n_vh, n, false)?;
        d.par_end();
        d.launch("gdn_conv", (cd.div_ceil(256) as u32, n_runs as u32, 1), 256, &[A::P(s.big), A::I(qw as i32), A::P(s.runs), A::P(self.cstate[li]), A::I(cd as i32), A::P(w.conv), A::I(c.conv_k as i32), A::P(s.big2)])?;
        d.launch("gdn_prep", (n as u32, 1, 1), 128, &[A::P(s.big2), A::I(cd as i32), A::I(c.n_kh as i32), A::I(c.d_state as i32), A::P(s.ba), A::I((2 * c.n_vh) as i32), A::I(c.n_vh as i32), A::P(w.dt_bias), A::P(w.a), A::P(s.decay), A::P(s.beta), A::F(c.eps)])?;
        anyhow::ensure!(c.d_state == 128 && c.d_inner / c.n_vh == 128, "gdn kernel is specialised for 128x128 heads");
        let rec_args = [A::P(s.big2), A::I(cd as i32), A::P(s.runs), A::P(self.sstate[li]), A::I(c.n_kh as i32), A::I(c.n_vh as i32), A::P(s.decay), A::P(s.beta), A::P(s.big + (cd * 4) as u64), A::I(qw as i32), A::P(w.norm), A::F(c.eps), A::P(s.o)];
        if cfg!(target_os = "macos") {
            // barrier-free recurrence, then the gated norm in parallel
            d.launch("gdn_rec_w2", ((n_runs * c.n_vh) as u32, 1, 1), 512, &rec_args)?;
            d.launch("gdn_out", (n as u32, c.n_vh as u32, 1), 128, &rec_args)?;
        } else {
            d.launch("gdn_rec_w", ((n_runs * c.n_vh) as u32, 1, 1), 512, &rec_args)?;
        }
        d.mm(&w.out, s.o, c.d_inner, s.out, c.hidden, n, false)
    }

    fn full_attn(&self, w: &AttnG, ai: usize, n: usize, n_tiles: usize, longest_run: usize, max_pos: usize) -> Result<()> {
        let c = &self.cfg;
        let d = &self.dev;
        let s = &self.sc;
        let (nh, nkv, hd) = (c.n_head, c.n_kv, c.head_dim);
        let ldq = 2 * nh * hd;
        d.par_begin();
        d.mm(&w.q, s.cur, c.hidden, s.big, ldq, n, false)?;
        d.mm(&w.k, s.cur, c.hidden, s.kx, nkv * hd, n, false)?;
        d.mm(&w.v, s.cur, c.hidden, s.vx, nkv * hd, n, false)?;
        d.par_end();
        anyhow::ensure!(hd == 256, "attention kernels assume head_dim 256");
        if self.kv_q4 {
            d.launch("attn_prep_tq", (n as u32, nh as u32, 1), 256, &[A::P(s.big), A::I(ldq as i32), A::P(s.kx), A::P(s.vx), A::I((nkv * hd) as i32), A::P(s.slot), A::P(s.pos), A::P(w.qn), A::P(w.kn), A::P(self.inv_freq), A::I(c.n_rot as i32), A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::F(c.eps), A::P(s.q), A::P(self.kc[ai]), A::P(self.ksc[ai]), A::P(self.vc[ai]), A::P(self.vsc[ai]), A::I(self.max_seq as i32), A::P(self.tq_signs)])?;
        } else {
        d.launch("attn_prep", (n as u32, nh as u32, 1), hd as u32, &[A::P(s.big), A::I(ldq as i32), A::P(s.kx), A::P(s.vx), A::I((nkv * hd) as i32), A::P(s.slot), A::P(s.pos), A::P(w.qn), A::P(w.kn), A::P(self.inv_freq), A::I(c.n_rot as i32), A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::F(c.eps), A::P(s.q), A::P(self.kc[ai]), A::P(self.vc[ai]), A::I(self.max_seq as i32)])?;
        }
        let fa_ok = 64 % (nh / nkv) == 0;
        // tensor-core flash attention; each query tile packs up to 64/G
        // consecutive tokens of one sequence x the G query heads of a KV head
        let (fa_name, fa_grid, fa_block, fa_smem) = d.fa_launch(n_tiles, nh, nkv, longest_run);
        // pure decode over the 4-bit cache (Metal): GQA flash-decoding (from
        // 4 sequences; fewer leave it too little parallelism)
        let fd = cfg!(target_os = "macos") && self.kv_q4 && self.fd && longest_run <= 1 && (4..=self.max_batch).contains(&n_tiles) && nh / nkv == 8;
        let fa = |l: u64, cnt: u64, bm: u64, w: usize, lmax: usize| -> Result<()> {
            if fd {
                d.launch("attn_fd", (n_tiles as u32, nkv as u32, FD_NS as u32), 32, &[A::P(s.q), A::P(self.kc[ai]), A::P(self.vc[ai]), A::P(s.slot), A::P(s.pos), A::I(nh as i32), A::I(nkv as i32), A::I(self.max_seq as i32), A::F(1.0 / (hd as f32).sqrt()), A::P(s.tiles), A::P(l), A::I(lmax as i32), A::P(cnt), A::P(bm), A::I(w as i32), A::P(self.ksc[ai]), A::P(self.vsc[ai]), A::P(s.fdp)])?;
                d.launch("attn_fd_comb", (n_tiles as u32, nh as u32, 1), 256, &[A::P(s.fdp), A::I(nh as i32), A::I(nkv as i32), A::P(s.tiles), A::P(s.o)])?;
                return d.launch("attn_unrot", (n as u32, nh as u32, 1), 256, &[A::P(s.o), A::P(s.big), A::I(ldq as i32), A::I(nh as i32), A::P(self.tq_signs)]);
            }
            d.launch_smem(fa_name, fa_grid, fa_block, fa_smem, &[A::P(s.q), A::P(self.kc[ai]), A::P(self.vc[ai]), A::P(s.slot), A::P(s.pos), A::I(n as i32), A::I(nh as i32), A::I(nkv as i32), A::I(self.max_seq as i32), A::F(1.0 / (hd as f32).sqrt()), A::P(s.big), A::I(ldq as i32), A::P(s.o), A::P(s.tiles), A::P(l), A::I(lmax as i32), A::P(cnt), A::P(bm), A::I(w as i32), A::P(self.ksc[ai]), A::P(self.vsc[ai])])?;
            if self.kv_q4 {
                d.launch("attn_unrot", (n as u32, nh as u32, 1), 256, &[A::P(s.o), A::P(s.big), A::I(ldq as i32), A::I(nh as i32), A::P(self.tq_signs)])?;
            }
            Ok(())
        };
        if let (Some(qw), Some(q), true) = (&w.qsa, &self.qsa, self.qsa_enabled) {
            // indexer: queries, pooled keys of completed pools, raw-key ring
            let nhi = q.n_head;
            d.mm(&qw.qp, s.cur, c.hidden, q.qi_raw, nhi * 128, n, false)?;
            d.mm(&qw.kp, s.cur, c.hidden, q.kr, 128, n, false)?;
            d.launch("qsa_prep", (n as u32, 1, 1), 128, &[A::P(q.qi_raw), A::P(q.kr), A::P(s.slot), A::P(s.pos), A::I(nhi as i32), A::P(qw.qn), A::P(qw.kn), A::P(self.inv_freq), A::I(c.n_rot as i32), A::F(c.eps), A::P(q.ring[ai]), A::P(q.qi), A::P(q.pooled[ai]), A::I(q.max_pool as i32)])?;
            d.launch("qsa_ring", (n as u32, 1, 1), 128, &[A::P(q.kr), A::P(s.slot), A::P(s.pos), A::I(n as i32), A::P(q.ring[ai])])?;
            let max_vis = (max_pos + 1) / 4;
            if max_vis > q.top && fa_ok {
                anyhow::ensure!(nhi == 4, "qsa_score assumes 4 indexer heads");
                d.launch("qsa_score", (n.div_ceil(8) as u32, max_vis.div_ceil(64) as u32, 1), 256, &[A::P(q.qi), A::P(q.pooled[ai]), A::P(s.slot), A::P(s.pos), A::I(n as i32), A::I(q.max_pool as i32), A::P(q.s), A::I(q.max_pool as i32)])?;
                d.launch("qsa_topk", (n as u32, 1, 1), 256, &[A::P(q.s), A::I(q.max_pool as i32), A::P(s.pos), A::I(q.top as i32), A::P(q.bm), A::I(q.w as i32)])?;
                d.launch("qsa_union", (n_tiles as u32, 1, 1), 256, &[A::P(q.bm), A::I(q.w as i32), A::P(s.tiles), A::P(q.l), A::I(q.max_pool as i32), A::P(q.c)])?;
                fa(q.l, q.c, q.bm, q.w, q.max_pool)?;
                return d.mm(&w.o, s.o, nh * hd, s.out, c.hidden, n, false);
            }
        }
        // any prompt chunk in the step: flash for all tiles (decode tokens get
        // single-token tiles); pure decode below the QSA budget: attn_fwd
        if (longest_run >= self.fa_min || self.kv_q4) && fa_ok {
            fa(0, 0, 0, 0, 0)?;
            return d.mm(&w.o, s.o, nh * hd, s.out, c.hidden, n, false);
        }
        anyhow::ensure!(!self.kv_q4, "quantized KV needs the flash path");
        d.launch("attn_fwd", (n as u32, nh as u32, 1), 256, &[A::P(s.q), A::P(self.kc[ai]), A::P(self.vc[ai]), A::P(s.slot), A::P(s.pos), A::I(nh as i32), A::I(nkv as i32), A::I(hd as i32), A::I(self.max_seq as i32), A::F(1.0 / (hd as f32).sqrt()), A::P(s.big), A::I(ldq as i32), A::P(s.o)])?;
        d.mm(&w.o, s.o, nh * hd, s.out, c.hidden, n, false)
    }

    /// Unified memory: shared expert, routing (softmax top-k), grouping by
    /// expert and the routed experts all on the GPU, reduced into `out`;
    /// nothing returns to the host.
    fn moe_gpu(&mut self, li: usize, n: usize) -> Result<()> {
        let c = &self.cfg;
        let (h, ff, topk, ne, ffs) = (c.hidden, c.n_ff_exp, c.n_used, c.n_expert, c.n_ff_sh);
        let d = &self.dev;
        let s = &self.sc;
        let lw = &self.layers[li];
        anyhow::ensure!(ne <= 1024 && topk <= 64, "GPU routing supports up to 1024 experts, top-64");
        // the shared expert and the routing chain are independent: run them
        // side by side in three windows
        d.par_begin();
        d.mm(&lw.router, s.cur, h, s.logits_r, ne, n, false)?;
        d.mm(&lw.sh_inp, s.cur, h, s.shg, 1, n, false)?;
        d.mm(&lw.sh_gate, s.cur, h, s.shgu, 2 * ffs, n, false)?;
        d.mm(&lw.sh_up, s.cur, h, s.shgu + (ffs * 4) as u64, 2 * ffs, n, false)?;
        d.par_end();
        d.par_begin();
        d.launch("swiglu", (n as u32, 1, 1), 256, &[A::P(s.shgu), A::P(s.shgu + (ffs * 4) as u64), A::I((2 * ffs) as i32), A::P(s.sha), A::I(ffs as i32), A::I(ffs as i32)])?;
        d.launch("moe_route", (n as u32, 1, 1), 256, &[A::P(s.logits_r), A::I(ne as i32), A::I(topk as i32), A::P(s.sel), A::P(s.pw), A::P(s.pidx)])?;
        d.par_end();
        let p = n * topk;
        // slots per expert group: GEMV-style 8 for a few tokens, then MMA
        // groups sized to the expected pairs per expert (less padding)
        let gs = if n < crate::mmt_min() {
            8
        } else if p >= 24 * ne {
            32
        } else {
            16
        };
        let gmax = p.div_ceil(gs) + ne.min(p);
        let (b, st) = self.cache.direct[li];
        d.par_begin();
        d.mm(&lw.sh_down, s.sha, ffs, s.sh, h, n, false)?;
        d.launch(
            "moe_group",
            (1, 1, 1),
            1024,
            &[A::P(s.sel), A::I(p as i32), A::I(ne as i32), A::I(gs as i32), A::I(topk as i32), A::I(gmax as i32), A::P(b[0]), A::P(b[1]), A::P(b[2]), A::P(st[0]), A::P(st[1]), A::P(s.wg), A::P(s.wu), A::P(s.wd), A::P(s.g_x), A::P(s.g_c), A::P(s.g_p), A::P(s.ngd), A::P(s.rk)],
        )?;
        d.par_end();
        let (gt, dt) = (lw.eh.gate.t, lw.down_t);
        let rows = (gmax * gs) as u32;
        d.grpn(gt, gs, s.wg, s.wu, s.g_x, s.g_c, s.cur, h, s.gp, s.up, ff, h, ff, gmax, s.ngd)?;
        d.launch("swiglu", (rows, 1, 1), 256, &[A::P(s.gp), A::P(s.up), A::I(ff as i32), A::P(s.ap), A::I(ff as i32), A::I(ff as i32)])?;
        d.grpn(dt, gs, s.wd, 0, s.g_c, s.g_p, s.ap, ff, s.yp, 0, h, ff, h, gmax, s.ngd)?;
        self.cache.hits += p as u64;
        d.launch("moe_reduce", (n as u32, 1, 1), 256, &[A::P(s.sh), A::P(s.shg), A::P(s.yp), A::P(s.pidx), A::P(s.pw), A::P(s.out), A::I(h as i32), A::I(topk as i32)])
    }

    /// Route, run cached experts on the GPU and the rest on the CPU, reduce
    /// with the shared expert into `out`.
    fn moe(&mut self, li: usize, n: usize, logits: &[f32], cur: &[f32]) -> Result<()> {
        let c = self.cfg.clone();
        let (h, ff, topk, ne) = (c.hidden, c.n_ff_exp, c.n_used, c.n_expert);
        // routing: softmax top-k, normalized
        let mut tg = std::time::Instant::now();
        let routes: Vec<Vec<(usize, f32)>> = (0..n)
            .into_par_iter()
            .map(|t| {
                let l = &logits[t * ne..(t + 1) * ne];
                let mx = l.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let p: Vec<f32> = l.iter().map(|&x| (x - mx).exp()).collect();
                let mut idx: Vec<usize> = (0..ne).collect();
                idx.select_nth_unstable_by(topk - 1, |&a, &b| p[b].partial_cmp(&p[a]).unwrap());
                let sum: f32 = idx[..topk].iter().map(|&j| p[j]).sum();
                idx[..topk].iter().map(|&j| (j, p[j] / sum)).collect()
            })
            .collect();
        let decay = 0.995f32;
        {
            let fr = &mut self.cache.freq[li];
            fr.iter_mut().for_each(|f| *f *= decay.powi(n as i32));
            for r in &routes {
                for &(e, _) in r {
                    fr[e] += 1.0;
                }
            }
        }
        // pairs p = t*topk + k
        let base = self.cache.base;
        let sb = self.cache.slot_bytes as u64;
        let (go, uo, dof) = (self.cache.gate_off as u64, self.cache.up_off as u64, self.cache.down_off as u64);
        let mut cpu: Vec<(usize, usize, usize)> = Vec::new(); // (pair, token, expert)
        let mut pidx = vec![0i32; n * topk];
        let mut pw = vec![0f32; n * topk];
        // cached experts: expert-major groups of up to 8 (token, pair) each
        let mut by_e: Vec<Vec<(i32, i32)>> = vec![Vec::new(); ne];
        let mut ngpu = 0usize;
        for (t, r) in routes.iter().enumerate() {
            for (k, &(e, w)) in r.iter().enumerate() {
                let p = t * topk + k;
                pidx[p] = p as i32;
                pw[p] = w;
                if self.cache.map[li][e] >= 0 || !self.cache.direct.is_empty() {
                    by_e[e].push((t as i32, p as i32));
                    ngpu += 1;
                } else {
                    cpu.push((p, t, e));
                }
            }
        }
        // prefill: stream the uncached experts with the most tokens over PCIe
        // while the CPU takes the long tail, balancing the two estimated times
        let tc = n >= crate::mmt_min();
        let mut strm: Vec<(usize, Vec<(i32, i32)>)> = Vec::new();
        if tc && self.cache.stream_slots > 0 && !cpu.is_empty() {
            let mut cnt = vec![0usize; ne];
            cpu.iter().for_each(|&(_, _, e)| cnt[e] += 1);
            let mut order: Vec<usize> = (0..ne).filter(|&e| cnt[e] > 0).collect();
            order.sort_by(|&a, &b| cnt[b].cmp(&cnt[a]));
            let (cp, pe) = (self.cache.cpu_pair_s, self.cache.pcie_exp_s);
            let mut cpu_t = cpu.len() as f64 * cp;
            let mut pcie_t = 0.0;
            let mut take = vec![false; ne];
            for &e in order.iter().take(self.cache.stream_slots) {
                let (nc, np) = (cpu_t - cnt[e] as f64 * cp, pcie_t + pe);
                if nc.max(np) >= cpu_t.max(pcie_t) {
                    break;
                }
                take[e] = true;
                strm.push((e, Vec::new()));
                cpu_t = nc;
                pcie_t = np;
            }
            if !strm.is_empty() {
                let mut slot_of = vec![usize::MAX; ne];
                strm.iter().enumerate().for_each(|(i, (e, _))| slot_of[*e] = i);
                cpu.retain(|&(p, t, e)| {
                    if take[e] {
                        strm[slot_of[e]].1.push((t as i32, p as i32));
                        false
                    } else {
                        true
                    }
                });
            }
        }
        let nstrm: usize = strm.iter().map(|(_, v)| v.len()).sum();
        self.cache.streamed += nstrm as u64;
        self.cache.hits += ngpu as u64;
        self.cache.misses += (cpu.len() + nstrm) as u64;
        let (mut wg, mut wu, mut wd) = (Vec::new(), Vec::new(), Vec::new());
        let (mut gx, mut gc, mut gpo) = (Vec::new(), Vec::new(), Vec::new());
        let mut c = 0i32; // compacted activation row
        // prefill: 32-token groups on tensor cores; decode: 8-token dp4a groups
        let gs = if tc { 32 } else { 8 };
        let sbase = self.cache.stream_base;
        // (gate, up, down) weight addresses per expert group
        let direct = self.cache.direct.get(li).copied();
        let lists = by_e
            .iter()
            .enumerate()
            .filter(|(_, v)| !v.is_empty())
            .map(|(e, v)| match direct {
                Some((b, st)) => ([b[0] + e as u64 * st[0], b[1] + e as u64 * st[0], b[2] + e as u64 * st[1]], v),
                None => {
                    let b = base + self.cache.map[li][e] as u64 * sb;
                    ([b + go, b + uo, b + dof], v)
                }
            })
            .chain(strm.iter().enumerate().map(|(i, (_, v))| {
                let b = sbase + i as u64 * sb;
                ([b + go, b + uo, b + dof], v)
            }));
        let mut ng1 = 0; // groups of cached experts (the streamed ones follow)
        let n_cached = by_e.iter().filter(|v| !v.is_empty()).count();
        for (gi, (b, v)) in lists.enumerate() {
            if gi == n_cached {
                ng1 = wg.len();
            }
            for chunk in v.chunks(gs) {
                wg.push(b[0]);
                wu.push(b[1]);
                wd.push(b[2]);
                for j in 0..gs {
                    if let Some(&(t, p)) = chunk.get(j) {
                        gx.push(t);
                        gc.push(c);
                        gpo.push(p);
                        c += 1;
                    } else {
                        gx.push(-1);
                        gc.push(-1);
                        gpo.push(-1);
                    }
                }
            }
        }
        let ng = wg.len();
        if strm.is_empty() {
            ng1 = ng;
        }
        self.mark(6, &mut tg);
        let d = &self.dev;
        let s = &self.sc;
        if ng > 0 {
            d.put(s.wg, &wg)?;
            d.put(s.wu, &wu)?;
            d.put(s.wd, &wd)?;
            d.put(s.g_x, &gx)?;
            d.put(s.g_c, &gc)?;
            d.put(s.g_p, &gpo)?;
            let dt = self.layers[li].down_t;
            if tc {
                let gt = self.layers[li].eh.gate.t;
                if ng1 > 0 {
                    d.grpt(gt, s.wg, s.g_x, s.g_c, s.cur, h, s.gp, ff, h, ff, ng1, 0)?;
                    d.grpt(gt, s.wu, s.g_x, s.g_c, s.cur, h, s.up, ff, h, ff, ng1, 0)?;
                }
                if ng > ng1 {
                    // DMA the streamed experts behind the cached work, then their groups
                    let eh = &self.layers[li].eh;
                    let (go, uo, dof) = (self.cache.gate_off as u64, self.cache.up_off as u64, self.cache.down_off as u64);
                    for (i, (e, _)) in strm.iter().enumerate() {
                        let dst = sbase + i as u64 * sb;
                        d.htod(dst + go, eh.gate.rows_view(e * ff, ff).data())?;
                        d.htod(dst + uo, eh.up.rows_view(e * ff, ff).data())?;
                        d.htod(dst + dof, eh.down.rows_view(e * h, h).data())?;
                    }
                    let (o8, o4) = ((ng1 * 8) as u64, (ng1 * gs * 4) as u64);
                    d.grpt(gt, s.wg + o8, s.g_x + o4, s.g_c + o4, s.cur, h, s.gp, ff, h, ff, ng - ng1, 0)?;
                    d.grpt(gt, s.wu + o8, s.g_x + o4, s.g_c + o4, s.cur, h, s.up, ff, h, ff, ng - ng1, 0)?;
                }
                d.launch("swiglu", (c as u32, 1, 1), 256, &[A::P(s.gp), A::P(s.up), A::I(ff as i32), A::P(s.ap), A::I(ff as i32), A::I(ff as i32)])?;
                d.grpt(dt, s.wd, s.g_c, s.g_p, s.ap, ff, s.yp, h, ff, h, ng, 0)?;
            } else {
                let gt = self.layers[li].eh.gate.t;
                d.grp(gt, s.wg, s.g_x, s.g_c, s.cur, h, n, s.gp, ff, h, ff, ng, 0)?;
                d.grp(gt, s.wu, s.g_x, s.g_c, s.cur, h, n, s.up, ff, h, ff, ng, 0)?;
                d.launch("swiglu", (c as u32, 1, 1), 256, &[A::P(s.gp), A::P(s.up), A::I(ff as i32), A::P(s.ap), A::I(ff as i32), A::I(ff as i32)])?;
                // down: activation row c -> output row p (the pair) of yp
                d.grp(dt, s.wd, s.g_c, s.g_p, s.ap, ff, c as usize, s.yp, h, ff, h, ng, 0)?;
            }
        }
        self.mark(7, &mut tg);
        // CPU experts (overlapping the GPU work queued above)
        let t_cpu = std::time::Instant::now();
        if !cpu.is_empty() {
            let eh = &self.layers[li].eh;
            let kq = std::env::var_os("FT_OLDCPU").is_none() && ft_cpu::gemm::supported(eh.gate.t) && ft_cpu::gemm::supported(eh.up.t) && ft_cpu::gemm::supported(eh.down.t);
            let mut by_e: std::collections::BTreeMap<usize, Vec<(usize, usize)>> = Default::default();
            for &(p, t, e) in &cpu {
                by_e.entry(e).or_default().push((p, t));
            }
            let es: Vec<(usize, Vec<(usize, usize)>)> = by_e.into_iter().collect();
            let swiglu = |g: &[f32], u: &[f32]| -> Vec<f32> { g.iter().zip(u).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect() };
            let ys: Vec<Vec<Vec<f32>>> = if kq {
                // q8_K integer GEMM (scales folded into madd)
                use ft_cpu::gemm::{gemm_multi, Q8K};
                let mut need = vec![false; n];
                es.iter().for_each(|(_, v)| v.iter().for_each(|&(_, t)| need[t] = true));
                let xq: Vec<Option<Q8K>> = (0..n).into_par_iter().map(|t| need[t].then(|| Q8K::quantize(&cur[t * h..(t + 1) * h]))).collect();
                let mut jobs: Vec<(WMat, Vec<&Q8K>)> = Vec::with_capacity(2 * es.len());
                for (e, v) in &es {
                    let xs: Vec<&Q8K> = v.iter().map(|&(_, t)| xq[t].as_ref().unwrap()).collect();
                    jobs.push((eh.gate.rows_view(e * ff, ff), xs.clone()));
                    jobs.push((eh.up.rows_view(e * ff, ff), xs));
                }
                let mut gu: Vec<Vec<Vec<f32>>> = vec![Vec::new(); jobs.len()];
                gemm_multi(&jobs, &mut gu);
                let acts: Vec<Vec<Q8K>> = (0..es.len())
                    .into_par_iter()
                    .map(|j| gu[2 * j].iter().zip(&gu[2 * j + 1]).map(|(g, u)| Q8K::quantize(&swiglu(g, u))).collect())
                    .collect();
                let jobs: Vec<(WMat, Vec<&Q8K>)> =
                    es.iter().zip(&acts).map(|((e, _), a)| (eh.down.rows_view(e * h, h), a.iter().collect())).collect();
                let mut ys: Vec<Vec<Vec<f32>>> = vec![Vec::new(); jobs.len()];
                gemm_multi(&jobs, &mut ys);
                ys
            } else {
                let xq: Vec<QAct> = (0..n).into_par_iter().map(|t| QAct::quantize(&cur[t * h..(t + 1) * h])).collect();
                let mut jobs: Vec<(WMat, Vec<&QAct>)> = Vec::with_capacity(2 * es.len());
                for (e, v) in &es {
                    let xs: Vec<&QAct> = v.iter().map(|&(_, t)| &xq[t]).collect();
                    jobs.push((eh.gate.rows_view(e * ff, ff), xs.clone()));
                    jobs.push((eh.up.rows_view(e * ff, ff), xs));
                }
                let mut gu: Vec<Vec<Vec<f32>>> = vec![Vec::new(); jobs.len()];
                ft_cpu::matmul_multi(&jobs, &mut gu);
                let acts: Vec<Vec<QAct>> = (0..es.len())
                    .into_par_iter()
                    .map(|j| gu[2 * j].iter().zip(&gu[2 * j + 1]).map(|(g, u)| QAct::quantize(&swiglu(g, u))).collect())
                    .collect();
                let jobs: Vec<(WMat, Vec<&QAct>)> =
                    es.iter().zip(&acts).map(|((e, _), a)| (eh.down.rows_view(e * h, h), a.iter().collect())).collect();
                let mut ys: Vec<Vec<Vec<f32>>> = vec![Vec::new(); jobs.len()];
                ft_cpu::matmul_multi(&jobs, &mut ys);
                ys
            };
            // one packed upload, scattered to the pair rows on the device
            let mut rows = Vec::with_capacity(cpu.len() * h);
            let mut idx = Vec::with_capacity(cpu.len());
            for ((_, v), y) in es.iter().zip(&ys) {
                for (k, &(p, _)) in v.iter().enumerate() {
                    rows.extend_from_slice(&y[k]);
                    idx.push(p as i32);
                }
            }
            self.dev.put(self.sc.cpu_y, &rows)?;
            self.dev.put(self.sc.cpu_i, &idx)?;
            self.dev.launch("scatter_rows_f32", (idx.len() as u32, 1, 1), 256, &[A::P(self.sc.cpu_y), A::P(self.sc.cpu_i), A::P(self.sc.yp), A::I(h as i32)])?;
        }
        let dt_cpu = t_cpu.elapsed().as_secs_f64();
        self.prof[2] += dt_cpu;
        if cpu.len() >= 64 {
            self.cache.cpu_pair_s = 0.8 * self.cache.cpu_pair_s + 0.2 * dt_cpu / cpu.len() as f64;
        }
        self.mark(8, &mut tg);
        let d = &self.dev;
        let s = &self.sc;
        d.put(s.pidx, &pidx)?;
        d.put(s.pw, &pw)?;
        d.launch("moe_reduce", (n as u32, 1, 1), 256, &[A::P(s.sh), A::P(s.shg), A::P(s.yp), A::P(s.pidx), A::P(s.pw), A::P(s.out), A::I(h as i32), A::I(topk as i32)])?;
        d.sync()?;
        self.mark(9, &mut tg);
        Ok(())
    }

    /// FT_GPROF=1: sync and charge the elapsed time since `t` to bucket `i`.
    fn mark(&self, i: usize, t: &mut std::time::Instant) {
        if self.gprof_on {
            let _ = self.dev.sync();
            self.gprof.borrow_mut()[i] += t.elapsed().as_secs_f64();
            *t = std::time::Instant::now();
        }
    }

    pub fn reset_prof(&mut self) {
        self.prof = [0.0; 4];
        *self.gprof.borrow_mut() = [0.0; 12];
        self.cache.hits = 0;
        self.cache.misses = 0;
        self.cache.streamed = 0;
        self.dev.kprof_report();
    }

    pub fn report(&self) -> String {
        let c = &self.cache;
        let tot = (c.hits + c.misses).max(1);
        format!(
            "forward {:.2}s  moe-sync {:.2}s  cpu-experts {:.2}s  hit-rate {:.1}% ({} hits / {} misses, {} streamed; cpu {:.1}us/pair)",
            self.prof[0],
            self.prof[1],
            self.prof[2],
            100.0 * c.hits as f64 / tot as f64,
            c.hits,
            c.misses,
            c.streamed,
            c.cpu_pair_s * 1e6
        ) + &if self.gprof_on {
            const N: [&str; 12] = ["prep", "hcmix-attn", "deltanet", "attention", "combine+hcmix-ffn", "router+shared", "route-host", "gpu-experts", "cpu-experts", "upload+reduce", "head", "rebalance"];
            let g = self.gprof.borrow();
            format!("\n  gprof: {}", N.iter().zip(g.iter()).map(|(n, v)| format!("{n} {:.0}ms", v * 1e3)).collect::<Vec<_>>().join(" | "))
        } else {
            String::new()
        } + &self.dev.kprof_report()
    }
}
