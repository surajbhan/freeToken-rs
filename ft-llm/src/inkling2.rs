//! Thinking Machines Inkling-2 (GGUF arch `inkling2` / `inkling2_loop`),
//! following llama.cpp's graph (src/models/inkling2*.cpp) so llama.cpp
//! GGUF conversions load unchanged.
//!
//! Per layer: hybrid SWA / global attention with NO RoPE — positions come
//! from a learned relative-position bias table addressed by a per-query,
//! per-head 16-dim projection (R), plus a per-query attention sink; q/k/R
//! are L2-clipped, v RMS-normed, global layers scale q and R by a
//! log-position factor; K, V, attention output and FFN output each pass a
//! causal short convolution (global layers add input-dependent taps on
//! K/V). Residual stream restarts every `block` layers and each sub-layer
//! reads an attention-over-depth mix of the earlier block states. FFN is a
//! 128-expert top-8 sigmoid-routed MoE with the SITU activation. The loop
//! variant runs layers [start, end) `passes` times with shared weights;
//! passes > 0 inject gated messages read from the previous pass.

use crate::ops::*;
use anyhow::{bail, Context, Result};
use ft_cpu::{matmul, QAct, WMat, WType};
use ft_gguf::{Gguf, Value};
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,
    pub hidden: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub n_rel: usize,
    pub rel_extent: usize,
    pub swa: usize,
    pub is_swa: Vec<bool>,
    pub qk_clip: f32,
    pub rel_clip: f32,
    pub log_floor: f32,
    pub log_alpha: f32,
    pub eps: f32,
    pub n_conv: usize,
    pub block: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff: usize,
    pub situ_beta: f32,
    pub situ_lb: f32,
    pub w_scale: f32,
    pub softcap: f32,
    pub vocab_padded: usize,
    pub vocab: usize,
    pub loop_start: usize,
    pub loop_end: usize,
    pub passes: usize,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let u = |k: &str| g.arch_u64(k).with_context(|| format!("missing {}.{k}", g.arch()));
        let f = |k: &str| g.arch_f64(k).with_context(|| format!("missing {}.{k}", g.arch()));
        // per-layer arrays may also be stored as scalars
        let first_u = |k: &str| -> Result<u64> {
            let key = format!("{}.{k}", g.arch());
            match g.meta.get(&key) {
                Some(Value::Arr(a)) => a.first().and_then(Value::as_u64).context(key),
                Some(v) => v.as_u64().context(key),
                None => bail!("missing {key}"),
            }
        };
        let n_layer = u("block_count")? as usize;
        let pat_key = format!("{}.attention.sliding_window_pattern", g.arch());
        let is_swa: Vec<bool> = g
            .meta
            .get(&pat_key)
            .and_then(Value::as_arr)
            .context("sliding_window_pattern")?
            .iter()
            .map(|v| match v {
                Value::Bool(b) => *b,
                v => v.as_u64().unwrap_or(0) != 0,
            })
            .collect();
        let looped = g.arch() == "inkling2_loop";
        Ok(Self {
            n_layer,
            hidden: u("embedding_length")? as usize,
            n_head: first_u("attention.head_count")? as usize,
            n_kv: first_u("attention.head_count_kv")? as usize,
            hd: u("attention.key_length")? as usize,
            n_rel: u("attention.relative_length")? as usize,
            rel_extent: u("attention.relative_extent")? as usize,
            swa: u("attention.sliding_window")? as usize,
            is_swa,
            qk_clip: f("attention.qk_clip")? as f32,
            rel_clip: f("attention.relative_clip")? as f32,
            log_floor: f("attention.log_scale_floor")? as f32,
            log_alpha: f("attention.log_scale_alpha")? as f32,
            eps: f("attention.layer_norm_rms_epsilon")? as f32,
            n_conv: u("shortconv.l_cache")? as usize,
            block: u("attn_res.block_size")? as usize,
            n_expert: u("expert_count")? as usize,
            n_used: first_u("expert_used_count")? as usize,
            n_ff: first_u("expert_feed_forward_length")? as usize,
            situ_beta: f("activation.situ_beta")? as f32,
            situ_lb: f("activation.situ_linear_beta")? as f32,
            w_scale: f("expert_weights_scale").unwrap_or(1.0) as f32,
            softcap: f("final_logit_softcapping").unwrap_or(0.0) as f32,
            vocab_padded: u("vocab_size")? as usize,
            vocab: u("vocab_size_unpadded")? as usize,
            loop_start: if looped { u("loop.start")? as usize } else { 0 },
            loop_end: if looped { u("loop.end")? as usize } else { 0 },
            passes: if looped { u("loop.count")? as usize } else { 1 },
        })
    }
    fn kvd(&self) -> usize {
        self.n_kv * self.hd
    }
    /// conv-state channels: K | V | attention out | FFN out
    fn conv_ch(&self) -> usize {
        2 * self.kvd() + 2 * self.hidden
    }
    /// (physical layer, block position, cache slot, pass) for every visit
    pub fn visits(&self) -> Vec<(usize, usize, usize, usize)> {
        let mut v = Vec::new();
        if self.passes <= 1 {
            return (0..self.n_layer).map(|l| (l, l, l, 0)).collect();
        }
        let (s, e) = (self.loop_start, self.loop_end);
        for l in 0..s {
            v.push((l, l, l, 0));
        }
        for p in 0..self.passes {
            for ip in s..e {
                let slot = if p == 0 { ip } else { self.n_layer + (p - 1) * (e - s) + (ip - s) };
                v.push((ip, ip, slot, p));
            }
        }
        for l in e..self.n_layer {
            v.push((l, l, l, 0));
        }
        v
    }
    pub fn n_slots(&self) -> usize {
        if self.passes <= 1 {
            self.n_layer
        } else {
            self.n_layer + (self.passes - 1) * (self.loop_end - self.loop_start)
        }
    }
}

struct LayerW {
    swa: bool,
    wq: WMat,
    wk: WMat,
    wv: WMat,
    wo: WMat,
    wgate: WMat,
    q_clip: Vec<f32>,
    sink: WMat,
    rel: WMat,
    rel_bias: Vec<f32>,
    rel_clip: Vec<f32>,
    k_conv: Vec<f32>,
    v_conv: Vec<f32>,
    post_conv: Vec<f32>,
    ffn_post_conv: Vec<f32>,
    attn_norm: Option<Vec<f32>>,
    qkv_norm: Option<[Vec<f32>; 3]>,
    k_conv_proj: Option<WMat>,
    v_conv_proj: Option<WMat>,
    attn_res_query: Option<Vec<f32>>,
    ffn_res_query: Vec<f32>,
    ffn_norm: Vec<f32>,
    gate_inp: WMat,
    probs_b: Option<Vec<f32>>,
    gate_up: WMat,
    down: WMat,
    /// NVFP4 second-level per-expert scales (absent for other formats)
    gate_up_s: Option<Vec<f32>>,
    down_s: Option<Vec<f32>>,
}

struct LoopW {
    msg_query: Vec<f32>,
    down: Vec<WMat>,
    /// gain / forget up-projections, transposed to [rank][n_embd] f32: with
    /// rank 64 an axpy form beats 2304 two-block dot rows
    gain_t: Vec<Vec<f32>>,
    forget_t: Vec<Vec<f32>>,
}

fn transpose_f32(w: &WMat) -> Vec<f32> {
    // w: rows = n_embd, k = rank  ->  [rank][n_embd]
    let (rows, k) = (w.rows, w.k);
    let mut row = vec![0f32; k];
    let mut t = vec![0f32; rows * k];
    for r in 0..rows {
        w.row_f32(r, &mut row);
        for j in 0..k {
            t[j * rows + r] = row[j];
        }
    }
    t
}

pub struct SeqState {
    pub pos: usize,
    /// per cache slot: [pos][kvd]
    kc: Vec<Vec<f32>>,
    vc: Vec<Vec<f32>>,
    /// per cache slot: [n_conv-1][conv_ch]
    conv: Vec<Vec<f32>>,
}

pub struct Inkling2 {
    pub cfg: Config,
    _g: Arc<Gguf>,
    embd: WMat,
    tok_norm: Vec<f32>,
    out_norm: Vec<f32>,
    out_res_query: Vec<f32>,
    lm_head: WMat,
    layers: Vec<LayerW>,
    loops: Vec<LoopW>,
    /// buffers backing load-time requantized matrices
    _owned: Vec<Vec<u8>>,
    pub seqs: Vec<SeqState>,
    pub max_seq: usize,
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
fn has(g: &Gguf, name: &str) -> bool {
    g.tensors.contains_key(name)
}

/// Section timers (µs): dense matmuls, expert matmuls, attention core,
/// mix/control/conv/norm glue, whole forward.
pub static PROF: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];
fn padd(i: usize, t: std::time::Instant) {
    PROF[i].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
}
pub fn prof_report() -> String {
    let g = |i: usize| PROF[i].swap(0, std::sync::atomic::Ordering::Relaxed) as f64 / 1e3;
    let (a, b, c, t) = (g(0), g(1), g(2), g(4));
    let d: Vec<String> = (5..16).map(|i| format!("{:.0}", g(i))).collect();
    format!(
        "dense-mm {a:.0}ms  expert-mm {b:.0}ms  attn-core {c:.0}ms  other {:.0}ms  total {t:.0}ms  [mix-in/ctl/norm-q/conv-kv/post/ffn-mix/route-act | ctl: gate-q/down/up/apply: {}]",
        t - a - b - c,
        d.join("/")
    )
}

fn mm(w: &WMat, xs: &[&QAct], n_out: usize) -> Vec<Vec<f32>> {
    let t = std::time::Instant::now();
    let r = mm_raw(w, xs, n_out);
    padd(0, t);
    r
}
fn mm_raw(w: &WMat, xs: &[&QAct], n_out: usize) -> Vec<Vec<f32>> {
    let mut ys = vec![vec![0f32; n_out]; xs.len()];
    let mut yr: Vec<&mut [f32]> = ys.iter_mut().map(|v| v.as_mut_slice()).collect();
    matmul(w, xs, &mut yr);
    ys
}
fn quant_all(xs: &[Vec<f32>]) -> Vec<QAct> {
    xs.par_iter().map(|x| QAct::quantize(x)).collect()
}

/// x * min(1, t/|x|) per head, after an optional per-element scale
fn clip_heads(x: &mut [f32], dim: usize, scale: Option<&[f32]>, t: f32) {
    if let Some(s) = scale {
        x.iter_mut().zip(s).for_each(|(a, b)| *a *= b);
    }
    for h in x.chunks_mut(dim) {
        let n = dot(h, h).sqrt();
        if n > t {
            let r = t / n;
            h.iter_mut().for_each(|v| *v *= r);
        }
    }
}

fn rms_no_w(x: &[f32], eps: f32) -> Vec<f32> {
    let mut o = vec![0f32; x.len()];
    rmsnorm(x, None, eps, &mut o);
    o
}

/// attention over depth: softmax(states·q/√E) · states, states RMS-normed
fn mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32], e: usize) -> Vec<Vec<f32>> {
    let mut states: Vec<Vec<f32>> = blocks.iter().map(|b| rms_no_w(b, 1e-6)).collect();
    states.push(rms_no_w(cur, 1e-6));
    let scale = 1.0 / (e as f32).sqrt();
    queries
        .chunks(e)
        .map(|q| {
            let s: Vec<f32> = states.iter().map(|st| dot(st, q) * scale).collect();
            let mx = s.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let p: Vec<f32> = s.iter().map(|v| (v - mx).exp()).collect();
            let sum: f32 = p.iter().sum();
            let mut out = vec![0f32; e];
            for (st, pi) in states.iter().zip(&p) {
                let w = pi / sum;
                out.iter_mut().zip(st).for_each(|(o, v)| *o += w * v);
            }
            out
        })
        .collect()
}

/// causal short conv with residual over [state | x]; `dynamic` adds
/// per-head input-dependent taps. Updates the state window.
fn convolve(x: &[f32], w: &[f32], dynamic: Option<(&[f32], usize)>, state: &mut [f32], off: usize, ch_total: usize, n: usize) -> Vec<f32> {
    let c = x.len();
    let mut out = vec![0f32; c];
    let norm = 1.0 / (((if dynamic.is_some() { 2 } else { 1 }) * n + 1) as f32).sqrt();
    for ch in 0..c {
        let wc = &w[ch * n..ch * n + n];
        // window oldest..newest = state[0..n-1], x
        let mut s = wc[n - 1] * x[ch];
        for t in 0..n - 1 {
            s += wc[t] * state[t * ch_total + off + ch];
        }
        if let Some((taps, head_dim)) = dynamic {
            let h = ch / head_dim;
            let tp = &taps[h * n..h * n + n];
            // lag 0 = current input, lag k = k steps back
            s += tp[0] * x[ch];
            for lag in 1..n {
                s += tp[lag] * state[(n - 1 - lag) * ch_total + off + ch];
            }
        }
        out[ch] = (x[ch] + s) * norm;
    }
    // shift state
    for t in 0..n.saturating_sub(2) {
        for ch in 0..c {
            state[t * ch_total + off + ch] = state[(t + 1) * ch_total + off + ch];
        }
    }
    if n > 1 {
        let last = (n - 2) * ch_total + off;
        state[last..last + c].copy_from_slice(x);
    }
    out
}

impl Inkling2 {
    pub fn load(g: Arc<Gguf>, max_batch: usize, max_seq: usize) -> Result<Self> {
        let cfg = Config::from_gguf(&g)?;
        let mut layers = Vec::new();
        for l in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let swa = cfg.is_swa[l];
            layers.push(LayerW {
                swa,
                wq: wmat(&g, &p("attn_q.weight"))?,
                wk: wmat(&g, &p("attn_k.weight"))?,
                wv: wmat(&g, &p("attn_v.weight"))?,
                wo: wmat(&g, &p("attn_output.weight"))?,
                wgate: wmat(&g, &p("attn_gate.weight"))?,
                q_clip: vecf(&g, &p("attn_q_clip.weight"))?,
                sink: wmat(&g, &p("attn_sink_proj.weight"))?,
                rel: wmat(&g, &p("attn_rel.weight"))?,
                rel_bias: vecf(&g, &p("attn_rel_bias.weight"))?,
                rel_clip: vecf(&g, &p("attn_rel_clip.weight"))?,
                k_conv: vecf(&g, &p("attn_k_conv.weight"))?,
                v_conv: vecf(&g, &p("attn_v_conv.weight"))?,
                post_conv: vecf(&g, &p("attn_post_conv.weight"))?,
                ffn_post_conv: vecf(&g, &p("ffn_post_conv.weight"))?,
                attn_norm: if swa { Some(vecf(&g, &p("attn_norm.weight"))?) } else { None },
                qkv_norm: if swa {
                    None
                } else {
                    Some([
                        vecf(&g, &p("attn_q_inp_norm.weight"))?,
                        vecf(&g, &p("attn_k_inp_norm.weight"))?,
                        vecf(&g, &p("attn_v_inp_norm.weight"))?,
                    ])
                },
                k_conv_proj: if swa { None } else { Some(wmat(&g, &p("attn_k_conv_proj.weight"))?) },
                v_conv_proj: if swa { None } else { Some(wmat(&g, &p("attn_v_conv_proj.weight"))?) },
                attn_res_query: if l > 0 { Some(vecf(&g, &p("attn_res_query.weight"))?) } else { None },
                ffn_res_query: vecf(&g, &p("ffn_res_query.weight"))?,
                ffn_norm: vecf(&g, &p("ffn_norm.weight"))?,
                gate_inp: wmat(&g, &p("ffn_gate_inp.weight"))?,
                probs_b: if has(&g, &p("exp_probs_b.bias")) { Some(vecf(&g, &p("exp_probs_b.bias"))?) } else { None },
                gate_up: wmat(&g, &p("ffn_gate_up_exps.weight"))?,
                down: wmat(&g, &p("ffn_down_exps.weight"))?,
                gate_up_s: if has(&g, &p("ffn_gate_up_exps.scale")) { Some(vecf(&g, &p("ffn_gate_up_exps.scale"))?) } else { None },
                down_s: if has(&g, &p("ffn_down_exps.scale")) { Some(vecf(&g, &p("ffn_down_exps.scale"))?) } else { None },
            });
        }
        let mut loops = Vec::new();
        let mut owned: Vec<Vec<u8>> = Vec::new();
        // loop controllers ship as F32 (~226 MB read per token); Q8_0 is
        // near-lossless and 4x cheaper. FT_EXACT=1 keeps them F32.
        let requant = std::env::var("FT_EXACT").as_deref() != Ok("1");
        if cfg.passes > 1 {
            for l in cfg.loop_start..cfg.loop_end {
                let p = |s: &str| format!("blk.{l}.{s}");
                let mut ctl = |kind: &str| -> Result<Vec<WMat>> {
                    ["q", "k", "v", "ffn"]
                        .iter()
                        .map(|c| {
                            let w = wmat(&g, &p(&format!("loop_{c}_ctrl_{kind}.weight")))?;
                            Ok(if requant && w.t.is_float() { w.to_q8_0(&mut owned) } else { w })
                        })
                        .collect()
                };
                let tr = |kind: &str| -> Result<Vec<Vec<f32>>> {
                    ["q", "k", "v", "ffn"]
                        .iter()
                        .map(|c| Ok(transpose_f32(&wmat(&g, &p(&format!("loop_{c}_ctrl_{kind}.weight")))?)))
                        .collect()
                };
                loops.push(LoopW {
                    msg_query: vecf(&g, &p("loop_msg_query.weight"))?,
                    down: ctl("down")?,
                    gain_t: tr("gain")?,
                    forget_t: tr("forget")?,
                });
            }
        }
        let mut m = Self {
            embd: wmat(&g, "token_embd.weight")?,
            tok_norm: vecf(&g, "token_embd_norm.weight")?,
            out_norm: vecf(&g, "output_norm.weight")?,
            out_res_query: vecf(&g, "output_res_query.weight")?,
            lm_head: wmat(&g, "output.weight")?,
            layers,
            loops,
            _owned: owned,
            seqs: Vec::new(),
            max_seq,
            cfg,
            _g: g,
        };
        for _ in 0..max_batch {
            let s = m.new_seq();
            m.seqs.push(s);
        }
        Ok(m)
    }

    fn new_seq(&self) -> SeqState {
        let c = &self.cfg;
        let ns = c.n_slots();
        SeqState {
            pos: 0,
            kc: vec![Vec::new(); ns],
            vc: vec![Vec::new(); ns],
            conv: vec![vec![0.0; (c.n_conv - 1) * c.conv_ch()]; ns],
        }
    }

    pub fn reset_seq(&mut self, s: usize) {
        let st = &mut self.seqs[s];
        st.pos = 0;
        st.kc.iter_mut().for_each(Vec::clear);
        st.vc.iter_mut().for_each(Vec::clear);
        st.conv.iter_mut().for_each(|v| v.fill(0.0));
    }

    /// bytes streamed per decode token (routed experts at top-k density)
    pub fn active_bytes(&self) -> usize {
        let c = &self.cfg;
        let mut b = self.lm_head.bytes();
        for (l, _, _, _) in c.visits() {
            let w = &self.layers[l];
            b += w.wq.bytes() + w.wk.bytes() + w.wv.bytes() + w.wo.bytes() + w.wgate.bytes() + w.rel.bytes() + w.sink.bytes();
            b += w.gate_inp.bytes();
            b += (w.gate_up.bytes() + w.down.bytes()) / c.n_expert * c.n_used;
        }
        b
    }

    /// One step over `entries` = (seq, token); same-seq entries must be
    /// consecutive positions. Returns logits (unpadded vocab) for `want`.
    pub fn forward(&mut self, entries: &[(usize, u32)], want: &[bool]) -> Result<Vec<Vec<f32>>> {
        let t_fwd = std::time::Instant::now();
        let c = self.cfg.clone();
        let n = entries.len();
        let e = c.hidden;
        let mut pos = Vec::with_capacity(n);
        {
            let mut next: std::collections::HashMap<usize, usize> = Default::default();
            for &(s, _) in entries {
                let p = next.entry(s).or_insert(self.seqs[s].pos);
                anyhow::ensure!(*p < self.max_seq, "sequence exceeds max_seq {}", self.max_seq);
                pos.push(*p);
                *p += 1;
            }
        }
        let tau: Vec<f32> = pos
            .iter()
            .map(|&p| 1.0 + c.log_alpha * (((p + 1) as f32 / c.log_floor).max(1.0)).ln())
            .collect();
        let mut cur: Vec<Vec<f32>> = entries
            .par_iter()
            .map(|&(_, t)| {
                let mut v = vec![0f32; e];
                self.embd.row_f32(t as usize, &mut v);
                rmsnorm_inplace(&mut v, Some(&self.tok_norm), c.eps);
                v
            })
            .collect();
        let mut blocks: Vec<Vec<Vec<f32>>> = vec![Vec::new(); n];

        let visits = c.visits();
        let mut prelude: Option<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)> = None;
        let mut pass_end: Option<(Vec<Vec<f32>>, Vec<Vec<Vec<f32>>>)> = None;
        let mut last_pass = 0usize;
        for &(l, ip, slot, pass) in &visits {
            let in_core = c.passes > 1 && ip >= c.loop_start && ip < c.loop_end;
            let mut messages: Option<Vec<Vec<Vec<f32>>>> = None;
            if in_core && ip == c.loop_start {
                if pass == 0 {
                    prelude = Some((cur.clone(), blocks.clone()));
                } else {
                    // previous pass's bank: its blocks after the first core
                    // block, and its output; restart from the prelude
                    pass_end = Some((cur.clone(), blocks.clone()));
                    let (pc, pb) = prelude.clone().unwrap();
                    cur = pc;
                    blocks = pb;
                }
                last_pass = pass;
            }
            if in_core && pass > 0 {
                let (bank_out, bank_blocks) = pass_end.as_ref().unwrap();
                let lw = &self.loops[ip - c.loop_start];
                let n_pre = prelude.as_ref().unwrap().1[0].len();
                messages = Some(
                    (0..n)
                        .into_par_iter()
                        .map(|i| mix(&bank_blocks[i][n_pre + 1..], &bank_out[i], &lw.msg_query, e))
                        .collect(),
                );
            }
            let _ = last_pass;
            self.visit(&c, l, ip, slot, entries, &pos, &tau, &mut cur, &mut blocks, messages.as_ref())?;
        }
        for (&(s, _), &p) in entries.iter().zip(&pos) {
            self.seqs[s].pos = self.seqs[s].pos.max(p + 1);
        }
        // output
        let sel: Vec<usize> = (0..n).filter(|&i| want[i]).collect();
        let qf: Vec<QAct> = sel
            .par_iter()
            .map(|&i| {
                let mut x = mix(&blocks[i], &cur[i], &self.out_res_query, e).pop().unwrap();
                rmsnorm_inplace(&mut x, Some(&self.out_norm), c.eps);
                QAct::quantize(&x)
            })
            .collect();
        let qr: Vec<&QAct> = qf.iter().collect();
        let mut logits = if sel.is_empty() { vec![] } else { mm(&self.lm_head, &qr, c.vocab_padded) };
        for l in logits.iter_mut() {
            l.truncate(c.vocab);
            if c.softcap > 0.0 {
                let cap = c.softcap;
                l.iter_mut().for_each(|v| *v = cap * tanh_fast(*v / cap));
            }
        }
        padd(4, t_fwd);
        Ok(logits)
    }

    /// controller: (1 - forget)·cur + gain·message, gated on both
    fn control(&self, lw: &LoopW, j: usize, xs: &mut [Vec<f32>], msgs: &[&Vec<f32>]) {
        let ts = std::time::Instant::now();
        let gates: Vec<QAct> = xs
            .par_iter()
            .zip(msgs.par_iter())
            .map(|(x, m)| {
                let mut v = rms_no_w(x, 1e-6);
                v.extend(rms_no_w(m, 1e-6));
                QAct::quantize(&v)
            })
            .collect();
        let gr: Vec<&QAct> = gates.iter().collect();
        let rank = lw.down[j].rows;
        padd(12, ts);
        let ts = std::time::Instant::now();
        let d = mm(&lw.down[j], &gr, rank);
        padd(13, ts);
        let ts = std::time::Instant::now();
        let e = xs[0].len();
        let up = |wt: &[f32], d: &[f32]| {
            let mut o = vec![0f32; e];
            for (r, &dr) in d.iter().enumerate() {
                o.iter_mut().zip(&wt[r * e..(r + 1) * e]).for_each(|(a, b)| *a += dr * b);
            }
            o
        };
        let gain: Vec<Vec<f32>> = d.iter().map(|di| up(&lw.gain_t[j], di)).collect();
        let forget: Vec<Vec<f32>> = d.iter().map(|di| up(&lw.forget_t[j], di)).collect();
        padd(14, ts);
        let ts = std::time::Instant::now();
        xs.par_iter_mut().enumerate().for_each(|(i, x)| {
            for k in 0..e {
                let f = tanh_fast(forget[i][k]);
                let g = tanh_fast(gain[i][k]);
                x[k] = x[k] - f * x[k] + g * msgs[i][k];
            }
        });
        padd(15, ts);
    }

    #[allow(clippy::too_many_arguments)]
    fn visit(
        &mut self,
        c: &Config,
        l: usize,
        ip: usize,
        slot: usize,
        entries: &[(usize, u32)],
        pos: &[usize],
        tau: &[f32],
        cur: &mut Vec<Vec<f32>>,
        blocks: &mut Vec<Vec<Vec<f32>>>,
        messages: Option<&Vec<Vec<Vec<f32>>>>,
    ) -> Result<()> {
        let n = entries.len();
        let e = c.hidden;
        let (nh, nkv, hd, nr) = (c.n_head, c.n_kv, c.hd, c.n_rel);
        let kvd = c.kvd();
        let cch = c.conv_ch();
        let nconv = c.n_conv;
        let w = &self.layers[l];
        let swa = w.swa;

        // ---- attention inputs
        let ts = std::time::Instant::now();
        let mut inputs: [Vec<Vec<f32>>; 3] = [cur.clone(), Vec::new(), Vec::new()];
        if let Some(q) = &w.attn_res_query {
            let mixed: Vec<Vec<Vec<f32>>> = (0..n).into_par_iter().map(|i| mix(&blocks[i], &cur[i], q, e)).collect();
            for j in 0..3 {
                inputs[j] = mixed.iter().map(|m| m[if swa { 0 } else { j }].clone()).collect();
            }
        } else {
            inputs[1] = cur.clone();
            inputs[2] = cur.clone();
        }
        padd(5, ts);
        let ts = std::time::Instant::now();
        if let Some(msgs) = messages {
            let lw = &self.loops[ip - c.loop_start];
            for j in 0..3 {
                let mr: Vec<&Vec<f32>> = msgs.iter().map(|m| &m[j]).collect();
                let mut x = std::mem::take(&mut inputs[j]);
                self.control(lw, j, &mut x, &mr);
                inputs[j] = x;
            }
        }
        padd(6, ts);
        let ts = std::time::Instant::now();
        let norm_all = |xs: &mut Vec<Vec<f32>>, wn: &[f32]| xs.par_iter_mut().for_each(|x| rmsnorm_inplace(x, Some(wn), c.eps));
        let shared = swa && messages.is_none();
        if swa {
            let an = w.attn_norm.as_ref().unwrap();
            norm_all(&mut inputs[0], an);
            if shared {
                inputs[1] = inputs[0].clone();
                inputs[2] = inputs[0].clone();
            } else {
                norm_all(&mut inputs[1], an);
                norm_all(&mut inputs[2], an);
            }
        } else {
            let nw = w.qkv_norm.as_ref().unwrap();
            for j in 0..3 {
                norm_all(&mut inputs[j], &nw[j]);
            }
        }
        let q0 = quant_all(&inputs[0]);
        let r0: Vec<&QAct> = q0.iter().collect();
        let (q1, q2);
        let (r1, r2): (Vec<&QAct>, Vec<&QAct>) = if shared {
            (r0.clone(), r0.clone())
        } else {
            q1 = quant_all(&inputs[1]);
            q2 = quant_all(&inputs[2]);
            (q1.iter().collect(), q2.iter().collect())
        };
        padd(7, ts);
        let mut qv = mm(&w.wq, &r0, nh * hd);
        let gate = mm(&w.wgate, &r0, nh * hd);
        let mut rv = mm(&w.rel, &r0, nr * nh);
        let sinks = mm(&w.sink, &r0, nh);
        let kraw = mm(&w.wk, &r1, kvd);
        let vraw = mm(&w.wv, &r2, kvd);
        let ktaps = w.k_conv_proj.as_ref().map(|p| mm(p, &r1, nconv * nkv));
        let vtaps = w.v_conv_proj.as_ref().map(|p| mm(p, &r2, nconv * nkv));

        // ---- per entry, in order: convs, clips, KV append, attention
        let mut attn_out = vec![vec![0f32; nh * hd]; n];
        let t_att = std::time::Instant::now();
        let extent = if swa { c.swa } else { c.rel_extent };
        let mut t_convkv = std::time::Duration::ZERO;
        for i in 0..n {
            let tc = std::time::Instant::now();
            let p = pos[i];
            let st = &mut self.seqs[entries[i].0];
            let cs = &mut st.conv[slot];
            let mut k = convolve(&kraw[i], &w.k_conv, ktaps.as_ref().map(|t| (t[i].as_slice(), hd)), cs, 0, cch, nconv);
            let mut v = convolve(&vraw[i], &w.v_conv, vtaps.as_ref().map(|t| (t[i].as_slice(), hd)), cs, kvd, cch, nconv);
            clip_heads(&mut qv[i], hd, Some(&w.q_clip), c.qk_clip);
            clip_heads(&mut k, hd, None, c.qk_clip);
            for h in v.chunks_mut(hd) {
                rmsnorm_inplace(h, None, c.eps);
            }
            clip_heads(&mut rv[i], nr, Some(&w.rel_clip), c.rel_clip);
            if !swa {
                qv[i].iter_mut().for_each(|x| *x *= tau[i]);
                rv[i].iter_mut().for_each(|x| *x *= tau[i]);
            }
            let kc = &mut st.kc[slot];
            let vc = &mut st.vc[slot];
            kc.truncate(p * kvd);
            vc.truncate(p * kvd);
            kc.extend_from_slice(&k);
            vc.extend_from_slice(&v);
            let (kc, vc) = (&*kc, &*vc);
            t_convkv += tc.elapsed();
            let t0 = if swa { (p + 1).saturating_sub(c.swa) } else { 0 };
            let scale = 1.0 / (hd as f32).sqrt();
            let (qi, ri, si, gi) = (&qv[i], &rv[i], &sinks[i], &gate[i]);
            let group = nh / nkv;
            attn_out[i].par_chunks_mut(hd).enumerate().for_each(|(h, o)| {
                let q = &qi[h * hd..(h + 1) * hd];
                let r = &ri[h * nr..(h + 1) * nr];
                let sink = si[h];
                let kvh = h / group;
                let n_t = p + 1 - t0;
                let mut lg = vec![0f32; n_t];
                let mut mx = 0f32; // the sink logit (0 after shifting by t)
                for (j, t) in (t0..=p).enumerate() {
                    let d = p - t;
                    let bias = if d < extent { dot(&w.rel_bias[d * nr..(d + 1) * nr], r) } else { 0.0 } - sink;
                    let kr = &kc[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
                    let s = dot(q, kr) * scale + bias;
                    lg[j] = s;
                    mx = mx.max(s);
                }
                let mut sum = (-mx).exp();
                for s in lg.iter_mut() {
                    *s = exp_fast(*s - mx);
                    sum += *s;
                }
                o.fill(0.0);
                for (j, t) in (t0..=p).enumerate() {
                    let a = lg[j] / sum;
                    let vr = &vc[t * kvd + kvh * hd..t * kvd + (kvh + 1) * hd];
                    o.iter_mut().zip(vr).for_each(|(x, y)| *x += a * y);
                }
                let g = &gi[h * hd..(h + 1) * hd];
                o.iter_mut().zip(g).for_each(|(x, y)| *x *= sigmoid_fast(*y));
            });
        }
        padd(2, t_att);
        PROF[8].fetch_add(t_convkv.as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        PROF[2].fetch_sub(t_convkv.as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
        let aq = quant_all(&attn_out);
        let ar: Vec<&QAct> = aq.iter().collect();
        let o = mm(&w.wo, &ar, e);
        let ts = std::time::Instant::now();
        let mut new_cur: Vec<Vec<f32>> = Vec::with_capacity(n);
        for i in 0..n {
            let cs = &mut self.seqs[entries[i].0].conv[slot];
            let oc = convolve(&o[i], &w.post_conv, None, cs, 2 * kvd, cch, nconv);
            new_cur.push(oc);
        }
        if ip % c.block == 0 {
            for i in 0..n {
                blocks[i].push(std::mem::take(&mut cur[i]));
            }
        } else {
            for i in 0..n {
                add_inplace(&mut new_cur[i], &cur[i]);
            }
        }
        let ffn_inp = new_cur;
        padd(9, ts);
        let ts = std::time::Instant::now();

        // ---- MoE
        let mut h: Vec<Vec<f32>> = (0..n)
            .into_par_iter()
            .map(|i| mix(&blocks[i], &ffn_inp[i], &w.ffn_res_query, e).pop().unwrap())
            .collect();
        if let Some(msgs) = messages {
            let lw = &self.loops[ip - c.loop_start];
            let mr: Vec<&Vec<f32>> = msgs.iter().map(|m| &m[3]).collect();
            self.control(lw, 3, &mut h, &mr);
        }
        h.par_iter_mut().for_each(|x| rmsnorm_inplace(x, Some(&w.ffn_norm), c.eps));
        let hq = quant_all(&h);
        let hr: Vec<&QAct> = hq.iter().collect();
        padd(10, ts);
        let logits = mm(&w.gate_inp, &hr, c.n_expert);
        let ts = std::time::Instant::now();
        // routing: sigmoid probs, biased selection, normalized weights
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.n_expert];
        for i in 0..n {
            let probs: Vec<f32> = logits[i].iter().map(|&x| sigmoid(x)).collect();
            let mut idx: Vec<usize> = (0..c.n_expert).collect();
            let sel = |j: usize| probs[j] + w.probs_b.as_ref().map_or(0.0, |b| b[j]);
            idx.sort_by(|&a, &b| sel(b).partial_cmp(&sel(a)).unwrap());
            let top = &idx[..c.n_used];
            let sum: f32 = top.iter().map(|&j| probs[j]).sum::<f32>() + 1e-20;
            for &j in top {
                by_expert[j].push((i, probs[j] / sum * c.w_scale));
            }
        }
        padd(11, ts);
        let mut moe = vec![vec![0f32; e]; n];
        let ff = c.n_ff;
        let te = std::time::Instant::now();
        let active: Vec<usize> = (0..c.n_expert).filter(|&x| !by_expert[x].is_empty()).collect();
        // all selected experts' gate_up in one parallel region
        let jobs: Vec<(WMat, Vec<&QAct>)> = active
            .iter()
            .map(|&ex| (w.gate_up.rows_view(ex * 2 * ff, 2 * ff), by_expert[ex].iter().map(|&(i, _)| &hq[i]).collect()))
            .collect();
        let mut gus: Vec<Vec<Vec<f32>>> = vec![Vec::new(); active.len()];
        ft_cpu::matmul_multi(&jobs, &mut gus);
        let acts: Vec<Vec<QAct>> = gus
            .par_iter()
            .zip(&active)
            .map(|(rows, &ex)| {
                let gs = w.gate_up_s.as_ref().map_or(1.0, |s| s[ex]);
                rows.iter()
                    .map(|v| {
                        let (g, u) = v.split_at(ff);
                        let a: Vec<f32> = g
                            .iter()
                            .zip(u)
                            .map(|(&g, &u)| {
                                let (g, u) = (g * gs, u * gs);
                                let act = c.situ_beta * tanh_fast(g / c.situ_beta) * sigmoid_fast(g);
                                let up = if c.situ_lb > 0.0 { c.situ_lb * tanh_fast(u / c.situ_lb) } else { u };
                                act * up
                            })
                            .collect();
                        QAct::quantize(&a)
                    })
                    .collect()
            })
            .collect();
        let jobs: Vec<(WMat, Vec<&QAct>)> = active
            .iter()
            .zip(&acts)
            .map(|(&ex, a)| (w.down.rows_view(ex * e, e), a.iter().collect()))
            .collect();
        let mut ys: Vec<Vec<Vec<f32>>> = vec![Vec::new(); active.len()];
        ft_cpu::matmul_multi(&jobs, &mut ys);
        for (ai, &ex) in active.iter().enumerate() {
            let ds = w.down_s.as_ref().map_or(1.0, |s| s[ex]);
            for (k, &(i, wt)) in by_expert[ex].iter().enumerate() {
                let wt = wt * ds;
                moe[i].iter_mut().zip(&ys[ai][k]).for_each(|(a, b)| *a += wt * b);
            }
        }
        padd(1, te);
        for i in 0..n {
            let cs = &mut self.seqs[entries[i].0].conv[slot];
            let mut out = convolve(&moe[i], &w.ffn_post_conv, None, cs, 2 * kvd + e, cch, nconv);
            add_inplace(&mut out, &ffn_inp[i]);
            cur[i] = out;
        }
        Ok(())
    }
}
