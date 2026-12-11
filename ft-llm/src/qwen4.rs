//! Qwen4 MoE (GGUF arch `qwen4exp`, e.g. Qwen4-35B-A3B). Semantics follow
//! llama.cpp `src/models/qwen4exp.cpp`:
//!
//! * hyper-connections: the residual is `hc` parallel streams `[hc][hidden]`
//!   (initialised to copies of the embedding). Every block input is an
//!   "HC mix" — per-stream RMSNorm (gamma folded to 1+w), a low-rank
//!   down/SiLU/up projection giving a per-element sigmoid gate, then the
//!   mean over streams — and every block output is scattered back with
//!   per-stream weights `2·sigmoid(inject)`. The final mix replaces the
//!   output norm.
//! * Gated DeltaNet linear attention (as Qwen3.5, but the output norm is
//!   gated by sigmoid(z), not SiLU) on 3 of every 4 layers; gated GQA
//!   attention with partial NeoX rope on the rest.
//! * QSA sparse attention on the full-attention layers: an indexer picks the
//!   top `indexer_top_k / compress_ratio` blocks of `compress_ratio` cells
//!   plus the incomplete tail. While a sequence is no longer than the budget
//!   every block is picked, so this implementation attends densely; beyond
//!   it, it is an approximation (see `Qwen4::load`).
//! * PLE n-gram hash embeddings on one layer: 16 rows of a 160M-row q5_0
//!   table gathered by hashed 2-/3-grams, a gated key/query injection and a
//!   dilated causal depthwise conv over the hc-wide residual.
//! * MoE: softmax top-k over `n_expert` with normalised weights + a
//!   sigmoid-gated shared expert.

use crate::ops::*;
use anyhow::{Context, Result};
use ft_cpu::{matmul, QAct, WMat, WType};
use ft_gguf::Gguf;
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,
    pub hidden: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub conv_k: usize,
    pub d_state: usize,
    pub n_kh: usize,
    pub n_vh: usize,
    pub d_inner: usize,
    pub full_interval: usize,
    pub vocab: usize,
    pub n_expert: usize,
    pub n_used: usize,
    pub n_ff_exp: usize,
    pub n_ff_sh: usize,
    pub hc: usize,
    pub hc_lr: usize,
    pub idx_top_k: usize,
    pub ple_layer: Option<usize>,
    pub ple_ngram: usize,
    pub ple_per_gram: usize,
    pub ple_conv_k: usize,
    pub ple_eos: i64,
    pub ple_dim: usize,
    pub ple_mult: Vec<u64>,
    pub ple_off: Vec<u64>,
    pub ple_voc: Vec<u64>,
}

fn arr_u64(g: &Gguf, key: &str) -> Result<Vec<u64>> {
    let k = format!("{}.{key}", g.arch());
    let a = g.meta.get(&k).and_then(|v| v.as_arr()).with_context(|| format!("missing array {k}"))?;
    a.iter().map(|v| v.as_u64().with_context(|| format!("{k}: non-integer entry"))).collect()
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let u = |k: &str| g.arch_u64(k).with_context(|| format!("missing {}.{k}", g.arch()));
        let f = |k: &str| g.arch_f64(k).with_context(|| format!("missing {}.{k}", g.arch()));
        let hidden = u("embedding_length")? as usize;
        let head_dim = u("attention.key_length")? as usize;
        let tok = g.tensor("token_embd.weight")?;
        let ple_layers = arr_u64(g, "ple.layers").unwrap_or_default();
        anyhow::ensure!(ple_layers.len() <= 1, "only one PLE layer is supported");
        let ple_layer = ple_layers.first().map(|&l| l as usize);
        let (mut ple_mult, mut ple_off, mut ple_voc) = (vec![], vec![], vec![]);
        let (mut ple_ngram, mut ple_per_gram, mut ple_conv_k, mut ple_eos, mut ple_dim) = (0, 0, 0, 0, 0);
        if ple_layer.is_some() {
            ple_ngram = u("ple.ngram_size")? as usize;
            ple_per_gram = u("ple.heads_per_ngram")? as usize;
            ple_conv_k = u("ple.conv_kernel")? as usize;
            ple_eos = u("ple.eos_token_id")? as i64;
            ple_dim = u("embedding_length_per_layer_input")? as usize;
            ple_mult = arr_u64(g, "ple.layer_multipliers")?;
            ple_off = arr_u64(g, "ple.head_offsets")?;
            ple_voc = arr_u64(g, "ple.head_vocab_sizes")?;
            let nh = (ple_ngram - 1) * ple_per_gram;
            anyhow::ensure!(ple_mult.len() >= ple_ngram && ple_off.len() >= nh && ple_voc.len() >= nh, "PLE metadata too short");
        }
        Ok(Self {
            n_layer: (u("block_count")? - g.arch_u64("nextn_predict_layers").unwrap_or(0)) as usize,
            hidden,
            n_head: u("attention.head_count")? as usize,
            n_kv: u("attention.head_count_kv")? as usize,
            head_dim,
            n_rot: u("rope.dimension_count").unwrap_or(head_dim as u64) as usize,
            rope_base: f("rope.freq_base").unwrap_or(1e7) as f32,
            eps: f("attention.layer_norm_rms_epsilon").unwrap_or(1e-6) as f32,
            conv_k: u("ssm.conv_kernel")? as usize,
            d_state: u("ssm.state_size")? as usize,
            n_kh: u("ssm.group_count")? as usize,
            n_vh: u("ssm.time_step_rank")? as usize,
            d_inner: u("ssm.inner_size")? as usize,
            full_interval: u("full_attention_interval").unwrap_or(4) as usize,
            vocab: tok.dims[1] as usize,
            n_expert: u("expert_count")? as usize,
            n_used: u("expert_used_count")? as usize,
            n_ff_exp: u("expert_feed_forward_length")? as usize,
            n_ff_sh: u("expert_shared_feed_forward_length")? as usize,
            hc: u("hyper_connection.count")? as usize,
            hc_lr: u("hyper_connection.low_rank")? as usize,
            idx_top_k: u("attention.indexer.top_k").unwrap_or(u64::MAX) as usize,
            ple_layer,
            ple_ngram,
            ple_per_gram,
            ple_conv_k,
            ple_eos,
            ple_dim,
            ple_mult,
            ple_off,
            ple_voc,
        })
    }
    pub fn is_attn(&self, l: usize) -> bool {
        (l + 1) % self.full_interval == 0
    }
    fn key_dim(&self) -> usize {
        self.d_state * self.n_kh
    }
    fn conv_dim(&self) -> usize {
        2 * self.key_dim() + self.d_inner
    }
    fn dv(&self) -> usize {
        self.d_inner / self.n_vh
    }
    fn hc_dim(&self) -> usize {
        self.hc * self.hidden
    }
    fn ple_heads(&self) -> usize {
        (self.ple_ngram.saturating_sub(1)) * self.ple_per_gram
    }
    /// dilated conv history length in tokens
    fn ple_hist(&self) -> usize {
        (self.ple_conv_k.saturating_sub(1)) * self.ple_ngram
    }
}

/// One hyper-connection mixer: [hc*hidden] -> mixed [hidden] (+ inject [hc]).
struct HcW {
    norm: Vec<f32>,
    /// hc_dim -> hc_lr (+ hc inject rows when merged)
    down: WMat,
    up: WMat,
    inject: bool,
}

struct LinW {
    qkvz: WMat,
    ba: WMat,
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    a: Vec<f32>,
    norm: Vec<f32>,
    out: WMat,
}

struct AttnW {
    q: WMat,
    k: WMat,
    v: WMat,
    o: WMat,
    qn: Vec<f32>,
    kn: Vec<f32>,
}

enum Mixer {
    Lin(LinW),
    Attn(AttnW),
}

struct MoeW {
    router: WMat,
    gate: WMat,
    up: WMat,
    down: WMat,
    sh_gate: WMat,
    sh_up: WMat,
    sh_down: WMat,
    sh_inp: Vec<f32>,
}

struct PleW {
    key: WMat,
    value: WMat,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// [hc_dim][conv_k]
    conv: Vec<f32>,
}

struct Layer {
    hc_attn: HcW,
    hc_ffn: HcW,
    mixer: Mixer,
    moe: MoeW,
    ple: Option<PleW>,
}

/// Per-sequence recurrent + KV state.
pub struct SlotState {
    pub pos: usize,
    conv: Vec<Vec<f32>>,
    ssm: Vec<Vec<f32>>,
    kc: Vec<Vec<f32>>,
    vc: Vec<Vec<f32>>,
    /// PLE: the last ple_hist normalized inputs, oldest first [hist][hc_dim]
    ple_hist: Vec<f32>,
    /// PLE: preceding tokens, most recent first (-1 = none)
    prev: Vec<i64>,
}

pub struct Qwen4 {
    pub cfg: Config,
    _g: Arc<Gguf>,
    embd: WMat,
    lm_head: WMat,
    hc_head: HcW,
    ple_table: Option<WMat>,
    layers: Vec<Layer>,
    inv_freq: Vec<f32>,
    pub slots: Vec<SlotState>,
    pub max_seq: usize,
    /// debug: when Some, the residual [n][hc*h] after every mixer and MoE
    pub dump: Option<Vec<Vec<f32>>>,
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

fn hcw(g: &Gguf, norm: &str, down: &str, down_inject: &str, up: &str) -> Result<HcW> {
    let (down, inject) = if !down_inject.is_empty() && g.tensors.contains_key(down_inject) {
        (wmat(g, down_inject)?, true)
    } else {
        (wmat(g, down)?, false)
    };
    Ok(HcW { norm: vecf(g, norm)?, down, up: wmat(g, up)?, inject })
}

fn mm(w: &WMat, xs: &[&QAct], rows: usize) -> Vec<Vec<f32>> {
    let t = std::time::Instant::now();
    let mut ys = vec![vec![0f32; rows]; xs.len()];
    {
        let mut yr: Vec<&mut [f32]> = ys.iter_mut().map(|v| v.as_mut_slice()).collect();
        matmul(w, xs, &mut yr);
    }
    prof_add(0, t);
    ys
}

fn quant_all(xs: &[Vec<f32>]) -> Vec<QAct> {
    xs.par_iter().map(|x| QAct::quantize(x)).collect()
}

/// per-stream RMSNorm of a [hc][hidden] row with a [hc][hidden] gamma
fn grouped_norm(x: &[f32], w: &[f32], hidden: usize, eps: f32) -> Vec<f32> {
    let mut o = vec![0f32; x.len()];
    for (s, (xs, os)) in x.chunks_exact(hidden).zip(o.chunks_exact_mut(hidden)).enumerate() {
        rmsnorm(xs, Some(&w[s * hidden..(s + 1) * hidden]), eps, os);
    }
    o
}

impl Qwen4 {
    pub fn load(g: Arc<Gguf>, max_batch: usize, max_seq: usize) -> Result<Self> {
        let cfg = Config::from_gguf(&g)?;
        if max_seq > cfg.idx_top_k {
            eprintln!(
                "qwen4: max_seq {max_seq} > QSA budget {}: attention beyond the budget is dense (sparse selection not implemented yet)",
                cfg.idx_top_k
            );
        }
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for l in 0..cfg.n_layer {
            let p = |s: &str| format!("blk.{l}.{s}");
            let mixer = if cfg.is_attn(l) {
                Mixer::Attn(AttnW {
                    q: wmat(&g, &p("attn_q.weight"))?,
                    k: wmat(&g, &p("attn_k.weight"))?,
                    v: wmat(&g, &p("attn_v.weight"))?,
                    o: wmat(&g, &p("attn_output.weight"))?,
                    qn: vecf(&g, &p("attn_q_norm.weight"))?,
                    kn: vecf(&g, &p("attn_k_norm.weight"))?,
                })
            } else {
                Mixer::Lin(LinW {
                    qkvz: wmat(&g, &p("attn_qkv_gate.weight"))?,
                    ba: wmat(&g, &p("ssm_beta_alpha.weight"))?,
                    conv: vecf(&g, &p("ssm_conv1d.weight"))?,
                    dt_bias: vecf(&g, &p("ssm_dt.bias"))?,
                    a: vecf(&g, &p("ssm_a"))?,
                    norm: vecf(&g, &p("ssm_norm.weight"))?,
                    out: wmat(&g, &p("ssm_out.weight"))?,
                })
            };
            let ple = if cfg.ple_layer == Some(l) {
                Some(PleW {
                    key: wmat(&g, &p("ple_key.weight"))?,
                    value: wmat(&g, &p("ple_value.weight"))?,
                    norm_key: vecf(&g, &p("ple_norm_key.weight"))?,
                    norm_query: vecf(&g, &p("ple_norm_query.weight"))?,
                    norm_conv: vecf(&g, &p("ple_norm_conv.weight"))?,
                    conv: vecf(&g, &p("ple_conv1d.weight"))?,
                })
            } else {
                None
            };
            layers.push(Layer {
                hc_attn: hcw(&g, &p("hc_attn_norm.weight"), &p("hc_attn_down.weight"), &p("hc_attn_down_inject.weight"), &p("hc_attn_up.weight"))?,
                hc_ffn: hcw(&g, &p("hc_ffn_norm.weight"), &p("hc_ffn_down.weight"), &p("hc_ffn_down_inject.weight"), &p("hc_ffn_up.weight"))?,
                mixer,
                moe: MoeW {
                    router: wmat(&g, &p("ffn_gate_inp.weight"))?,
                    gate: wmat(&g, &p("ffn_gate_exps.weight"))?,
                    up: wmat(&g, &p("ffn_up_exps.weight"))?,
                    down: wmat(&g, &p("ffn_down_exps.weight"))?,
                    sh_gate: wmat(&g, &p("ffn_gate_shexp.weight"))?,
                    sh_up: wmat(&g, &p("ffn_up_shexp.weight"))?,
                    sh_down: wmat(&g, &p("ffn_down_shexp.weight"))?,
                    sh_inp: vecf(&g, &p("ffn_gate_inp_shexp.weight"))?,
                },
                ple,
            });
        }
        let embd = wmat(&g, "token_embd.weight")?;
        let lm_head = if g.tensors.contains_key("output.weight") { wmat(&g, "output.weight")? } else { embd };
        let hc_head = hcw(&g, "output_hc_norm.weight", "output_hc_down.weight", "", "output_hc_up.weight")?;
        let ple_table = if cfg.ple_layer.is_some() { Some(wmat(&g, "per_layer_token_embd.weight")?) } else { None };
        let inv_freq = (0..cfg.n_rot / 2).map(|i| cfg.rope_base.powf(-2.0 * i as f32 / cfg.n_rot as f32)).collect();
        let mut m = Self { embd, lm_head, hc_head, ple_table, layers, inv_freq, slots: Vec::new(), max_seq, cfg, _g: g, dump: None };
        for _ in 0..max_batch {
            let s = m.new_slot();
            m.slots.push(s);
        }
        Ok(m)
    }

    fn new_slot(&self) -> SlotState {
        let c = &self.cfg;
        let n_lin = (0..c.n_layer).filter(|&l| !c.is_attn(l)).count();
        let n_attn = c.n_layer - n_lin;
        SlotState {
            pos: 0,
            conv: vec![vec![0.0; (c.conv_k - 1) * c.conv_dim()]; n_lin],
            ssm: vec![vec![0.0; c.n_vh * c.dv() * c.d_state]; n_lin],
            kc: vec![Vec::new(); n_attn],
            vc: vec![Vec::new(); n_attn],
            ple_hist: vec![0.0; c.ple_hist() * c.hc_dim()],
            prev: vec![-1; c.ple_ngram.saturating_sub(1)],
        }
    }

    pub fn reset_slot(&mut self, s: usize) {
        let st = &mut self.slots[s];
        st.pos = 0;
        st.conv.iter_mut().for_each(|v| v.fill(0.0));
        st.ssm.iter_mut().for_each(|v| v.fill(0.0));
        st.kc.iter_mut().for_each(Vec::clear);
        st.vc.iter_mut().for_each(Vec::clear);
        st.ple_hist.fill(0.0);
        st.prev.fill(-1);
    }

    /// Weight bytes read per decode token (dense parts + n_used experts).
    pub fn active_bytes(&self) -> usize {
        let c = &self.cfg;
        let hcb = |h: &HcW| h.down.bytes() + h.up.bytes();
        let mut b = self.lm_head.bytes() + hcb(&self.hc_head);
        for l in &self.layers {
            b += hcb(&l.hc_attn) + hcb(&l.hc_ffn);
            b += match &l.mixer {
                Mixer::Lin(w) => w.qkvz.bytes() + w.ba.bytes() + w.out.bytes(),
                Mixer::Attn(w) => w.q.bytes() + w.k.bytes() + w.v.bytes() + w.o.bytes(),
            };
            let m = &l.moe;
            b += m.router.bytes() + m.sh_gate.bytes() + m.sh_up.bytes() + m.sh_down.bytes();
            b += c.n_used * (m.gate.bytes() + m.up.bytes() + m.down.bytes()) / c.n_expert;
            if let Some(p) = &l.ple {
                b += p.key.bytes() + p.value.bytes();
            }
        }
        b
    }

    /// PLE rows for one token given its predecessors (most recent first).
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
        let mut rows = vec![0usize; c.ple_heads()];
        for n in 2..=n_gram {
            let mut mixed = (ctx[0] as u64).wrapping_mul(c.ple_mult[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(c.ple_mult[j]);
            }
            let base = (n - 2) * c.ple_per_gram;
            for gi in 0..c.ple_per_gram {
                let h = base + gi;
                rows[h] = (mixed % c.ple_voc[h] + c.ple_off[h]) as usize;
            }
        }
        rows
    }

    /// One step over `entries` = (slot, token); same contract as Qwen35::forward.
    pub fn forward(&mut self, entries: &[(usize, u32)], want: &[bool]) -> Result<Vec<Vec<f32>>> {
        let t_fwd = std::time::Instant::now();
        let c = self.cfg.clone();
        let n = entries.len();
        let (h, hc) = (c.hidden, c.hc);
        let mut pos = Vec::with_capacity(n);
        {
            let mut next: std::collections::HashMap<usize, usize> = Default::default();
            for &(s, _) in entries {
                let p = next.entry(s).or_insert(self.slots[s].pos);
                anyhow::ensure!(*p < self.max_seq, "sequence exceeds max_seq {}", self.max_seq);
                pos.push(*p);
                *p += 1;
            }
        }
        // PLE gathers (token history walked in entry order)
        let ple_emb: Option<Vec<Vec<f32>>> = if let Some(tab) = &self.ple_table {
            let mut prev: std::collections::HashMap<usize, Vec<i64>> = Default::default();
            let mut all_rows = Vec::with_capacity(n);
            for &(s, t) in entries {
                let pv = prev.entry(s).or_insert_with(|| self.slots[s].prev.clone());
                all_rows.push(self.ple_rows(t, pv));
                pv.rotate_right(1);
                if !pv.is_empty() {
                    pv[0] = t as i64;
                }
            }
            for (s, pv) in prev {
                self.slots[s].prev = pv;
            }
            let d = c.ple_dim;
            Some(
                all_rows
                    .par_iter()
                    .map(|rows| {
                        let mut e = vec![0f32; rows.len() * d];
                        for (hh, &r) in rows.iter().enumerate() {
                            tab.row_f32(r, &mut e[hh * d..(hh + 1) * d]);
                        }
                        e
                    })
                    .collect(),
            )
        } else {
            None
        };
        // the wide residual starts as hc copies of the embedding
        let mut res: Vec<Vec<f32>> = entries
            .par_iter()
            .map(|&(_, t)| {
                let mut v = vec![0f32; h];
                self.embd.row_f32(t as usize, &mut v);
                v.repeat(hc)
            })
            .collect();
        let (mut lin_i, mut attn_i) = (0, 0);
        for li in 0..c.n_layer {
            if self.layers[li].ple.is_some() {
                self.ple(&c, li, entries, ple_emb.as_ref().unwrap(), &mut res);
            }
            let (cur, inj) = self.hc_mix(&c, &self.layers[li].hc_attn, &res);
            let cq = quant_all(&cur);
            let cr: Vec<&QAct> = cq.iter().collect();
            let out = if c.is_attn(li) {
                let o = self.full_attn(&c, li, attn_i, entries, &pos, &cr)?;
                attn_i += 1;
                o
            } else {
                let o = self.linear_attn(&c, li, lin_i, entries, &cr)?;
                lin_i += 1;
                o
            };
            hc_combine(&mut res, &out, &inj, h);
            if let Some(d) = &mut self.dump {
                d.push(res.concat());
            }
            let (cur, inj) = self.hc_mix(&c, &self.layers[li].hc_ffn, &res);
            let out = self.moe(&c, li, &cur);
            hc_combine(&mut res, &out, &inj, h);
            if let Some(d) = &mut self.dump {
                d.push(res.concat());
            }
        }
        for (&(s, _), &p) in entries.iter().zip(&pos) {
            self.slots[s].pos = self.slots[s].pos.max(p + 1);
        }
        let sel: Vec<usize> = (0..n).filter(|&i| want[i]).collect();
        let mut logits = Vec::new();
        if !sel.is_empty() {
            let rs: Vec<Vec<f32>> = sel.iter().map(|&i| std::mem::take(&mut res[i])).collect();
            let (cur, _) = self.hc_mix(&c, &self.hc_head, &rs);
            let q = quant_all(&cur);
            let qr: Vec<&QAct> = q.iter().collect();
            logits = mm(&self.lm_head, &qr, c.vocab);
        }
        prof_add(3, t_fwd);
        Ok(logits)
    }

    /// HC mix of each [hc*hidden] residual -> ([hidden] block input, [hc] inject)
    fn hc_mix(&self, c: &Config, w: &HcW, res: &[Vec<f32>]) -> (Vec<Vec<f32>>, Vec<Vec<f32>>) {
        let (h, hc, lr) = (c.hidden, c.hc, c.hc_lr);
        let xn: Vec<Vec<f32>> = res.par_iter().map(|x| grouped_norm(x, &w.norm, h, c.eps)).collect();
        let xq = quant_all(&xn);
        let xr: Vec<&QAct> = xq.iter().collect();
        let li = mm(&w.down, &xr, w.down.rows);
        let inv = 1.0 / hc as f32;
        let lo: Vec<Vec<f32>> = li.iter().map(|v| v[..lr].iter().map(|&x| silu(x * inv)).collect()).collect();
        let inj: Vec<Vec<f32>> =
            li.iter().map(|v| if w.inject { v[lr..lr + hc].iter().map(|&x| x * inv).collect() } else { Vec::new() }).collect();
        let lq = quant_all(&lo);
        let lr_: Vec<&QAct> = lq.iter().collect();
        let gate = mm(&w.up, &lr_, c.hc_dim());
        let mixed: Vec<Vec<f32>> = xn
            .par_iter()
            .zip(&gate)
            .map(|(x, g)| {
                let mut m = vec![0f32; h];
                for s in 0..hc {
                    for d in 0..h {
                        m[d] += x[s * h + d] * sigmoid(g[s * h + d]);
                    }
                }
                m.iter_mut().for_each(|v| *v *= inv);
                m
            })
            .collect();
        (mixed, inj)
    }

    fn ple(&mut self, c: &Config, li: usize, entries: &[(usize, u32)], emb: &[Vec<f32>], res: &mut [Vec<f32>]) {
        let w = self.layers[li].ple.as_ref().unwrap();
        let (h, hc, hcd) = (c.hidden, c.hc, c.hc_dim());
        let eq = quant_all(emb);
        let er: Vec<&QAct> = eq.iter().collect();
        let key = mm(&w.key, &er, hcd);
        let val = mm(&w.value, &er, h);
        let n = entries.len();
        // gated value (per stream) and its normalized copy (conv input)
        let gated: Vec<Vec<f32>> = (0..n)
            .into_par_iter()
            .map(|i| {
                let k = grouped_norm(&key[i], &w.norm_key, h, c.eps);
                let q = grouped_norm(&res[i], &w.norm_query, h, c.eps);
                let mut g = vec![0f32; hcd];
                for s in 0..hc {
                    let sc = dot(&k[s * h..(s + 1) * h], &q[s * h..(s + 1) * h]) / (h as f32).sqrt();
                    let mag = sc.abs().max(1e-6).sqrt();
                    let gt = sigmoid(sc.signum() * mag);
                    for d in 0..h {
                        g[s * h + d] = val[i][d] * gt;
                    }
                }
                g
            })
            .collect();
        let normed: Vec<Vec<f32>> = gated.par_iter().map(|g| grouped_norm(g, &w.norm_conv, h, c.eps)).collect();
        // dilated causal depthwise conv over [history | this step], in entry order per slot
        let (kk, dil, hist) = (c.ple_conv_k, c.ple_ngram, c.ple_hist());
        for i in 0..n {
            let st = &mut self.slots[entries[i].0];
            let hb = &mut st.ple_hist;
            let x = &normed[i];
            let r = &mut res[i];
            for ch in 0..hcd {
                let wc = &w.conv[ch * kk..(ch + 1) * kk];
                // tap k reads t - (K-1-k)*dil; k = K-1 is the current token
                let mut s = wc[kk - 1] * x[ch];
                for k in 0..kk - 1 {
                    let back = (kk - 1 - k) * dil; // 1..=hist
                    s += wc[k] * hb[(hist - back) * hcd + ch];
                }
                r[ch] += gated[i][ch] + silu(s);
            }
            if hist > 0 {
                hb.copy_within(hcd.., 0);
                hb[(hist - 1) * hcd..].copy_from_slice(x);
            }
        }
    }

    fn moe(&self, c: &Config, li: usize, cur: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let w = &self.layers[li].moe;
        let n = cur.len();
        let (h, ff, ffs) = (c.hidden, c.n_ff_exp, c.n_ff_sh);
        let xq = quant_all(cur);
        let xr: Vec<&QAct> = xq.iter().collect();
        let logits = mm(&w.router, &xr, c.n_expert);
        let te = std::time::Instant::now();
        let mut by_expert: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.n_expert];
        for i in 0..n {
            let mx = logits[i].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let p: Vec<f32> = logits[i].iter().map(|&x| (x - mx).exp()).collect();
            let mut idx: Vec<usize> = (0..c.n_expert).collect();
            idx.select_nth_unstable_by(c.n_used - 1, |&a, &b| p[b].partial_cmp(&p[a]).unwrap());
            let top = &idx[..c.n_used];
            let sum: f32 = top.iter().map(|&j| p[j]).sum();
            for &j in top {
                by_expert[j].push((i, p[j] / sum));
            }
        }
        let active: Vec<usize> = (0..c.n_expert).filter(|&x| !by_expert[x].is_empty()).collect();
        // gate + up of every active expert (and the shared expert) in one region
        let mut jobs: Vec<(WMat, Vec<&QAct>)> = Vec::with_capacity(2 * active.len() + 2);
        for &ex in &active {
            let xs: Vec<&QAct> = by_expert[ex].iter().map(|&(i, _)| &xq[i]).collect();
            jobs.push((w.gate.rows_view(ex * ff, ff), xs.clone()));
            jobs.push((w.up.rows_view(ex * ff, ff), xs));
        }
        jobs.push((w.sh_gate, xr.clone()));
        jobs.push((w.sh_up, xr.clone()));
        let mut gu: Vec<Vec<Vec<f32>>> = vec![Vec::new(); jobs.len()];
        ft_cpu::matmul_multi(&jobs, &mut gu);
        let swiglu = |g: &[f32], u: &[f32]| -> QAct {
            let a: Vec<f32> = g.iter().zip(u).map(|(&g, &u)| silu(g) * u).collect();
            QAct::quantize(&a)
        };
        let acts: Vec<Vec<QAct>> = (0..active.len() + 1)
            .into_par_iter()
            .map(|j| gu[2 * j].iter().zip(&gu[2 * j + 1]).map(|(g, u)| swiglu(g, u)).collect())
            .collect();
        let mut jobs: Vec<(WMat, Vec<&QAct>)> = active
            .iter()
            .zip(&acts)
            .map(|(&ex, a)| (w.down.rows_view(ex * h, h), a.iter().collect()))
            .collect();
        jobs.push((w.sh_down, acts[active.len()].iter().collect()));
        let mut ys: Vec<Vec<Vec<f32>>> = vec![Vec::new(); jobs.len()];
        ft_cpu::matmul_multi(&jobs, &mut ys);
        let mut out: Vec<Vec<f32>> = (0..n)
            .map(|i| {
                let sg = sigmoid(dot(&w.sh_inp, &cur[i]));
                ys[active.len()][i].iter().map(|&v| v * sg).collect()
            })
            .collect();
        for (ai, &ex) in active.iter().enumerate() {
            for (k, &(i, wt)) in by_expert[ex].iter().enumerate() {
                out[i].iter_mut().zip(&ys[ai][k]).for_each(|(a, b)| *a += wt * b);
            }
        }
        let _ = ffs;
        prof_add(1, te);
        out
    }

    fn linear_attn(&mut self, c: &Config, layer_idx: usize, li: usize, entries: &[(usize, u32)], xs: &[&QAct]) -> Result<Vec<Vec<f32>>> {
        let Mixer::Lin(w) = &self.layers[layer_idx].mixer else { unreachable!() };
        let n = xs.len();
        let (cd, di, nvh, nkh, dk, dv) = (c.conv_dim(), c.d_inner, c.n_vh, c.n_kh, c.d_state, c.dv());
        let kd = c.key_dim();
        let qkvz = mm(&w.qkvz, xs, cd + di);
        let ba = mm(&w.ba, xs, 2 * nvh);
        let kc = c.conv_k;
        let scale = 1.0 / (dk as f32).sqrt();
        let mut outs = vec![vec![0f32; di]; n];
        let t_rec = std::time::Instant::now();
        let mut ys: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut decays = vec![vec![0f32; nvh]; n];
        let mut betas = vec![vec![0f32; nvh]; n];
        for i in 0..n {
            let conv_state = &mut self.slots[entries[i].0].conv[li];
            let cur = &qkvz[i][..cd];
            let mut y = vec![0f32; cd];
            for ch in 0..cd {
                let wc = &w.conv[ch * kc..ch * kc + kc];
                let mut s = wc[kc - 1] * cur[ch];
                for t in 0..kc - 1 {
                    s += wc[t] * conv_state[t * cd + ch];
                }
                y[ch] = silu(s);
            }
            if kc > 1 {
                conv_state.copy_within(cd.., 0);
                let last = (kc - 2) * cd;
                conv_state[last..last + cd].copy_from_slice(cur);
            }
            for hh in 0..nkh {
                l2norm(&mut y[hh * dk..(hh + 1) * dk], c.eps);
                l2norm(&mut y[kd + hh * dk..kd + (hh + 1) * dk], c.eps);
            }
            y[..kd].iter_mut().for_each(|v| *v *= scale);
            for hv in 0..nvh {
                decays[i][hv] = (softplus(ba[i][nvh + hv] + w.dt_bias[hv]) * w.a[hv]).exp();
                betas[i][hv] = sigmoid(ba[i][hv]);
            }
            ys.push(y);
        }
        let mut runs: Vec<(usize, usize, usize)> = Vec::new();
        for i in 0..n {
            match runs.last_mut() {
                Some(r) if r.0 == entries[i].0 => r.2 = i + 1,
                _ => runs.push((entries[i].0, i, i + 1)),
            }
        }
        {
            let mut seen = std::collections::HashSet::new();
            for r in &runs {
                anyhow::ensure!(seen.insert(r.0), "entries of a slot must be consecutive");
            }
        }
        struct P(*mut f32);
        unsafe impl Send for P {}
        unsafe impl Sync for P {}
        let out_ptrs: Vec<P> = outs.iter_mut().map(|o| P(o.as_mut_ptr())).collect();
        let state_ptrs: Vec<P> = runs.iter().map(|r| P(self.slots[r.0].ssm[li].as_mut_ptr())).collect();
        let tasks: Vec<(usize, usize)> = (0..runs.len()).flat_map(|r| (0..nvh).map(move |h| (r, h))).collect();
        tasks.par_iter().for_each(|&(ri, hv)| {
            let (_, a, b) = runs[ri];
            let kh = hv % nkh;
            let s = unsafe { std::slice::from_raw_parts_mut(state_ptrs[ri].0.add(hv * dv * dk), dv * dk) };
            for i in a..b {
                let y = &ys[i];
                let q = &y[kh * dk..(kh + 1) * dk];
                let k = &y[kd + kh * dk..kd + (kh + 1) * dk];
                let v = &y[2 * kd + hv * dv..2 * kd + (hv + 1) * dv];
                let o = unsafe { std::slice::from_raw_parts_mut(out_ptrs[i].0.add(hv * dv), dv) };
                delta_rule_step(s, q, k, v, decays[i][hv], betas[i][hv], o, dk);
                // gated RMSNorm: norm(o) * w * sigmoid(z)
                let zz = &qkvz[i][cd + hv * dv..cd + (hv + 1) * dv];
                let r = 1.0 / (dot(o, o) / dv as f32 + c.eps).sqrt();
                for j in 0..dv {
                    o[j] = o[j] * r * w.norm[j] * sigmoid(zz[j]);
                }
            }
        });
        prof_add(2, t_rec);
        let qo = quant_all(&outs);
        let qr: Vec<&QAct> = qo.iter().collect();
        Ok(mm(&w.out, &qr, c.hidden))
    }

    fn full_attn(
        &mut self,
        c: &Config,
        layer_idx: usize,
        ai: usize,
        entries: &[(usize, u32)],
        pos: &[usize],
        xs: &[&QAct],
    ) -> Result<Vec<Vec<f32>>> {
        let Mixer::Attn(w) = &self.layers[layer_idx].mixer else { unreachable!() };
        let n = xs.len();
        let (nh, nkv, hd) = (c.n_head, c.n_kv, c.head_dim);
        let qf = mm(&w.q, xs, nh * hd * 2);
        let mut kk = mm(&w.k, xs, nkv * hd);
        let vv = mm(&w.v, xs, nkv * hd);
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut outs = vec![vec![0f32; nh * hd]; n];
        let t_att = std::time::Instant::now();
        for i in 0..n {
            let p = pos[i];
            let ki = &mut kk[i];
            for hh in 0..nkv {
                let kh = &mut ki[hh * hd..(hh + 1) * hd];
                rmsnorm_inplace(kh, Some(&w.kn), c.eps);
                rope_neox(kh, c.n_rot, p, &self.inv_freq);
            }
            let st = &mut self.slots[entries[i].0];
            let kc = &mut st.kc[ai];
            let vc = &mut st.vc[ai];
            kc.truncate(p * nkv * hd);
            vc.truncate(p * nkv * hd);
            kc.extend_from_slice(ki);
            vc.extend_from_slice(&vv[i]);
            let t_len = p + 1;
            let (kc, vc) = (&*kc, &*vc);
            let qfi = &qf[i];
            let inv_freq = &self.inv_freq;
            outs[i].par_chunks_mut(hd).enumerate().for_each(|(hh, o)| {
                let mut q = qfi[hh * 2 * hd..hh * 2 * hd + hd].to_vec();
                let gate = &qfi[hh * 2 * hd + hd..(hh + 1) * 2 * hd];
                rmsnorm_inplace(&mut q, Some(&w.qn), c.eps);
                rope_neox(&mut q, c.n_rot, p, inv_freq);
                let kvh = hh / group;
                let mut sc = vec![0f32; t_len];
                let mut mx = f32::NEG_INFINITY;
                for t in 0..t_len {
                    let kr = &kc[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                    let s = dot(&q, kr) * scale;
                    sc[t] = s;
                    mx = mx.max(s);
                }
                let mut sum = 0.0;
                for s in sc.iter_mut() {
                    *s = (*s - mx).exp();
                    sum += *s;
                }
                o.fill(0.0);
                for t in 0..t_len {
                    let vr = &vc[(t * nkv + kvh) * hd..(t * nkv + kvh + 1) * hd];
                    let a = sc[t] / sum;
                    for j in 0..hd {
                        o[j] += a * vr[j];
                    }
                }
                for j in 0..hd {
                    o[j] *= sigmoid(gate[j]);
                }
            });
        }
        prof_add(2, t_att);
        let qo = quant_all(&outs);
        let qr: Vec<&QAct> = qo.iter().collect();
        Ok(mm(&w.o, &qr, c.hidden))
    }
}

/// res_s += 2·sigmoid(inject_s) · out for every stream s
fn hc_combine(res: &mut [Vec<f32>], out: &[Vec<f32>], inj: &[Vec<f32>], h: usize) {
    res.par_iter_mut().zip(out).zip(inj).for_each(|((r, o), j)| {
        for (s, rs) in r.chunks_exact_mut(h).enumerate() {
            let wgt = 2.0 * sigmoid(j[s]);
            rs.iter_mut().zip(o).for_each(|(a, &b)| *a += wgt * b);
        }
    });
}

/// Section timers (FT_PROF): matmul / moe / recurrence+attention / forward total.
pub static PROF: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];
fn prof_add(i: usize, t: std::time::Instant) {
    PROF[i].fetch_add(t.elapsed().as_micros() as u64, std::sync::atomic::Ordering::Relaxed);
}
pub fn prof_report() -> String {
    let g = |i: usize| PROF[i].load(std::sync::atomic::Ordering::Relaxed) as f64 / 1e3;
    format!("dense-matmul {:.0}ms  moe {:.0}ms  recur+attn {:.0}ms  forward-total {:.0}ms", g(0), g(1), g(2), g(3))
}

#[inline]
fn delta_rule_step(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], decay: f32, beta: f32, o: &mut [f32], dk: usize) {
    debug_assert!(dk % 8 == 0);
    for j in 0..v.len() {
        let row = &mut s[j * dk..(j + 1) * dk];
        let mut acc = [0f32; 8];
        for (rc, kc) in row.chunks_exact_mut(8).zip(k.chunks_exact(8)) {
            for l in 0..8 {
                rc[l] *= decay;
                acc[l] += rc[l] * kc[l];
            }
        }
        let sk: f32 = acc.iter().sum();
        let d = (v[j] - sk) * beta;
        let mut acc = [0f32; 8];
        for ((rc, kc), qc) in row.chunks_exact_mut(8).zip(k.chunks_exact(8)).zip(q.chunks_exact(8)) {
            for l in 0..8 {
                rc[l] += d * kc[l];
                acc[l] += rc[l] * qc[l];
            }
        }
        o[j] = acc.iter().sum();
    }
}
