//! Qwen3.5 / Qwen3.6 / Qwen3.8 dense hybrid (GGUF arch `qwen35`): every
//! `full_attention_interval`-th layer is gated GQA attention (partial NeoX
//! RoPE, q/k RMSNorm, sigmoid output gate); the rest are Gated DeltaNet
//! linear-attention layers (causal depthwise conv(4) + SiLU, L2-normed q/k,
//! per-head decay exp(softplus(α+dt)·A), delta-rule state update, gated
//! RMSNorm). Semantics follow llama.cpp's `qwen35` graph so GGUF files
//! converted by it load as-is.
//!
//! CPU execution: every projection runs as one batched matmul over all
//! entries of a step (decode batch or prefill chunk), so weights stream
//! from DRAM once per step; recurrences and attention run per entry in
//! order, parallel over heads.

use crate::ops::*;
use anyhow::{Context, Result};
use ft_cpu::{matmul, QAct, WMat, WType};
use ft_gguf::Gguf;
use rayon::prelude::*;
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Config {
    pub n_layer: usize,
    pub n_nextn: usize,
    pub hidden: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_rot: usize,
    pub rope_base: f32,
    pub eps: f32,
    pub conv_k: usize,
    /// per-head key/value dim of the linear layers (ssm.state_size)
    pub d_state: usize,
    pub n_kh: usize,
    pub n_vh: usize,
    pub d_inner: usize,
    pub full_interval: usize,
    pub vocab: usize,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let u = |k: &str| g.arch_u64(k).with_context(|| format!("missing {}.{k}", g.arch()));
        let f = |k: &str| g.arch_f64(k).with_context(|| format!("missing {}.{k}", g.arch()));
        let hidden = u("embedding_length")? as usize;
        let head_dim = u("attention.key_length")? as usize;
        let tok = g.tensor("token_embd.weight")?;
        Ok(Self {
            // block_count includes the MTP/NextN draft block(s) appended
            // after the trunk; those are not part of the main pass
            n_layer: (u("block_count")? - g.arch_u64("nextn_predict_layers").unwrap_or(0)) as usize,
            n_nextn: g.arch_u64("nextn_predict_layers").unwrap_or(0) as usize,
            hidden,
            n_ff: u("feed_forward_length")? as usize,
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
}

struct LinW {
    qkv: WMat,
    gate: WMat,
    alpha: WMat,
    beta: WMat,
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

struct Layer {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer,
    gate: WMat,
    up: WMat,
    down: WMat,
}

/// Per-sequence recurrent + KV state.
pub struct SlotState {
    pub pos: usize,
    /// per linear layer: last (conv_k-1) inputs, [conv_k-1][conv_dim]
    conv: Vec<Vec<f32>>,
    /// per linear layer: [n_vh][dv][dk] delta-rule state
    ssm: Vec<Vec<f32>>,
    /// per attention layer: [pos][n_kv*hd]
    kc: Vec<Vec<f32>>,
    vc: Vec<Vec<f32>>,
}

pub struct Qwen35 {
    pub cfg: Config,
    _g: Arc<Gguf>,
    embd: WMat,
    out_norm: Vec<f32>,
    lm_head: WMat,
    layers: Vec<Layer>,
    inv_freq: Vec<f32>,
    pub slots: Vec<SlotState>,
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

impl Qwen35 {
    pub fn load(g: Arc<Gguf>, max_batch: usize, max_seq: usize) -> Result<Self> {
        let cfg = Config::from_gguf(&g)?;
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
                    qkv: wmat(&g, &p("attn_qkv.weight"))?,
                    gate: wmat(&g, &p("attn_gate.weight"))?,
                    alpha: wmat(&g, &p("ssm_alpha.weight"))?,
                    beta: wmat(&g, &p("ssm_beta.weight"))?,
                    conv: vecf(&g, &p("ssm_conv1d.weight"))?,
                    dt_bias: vecf(&g, &p("ssm_dt.bias"))?,
                    a: vecf(&g, &p("ssm_a"))?,
                    norm: vecf(&g, &p("ssm_norm.weight"))?,
                    out: wmat(&g, &p("ssm_out.weight"))?,
                })
            };
            layers.push(Layer {
                attn_norm: vecf(&g, &p("attn_norm.weight"))?,
                post_norm: vecf(&g, &p("post_attention_norm.weight"))?,
                mixer,
                gate: wmat(&g, &p("ffn_gate.weight"))?,
                up: wmat(&g, &p("ffn_up.weight"))?,
                down: wmat(&g, &p("ffn_down.weight"))?,
            });
        }
        let embd = wmat(&g, "token_embd.weight")?;
        let lm_head = if g.tensors.contains_key("output.weight") {
            wmat(&g, "output.weight")?
        } else {
            embd
        };
        let inv_freq = (0..cfg.n_rot / 2)
            .map(|i| cfg.rope_base.powf(-2.0 * i as f32 / cfg.n_rot as f32))
            .collect();
        let mut m = Self {
            out_norm: vecf(&g, "output_norm.weight")?,
            embd,
            lm_head,
            layers,
            inv_freq,
            slots: Vec::new(),
            max_seq,
            cfg,
            _g: g,
        };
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
        }
    }

    pub fn reset_slot(&mut self, s: usize) {
        let st = &mut self.slots[s];
        st.pos = 0;
        st.conv.iter_mut().for_each(|v| v.fill(0.0));
        st.ssm.iter_mut().for_each(|v| v.fill(0.0));
        st.kc.iter_mut().for_each(Vec::clear);
        st.vc.iter_mut().for_each(Vec::clear);
    }

    /// Bytes of weights streamed per forward step (for bandwidth reports).
    pub fn weight_bytes(&self) -> usize {
        let mut b = self.lm_head.bytes();
        for l in &self.layers {
            b += l.gate.bytes() + l.up.bytes() + l.down.bytes();
            b += match &l.mixer {
                Mixer::Lin(w) => w.qkv.bytes() + w.gate.bytes() + w.alpha.bytes() + w.beta.bytes() + w.out.bytes(),
                Mixer::Attn(w) => w.q.bytes() + w.k.bytes() + w.v.bytes() + w.o.bytes(),
            };
        }
        b
    }

    /// One step over `entries` = (slot, token). Entries of the same slot
    /// must be consecutive positions in order (a prefill chunk); entries of
    /// different slots are a decode batch. Returns logits for entries whose
    /// `want` flag is set, in order.
    pub fn forward(&mut self, entries: &[(usize, u32)], want: &[bool]) -> Result<Vec<Vec<f32>>> {
        let t_fwd = std::time::Instant::now();
        let c = self.cfg.clone();
        let n = entries.len();
        let h = c.hidden;
        // positions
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
        let mut x: Vec<Vec<f32>> = entries
            .par_iter()
            .map(|&(_, t)| {
                let mut v = vec![0f32; h];
                self.embd.row_f32(t as usize, &mut v);
                v
            })
            .collect();
        let mut qa: Vec<QAct> = vec![QAct::new(h); n];
        let mut lin_i = 0;
        let mut attn_i = 0;
        for li in 0..c.n_layer {
            // pre-norm -> quantized activations
            {
                let an = &self.layers[li].attn_norm;
                qa.par_iter_mut().zip(&x).for_each(|(q, xi)| {
                    let mut t = vec![0f32; h];
                    rmsnorm(xi, Some(an), c.eps, &mut t);
                    q.set(&t);
                });
            }
            let qr: Vec<&QAct> = qa.iter().collect();
            let mixed: Vec<Vec<f32>> = if c.is_attn(li) {
                let o = self.full_attn(&c, li, attn_i, entries, &pos, &qr)?;
                attn_i += 1;
                o
            } else {
                let o = self.linear_attn(&c, li, lin_i, entries, &qr)?;
                lin_i += 1;
                o
            };
            let layer = &self.layers[li];
            // residual, post-norm, FFN
            x.par_iter_mut().zip(&mixed).for_each(|(xi, m)| add_inplace(xi, m));
            qa.par_iter_mut().zip(&x).for_each(|(q, xi)| {
                let mut t = vec![0f32; h];
                rmsnorm(xi, Some(&layer.post_norm), c.eps, &mut t);
                q.set(&t);
            });
            let qr: Vec<&QAct> = qa.iter().collect();
            let mut g = vec![vec![0f32; c.n_ff]; n];
            let mut u = vec![vec![0f32; c.n_ff]; n];
            mm(&layer.gate, &qr, &mut g);
            mm(&layer.up, &qr, &mut u);
            let act: Vec<QAct> = g
                .par_iter_mut()
                .zip(&u)
                .map(|(gi, ui)| {
                    for (a, &b) in gi.iter_mut().zip(ui) {
                        *a = silu(*a) * b;
                    }
                    QAct::quantize(gi)
                })
                .collect();
            let ar: Vec<&QAct> = act.iter().collect();
            let mut d = vec![vec![0f32; h]; n];
            mm(&layer.down, &ar, &mut d);
            x.par_iter_mut().zip(&d).for_each(|(xi, di)| add_inplace(xi, di));
        }
        // commit positions
        for (&(s, _), &p) in entries.iter().zip(&pos) {
            self.slots[s].pos = self.slots[s].pos.max(p + 1);
        }
        // logits for requested entries
        let sel: Vec<usize> = (0..n).filter(|&i| want[i]).collect();
        let qf: Vec<QAct> = sel
            .par_iter()
            .map(|&i| {
                let mut t = vec![0f32; h];
                rmsnorm(&x[i], Some(&self.out_norm), c.eps, &mut t);
                QAct::quantize(&t)
            })
            .collect();
        let qr: Vec<&QAct> = qf.iter().collect();
        let mut logits = vec![vec![0f32; c.vocab]; sel.len()];
        if !sel.is_empty() {
            mm(&self.lm_head, &qr, &mut logits);
        }
        prof_add(3, t_fwd);
        Ok(logits)
    }

    fn linear_attn(
        &mut self,
        c: &Config,
        layer_idx: usize,
        li: usize,
        entries: &[(usize, u32)],
        xs: &[&QAct],
    ) -> Result<Vec<Vec<f32>>> {
        let Mixer::Lin(w) = &self.layers[layer_idx].mixer else { unreachable!() };
        let n = xs.len();
        let (cd, di, nvh, nkh, dk, dv) = (c.conv_dim(), c.d_inner, c.n_vh, c.n_kh, c.d_state, c.dv());
        let kd = c.key_dim();
        let mut qkv = vec![vec![0f32; cd]; n];
        let mut z = vec![vec![0f32; di]; n];
        let mut al = vec![vec![0f32; nvh]; n];
        let mut be = vec![vec![0f32; nvh]; n];
        mm(&w.qkv, xs, &mut qkv);
        mm(&w.gate, xs, &mut z);
        mm(&w.alpha, xs, &mut al);
        mm(&w.beta, xs, &mut be);
        let kc = c.conv_k;
        let scale = 1.0 / (dk as f32).sqrt();
        let mut outs = vec![vec![0f32; di]; n];
        let t_rec = std::time::Instant::now();
        // phase A (per entry, in order): conv + SiLU, L2 norms, gates
        let mut ys: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut decays = vec![vec![0f32; nvh]; n];
        let mut betas = vec![vec![0f32; nvh]; n];
        for i in 0..n {
            let conv_state = &mut self.slots[entries[i].0].conv[li];
            let cur = &qkv[i];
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
                decays[i][hv] = (softplus(al[i][hv] + w.dt_bias[hv]) * w.a[hv]).exp();
                betas[i][hv] = sigmoid(be[i][hv]);
            }
            ys.push(y);
        }
        // phase B: runs of consecutive same-slot entries; parallel over
        // (run, value head), each walking its run's tokens in order
        let mut runs: Vec<(usize, usize, usize)> = Vec::new(); // (slot, start, end)
        for i in 0..n {
            match runs.last_mut() {
                Some(r) if r.0 == entries[i].0 => r.2 = i + 1,
                _ => runs.push((entries[i].0, i, i + 1)),
            }
        }
        struct P(*mut f32);
        unsafe impl Send for P {}
        unsafe impl Sync for P {}
        let out_ptrs: Vec<P> = outs.iter_mut().map(|o| P(o.as_mut_ptr())).collect();
        let state_ptrs: Vec<P> = runs.iter().map(|r| P(self.slots[r.0].ssm[li].as_mut_ptr())).collect();
        {
            let mut seen = std::collections::HashSet::new();
            for r in &runs {
                anyhow::ensure!(seen.insert(r.0), "entries of a slot must be consecutive");
            }
        }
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
                // gated RMSNorm: norm(o) * w * silu(z)
                let zz = &z[i][hv * dv..(hv + 1) * dv];
                let r = 1.0 / (dot(o, o) / dv as f32 + c.eps).sqrt();
                for j in 0..dv {
                    o[j] = o[j] * r * w.norm[j] * silu(zz[j]);
                }
            }
        });
        prof_add(1, t_rec);
        let qo: Vec<QAct> = outs.par_iter().map(|o| QAct::quantize(o)).collect();
        let qr: Vec<&QAct> = qo.iter().collect();
        let mut y = vec![vec![0f32; c.hidden]; n];
        mm(&w.out, &qr, &mut y);
        Ok(y)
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
        let mut qf = vec![vec![0f32; nh * hd * 2]; n];
        let mut kk = vec![vec![0f32; nkv * hd]; n];
        let mut vv = vec![vec![0f32; nkv * hd]; n];
        mm(&w.q, xs, &mut qf);
        mm(&w.k, xs, &mut kk);
        mm(&w.v, xs, &mut vv);
        let scale = 1.0 / (hd as f32).sqrt();
        let group = nh / nkv;
        let mut outs = vec![vec![0f32; nh * hd]; n];
        let t_att = std::time::Instant::now();
        for i in 0..n {
            let p = pos[i];
            // k: norm + rope, append k/v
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
        let qo: Vec<QAct> = outs.par_iter().map(|o| QAct::quantize(o)).collect();
        let qr: Vec<&QAct> = qo.iter().collect();
        let mut y = vec![vec![0f32; c.hidden]; n];
        mm(&w.o, &qr, &mut y);
        Ok(y)
    }
}

/// Coarse section timers (FT_PROF=1): matmul / linear-attn recurrence /
/// attention core; everything else is the remainder of forward().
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
    format!("matmul {:.0}ms  lin-recur {:.0}ms  attn-core {:.0}ms  forward-total {:.0}ms", g(0), g(1), g(2), g(3))
}

fn mm(w: &WMat, xs: &[&QAct], ys: &mut [Vec<f32>]) {
    let t = std::time::Instant::now();
    let mut yr: Vec<&mut [f32]> = ys.iter_mut().map(|v| v.as_mut_slice()).collect();
    matmul(w, xs, &mut yr);
    prof_add(0, t);
}

/// Fused gated delta-rule step for one value head; state rows indexed by
/// value dim, columns by key dim: S ← decay·S; d = β(v − S k); S += d kᵀ;
/// o = S q — one pass over the state.
#[inline]
fn delta_rule_step(s: &mut [f32], q: &[f32], k: &[f32], v: &[f32], decay: f32, beta: f32, o: &mut [f32], dk: usize) {
    debug_assert!(dk % 8 == 0);
    for j in 0..v.len() {
        let row = &mut s[j * dk..(j + 1) * dk];
        // 8 independent lanes so LLVM emits packed FMAs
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
