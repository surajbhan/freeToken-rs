//! Small float ops shared by the CPU model implementations.

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}
#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}
#[inline]
pub fn softplus(x: f32) -> f32 {
    if x > 20.0 {
        x
    } else {
        x.exp().ln_1p()
    }
}
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    // 8 independent partial sums so LLVM vectorizes without reassociation
    let mut acc = [0f32; 8];
    let n8 = a.len() / 8 * 8;
    for i in (0..n8).step_by(8) {
        for l in 0..8 {
            acc[l] += a[i + l] * b[i + l];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in n8..a.len() {
        s += a[i] * b[i];
    }
    s
}
pub fn add_inplace(a: &mut [f32], b: &[f32]) {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
}
pub fn rmsnorm(x: &[f32], w: Option<&[f32]>, eps: f32, out: &mut [f32]) {
    let ms = dot(x, x) / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    match w {
        Some(w) => {
            for i in 0..x.len() {
                out[i] = x[i] * r * w[i];
            }
        }
        None => {
            for i in 0..x.len() {
                out[i] = x[i] * r;
            }
        }
    }
}
pub fn rmsnorm_inplace(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let ms = dot(x, x) / x.len() as f32;
    let r = 1.0 / (ms + eps).sqrt();
    for i in 0..x.len() {
        x[i] *= r * w.map_or(1.0, |w| w[i]);
    }
}
/// x / max(||x||, eps)  (ggml_l2_norm)
pub fn l2norm(x: &mut [f32], eps: f32) {
    let n = dot(x, x).sqrt().max(eps);
    let r = 1.0 / n;
    x.iter_mut().for_each(|v| *v *= r);
}
/// NeoX RoPE on the first `n_rot` dims: pairs (i, i + n_rot/2).
pub fn rope_neox(v: &mut [f32], n_rot: usize, pos: usize, inv_freq: &[f32]) {
    let half = n_rot / 2;
    for i in 0..half {
        let th = pos as f32 * inv_freq[i];
        let (s, c) = th.sin_cos();
        let (a, b) = (v[i], v[i + half]);
        v[i] = a * c - b * s;
        v[i + half] = a * s + b * c;
    }
}
pub fn argmax(v: &[f32]) -> u32 {
    let mut bi = 0;
    for i in 1..v.len() {
        if v[i] > v[bi] {
            bi = i;
        }
    }
    bi as u32
}

/// exp(x) to ~1e-7 relative error (f in [-0.5, 0.5]), branch-free so loops over slices
/// auto-vectorize (2^n · P(f) with a degree-6 polynomial for 2^f).
#[inline(always)]
pub fn exp_fast(x: f32) -> f32 {
    let x = x.clamp(-87.0, 88.0);
    let t = x * std::f32::consts::LOG2_E;
    let n = t.round();
    let f = t - n;
    let p = 1.0
        + f * (0.693_147_2
            + f * (0.240_226_5 + f * (0.055_504_11 + f * (0.009_618_129 + f * (0.001_333_355_8 + f * 0.000_154_035_3)))));
    f32::from_bits(((n as i32 + 127) as u32) << 23) * p
}
#[inline(always)]
pub fn sigmoid_fast(x: f32) -> f32 {
    1.0 / (1.0 + exp_fast(-x))
}
#[inline(always)]
pub fn tanh_fast(x: f32) -> f32 {
    // 1 - 2/(e^{2x}+1); exact limits at ±inf, no cancellation issue for |x|<1e-4 worth caring about here
    1.0 - 2.0 / (exp_fast(2.0 * x) + 1.0)
}

#[cfg(test)]
mod fast_math_tests {
    use super::*;
    #[test]
    fn fast_math_accuracy() {
        let mut x = -30.0f32;
        while x < 30.0 {
            let (e, t, s) = (exp_fast(x), tanh_fast(x), sigmoid_fast(x));
            assert!((e - x.exp()).abs() <= 1e-5 * x.exp().max(1e-30), "exp {x}: {e} vs {}", x.exp());
            assert!((t - x.tanh()).abs() < 2e-6, "tanh {x}: {t} vs {}", x.tanh());
            assert!((s - 1.0 / (1.0 + (-x).exp())).abs() < 1e-6, "sigmoid {x}");
            x += 0.0137;
        }
    }
}
