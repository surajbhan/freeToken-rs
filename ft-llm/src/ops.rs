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
