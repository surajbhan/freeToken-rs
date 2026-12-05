//! K-quant × q8_K integer GEMM for few-row-many-token products (MoE
//! experts during prefill). Activations get one scale per 256 elements
//! plus per-16 sums, so a whole q4_K/q6_K super-block accumulates in
//! int32: `maddubs` (u4/u6 × i8 → i16 pairs) then `madd` against the
//! sub-block's integer scale (instead of 1) — 3 ops per 32 MACs, with the
//! float fold and min/offset correction once per 256 elements.

use crate::quant::{rd_f16, scale_min_k4, WType};

use crate::WMat;
use rayon::prelude::*;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// One activation row quantized q8_K-style.
pub struct Q8K {
    pub k: usize,
    pub qs: Vec<i8>,
    /// scale per 256 elements
    pub d: Vec<f32>,
    /// Σ q per 16 elements
    pub bs16: Vec<i16>,
    /// Σ q per 32 elements
    pub bs32: Vec<i16>,
}

impl Q8K {
    pub fn quantize(x: &[f32]) -> Self {
        let k = x.len();
        assert!(k % 256 == 0, "q8_K needs k % 256 == 0");
        let mut q = Q8K { k, qs: vec![0; k], d: vec![0.0; k / 256], bs16: vec![0; k / 16], bs32: vec![0; k / 32] };
        for b in 0..k / 256 {
            let xb = &x[b * 256..(b + 1) * 256];
            let amax = xb.iter().fold(0f32, |a, &v| a.max(v.abs()));
            if amax == 0.0 {
                continue;
            }
            let id = 127.0 / amax;
            q.d[b] = amax / 127.0;
            for (i, &v) in xb.iter().enumerate() {
                q.qs[b * 256 + i] = (v * id).round().clamp(-127.0, 127.0) as i8;
            }
        }
        for (i, s) in q.bs16.iter_mut().enumerate() {
            *s = q.qs[i * 16..(i + 1) * 16].iter().map(|&v| v as i16).sum();
        }
        for i in 0..k / 32 {
            q.bs32[i] = q.bs16[2 * i] + q.bs16[2 * i + 1];
        }
        q
    }
}

pub fn supported(t: WType) -> bool {
    matches!(t, WType::Q4K | WType::Q6K)
}

/// Scalar reference: out[b][r] = row_r · x_b.
fn rows_scalar(t: WType, w: &[u8], rb: usize, r0: usize, r1: usize, xs: &[&Q8K], out: &mut [*mut f32]) {
    let k = xs[0].k;
    for r in r0..r1 {
        let row = &w[r * rb..(r + 1) * rb];
        for (b, x) in xs.iter().enumerate() {
            let mut acc = 0f32;
            for bi in 0..k / 256 {
                let xq = &x.qs[bi * 256..(bi + 1) * 256];
                match t {
                    WType::Q4K => {
                        let p = &row[bi * 144..(bi + 1) * 144];
                        let (d, dmin) = (rd_f16(p, 0), rd_f16(p, 2));
                        let sc = &p[4..16];
                        let (mut is, mut ms) = (0i32, 0i32);
                        for j in 0..4 {
                            let ql = &p[16 + 32 * j..48 + 32 * j];
                            for half in 0..2 {
                                let s = 2 * j + half;
                                let (scv, m) = scale_min_k4(s, sc);
                                let mut dot = 0i32;
                                for i in 0..32 {
                                    let q = if half == 0 { ql[i] & 15 } else { ql[i] >> 4 };
                                    dot += q as i32 * xq[s * 32 + i] as i32;
                                }
                                is += scv as i32 * dot;
                                ms += m as i32 * x.bs32[bi * 8 + s] as i32;
                            }
                        }
                        acc += x.d[bi] * (d * is as f32 - dmin * ms as f32);
                    }
                    WType::Q6K => {
                        let p = &row[bi * 210..(bi + 1) * 210];
                        let d = rd_f16(p, 208);
                        let mut is = 0i32;
                        for h in 0..2 {
                            for g in 0..4 {
                                for i in 0..32 {
                                    let l = h * 64 + (g & 1) * 32 + i;
                                    let lo = if g < 2 { p[l] & 15 } else { p[l] >> 4 };
                                    let hb = (p[128 + h * 32 + i] >> (2 * g)) & 3;
                                    let q = (lo | (hb << 4)) as i32 - 32;
                                    let s = p[192 + h * 8 + 2 * g + i / 16] as i8 as i32;
                                    is += s * q * xq[h * 128 + g * 32 + i] as i32;
                                }
                            }
                        }
                        acc += x.d[bi] * d * is as f32;
                    }
                    _ => unreachable!(),
                }
            }
            unsafe { *out[b].add(r) = acc };
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;

    #[inline(always)]
    unsafe fn hsum_f(v: __m256) -> f32 {
        let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
        _mm_cvtss_f32(s)
    }
    #[inline(always)]
    unsafe fn h2f(p: *const u8) -> f32 {
        let v = (p as *const u16).read_unaligned();
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(v as i32)))
    }

    #[target_feature(enable = "avx2,fma,f16c")]
    pub unsafe fn rows<const N: usize>(t: WType, w: &[u8], rb: usize, r0: usize, r1: usize, xs: &[&Q8K], out: &mut [*mut f32]) {
        let k = xs[0].k;
        let nb = k / 256;
        let m4 = _mm256_set1_epi8(0x0F);
        let three = _mm256_set1_epi8(3);
        let mut xq = [std::ptr::null::<i8>(); N];
        for b in 0..N {
            xq[b] = xs[b].qs.as_ptr();
        }
        for r in r0..r1 {
            let row = w.as_ptr().add(r * rb);
            let mut facc = [_mm256_setzero_ps(); N];
            match t {
                WType::Q4K => {
                    for bi in 0..nb {
                        let p = row.add(bi * 144);
                        let (d, dmin) = (h2f(p), h2f(p.add(2)));
                        // 6-bit scales/mins -> 8 bytes each (llama.cpp's utmp shuffle)
                        let mut u = [0u32; 4];
                        std::ptr::copy_nonoverlapping(p.add(4), u.as_mut_ptr() as *mut u8, 12);
                        const K1: u32 = 0x3f3f3f3f;
                        const K2: u32 = 0x0f0f0f0f;
                        const K3: u32 = 0x03030303;
                        u[3] = ((u[2] >> 4) & K2) | (((u[1] >> 6) & K3) << 4);
                        let ua = u[1] & K1;
                        u[1] = (u[2] & K2) | (((u[0] >> 6) & K3) << 4);
                        u[2] = ua;
                        u[0] &= K1;
                        let sb = u.as_ptr() as *const u8; // [0..8] scales, [8..16] mins
                        let mv = _mm_cvtepu8_epi16(_mm_loadl_epi64(sb.add(8) as *const __m128i));
                        let mut iacc = [_mm256_setzero_si256(); N];
                        for j in 0..4 {
                            let ql = _mm256_loadu_si256(p.add(16 + 32 * j) as *const __m256i);
                            let lo = _mm256_and_si256(ql, m4);
                            let hi = _mm256_and_si256(_mm256_srli_epi16(ql, 4), m4);
                            let s_lo = _mm256_set1_epi16(*sb.add(2 * j) as i16);
                            let s_hi = _mm256_set1_epi16(*sb.add(2 * j + 1) as i16);
                            let off = bi * 256 + 64 * j;
                            for b in 0..N {
                                let x0 = _mm256_loadu_si256(xq[b].add(off) as *const __m256i);
                                let x1 = _mm256_loadu_si256(xq[b].add(off + 32) as *const __m256i);
                                let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, x0), s_lo);
                                let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, x1), s_hi);
                                iacc[b] = _mm256_add_epi32(iacc[b], _mm256_add_epi32(p0, p1));
                            }
                        }
                        for b in 0..N {
                            let x = xs.get_unchecked(b);
                            let dx = *x.d.get_unchecked(bi);
                            let bsv = _mm_loadu_si128(x.bs32.as_ptr().add(bi * 8) as *const __m128i);
                            let ms = _mm256_zextps128_ps256(_mm_cvtepi32_ps(_mm_madd_epi16(mv, bsv)));
                            facc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc[b]), _mm256_set1_ps(d * dx), facc[b]);
                            facc[b] = _mm256_fnmadd_ps(ms, _mm256_set1_ps(dmin * dx), facc[b]);
                        }
                    }
                }
                WType::Q6K => {
                    for bi in 0..nb {
                        let p = row.add(bi * 210);
                        let d = h2f(p.add(208));
                        let scp = p.add(192) as *const i8;
                        let mut iacc = [_mm256_setzero_si256(); N];
                        for h in 0..2 {
                            let a = _mm256_loadu_si256(p.add(h * 64) as *const __m256i);
                            let bq = _mm256_loadu_si256(p.add(h * 64 + 32) as *const __m256i);
                            let qh = _mm256_loadu_si256(p.add(128 + h * 32) as *const __m256i);
                            let nibs = [
                                _mm256_and_si256(a, m4),
                                _mm256_and_si256(bq, m4),
                                _mm256_and_si256(_mm256_srli_epi16(a, 4), m4),
                                _mm256_and_si256(_mm256_srli_epi16(bq, 4), m4),
                            ];
                            for g in 0..4 {
                                let hb = _mm256_and_si256(_mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * g as i32)), three);
                                let q = _mm256_or_si256(nibs[g], _mm256_slli_epi16(hb, 4));
                                let s0 = *scp.add(h * 8 + 2 * g) as i16;
                                let s1 = *scp.add(h * 8 + 2 * g + 1) as i16;
                                let sv = _mm256_set_m128i(_mm_set1_epi16(s1), _mm_set1_epi16(s0));
                                let off = bi * 256 + h * 128 + g * 32;
                                for b in 0..N {
                                    let x0 = _mm256_loadu_si256(xq[b].add(off) as *const __m256i);
                                    let pr = _mm256_madd_epi16(_mm256_maddubs_epi16(q, x0), sv);
                                    iacc[b] = _mm256_add_epi32(iacc[b], pr);
                                }
                            }
                        }
                        // offset: -32 Σ_g sc_g · bs16_g
                        let sc16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(scp as *const __m128i));
                        for b in 0..N {
                            let x = xs.get_unchecked(b);
                            let dx = *x.d.get_unchecked(bi);
                            let bsv = _mm256_loadu_si256(x.bs16.as_ptr().add(bi * 16) as *const __m256i);
                            let off = _mm256_slli_epi32(_mm256_madd_epi16(sc16, bsv), 5);
                            let v = _mm256_sub_epi32(iacc[b], off);
                            facc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(d * dx), facc[b]);
                        }
                    }
                }
                _ => unreachable!(),
            }
            for b in 0..N {
                *out[b].add(r) = hsum_f(facc[b]);
            }
        }
    }
}

/// out[b][r] for rows r0..r1 of `w` (row stride rb) against every x.
pub fn rows_range(t: WType, w: &[u8], rb: usize, r0: usize, r1: usize, xs: &[&Q8K], out: &mut [*mut f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::isa() != crate::Isa::Scalar {
        static GRP: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let g = *GRP.get_or_init(|| std::env::var("FT_GEMM_GROUP").ok().and_then(|v| v.parse().ok()).unwrap_or(8).clamp(1, 8));
        // walk rows in L2-sized tiles so every activation group reuses them
        let tile = if xs.len() > g { (128 * 1024 / rb).max(1) } else { r1 - r0 };
        let mut t0 = r0;
        while t0 < r1 {
            let t1 = (t0 + tile).min(r1);
            let mut b0 = 0;
            while b0 < xs.len() {
                let n = (xs.len() - b0).min(g);
                let (xg, og) = (&xs[b0..b0 + n], &mut out[b0..b0 + n]);
                unsafe {
                    match n {
                        1 => avx2::rows::<1>(t, w, rb, t0, t1, xg, og),
                        2 => avx2::rows::<2>(t, w, rb, t0, t1, xg, og),
                        3 => avx2::rows::<3>(t, w, rb, t0, t1, xg, og),
                        4 => avx2::rows::<4>(t, w, rb, t0, t1, xg, og),
                        5 => avx2::rows::<5>(t, w, rb, t0, t1, xg, og),
                        6 => avx2::rows::<6>(t, w, rb, t0, t1, xg, og),
                        7 => avx2::rows::<7>(t, w, rb, t0, t1, xg, og),
                        _ => avx2::rows::<8>(t, w, rb, t0, t1, xg, og),
                    }
                }
                b0 += n;
            }
            t0 = t1;
        }
        return;
    }
    rows_scalar(t, w, rb, r0, r1, xs, out)
}

struct Ptrs(Vec<*mut f32>);
unsafe impl Send for Ptrs {}
unsafe impl Sync for Ptrs {}

/// Several independent products in one parallel region (cf.
/// `matmul_multi`); every weight must be q4_K or q6_K.
pub fn gemm_multi(jobs: &[(WMat, Vec<&Q8K>)], outs: &mut [Vec<Vec<f32>>]) {
    let threads = rayon::current_num_threads().max(1);
    let total: usize = jobs.iter().map(|(w, xs)| w.rows * xs.len().max(1)).sum();
    let ptrs: Vec<Ptrs> = outs
        .iter_mut()
        .zip(jobs)
        .map(|(o, (w, xs))| {
            assert!(supported(w.t), "gemm_multi: unsupported weight type {:?}", w.t);
            o.resize(xs.len(), Vec::new());
            o.iter_mut().for_each(|v| v.resize(w.rows, 0.0));
            Ptrs(o.iter_mut().map(|v| v.as_mut_ptr()).collect())
        })
        .collect();
    // tasks sized by work (rows × activations), not bytes
    let mut tasks: Vec<(usize, usize, usize)> = Vec::new();
    let target = (total / (threads * 6)).max(64);
    for (j, (w, xs)) in jobs.iter().enumerate() {
        if xs.is_empty() {
            continue;
        }
        let chunk = (target / xs.len()).clamp(16, w.rows.max(1));
        let mut r = 0;
        while r < w.rows {
            tasks.push((j, r, (r + chunk).min(w.rows)));
            r += chunk;
        }
    }
    tasks.par_iter().for_each(|&(j, r0, r1)| {
        let (w, xs) = &jobs[j];
        let mut o = ptrs[j].0.clone();
        rows_range(w.t, w.data(), w.row_bytes(), r0, r1, xs, &mut o);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::dequant_row;

    fn rnd(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    #[test]
    fn gemm_matches_dequant() {
        let k = 512;
        let rows = 37;
        let mut s = 0x9e3779b97f4a7c15u64;
        for t in [WType::Q4K, WType::Q6K] {
            let rb = t.row_bytes(k);
            let mut w: Vec<u8> = (0..rb * rows).map(|_| rnd(&mut s) as u8).collect();
            let h = half::f16::from_f32(0.01).to_le_bytes();
            for r in 0..rows {
                for b in 0..k / 256 {
                    if t == WType::Q4K {
                        let o = r * rb + b * 144;
                        w[o..o + 2].copy_from_slice(&h);
                        w[o + 2..o + 4].copy_from_slice(&h);
                    } else {
                        let o = r * rb + b * 210 + 208;
                        w[o..o + 2].copy_from_slice(&h);
                    }
                }
            }
            let xf: Vec<Vec<f32>> = (0..7).map(|_| (0..k).map(|_| (rnd(&mut s) >> 40) as f32 / (1u64 << 24) as f32 - 0.5).collect()).collect();
            let xq: Vec<Q8K> = xf.iter().map(|x| Q8K::quantize(x)).collect();
            let xr: Vec<&Q8K> = xq.iter().collect();
            let mut a = vec![vec![0f32; rows]; 7];
            let mut b = vec![vec![0f32; rows]; 7];
            let mut pa: Vec<*mut f32> = a.iter_mut().map(|v| v.as_mut_ptr()).collect();
            let mut pb: Vec<*mut f32> = b.iter_mut().map(|v| v.as_mut_ptr()).collect();
            rows_scalar(t, &w, rb, 0, rows, &xr, &mut pa);
            rows_range(t, &w, rb, 0, rows, &xr, &mut pb);
            let mut wf = vec![0f32; k];
            for r in 0..rows {
                dequant_row(t, &w[r * rb..(r + 1) * rb], &mut wf);
                let wmax = wf.iter().fold(0f32, |m, v| m.max(v.abs()));
                for i in 0..7 {
                    // exact against the dequantized activation; loose against the float one
                    let refq: f32 = wf.iter().enumerate().map(|(j, p)| p * xq[i].qs[j] as f32 * xq[i].d[j / 256]).sum();
                    let refv: f32 = wf.iter().zip(&xf[i]).map(|(p, q)| p * q).sum();
                    assert!((a[i][r] - refq).abs() < 1e-3 * (1.0 + refq.abs()), "{t:?} exact r{r} b{i}: {} vs {refq}", a[i][r]);
                    let tol = wmax * (k as f32).sqrt() * 0.5 / 127.0 * 4.0;
                    assert!((a[i][r] - refv).abs() < tol, "{t:?} scalar r{r} b{i}: {} vs {refv}", a[i][r]);
                    assert!((a[i][r] - b[i][r]).abs() <= 1e-4 * (1.0 + refv.abs()), "{t:?} simd r{r} b{i}: {} vs {}", b[i][r], a[i][r]);
                }
            }
        }
    }
}
