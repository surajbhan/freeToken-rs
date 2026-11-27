//! SIMD row kernels: (weight rows in native GGUF block layout) × (one or
//! more int8 activations) → f32.
//!
//! Every format is reduced to the same inner step: unpack a 32-element
//! sub-block into 32 *unsigned* byte levels `q`, with a per-16-half scale
//! `ws` and bias `wb` so that `w = ws*q + wb`. Then
//!   Σ w·x = dx·ws·Σ q·xq  +  wb·(dx·Σ xq)
//! where the first term is one `vpdpbusd` (AVX-512 VNNI, u8×s8→s32) or a
//! maddubs+madd pair (AVX2), and the second is a precomputed activation
//! sum (`QAct::ds16`). Q8_0's signed weights become unsigned via +128.
//!
//! Batched: each unpacked sub-block is reused across all N activations in
//! registers, so a decode batch reads every weight byte once.

use crate::quant::{rd_f16, scale_min_k4, ue4m3, QAct, WType, FP4_VALUES};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Isa {
    Scalar,
    Avx2,
    Avx512Vnni,
}

pub fn detect() -> Isa {
    #[cfg(target_arch = "x86_64")]
    {
        if std::env::var("FT_ISA").as_deref() == Ok("scalar") {
            return Isa::Scalar;
        }
        let avx2 = is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c");
        if std::env::var("FT_ISA").as_deref() != Ok("avx2")
            && avx2
            && is_x86_feature_detected!("avx512f")
            && is_x86_feature_detected!("avx512vl")
            && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vnni")
        {
            return Isa::Avx512Vnni;
        }
        if avx2 {
            return Isa::Avx2;
        }
    }
    Isa::Scalar
}

// ---------------------------------------------------------------- scalar

/// Scalar reference with exactly the kernels' arithmetic decomposition.
fn sub_unpack_scalar(t: WType, row: &[u8], sb: usize, q: &mut [u8; 32]) -> ([f32; 2], [f32; 2]) {
    match t {
        WType::Q4_0 => {
            let blk = &row[sb * 18..];
            let d = rd_f16(blk, 0);
            for l in 0..16 {
                q[l] = blk[2 + l] & 0xF;
                q[l + 16] = blk[2 + l] >> 4;
            }
            ([d, d], [-8.0 * d; 2])
        }
        WType::Q4_1 => {
            let blk = &row[sb * 20..];
            let (d, m) = (rd_f16(blk, 0), rd_f16(blk, 2));
            for l in 0..16 {
                q[l] = blk[4 + l] & 0xF;
                q[l + 16] = blk[4 + l] >> 4;
            }
            ([d, d], [m, m])
        }
        WType::Q8_0 => {
            let blk = &row[sb * 34..];
            let d = rd_f16(blk, 0);
            for l in 0..32 {
                q[l] = blk[2 + l] ^ 0x80;
            }
            ([d, d], [-128.0 * d; 2])
        }
        WType::Q4K | WType::Q5K => {
            let five = t == WType::Q5K;
            let bb = if five { 176 } else { 144 };
            let blk = &row[(sb / 8) * bb..];
            let s = sb % 8;
            let (j, hi) = (s / 2, s % 2 == 1);
            let (d, dmin) = (rd_f16(blk, 0), rd_f16(blk, 2));
            let (sc, m) = scale_min_k4(s, &blk[4..16]);
            let ql = if five { &blk[48 + 32 * j..] } else { &blk[16 + 32 * j..] };
            for l in 0..32 {
                let mut v = if hi { ql[l] >> 4 } else { ql[l] & 0xF };
                if five {
                    v |= ((blk[16 + l] >> s) & 1) << 4;
                }
                q[l] = v;
            }
            let ws = d * sc as f32;
            ([ws, ws], [-dmin * m as f32; 2])
        }
        WType::Q6K => {
            let blk = &row[(sb / 8) * 210..];
            let s = sb % 8;
            let (h, g) = (s / 4, s % 4);
            let d = rd_f16(blk, 208);
            let ql = &blk[h * 64 + (g & 1) * 32..];
            let qh = &blk[128 + h * 32..];
            for l in 0..32 {
                let nib = if g >= 2 { ql[l] >> 4 } else { ql[l] & 0xF };
                q[l] = nib | (((qh[l] >> (2 * g)) & 3) << 4);
            }
            let s0 = d * (blk[192 + h * 8 + 2 * g] as i8) as f32;
            let s1 = d * (blk[192 + h * 8 + 2 * g + 1] as i8) as f32;
            ([s0, s1], [-32.0 * s0, -32.0 * s1])
        }
        WType::Nvfp4 => {
            // 32-group = two 16-element sub-blocks; levels = value + 12
            let blk = &row[(sb / 2) * 36..];
            let g = sb % 2;
            let mut ws = [0f32; 2];
            for h in 0..2 {
                let s = 2 * g + h;
                ws[h] = ue4m3(blk[s]);
                for j in 0..8 {
                    let b = blk[4 + s * 8 + j];
                    q[h * 16 + j] = (FP4_VALUES[(b & 0xF) as usize] + 12) as u8;
                    q[h * 16 + j + 8] = (FP4_VALUES[(b >> 4) as usize] + 12) as u8;
                }
            }
            (ws, [-12.0 * ws[0], -12.0 * ws[1]])
        }
        _ => unreachable!(),
    }
}

fn rows_scalar(t: WType, w: &[u8], rb: usize, nrows: usize, xs: &[&QAct], out: &mut [&mut [f32]]) {
    let k = xs[0].k;
    let mut q = [0u8; 32];
    for r in 0..nrows {
        let row = &w[r * rb..(r + 1) * rb];
        if t.is_float() {
            let mut f = vec![0f32; k];
            crate::quant::dequant_row(t, row, &mut f);
            for (b, x) in xs.iter().enumerate() {
                out[b][r] = f.iter().zip(&x.xf).map(|(a, b)| a * b).sum();
            }
            continue;
        }
        let mut acc = vec![0f32; xs.len()];
        for sb in 0..k / 32 {
            let (ws, wb) = sub_unpack_scalar(t, row, sb, &mut q);
            for (b, x) in xs.iter().enumerate() {
                let xq = &x.qs[sb * 32..sb * 32 + 32];
                let s0: i32 = (0..16).map(|i| q[i] as i32 * xq[i] as i32).sum();
                let s1: i32 = (16..32).map(|i| q[i] as i32 * xq[i] as i32).sum();
                let dx = x.d[sb];
                acc[b] += dx * (ws[0] * s0 as f32 + ws[1] * s1 as f32)
                    + wb[0] * x.ds16[2 * sb]
                    + wb[1] * x.ds16[2 * sb + 1];
            }
        }
        for b in 0..xs.len() {
            out[b][r] = acc[b];
        }
    }
}

// ---------------------------------------------------------------- SIMD

/// Generates the per-format row kernels for one ISA. `$dot` is a macro
/// (q: u8x32, x: i8x32) -> i32x8 whose lane i sums bytes 4i..4i+3.
#[cfg(target_arch = "x86_64")]
macro_rules! isa_kernels {
    ($modname:ident, $feat:literal, $dot:ident, $q8_signed:expr) => {
        pub mod $modname {
            use super::*;

            #[inline(always)]
            unsafe fn h2f(p: *const u8) -> f32 {
                let v = (p as *const u16).read_unaligned();
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(v as i32)))
            }

            #[inline(always)]
            unsafe fn hsum(v: __m256) -> f32 {
                let s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
                let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
                let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
                _mm_cvtss_f32(s)
            }

            /// fold one unpacked sub-block into every activation's accumulator
            macro_rules! step {
                ($q:expr, $sb:expr, $ws0:expr, $ws1:expr, $wb0:expr, $wb1:expr,
                 $xs:ident, $acc:ident, $corr:ident, $n:ident) => {{
                    let q = $q;
                    let sb = $sb;
                    for b in 0..$n {
                        let x = $xs.get_unchecked(b);
                        let xq = _mm256_loadu_si256(x.qs.as_ptr().add(sb * 32) as *const __m256i);
                        let p = $dot!(q, xq);
                        let dx = *x.d.get_unchecked(sb);
                        let sv = _mm256_set_m128(_mm_set1_ps($ws1 * dx), _mm_set1_ps($ws0 * dx));
                        $acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), sv, $acc[b]);
                        $corr[b] += $wb0 * *x.ds16.get_unchecked(2 * sb)
                            + $wb1 * *x.ds16.get_unchecked(2 * sb + 1);
                    }
                }};
            }

            /// uniform scale/bias over the 32-block (all formats but Q6_K)
            macro_rules! step_u {
                ($q:expr, $sb:expr, $ws:expr, $wb:expr, $xs:ident, $acc:ident, $corr:ident, $n:ident) => {{
                    let q = $q;
                    let sb = $sb;
                    let ws = $ws;
                    let wb = $wb;
                    for b in 0..$n {
                        let x = $xs.get_unchecked(b);
                        let xq = _mm256_loadu_si256(x.qs.as_ptr().add(sb * 32) as *const __m256i);
                        let p = $dot!(q, xq);
                        let sv = _mm256_set1_ps(ws * *x.d.get_unchecked(sb));
                        $acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), sv, $acc[b]);
                        $corr[b] += wb * *x.ds32.get_unchecked(sb);
                    }
                }};
            }

            #[target_feature(enable = $feat)]
            pub unsafe fn rows<const N: usize>(
                t: WType,
                w: &[u8],
                rb: usize,
                r0: usize,
                r1: usize,
                xs: &[&QAct],
                out: &mut [*mut f32],
            ) {
                let k = xs[0].k;
                let m4 = _mm256_set1_epi8(0x0F);
                let m4x = _mm_set1_epi8(0x0F);
                let one8 = _mm256_set1_epi8(1);
                let three8 = _mm256_set1_epi8(3);
                for r in r0..r1 {
                    let row = w.as_ptr().add(r * rb);
                    let mut acc = [_mm256_setzero_ps(); N];
                    let mut corr = [0f32; N];
                    match t {
                        WType::Q4_0 => {
                            for sb in 0..k / 32 {
                                let p = row.add(sb * 18);
                                let d = h2f(p);
                                let raw = _mm_loadu_si128(p.add(2) as *const __m128i);
                                let lo = _mm_and_si128(raw, m4x);
                                let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4x);
                                step_u!(_mm256_set_m128i(hi, lo), sb, d, -8.0 * d, xs, acc, corr, N);
                            }
                        }
                        WType::Q4_1 => {
                            for sb in 0..k / 32 {
                                let p = row.add(sb * 20);
                                let (d, m) = (h2f(p), h2f(p.add(2)));
                                let raw = _mm_loadu_si128(p.add(4) as *const __m128i);
                                let lo = _mm_and_si128(raw, m4x);
                                let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4x);
                                step_u!(_mm256_set_m128i(hi, lo), sb, d, m, xs, acc, corr, N);
                            }
                        }
                        WType::Q8_0 => {
                            for sb in 0..k / 32 {
                                let p = row.add(sb * 34);
                                let d = h2f(p);
                                let raw = _mm256_loadu_si256(p.add(2) as *const __m256i);
                                if $q8_signed {
                                    // AVX2: |w| × sign(x, w), no offset needed
                                    let aw = _mm256_sign_epi8(raw, raw);
                                    for b in 0..N {
                                        let x = xs.get_unchecked(b);
                                        let xq = _mm256_loadu_si256(x.qs.as_ptr().add(sb * 32) as *const __m256i);
                                        let sx = _mm256_sign_epi8(xq, raw);
                                        let pr = $dot!(aw, sx);
                                        let sv = _mm256_set1_ps(d * *x.d.get_unchecked(sb));
                                        acc[b] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(pr), sv, acc[b]);
                                    }
                                } else {
                                    let q = _mm256_xor_si256(raw, _mm256_set1_epi8(-128));
                                    step_u!(q, sb, d, -128.0 * d, xs, acc, corr, N);
                                }
                            }
                        }
                        WType::Q4K | WType::Q5K => {
                            let five = t == WType::Q5K;
                            let bb = if five { 176 } else { 144 };
                            for blk_i in 0..k / 256 {
                                let p = row.add(blk_i * bb);
                                let hdr = std::slice::from_raw_parts(p, 16);
                                let (d, dmin) = (h2f(p), h2f(p.add(2)));
                                let sc = &hdr[4..16];
                                let qh = if five { _mm256_loadu_si256(p.add(16) as *const __m256i) } else { _mm256_setzero_si256() };
                                let qlp = if five { p.add(48) } else { p.add(16) };
                                for j in 0..4 {
                                    let ql = _mm256_loadu_si256(qlp.add(32 * j) as *const __m256i);
                                    let mut lo = _mm256_and_si256(ql, m4);
                                    let mut hi = _mm256_and_si256(_mm256_srli_epi16(ql, 4), m4);
                                    if five {
                                        let sh = _mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * j as i32));
                                        let b0 = _mm256_and_si256(sh, one8);
                                        let b1 = _mm256_and_si256(_mm256_srli_epi16(sh, 1), one8);
                                        lo = _mm256_or_si256(lo, _mm256_slli_epi16(b0, 4));
                                        hi = _mm256_or_si256(hi, _mm256_slli_epi16(b1, 4));
                                    }
                                    let (s1, m1) = scale_min_k4(2 * j, sc);
                                    let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                                    let (w1, b1) = (d * s1 as f32, -dmin * m1 as f32);
                                    let (w2, b2) = (d * s2 as f32, -dmin * m2 as f32);
                                    let sb = blk_i * 8 + 2 * j;
                                    step_u!(lo, sb, w1, b1, xs, acc, corr, N);
                                    step_u!(hi, sb + 1, w2, b2, xs, acc, corr, N);
                                }
                            }
                        }
                        WType::Q6K => {
                            for blk_i in 0..k / 256 {
                                let p = row.add(blk_i * 210);
                                let blk = std::slice::from_raw_parts(p, 210);
                                let d = h2f(p.add(208));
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
                                        let hb = _mm256_and_si256(
                                            _mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * g as i32)),
                                            three8,
                                        );
                                        let q = _mm256_or_si256(nibs[g], _mm256_slli_epi16(hb, 4));
                                        let s0 = d * (blk[192 + h * 8 + 2 * g] as i8) as f32;
                                        let s1 = d * (blk[192 + h * 8 + 2 * g + 1] as i8) as f32;
                                        let sb = blk_i * 8 + h * 4 + g;
                                        step!(q, sb, s0, s1, -32.0 * s0, -32.0 * s1, xs, acc, corr, N);
                                    }
                                }
                            }
                        }
                        WType::Nvfp4 => {
                            let lut = _mm256_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
                                                       12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
                            for blk_i in 0..k / 64 {
                                let p = row.add(blk_i * 36);
                                for g in 0..2 {
                                    let raw = _mm_loadu_si128(p.add(4 + 16 * g) as *const __m128i);
                                    let lo = _mm_and_si128(raw, m4x);
                                    let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4x);
                                    let codes = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
                                    let q = _mm256_shuffle_epi8(lut, codes);
                                    let s0 = ue4m3(*p.add(2 * g));
                                    let s1 = ue4m3(*p.add(2 * g + 1));
                                    step!(q, blk_i * 2 + g, s0, s1, -12.0 * s0, -12.0 * s1, xs, acc, corr, N);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                    for b in 0..N {
                        *out[b].add(r) = hsum(acc[b]) + corr[b];
                    }
                }
            }
        }
    };
}

#[cfg(target_arch = "x86_64")]
macro_rules! dot_avx2 {
    ($q:expr, $x:expr) => {
        _mm256_madd_epi16(_mm256_maddubs_epi16($q, $x), _mm256_set1_epi16(1))
    };
}
#[cfg(target_arch = "x86_64")]
macro_rules! dot_vnni {
    ($q:expr, $x:expr) => {
        _mm256_dpbusd_epi32(_mm256_setzero_si256(), $q, $x)
    };
}

#[cfg(target_arch = "x86_64")]
isa_kernels!(k_avx2, "avx2,fma,f16c", dot_avx2, true);
#[cfg(target_arch = "x86_64")]
isa_kernels!(k_vnni, "avx2,fma,f16c,avx512f,avx512vl,avx512bw,avx512vnni", dot_vnni, false);

/// 512-bit VNNI: two 32-element sub-blocks per zmm. Per (block pair,
/// activation): load, vpdpbusd, cvt, scale-mul, 2 fma — the scale and bias
/// vectors are lane-expanded in `QAct` so nothing scalar sits in the loop.
#[cfg(target_arch = "x86_64")]
pub mod k_vnni512 {
    use super::*;

    #[inline(always)]
    unsafe fn h2f(p: *const u8) -> f32 {
        let v = (p as *const u16).read_unaligned();
        _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(v as i32)))
    }
    #[inline(always)]
    unsafe fn two(a: f32, b: f32) -> __m512 {
        _mm512_castpd_ps(_mm512_insertf64x4(
            _mm512_castps_pd(_mm512_set1_ps(a)),
            _mm256_castps_pd(_mm256_set1_ps(b)),
            1,
        ))
    }
    #[inline(always)]
    unsafe fn four(a: f32, b: f32, c: f32, d: f32) -> __m512 {
        let v = _mm512_castps128_ps512(_mm_set1_ps(a));
        let v = _mm512_insertf32x4(v, _mm_set1_ps(b), 1);
        let v = _mm512_insertf32x4(v, _mm_set1_ps(c), 2);
        _mm512_insertf32x4(v, _mm_set1_ps(d), 3)
    }
    #[inline(always)]
    unsafe fn join(lo: __m256i, hi: __m256i) -> __m512i {
        _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1)
    }

    macro_rules! pair {
        ($q:expr, $sb:expr, $wsv:expr, $wbv:expr, $xs:ident, $acc:ident, $n:ident) => {{
            let q = $q;
            let wsv = $wsv;
            let wbv = $wbv;
            let sb = $sb;
            for b in 0..$n {
                let x = $xs.get_unchecked(b);
                let xq = _mm512_loadu_si512(x.qs.as_ptr().add(sb * 32) as *const _);
                let p = _mm512_dpbusd_epi32(_mm512_setzero_si512(), q, xq);
                let sc = _mm512_mul_ps(wsv, _mm512_loadu_ps(x.dxe.as_ptr().add(sb * 8)));
                $acc[b] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(p), sc, $acc[b]);
                $acc[b] = _mm512_fmadd_ps(wbv, _mm512_loadu_ps(x.dse.as_ptr().add(sb * 8)), $acc[b]);
            }
        }};
    }

    #[target_feature(enable = "avx2,fma,f16c,avx512f,avx512vl,avx512bw,avx512vnni")]
    pub unsafe fn rows<const N: usize>(
        t: WType,
        w: &[u8],
        rb: usize,
        r0: usize,
        r1: usize,
        xs: &[&QAct],
        out: &mut [*mut f32],
    ) {
        let k = xs[0].k;
        let nblk = k / 32;
        let m4 = _mm256_set1_epi8(0x0F);
        let one8 = _mm256_set1_epi8(1);
        let three8 = _mm256_set1_epi8(3);
        let neg32 = _mm512_set1_ps(-32.0);
        for r in r0..r1 {
            let row = w.as_ptr().add(r * rb);
            let mut acc = [_mm512_setzero_ps(); N];
            match t {
                WType::Q4_0 | WType::Q4_1 => {
                    let (bb, off) = if t == WType::Q4_0 { (18, 2) } else { (20, 4) };
                    let mut sb = 0;
                    while sb + 2 <= nblk {
                        let p0 = row.add(sb * bb);
                        let p1 = p0.add(bb);
                        let (d0, d1) = (h2f(p0), h2f(p1));
                        let v = _mm256_set_m128i(
                            _mm_loadu_si128(p1.add(off) as *const __m128i),
                            _mm_loadu_si128(p0.add(off) as *const __m128i),
                        );
                        let lo = _mm256_and_si256(v, m4);
                        let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
                        let z = join(lo, hi);
                        let q = _mm512_shuffle_i64x2(z, z, 0xD8);
                        let wbv = if t == WType::Q4_0 {
                            two(-8.0 * d0, -8.0 * d1)
                        } else {
                            two(h2f(p0.add(2)), h2f(p1.add(2)))
                        };
                        pair!(q, sb, two(d0, d1), wbv, xs, acc, N);
                        sb += 2;
                    }
                    if sb < nblk {
                        tail(t, row, sb, xs, &mut acc);
                    }
                }
                WType::Q8_0 => {
                    let mut sb = 0;
                    while sb + 2 <= nblk {
                        let p0 = row.add(sb * 34);
                        let p1 = p0.add(34);
                        let (d0, d1) = (h2f(p0), h2f(p1));
                        let z = join(
                            _mm256_loadu_si256(p0.add(2) as *const __m256i),
                            _mm256_loadu_si256(p1.add(2) as *const __m256i),
                        );
                        let q = _mm512_xor_si512(z, _mm512_set1_epi8(-128));
                        pair!(q, sb, two(d0, d1), two(-128.0 * d0, -128.0 * d1), xs, acc, N);
                        sb += 2;
                    }
                    if sb < nblk {
                        tail(t, row, sb, xs, &mut acc);
                    }
                }
                WType::Q4K | WType::Q5K => {
                    let five = t == WType::Q5K;
                    let bb = if five { 176 } else { 144 };
                    for blk_i in 0..k / 256 {
                        let p = row.add(blk_i * bb);
                        let sc = std::slice::from_raw_parts(p.add(4), 12);
                        let (d, dmin) = (h2f(p), h2f(p.add(2)));
                        let qh = if five { _mm256_loadu_si256(p.add(16) as *const __m256i) } else { _mm256_setzero_si256() };
                        let qlp = if five { p.add(48) } else { p.add(16) };
                        for j in 0..4 {
                            let ql = _mm256_loadu_si256(qlp.add(32 * j) as *const __m256i);
                            let mut lo = _mm256_and_si256(ql, m4);
                            let mut hi = _mm256_and_si256(_mm256_srli_epi16(ql, 4), m4);
                            if five {
                                let sh = _mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * j as i32));
                                let b0 = _mm256_and_si256(sh, one8);
                                let b1 = _mm256_and_si256(_mm256_srli_epi16(sh, 1), one8);
                                lo = _mm256_or_si256(lo, _mm256_slli_epi16(b0, 4));
                                hi = _mm256_or_si256(hi, _mm256_slli_epi16(b1, 4));
                            }
                            let (s1, m1) = scale_min_k4(2 * j, sc);
                            let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                            pair!(
                                join(lo, hi),
                                blk_i * 8 + 2 * j,
                                two(d * s1 as f32, d * s2 as f32),
                                two(-dmin * m1 as f32, -dmin * m2 as f32),
                                xs,
                                acc,
                                N
                            );
                        }
                    }
                }
                WType::Q6K => {
                    for blk_i in 0..k / 256 {
                        let p = row.add(blk_i * 210);
                        let d = h2f(p.add(208));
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
                            let scp = p.add(192 + h * 8) as *const i8;
                            for g in [0usize, 2] {
                                let mk = |g: usize| {
                                    let hb = _mm256_and_si256(
                                        _mm256_srl_epi16(qh, _mm_cvtsi32_si128(2 * g as i32)),
                                        three8,
                                    );
                                    _mm256_or_si256(nibs[g], _mm256_slli_epi16(hb, 4))
                                };
                                let wsv = _mm512_mul_ps(
                                    _mm512_set1_ps(d),
                                    four(
                                        *scp.add(2 * g) as f32,
                                        *scp.add(2 * g + 1) as f32,
                                        *scp.add(2 * g + 2) as f32,
                                        *scp.add(2 * g + 3) as f32,
                                    ),
                                );
                                pair!(
                                    join(mk(g), mk(g + 1)),
                                    blk_i * 8 + h * 4 + g,
                                    wsv,
                                    _mm512_mul_ps(neg32, wsv),
                                    xs,
                                    acc,
                                    N
                                );
                            }
                        }
                    }
                }
                WType::Nvfp4 => {
                    let lut = _mm256_setr_epi8(12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
                                               12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0);
                    let m4x = _mm_set1_epi8(0x0F);
                    let neg12 = _mm512_set1_ps(-12.0);
                    for blk_i in 0..k / 64 {
                        let p = row.add(blk_i * 36);
                        let grp = |g: usize| {
                            let raw = _mm_loadu_si128(p.add(4 + 16 * g) as *const __m128i);
                            let lo = _mm_and_si128(raw, m4x);
                            let hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4x);
                            _mm256_shuffle_epi8(lut, _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi)))
                        };
                        let wsv = four(ue4m3(*p), ue4m3(*p.add(1)), ue4m3(*p.add(2)), ue4m3(*p.add(3)));
                        pair!(join(grp(0), grp(1)), blk_i * 2, wsv, _mm512_mul_ps(neg12, wsv), xs, acc, N);
                    }
                }
                _ => unreachable!(),
            }
            for b in 0..N {
                *out[b].add(r) = _mm512_reduce_add_ps(acc[b]);
            }
        }
    }

    /// odd trailing 32-block for the legacy formats (scalar decomposition)
    #[inline(never)]
    unsafe fn tail<const N: usize>(t: WType, row: *const u8, sb: usize, xs: &[&QAct], acc: &mut [__m512; N]) {
        let (_, bb) = t.block();
        let blk = std::slice::from_raw_parts(row, (sb + 1) * bb);
        let mut q = [0u8; 32];
        let (ws, wb) = super::sub_unpack_scalar(t, blk, sb, &mut q);
        for b in 0..N {
            let x = xs[b];
            let xq = &x.qs[sb * 32..sb * 32 + 32];
            let s0: i32 = (0..16).map(|i| q[i] as i32 * xq[i] as i32).sum();
            let s1: i32 = (16..32).map(|i| q[i] as i32 * xq[i] as i32).sum();
            let v = x.d[sb] * (ws[0] * s0 as f32 + ws[1] * s1 as f32)
                + wb[0] * x.ds16[2 * sb]
                + wb[1] * x.ds16[2 * sb + 1];
            acc[b] = _mm512_add_ps(acc[b], _mm512_castps128_ps512(_mm_set_ss(v)));
        }
    }
}

/// Float-weight rows (f32/f16/bf16) against the original float activation.
/// F32 rows are read in place (GGUF data is 32-byte aligned) with an
/// 8-lane dot LLVM vectorizes; half types convert per row.
fn rows_float(t: WType, w: &[u8], rb: usize, r0: usize, r1: usize, xs: &[&QAct], out: &mut [*mut f32]) {
    let k = xs[0].k;
    #[inline]
    fn dot8(a: &[f32], b: &[f32]) -> f32 {
        let mut acc = [0f32; 8];
        let n8 = a.len() / 8 * 8;
        for (ca, cb) in a[..n8].chunks_exact(8).zip(b[..n8].chunks_exact(8)) {
            for l in 0..8 {
                acc[l] += ca[l] * cb[l];
            }
        }
        let mut s: f32 = acc.iter().sum();
        for i in n8..a.len() {
            s += a[i] * b[i];
        }
        s
    }
    let aligned = t == WType::F32 && (w.as_ptr() as usize) % 4 == 0;
    let mut f = if aligned { Vec::new() } else { vec![0f32; k] };
    for r in r0..r1 {
        let row: &[f32] = if aligned {
            unsafe { std::slice::from_raw_parts(w.as_ptr().add(r * rb) as *const f32, k) }
        } else {
            crate::quant::dequant_row(t, &w[r * rb..(r + 1) * rb], &mut f);
            &f
        };
        for (b, x) in xs.iter().enumerate() {
            unsafe { *out[b].add(r) = dot8(row, &x.xf) };
        }
    }
}

/// Rows `r0..r1` of weight matrix `w` (row stride `rb`) against up to any
/// number of activations; `out[b]` points at batch b's output vector.
pub fn rows_range(isa: Isa, t: WType, w: &[u8], rb: usize, r0: usize, r1: usize, xs: &[&QAct], out: &mut [*mut f32]) {
    if t.is_float() {
        return rows_float(t, w, rb, r0, r1, xs, out);
    }
    match isa {
        Isa::Scalar => {
            let n = r1 - r0;
            let mut tmp: Vec<Vec<f32>> = vec![vec![0.0; n]; xs.len()];
            {
                let mut refs: Vec<&mut [f32]> = tmp.iter_mut().map(|v| v.as_mut_slice()).collect();
                rows_scalar(t, &w[r0 * rb..r1 * rb], rb, n, xs, &mut refs);
            }
            for (b, v) in tmp.iter().enumerate() {
                for (i, &y) in v.iter().enumerate() {
                    unsafe { *out[b].add(r0 + i) = y };
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        Isa::Avx2 | Isa::Avx512Vnni => {
            // batch in register-resident groups (8 zmm / 4 ymm accumulators);
            // with more activations than one group, walk rows in L2-sized
            // tiles and run every group over a tile while it is cache-hot,
            // so weights stream from DRAM once per step, not once per group
            let group = if isa == Isa::Avx512Vnni { 8 } else { 4 };
            let tile = if xs.len() > group { (96 * 1024 / rb).max(1) } else { r1 - r0 };
            let mut t0 = r0;
            while t0 < r1 {
                let t1 = (t0 + tile).min(r1);
                let mut b0 = 0;
                while b0 < xs.len() {
                    let n = (xs.len() - b0).min(group);
                    let xg = &xs[b0..b0 + n];
                    let og = &mut out[b0..b0 + n];
                    unsafe {
                        match (isa, n) {
                            (Isa::Avx2, 1) => k_avx2::rows::<1>(t, w, rb, t0, t1, xg, og),
                            (Isa::Avx2, 2) => k_avx2::rows::<2>(t, w, rb, t0, t1, xg, og),
                            (Isa::Avx2, 3) => k_avx2::rows::<3>(t, w, rb, t0, t1, xg, og),
                            (Isa::Avx2, _) => k_avx2::rows::<4>(t, w, rb, t0, t1, xg, og),
                            (_, 1) => k_vnni512::rows::<1>(t, w, rb, t0, t1, xg, og),
                            (_, 2) => k_vnni512::rows::<2>(t, w, rb, t0, t1, xg, og),
                            (_, 3) => k_vnni512::rows::<3>(t, w, rb, t0, t1, xg, og),
                            (_, 4) => k_vnni512::rows::<4>(t, w, rb, t0, t1, xg, og),
                            (_, 5) => k_vnni512::rows::<5>(t, w, rb, t0, t1, xg, og),
                            (_, 6) => k_vnni512::rows::<6>(t, w, rb, t0, t1, xg, og),
                            (_, 7) => k_vnni512::rows::<7>(t, w, rb, t0, t1, xg, og),
                            (_, _) => k_vnni512::rows::<8>(t, w, rb, t0, t1, xg, og),
                        }
                    }
                    b0 += n;
                }
                t0 = t1;
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        _ => unreachable!(),
    }
}
