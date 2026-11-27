//! Kernel equivalence: every ISA × format × batch against the float
//! reference (dequantized weights · original activation).

use super::*;
use crate::quant::QAct;

fn rng(seed: &mut u64) -> f32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    ((*seed >> 11) as f64 / (1u64 << 53) as f64) as f32 * 2.0 - 1.0
}

/// Random bytes are valid blocks for every format once the f16 scale
/// fields are overwritten with sane values.
fn random_rows(t: WType, k: usize, rows: usize, seed: &mut u64) -> Vec<u8> {
    let rb = t.row_bytes(k);
    let mut v: Vec<u8> = (0..rb * rows).map(|_| (rng(seed).to_bits() >> 7) as u8).collect();
    let (_, bb) = t.block();
    let put = |v: &mut Vec<u8>, off: usize, x: f32| {
        v[off..off + 2].copy_from_slice(&half::f16::from_f32(x).to_le_bytes());
    };
    for b in 0..(rb * rows / bb) {
        let o = b * bb;
        match t {
            WType::Q4_0 | WType::Q8_0 => put(&mut v, o, 0.01 + rng(seed).abs() * 0.05),
            WType::Q4_1 => {
                put(&mut v, o, 0.01 + rng(seed).abs() * 0.05);
                put(&mut v, o + 2, rng(seed) * 0.1);
            }
            WType::Q4K | WType::Q5K => {
                put(&mut v, o, 0.001 + rng(seed).abs() * 0.01);
                put(&mut v, o + 2, 0.001 + rng(seed).abs() * 0.01);
            }
            WType::Q6K => put(&mut v, o + 208, 0.001 + rng(seed).abs() * 0.01),
            WType::Nvfp4 => {
                for s in 0..4 {
                    v[o + s] = 0x30 + (rng(seed).abs() * 16.0) as u8; // UE4M3 ~0.06..0.25
                }
            }
            WType::F16 => {
                for e in 0..bb / 2 {
                    put(&mut v, o + 2 * e, rng(seed));
                }
            }
            _ => {}
        }
    }
    v
}

fn check(t: WType, isa: Isa, k: usize, nb: usize) {
    let mut seed = 0x9E3779B97F4A7C15u64 ^ (k as u64 * 31 + nb as u64);
    let rows = 37;
    let w = random_rows(t, k, rows, &mut seed);
    let xs_f: Vec<Vec<f32>> = (0..nb).map(|_| (0..k).map(|_| rng(&mut seed)).collect()).collect();
    let xs: Vec<QAct> = xs_f.iter().map(|x| QAct::quantize(x)).collect();
    let xr: Vec<&QAct> = xs.iter().collect();
    let mut ys = vec![vec![0f32; rows]; nb];
    {
        let mut o: Vec<*mut f32> = ys.iter_mut().map(|y| y.as_mut_ptr()).collect();
        dot::rows_range(isa, t, &w, t.row_bytes(k), 0, rows, &xr, &mut o);
    }
    let mut f = vec![0f32; k];
    for r in 0..rows {
        dequant_row(t, &w[r * t.row_bytes(k)..(r + 1) * t.row_bytes(k)], &mut f);
        let scale: f32 = f.iter().map(|v| v.abs()).sum::<f32>() / 127.0 + 1e-6;
        for b in 0..nb {
            let want: f32 = f.iter().zip(&xs_f[b]).map(|(a, b)| a * b).sum();
            let got = ys[b][r];
            assert!(
                (got - want).abs() <= 2.0 * scale,
                "{t:?} {isa:?} k={k} nb={nb} row {r} b {b}: got {got} want {want} (tol {scale})"
            );
        }
    }
}

const TYPES: [WType; 8] = [
    WType::Nvfp4,
    WType::Q4_0,
    WType::Q4_1,
    WType::Q8_0,
    WType::Q4K,
    WType::Q5K,
    WType::Q6K,
    WType::F16,
];

#[test]
fn scalar_matches_float_reference() {
    for t in TYPES {
        check(t, Isa::Scalar, 512, 1);
    }
}

#[test]
fn simd_matches_reference_all_formats_and_batches() {
    let best = detect();
    let mut isas = vec![];
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            isas.push(Isa::Avx2);
        }
    }
    if best == Isa::Avx512Vnni {
        isas.push(Isa::Avx512Vnni);
    }
    eprintln!("testing ISAs {isas:?}");
    for isa in isas {
        for t in TYPES {
            for nb in [1, 2, 3, 4, 5, 8] {
                check(t, isa, 768, nb);
            }
        }
    }
}

/// SIMD must agree with the scalar decomposition to float rounding, not
/// just to quantization tolerance.
#[test]
fn simd_bit_close_to_scalar() {
    let isa = detect();
    if isa == Isa::Scalar {
        return;
    }
    for t in TYPES {
        let k = 1024;
        let mut seed = 42u64;
        let w = random_rows(t, k, 8, &mut seed);
        let x: Vec<f32> = (0..k).map(|_| rng(&mut seed)).collect();
        let q = QAct::quantize(&x);
        let (mut a, mut b) = (vec![0f32; 8], vec![0f32; 8]);
        dot::rows_range(Isa::Scalar, t, &w, t.row_bytes(k), 0, 8, &[&q], &mut [a.as_mut_ptr()]);
        dot::rows_range(isa, t, &w, t.row_bytes(k), 0, 8, &[&q], &mut [b.as_mut_ptr()]);
        for i in 0..8 {
            assert!((a[i] - b[i]).abs() <= 1e-3 * (1.0 + a[i].abs()), "{t:?} row {i}: {} vs {}", a[i], b[i]);
        }
    }
}
