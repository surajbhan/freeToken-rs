//! Kernel bandwidth microbenchmark.
//!
//!   kbench [mb=512] [k=5120] [types=q4_0,q4_k,q5_k,q6_k,q8_0] [batches=1,2,4,8]
//!          [isas=avx2,vnni] [iters=20]
//!
//! Reports effective weight-streaming GB/s (bytes of weights / wall time)
//! and tokens/s-equivalent for a 15.5 GB model (Qwen3.8-27B Q4_0).

use ft_cpu::{dot::Isa, QAct, WMat, WType};
use std::time::Instant;

fn arg(name: &str, default: &str) -> String {
    std::env::args()
        .find_map(|a| a.strip_prefix(&format!("{name}=")).map(str::to_string))
        .unwrap_or_else(|| default.to_string())
}

fn main() {
    let mb: usize = arg("mb", "512").parse().unwrap();
    let k: usize = arg("k", "5120").parse().unwrap();
    let iters: usize = arg("iters", "20").parse().unwrap();
    let types: Vec<WType> = arg("types", "q4_0,q4_k,q5_k,q6_k,q8_0")
        .split(',')
        .map(|s| match s {
            "q4_0" => WType::Q4_0,
            "q4_1" => WType::Q4_1,
            "q8_0" => WType::Q8_0,
            "q4_k" => WType::Q4K,
            "q5_k" => WType::Q5K,
            "q6_k" => WType::Q6K,
            t => panic!("type {t}"),
        })
        .collect();
    let batches: Vec<usize> = arg("batches", "1,2,4,8").split(',').map(|s| s.parse().unwrap()).collect();
    let best = ft_cpu::detect();
    let isas: Vec<Isa> = arg("isas", "avx2,vnni")
        .split(',')
        .filter_map(|s| match s {
            "scalar" => Some(Isa::Scalar),
            "avx2" => Some(Isa::Avx2),
            "vnni" if best == Isa::Avx512Vnni => Some(Isa::Avx512Vnni),
            _ => None,
        })
        .collect();
    println!(
        "threads={} detected={best:?} weights={mb}MB k={k}",
        rayon::current_num_threads()
    );
    {
        // ceiling: parallel streaming read of the same footprint
        use rayon::prelude::*;
        let buf = vec![1u64; mb * (1 << 20) / 8];
        let f = || buf.par_chunks(1 << 16).map(|c| c.iter().fold(0u64, |a, &b| a ^ b)).reduce(|| 0, |a, b| a ^ b);
        f();
        let t0 = Instant::now();
        let mut z = 0;
        for _ in 0..iters {
            z ^= f();
        }
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        println!("memread ceiling: {:.1} GB/s ({z})", (buf.len() * 8) as f64 / dt / 1e9);
    }
    for t in types {
        let rb = t.row_bytes(k);
        let rows = mb * (1 << 20) / rb;
        // non-zero pseudo-random bytes (scales included) — values don't
        // matter for timing, only that pages are really backed
        let mut data = vec![0u8; rows * rb];
        let mut s = 0x1234_5678u32;
        for b in data.iter_mut() {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (s >> 24) as u8 & 0x3f;
        }
        let w = unsafe { WMat::new(t, k, rows, &data) };
        for &isa in &isas {
            for &nb in &batches {
                let xs: Vec<QAct> = (0..nb)
                    .map(|i| QAct::quantize(&(0..k).map(|j| ((i * 7 + j) % 13) as f32 - 6.0).collect::<Vec<_>>()))
                    .collect();
                let xr: Vec<&QAct> = xs.iter().collect();
                let mut ys = vec![vec![0f32; rows]; nb];
                let mut run = || {
                    let mut yr: Vec<&mut [f32]> = ys.iter_mut().map(|y| y.as_mut_slice()).collect();
                    ft_cpu::matmul_isa(isa, &w, &xr, &mut yr);
                };
                run();
                let t0 = Instant::now();
                for _ in 0..iters {
                    run();
                }
                let dt = t0.elapsed().as_secs_f64() / iters as f64;
                let gbs = w.bytes() as f64 / dt / 1e9;
                println!(
                    "{:>5} {:>10} batch={nb}  {:>6.1} GB/s  {:>7.2} ms  => 27B-Q4_0 ≈ {:>5.1} tok/s/seq, {:>6.1} tok/s aggregate",
                    format!("{t:?}"),
                    format!("{isa:?}"),
                    gbs,
                    dt * 1e3,
                    gbs / 15.5,
                    gbs / 15.5 * nb as f64
                );
            }
        }
    }
}
