//! gbench — q8_K GEMM throughput on synthetic MoE expert shapes.
//!   gbench [experts=128] [tok=16] [k=2048] [rows=512] [type=q4k|q6k] [iters=5]
use ft_cpu::gemm::{gemm_multi, Q8K};
use ft_cpu::{WMat, WType};
use std::time::Instant;

fn arg(n: &str, d: &str) -> String {
    std::env::args().find_map(|a| a.strip_prefix(&format!("{n}=")).map(str::to_string)).unwrap_or(d.into())
}
fn main() {
    let ne: usize = arg("experts", "128").parse().unwrap();
    let nt: usize = arg("tok", "16").parse().unwrap();
    let k: usize = arg("k", "2048").parse().unwrap();
    let rows: usize = arg("rows", "512").parse().unwrap();
    let t = if arg("type", "q4k") == "q6k" { WType::Q6K } else { WType::Q4K };
    let rb = t.row_bytes(k);
    let mut s = 1u64;
    let mut w: Vec<u8> = (0..rb * rows * ne).map(|_| { s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (s >> 33) as u8 }).collect();
    let h = half::f16::from_f32(0.01).to_le_bytes();
    let bb = if t == WType::Q4K { 144 } else { 210 };
    let doff = if t == WType::Q4K { 0 } else { 208 };
    for b in 0..w.len() / bb {
        w[b * bb + doff..b * bb + doff + 2].copy_from_slice(&h);
    }
    let x: Vec<f32> = (0..k).map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0).collect();
    let xq: Vec<Q8K> = (0..nt).map(|_| Q8K::quantize(&x)).collect();
    let mats: Vec<WMat> = (0..ne).map(|e| unsafe { WMat::new(t, k, rows, &w[e * rows * rb..(e + 1) * rows * rb]) }).collect();
    let jobs: Vec<(WMat, Vec<&Q8K>)> = mats.iter().map(|m| (*m, xq.iter().collect())).collect();
    let mut outs = vec![Vec::new(); ne];
    let iters: usize = arg("iters", "5").parse().unwrap();
    gemm_multi(&jobs, &mut outs);
    let t0 = Instant::now();
    for _ in 0..iters {
        gemm_multi(&jobs, &mut outs);
    }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let mac = (ne * nt * rows * k) as f64;
    println!("{t:?} experts={ne} tok={nt} k={k} rows={rows}: {:.2} ms  {:.0} GMAC/s  {:.1} GB/s weights  threads={}", dt * 1e3, mac / dt / 1e9, (ne * rows * rb) as f64 / dt / 1e9, rayon::current_num_threads());
}
