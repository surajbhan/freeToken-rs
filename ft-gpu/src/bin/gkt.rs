//! gkt gguf=<any.gguf> — GPU matmul kernels vs CPU dequant reference on real
//! tensors (q4_K, q6_K, bf16, f32): max relative error per type and n.

use ft_cpu::{WMat, WType};
use ft_gguf::Gguf;
use ft_gpu::Dev;

fn main() -> anyhow::Result<()> {
    let path = std::env::args().find_map(|a| a.strip_prefix("gguf=").map(str::to_string)).expect("gguf=");
    let g = Gguf::open(path)?;
    let mut dev = Dev::new(std::env::args().find_map(|a| a.strip_prefix("gpu=").map(|v| v.parse().unwrap())).unwrap_or(0))?;
    let mut seen = std::collections::HashSet::new();
    let mut names: Vec<&String> = g.tensors.keys().collect();
    names.sort();
    for name in names {
        let t = g.tensor(name)?;
        let Ok(wt) = WType::from_ggml(t.ggml_type) else { continue };
        if !matches!(wt, WType::Q4K | WType::Q6K | WType::BF16 | WType::F32) || t.dims.len() < 2 || t.dims[0] % 256 != 0 {
            continue;
        }
        if !seen.insert(format!("{wt:?}")) {
            continue;
        }
        let k = t.dims[0] as usize;
        let rows = (t.dims[1] as usize).min(1024);
        let w = unsafe { WMat::new(wt, k, rows, &g.tensor_data(name)?[..wt.row_bytes(k) * rows]) };
        let gw = dev.upload_w(&w)?;
        for &n in &[1usize, 3, 8, 13, 40, 100] {
            let mut x = vec![0f32; n * k];
            let mut s = 12345u64;
            for v in x.iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *v = ((s >> 40) as f32 / (1u64 << 24) as f32) - 0.5;
            }
            let xp = dev.upload(&x)?;
            let yp = dev.alloc(n * rows * 4)?;
            dev.mm(&gw, xp, k, yp, rows, n, false)?;
            let mut y = vec![0f32; n * rows];
            dev.dtoh(yp, &mut y)?;
            dev.sync()?;
            let mut wr = vec![0f32; k];
            let (mut maxe, mut maxv) = (0f32, 0f32);
            for r in 0..rows {
                w.row_f32(r, &mut wr);
                for t in 0..n {
                    let refv: f32 = wr.iter().zip(&x[t * k..(t + 1) * k]).map(|(a, b)| a * b).sum();
                    maxe = maxe.max((refv - y[t * rows + r]).abs());
                    maxv = maxv.max(refv.abs());
                }
            }
            println!("{wt:?} {name} k={k} rows={rows} n={n}: max|err| {maxe:.2e} (max|y| {maxv:.2e}) {}", if maxe <= (if matches!(wt, WType::Q4K | WType::Q6K) { 2e-2 } else if n >= ft_gpu::mmt_min() { 5e-3 } else { 1e-3 }) * maxv.max(1.0) { "OK" } else { "MISMATCH" });
        }
    }
    Ok(())
}
