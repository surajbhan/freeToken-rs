//! gkt gguf=<any.gguf> — GPU matmul kernels vs CPU dequant reference on real
//! tensors (q4_K, q6_K, bf16, f32): max relative error per type and n.

use ft_cpu::{WMat, WType};
use ft_gguf::Gguf;
use ft_gpu::Dev;

fn main() -> anyhow::Result<()> {
    let path = std::env::args().find_map(|a| a.strip_prefix("gguf=").map(str::to_string)).expect("gguf=");
    let g = Gguf::open(path)?;
    let mut dev = Dev::new(std::env::args().find_map(|a| a.strip_prefix("gpu=").map(|v| v.parse().unwrap())).unwrap_or(0))?;
    // disp=1: cost of a minimal dependent dispatch
    if std::env::args().any(|a| a == "disp=1") {
        let a = dev.alloc(4096)?;
        let b = dev.alloc(4096)?;
        for &cnt in &[100usize, 1000, 4000] {
            dev.sync()?;
            let t = std::time::Instant::now();
            for i in 0..cnt {
                let (s, d) = if i % 2 == 0 { (a, b) } else { (b, a) };
                dev.dtod(d, s, 1024)?;
            }
            dev.sync()?;
            let dt = t.elapsed().as_secs_f64();
            println!("{cnt} dependent tiny dispatches: {:.2} ms total, {:.1} us each", dt * 1e3, dt * 1e6 / cnt as f64);
        }
        return Ok(());
    }
    // peak=1: simdgroup-MMA throughput ceiling (half and float operands)
    if std::env::args().any(|a| a == "peak=1") {
        let out = dev.alloc(4096)?;
        let iters = 4096;
        for k in ["mma_peak_h", "mma_peak_f"] {
            for &tgs in &[160u32, 640] {
                dev.launch(k, (tgs, 1, 1), 256, &[ft_gpu::A::P(out), ft_gpu::A::I(iters)])?;
                dev.sync()?;
                let t = std::time::Instant::now();
                dev.launch(k, (tgs, 1, 1), 256, &[ft_gpu::A::P(out), ft_gpu::A::I(iters)])?;
                dev.sync()?;
                let dt = t.elapsed().as_secs_f64();
                let flop = tgs as f64 * 8.0 * iters as f64 * 16.0 * 1024.0;
                println!("{k} {tgs} threadgroups: {:.2} TFLOP/s", flop / dt / 1e12);
            }
        }
        return Ok(());
    }
    // ls=<prefix>: tensors (type, dims, MB) whose names start with prefix
    if let Some(pre) = std::env::args().find_map(|a| a.strip_prefix("ls=").map(str::to_string)) {
        let mut names: Vec<&String> = g.tensors.keys().filter(|n| n.starts_with(&pre)).collect();
        names.sort();
        for n in names {
            let t = g.tensor(n)?;
            println!("{n:<40} type {:>3} dims {:?} {:.2} MB", t.ggml_type, t.dims, g.tensor_data(n)?.len() as f64 / 1e6);
        }
        return Ok(());
    }
    // moe=1: decode-shaped grouped expert matmuls (P distinct experts, one
    // token each, 8-slot groups) on layer 0's routed experts
    if std::env::args().any(|a| a == "moe=1") {
        let pairs: usize = std::env::args().find_map(|a| a.strip_prefix("pairs=").map(|v| v.parse().unwrap())).unwrap_or(64);
        let mut tot = 0f64;
        for (nm, gs) in [("blk.0.ffn_gate_exps.weight", 8usize), ("blk.0.ffn_up_exps.weight", 8), ("blk.0.ffn_down_exps.weight", 8)] {
            let t = g.tensor(nm)?;
            let wt = WType::from_ggml(t.ggml_type)?;
            let (k, rows, ne) = (t.dims[0] as usize, t.dims[1] as usize, t.dims[2] as usize);
            let all = rows * ne;
            let w = unsafe { WMat::new(wt, k, all, &g.tensor_data(nm)?[..wt.row_bytes(k) * all]) };
            let gw = dev.upload_w(&w)?;
            let stride = (wt.row_bytes(k) * rows) as u64;
            // expert e = (i * 37) % ne, one token per group
            let ptrs: Vec<u64> = (0..pairs).map(|i| gw.p + ((i * 37) % ne) as u64 * stride).collect();
            let wp = dev.alloc(pairs * 8)?;
            dev.htod(wp, &ptrs)?;
            let mut xr = vec![-1i32; pairs * gs];
            for i in 0..pairs {
                xr[i * gs] = i as i32;
            }
            let xrp = dev.alloc(pairs * gs * 4)?;
            dev.htod(xrp, &xr)?;
            let xp = dev.alloc(pairs * k * 4)?;
            let yp = dev.alloc(pairs * rows * 4)?;
            for _ in 0..200 {
                dev.grp(wt, wp, xrp, xrp, xp, k, pairs, yp, rows, k, rows, pairs, 0)?;
            }
            dev.sync()?;
            let reps = 200;
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                dev.grp(wt, wp, xrp, xrp, xp, k, pairs, yp, rows, k, rows, pairs, 0)?;
            }
            dev.sync()?;
            let dt = t0.elapsed().as_secs_f64() / reps as f64;
            let gb = (stride as usize * pairs) as f64 / 1e9;
            tot += dt;
            println!("moe {nm} {wt:?} k={k} rows={rows} x{pairs}: {:.3} ms  {:.0} GB/s", dt * 1e3, gb / dt);
        }
        println!("moe layer total {:.3} ms  (x40 layers = {:.1} ms)", tot * 1e3, tot * 40e3);
        return Ok(());
    }
    let mut seen = std::collections::HashSet::new();
    let mut names: Vec<&String> = g.tensors.keys().collect();
    names.sort();
    for name in names {
        let t = g.tensor(name)?;
        let Ok(wt) = WType::from_ggml(t.ggml_type) else { continue };
        if !matches!(wt, WType::Q4K | WType::Q6K | WType::BF16 | WType::F32) || t.dims.len() < 2 || t.dims[0] % 256 != 0 {
            continue;
        }
        if !seen.insert(format!("{wt:?}")) && !std::env::args().any(|a| a == format!("also={name}")) {
            continue;
        }
        let k = t.dims[0] as usize;
        let rows = (t.dims[1] as usize).min(1024);
        let w = unsafe { WMat::new(wt, k, rows, &g.tensor_data(name)?[..wt.row_bytes(k) * rows]) };
        let gw = dev.upload_w(&w)?;
        let checks: &[usize] = if std::env::args().any(|a| a == "nocheck=1") { &[] } else { &[1, 3, 8, 13, 40, 100] };
        for &n in checks {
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
        // bench=1: weight-streaming rate over the whole tensor
        if std::env::args().any(|a| a == "bench=1") {
            let all = t.dims[1..].iter().product::<u64>() as usize;
            let w = unsafe { WMat::new(wt, k, all, &g.tensor_data(name)?[..wt.row_bytes(k) * all]) };
            let gw = dev.upload_w(&w)?;
            let ns: Vec<usize> = std::env::args().find_map(|a| a.strip_prefix("ns=").map(|v| v.split(',').map(|x| x.parse().unwrap()).collect())).unwrap_or(vec![1, 2, 8, 32, 128, 512]);
            for &n in &ns {
                let xp = dev.alloc(n * k * 4)?;
                let yp = dev.alloc(n * all * 4)?;
                for _ in 0..100 {
                    dev.mm(&gw, xp, k, yp, all, n, false)?;
                }
                dev.sync()?;
                let reps = 100;
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    dev.mm(&gw, xp, k, yp, all, n, false)?;
                }
                dev.sync()?;
                let dt = t0.elapsed().as_secs_f64() / reps as f64;
                let gb = (wt.row_bytes(k) * all) as f64 / 1e9;
                println!("  bench {wt:?} {:.0} MB n={n}: {:.3} ms  {:.0} GB/s  {:.2} TFLOP/s", gb * 1e3, dt * 1e3, gb / dt, 2.0 * (k * all * n) as f64 / dt / 1e12);
            }
        }
    }
    Ok(())
}
