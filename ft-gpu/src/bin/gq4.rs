//! gq4 — Qwen4 GPU-hybrid engine test tool.
//!
//!   gq4 gguf=<path> mode=ppl file=<text> [ctx=512] [chunks=4]
//!       llama-perplexity protocol (score the second half of each chunk)
//!   gq4 gguf=<path> mode=cmp file=<text> [tokens=64]
//!       logits vs the CPU reference (ft_llm::qwen4) on the same tokens
//!   gq4 gguf=<path> mode=bench [batch=8] [prompt=256] [gen=64]
//!       prefill one prompt per slot (TTFT), then batched decode tok/s
//!   gq4 gguf=<path> mode=long [ctx=32768] [follow=512] [gen=16] [file=<text>]
//!       cold prefill of ctx tokens (TTFT), then a follow-up turn of `follow`
//!       new tokens on the same slot (KV/state cache hit), then decode at ctx
//! common: [gpu=0] [cache_gb=10] [cap=512] [seq=4096] [admit=16]

use ft_gguf::Gguf;
use ft_gpu::qwen4::Qwen4Gpu;
use ft_llm::bpe::BpeTokenizer;
use std::sync::Arc;
use std::time::Instant;

fn arg(name: &str, default: &str) -> String {
    std::env::args()
        .find_map(|a| a.strip_prefix(&format!("{name}=")).map(str::to_string))
        .unwrap_or_else(|| default.to_string())
}
fn argn(name: &str, default: usize) -> usize {
    arg(name, &default.to_string()).parse().unwrap()
}

fn lse_nll(l: &[f32], target: usize) -> f64 {
    let mx = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
    let lse = l.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
    lse - l[target] as f64
}

fn argmax(v: &[f32]) -> usize {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b
}

fn main() -> anyhow::Result<()> {
    let g = Arc::new(Gguf::open(arg("gguf", ""))?);
    let mode = arg("mode", "ppl");
    let batch = argn("batch", 1);
    let cap = argn("cap", 512);
    let seq = argn("seq", 4096);
    let t0 = Instant::now();
    let mut m = Qwen4Gpu::load(g.clone(), argn("gpu", 0), batch.max(1), seq, cap, arg("cache_gb", "10").parse()?)?;
    m.cache.admit_per_step = argn("admit", 16);
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f64());
    let tok = BpeTokenizer::from_gguf(&g)?;
    match mode.as_str() {
        "ppl" => {
            let ctx = argn("ctx", 512);
            let chunks = argn("chunks", 4);
            let all = tok.encode(&std::fs::read_to_string(arg("file", ""))?);
            // variants: qsa (default engine), dense (flash, no QSA), old (scalar attention, no QSA)
            for var in arg("variants", "qsa").split(',') {
                m.qsa_enabled = var == "qsa";
                m.fa_min = if var == "old" { usize::MAX } else { 16 };
                let (mut nll, mut cnt) = (0f64, 0usize);
                let t = Instant::now();
                print!("{var}: ");
                for c in 0..chunks.min(all.len() / ctx) {
                    let toks = &all[c * ctx..(c + 1) * ctx];
                    m.reset_slot(0)?;
                    let mut logits = Vec::new();
                    for (ci, part) in toks.chunks(cap).enumerate() {
                        let e: Vec<(usize, u32)> = part.iter().map(|&t| (0, t)).collect();
                        let want: Vec<bool> =
                            (0..part.len()).map(|j| { let i = ci * cap + j; i >= ctx / 2 && i + 1 < ctx }).collect();
                        logits.extend(m.forward(&e, &want)?);
                    }
                    for (j, l) in logits.iter().enumerate() {
                        nll += lse_nll(l, toks[ctx / 2 + j + 1] as usize);
                        cnt += 1;
                    }
                    print!("[{}]{:.4},", c + 1, (nll / cnt as f64).exp());
                    use std::io::Write;
                    std::io::stdout().flush().ok();
                }
                println!("\n{var}: llama-protocol PPL = {:.4}  ({:.1} tok/s prefill)", (nll / cnt as f64).exp(), (chunks * ctx) as f64 / t.elapsed().as_secs_f64());
            }
        }
        "cmp" => {
            let n = argn("tokens", 64);
            let ids: Vec<u32> = tok.encode(&std::fs::read_to_string(arg("file", ""))?).into_iter().take(n).collect();
            let e: Vec<(usize, u32)> = ids.iter().map(|&t| (0, t)).collect();
            let want = vec![true; ids.len()];
            let layers = std::env::var("FT_DUMP").is_ok();
            if layers {
                m.dump.replace(Some(Vec::new()));
            }
            let lg = m.forward(&e, &want)?;
            let dg = m.dump.take();
            drop(m);
            let mut cpu = ft_llm::qwen4::Qwen4::load(g.clone(), 1, n + 8)?;
            if layers {
                cpu.dump = Some(Vec::new());
            }
            let lc = cpu.forward(&e, &want)?;
            // FT_DUMP=1: relative L2 distance of the residual after each block
            if let (Some(dg), Some(dc)) = (dg, cpu.dump.take()) {
                for (i, (a, b)) in dg.iter().zip(&dc).enumerate() {
                    let num: f64 = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum();
                    let den: f64 = b.iter().map(|y| (*y as f64).powi(2)).sum();
                    println!("layer {:>2} {:<5} rel err {:.2e}", i / 2, if i % 2 == 0 { "mixer" } else { "moe" }, (num / den.max(1e-30)).sqrt());
                }
            }
            let (mut agree, mut maxd, mut nll_g, mut nll_c) = (0, 0f32, 0f64, 0f64);
            for i in 0..ids.len() {
                if argmax(&lg[i]) == argmax(&lc[i]) {
                    agree += 1;
                }
                let d = lg[i].iter().zip(&lc[i]).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
                maxd = maxd.max(d);
                if i + 1 < ids.len() {
                    nll_g += lse_nll(&lg[i], ids[i + 1] as usize);
                    nll_c += lse_nll(&lc[i], ids[i + 1] as usize);
                }
            }
            let k = (ids.len() - 1) as f64;
            println!(
                "top1 agreement {agree}/{}  max|dlogit| {maxd:.4}  ppl gpu {:.4} cpu {:.4}",
                ids.len(),
                (nll_g / k).exp(),
                (nll_c / k).exp()
            );
        }
        "bench" => {
            let plen = argn("prompt", 256);
            let gen = argn("gen", 64);
            let text = "The quarterly operations report covers logistics, staffing, vendor contracts and budget variance. ".repeat(64);
            let base = tok.encode(&text);
            let mut ttft = Vec::new();
            let mut last = vec![0u32; batch];
            for s in 0..batch {
                m.reset_slot(s)?;
                // distinct prompts per slot
                let mut p: Vec<u32> = tok.encode(&format!("[{s}] "));
                p.extend_from_slice(&base[s * 7..s * 7 + plen - p.len()]);
                let t = Instant::now();
                let mut lg = Vec::new();
                for (ci, part) in p.chunks(cap).enumerate() {
                    let e: Vec<(usize, u32)> = part.iter().map(|&t| (s, t)).collect();
                    let mut want = vec![false; part.len()];
                    if (ci + 1) * cap >= p.len() {
                        *want.last_mut().unwrap() = true;
                    }
                    lg = m.forward(&e, &want)?;
                }
                last[s] = argmax(&lg[0]) as u32;
                ttft.push(t.elapsed().as_secs_f64());
            }
            println!("TTFT ({plen}-token prompt, one at a time): {}", ttft.iter().map(|t| format!("{t:.2}s")).collect::<Vec<_>>().join(" "));
            eprintln!("{}", m.report());
            // decode (warmup a few steps for the cache to adapt, then time)
            let warm = argn("warm", 16);
            let mut times = Vec::new();
            for step in 0..gen + warm {
                if step == warm {
                    m.reset_prof();
                }
                let e: Vec<(usize, u32)> = (0..batch).map(|s| (s, last[s])).collect();
                let t = Instant::now();
                let lg = m.forward(&e, &vec![true; batch])?;
                if step >= warm {
                    times.push(t.elapsed().as_secs_f64());
                }
                for s in 0..batch {
                    last[s] = argmax(&lg[s]) as u32;
                }
            }
            let tot: f64 = times.iter().sum();
            println!(
                "decode batch={batch}: {:.1} ms/step  ->  {:.1} tok/s per session, {:.1} tok/s aggregate",
                1e3 * tot / times.len() as f64,
                times.len() as f64 / tot,
                (times.len() * batch) as f64 / tot
            );
            println!("{}", m.report());
        }
        "long" => {
            let n = argn("ctx", 32768);
            let follow = argn("follow", 512);
            let gen = argn("gen", 16);
            let text = match arg("file", "").as_str() {
                "" => "The quarterly operations report covers logistics, staffing, vendor contracts and budget variance across all regional sites. ".repeat(64),
                f => std::fs::read_to_string(f)?,
            };
            let base = tok.encode(&text);
            let all: Vec<u32> = base.iter().cycle().take(n + follow).copied().collect();
            eprintln!("cfg: n_head {} n_kv {} head_dim {}", m.cfg.n_head, m.cfg.n_kv, m.cfg.head_dim);
            m.reset_slot(0)?;
            let prefill = |m: &mut Qwen4Gpu, toks: &[u32], label: &str| -> anyhow::Result<(f64, u32)> {
                let t = Instant::now();
                let mut lg = Vec::new();
                let mut next_mark = 8192;
                let mut done = 0;
                for (ci, part) in toks.chunks(cap).enumerate() {
                    let e: Vec<(usize, u32)> = part.iter().map(|&t| (0, t)).collect();
                    let mut want = vec![false; part.len()];
                    if (ci + 1) * cap >= toks.len() {
                        *want.last_mut().unwrap() = true;
                    }
                    lg = m.forward(&e, &want)?;
                    done += part.len();
                    if done >= next_mark {
                        eprintln!("  {label}: {done} tokens, {:.1}s ({:.0} tok/s)", t.elapsed().as_secs_f64(), done as f64 / t.elapsed().as_secs_f64());
                        next_mark += 8192;
                    }
                }
                Ok((t.elapsed().as_secs_f64(), argmax(&lg[0]) as u32))
            };
            let (tc, _) = prefill(&mut m, &all[..n], "cold")?;
            println!("cold TTFT ({n} tokens): {tc:.2}s  ({:.0} tok/s)", n as f64 / tc);
            if std::env::var("FT_KPROF").is_ok() {
                eprintln!("cold prefill {}", m.report());
            }
            let t = Instant::now();
            let snap = m.snapshot(0)?;
            println!("snapshot at {n}: {:.1} MB in {:.1} ms", snap.bytes() as f64 / 1e6, t.elapsed().as_secs_f64() * 1e3);
            m.reset_prof();
            let (th, mut last) = prefill(&mut m, &all[n..], "hit")?;
            println!("cache-hit TTFT ({follow} new tokens on {n} cached): {th:.3}s");
            eprintln!("{}", m.report());
            let t = Instant::now();
            let mut ids = Vec::new();
            for _ in 0..gen {
                let lg = m.forward(&[(0, last)], &[true])?;
                last = argmax(&lg[0]) as u32;
                ids.push(last);
            }
            println!("decode at ctx {}: {:.1} tok/s", n + follow, gen as f64 / t.elapsed().as_secs_f64());
            if argn("show", 0) == 1 {
                println!("ids {ids:?}");
            }
            // more users: each slot gets its own long context, then batched decode
            let users = argn("users", 1).min(batch);
            if users > 1 {
                let mut last = vec![0u32; users];
                // clone=1: copy user 0's state instead of prefilling (decode
                // timing only; attention reads the same amount either way)
                if argn("clone", 0) == 1 {
                    let snap = m.snapshot(0)?;
                    for u in 1..users {
                        m.restore(u, &snap)?;
                        last[u] = (1000 + u) as u32;
                    }
                }
                for u in (1..users).filter(|_| argn("clone", 0) == 0) {
                    m.reset_slot(u)?;
                    let off = (u * 7919) % base.len();
                    let toks: Vec<u32> = base.iter().cycle().skip(off).take(n).copied().collect();
                    let t = Instant::now();
                    let mut lg = Vec::new();
                    for (ci, part) in toks.chunks(cap).enumerate() {
                        let e: Vec<(usize, u32)> = part.iter().map(|&t| (u, t)).collect();
                        let mut want = vec![false; part.len()];
                        if (ci + 1) * cap >= toks.len() {
                            *want.last_mut().unwrap() = true;
                        }
                        lg = m.forward(&e, &want)?;
                    }
                    last[u] = argmax(&lg[0]) as u32;
                    println!("user {u}: cold TTFT ({n} tokens) {:.1}s", t.elapsed().as_secs_f64());
                }
                last[0] = 0;
                for warm in [true, false] {
                    let steps = if warm { 8 } else { gen.max(16) };
                    m.reset_prof();
                    let t = Instant::now();
                    for _ in 0..steps {
                        let e: Vec<(usize, u32)> = (0..users).map(|u| (u, last[u])).collect();
                        let lg = m.forward(&e, &vec![true; users])?;
                        for u in 0..users {
                            last[u] = argmax(&lg[u]) as u32;
                        }
                        if !warm && argn("show", 0) == 1 {
                            println!("step {last:?}");
                        }
                    }
                    if !warm {
                        let dt = t.elapsed().as_secs_f64() / steps as f64;
                        println!("decode {users} users at ~{n} ctx each: {:.1} ms/step -> {:.1} tok/s per user", dt * 1e3, 1.0 / dt);
                        println!("{}", m.report());
                    }
                }
                return Ok(());
            }
            // next request sharing the first n tokens: rewind and prefill the rest
            let t = Instant::now();
            m.restore(0, &snap)?;
            let tr = t.elapsed().as_secs_f64();
            let (th2, _) = prefill(&mut m, &all[n..], "restored")?;
            println!("prefix-cache TTFT (restore {:.1} ms + {follow} new tokens): {:.3}s", tr * 1e3, tr + th2);
        }
        _ => anyhow::bail!("mode=ppl|cmp|bench|long"),
    }
    Ok(())
}
