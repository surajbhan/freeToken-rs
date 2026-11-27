//! qgen gguf=<path> [prompt="..."] [n=64] [chat=1] [think=0]
//! Greedy generation on CPU with prefill/decode timing.

use ft_gguf::Gguf;
use ft_llm::{bpe::BpeTokenizer, ops::argmax, qwen35::Qwen35};
use std::io::Write;
use std::sync::Arc;
use std::time::Instant;

fn arg(name: &str, default: &str) -> String {
    std::env::args()
        .find_map(|a| a.strip_prefix(&format!("{name}=")).map(str::to_string))
        .unwrap_or_else(|| default.to_string())
}

fn main() -> anyhow::Result<()> {
    let path = arg("gguf", "");
    let n: usize = arg("n", "64").parse()?;
    let prompt = arg("prompt", "Explain in two sentences why the sky is blue.");
    let chat = arg("chat", "1") == "1";
    let think = arg("think", "0") == "1";
    let chunk: usize = arg("chunk", "64").parse()?;
    let t0 = Instant::now();
    let g = Arc::new(Gguf::open(&path)?);
    let tok = BpeTokenizer::from_gguf(&g)?;
    let mut m = Qwen35::load(g.clone(), 1, 32768)?;
    eprintln!(
        "loaded {} in {:.2}s: {:?}\nweights/step {:.2} GB, isa {:?}, threads {}",
        path,
        t0.elapsed().as_secs_f64(),
        m.cfg,
        m.weight_bytes() as f64 / 1e9,
        ft_cpu::isa(),
        rayon::current_num_threads()
    );
    let text = if chat {
        let t = format!("<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n");
        if think { t + "<think>\n" } else { t + "<think>\n\n</think>\n\n" }
    } else {
        prompt.clone()
    };
    let ids = tok.encode(&text);
    eprintln!("prompt tokens ({}): {:?}", ids.len(), &ids[..ids.len().min(40)]);
    let t1 = Instant::now();
    let mut logits = Vec::new();
    for c in ids.chunks(chunk) {
        let e: Vec<(usize, u32)> = c.iter().map(|&t| (0, t)).collect();
        let mut want = vec![false; c.len()];
        *want.last_mut().unwrap() = true;
        logits = m.forward(&e, &want)?.pop().unwrap();
    }
    let pf = t1.elapsed().as_secs_f64();
    eprintln!("prefill profile: {}", ft_llm::qwen35::prof_report());
    for p in ft_llm::qwen35::PROF.iter() {
        p.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    eprintln!(
        "prefill {:.2}s ({:.1} tok/s); top5 {:?}",
        pf,
        ids.len() as f64 / pf,
        top[..5].iter().map(|&(i, l)| (tok.decode(&[i as u32]), l)).collect::<Vec<_>>()
    );
    let mut next = argmax(&logits);
    let mut out = Vec::new();
    let mut dec = ft_llm::bpe::StreamDecoder::default();
    let t2 = Instant::now();
    for _ in 0..n {
        if tok.stops.contains(&next) {
            break;
        }
        out.push(next);
        print!("{}", dec.push(&tok.token_bytes(next)));
        std::io::stdout().flush().ok();
        let l = m.forward(&[(0, next)], &[true])?.pop().unwrap();
        next = argmax(&l);
    }
    let dt = t2.elapsed().as_secs_f64();
    println!();
    eprintln!("decode profile: {}", ft_llm::qwen35::prof_report());
    eprintln!(
        "decode {} tokens in {:.2}s = {:.2} tok/s ({:.1} GB/s effective)",
        out.len(),
        dt,
        out.len() as f64 / dt,
        m.weight_bytes() as f64 * out.len() as f64 / dt / 1e9
    );
    Ok(())
}
