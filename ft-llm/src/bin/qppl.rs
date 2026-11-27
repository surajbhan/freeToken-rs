//! qppl gguf=<path> file=<text> [tokens=1024] [chunk=128]
//! Teacher-forced perplexity (and top-1 next-token accuracy) over a text —
//! the quantitative correctness gate for kernel / numerics changes.

use ft_gguf::Gguf;
use ft_llm::{bpe::BpeTokenizer, qwen35::Qwen35};
use std::sync::Arc;
use std::time::Instant;

fn arg(name: &str, default: &str) -> String {
    std::env::args()
        .find_map(|a| a.strip_prefix(&format!("{name}=")).map(str::to_string))
        .unwrap_or_else(|| default.to_string())
}

fn main() -> anyhow::Result<()> {
    let g = Arc::new(Gguf::open(arg("gguf", ""))?);
    let tok = BpeTokenizer::from_gguf(&g)?;
    let text = std::fs::read_to_string(arg("file", ""))?;
    let n: usize = arg("tokens", "1024").parse()?;
    let chunk: usize = arg("chunk", "128").parse()?;
    if let Some(ctx) = std::env::args().find_map(|a| a.strip_prefix("llama_ctx=").map(|v| v.parse::<usize>().unwrap())) {
        // llama-perplexity protocol: independent ctx-token chunks, score
        // the second half of each (first half is context)
        let chunks: usize = arg("chunks", "4").parse()?;
        let all = tok.encode(&text);
        let mut m = Qwen35::load(g.clone(), 1, ctx + 8)?;
        let (mut nll, mut cnt) = (0f64, 0usize);
        for c in 0..chunks.min(all.len() / ctx) {
            let toks = &all[c * ctx..(c + 1) * ctx];
            m.reset_slot(0);
            let e: Vec<(usize, u32)> = toks.iter().map(|&t| (0, t)).collect();
            let want: Vec<bool> = (0..ctx).map(|i| i >= ctx / 2 && i + 1 < ctx).collect();
            let logits = m.forward(&e, &want)?;
            for (j, l) in logits.iter().enumerate() {
                let target = toks[ctx / 2 + j + 1] as usize;
                let mx = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
                let lse = l.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
                nll += lse - l[target] as f64;
                cnt += 1;
            }
            print!("[{}]{:.4},", c + 1, (nll / cnt as f64).exp());
        }
        println!("\nllama-protocol PPL = {:.4}", (nll / cnt as f64).exp());
        return Ok(());
    }
    let ids: Vec<u32> = tok.encode(&text).into_iter().take(n + 1).collect();
    let mut m = Qwen35::load(g.clone(), 1, ids.len() + 8)?;
    let t0 = Instant::now();
    let (mut nll, mut cnt, mut hit) = (0f64, 0usize, 0usize);
    for (ci, c) in ids[..ids.len() - 1].chunks(chunk).enumerate() {
        let e: Vec<(usize, u32)> = c.iter().map(|&t| (0, t)).collect();
        let logits = m.forward(&e, &vec![true; c.len()])?;
        for (j, l) in logits.iter().enumerate() {
            let target = ids[ci * chunk + j + 1] as usize;
            let mx = l.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b));
            let lse = l.iter().map(|&v| ((v - mx) as f64).exp()).sum::<f64>().ln() + mx as f64;
            nll += lse - l[target] as f64;
            cnt += 1;
            if ft_llm::ops::argmax(l) as usize == target {
                hit += 1;
            }
        }
    }
    println!(
        "tokens {cnt}  ppl {:.4}  top1 {:.2}%  ({:.1} tok/s)",
        (nll / cnt as f64).exp(),
        100.0 * hit as f64 / cnt as f64,
        cnt as f64 / t0.elapsed().as_secs_f64()
    );
    Ok(())
}
