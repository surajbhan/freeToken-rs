//! GPT-2 style byte-level BPE (Qwen, Llama-3, etc. GGUF `tokenizer.ggml.model
//! = gpt2`). Vocab + merges come from GGUF metadata; the pre-tokenizer regex
//! is chosen by `tokenizer.ggml.pre`.

use anyhow::{bail, Context, Result};
use fancy_regex::Regex;
use ft_gguf::{Gguf, Value};
use std::collections::HashMap;
use std::sync::Mutex;

pub struct BpeTokenizer {
    pub vocab: Vec<String>,
    id_of: HashMap<String, u32>,
    /// (left id, right id) -> (rank, merged id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    /// control / user-defined tokens matched verbatim in input text,
    /// longest first
    specials: Vec<(String, u32)>,
    is_special: Vec<bool>,
    byte_enc: [char; 256],
    byte_dec: HashMap<char, u8>,
    pre: Regex,
    cache: Mutex<HashMap<String, Vec<u32>>>,
    /// emit a pre-token directly when it is itself a vocab entry
    ignore_merges: bool,
    pub bos: Option<u32>,
    pub eos: u32,
    /// additional stop ids (e.g. <|im_end|>, <|endoftext|>)
    pub stops: Vec<u32>,
}

/// GPT-2 bytes_to_unicode: printable bytes map to themselves, the rest to
/// U+0100.. in order.
fn byte_table() -> [char; 256] {
    let mut t = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256u32 {
        let printable = (b'!' as u32..=b'~' as u32).contains(&b)
            || (0xA1..=0xAC).contains(&b)
            || (0xAE..=0xFF).contains(&b);
        t[b as usize] = if printable {
            char::from_u32(b).unwrap()
        } else {
            let c = char::from_u32(256 + n).unwrap();
            n += 1;
            c
        };
    }
    t
}

fn pre_regex(pre: &str) -> &'static str {
    match pre {
        // o200k family (gpt-4o, llama4, inkling2)
        "gpt-4o" | "llama4" | "inkling2" | "kanana2" => {
            r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        }
        // qwen2 / qwen3 / qwen35 family
        "qwen2" | "qwen35" | "qwen3" | "qwen4" => {
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        }
        // llama-3 style
        _ => {
            r"(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        }
    }
}

impl BpeTokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let model = g.meta.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or("");
        if model != "gpt2" {
            bail!("BpeTokenizer: tokenizer.ggml.model = {model:?}, expected gpt2");
        }
        let toks = g
            .meta
            .get("tokenizer.ggml.tokens")
            .and_then(Value::as_arr)
            .context("tokenizer.ggml.tokens")?;
        let vocab: Vec<String> = toks.iter().map(|t| t.as_str().unwrap_or_default().to_string()).collect();
        let id_of: HashMap<String, u32> = vocab.iter().enumerate().map(|(i, s)| (s.clone(), i as u32)).collect();
        let types: Vec<u64> = g
            .meta
            .get("tokenizer.ggml.token_type")
            .and_then(Value::as_arr)
            .map(|a| a.iter().map(|v| v.as_u64().unwrap_or(1)).collect())
            .unwrap_or_else(|| vec![1; vocab.len()]);
        let mut merges = HashMap::new();
        if let Some(ms) = g.meta.get("tokenizer.ggml.merges").and_then(Value::as_arr) {
            for (rank, m) in ms.iter().enumerate() {
                let m = m.as_str().unwrap_or_default();
                let Some(sp) = m.find(' ') else { continue };
                let (a, b) = (&m[..sp], &m[sp + 1..]);
                if let (Some(&ia), Some(&ib), Some(&im)) =
                    (id_of.get(a), id_of.get(b), id_of.get(&format!("{a}{b}")))
                {
                    merges.insert((ia, ib), (rank as u32, im));
                }
            }
        }
        let mut specials: Vec<(String, u32)> = vocab
            .iter()
            .enumerate()
            .filter(|(i, s)| matches!(types[*i], 3 | 4) && !s.is_empty() && !s.starts_with("[PAD"))
            .map(|(i, s)| (s.clone(), i as u32))
            .collect();
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let is_special: Vec<bool> = types.iter().map(|&t| matches!(t, 3 | 4)).collect();
        let byte_enc = byte_table();
        let byte_dec = byte_enc.iter().enumerate().map(|(b, &c)| (c, b as u8)).collect();
        let pre = g.meta.get("tokenizer.ggml.pre").and_then(Value::as_str).unwrap_or("default");
        let get = |k: &str| g.meta.get(k).and_then(Value::as_u64).map(|v| v as u32);
        let add_bos = g
            .meta
            .get("tokenizer.ggml.add_bos_token")
            .map(|v| matches!(v, Value::Bool(true)))
            .unwrap_or(false);
        let eos = get("tokenizer.ggml.eos_token_id").context("eos id")?;
        let mut stops = vec![eos];
        for s in ["<|im_end|>", "<|endoftext|>", "<|eot_id|>", "<|end_of_text|>"] {
            if let Some(&i) = id_of.get(s) {
                if !stops.contains(&i) {
                    stops.push(i);
                }
            }
        }
        Ok(Self {
            bos: if add_bos { get("tokenizer.ggml.bos_token_id") } else { None },
            eos,
            stops,
            pre: Regex::new(pre_regex(pre))?,
            ignore_merges: matches!(pre, "inkling2" | "llama3" | "llama-bpe" | "qwen4"),
            vocab,
            id_of,
            merges,
            specials,
            is_special,
            byte_enc,
            byte_dec,
            cache: Mutex::new(HashMap::new()),
        })
    }

    /// Control / user-defined token (chat markers), matched verbatim by
    /// `encode`: text after one never changes the tokens before it.
    pub fn is_special(&self, id: u32) -> bool {
        self.is_special.get(id as usize).copied().unwrap_or(false)
    }

    pub fn token_id(&self, s: &str) -> Option<u32> {
        self.id_of.get(s).copied()
    }

    fn bpe_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if let Some(v) = self.cache.lock().unwrap().get(chunk) {
            out.extend_from_slice(v);
            return;
        }
        if self.ignore_merges {
            let mapped: String = chunk.bytes().map(|b| self.byte_enc[b as usize]).collect();
            if let Some(&id) = self.id_of.get(&mapped) {
                out.push(id);
                return;
            }
        }
        let mut syms: Vec<u32> = chunk
            .bytes()
            .map(|b| self.id_of[&self.byte_enc[b as usize].to_string()])
            .collect();
        loop {
            let mut best: Option<(u32, usize, u32)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                if let Some(&(rank, merged)) = self.merges.get(&(syms[i], syms[i + 1])) {
                    if best.map_or(true, |(r, _, _)| rank < r) {
                        best = Some((rank, i, merged));
                    }
                }
            }
            let Some((_, i, merged)) = best else { break };
            syms[i] = merged;
            syms.remove(i + 1);
        }
        let mut c = self.cache.lock().unwrap();
        if c.len() < 1 << 16 {
            c.insert(chunk.to_string(), syms.clone());
        }
        out.extend(syms);
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        for m in self.pre.find_iter(text) {
            match m {
                Ok(m) => self.bpe_chunk(m.as_str(), out),
                Err(_) => self.bpe_chunk(text, out),
            }
        }
    }

    /// Encode text, matching special tokens (chat markers) verbatim.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::new();
        if let Some(b) = self.bos {
            out.push(b);
        }
        let mut rest = text;
        'outer: while !rest.is_empty() {
            // earliest special occurrence
            let mut hit: Option<(usize, &str, u32)> = None;
            for (s, id) in &self.specials {
                if let Some(p) = rest.find(s.as_str()) {
                    if hit.map_or(true, |(hp, hs, _)| p < hp || (p == hp && s.len() > hs.len())) {
                        hit = Some((p, s, *id));
                    }
                }
            }
            match hit {
                Some((p, s, id)) => {
                    self.encode_plain(&rest[..p], &mut out);
                    out.push(id);
                    rest = &rest[p + s.len()..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break 'outer;
                }
            }
        }
        out
    }

    pub fn token_bytes(&self, id: u32) -> Vec<u8> {
        let s = &self.vocab[id as usize];
        if self.is_special[id as usize] {
            return s.as_bytes().to_vec();
        }
        s.chars().filter_map(|c| self.byte_dec.get(&c).copied()).collect()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.token_bytes(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Incremental detokenizer: byte-level tokens may split UTF-8 sequences, so
/// hold back incomplete trailing bytes until the next token completes them.
#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid = e.valid_up_to();
                // an invalid (not merely incomplete) sequence: emit lossy
                if e.error_len().is_some() || self.pending.len() - valid > 3 {
                    let out = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    return out;
                }
                let out = String::from_utf8(self.pending[..valid].to_vec()).unwrap();
                self.pending.drain(..valid);
                out
            }
        }
    }
}
