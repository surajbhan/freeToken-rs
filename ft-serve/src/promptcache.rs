//! Persistent prompt cache: engine states saved after a known prompt prefix
//! (an agent's system prompt + tool definitions), kept in RAM (LRU budget)
//! and on disk (survives restarts). A request whose prompt starts with a
//! stored prefix loads that state and prefills only the rest.
//!
//! An entry is created explicitly (POST /v1/cache): the server prefills the
//! prefix without generating and stores the slot's state.
//! It is also created by self-warming: a chat request naming a
//! `prompt_cache_key` stores the prefix it shares with that key's previous
//! prompt (the agent's stable part), so agents are cached from their second
//! turn without an explicit warm-up. Entries are
//! matched by tokens, so a changed system prompt never hits a stale entry;
//! the name (e.g. an agent id) is a label for listing / deleting / replacing.
//!
//! File `<hash>.ftpc`: "FTPC" u32 version | u64 model tag | u32 name len |
//! name | u32 n tokens | tokens (u32) | u64 blob len | engine blob.

use anyhow::{Context, Result};
use serde_json::{json, Value};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;

const VERSION: u32 = 1;

pub fn fnv(tokens: &[u32]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &t in tokens {
        for b in t.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    h
}

struct Entry {
    name: String,
    tokens: Vec<u32>,
    hash: u64,
    blob: Option<Arc<Vec<u8>>>,
    /// file and the blob's offset in it
    file: Option<(PathBuf, u64)>,
    bytes: usize,
    used: u64,
    hits: u64,
}

pub struct PromptStore {
    entries: Vec<Entry>,
    dir: Option<PathBuf>,
    model_tag: u64,
    ram_budget: usize,
    disk_budget: usize,
    clock: u64,
}

impl PromptStore {
    /// `dir` None: RAM only. Scans `dir` for entries of this model.
    pub fn open(dir: Option<PathBuf>, model_tag: u64, ram_budget: usize, disk_budget: usize) -> Self {
        let mut s = Self { entries: Vec::new(), dir, model_tag, ram_budget, disk_budget, clock: 0 };
        if let Some(d) = s.dir.clone() {
            if let Err(e) = std::fs::create_dir_all(&d) {
                eprintln!("ft-serve: prompt cache dir {}: {e}; RAM only", d.display());
                s.dir = None;
            } else if let Ok(rd) = std::fs::read_dir(&d) {
                for f in rd.flatten() {
                    let p = f.path();
                    if p.extension().and_then(|e| e.to_str()) != Some("ftpc") {
                        continue;
                    }
                    match s.read_header(&p) {
                        Ok(Some(e)) => s.entries.push(e),
                        Ok(None) => {}
                        Err(e) => eprintln!("ft-serve: skipping {}: {e}", p.display()),
                    }
                }
                // oldest first by file time, so LRU order survives restarts
                s.entries.sort_by_key(|e| e.file.as_ref().and_then(|f| std::fs::metadata(&f.0).ok()?.modified().ok()));
                for e in &mut s.entries {
                    s.clock += 1;
                    e.used = s.clock;
                }
                if !s.entries.is_empty() {
                    eprintln!(
                        "ft-serve: prompt cache: {} entries on disk ({:.1} GB) in {}",
                        s.entries.len(),
                        s.entries.iter().map(|e| e.bytes).sum::<usize>() as f64 / 1e9,
                        d.display()
                    );
                }
            }
        }
        s
    }

    fn read_header(&self, p: &PathBuf) -> Result<Option<Entry>> {
        let mut f = std::io::BufReader::new(std::fs::File::open(p)?);
        let mut b4 = [0u8; 4];
        let mut b8 = [0u8; 8];
        f.read_exact(&mut b4)?;
        anyhow::ensure!(&b4 == b"FTPC", "bad magic");
        f.read_exact(&mut b4)?;
        anyhow::ensure!(u32::from_le_bytes(b4) == VERSION, "unknown version");
        f.read_exact(&mut b8)?;
        if u64::from_le_bytes(b8) != self.model_tag {
            return Ok(None); // another model's entry: leave it alone
        }
        f.read_exact(&mut b4)?;
        let mut name = vec![0u8; u32::from_le_bytes(b4) as usize];
        f.read_exact(&mut name)?;
        f.read_exact(&mut b4)?;
        let n = u32::from_le_bytes(b4) as usize;
        let mut raw = vec![0u8; n * 4];
        f.read_exact(&mut raw)?;
        let tokens: Vec<u32> = raw.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
        f.read_exact(&mut b8)?;
        let bytes = u64::from_le_bytes(b8) as usize;
        let off = f.stream_position()?;
        anyhow::ensure!(std::fs::metadata(p)?.len() == off + bytes as u64, "truncated");
        Ok(Some(Entry {
            name: String::from_utf8_lossy(&name).into_owned(),
            hash: fnv(&tokens),
            tokens,
            blob: None,
            file: Some((p.clone(), off)),
            bytes,
            used: 0,
            hits: 0,
        }))
    }

    /// Longest stored prefix of `prompt` that leaves >= 1 token to prefill.
    pub fn best(&self, prompt: &[u32]) -> Option<(usize, usize)> {
        self.entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens))
            .map(|(i, e)| (i, e.tokens.len()))
            .max_by_key(|&(_, l)| l)
    }

    /// The entry stored under `name`, when `prompt` still starts with it
    /// (leaving >= 1 token to prefill). `Err(())`: there is one, but the
    /// prompt has moved on from it (the agent was edited and not re-warmed).
    pub fn named(&self, name: &str, prompt: &[u32]) -> Result<Option<(usize, usize)>, ()> {
        match self.entries.iter().position(|e| e.name == name) {
            None => Ok(None),
            Some(i) => {
                let e = &self.entries[i];
                if e.tokens.len() < prompt.len() && prompt.starts_with(&e.tokens) {
                    Ok(Some((i, e.tokens.len())))
                } else {
                    Err(())
                }
            }
        }
    }

    /// Exact entry for these tokens.
    pub fn find(&self, tokens: &[u32]) -> Option<usize> {
        let h = fnv(tokens);
        self.entries.iter().position(|e| e.hash == h && e.tokens == tokens)
    }

    pub fn tokens(&self, i: usize) -> &[u32] {
        &self.entries[i].tokens
    }

    /// The entry's engine blob (read from disk if not in RAM).
    pub fn blob(&mut self, i: usize) -> Result<Arc<Vec<u8>>> {
        self.clock += 1;
        let e = &mut self.entries[i];
        e.used = self.clock;
        e.hits += 1;
        if let Some(b) = &e.blob {
            return Ok(b.clone());
        }
        let (p, off) = e.file.clone().context("entry has neither RAM nor disk copy")?;
        let mut f = std::fs::File::open(&p)?;
        f.seek(SeekFrom::Start(off))?;
        let mut v = vec![0u8; e.bytes];
        f.read_exact(&mut v).with_context(|| format!("reading {}", p.display()))?;
        let b = Arc::new(v);
        e.blob = Some(b.clone());
        self.evict_ram(i);
        Ok(b)
    }

    /// Store (or replace) an entry; writes it to disk when a dir is set.
    pub fn insert(&mut self, name: String, tokens: Vec<u32>, blob: Vec<u8>) -> Result<()> {
        // a name labels one prefix: re-warming an agent replaces its entry
        let old: Vec<usize> = (0..self.entries.len()).filter(|&i| self.entries[i].name == name || self.entries[i].tokens == tokens).collect();
        for i in old.into_iter().rev() {
            self.remove_at(i);
        }
        self.clock += 1;
        let hash = fnv(&tokens);
        let bytes = blob.len();
        let file = match &self.dir {
            Some(d) => {
                let p = d.join(format!("{hash:016x}.ftpc"));
                let tmp = d.join(format!("{hash:016x}.ftpc.tmp"));
                let mut head = Vec::new();
                head.extend_from_slice(b"FTPC");
                head.extend_from_slice(&VERSION.to_le_bytes());
                head.extend_from_slice(&self.model_tag.to_le_bytes());
                head.extend_from_slice(&(name.len() as u32).to_le_bytes());
                head.extend_from_slice(name.as_bytes());
                head.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
                for t in &tokens {
                    head.extend_from_slice(&t.to_le_bytes());
                }
                head.extend_from_slice(&(bytes as u64).to_le_bytes());
                let w = (|| -> Result<()> {
                    let mut f = std::io::BufWriter::new(std::fs::File::create(&tmp)?);
                    f.write_all(&head)?;
                    f.write_all(&blob)?;
                    f.into_inner()?.sync_all()?;
                    std::fs::rename(&tmp, &p)?;
                    Ok(())
                })();
                match w {
                    Ok(()) => Some((p, head.len() as u64)),
                    Err(e) => {
                        let _ = std::fs::remove_file(&tmp);
                        eprintln!("ft-serve: prompt cache write failed: {e}; keeping it in RAM only");
                        None
                    }
                }
            }
            None => None,
        };
        self.entries.push(Entry { name, tokens, hash, blob: Some(Arc::new(blob)), file, bytes, used: self.clock, hits: 0 });
        let i = self.entries.len() - 1;
        self.evict_disk(i);
        let i = self.entries.len() - 1;
        self.evict_ram(i);
        Ok(())
    }

    /// Drop RAM copies (least recently used first, never `keep`) over budget;
    /// entries without a disk copy are dropped entirely.
    fn evict_ram(&mut self, keep: usize) {
        loop {
            let ram: usize = self.entries.iter().filter(|e| e.blob.is_some()).map(|e| e.bytes).sum();
            if ram <= self.ram_budget {
                return;
            }
            let Some(v) = (0..self.entries.len()).filter(|&i| i != keep && self.entries[i].blob.is_some()).min_by_key(|&i| self.entries[i].used) else {
                return;
            };
            if self.entries[v].file.is_some() {
                self.entries[v].blob = None;
            } else {
                self.entries.remove(v);
                return self.evict_ram(if v < keep { keep - 1 } else { keep });
            }
        }
    }

    fn evict_disk(&mut self, keep: usize) {
        let mut keep = keep;
        loop {
            let disk: usize = self.entries.iter().filter(|e| e.file.is_some()).map(|e| e.bytes).sum();
            if disk <= self.disk_budget {
                return;
            }
            let Some(v) = (0..self.entries.len()).filter(|&i| i != keep && self.entries[i].file.is_some()).min_by_key(|&i| self.entries[i].used) else {
                return;
            };
            self.remove_at(v);
            if v < keep {
                keep -= 1;
            }
        }
    }

    fn remove_at(&mut self, i: usize) {
        let e = self.entries.remove(i);
        if let Some((p, _)) = e.file {
            let _ = std::fs::remove_file(p);
        }
    }

    /// Delete entries by name; returns how many.
    pub fn remove(&mut self, name: &str) -> usize {
        let v: Vec<usize> = (0..self.entries.len()).filter(|&i| self.entries[i].name == name).collect();
        for &i in v.iter().rev() {
            self.remove_at(i);
        }
        v.len()
    }

    pub fn list(&self) -> Value {
        let mut v: Vec<&Entry> = self.entries.iter().collect();
        v.sort_by_key(|e| std::cmp::Reverse(e.used));
        json!({
            "object": "list",
            "data": v.iter().map(|e| json!({
                "name": e.name,
                "id": format!("{:016x}", e.hash),
                "tokens": e.tokens.len(),
                "bytes": e.bytes,
                "in_memory": e.blob.is_some(),
                "on_disk": e.file.is_some(),
                "hits": e.hits,
            })).collect::<Vec<_>>(),
        })
    }
}
