//! ft-gguf: minimal GGUF v2/v3 reader — header, metadata KVs, tensor table,
//! mmap'd tensor data. Just enough to feed q4_0 MoE expert banks; not a
//! general GGUF toolkit.

use anyhow::{bail, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) if v >= 0 => Some(v as u64),
            Value::I16(v) if v >= 0 => Some(v as u64),
            Value::I32(v) if v >= 0 => Some(v as u64),
            Value::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }
    pub fn as_arr(&self) -> Option<&[Value]> {
        match self {
            Value::Arr(v) => Some(v),
            _ => None,
        }
    }
}

/// (elements per block, bytes per block) for the ggml tensor types we size.
fn block_layout(ggml_type: u32) -> Result<(usize, usize)> {
    Ok(match ggml_type {
        0 => (1, 4),     // f32
        1 => (1, 2),     // f16
        2 => (32, 18),   // q4_0
        3 => (32, 20),   // q4_1
        6 => (32, 22),   // q5_0
        7 => (32, 24),   // q5_1
        8 => (32, 34),   // q8_0
        10 => (256, 84),  // q2_k
        11 => (256, 110), // q3_k
        12 => (256, 144), // q4_k
        13 => (256, 176), // q5_k
        14 => (256, 210), // q6_k
        16 => (256, 66),  // iq2_xxs
        30 => (1, 2),    // bf16
        39 => (32, 17),  // mxfp4
        40 => (64, 36),  // nvfp4
        t => bail!("unsupported ggml type {t}"),
    })
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    /// ne[0] is the contiguous (row/k) dimension, ggml order.
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// byte offset within the data section
    pub offset: u64,
    pub nbytes: u64,
}

pub struct Gguf {
    mmap: Mmap,
    file: File,
    pub meta: HashMap<String, Value>,
    pub tensors: HashMap<String, TensorInfo>,
    data_start: usize,
}

struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            bail!("gguf: truncated at {}+{n}", self.pos);
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        Ok(String::from_utf8(self.take(n)?.to_vec())?)
    }
    fn value(&mut self, ty: u32) -> Result<Value> {
        Ok(match ty {
            0 => Value::U8(self.take(1)?[0]),
            1 => Value::I8(self.take(1)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.take(2)?.try_into()?)),
            3 => Value::I16(i16::from_le_bytes(self.take(2)?.try_into()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(self.u32()? as i32),
            6 => Value::F32(f32::from_le_bytes(self.take(4)?.try_into()?)),
            7 => Value::Bool(self.take(1)?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                let ety = self.u32()?;
                let n = self.u64()? as usize;
                let mut v = Vec::with_capacity(n.min(1 << 20));
                for _ in 0..n {
                    v.push(self.value(ety)?);
                }
                Value::Arr(v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(self.u64()? as i64),
            12 => Value::F64(f64::from_le_bytes(self.take(8)?.try_into()?)),
            t => bail!("gguf: unknown value type {t}"),
        })
    }
}

impl Gguf {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())
            .with_context(|| format!("open {}", path.as_ref().display()))?;
        let mmap = unsafe { Mmap::map(&file)? };
        let mut r = Reader { buf: &mmap, pos: 0 };

        if r.take(4)? != b"GGUF" {
            bail!("not a GGUF file");
        }
        let version = r.u32()?;
        if !(2..=3).contains(&version) {
            bail!("unsupported GGUF version {version}");
        }
        let n_tensors = r.u64()? as usize;
        let n_kv = r.u64()? as usize;

        let mut meta = HashMap::new();
        for _ in 0..n_kv {
            let key = r.string()?;
            let ty = r.u32()?;
            meta.insert(key, r.value(ty)?);
        }

        let mut tensors = HashMap::new();
        for _ in 0..n_tensors {
            let name = r.string()?;
            let n_dims = r.u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r.u64()?);
            }
            let ggml_type = r.u32()?;
            let offset = r.u64()?;
            let nelems: u64 = dims.iter().product();
            let (be, bb) = block_layout(ggml_type)?;
            if nelems as usize % be != 0 {
                bail!("tensor {name}: {nelems} elems not divisible by block {be}");
            }
            let nbytes = nelems / be as u64 * bb as u64;
            tensors.insert(name, TensorInfo { dims, ggml_type, offset, nbytes });
        }

        let alignment = meta
            .get("general.alignment")
            .and_then(Value::as_u64)
            .unwrap_or(32) as usize;
        let data_start = r.pos.div_ceil(alignment) * alignment;

        Ok(Self { mmap, file, meta, tensors, data_start })
    }

    pub fn tensor(&self, name: &str) -> Result<&TensorInfo> {
        self.tensors
            .get(name)
            .with_context(|| format!("tensor {name} not found"))
    }

    /// `<arch>.<key>` metadata lookup as u64 (arch = general.architecture).
    pub fn arch(&self) -> &str {
        self.meta
            .get("general.architecture")
            .and_then(Value::as_str)
            .unwrap_or("")
    }
    pub fn arch_u64(&self, key: &str) -> Option<u64> {
        self.meta
            .get(&format!("{}.{key}", self.arch()))
            .and_then(Value::as_u64)
    }
    pub fn arch_f64(&self, key: &str) -> Option<f64> {
        self.meta
            .get(&format!("{}.{key}", self.arch()))
            .and_then(Value::as_f64)
    }

    /// Advise the kernel about the whole mapping (e.g. MADV_WILLNEED to
    /// prefetch, MADV_HUGEPAGE for fewer TLB misses on big weight scans).
    pub fn advise_willneed(&self) {
        let _ = self.mmap.advise(memmap2::Advice::WillNeed);
    }

    /// Fault the whole mapping into the page cache now (parallel 1 MiB
    /// sequential reads), so random-access tensors — embedding tables, CPU-
    /// side experts — never page in from disk mid-request. Returns bytes.
    pub fn prefault(&self) -> usize {
        self.prefault_skip(&[])
    }

    /// `prefault` except the given byte ranges of the mapping (e.g. tensors
    /// that get copied elsewhere and released). Returns bytes touched.
    pub fn prefault_skip(&self, skip: &[std::ops::Range<usize>]) -> usize {
        let m: &[u8] = &self.mmap;
        let chunk = 1 << 20;
        let n = m.len().div_ceil(chunk);
        let skipped = |i: usize| {
            let (a, b) = (i * chunk, ((i + 1) * chunk).min(m.len()));
            skip.iter().any(|r| r.start <= a && b <= r.end)
        };
        if skip.is_empty() {
            self.advise_willneed();
        }
        let threads = std::thread::available_parallelism().map_or(4, |v| v.get()).min(16);
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                sc.spawn(|| {
                    let mut acc = 0u8;
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= n {
                            break;
                        }
                        if skipped(i) {
                            continue;
                        }
                        let c = &m[i * chunk..((i + 1) * chunk).min(m.len())];
                        for p in c.iter().step_by(4096) {
                            acc ^= *p;
                        }
                    }
                    std::hint::black_box(acc);
                });
            }
        });
        m.len() - (0..n).filter(|&i| skipped(i)).map(|i| ((i + 1) * chunk).min(m.len()) - i * chunk).sum::<usize>()
    }

    /// Byte range of a slice of the mapping (e.g. tensor data) within it.
    /// The whole file mapping (page aligned).
    pub fn bytes(&self) -> &[u8] {
        &self.mmap[..]
    }

    pub fn range_of(&self, data: &[u8]) -> std::ops::Range<usize> {
        let a = data.as_ptr() as usize - self.mmap.as_ptr() as usize;
        assert!(a + data.len() <= self.mmap.len(), "slice not in this mapping");
        a..a + data.len()
    }

    /// Drop a slice of the mapping from this process and from the page
    /// cache (clean file pages only; the file is never written). For tensors
    /// that were copied to their own memory.
    pub fn release(&self, data: &[u8]) {
        let r = self.range_of(data);
        // 16 KB covers both 4 KB (x86 Linux) and 16 KB (Apple silicon) pages
        let (a, b) = (r.start.div_ceil(16384) * 16384, r.end / 16384 * 16384);
        if b <= a {
            return;
        }
        unsafe {
            let _ = self.mmap.unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, a, b - a);
            #[cfg(target_os = "linux")]
            libc::posix_fadvise(std::os::fd::AsRawFd::as_raw_fd(&self.file), a as libc::off_t, (b - a) as libc::off_t, libc::POSIX_FADV_DONTNEED);
        }
    }

    pub fn tensor_data(&self, name: &str) -> Result<&[u8]> {
        let t = self.tensor(name)?;
        let a = self.data_start + t.offset as usize;
        let b = a + t.nbytes as usize;
        if b > self.mmap.len() {
            bail!("tensor {name} data out of bounds");
        }
        Ok(&self.mmap[a..b])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Hand-craft a tiny GGUF v3 file: one KV, one q4_0 tensor.
    #[test]
    fn parses_handcrafted_file() -> Result<()> {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend(b"GGUF");
        buf.extend(3u32.to_le_bytes()); // version
        buf.extend(1u64.to_le_bytes()); // n_tensors
        buf.extend(1u64.to_le_bytes()); // n_kv
        // kv: "general.alignment" = u32 32
        let key = b"general.alignment";
        buf.extend((key.len() as u64).to_le_bytes());
        buf.extend(key);
        buf.extend(4u32.to_le_bytes()); // type u32
        buf.extend(32u32.to_le_bytes());
        // tensor: "t" dims [64, 2] q4_0 offset 0
        buf.extend(1u64.to_le_bytes());
        buf.extend(b"t");
        buf.extend(2u32.to_le_bytes());
        buf.extend(64u64.to_le_bytes());
        buf.extend(2u64.to_le_bytes());
        buf.extend(2u32.to_le_bytes()); // q4_0
        buf.extend(0u64.to_le_bytes());
        // pad to alignment, then data: 128 elems / 32 * 18 = 72 bytes
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
        let data_start = buf.len();
        buf.extend(std::iter::repeat(0xABu8).take(72));

        let dir = std::env::temp_dir().join("ft-gguf-test");
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("tiny.gguf");
        File::create(&path)?.write_all(&buf)?;

        let g = Gguf::open(&path)?;
        assert_eq!(g.data_start, data_start);
        let t = g.tensor("t")?;
        assert_eq!(t.dims, vec![64, 2]);
        assert_eq!(t.nbytes, 72);
        assert!(g.tensor_data("t")?.iter().all(|&b| b == 0xAB));
        assert_eq!(g.meta["general.alignment"].as_u64(), Some(32));
        Ok(())
    }
}
