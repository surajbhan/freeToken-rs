//! GGML weight block formats (native GGUF layouts, no repacking — weights
//! stay mmap-able and page-cache shared) + scalar reference dequantization
//! and the int8 activation format every SIMD dot kernel consumes.

use anyhow::{bail, Result};
use half::{bf16, f16};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    /// 32-element blocks: f16 d, u32 high bits, 16 bytes of low nibbles (row gathers only)
    Q5_0,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    /// 64-element blocks: 4 UE4M3 scales (one per 16) + 32 bytes of E2M1
    Nvfp4,
}

/// E2M1 values doubled (ggml kvalues_fp4); the matching UE4M3 decode
/// returns half the scale.
pub const FP4_VALUES: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// UE4M3 scale decode (× 0.5, ggml convention), table-driven.
pub fn ue4m3(x: u8) -> f32 {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| {
        let mut t = [0f32; 256];
        for (i, v) in t.iter_mut().enumerate() {
            let x = i as u8;
            if x == 0 || x == 0x7F {
                continue;
            }
            let (e, m) = (((x >> 3) & 0xF) as i32, (x & 7) as f32);
            let raw = if e == 0 { m * 2f32.powi(-9) } else { (1.0 + m / 8.0) * 2f32.powi(e - 7) };
            *v = raw * 0.5;
        }
        t
    })[x as usize]
}

impl WType {
    pub fn from_ggml(t: u32) -> Result<Self> {
        Ok(match t {
            0 => WType::F32,
            1 => WType::F16,
            30 => WType::BF16,
            2 => WType::Q4_0,
            3 => WType::Q4_1,
            6 => WType::Q5_0,
            8 => WType::Q8_0,
            12 => WType::Q4K,
            13 => WType::Q5K,
            14 => WType::Q6K,
            40 => WType::Nvfp4,
            t => bail!("ft-cpu: unsupported ggml weight type {t}"),
        })
    }
    /// (elements, bytes) per block
    pub fn block(self) -> (usize, usize) {
        match self {
            WType::F32 => (1, 4),
            WType::F16 | WType::BF16 => (1, 2),
            WType::Q4_0 => (32, 18),
            WType::Q4_1 => (32, 20),
            WType::Q5_0 => (32, 22),
            WType::Q8_0 => (32, 34),
            WType::Q4K => (256, 144),
            WType::Q5K => (256, 176),
            WType::Q6K => (256, 210),
            WType::Nvfp4 => (64, 36),
        }
    }
    pub fn row_bytes(self, k: usize) -> usize {
        let (be, bb) = self.block();
        debug_assert!(k % be == 0);
        k / be * bb
    }
    pub fn is_float(self) -> bool {
        matches!(self, WType::F32 | WType::F16 | WType::BF16)
    }
}

#[inline]
pub fn rd_f16(b: &[u8], off: usize) -> f32 {
    f16::from_le_bytes([b[off], b[off + 1]]).to_f32()
}

/// 6-bit (scale, min) pair `j` of a Q4_K/Q5_K 12-byte scales field.
#[inline]
pub fn scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

/// Scalar reference dequantization of one row of `k` elements.
pub fn dequant_row(t: WType, row: &[u8], out: &mut [f32]) {
    let k = out.len();
    match t {
        WType::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = f32::from_le_bytes(row[4 * i..4 * i + 4].try_into().unwrap());
            }
        }
        WType::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = rd_f16(row, 2 * i);
            }
        }
        WType::BF16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = bf16::from_le_bytes([row[2 * i], row[2 * i + 1]]).to_f32();
            }
        }
        WType::Q4_0 => {
            for b in 0..k / 32 {
                let blk = &row[b * 18..];
                let d = rd_f16(blk, 0);
                for l in 0..16 {
                    let q = blk[2 + l];
                    out[b * 32 + l] = d * ((q & 0xF) as f32 - 8.0);
                    out[b * 32 + l + 16] = d * ((q >> 4) as f32 - 8.0);
                }
            }
        }
        WType::Q5_0 => {
            for b in 0..k / 32 {
                let blk = &row[b * 22..];
                let d = rd_f16(blk, 0);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                for j in 0..16 {
                    let q = blk[6 + j];
                    let h0 = (((qh >> j) << 4) & 0x10) as u8;
                    let h1 = ((qh >> (j + 12)) & 0x10) as u8;
                    out[b * 32 + j] = d * (((q & 0xF) | h0) as f32 - 16.0);
                    out[b * 32 + j + 16] = d * (((q >> 4) | h1) as f32 - 16.0);
                }
            }
        }
        WType::Q4_1 => {
            for b in 0..k / 32 {
                let blk = &row[b * 20..];
                let (d, m) = (rd_f16(blk, 0), rd_f16(blk, 2));
                for l in 0..16 {
                    let q = blk[4 + l];
                    out[b * 32 + l] = d * (q & 0xF) as f32 + m;
                    out[b * 32 + l + 16] = d * (q >> 4) as f32 + m;
                }
            }
        }
        WType::Q8_0 => {
            for b in 0..k / 32 {
                let blk = &row[b * 34..];
                let d = rd_f16(blk, 0);
                for l in 0..32 {
                    out[b * 32 + l] = d * (blk[2 + l] as i8) as f32;
                }
            }
        }
        WType::Q4K | WType::Q5K => {
            let five = t == WType::Q5K;
            let bb = if five { 176 } else { 144 };
            for b in 0..k / 256 {
                let blk = &row[b * bb..];
                let d = rd_f16(blk, 0);
                let dmin = rd_f16(blk, 2);
                let sc = &blk[4..16];
                let (qh, ql) = if five {
                    (&blk[16..48], &blk[48..176])
                } else {
                    (&blk[0..0], &blk[16..144])
                };
                let y = &mut out[b * 256..];
                for j in 0..4 {
                    let (s1, m1) = scale_min_k4(2 * j, sc);
                    let (s2, m2) = scale_min_k4(2 * j + 1, sc);
                    for l in 0..32 {
                        let q = ql[j * 32 + l];
                        let (mut lo, mut hi) = ((q & 0xF) as i32, (q >> 4) as i32);
                        if five {
                            lo += (((qh[l] >> (2 * j)) & 1) as i32) << 4;
                            hi += (((qh[l] >> (2 * j + 1)) & 1) as i32) << 4;
                        }
                        y[j * 64 + l] = d * s1 as f32 * lo as f32 - dmin * m1 as f32;
                        y[j * 64 + 32 + l] = d * s2 as f32 * hi as f32 - dmin * m2 as f32;
                    }
                }
            }
        }
        WType::Nvfp4 => {
            for b in 0..k / 64 {
                let blk = &row[b * 36..];
                for s in 0..4 {
                    let d = ue4m3(blk[s]);
                    for j in 0..8 {
                        let q = blk[4 + s * 8 + j];
                        out[b * 64 + s * 16 + j] = d * FP4_VALUES[(q & 0xF) as usize] as f32;
                        out[b * 64 + s * 16 + j + 8] = d * FP4_VALUES[(q >> 4) as usize] as f32;
                    }
                }
            }
        }
        WType::Q6K => {
            for b in 0..k / 256 {
                let blk = &row[b * 210..];
                let d = rd_f16(blk, 208);
                let y = &mut out[b * 256..];
                for h in 0..2 {
                    let ql = &blk[h * 64..];
                    let qh = &blk[128 + h * 32..];
                    let sc = &blk[192 + h * 8..];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        let s = |i: usize| d * (sc[i] as i8) as f32;
                        y[h * 128 + l] = s(is) * q1 as f32;
                        y[h * 128 + l + 32] = s(is + 2) * q2 as f32;
                        y[h * 128 + l + 64] = s(is + 4) * q3 as f32;
                        y[h * 128 + l + 96] = s(is + 6) * q4 as f32;
                    }
                }
            }
        }
    }
}

/// Activation vector quantized to int8 with one scale per 32 elements.
/// `ds16[i]` = scale * Σ q over the i-th 16-element half-block: the
/// correction term every offset weight format (q-8, q-32, mins) needs.
#[derive(Clone, Default)]
pub struct QAct {
    pub k: usize,
    pub qs: Vec<i8>,
    pub d: Vec<f32>,
    pub ds16: Vec<f32>,
    /// scale * Σ q over each whole 32-block (= ds16 pairs summed)
    pub ds32: Vec<f32>,
    /// lane-expanded forms matching the SIMD dot layout (lane i covers
    /// activation bytes 4i..4i+3): dxe[i] = d of lane's block,
    /// dse[i] = ds16 of lane's 16-half / 4 (so 4 lanes sum to ds16)
    pub dxe: Vec<f32>,
    pub dse: Vec<f32>,
    /// the original float activation, for float-weight rows
    pub xf: Vec<f32>,
}

impl QAct {
    pub fn new(k: usize) -> Self {
        Self {
            k,
            qs: vec![0; k],
            d: vec![0.0; k / 32],
            ds16: vec![0.0; k / 16],
            ds32: vec![0.0; k / 32],
            dxe: vec![0.0; k / 4],
            dse: vec![0.0; k / 4],
            xf: vec![0.0; k],
        }
    }
    pub fn quantize(x: &[f32]) -> Self {
        let mut a = Self::new(x.len());
        a.set(x);
        a
    }
    pub fn set(&mut self, x: &[f32]) {
        assert_eq!(x.len() % 32, 0, "activation length must be a multiple of 32");
        if self.k != x.len() {
            *self = Self::new(x.len());
        }
        self.xf.copy_from_slice(x);
        for b in 0..x.len() / 32 {
            let xs = &x[b * 32..b * 32 + 32];
            let amax = xs.iter().fold(0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d > 0.0 { 1.0 / d } else { 0.0 };
            let mut s = [0i32; 2];
            for (i, &v) in xs.iter().enumerate() {
                let q = (v * id).round() as i32;
                self.qs[b * 32 + i] = q as i8;
                s[i / 16] += q;
            }
            self.d[b] = d;
            self.ds16[2 * b] = d * s[0] as f32;
            self.ds16[2 * b + 1] = d * s[1] as f32;
            self.ds32[b] = d * (s[0] + s[1]) as f32;
            for l in 0..8 {
                self.dxe[b * 8 + l] = d;
                self.dse[b * 8 + l] = d * s[l / 4] as f32 * 0.25;
            }
        }
    }
}

/// Quantize a row to Q8_0 blocks (ggml layout) — for requantizing small
/// F32 matrices at load time.
pub fn quantize_q8_0(x: &[f32], out: &mut Vec<u8>) {
    assert_eq!(x.len() % 32, 0);
    for b in x.chunks(32) {
        let amax = b.iter().fold(0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d > 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f16::from_f32(d).to_le_bytes());
        out.extend(b.iter().map(|v| ((v * id).round() as i8) as u8));
    }
}
