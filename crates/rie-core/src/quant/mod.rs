//! ggml-compatible quantization formats.
//!
//! Weights stay in their on-disk block layout (no repacking needed for the CPU path),
//! activations are quantized on the fly to 8-bit (`Q8_0` blocks of 32 for the legacy
//! formats, `Q8_K` blocks of 256 for k-quants) so the inner loops are pure int8 dot
//! products — the operation phones accelerate with `SDOT`/`SMMLA`.

pub mod iq;
mod iq_tables;
pub mod reference;

use half::{bf16, f16};

pub const QK: usize = 32;
pub const QK_K: usize = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q2_K,
    Q3_K,
    Q4_K,
    Q5_K,
    Q6_K,
    /// 8-bit float (1 sign, 4 exponent, 3 mantissa bits; "E4M3FN"): FP8 checkpoint tables
    /// that converters keep byte for byte (Qwen4's per-layer embedding table).
    F8_E4M3,
    /// OCP MXFP4: blocks of 32 E2M1 values with one E8M0 (power-of-two) scale (gpt-oss experts).
    MXFP4,
    /// NVFP4: blocks of 64 E2M1 values in four sub-blocks of 16, each with a UE4M3 scale.
    NVFP4,
    IQ1_S,
    IQ1_M,
    IQ2_XXS,
    IQ2_XS,
    IQ2_S,
    IQ3_XXS,
    IQ3_S,
    IQ4_NL,
    IQ4_XS,
    /// Low-bit weights repacked in memory to 4-bit table indices (see [`iq`]); never in files.
    Lut4,
}

impl GgmlType {
    pub fn from_id(id: u32) -> Option<Self> {
        Some(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            10 => Self::Q2_K,
            11 => Self::Q3_K,
            12 => Self::Q4_K,
            13 => Self::Q5_K,
            14 => Self::Q6_K,
            16 => Self::IQ2_XXS,
            17 => Self::IQ2_XS,
            18 => Self::IQ3_XXS,
            19 => Self::IQ1_S,
            20 => Self::IQ4_NL,
            21 => Self::IQ3_S,
            22 => Self::IQ2_S,
            23 => Self::IQ4_XS,
            29 => Self::IQ1_M,
            30 => Self::BF16,
            39 => Self::MXFP4,
            40 => Self::NVFP4,
            43 => Self::F8_E4M3,
            _ => return None,
        })
    }
    pub fn id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q4_0 => 2,
            Self::Q4_1 => 3,
            Self::Q5_0 => 6,
            Self::Q5_1 => 7,
            Self::Q8_0 => 8,
            Self::Q2_K => 10,
            Self::Q3_K => 11,
            Self::Q4_K => 12,
            Self::Q5_K => 13,
            Self::Q6_K => 14,
            Self::IQ2_XXS => 16,
            Self::IQ2_XS => 17,
            Self::IQ3_XXS => 18,
            Self::IQ1_S => 19,
            Self::IQ4_NL => 20,
            Self::IQ3_S => 21,
            Self::IQ2_S => 22,
            Self::IQ4_XS => 23,
            Self::IQ1_M => 29,
            Self::Lut4 => u32::MAX,
            Self::BF16 => 30,
            Self::MXFP4 => 39,
            Self::NVFP4 => 40,
            Self::F8_E4M3 => 43,
        }
    }
    /// Elements per block.
    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::BF16 | Self::F8_E4M3 => 1,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::MXFP4 | Self::IQ4_NL => QK,
            Self::NVFP4 => 64,
            _ => QK_K,
        }
    }
    /// Bytes per block.
    pub fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::BF16 => 2,
            Self::Q4_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q2_K => 84,
            Self::Q3_K => 110,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::IQ2_XXS => 66,
            Self::IQ2_XS => 74,
            Self::IQ3_XXS => 98,
            Self::IQ1_S => 50,
            Self::IQ4_NL => 18,
            Self::IQ3_S => 110,
            Self::IQ2_S => 82,
            Self::IQ4_XS => 136,
            Self::IQ1_M => 56,
            Self::Lut4 => iq::LUT4_BYTES,
            Self::F8_E4M3 => 1,
            Self::MXFP4 => 17,
            Self::NVFP4 => 36,
        }
    }
    pub fn row_bytes(self, n: usize) -> usize {
        n / self.block_size() * self.block_bytes()
    }
    pub fn bits_per_weight(self) -> f32 {
        self.block_bytes() as f32 * 8.0 / self.block_size() as f32
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::BF16 => "BF16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ1_S => "IQ1_S",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_S => "IQ2_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::IQ1_M => "IQ1_M",
            Self::Lut4 => "LUT4",
            Self::F8_E4M3 => "F8_E4M3",
            Self::MXFP4 => "MXFP4",
            Self::NVFP4 => "NVFP4",
        }
    }
    /// Which activation format the fast dot kernel for this weight type consumes.
    pub fn act_format(self) -> ActFormat {
        match self {
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Q8_0 | Self::MXFP4 | Self::NVFP4 | Self::IQ4_NL => ActFormat::Q8_0,
            Self::F32 | Self::F16 | Self::BF16 | Self::F8_E4M3 => ActFormat::F32,
            _ => ActFormat::Q8K,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActFormat {
    F32,
    Q8_0,
    Q8K,
}

#[inline(always)]
pub fn f16_at(b: &[u8], off: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

/// Activation block for the 32-element formats. `s = d * sum(qs)` is precomputed so that
/// formats with a min/offset (`Q4_1`, `Q5_1`) need no extra work per block.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct BlockQ8_0 {
    pub qs: [i8; QK],
    pub d: f32,
    pub s: f32,
}

impl Default for BlockQ8_0 {
    fn default() -> Self {
        BlockQ8_0 { qs: [0; QK], d: 0.0, s: 0.0 }
    }
}

/// Activation block for k-quants.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct BlockQ8K {
    pub qs: [i8; QK_K],
    pub bsums: [i16; QK_K / 16],
    pub d: f32,
}

/// Two tokens' Q8_0 blocks interleaved in groups of 8 values, the layout `SMMLA` reads.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct PairQ8_0 {
    pub qs: [i8; 2 * QK],
    /// scales `[d0, d1, d0, d1]`
    pub d: [f32; 4],
}

/// Two tokens' [`BlockQ8K`] interleaved like [`PairQ8_0`].
#[derive(Clone, Copy, Debug)]
#[repr(C, align(16))]
pub struct PairQ8K {
    pub qs: [i8; 2 * QK_K],
    /// sums of every 16 values, per token
    pub sums: [[i16; 16]; 2],
    pub d: [f32; 4],
}

fn interleave8(a: &[i8], b: &[i8], out: &mut [i8]) {
    for ((o, a), b) in out.chunks_exact_mut(16).zip(a.chunks_exact(8)).zip(b.chunks_exact(8)) {
        o[..8].copy_from_slice(a);
        o[8..].copy_from_slice(b);
    }
}

impl PairQ8_0 {
    pub const ZERO: Self = PairQ8_0 { qs: [0; 2 * QK], d: [0.0; 4] };
    pub fn set(&mut self, a: &BlockQ8_0, b: &BlockQ8_0) {
        interleave8(&a.qs, &b.qs, &mut self.qs);
        self.d = [a.d, b.d, a.d, b.d];
    }
}

impl PairQ8K {
    pub const ZERO: Self = PairQ8K { qs: [0; 2 * QK_K], sums: [[0; 16]; 2], d: [0.0; 4] };
    pub fn set(&mut self, a: &BlockQ8K, b: &BlockQ8K) {
        interleave8(&a.qs, &b.qs, &mut self.qs);
        self.sums = [a.bsums, b.bsums];
        self.d = [a.d, b.d, a.d, b.d];
    }
}

/// Eight tokens' Q8_0 blocks interleaved in groups of 4 values, the layout `VPDPBUSD` and
/// `VPMADDUBSW` read.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub struct OctQ8_0 {
    pub qs: [i8; 8 * QK],
    pub sums: [i32; 8],
    pub d: [f32; 8],
}

/// Eight tokens' [`BlockQ8K`] interleaved like [`OctQ8_0`].
#[derive(Clone, Copy, Debug)]
#[repr(C, align(32))]
pub struct OctQ8K {
    pub qs: [i8; 8 * QK_K],
    /// sums of every 16 values, interleaved in pairs
    pub sums: [i16; 8 * QK_K / 16],
    pub d: [f32; 8],
}

impl OctQ8_0 {
    pub const ZERO: Self = OctQ8_0 { qs: [0; 8 * QK], sums: [0; 8], d: [0.0; 8] };
    /// Put one token's block in lane `t`.
    pub fn set(&mut self, t: usize, a: &BlockQ8_0) {
        for (o, q) in self.qs.chunks_exact_mut(32).zip(a.qs.chunks_exact(4)) {
            o[4 * t..4 * t + 4].copy_from_slice(q);
        }
        self.sums[t] = a.qs.iter().map(|&q| q as i32).sum();
        self.d[t] = a.d;
    }
}

impl OctQ8K {
    pub const ZERO: Self = OctQ8K { qs: [0; 8 * QK_K], sums: [0; 8 * QK_K / 16], d: [0.0; 8] };
    /// Put one token's block in lane `t`.
    pub fn set(&mut self, t: usize, a: &BlockQ8K) {
        for (o, q) in self.qs.chunks_exact_mut(32).zip(a.qs.chunks_exact(4)) {
            o[4 * t..4 * t + 4].copy_from_slice(q);
        }
        for (o, s) in self.sums.chunks_exact_mut(16).zip(a.bsums.chunks_exact(2)) {
            o[2 * t..2 * t + 2].copy_from_slice(s);
        }
        self.d[t] = a.d;
    }
}

impl Default for BlockQ8K {
    fn default() -> Self {
        BlockQ8K { qs: [0; QK_K], bsums: [0; QK_K / 16], d: 0.0 }
    }
}

pub fn quantize_row_q8_0(x: &[f32], out: &mut [BlockQ8_0]) {
    debug_assert_eq!(x.len(), out.len() * QK);
    crate::kernels::quantize_q8_0(x, out)
}

pub fn quantize_row_q8_0_scalar(x: &[f32], out: &mut [BlockQ8_0]) {
    for (xb, ob) in x.chunks_exact(QK).zip(out.iter_mut()) {
        let amax = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut sum = 0i32;
        for (q, &v) in ob.qs.iter_mut().zip(xb) {
            let r = (v * id).round() as i32;
            *q = r.clamp(-127, 127) as i8;
            sum += *q as i32;
        }
        ob.d = d;
        ob.s = d * sum as f32;
    }
}

pub fn quantize_row_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    #[cfg(target_arch = "x86_64")]
    if crate::kernels::CpuFeatures::get().x86_simd() {
        // SAFETY: the CPU features were just checked.
        return unsafe { crate::kernels::avx2::quantize_q8_k(x, out) };
    }
    debug_assert_eq!(x.len(), out.len() * QK_K);
    for (xb, ob) in x.chunks_exact(QK_K).zip(out.iter_mut()) {
        let mut amax = 0.0f32;
        let mut max = 0.0f32;
        for &v in xb {
            if v.abs() > amax {
                amax = v.abs();
                max = v;
            }
        }
        if amax == 0.0 {
            ob.d = 0.0;
            ob.qs = [0; QK_K];
            ob.bsums = [0; QK_K / 16];
            continue;
        }
        let iscale = -127.0 / max;
        for (q, &v) in ob.qs.iter_mut().zip(xb) {
            let r = (iscale * v).round() as i32;
            *q = r.clamp(-127, 127) as i8;
        }
        for (j, s) in ob.bsums.iter_mut().enumerate() {
            *s = ob.qs[j * 16..j * 16 + 16].iter().map(|&q| q as i16).sum();
        }
        ob.d = 1.0 / iscale;
    }
}

/// E2M1 values, doubled (ggml `kvalues_fp4`); the block scales below carry the factor ½.
pub const KVALUES_FP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// Half the value of an E8M0 scale byte, `2^(e - 128)` (ggml `GGML_E8M0_TO_FP32_HALF`).
#[inline]
pub fn e8m0_half(e: u8) -> f32 {
    let bits = if e < 2 { 0x0020_0000u32 << e } else { ((e - 1) as u32) << 23 };
    f32::from_bits(bits)
}

/// Half the value of an unsigned E4M3 scale byte (ggml `ggml_ue4m3_to_fp32`).
#[inline]
pub fn ue4m3_half(x: u8) -> f32 {
    if x == 0 || x == 0x7F {
        return 0.0;
    }
    let exp = ((x >> 3) & 0xF) as i32;
    let man = (x & 7) as f32;
    let raw = if exp == 0 { man * 2f32.powi(-9) } else { (1.0 + man / 8.0) * 2f32.powi(exp - 7) };
    raw * 0.5
}

/// Value of one E4M3FN byte (no infinities; `0x7F`/`0xFF` are NaN).
pub fn fp8_e4m3_to_f32(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0f32 } else { 1.0 };
    let exp = ((b >> 3) & 0xF) as i32;
    let man = (b & 7) as f32;
    if exp == 0xF && b & 7 == 7 {
        return f32::NAN;
    }
    if exp == 0 {
        sign * man / 8.0 * 2f32.powi(-6)
    } else {
        sign * (1.0 + man / 8.0) * 2f32.powi(exp - 7)
    }
}

/// All 256 E4M3FN values.
pub fn fp8_e4m3_table() -> &'static [f32; 256] {
    static T: std::sync::OnceLock<[f32; 256]> = std::sync::OnceLock::new();
    T.get_or_init(|| std::array::from_fn(|i| fp8_e4m3_to_f32(i as u8)))
}

/// Dequantize `n` contiguous elements (a whole number of blocks) of `ty` from `src` into `dst`.
pub fn dequantize_row(ty: GgmlType, src: &[u8], dst: &mut [f32]) {
    let n = dst.len();
    debug_assert!(src.len() >= ty.row_bytes(n));
    match ty {
        GgmlType::F32 => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(4)) {
                *d = f32::from_le_bytes(c.try_into().unwrap());
            }
        }
        GgmlType::F16 => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = f16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
            }
        }
        GgmlType::BF16 => {
            for (d, c) in dst.iter_mut().zip(src.chunks_exact(2)) {
                *d = bf16::from_bits(u16::from_le_bytes([c[0], c[1]])).to_f32();
            }
        }
        GgmlType::F8_E4M3 => {
            let lut = fp8_e4m3_table();
            for (d, &b) in dst.iter_mut().zip(src) {
                *d = lut[b as usize];
            }
        }
        #[cfg(target_arch = "aarch64")]
        GgmlType::Q8_0 if n % QK == 0 => {
            // NEON: 32 int8 -> f32 per block (the scalar reference below costs ~8x more; training expands every weight each step)
            use std::arch::aarch64::*;
            // every load below stays inside src (checked here, also in release builds); loads are unaligned-safe
            assert!(src.len() >= n / QK * 34, "Q8_0 row shorter than {n} values");
            // SAFETY: src holds n/32 whole 34-byte blocks (asserted above).
            unsafe {
                let op = dst.as_mut_ptr();
                for b in 0..n / QK {
                    let blk = src.as_ptr().add(b * 34);
                    let d = f16::from_bits(u16::from_le_bytes([*blk, *blk.add(1)])).to_f32();
                    let q = blk.add(2) as *const i8;
                    let (q0, q1) = (vld1q_s8(q), vld1q_s8(q.add(16)));
                    let vd = vdupq_n_f32(d);
                    let o = op.add(b * QK);
                    for (k, h) in
                        [vmovl_s8(vget_low_s8(q0)), vmovl_s8(vget_high_s8(q0)), vmovl_s8(vget_low_s8(q1)), vmovl_s8(vget_high_s8(q1))]
                            .into_iter()
                            .enumerate()
                    {
                        vst1q_f32(o.add(k * 8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h))), vd));
                        vst1q_f32(o.add(k * 8 + 4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(h))), vd));
                    }
                }
            }
        }
        _ => {
            let bs = ty.block_size();
            let bb = ty.block_bytes();
            for (i, out) in dst.chunks_exact_mut(bs).enumerate() {
                let b = &src[i * bb..(i + 1) * bb];
                reference::dequantize_block(ty, b, out);
            }
        }
    }
}

/// Dequantize the int8 activation blocks (used by tests).
pub fn dequantize_q8_0(blocks: &[BlockQ8_0]) -> Vec<f32> {
    blocks.iter().flat_map(|b| b.qs.iter().map(move |&q| q as f32 * b.d)).collect()
}
pub fn dequantize_q8_k(blocks: &[BlockQ8K]) -> Vec<f32> {
    blocks.iter().flat_map(|b| b.qs.iter().map(move |&q| q as f32 * b.d)).collect()
}

/// Simple quantizers producing valid blocks. They are not tuned for minimal error
/// (use llama.cpp's `llama-quantize` to produce production model files); they exist
/// for tests, the GPU repacker and for converting unsupported tensor types.
pub mod quantize {
    use super::*;

    pub fn q8_0(x: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(x.len() / QK * 34);
        for xb in x.chunks_exact(QK) {
            let amax = xb.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let d = amax / 127.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
            for &v in xb {
                out.push(((v * id).round() as i32).clamp(-127, 127) as i8 as u8);
            }
        }
        out
    }

    pub fn q4_0(x: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(x.len() / QK * 18);
        for xb in x.chunks_exact(QK) {
            let mut max = 0.0f32;
            for &v in xb {
                if v.abs() > max.abs() {
                    max = v;
                }
            }
            let d = max / -8.0;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            out.extend_from_slice(&f16::from_f32(d).to_bits().to_le_bytes());
            for j in 0..QK / 2 {
                let q0 = ((xb[j] * id + 8.5) as i32).clamp(0, 15) as u8;
                let q1 = ((xb[j + 16] * id + 8.5) as i32).clamp(0, 15) as u8;
                out.push(q0 | (q1 << 4));
            }
        }
        out
    }

    pub fn f16(x: &[f32]) -> Vec<u8> {
        x.iter().flat_map(|&v| half::f16::from_f32(v).to_bits().to_le_bytes()).collect()
    }

    pub fn f32(x: &[f32]) -> Vec<u8> {
        x.iter().flat_map(|v| v.to_le_bytes()).collect()
    }
}
