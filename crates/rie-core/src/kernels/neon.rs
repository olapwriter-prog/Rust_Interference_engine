//! AArch64 NEON kernels.
//!
//! `SDOT`/`SMMLA` are emitted with inline assembly because their Rust intrinsics are still
//! unstable; each kernel is monomorphised twice — once with `SDOT` (dotprod) and once with a
//! `SMULL`/`SADALP` fallback for Armv8.0 cores such as Cortex-A53/A73 — and chosen at runtime.

#![allow(clippy::missing_safety_doc)]

use super::CpuFeatures;
use crate::quant::{iq, reference::unpack_k4_scales, BlockQ8K, BlockQ8_0, GgmlType, PairQ8K, PairQ8_0, QK};
use std::arch::aarch64::*;
use std::arch::asm;

/// Hardware half → single conversion (FCVT is base Armv8 FP, no FEAT_FP16 needed).
#[inline(always)]
pub fn fp16_to_f32(bits: u16) -> f32 {
    let r: f32;
    unsafe {
        asm!(
            "fmov {t:s}, {b:w}",
            "fcvt {r:s}, {t:h}",
            b = in(reg) bits as u32,
            t = out(vreg) _,
            r = out(vreg) r,
            options(pure, nomem, nostack)
        );
    }
    r
}

#[inline(always)]
unsafe fn ld_f16(p: *const u8) -> f32 {
    fp16_to_f32(u16::from_le_bytes([*p, *p.add(1)]))
}

/// How far ahead the one-token kernels fetch weights: they stream the whole model from memory.
/// Apple's cores are faster without (Q4_K on an M4: 62 against 50 billion weights/s).
const AHEAD: usize = 2048;

/// Fetch the `n` bytes that lie [`AHEAD`] of `p`.
#[inline(always)]
unsafe fn prefetch(p: *const u8, n: usize) {
    if cfg!(target_vendor = "apple") {
        return;
    }
    for l in 0..n.div_ceil(64) {
        // a hint: addresses past the end are fine
        let q = p.wrapping_add(AHEAD + 64 * l);
        core::arch::asm!("prfm pldl1keep, [{q}]", q = in(reg) q, options(nostack, preserves_flags, readonly));
    }
}

pub(crate) trait I8Dot {
    unsafe fn dot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t;
}

pub(crate) struct Sdot;
pub(crate) struct Mull;

impl I8Dot for Sdot {
    #[inline(always)]
    unsafe fn dot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut r = acc;
        asm!("sdot {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) r, in(vreg) a, in(vreg) b,
             options(pure, nomem, nostack));
        r
    }
}

impl I8Dot for Mull {
    #[inline(always)]
    unsafe fn dot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let p0 = vmull_s8(vget_low_s8(a), vget_low_s8(b));
        let p1 = vmull_high_s8(a, b);
        vaddq_s32(acc, vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)))
    }
}

#[inline(always)]
unsafe fn smmla(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    let mut r = acc;
    asm!("smmla {0:v}.4s, {1:v}.16b, {2:v}.16b", inout(vreg) r, in(vreg) a, in(vreg) b,
         options(pure, nomem, nostack));
    r
}

macro_rules! dispatch {
    ($f:expr, $name:ident, $($arg:expr),*) => {{
        if $f.dotprod { paste_dotprod::$name($($arg),*) } else { paste_neon::$name($($arg),*) }
    }};
}

macro_rules! gen_variants {
    ($($name:ident ( $($a:ident : $t:ty),* ) -> $r:ty ;)*) => {
        mod paste_dotprod {
            use super::*;
            $(
                #[target_feature(enable = "neon,dotprod")]
                pub unsafe fn $name($($a: $t),*) -> $r { super::generic::$name::<Sdot>($($a),*) }
            )*
        }
        mod paste_neon {
            use super::*;
            $(
                #[target_feature(enable = "neon")]
                pub unsafe fn $name($($a: $t),*) -> $r { super::generic::$name::<Mull>($($a),*) }
            )*
        }
        $(
            #[inline]
            pub unsafe fn $name(f: &CpuFeatures, $($a: $t),*) -> $r { dispatch!(f, $name, $($a),*) }
        )*
    };
}

gen_variants! {
    dot_q8_0(w: &[u8], a: &[BlockQ8_0]) -> f32;
    dot_q4_0(w: &[u8], a: &[BlockQ8_0]) -> f32;
    dot_q4_1(w: &[u8], a: &[BlockQ8_0]) -> f32;
    dot_q5_0(w: &[u8], a: &[BlockQ8_0]) -> f32;
    dot_q5_1(w: &[u8], a: &[BlockQ8_0]) -> f32;
    dot_iq4_nl(w: &[u8], a: &[BlockQ8_0]) -> f32;
    dot_q4_k(w: &[u8], a: &[BlockQ8K]) -> f32;
    dot_q5_k(w: &[u8], a: &[BlockQ8K]) -> f32;
    dot_q6_k(w: &[u8], a: &[BlockQ8K]) -> f32;
}

mod generic {
    use super::*;

    #[inline(always)]
    unsafe fn hsum(v: int32x4_t) -> i32 {
        vaddvq_s32(v)
    }

    #[inline(always)]
    pub unsafe fn dot_q8_0<D: I8Dot>(w: &[u8], a: &[BlockQ8_0]) -> f32 {
        let nb = a.len();
        debug_assert!(w.len() >= nb * 34);
        let wp = w.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 1 < nb {
            let b0 = wp.add(i * 34);
            let b1 = wp.add((i + 1) * 34);
            let a0 = &a[i];
            let a1 = &a[i + 1];
            let p0 = D::dot(
                D::dot(vdupq_n_s32(0), vld1q_s8(b0.add(2) as *const i8), vld1q_s8(a0.qs.as_ptr())),
                vld1q_s8(b0.add(18) as *const i8),
                vld1q_s8(a0.qs.as_ptr().add(16)),
            );
            let p1 = D::dot(
                D::dot(vdupq_n_s32(0), vld1q_s8(b1.add(2) as *const i8), vld1q_s8(a1.qs.as_ptr())),
                vld1q_s8(b1.add(18) as *const i8),
                vld1q_s8(a1.qs.as_ptr().add(16)),
            );
            acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), ld_f16(b0) * a0.d);
            acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(p1), ld_f16(b1) * a1.d);
            i += 2;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        if i < nb {
            let b0 = wp.add(i * 34);
            let a0 = &a[i];
            let p0 = D::dot(
                D::dot(vdupq_n_s32(0), vld1q_s8(b0.add(2) as *const i8), vld1q_s8(a0.qs.as_ptr())),
                vld1q_s8(b0.add(18) as *const i8),
                vld1q_s8(a0.qs.as_ptr().add(16)),
            );
            sum += hsum(p0) as f32 * ld_f16(b0) * a0.d;
        }
        sum
    }

    #[inline(always)]
    pub(super) unsafe fn q4_unpack(p: *const u8, offset8: bool) -> (int8x16_t, int8x16_t) {
        let v = vld1q_u8(p);
        let lo = vreinterpretq_s8_u8(vandq_u8(v, vdupq_n_u8(0x0F)));
        let hi = vreinterpretq_s8_u8(vshrq_n_u8(v, 4));
        if offset8 {
            (vsubq_s8(lo, vdupq_n_s8(8)), vsubq_s8(hi, vdupq_n_s8(8)))
        } else {
            (lo, hi)
        }
    }

    #[inline(always)]
    pub unsafe fn dot_q4_0<D: I8Dot>(w: &[u8], a: &[BlockQ8_0]) -> f32 {
        let nb = a.len();
        debug_assert!(w.len() >= nb * 18);
        let wp = w.as_ptr();
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 1 < nb {
            let b0 = wp.add(i * 18);
            let b1 = wp.add((i + 1) * 18);
            let (l0, h0) = q4_unpack(b0.add(2), true);
            let (l1, h1) = q4_unpack(b1.add(2), true);
            let a0 = &a[i];
            let a1 = &a[i + 1];
            let p0 = D::dot(D::dot(vdupq_n_s32(0), l0, vld1q_s8(a0.qs.as_ptr())), h0, vld1q_s8(a0.qs.as_ptr().add(16)));
            let p1 = D::dot(D::dot(vdupq_n_s32(0), l1, vld1q_s8(a1.qs.as_ptr())), h1, vld1q_s8(a1.qs.as_ptr().add(16)));
            acc0 = vmlaq_n_f32(acc0, vcvtq_f32_s32(p0), ld_f16(b0) * a0.d);
            acc1 = vmlaq_n_f32(acc1, vcvtq_f32_s32(p1), ld_f16(b1) * a1.d);
            i += 2;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        if i < nb {
            let b0 = wp.add(i * 18);
            let (l0, h0) = q4_unpack(b0.add(2), true);
            let a0 = &a[i];
            let p0 = D::dot(D::dot(vdupq_n_s32(0), l0, vld1q_s8(a0.qs.as_ptr())), h0, vld1q_s8(a0.qs.as_ptr().add(16)));
            sum += hsum(p0) as f32 * ld_f16(b0) * a0.d;
        }
        sum
    }

    #[inline(always)]
    pub unsafe fn dot_q4_1<D: I8Dot>(w: &[u8], a: &[BlockQ8_0]) -> f32 {
        let wp = w.as_ptr();
        let mut acc = vdupq_n_f32(0.0);
        let mut summ = 0.0f32;
        for (i, ab) in a.iter().enumerate() {
            let b = wp.add(i * 20);
            let (l, h) = q4_unpack(b.add(4), false);
            let p = D::dot(D::dot(vdupq_n_s32(0), l, vld1q_s8(ab.qs.as_ptr())), h, vld1q_s8(ab.qs.as_ptr().add(16)));
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), ld_f16(b) * ab.d);
            summ += ld_f16(b.add(2)) * ab.s;
        }
        vaddvq_f32(acc) + summ
    }

    /// Expand the 32 high bits of a Q5 block into two byte vectors holding 0x10 or 0.
    #[inline(always)]
    unsafe fn q5_high(qh: u32) -> (uint8x16_t, uint8x16_t) {
        const MASK: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
        let m = vld1q_u8(MASK.as_ptr());
        let lo = vcombine_u8(vdup_n_u8(qh as u8), vdup_n_u8((qh >> 8) as u8));
        let hi = vcombine_u8(vdup_n_u8((qh >> 16) as u8), vdup_n_u8((qh >> 24) as u8));
        let ten = vdupq_n_u8(0x10);
        (vandq_u8(vtstq_u8(lo, m), ten), vandq_u8(vtstq_u8(hi, m), ten))
    }

    #[inline(always)]
    pub(super) unsafe fn iq4_unpack(p: *const u8) -> (int8x16_t, int8x16_t) {
        let lut = vld1q_s8(iq::IQ4_VALUES.as_ptr());
        let v = vld1q_u8(p);
        (vqtbl1q_s8(lut, vandq_u8(v, vdupq_n_u8(15))), vqtbl1q_s8(lut, vshrq_n_u8(v, 4)))
    }

    #[inline(always)]
    pub unsafe fn dot_iq4_nl<D: I8Dot>(w: &[u8], a: &[BlockQ8_0]) -> f32 {
        let wp = w.as_ptr();
        let mut acc = vdupq_n_f32(0.0);
        for (i, ab) in a.iter().enumerate() {
            let b = wp.add(i * 18);
            let (l, h) = iq4_unpack(b.add(2));
            let p = D::dot(D::dot(vdupq_n_s32(0), l, vld1q_s8(ab.qs.as_ptr())), h, vld1q_s8(ab.qs.as_ptr().add(16)));
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), ld_f16(b) * ab.d);
        }
        vaddvq_f32(acc)
    }

    #[inline(always)]
    pub(super) unsafe fn q5_0_unpack(b: *const u8) -> (int8x16_t, int8x16_t) {
        let qh = u32::from_le_bytes([*b.add(2), *b.add(3), *b.add(4), *b.add(5)]);
        let (h0, h1) = q5_high(qh);
        let v = vld1q_u8(b.add(6));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v, vdupq_n_u8(0xF)), h0)), vdupq_n_s8(16));
        let hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v, 4), h1)), vdupq_n_s8(16));
        (lo, hi)
    }

    /// 64 values of a Q5_K block (`j` = 0..4).
    #[inline(always)]
    pub(super) unsafe fn q5_k_unpack(b: *const u8, j: usize) -> [int8x16_t; 4] {
        let m4 = vdupq_n_u8(0xF);
        let shift = vdupq_n_s8(-2 * j as i8);
        let qh0 = vshlq_u8(vld1q_u8(b.add(16)), shift);
        let qh1 = vshlq_u8(vld1q_u8(b.add(32)), shift);
        let q0 = vld1q_u8(b.add(48 + 32 * j));
        let q1 = vld1q_u8(b.add(64 + 32 * j));
        let bit0 = |h: uint8x16_t| vshlq_n_u8(vandq_u8(h, vdupq_n_u8(1)), 4);
        let bit1 = |h: uint8x16_t| vshlq_n_u8(vandq_u8(h, vdupq_n_u8(2)), 3);
        [
            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, m4), bit0(qh0))),
            vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, m4), bit0(qh1))),
            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4), bit1(qh0))),
            vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4), bit1(qh1))),
        ]
    }

    /// 128 values of a Q6_K block (`n` = 0..2).
    #[inline(always)]
    pub(super) unsafe fn q6_k_unpack(b: *const u8, n: usize) -> [int8x16_t; 8] {
        let m4 = vdupq_n_u8(0xF);
        let m3 = vdupq_n_u8(3);
        let ql = b.add(64 * n);
        let qh0 = vld1q_u8(b.add(128 + 32 * n));
        let qh1 = vld1q_u8(b.add(144 + 32 * n));
        let q = [vld1q_u8(ql), vld1q_u8(ql.add(16)), vld1q_u8(ql.add(32)), vld1q_u8(ql.add(48))];
        let mk = |lo: uint8x16_t, hi: uint8x16_t| vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, vshlq_n_u8(hi, 4))), vdupq_n_s8(32));
        [
            mk(vandq_u8(q[0], m4), vandq_u8(qh0, m3)),
            mk(vandq_u8(q[1], m4), vandq_u8(qh1, m3)),
            mk(vandq_u8(q[2], m4), vandq_u8(vshrq_n_u8(qh0, 2), m3)),
            mk(vandq_u8(q[3], m4), vandq_u8(vshrq_n_u8(qh1, 2), m3)),
            mk(vshrq_n_u8(q[0], 4), vandq_u8(vshrq_n_u8(qh0, 4), m3)),
            mk(vshrq_n_u8(q[1], 4), vandq_u8(vshrq_n_u8(qh1, 4), m3)),
            mk(vshrq_n_u8(q[2], 4), vshrq_n_u8(qh0, 6)),
            mk(vshrq_n_u8(q[3], 4), vshrq_n_u8(qh1, 6)),
        ]
    }

    #[inline(always)]
    pub unsafe fn dot_q5_0<D: I8Dot>(w: &[u8], a: &[BlockQ8_0]) -> f32 {
        let wp = w.as_ptr();
        let mut acc = vdupq_n_f32(0.0);
        for (i, ab) in a.iter().enumerate() {
            let b = wp.add(i * 22);
            let qh = u32::from_le_bytes([*b.add(2), *b.add(3), *b.add(4), *b.add(5)]);
            let (h0, h1) = q5_high(qh);
            let v = vld1q_u8(b.add(6));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v, vdupq_n_u8(0xF)), h0)), vdupq_n_s8(16));
            let hi = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v, 4), h1)), vdupq_n_s8(16));
            let p = D::dot(D::dot(vdupq_n_s32(0), lo, vld1q_s8(ab.qs.as_ptr())), hi, vld1q_s8(ab.qs.as_ptr().add(16)));
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), ld_f16(b) * ab.d);
        }
        vaddvq_f32(acc)
    }

    #[inline(always)]
    pub unsafe fn dot_q5_1<D: I8Dot>(w: &[u8], a: &[BlockQ8_0]) -> f32 {
        let wp = w.as_ptr();
        let mut acc = vdupq_n_f32(0.0);
        let mut summ = 0.0f32;
        for (i, ab) in a.iter().enumerate() {
            let b = wp.add(i * 24);
            let qh = u32::from_le_bytes([*b.add(4), *b.add(5), *b.add(6), *b.add(7)]);
            let (h0, h1) = q5_high(qh);
            let v = vld1q_u8(b.add(8));
            let lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(v, vdupq_n_u8(0xF)), h0));
            let hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(v, 4), h1));
            let p = D::dot(D::dot(vdupq_n_s32(0), lo, vld1q_s8(ab.qs.as_ptr())), hi, vld1q_s8(ab.qs.as_ptr().add(16)));
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), ld_f16(b) * ab.d);
            summ += ld_f16(b.add(2)) * ab.s;
        }
        vaddvq_f32(acc) + summ
    }

    #[inline(always)]
    unsafe fn mins_dot(bsums: &[i16; 16], mn: &[u8; 8]) -> i32 {
        // pairwise-add the 16 bsums into 8 sub-block sums and dot with the mins
        let b0 = vld1q_s16(bsums.as_ptr());
        let b1 = vld1q_s16(bsums.as_ptr().add(8));
        let s = vpaddq_s16(b0, b1);
        let m = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mn.as_ptr())));
        let p = vaddq_s32(vmull_s16(vget_low_s16(s), vget_low_s16(m)), vmull_high_s16(s, m));
        vaddvq_s32(p)
    }

    #[inline(always)]
    pub unsafe fn dot_q4_k<D: I8Dot>(w: &[u8], a: &[BlockQ8K]) -> f32 {
        let wp = w.as_ptr();
        let m4 = vdupq_n_u8(0xF);
        let mut sum = 0.0f32;
        for (i, ab) in a.iter().enumerate() {
            let b = wp.add(i * 144);
            super::prefetch(b, 144);
            let d = ld_f16(b) * ab.d;
            let dmin = ld_f16(b.add(2)) * ab.d;
            let (sc, mn) = unpack_k4_scales(std::slice::from_raw_parts(b.add(4), 12));
            let summ = mins_dot(&ab.bsums, &mn);
            let q = b.add(16);
            let aq = ab.qs.as_ptr();
            let mut sumi = 0i32;
            for j in 0..4 {
                let q0 = vld1q_u8(q.add(32 * j));
                let q1 = vld1q_u8(q.add(32 * j + 16));
                let a0 = vld1q_s8(aq.add(64 * j));
                let a1 = vld1q_s8(aq.add(64 * j + 16));
                let a2 = vld1q_s8(aq.add(64 * j + 32));
                let a3 = vld1q_s8(aq.add(64 * j + 48));
                let p1 =
                    D::dot(D::dot(vdupq_n_s32(0), vreinterpretq_s8_u8(vandq_u8(q0, m4)), a0), vreinterpretq_s8_u8(vandq_u8(q1, m4)), a1);
                let p2 =
                    D::dot(D::dot(vdupq_n_s32(0), vreinterpretq_s8_u8(vshrq_n_u8(q0, 4)), a2), vreinterpretq_s8_u8(vshrq_n_u8(q1, 4)), a3);
                sumi += hsum(p1) * sc[2 * j] as i32 + hsum(p2) * sc[2 * j + 1] as i32;
            }
            sum += d * sumi as f32 - dmin * summ as f32;
        }
        sum
    }

    #[inline(always)]
    pub unsafe fn dot_q5_k<D: I8Dot>(w: &[u8], a: &[BlockQ8K]) -> f32 {
        let wp = w.as_ptr();
        let m4 = vdupq_n_u8(0xF);
        let mone = vdupq_n_u8(1);
        let mtwo = vdupq_n_u8(2);
        let mut sum = 0.0f32;
        for (i, ab) in a.iter().enumerate() {
            let b = wp.add(i * 176);
            super::prefetch(b, 176);
            let d = ld_f16(b) * ab.d;
            let dmin = ld_f16(b.add(2)) * ab.d;
            let (sc, mn) = unpack_k4_scales(std::slice::from_raw_parts(b.add(4), 12));
            let summ = mins_dot(&ab.bsums, &mn);
            let mut qh0 = vld1q_u8(b.add(16));
            let mut qh1 = vld1q_u8(b.add(32));
            let ql = b.add(48);
            let aq = ab.qs.as_ptr();
            let mut sumi = 0i32;
            for j in 0..4 {
                let h0 = vshlq_n_u8(vandq_u8(mone, qh0), 4);
                let h1 = vshlq_n_u8(vandq_u8(mone, qh1), 4);
                let h2 = vshlq_n_u8(vandq_u8(mtwo, qh0), 3);
                let h3 = vshlq_n_u8(vandq_u8(mtwo, qh1), 3);
                qh0 = vshrq_n_u8(qh0, 2);
                qh1 = vshrq_n_u8(qh1, 2);
                let q0 = vld1q_u8(ql.add(32 * j));
                let q1 = vld1q_u8(ql.add(32 * j + 16));
                let v0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q0, m4), h0));
                let v1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(q1, m4), h1));
                let v2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q0, 4), h2));
                let v3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(q1, 4), h3));
                let p1 = D::dot(D::dot(vdupq_n_s32(0), v0, vld1q_s8(aq.add(64 * j))), v1, vld1q_s8(aq.add(64 * j + 16)));
                let p2 = D::dot(D::dot(vdupq_n_s32(0), v2, vld1q_s8(aq.add(64 * j + 32))), v3, vld1q_s8(aq.add(64 * j + 48)));
                sumi += hsum(p1) * sc[2 * j] as i32 + hsum(p2) * sc[2 * j + 1] as i32;
            }
            sum += d * sumi as f32 - dmin * summ as f32;
        }
        sum
    }

    #[inline(always)]
    pub unsafe fn dot_q6_k<D: I8Dot>(w: &[u8], a: &[BlockQ8K]) -> f32 {
        let wp = w.as_ptr();
        let m4 = vdupq_n_u8(0xF);
        let m3 = vdupq_n_u8(3);
        let s32 = vdupq_n_s8(32);
        let mut sum = 0.0f32;
        for (i, ab) in a.iter().enumerate() {
            let b = wp.add(i * 210);
            super::prefetch(b, 210);
            let d = ld_f16(b.add(208)) * ab.d;
            let sc = b.add(192) as *const i8;
            let mut sumi = 0i32;
            for n in 0..2 {
                let ql = b.add(64 * n);
                let qh = b.add(128 + 32 * n);
                let aq = ab.qs.as_ptr().add(128 * n);
                let sc = sc.add(8 * n);
                let qh0 = vld1q_u8(qh);
                let qh1 = vld1q_u8(qh.add(16));
                let ql0 = vld1q_u8(ql);
                let ql1 = vld1q_u8(ql.add(16));
                let ql2 = vld1q_u8(ql.add(32));
                let ql3 = vld1q_u8(ql.add(48));
                let mk = |lo: uint8x16_t, hi: uint8x16_t| vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, vshlq_n_u8(hi, 4))), s32);
                let v = [
                    mk(vandq_u8(ql0, m4), vandq_u8(qh0, m3)),
                    mk(vandq_u8(ql1, m4), vandq_u8(qh1, m3)),
                    mk(vandq_u8(ql2, m4), vandq_u8(vshrq_n_u8(qh0, 2), m3)),
                    mk(vandq_u8(ql3, m4), vandq_u8(vshrq_n_u8(qh1, 2), m3)),
                    mk(vshrq_n_u8(ql0, 4), vandq_u8(vshrq_n_u8(qh0, 4), m3)),
                    mk(vshrq_n_u8(ql1, 4), vandq_u8(vshrq_n_u8(qh1, 4), m3)),
                    mk(vshrq_n_u8(ql2, 4), vshrq_n_u8(qh0, 6)),
                    mk(vshrq_n_u8(ql3, 4), vshrq_n_u8(qh1, 6)),
                ];
                for (k, vk) in v.iter().enumerate() {
                    let p = D::dot(vdupq_n_s32(0), *vk, vld1q_s8(aq.add(16 * k)));
                    sumi += hsum(p) * (*sc.add(k)) as i32;
                }
            }
            sum += d * sumi as f32;
        }
        sum
    }
}

// ---------------------------------------------------------------------------------------
// i8mm tiles (prompt processing): two weight rows × up to eight tokens. Activations come
// already interleaved in pairs, and each weight block is unpacked once for all tokens.
// ---------------------------------------------------------------------------------------

#[inline(always)]
unsafe fn zip_lo(a: int8x16_t, b: int8x16_t) -> int8x16_t {
    vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)))
}
#[inline(always)]
unsafe fn zip_hi(a: int8x16_t, b: int8x16_t) -> int8x16_t {
    vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8(a), vreinterpretq_s64_s8(b)))
}

/// `(BYTES, unpack)` of a 32-value block whose scale is an f16 at offset 0.
trait Block32 {
    const BYTES: usize;
    unsafe fn unpack(p: *const u8) -> (int8x16_t, int8x16_t);
}
struct B8;
struct B4Nl;
struct B4;
struct B5;
impl Block32 for B8 {
    const BYTES: usize = 34;
    #[inline(always)]
    unsafe fn unpack(p: *const u8) -> (int8x16_t, int8x16_t) {
        (vld1q_s8(p.add(2) as *const i8), vld1q_s8(p.add(18) as *const i8))
    }
}
impl Block32 for B4 {
    const BYTES: usize = 18;
    #[inline(always)]
    unsafe fn unpack(p: *const u8) -> (int8x16_t, int8x16_t) {
        generic::q4_unpack(p.add(2), true)
    }
}
impl Block32 for B4Nl {
    const BYTES: usize = 18;
    #[inline(always)]
    unsafe fn unpack(p: *const u8) -> (int8x16_t, int8x16_t) {
        generic::iq4_unpack(p.add(2))
    }
}
impl Block32 for B5 {
    const BYTES: usize = 22;
    #[inline(always)]
    unsafe fn unpack(p: *const u8) -> (int8x16_t, int8x16_t) {
        generic::q5_0_unpack(p)
    }
}

/// Two weight rows × `P` token pairs of 32-value blocks.
#[inline(always)]
unsafe fn tile32<B: Block32, const P: usize>(w: [&[u8]; 2], a: [&[PairQ8_0]; P]) -> [[f32; 4]; P] {
    let nb = a[0].len();
    debug_assert!(w[0].len() >= nb * B::BYTES && w[1].len() >= nb * B::BYTES);
    let mut acc = [vdupq_n_f32(0.0); P];
    for i in 0..nb {
        let p0 = w[0].as_ptr().add(i * B::BYTES);
        let p1 = w[1].as_ptr().add(i * B::BYTES);
        let (l0, h0) = B::unpack(p0);
        let (l1, h1) = B::unpack(p1);
        let x = [zip_lo(l0, l1), zip_hi(l0, l1), zip_lo(h0, h1), zip_hi(h0, h1)];
        let dw = vcombine_f32(vdup_n_f32(ld_f16(p0)), vdup_n_f32(ld_f16(p1)));
        for t in 0..P {
            let ab = a[t].get_unchecked(i);
            let q = ab.qs.as_ptr();
            let mut s = smmla(vdupq_n_s32(0), x[0], vld1q_s8(q));
            s = smmla(s, x[1], vld1q_s8(q.add(16)));
            s = smmla(s, x[2], vld1q_s8(q.add(32)));
            s = smmla(s, x[3], vld1q_s8(q.add(48)));
            acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(s), vmulq_f32(dw, vld1q_f32(ab.d.as_ptr())));
        }
    }
    let mut out = [[0.0f32; 4]; P];
    for t in 0..P {
        vst1q_f32(out[t].as_mut_ptr(), acc[t]);
    }
    out
}

/// A decoded 256-value block: 16 vectors with a scale and (some formats) a min per vector.
pub(crate) struct Decoded {
    v: [int8x16_t; 16],
    sc: [i32; 16],
    mn: Option<[i16; 16]>,
    d: f32,
    dmin: f32,
}

pub(crate) trait BlockK {
    const BYTES: usize;
    unsafe fn decode(b: *const u8) -> Decoded;
}
pub(crate) struct K2;
pub(crate) struct K3;
struct K4;
struct K5;
struct K6;
pub(crate) struct Lut4;
pub(crate) struct Iq4Xs;
/// Codebook formats, by ggml type id.
pub(crate) struct Iq<const ID: u32>;

/// Header shared by Q4_K and Q5_K: two scales and eight 6-bit (scale, min) pairs.
#[inline(always)]
unsafe fn k45_header(b: *const u8) -> ([i32; 16], [i16; 16], f32, f32) {
    let (sc, mn) = unpack_k4_scales(std::slice::from_raw_parts(b.add(4), 12));
    (std::array::from_fn(|k| sc[k / 2] as i32), std::array::from_fn(|k| mn[k / 2] as i16), ld_f16(b), ld_f16(b.add(2)))
}

impl BlockK for K4 {
    const BYTES: usize = 144;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let (sc, mn, d, dmin) = k45_header(b);
        let mut v = [vdupq_n_s8(0); 16];
        for j in 0..4 {
            let (l0, h0) = generic::q4_unpack(b.add(16 + 32 * j), false);
            let (l1, h1) = generic::q4_unpack(b.add(32 + 32 * j), false);
            v[4 * j] = l0;
            v[4 * j + 1] = l1;
            v[4 * j + 2] = h0;
            v[4 * j + 3] = h1;
        }
        Decoded { v, sc, mn: Some(mn), d, dmin }
    }
}
impl BlockK for K5 {
    const BYTES: usize = 176;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let (sc, mn, d, dmin) = k45_header(b);
        let mut v = [vdupq_n_s8(0); 16];
        for j in 0..4 {
            let q = generic::q5_k_unpack(b, j);
            v[4 * j..4 * j + 4].copy_from_slice(&q);
        }
        Decoded { v, sc, mn: Some(mn), d, dmin }
    }
}
impl BlockK for K6 {
    const BYTES: usize = 210;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let mut v = [vdupq_n_s8(0); 16];
        for n in 0..2 {
            v[8 * n..8 * n + 8].copy_from_slice(&generic::q6_k_unpack(b, n));
        }
        let sp = b.add(192) as *const i8;
        Decoded { v, sc: std::array::from_fn(|k| *sp.add(k) as i32), mn: None, d: ld_f16(b.add(208)), dmin: 0.0 }
    }
}

impl BlockK for K2 {
    const BYTES: usize = 84;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let m3 = vdupq_n_u8(3);
        let mut v = [vdupq_n_s8(0); 16];
        for n in 0..2 {
            for h in 0..2 {
                let q = vld1q_u8(b.add(16 + 32 * n + 16 * h));
                v[8 * n + h] = vreinterpretq_s8_u8(vandq_u8(q, m3));
                v[8 * n + 2 + h] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q, 2), m3));
                v[8 * n + 4 + h] = vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(q, 4), m3));
                v[8 * n + 6 + h] = vreinterpretq_s8_u8(vshrq_n_u8(q, 6));
            }
        }
        Decoded {
            v,
            sc: std::array::from_fn(|k| (*b.add(k) & 15) as i32),
            mn: Some(std::array::from_fn(|k| (*b.add(k) >> 4) as i16)),
            d: ld_f16(b.add(80)),
            dmin: ld_f16(b.add(82)),
        }
    }
}

impl BlockK for K3 {
    const BYTES: usize = 110;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let (m3, one, four) = (vdupq_n_u8(3), vdupq_n_u8(1), vdupq_n_s8(4));
        let mut v = [vdupq_n_s8(0); 16];
        for h in 0..2 {
            let hm = vld1q_u8(b.add(16 * h));
            for n in 0..2 {
                let q = vld1q_u8(b.add(32 + 32 * n + 16 * h));
                for j in 0..4 {
                    let lo = vandq_u8(vshlq_u8(q, vdupq_n_s8(-2 * j as i8)), m3);
                    let hi = vandq_u8(vshlq_u8(hm, vdupq_n_s8(-((4 * n + j) as i8))), one);
                    v[8 * n + 2 * j + h] = vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, vshlq_n_u8(hi, 2))), four);
                }
            }
        }
        let sc = crate::quant::reference::unpack_q3k_scales(std::slice::from_raw_parts(b.add(96), 12));
        Decoded { v, sc: sc.map(i32::from), mn: None, d: ld_f16(b.add(108)), dmin: 0.0 }
    }
}

impl BlockK for Lut4 {
    const BYTES: usize = iq::LUT4_BYTES;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let lut = vld1q_s8(iq::LUT4_VALUES[*b.add(4) as usize].as_ptr());
        let m4 = vdupq_n_u8(15);
        let mut v = [vdupq_n_s8(0); 16];
        for j in 0..8 {
            let q = vld1q_u8(b.add(24 + 16 * j));
            let k = j / 2 * 4 + j % 2;
            v[k] = vqtbl1q_s8(lut, vandq_u8(q, m4));
            v[k + 2] = vqtbl1q_s8(lut, vshrq_n_u8(q, 4));
        }
        let sc = std::array::from_fn(|k| *(b.add(8 + k) as *const i8) as i32);
        Decoded { v, sc, mn: None, d: f32::from_le_bytes(*(b as *const [u8; 4])), dmin: 0.0 }
    }
}

impl BlockK for Iq4Xs {
    const BYTES: usize = 136;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let mut v = [vdupq_n_s8(0); 16];
        for j in 0..8 {
            (v[2 * j], v[2 * j + 1]) = generic::iq4_unpack(b.add(8 + 16 * j));
        }
        let sc = iq::iq4_xs_scales(std::slice::from_raw_parts(b, Self::BYTES));
        Decoded { v, sc, mn: None, d: ld_f16(b), dmin: 0.0 }
    }
}

impl<const ID: u32> BlockK for Iq<ID> {
    const BYTES: usize = match ID {
        16 => 66,
        17 => 74,
        18 => 98,
        19 => 50,
        21 => 110,
        22 => 82,
        29 => 56,
        _ => panic!("not a codebook format"),
    };
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let ty = const {
            match ID {
                16 => GgmlType::IQ2_XXS,
                17 => GgmlType::IQ2_XS,
                18 => GgmlType::IQ3_XXS,
                19 => GgmlType::IQ1_S,
                21 => GgmlType::IQ3_S,
                22 => GgmlType::IQ2_S,
                _ => GgmlType::IQ1_M,
            }
        };
        let b = std::slice::from_raw_parts(b, Self::BYTES);
        let r = iq::Reader::new(ty);
        let mut v = [vdupq_n_s8(0); 16];
        for (k, v) in v.iter_mut().enumerate() {
            let ((m0, s0), (m1, s1)) = (r.group(b, 2 * k), r.group(b, 2 * k + 1));
            let pair = |a: u64, b: u64| vreinterpretq_s8_u64(vcombine_u64(vcreate_u64(a), vcreate_u64(b)));
            let s = pair(s0, s1);
            *v = vsubq_s8(veorq_s8(pair(m0, m1), s), s);
        }
        let (sc, d) = r.scales(b);
        Decoded { v, sc, mn: None, d, dmin: 0.0 }
    }
}

/// Dot of the 16 mins with a token's 16 block sums, in 4 parts.
#[inline(always)]
unsafe fn mins_dot4(m: &[i16; 16], s: &[i16; 16]) -> int32x4_t {
    let (m0, m1) = (vld1q_s16(m.as_ptr()), vld1q_s16(m.as_ptr().add(8)));
    let (s0, s1) = (vld1q_s16(s.as_ptr()), vld1q_s16(s.as_ptr().add(8)));
    let p = vmlal_high_s16(vmull_s16(vget_low_s16(m0), vget_low_s16(s0)), m0, s0);
    vmlal_high_s16(vmlal_s16(p, vget_low_s16(m1), vget_low_s16(s1)), m1, s1)
}

/// One weight row × `N` tokens for any 256-value format.
#[inline(always)]
unsafe fn dot_k<B: BlockK, D: I8Dot, const N: usize>(w: &[u8], a: [&[BlockQ8K]; N]) -> [f32; N] {
    debug_assert!(w.len() >= a[0].len() * B::BYTES);
    let mut out = [0.0f32; N];
    for i in 0..a[0].len() {
        if N == 1 {
            prefetch(w.as_ptr().add(i * B::BYTES), B::BYTES);
        }
        let r = B::decode(w.as_ptr().add(i * B::BYTES));
        for t in 0..N {
            let ab = a[t].get_unchecked(i);
            let mut sum = vdupq_n_s32(0);
            for k in 0..16 {
                let p = D::dot(vdupq_n_s32(0), r.v[k], vld1q_s8(ab.qs.as_ptr().add(16 * k)));
                sum = vmlaq_n_s32(sum, p, r.sc[k]);
            }
            let mut f = r.d * vaddvq_s32(sum) as f32;
            if let Some(m) = &r.mn {
                f -= r.dmin * vaddvq_s32(mins_dot4(m, &ab.bsums)) as f32;
            }
            out[t] += f * ab.d;
        }
    }
    out
}

/// Repacked low-bit weights × one token. Same integers and float order as [`dot_k`].
#[inline(always)]
unsafe fn dot_lut4<D: I8Dot>(w: &[u8], a: &[BlockQ8K]) -> f32 {
    // a row has one table; the codes of Q3_K are its values + 4
    match w.get(4) {
        Some(4) => dot_lut4_with::<D, true>(w, a),
        _ => dot_lut4_with::<D, false>(w, a),
    }
}

#[inline(always)]
unsafe fn dot_lut4_with<D: I8Dot, const DIRECT: bool>(w: &[u8], a: &[BlockQ8K]) -> f32 {
    debug_assert!(w.len() >= a.len() * Lut4::BYTES);
    let m4 = vdupq_n_u8(15);
    let lut = vld1q_s8(iq::LUT4_VALUES[w.get(4).map_or(0, |&t| t as usize)].as_ptr());
    let mut out = 0.0f32;
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * Lut4::BYTES);
        prefetch(b, Lut4::BYTES);
        let y = ab.qs.as_ptr();
        let sc = vld1q_s8(b.add(8) as *const i8);
        let (s0, s1) = (vmovl_s8(vget_low_s8(sc)), vmovl_high_s8(sc));
        let sc = [vmovl_s16(vget_low_s16(s0)), vmovl_high_s16(s0), vmovl_s16(vget_low_s16(s1)), vmovl_high_s16(s1)];
        let mut sum = vdupq_n_s32(0);
        for (h, sc) in sc.iter().enumerate() {
            let (q0, q1) = (vld1q_u8(b.add(24 + 32 * h)), vld1q_u8(b.add(40 + 32 * h)));
            let y = y.add(64 * h);
            let dot = |c: uint8x16_t, y: *const i8| {
                let v = if DIRECT { vreinterpretq_s8_u8(c) } else { vqtbl1q_s8(lut, c) };
                D::dot(vdupq_n_s32(0), v, vld1q_s8(y))
            };
            let p01 = vpaddq_s32(dot(vandq_u8(q0, m4), y), dot(vandq_u8(q1, m4), y.add(16)));
            let p23 = vpaddq_s32(dot(vshrq_n_u8(q0, 4), y.add(32)), dot(vshrq_n_u8(q1, 4), y.add(48)));
            // the sums of 4 groups of 16 values, each with its scale
            sum = vmlaq_s32(sum, vpaddq_s32(p01, p23), *sc);
        }
        if DIRECT {
            let (b0, b1) = (vld1q_s16(ab.bsums.as_ptr()), vld1q_s16(ab.bsums.as_ptr().add(8)));
            let c = vmlal_high_s16(vmull_s16(vget_low_s16(s0), vget_low_s16(b0)), s0, b0);
            let c = vmlal_high_s16(vmlal_s16(c, vget_low_s16(s1), vget_low_s16(b1)), s1, b1);
            sum = vsubq_s32(sum, vshlq_n_s32(c, 2));
        }
        let f = f32::from_le_bytes(*(b as *const [u8; 4])) * vaddvq_s32(sum) as f32;
        out += f * ab.d;
    }
    out
}

/// Call `$go!(BlockKType)` for the types that only have the generic 256-value kernels.
macro_rules! for_low_bit {
    ($ty:expr, $go:ident) => {
        match $ty {
            GgmlType::Q2_K => $go!(K2),
            GgmlType::Q3_K => $go!(K3),
            GgmlType::Lut4 => $go!(Lut4),
            GgmlType::IQ4_XS => $go!(Iq4Xs),
            GgmlType::IQ2_XXS => $go!(Iq<16>),
            GgmlType::IQ2_XS => $go!(Iq<17>),
            GgmlType::IQ3_XXS => $go!(Iq<18>),
            GgmlType::IQ1_S => $go!(Iq<19>),
            GgmlType::IQ3_S => $go!(Iq<21>),
            GgmlType::IQ2_S => $go!(Iq<22>),
            GgmlType::IQ1_M => $go!(Iq<29>),
            t => unreachable!("no low-bit kernel for {t:?}"),
        }
    };
}

#[target_feature(enable = "neon,dotprod")]
unsafe fn low_bit_dotprod<B: BlockK, const N: usize>(w: &[u8], a: [&[BlockQ8K]; N]) -> [f32; N] {
    dot_k::<B, Sdot, N>(w, a)
}
#[target_feature(enable = "neon")]
unsafe fn low_bit_neon<B: BlockK, const N: usize>(w: &[u8], a: [&[BlockQ8K]; N]) -> [f32; N] {
    dot_k::<B, Mull, N>(w, a)
}
#[target_feature(enable = "neon,dotprod")]
unsafe fn lut4_dotprod(w: &[u8], a: &[BlockQ8K]) -> f32 {
    dot_lut4::<Sdot>(w, a)
}
#[target_feature(enable = "neon")]
unsafe fn lut4_neon(w: &[u8], a: &[BlockQ8K]) -> f32 {
    dot_lut4::<Mull>(w, a)
}
#[target_feature(enable = "neon,i8mm")]
unsafe fn low_bit_tile<B: BlockK, const P: usize>(w: [&[u8]; 2], a: [&[PairQ8K]; P]) -> [[f32; 4]; P] {
    tile_k::<B, P>(w, a)
}

/// One row of a low-bit type (Q2_K, Q3_K, IQ*, Lut4) × `N` tokens.
pub unsafe fn dot_low_bit<const N: usize>(f: &CpuFeatures, ty: GgmlType, w: &[u8], a: [&[BlockQ8K]; N]) -> [f32; N] {
    macro_rules! go {
        ($b:ty) => {
            if f.dotprod {
                low_bit_dotprod::<$b, N>(w, a)
            } else {
                low_bit_neon::<$b, N>(w, a)
            }
        };
    }
    if N == 1 && ty == GgmlType::Lut4 {
        return [if f.dotprod { lut4_dotprod(w, a[0]) } else { lut4_neon(w, a[0]) }; N];
    }
    for_low_bit!(ty, go)
}

/// Two rows of a low-bit type × `P` token pairs.
pub unsafe fn tile_low_bit<const P: usize>(ty: GgmlType, w: [&[u8]; 2], a: [&[PairQ8K]; P]) -> [[f32; 4]; P] {
    macro_rules! go {
        ($b:ty) => {
            low_bit_tile::<$b, P>(w, a)
        };
    }
    for_low_bit!(ty, go)
}

/// Two weight rows × `P` token pairs of k-quant blocks.
#[inline(always)]
unsafe fn tile_k<B: BlockK, const P: usize>(w: [&[u8]; 2], a: [&[PairQ8K]; P]) -> [[f32; 4]; P] {
    let nb = a[0].len();
    debug_assert!(w[0].len() >= nb * B::BYTES && w[1].len() >= nb * B::BYTES);
    let mut acc = [vdupq_n_f32(0.0); P];
    for i in 0..nb {
        let r0 = B::decode(w[0].as_ptr().add(i * B::BYTES));
        let r1 = B::decode(w[1].as_ptr().add(i * B::BYTES));
        let mut sum = [vdupq_n_s32(0); P];
        for k in 0..16 {
            let lo = zip_lo(r0.v[k], r1.v[k]);
            let hi = zip_hi(r0.v[k], r1.v[k]);
            let sc = vcombine_s32(vdup_n_s32(r0.sc[k]), vdup_n_s32(r1.sc[k]));
            for t in 0..P {
                let q = a[t].get_unchecked(i).qs.as_ptr().add(32 * k);
                let s = smmla(smmla(vdupq_n_s32(0), lo, vld1q_s8(q)), hi, vld1q_s8(q.add(16)));
                sum[t] = vmlaq_s32(sum[t], s, sc);
            }
        }
        let dw = vcombine_f32(vdup_n_f32(r0.d), vdup_n_f32(r1.d));
        for t in 0..P {
            let ab = a[t].get_unchecked(i);
            let mut f = vmulq_f32(vcvtq_f32_s32(sum[t]), dw);
            if let (Some(m0), Some(m1)) = (&r0.mn, &r1.mn) {
                let s = vpaddq_s32(
                    vpaddq_s32(mins_dot4(m0, &ab.sums[0]), mins_dot4(m0, &ab.sums[1])),
                    vpaddq_s32(mins_dot4(m1, &ab.sums[0]), mins_dot4(m1, &ab.sums[1])),
                );
                let dm = vcombine_f32(vdup_n_f32(r0.dmin), vdup_n_f32(r1.dmin));
                f = vfmsq_f32(f, vcvtq_f32_s32(s), dm);
            }
            acc[t] = vfmaq_f32(acc[t], f, vld1q_f32(ab.d.as_ptr()));
        }
    }
    let mut out = [[0.0f32; 4]; P];
    for t in 0..P {
        vst1q_f32(out[t].as_mut_ptr(), acc[t]);
    }
    out
}

macro_rules! gen_tiles {
    ($($name:ident $f:ident $b:ty, $a:ty;)*) => { $(
        #[target_feature(enable = "neon,i8mm")]
        pub unsafe fn $name<const P: usize>(w: [&[u8]; 2], a: [&[$a]; P]) -> [[f32; 4]; P] {
            $f::<$b, P>(w, a)
        }
    )* };
}
gen_tiles! {
    tile_q8_0 tile32 B8, PairQ8_0;
    tile_q4_0 tile32 B4, PairQ8_0;
    tile_q5_0 tile32 B5, PairQ8_0;
    tile_iq4_nl tile32 B4Nl, PairQ8_0;
    tile_q4_k tile_k K4, PairQ8K;
    tile_q5_k tile_k K5, PairQ8K;
    tile_q6_k tile_k K6, PairQ8K;
}

// ---------------------------------------------------------------------------------------
// Activation quantization and float kernels.
// ---------------------------------------------------------------------------------------

#[target_feature(enable = "neon")]
pub unsafe fn quantize_q8_0(x: &[f32], out: &mut [BlockQ8_0]) {
    for (bi, ob) in out.iter_mut().enumerate() {
        let p = x.as_ptr().add(bi * QK);
        let mut v = [vdupq_n_f32(0.0); 8];
        for k in 0..8 {
            v[k] = vld1q_f32(p.add(4 * k));
        }
        let mut amax = vabsq_f32(v[0]);
        for k in 1..8 {
            amax = vmaxq_f32(amax, vabsq_f32(v[k]));
        }
        let amax = vmaxvq_f32(amax);
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut isum = vdupq_n_s32(0);
        for k in 0..8 {
            let q = vcvtnq_s32_f32(vmulq_n_f32(v[k], id));
            isum = vaddq_s32(isum, q);
            let q16 = vqmovn_s32(q);
            let q8 = vqmovn_s16(vcombine_s16(q16, q16));
            let lane = vget_lane_s32::<0>(vreinterpret_s32_s8(q8));
            std::ptr::write_unaligned(ob.qs.as_mut_ptr().add(4 * k) as *mut i32, lane);
        }
        ob.d = d;
        ob.s = d * vaddvq_s32(isum) as f32;
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc = [vdupq_n_f32(0.0); 4];
    let mut i = 0;
    while i + 16 <= n {
        for k in 0..4 {
            acc[k] = vfmaq_f32(acc[k], vld1q_f32(pa.add(i + 4 * k)), vld1q_f32(pb.add(i + 4 * k)));
        }
        i += 16;
    }
    while i + 4 <= n {
        acc[0] = vfmaq_f32(acc[0], vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
        i += 4;
    }
    let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])));
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

/// Convert 8 f16 values to two f32x4 (FCVTL/FCVTL2: base Armv8 AdvSIMD).
#[inline(always)]
unsafe fn cvt8(p: *const u16) -> (float32x4_t, float32x4_t) {
    let h = vld1q_u16(p);
    let lo: float32x4_t;
    let hi: float32x4_t;
    asm!("fcvtl {lo:v}.4s, {h:v}.4h", "fcvtl2 {hi:v}.4s, {h:v}.8h",
         h = in(vreg) h, lo = out(vreg) lo, hi = out(vreg) hi, options(pure, nomem, nostack));
    (lo, hi)
}

#[target_feature(enable = "neon")]
pub unsafe fn dot_f16_f32(a: &[u16], b: &[f32]) -> f32 {
    let n = a.len();
    let (pa, pb) = (a.as_ptr(), b.as_ptr());
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let mut acc2 = vdupq_n_f32(0.0);
    let mut acc3 = vdupq_n_f32(0.0);
    let mut i = 0;
    while i + 16 <= n {
        let (l0, h0) = cvt8(pa.add(i));
        let (l1, h1) = cvt8(pa.add(i + 8));
        acc0 = vfmaq_f32(acc0, l0, vld1q_f32(pb.add(i)));
        acc1 = vfmaq_f32(acc1, h0, vld1q_f32(pb.add(i + 4)));
        acc2 = vfmaq_f32(acc2, l1, vld1q_f32(pb.add(i + 8)));
        acc3 = vfmaq_f32(acc3, h1, vld1q_f32(pb.add(i + 12)));
        i += 16;
    }
    while i + 8 <= n {
        let (l0, h0) = cvt8(pa.add(i));
        acc0 = vfmaq_f32(acc0, l0, vld1q_f32(pb.add(i)));
        acc1 = vfmaq_f32(acc1, h0, vld1q_f32(pb.add(i + 4)));
        i += 8;
    }
    let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
    while i < n {
        s += fp16_to_f32(a[i]) * b[i];
        i += 1;
    }
    s
}

#[target_feature(enable = "neon")]
pub unsafe fn axpy_f16(y: &mut [f32], alpha: f32, x: &[u16]) {
    let n = x.len();
    let (px, py) = (x.as_ptr(), y.as_mut_ptr());
    let va = vdupq_n_f32(alpha);
    let mut i = 0;
    while i + 8 <= n {
        let (l, h) = cvt8(px.add(i));
        vst1q_f32(py.add(i), vfmaq_f32(vld1q_f32(py.add(i)), l, va));
        vst1q_f32(py.add(i + 4), vfmaq_f32(vld1q_f32(py.add(i + 4)), h, va));
        i += 8;
    }
    while i < n {
        y[i] += alpha * fp16_to_f32(x[i]);
        i += 1;
    }
}

#[target_feature(enable = "neon")]
pub unsafe fn f32_to_f16(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    let mut i = 0;
    while i + 8 <= n {
        let lo = vld1q_f32(src.as_ptr().add(i));
        let hi = vld1q_f32(src.as_ptr().add(i + 4));
        let out: uint16x8_t;
        asm!("fcvtn {o:v}.4h, {lo:v}.4s", "fcvtn2 {o:v}.8h, {hi:v}.4s",
             lo = in(vreg) lo, hi = in(vreg) hi, o = out(vreg) out, options(pure, nomem, nostack));
        vst1q_u16(dst.as_mut_ptr().add(i), out);
        i += 8;
    }
    while i < n {
        dst[i] = half::f16::from_f32(src[i]).to_bits();
        i += 1;
    }
}

// ---------------------------------------------------------------------------------------
// 4-token kernels for prompt processing on dotprod (non-i8mm) CPUs: each weight block is
// loaded and unpacked once and dotted with four activation rows.
// ---------------------------------------------------------------------------------------

macro_rules! gen_x4 {
    ($($name:ident ($b:ty));* $(;)?) => {
        $(
            #[target_feature(enable = "neon,dotprod")]
            pub unsafe fn $name(w: &[u8], a: [&[$b]; 4]) -> [f32; 4] { x4::$name::<Sdot>(w, a) }
        )*
        pub mod x4_neon {
            use super::*;
            $(
                #[target_feature(enable = "neon")]
                pub unsafe fn $name(w: &[u8], a: [&[$b]; 4]) -> [f32; 4] { super::x4::$name::<Mull>(w, a) }
            )*
        }
    };
}

gen_x4! {
    dot4_q8_0(BlockQ8_0);
    dot4_q4_0(BlockQ8_0);
    dot4_q4_k(BlockQ8K);
    dot4_q6_k(BlockQ8K);
}

mod x4 {
    use super::*;

    #[inline(always)]
    pub unsafe fn dot4_q8_0<D: I8Dot>(w: &[u8], a: [&[BlockQ8_0]; 4]) -> [f32; 4] {
        let nb = a[0].len();
        let mut acc = [vdupq_n_f32(0.0); 4];
        for i in 0..nb {
            let b = w.as_ptr().add(i * 34);
            let x0 = vld1q_s8(b.add(2) as *const i8);
            let x1 = vld1q_s8(b.add(18) as *const i8);
            let d = ld_f16(b);
            for t in 0..4 {
                let ab = a[t].get_unchecked(i);
                let p = D::dot(D::dot(vdupq_n_s32(0), x0, vld1q_s8(ab.qs.as_ptr())), x1, vld1q_s8(ab.qs.as_ptr().add(16)));
                acc[t] = vmlaq_n_f32(acc[t], vcvtq_f32_s32(p), d * ab.d);
            }
        }
        [vaddvq_f32(acc[0]), vaddvq_f32(acc[1]), vaddvq_f32(acc[2]), vaddvq_f32(acc[3])]
    }

    #[inline(always)]
    pub unsafe fn dot4_q4_0<D: I8Dot>(w: &[u8], a: [&[BlockQ8_0]; 4]) -> [f32; 4] {
        let nb = a[0].len();
        let m4 = vdupq_n_u8(0xF);
        let s8 = vdupq_n_s8(8);
        let mut acc = [vdupq_n_f32(0.0); 4];
        for i in 0..nb {
            let b = w.as_ptr().add(i * 18);
            let v = vld1q_u8(b.add(2));
            let x0 = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4)), s8);
            let x1 = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), s8);
            let d = ld_f16(b);
            for t in 0..4 {
                let ab = a[t].get_unchecked(i);
                let p = D::dot(D::dot(vdupq_n_s32(0), x0, vld1q_s8(ab.qs.as_ptr())), x1, vld1q_s8(ab.qs.as_ptr().add(16)));
                acc[t] = vmlaq_n_f32(acc[t], vcvtq_f32_s32(p), d * ab.d);
            }
        }
        [vaddvq_f32(acc[0]), vaddvq_f32(acc[1]), vaddvq_f32(acc[2]), vaddvq_f32(acc[3])]
    }

    #[inline(always)]
    pub unsafe fn dot4_q4_k<D: I8Dot>(w: &[u8], a: [&[BlockQ8K]; 4]) -> [f32; 4] {
        let nb = a[0].len();
        let m4 = vdupq_n_u8(0xF);
        let mut out = [0.0f32; 4];
        for i in 0..nb {
            let b = w.as_ptr().add(i * 144);
            let d = ld_f16(b);
            let dmin = ld_f16(b.add(2));
            let (sc, mn) = unpack_k4_scales(std::slice::from_raw_parts(b.add(4), 12));
            let q = b.add(16);
            let mut sumi = [0i32; 4];
            for j in 0..4 {
                let q0 = vld1q_u8(q.add(32 * j));
                let q1 = vld1q_u8(q.add(32 * j + 16));
                let l0 = vreinterpretq_s8_u8(vandq_u8(q0, m4));
                let l1 = vreinterpretq_s8_u8(vandq_u8(q1, m4));
                let h0 = vreinterpretq_s8_u8(vshrq_n_u8(q0, 4));
                let h1 = vreinterpretq_s8_u8(vshrq_n_u8(q1, 4));
                for t in 0..4 {
                    let aq = a[t].get_unchecked(i).qs.as_ptr().add(64 * j);
                    let p1 = D::dot(D::dot(vdupq_n_s32(0), l0, vld1q_s8(aq)), l1, vld1q_s8(aq.add(16)));
                    let p2 = D::dot(D::dot(vdupq_n_s32(0), h0, vld1q_s8(aq.add(32))), h1, vld1q_s8(aq.add(48)));
                    sumi[t] += vaddvq_s32(p1) * sc[2 * j] as i32 + vaddvq_s32(p2) * sc[2 * j + 1] as i32;
                }
            }
            for t in 0..4 {
                let ab = a[t].get_unchecked(i);
                let mut summ = 0i32;
                for j in 0..8 {
                    summ += (ab.bsums[2 * j] as i32 + ab.bsums[2 * j + 1] as i32) * mn[j] as i32;
                }
                out[t] += d * ab.d * sumi[t] as f32 - dmin * ab.d * summ as f32;
            }
        }
        out
    }

    #[inline(always)]
    pub unsafe fn dot4_q6_k<D: I8Dot>(w: &[u8], a: [&[BlockQ8K]; 4]) -> [f32; 4] {
        let nb = a[0].len();
        let m4 = vdupq_n_u8(0xF);
        let m3 = vdupq_n_u8(3);
        let s32 = vdupq_n_s8(32);
        let mut out = [0.0f32; 4];
        for i in 0..nb {
            let b = w.as_ptr().add(i * 210);
            let d = ld_f16(b.add(208));
            let sc = b.add(192) as *const i8;
            let mut sumi = [0i32; 4];
            for n in 0..2 {
                let ql = b.add(64 * n);
                let qh = b.add(128 + 32 * n);
                let qh0 = vld1q_u8(qh);
                let qh1 = vld1q_u8(qh.add(16));
                let ql0 = vld1q_u8(ql);
                let ql1 = vld1q_u8(ql.add(16));
                let ql2 = vld1q_u8(ql.add(32));
                let ql3 = vld1q_u8(ql.add(48));
                let mk = |lo: uint8x16_t, hi: uint8x16_t| vsubq_s8(vreinterpretq_s8_u8(vorrq_u8(lo, vshlq_n_u8(hi, 4))), s32);
                let v = [
                    mk(vandq_u8(ql0, m4), vandq_u8(qh0, m3)),
                    mk(vandq_u8(ql1, m4), vandq_u8(qh1, m3)),
                    mk(vandq_u8(ql2, m4), vandq_u8(vshrq_n_u8(qh0, 2), m3)),
                    mk(vandq_u8(ql3, m4), vandq_u8(vshrq_n_u8(qh1, 2), m3)),
                    mk(vshrq_n_u8(ql0, 4), vandq_u8(vshrq_n_u8(qh0, 4), m3)),
                    mk(vshrq_n_u8(ql1, 4), vandq_u8(vshrq_n_u8(qh1, 4), m3)),
                    mk(vshrq_n_u8(ql2, 4), vshrq_n_u8(qh0, 6)),
                    mk(vshrq_n_u8(ql3, 4), vshrq_n_u8(qh1, 6)),
                ];
                for t in 0..4 {
                    let aq = a[t].get_unchecked(i).qs.as_ptr().add(128 * n);
                    for (k, vk) in v.iter().enumerate() {
                        let p = D::dot(vdupq_n_s32(0), *vk, vld1q_s8(aq.add(16 * k)));
                        sumi[t] += vaddvq_s32(p) * (*sc.add(8 * n + k)) as i32;
                    }
                }
            }
            for t in 0..4 {
                out[t] += d * a[t].get_unchecked(i).d * sumi[t] as f32;
            }
        }
        out
    }
}
