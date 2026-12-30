//! x86_64 SSSE3 int8 kernels for CPUs without AVX2: the servers of 2010–2013 (Intel
//! Westmere, Sandy Bridge and Ivy Bridge Xeons; AMD Opteron 4100/6100 and Bulldozer /
//! Piledriver 4200–6300) and older desktops. The same arithmetic as the AVX2 kernels on
//! 128-bit registers: `pmaddubsw` for the int8 products, separate multiply and add
//! (no FMA), and f16 scales converted in software (no F16C before Ivy Bridge).

#![allow(clippy::missing_safety_doc)]

use crate::quant::{reference::unpack_k4_scales, BlockQ8K, BlockQ8_0, QK};
use std::arch::x86_64::*;

#[inline(always)]
unsafe fn ld_f16(p: *const u8) -> f32 {
    half::f16::from_bits(u16::from_le_bytes([*p, *p.add(1)])).to_f32()
}

#[inline(always)]
unsafe fn ld(p: *const u8) -> __m128i {
    _mm_loadu_si128(p as *const __m128i)
}

#[inline(always)]
unsafe fn hsum_ps(v: __m128) -> f32 {
    let s = _mm_add_ps(v, _mm_movehl_ps(v, v));
    let s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0b01));
    _mm_cvtss_f32(s)
}

#[inline(always)]
unsafe fn hsum_epi32(v: __m128i) -> i32 {
    let s = _mm_add_epi32(v, _mm_shuffle_epi32(v, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
    _mm_cvtsi128_si32(s)
}

/// Signed int8 × int8 dot of 16 lanes, as 4 i32 partial sums.
#[inline(always)]
unsafe fn mul_sum_i8(x: __m128i, y: __m128i) -> __m128i {
    let ax = _mm_sign_epi8(x, x);
    let sy = _mm_sign_epi8(y, x);
    _mm_madd_epi16(_mm_maddubs_epi16(ax, sy), _mm_set1_epi16(1))
}

/// One 32-element block of int8 weights (`lo`: elements 0..15, `hi`: 16..31) against an
/// activation block, as 4 f32 partial sums.
#[inline(always)]
unsafe fn block_i8(lo: __m128i, hi: __m128i, a: *const i8) -> __m128 {
    let s = _mm_add_epi32(mul_sum_i8(lo, ld(a as *const u8)), mul_sum_i8(hi, ld(a.add(16) as *const u8)));
    _mm_cvtepi32_ps(s)
}

#[inline(always)]
unsafe fn q4_0_halves(b: *const u8) -> (__m128i, __m128i) {
    let m4 = _mm_set1_epi8(0x0F);
    let off = _mm_set1_epi8(8);
    let q = ld(b.add(2));
    (_mm_sub_epi8(_mm_and_si128(q, m4), off), _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16(q, 4), m4), off))
}

#[target_feature(enable = "ssse3")]
pub unsafe fn dot_q8_0(w: &[u8], a: &[BlockQ8_0]) -> f32 {
    let mut acc = _mm_setzero_ps();
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * 34);
        let s = block_i8(ld(b.add(2)), ld(b.add(18)), ab.qs.as_ptr());
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(ld_f16(b) * ab.d), s));
    }
    hsum_ps(acc)
}

#[target_feature(enable = "ssse3")]
pub unsafe fn dot_q4_0(w: &[u8], a: &[BlockQ8_0]) -> f32 {
    let mut acc = _mm_setzero_ps();
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * 18);
        let (lo, hi) = q4_0_halves(b);
        let s = block_i8(lo, hi, ab.qs.as_ptr());
        acc = _mm_add_ps(acc, _mm_mul_ps(_mm_set1_ps(ld_f16(b) * ab.d), s));
    }
    hsum_ps(acc)
}

/// Q4_K super-block `b` against the activations at `aq`: the scaled int32 sum.
#[inline(always)]
unsafe fn q4_k_isum(q: *const u8, aq: *const i8, sc: &[u8; 8]) -> i32 {
    let m4 = _mm_set1_epi8(0x0F);
    let mut acc = _mm_setzero_si128();
    for j in 0..4 {
        let s_lo = _mm_set1_epi16(sc[2 * j] as i16);
        let s_hi = _mm_set1_epi16(sc[2 * j + 1] as i16);
        for h in 0..2 {
            let v = ld(q.add(32 * j + 16 * h));
            let lo = _mm_and_si128(v, m4);
            let hi = _mm_and_si128(_mm_srli_epi16(v, 4), m4);
            let alo = ld(aq.add(64 * j + 16 * h) as *const u8);
            let ahi = ld(aq.add(64 * j + 32 + 16 * h) as *const u8);
            let plo = _mm_madd_epi16(_mm_maddubs_epi16(lo, alo), s_lo);
            let phi = _mm_madd_epi16(_mm_maddubs_epi16(hi, ahi), s_hi);
            acc = _mm_add_epi32(acc, _mm_add_epi32(plo, phi));
        }
    }
    hsum_epi32(acc)
}

#[target_feature(enable = "ssse3")]
pub unsafe fn dot_q4_k(w: &[u8], a: &[BlockQ8K]) -> f32 {
    let mut sum = 0.0f32;
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * 144);
        let d = ld_f16(b) * ab.d;
        let dmin = ld_f16(b.add(2)) * ab.d;
        let (sc, mn) = unpack_k4_scales(std::slice::from_raw_parts(b.add(4), 12));
        let mut summ = 0i32;
        for j in 0..8 {
            summ += (ab.bsums[2 * j] as i32 + ab.bsums[2 * j + 1] as i32) * mn[j] as i32;
        }
        sum += d * q4_k_isum(b.add(16), ab.qs.as_ptr(), &sc) as f32 - dmin * summ as f32;
    }
    sum
}

#[target_feature(enable = "ssse3")]
pub unsafe fn dot_q6_k(w: &[u8], a: &[BlockQ8K]) -> f32 {
    let m4 = _mm_set1_epi8(0x0F);
    let m3 = _mm_set1_epi8(3);
    let mut sum = 0.0f32;
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * 210);
        let d = ld_f16(b.add(208)) * ab.d;
        let scp = b.add(192) as *const i8;
        let mut acc = _mm_setzero_si128();
        let mut corr = 0i32;
        for n in 0..2 {
            let ql = b.add(64 * n);
            let aq = ab.qs.as_ptr().add(128 * n);
            for k in 0..4 {
                let s0 = *scp.add(8 * n + 2 * k) as i16;
                let s1 = *scp.add(8 * n + 2 * k + 1) as i16;
                corr += s0 as i32 * ab.bsums[8 * n + 2 * k] as i32 + s1 as i32 * ab.bsums[8 * n + 2 * k + 1] as i32;
                // elements 0..15 of the 32 take scale s0, 16..31 take s1
                for (h, s) in [(0usize, s0), (1, s1)] {
                    let ql0 = ld(ql.add(16 * h));
                    let ql1 = ld(ql.add(32 + 16 * h));
                    let qh = ld(b.add(128 + 32 * n + 16 * h));
                    let v = match k {
                        0 => _mm_or_si128(_mm_and_si128(ql0, m4), _mm_slli_epi16(_mm_and_si128(qh, m3), 4)),
                        1 => _mm_or_si128(_mm_and_si128(ql1, m4), _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 2), m3), 4)),
                        2 => _mm_or_si128(
                            _mm_and_si128(_mm_srli_epi16(ql0, 4), m4),
                            _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 4), m3), 4),
                        ),
                        _ => _mm_or_si128(
                            _mm_and_si128(_mm_srli_epi16(ql1, 4), m4),
                            _mm_slli_epi16(_mm_and_si128(_mm_srli_epi16(qh, 6), m3), 4),
                        ),
                    };
                    let y = ld(aq.add(32 * k + 16 * h) as *const u8);
                    acc = _mm_add_epi32(acc, _mm_madd_epi16(_mm_maddubs_epi16(v, y), _mm_set1_epi16(s)));
                }
            }
        }
        sum += d * (hsum_epi32(acc) - 32 * corr) as f32;
    }
    sum
}

// ---------------------------------------------------------------------------------------
// 4-token kernels (prompt processing and training): unpack each weight block once.
// ---------------------------------------------------------------------------------------

#[target_feature(enable = "ssse3")]
pub unsafe fn dot4_q8_0(w: &[u8], a: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    let mut acc = [_mm_setzero_ps(); 4];
    for i in 0..a[0].len() {
        let b = w.as_ptr().add(i * 34);
        let (lo, hi) = (ld(b.add(2)), ld(b.add(18)));
        let d = ld_f16(b);
        for t in 0..4 {
            let ab = a[t].get_unchecked(i);
            acc[t] = _mm_add_ps(acc[t], _mm_mul_ps(_mm_set1_ps(d * ab.d), block_i8(lo, hi, ab.qs.as_ptr())));
        }
    }
    [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
}

#[target_feature(enable = "ssse3")]
pub unsafe fn dot4_q4_0(w: &[u8], a: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    let mut acc = [_mm_setzero_ps(); 4];
    for i in 0..a[0].len() {
        let b = w.as_ptr().add(i * 18);
        let (lo, hi) = q4_0_halves(b);
        let d = ld_f16(b);
        for t in 0..4 {
            let ab = a[t].get_unchecked(i);
            acc[t] = _mm_add_ps(acc[t], _mm_mul_ps(_mm_set1_ps(d * ab.d), block_i8(lo, hi, ab.qs.as_ptr())));
        }
    }
    [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
}

#[target_feature(enable = "ssse3")]
pub unsafe fn dot4_q4_k(w: &[u8], a: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    for i in 0..a[0].len() {
        let b = w.as_ptr().add(i * 144);
        let d = ld_f16(b);
        let dmin = ld_f16(b.add(2));
        let (sc, mn) = unpack_k4_scales(std::slice::from_raw_parts(b.add(4), 12));
        for t in 0..4 {
            let ab = a[t].get_unchecked(i);
            let mut summ = 0i32;
            for j in 0..8 {
                summ += (ab.bsums[2 * j] as i32 + ab.bsums[2 * j + 1] as i32) * mn[j] as i32;
            }
            out[t] += d * ab.d * q4_k_isum(b.add(16), ab.qs.as_ptr(), &sc) as f32 - dmin * ab.d * summ as f32;
        }
    }
    out
}

const _: () = assert!(QK == 32);
