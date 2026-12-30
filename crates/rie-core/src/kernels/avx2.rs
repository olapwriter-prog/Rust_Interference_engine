//! x86_64 AVX2/FMA/F16C kernels, with VNNI for prompt processing where the CPU has it.

#![allow(clippy::missing_safety_doc)]

use crate::quant::{iq, reference::unpack_k4_scales, BlockQ8K, BlockQ8_0, GgmlType, OctQ8K, OctQ8_0, QK, QK_K};
use std::arch::x86_64::*;

#[inline(always)]
unsafe fn _cvtsh_ss(bits: u16) -> f32 {
    _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
}

#[inline(always)]
unsafe fn ld_f16(p: *const u8) -> f32 {
    _cvtsh_ss(u16::from_le_bytes([*p, *p.add(1)]))
}

#[inline(always)]
unsafe fn hsum_ps(v: __m256) -> f32 {
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps(v, 1);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_movehdup_ps(s));
    _mm_cvtss_f32(s)
}

#[inline(always)]
unsafe fn hsum_epi32(v: __m256i) -> i32 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let s = _mm_add_epi32(lo, hi);
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b01_00_11_10));
    let s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0b10_11_00_01));
    _mm_cvtsi128_si32(s)
}

/// Signed int8 × int8 dot of 32 lanes, returned as 8 f32 partial sums.
#[inline(always)]
unsafe fn mul_sum_i8(x: __m256i, y: __m256i) -> __m256 {
    let ax = _mm256_sign_epi8(x, x);
    let sy = _mm256_sign_epi8(y, x);
    let dot = _mm256_maddubs_epi16(ax, sy);
    _mm256_cvtepi32_ps(_mm256_madd_epi16(dot, _mm256_set1_epi16(1)))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q8_0(w: &[u8], a: &[BlockQ8_0]) -> f32 {
    let mut acc = [_mm256_setzero_ps(); 4];
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * 34);
        prefetch(b, 34);
        let x = _mm256_loadu_si256(b.add(2) as *const __m256i);
        let y = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let d = _mm256_set1_ps(ld_f16(b) * ab.d);
        acc[i % 4] = _mm256_fmadd_ps(d, mul_sum_i8(x, y), acc[i % 4]);
    }
    hsum_ps(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])))
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q4_0(w: &[u8], a: &[BlockQ8_0]) -> f32 {
    let mut acc = [_mm256_setzero_ps(); 4];
    let m4 = _mm256_set1_epi8(0x0F);
    let off = _mm256_set1_epi8(8);
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * 18);
        prefetch(b, 18);
        let q = _mm_loadu_si128(b.add(2) as *const __m128i);
        // low nibbles → elements 0..15, high nibbles → 16..31
        let both = _mm256_set_m128i(_mm_srli_epi16(q, 4), q);
        let x = _mm256_sub_epi8(_mm256_and_si256(both, m4), off);
        let y = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
        let d = _mm256_set1_ps(ld_f16(b) * ab.d);
        acc[i % 4] = _mm256_fmadd_ps(d, mul_sum_i8(x, y), acc[i % 4]);
    }
    hsum_ps(_mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3])))
}

/// How far ahead the one-token kernels fetch weights. They stream the whole model from memory
/// faster than the hardware prefetchers of many server cores follow.
const AHEAD: usize = 2048;

/// Fetch the `n` bytes that lie [`AHEAD`] of `p`.
#[inline(always)]
unsafe fn prefetch(p: *const u8, n: usize) {
    for l in 0..n.div_ceil(64) {
        // a hint: addresses past the end are fine
        _mm_prefetch::<_MM_HINT_T0>(p.wrapping_add(AHEAD + 64 * l) as *const i8);
    }
}

/// Q4_K (or Q5_K, with `FIVE`) × one token.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q4_q5_k<const FIVE: bool>(w: &[u8], a: &[BlockQ8K]) -> f32 {
    let bytes = if FIVE { K5::BYTES } else { K4::BYTES };
    debug_assert!(w.len() >= a.len() * bytes);
    let (m4, m16) = (_mm256_set1_epi8(15), _mm256_set1_epi8(16));
    let picks: [__m256i; 8] = std::array::from_fn(|j| _mm256_set1_epi16(0x0100 + 0x0202 * j as i16));
    let mut out = 0.0f32;
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * bytes);
        prefetch(b, bytes);
        let y = ab.qs.as_ptr() as *const u8;
        // scales and mins, see `reference::unpack_k4_scales`: values 0-3 are the low 6 bits of
        // words 0 and 1, values 4-7 have 4 bits in word 2 and 2 on top of the others
        let s = _mm_loadu_si128(b.add(4) as *const __m128i);
        let low = _mm_and_si128(s, _mm_set1_epi8(0x3f));
        let high = _mm_and_si128(_mm_srlv_epi32(_mm_shuffle_epi32::<0b10_10>(s), _mm_setr_epi32(0, 4, 0, 0)), _mm_set1_epi8(15));
        let high = _mm_or_si128(high, _mm_slli_epi16::<4>(_mm_and_si128(_mm_srli_epi16::<6>(s), _mm_set1_epi8(3))));
        let both = _mm256_cvtepu8_epi16(_mm_unpacklo_epi32(low, high));
        let scales = _mm256_permute4x64_epi64::<0x44>(both);
        let mins = _mm256_permute4x64_epi64::<0b11_11_10_10>(both);
        let mins = _mm256_unpacklo_epi16(mins, mins);
        let q0 = b.add(if FIVE { 48 } else { 16 });
        let mut acc = _mm256_setzero_si256();
        macro_rules! add {
            ($k:expr, $lo:expr, $hi:expr) => {
                let v = _mm256_and_si256($lo, m4);
                let v = if FIVE { _mm256_or_si256(v, _mm256_and_si256($hi, m16)) } else { v };
                let p = _mm256_maddubs_epi16(v, load(y.add(32 * $k)));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_shuffle_epi8(scales, picks[$k])));
            };
        }
        let h = if FIVE { load(b.add(16)) } else { m16 };
        let q = load(q0);
        add!(0, q, _mm256_slli_epi16::<4>(h));
        add!(1, _mm256_srli_epi16::<4>(q), _mm256_slli_epi16::<3>(h));
        let q = load(q0.add(32));
        add!(2, q, _mm256_slli_epi16::<2>(h));
        add!(3, _mm256_srli_epi16::<4>(q), _mm256_slli_epi16::<1>(h));
        let q = load(q0.add(64));
        add!(4, q, h);
        add!(5, _mm256_srli_epi16::<4>(q), _mm256_srli_epi16::<1>(h));
        let q = load(q0.add(96));
        add!(6, q, _mm256_srli_epi16::<2>(h));
        add!(7, _mm256_srli_epi16::<4>(q), _mm256_srli_epi16::<3>(h));
        let summ = hsum_epi32(_mm256_madd_epi16(mins, load(ab.bsums.as_ptr() as *const u8)));
        out += ld_f16(b) * ab.d * hsum_epi32(acc) as f32 - ld_f16(b.add(2)) * ab.d * summ as f32;
    }
    out
}

/// Repacked low-bit weights × one token. Same integers and float order as [`dot_k`].
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_lut4(w: &[u8], a: &[BlockQ8K]) -> f32 {
    debug_assert!(w.len() >= a.len() * Lut4::BYTES);
    // a row has one table; the codes of Q3_K are its values + 4
    match w.get(4) {
        Some(4) => dot_lut4_with::<true>(w, a),
        _ => dot_lut4_with::<false>(w, a),
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_lut4_with<const DIRECT: bool>(w: &[u8], a: &[BlockQ8K]) -> f32 {
    let m4 = _mm256_set1_epi8(15);
    let picks = scale_picks();
    let table = &iq::LUT4_VALUES[w.get(4).map_or(0, |&t| t as usize)];
    let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr() as *const __m128i));
    let lut = _mm256_add_epi8(lut, _mm256_set1_epi8(Lut4::OFFSET));
    let mut out = 0.0f32;
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * Lut4::BYTES);
        prefetch(b, Lut4::BYTES);
        let y = ab.qs.as_ptr() as *const u8;
        let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(8) as *const __m128i));
        let mut acc = _mm256_setzero_si256();
        for h in 0..2 {
            let half = if h == 0 { _mm256_permute4x64_epi64::<0x44>(scales) } else { _mm256_permute4x64_epi64::<0xEE>(scales) };
            for j in 0..4 {
                let k = 4 * h + j;
                let q = load(b.add(24 + k / 2 * 32));
                let c = _mm256_and_si256(if j % 2 == 0 { q } else { _mm256_srli_epi16::<4>(q) }, m4);
                let v = if DIRECT { c } else { _mm256_shuffle_epi8(lut, c) };
                let p = _mm256_maddubs_epi16(v, load(y.add(32 * k)));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_shuffle_epi8(half, picks[j])));
            }
        }
        // take the offset out again
        let c = _mm256_madd_epi16(scales, load(ab.bsums.as_ptr() as *const u8));
        let c = if DIRECT { _mm256_slli_epi32::<2>(c) } else { _mm256_slli_epi32::<6>(c) };
        let s = hsum_epi32(_mm256_sub_epi32(acc, c));
        out += f32::from_le_bytes(*(b as *const [u8; 4])) * s as f32 * ab.d;
    }
    out
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q6_k(w: &[u8], a: &[BlockQ8K]) -> f32 {
    let m4 = _mm256_set1_epi8(0x0F);
    let m3 = _mm256_set1_epi8(3);
    let picks = scale_picks();
    let mut sum = 0.0f32;
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * 210);
        prefetch(b, 210);
        let d = ld_f16(b.add(208)) * ab.d;
        let scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(b.add(192) as *const __m128i));
        let mut acc = _mm256_setzero_si256();
        for n in 0..2 {
            let half = if n == 0 { _mm256_permute4x64_epi64::<0x44>(scales) } else { _mm256_permute4x64_epi64::<0xEE>(scales) };
            let ql = b.add(64 * n);
            let qh = _mm256_loadu_si256(b.add(128 + 32 * n) as *const __m256i);
            let ql0 = _mm256_loadu_si256(ql as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql.add(32) as *const __m256i);
            let v = [
                _mm256_or_si256(_mm256_and_si256(ql0, m4), _mm256_slli_epi16(_mm256_and_si256(qh, m3), 4)),
                _mm256_or_si256(_mm256_and_si256(ql1, m4), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 2), m3), 4)),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql0, 4), m4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 4), m3), 4),
                ),
                _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(ql1, 4), m4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qh, 6), m3), 4),
                ),
            ];
            let aq = ab.qs.as_ptr().add(128 * n);
            for (k, vk) in v.iter().enumerate() {
                let y = _mm256_loadu_si256(aq.add(32 * k) as *const __m256i);
                let p = _mm256_maddubs_epi16(*vk, y);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_shuffle_epi8(half, picks[k])));
            }
        }
        let corr = _mm256_madd_epi16(scales, load(ab.bsums.as_ptr() as *const u8));
        sum += d * hsum_epi32(_mm256_sub_epi32(acc, _mm256_slli_epi32::<5>(corr))) as f32;
    }
    sum
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn quantize_q8_0(x: &[f32], out: &mut [BlockQ8_0]) {
    let sign = _mm256_set1_ps(-0.0);
    for (bi, ob) in out.iter_mut().enumerate() {
        let p = x.as_ptr().add(bi * QK);
        let mut m = _mm256_setzero_ps();
        for k in 0..4 {
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(p.add(8 * k))));
        }
        let lo = _mm256_castps256_ps128(m);
        let hi = _mm256_extractf128_ps(m, 1);
        let s = _mm_max_ps(lo, hi);
        let s = _mm_max_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_max_ss(s, _mm_movehdup_ps(s));
        let amax = _mm_cvtss_f32(s);
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let vid = _mm256_set1_ps(id);
        let mut isum = _mm256_setzero_si256();
        for k in 0..4 {
            let q = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(p.add(8 * k)), vid));
            isum = _mm256_add_epi32(isum, q);
            let mut tmp = [0i32; 8];
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, q);
            for l in 0..8 {
                ob.qs[8 * k + l] = tmp[l].clamp(-127, 127) as i8;
            }
        }
        ob.d = d;
        ob.s = d * hsum_epi32(isum) as f32;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i + 8)), _mm256_loadu_ps(b.as_ptr().add(i + 8)), acc1);
        i += 16;
    }
    let mut s = hsum_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        s += a[i] * b[i];
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_f16_f32(a: &[u16], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut i = 0;
    while i + 16 <= n {
        let h0 = _mm256_cvtph_ps(_mm_loadu_si128(a.as_ptr().add(i) as *const __m128i));
        let h1 = _mm256_cvtph_ps(_mm_loadu_si128(a.as_ptr().add(i + 8) as *const __m128i));
        acc0 = _mm256_fmadd_ps(h0, _mm256_loadu_ps(b.as_ptr().add(i)), acc0);
        acc1 = _mm256_fmadd_ps(h1, _mm256_loadu_ps(b.as_ptr().add(i + 8)), acc1);
        i += 16;
    }
    let mut s = hsum_ps(_mm256_add_ps(acc0, acc1));
    while i < n {
        s += _cvtsh_ss(a[i]) * b[i];
        i += 1;
    }
    s
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn axpy_f16(y: &mut [f32], alpha: f32, x: &[u16]) {
    let n = x.len();
    let va = _mm256_set1_ps(alpha);
    let mut i = 0;
    while i + 8 <= n {
        let h = _mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().add(i) as *const __m128i));
        let p = y.as_mut_ptr().add(i);
        _mm256_storeu_ps(p, _mm256_fmadd_ps(h, va, _mm256_loadu_ps(p)));
        i += 8;
    }
    while i < n {
        y[i] += alpha * _cvtsh_ss(x[i]);
        i += 1;
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn f32_to_f16(src: &[f32], dst: &mut [u16]) {
    let n = src.len();
    let mut i = 0;
    while i + 8 <= n {
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(_mm256_loadu_ps(src.as_ptr().add(i)));
        _mm_storeu_si128(dst.as_mut_ptr().add(i) as *mut __m128i, h);
        i += 8;
    }
    while i < n {
        dst[i] = half::f16::from_f32(src[i]).to_bits();
        i += 1;
    }
}

// ---------------------------------------------------------------------------------------
// 4-token kernels (prompt processing): unpack each weight block once.
// ---------------------------------------------------------------------------------------

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot4_q8_0(w: &[u8], a: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    let mut acc = [_mm256_setzero_ps(); 4];
    for i in 0..a[0].len() {
        let b = w.as_ptr().add(i * 34);
        let x = _mm256_loadu_si256(b.add(2) as *const __m256i);
        let ax = _mm256_sign_epi8(x, x);
        let d = ld_f16(b);
        for t in 0..4 {
            let ab = a[t].get_unchecked(i);
            let y = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let dot = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(y, x));
            let s = _mm256_cvtepi32_ps(_mm256_madd_epi16(dot, _mm256_set1_epi16(1)));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * ab.d), s, acc[t]);
        }
    }
    [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot4_q4_0(w: &[u8], a: [&[BlockQ8_0]; 4]) -> [f32; 4] {
    let m4 = _mm256_set1_epi8(0x0F);
    let off = _mm256_set1_epi8(8);
    let mut acc = [_mm256_setzero_ps(); 4];
    for i in 0..a[0].len() {
        let b = w.as_ptr().add(i * 18);
        let q = _mm_loadu_si128(b.add(2) as *const __m128i);
        let x = _mm256_sub_epi8(_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), m4), off);
        let ax = _mm256_sign_epi8(x, x);
        let d = ld_f16(b);
        for t in 0..4 {
            let ab = a[t].get_unchecked(i);
            let y = _mm256_loadu_si256(ab.qs.as_ptr() as *const __m256i);
            let dot = _mm256_maddubs_epi16(ax, _mm256_sign_epi8(y, x));
            let s = _mm256_cvtepi32_ps(_mm256_madd_epi16(dot, _mm256_set1_epi16(1)));
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * ab.d), s, acc[t]);
        }
    }
    [hsum_ps(acc[0]), hsum_ps(acc[1]), hsum_ps(acc[2]), hsum_ps(acc[3])]
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot4_q4_k(w: &[u8], a: [&[BlockQ8K]; 4]) -> [f32; 4] {
    let m4 = _mm256_set1_epi8(0x0F);
    let mut out = [0.0f32; 4];
    for i in 0..a[0].len() {
        let b = w.as_ptr().add(i * 144);
        let d = ld_f16(b);
        let dmin = ld_f16(b.add(2));
        let (sc, mn) = unpack_k4_scales(std::slice::from_raw_parts(b.add(4), 12));
        let q = b.add(16);
        let mut acc = [_mm256_setzero_si256(); 4];
        for j in 0..4 {
            let v = _mm256_loadu_si256(q.add(32 * j) as *const __m256i);
            let lo = _mm256_and_si256(v, m4);
            let hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            let s_lo = _mm256_set1_epi16(sc[2 * j] as i16);
            let s_hi = _mm256_set1_epi16(sc[2 * j + 1] as i16);
            for t in 0..4 {
                let aq = a[t].get_unchecked(i).qs.as_ptr().add(64 * j);
                let plo = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, _mm256_loadu_si256(aq as *const __m256i)), s_lo);
                let phi = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, _mm256_loadu_si256(aq.add(32) as *const __m256i)), s_hi);
                acc[t] = _mm256_add_epi32(acc[t], _mm256_add_epi32(plo, phi));
            }
        }
        for t in 0..4 {
            let ab = a[t].get_unchecked(i);
            let mut summ = 0i32;
            for j in 0..8 {
                summ += (ab.bsums[2 * j] as i32 + ab.bsums[2 * j + 1] as i32) * mn[j] as i32;
            }
            out[t] += d * ab.d * hsum_epi32(acc[t]) as f32 - dmin * ab.d * summ as f32;
        }
    }
    out
}

// ---------------------------------------------------------------------------------------
// Generic 256-value kernels: Q2_K, Q3_K, Q5_K, Q6_K, IQ1-IQ4_XS and Lut4.
// ---------------------------------------------------------------------------------------

/// A decoded block: 8 vectors of 32 values plus `OFFSET`, a scale and (some formats) a min
/// per 16 values.
struct Decoded {
    v: [__m256i; 8],
    sc: [i16; 16],
    mn: Option<[i16; 16]>,
    d: f32,
    dmin: f32,
}

trait BlockK {
    const BYTES: usize;
    /// Can values be negative?
    const SIGNED: bool = true;
    /// Added to every value to make it unsigned.
    const OFFSET: i8;
    /// Sums of 8 products of (value + offset) and an activation fit int16.
    const SMALL: bool = false;
    unsafe fn decode(b: *const u8) -> Decoded;
}

/// The 16 scales of a Q3_K block as int8 (see [`reference::unpack_q3k_scales`]).
#[inline(always)]
unsafe fn q3k_scales(p: *const u8) -> __m128i {
    let m4 = _mm_set1_epi8(15);
    let low = _mm_loadl_epi64(p as *const __m128i);
    let low = _mm_unpacklo_epi64(_mm_and_si128(low, m4), _mm_and_si128(_mm_srli_epi16(low, 4), m4));
    let high = _mm_set1_epi32(std::ptr::read_unaligned(p.add(8) as *const i32));
    let high = _mm_and_si128(_mm_srlv_epi32(high, _mm_setr_epi32(0, 2, 4, 6)), _mm_set1_epi8(3));
    _mm_sub_epi8(_mm_or_si128(low, _mm_slli_epi16(high, 4)), _mm_set1_epi8(32))
}

/// Shuffles that spread int16 scales `2j` and `2j + 1` of 8 over the two halves of a vector.
#[inline(always)]
unsafe fn scale_picks() -> [__m256i; 4] {
    std::array::from_fn(|j| {
        let j = 4 * j as i16;
        _mm256_set_m128i(_mm_set1_epi16(0x0302 + 0x0101 * j), _mm_set1_epi16(0x0100 + 0x0101 * j))
    })
}

/// Q3_K × one token (generation), reading the weights as stored: at 3.4 bits each, less
/// memory traffic than any repacked form. Same integers and float order as [`dot_k`].
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q3_k(w: &[u8], a: &[BlockQ8K]) -> f32 {
    debug_assert!(w.len() >= a.len() * K3::BYTES);
    let (m3, m1) = (_mm256_set1_epi8(3), _mm256_set1_epi8(4));
    let picks = scale_picks();
    let mut out = 0.0f32;
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * K3::BYTES);
        prefetch(b, K3::BYTES);
        let y = ab.qs.as_ptr() as *const u8;
        let scales = _mm256_cvtepi8_epi16(q3k_scales(b.add(96)));
        let hm = load(b);
        let mut acc = _mm256_setzero_si256();
        // 32 values: two low bits from `$lo`, the third (moved to bit 2) from `$hi`
        macro_rules! add {
            ($half:ident, $j:literal, $k:expr, $lo:expr, $hi:expr) => {
                let v = _mm256_or_si256(_mm256_and_si256($lo, m3), _mm256_and_si256($hi, m1));
                let p = _mm256_maddubs_epi16(v, load(y.add(32 * $k)));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p, _mm256_shuffle_epi8($half, picks[$j])));
            };
        }
        let (q, half) = (load(b.add(32)), _mm256_permute4x64_epi64::<0x44>(scales));
        add!(half, 0, 0, q, _mm256_slli_epi16::<2>(hm));
        add!(half, 1, 1, _mm256_srli_epi16::<2>(q), _mm256_slli_epi16::<1>(hm));
        add!(half, 2, 2, _mm256_srli_epi16::<4>(q), hm);
        add!(half, 3, 3, _mm256_srli_epi16::<6>(q), _mm256_srli_epi16::<1>(hm));
        let (q, half) = (load(b.add(64)), _mm256_permute4x64_epi64::<0xEE>(scales));
        add!(half, 0, 4, q, _mm256_srli_epi16::<2>(hm));
        add!(half, 1, 5, _mm256_srli_epi16::<2>(q), _mm256_srli_epi16::<3>(hm));
        add!(half, 2, 6, _mm256_srli_epi16::<4>(q), _mm256_srli_epi16::<4>(hm));
        add!(half, 3, 7, _mm256_srli_epi16::<6>(q), _mm256_srli_epi16::<5>(hm));
        // the values above are 4 too large
        let sums = load(ab.bsums.as_ptr() as *const u8);
        let s = hsum_epi32(_mm256_sub_epi32(acc, _mm256_slli_epi32::<2>(_mm256_madd_epi16(scales, sums))));
        out += ld_f16(b.add(108)) * s as f32 * ab.d;
    }
    out
}

struct K2;
struct K3;
struct K4;
struct K5;
struct K6;
struct Lut4;
struct Iq4Xs;
/// Codebook formats, by ggml type id.
struct Iq<const ID: u32>;

#[inline(always)]
unsafe fn load(p: *const u8) -> __m256i {
    _mm256_loadu_si256(p as *const __m256i)
}

/// Shift every byte right by `n` bits and keep the bits in `mask`.
#[inline(always)]
unsafe fn bits(v: __m256i, n: usize, mask: __m256i) -> __m256i {
    _mm256_and_si256(_mm256_srl_epi16(v, _mm_cvtsi32_si128(n as i32)), mask)
}

impl BlockK for K2 {
    const BYTES: usize = 84;
    const OFFSET: i8 = 0;
    const SMALL: bool = true;
    const SIGNED: bool = false;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let m3 = _mm256_set1_epi8(3);
        let mut v = [_mm256_setzero_si256(); 8];
        for (k, v) in v.iter_mut().enumerate() {
            *v = bits(load(b.add(16 + k / 4 * 32)), 2 * (k % 4), m3);
        }
        Decoded {
            v,
            sc: std::array::from_fn(|k| (*b.add(k) & 15) as i16),
            mn: Some(std::array::from_fn(|k| (*b.add(k) >> 4) as i16)),
            d: ld_f16(b.add(80)),
            dmin: ld_f16(b.add(82)),
        }
    }
}

impl BlockK for K3 {
    const BYTES: usize = 110;
    const OFFSET: i8 = 4;
    const SMALL: bool = true;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let (m1, m3) = (_mm256_set1_epi8(1), _mm256_set1_epi8(3));
        let hm = load(b);
        let mut v = [_mm256_setzero_si256(); 8];
        for (k, v) in v.iter_mut().enumerate() {
            let lo = bits(load(b.add(32 + k / 4 * 32)), 2 * (k % 4), m3);
            let hi = _mm256_slli_epi16(bits(hm, k, m1), 2);
            *v = _mm256_or_si256(lo, hi);
        }
        let sc = std::mem::transmute::<__m256i, [i16; 16]>(_mm256_cvtepi8_epi16(q3k_scales(b.add(96))));
        Decoded { v, sc, mn: None, d: ld_f16(b.add(108)), dmin: 0.0 }
    }
}

impl BlockK for K4 {
    const BYTES: usize = 144;
    const OFFSET: i8 = 0;
    const SMALL: bool = true;
    const SIGNED: bool = false;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let m4 = _mm256_set1_epi8(15);
        let mut v = [_mm256_setzero_si256(); 8];
        for (k, v) in v.iter_mut().enumerate() {
            *v = bits(load(b.add(16 + k / 2 * 32)), 4 * (k % 2), m4);
        }
        let (sc, mn) = unpack_k4_scales(std::slice::from_raw_parts(b.add(4), 12));
        Decoded {
            v,
            sc: std::array::from_fn(|k| sc[k / 2] as i16),
            mn: Some(std::array::from_fn(|k| mn[k / 2] as i16)),
            d: ld_f16(b),
            dmin: ld_f16(b.add(2)),
        }
    }
}

impl BlockK for K5 {
    const BYTES: usize = 176;
    const OFFSET: i8 = 0;
    const SMALL: bool = true;
    const SIGNED: bool = false;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let (m1, m4) = (_mm256_set1_epi8(1), _mm256_set1_epi8(15));
        let qh = load(b.add(16));
        let mut v = [_mm256_setzero_si256(); 8];
        for (k, v) in v.iter_mut().enumerate() {
            let lo = bits(load(b.add(48 + k / 2 * 32)), 4 * (k % 2), m4);
            *v = _mm256_or_si256(lo, _mm256_slli_epi16(bits(qh, k, m1), 4));
        }
        let (sc, mn) = unpack_k4_scales(std::slice::from_raw_parts(b.add(4), 12));
        Decoded {
            v,
            sc: std::array::from_fn(|k| sc[k / 2] as i16),
            mn: Some(std::array::from_fn(|k| mn[k / 2] as i16)),
            d: ld_f16(b),
            dmin: ld_f16(b.add(2)),
        }
    }
}

impl BlockK for K6 {
    const BYTES: usize = 210;
    const OFFSET: i8 = 32;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let (m3, m4) = (_mm256_set1_epi8(3), _mm256_set1_epi8(15));
        let mut v = [_mm256_setzero_si256(); 8];
        for (k, v) in v.iter_mut().enumerate() {
            let (n, j) = (k / 4, k % 4);
            let lo = bits(load(b.add(64 * n + 32 * (j % 2))), 4 * (j / 2), m4);
            let hi = bits(load(b.add(128 + 32 * n)), 2 * j, m3);
            *v = _mm256_or_si256(lo, _mm256_slli_epi16(hi, 4));
        }
        let sc = std::array::from_fn(|k| *(b.add(192 + k) as *const i8) as i16);
        Decoded { v, sc, mn: None, d: ld_f16(b.add(208)), dmin: 0.0 }
    }
}

impl BlockK for Lut4 {
    const BYTES: usize = iq::LUT4_BYTES;
    const OFFSET: i8 = 64;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let table = &iq::LUT4_VALUES[*b.add(4) as usize];
        let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(table.as_ptr() as *const __m128i));
        let lut = _mm256_add_epi8(lut, _mm256_set1_epi8(Self::OFFSET));
        let m4 = _mm256_set1_epi8(15);
        let mut v = [_mm256_setzero_si256(); 8];
        for (k, v) in v.iter_mut().enumerate() {
            *v = _mm256_shuffle_epi8(lut, bits(load(b.add(24 + k / 2 * 32)), 4 * (k % 2), m4));
        }
        let sc = std::array::from_fn(|k| *(b.add(8 + k) as *const i8) as i16);
        Decoded { v, sc, mn: None, d: f32::from_le_bytes(*(b as *const [u8; 4])), dmin: 0.0 }
    }
}

/// 32 IQ4 values from 16 bytes: low nibbles first.
#[inline(always)]
unsafe fn iq4_unpack(p: *const u8) -> __m256i {
    let lut = _mm256_broadcastsi128_si256(_mm_loadu_si128(iq::IQ4_VALUES.as_ptr() as *const __m128i));
    let q = _mm_loadu_si128(p as *const __m128i);
    let both = _mm256_set_m128i(_mm_srli_epi16(q, 4), q);
    _mm256_shuffle_epi8(lut, _mm256_and_si256(both, _mm256_set1_epi8(15)))
}

impl BlockK for Iq4Xs {
    const BYTES: usize = 136;
    const OFFSET: i8 = -128; // + 128, modulo 256
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> Decoded {
        let mut v = [_mm256_setzero_si256(); 8];
        for (k, v) in v.iter_mut().enumerate() {
            *v = _mm256_add_epi8(iq4_unpack(b.add(8 + 16 * k)), _mm256_set1_epi8(Self::OFFSET));
        }
        let sc = iq::iq4_xs_scales(std::slice::from_raw_parts(b, Self::BYTES));
        Decoded { v, sc: sc.map(|s| s as i16), mn: None, d: ld_f16(b), dmin: 0.0 }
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
    const OFFSET: i8 = 64;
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
        // all lookups first: loading 32 bytes right after storing them in parts stalls
        let (mut mag, mut neg) = ([0u64; 32], [0u8; 32]);
        for i in 0..32 {
            mag[i] = r.mag(b, i);
            neg[i] = r.sign_bits(b, i);
        }
        let spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let mut v = [_mm256_setzero_si256(); 8];
        for (k, v) in v.iter_mut().enumerate() {
            let n = _mm256_set1_epi32(std::ptr::read_unaligned(neg.as_ptr().add(4 * k) as *const i32));
            let s = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(n, spread), bit), bit);
            let m = _mm256_xor_si256(load(mag.as_ptr().add(4 * k) as *const u8), s);
            *v = _mm256_add_epi8(_mm256_sub_epi8(m, s), _mm256_set1_epi8(Self::OFFSET));
        }
        let (sc, d) = r.scales(b);
        Decoded { v, sc: sc.map(|s| s as i16), mn: None, d, dmin: 0.0 }
    }
}

/// One weight row × `N` tokens. Sums of two products fit int16 when values plus offset are at
/// most 129; the activation sums take the offset out again. IQ4 has larger values and moves
/// the signs to the activations instead.
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_k<B: BlockK, const N: usize>(w: &[u8], a: [&[BlockQ8K]; N]) -> [f32; N] {
    debug_assert!(w.len() >= a[0].len() * B::BYTES);
    let large = B::OFFSET == -128;
    // picks scale 2k of 8 for the low and 2k+1 for the high half of a vector
    let (pick, two) = (_mm256_set_m128i(_mm_set1_epi16(0x0302), _mm_set1_epi16(0x0100)), _mm256_set1_epi8(4));
    let mut out = [0.0f32; N];
    for i in 0..a[0].len() {
        if N == 1 {
            prefetch(w.as_ptr().add(i * B::BYTES), B::BYTES);
        }
        let r = B::decode(w.as_ptr().add(i * B::BYTES));
        let scales = load(r.sc.as_ptr() as *const u8);
        let mut acc = [_mm256_setzero_si256(); N];
        for h in 0..2 {
            let half = if h == 0 { _mm256_permute4x64_epi64::<0x44>(scales) } else { _mm256_permute4x64_epi64::<0xEE>(scales) };
            let mut pick = pick;
            for k in 4 * h..4 * h + 4 {
                let sc = _mm256_shuffle_epi8(half, pick);
                pick = _mm256_add_epi8(pick, two);
                let x = if large { _mm256_xor_si256(r.v[k], _mm256_set1_epi8(-128)) } else { r.v[k] };
                let ax = if large { _mm256_abs_epi8(x) } else { x };
                for t in 0..N {
                    let y = load(a[t].get_unchecked(i).qs.as_ptr().add(32 * k) as *const u8);
                    let y = if large { _mm256_sign_epi8(y, x) } else { y };
                    acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(_mm256_maddubs_epi16(ax, y), sc));
                }
            }
        }
        for t in 0..N {
            let ab = a[t].get_unchecked(i);
            let sums = load(ab.bsums.as_ptr() as *const u8);
            let mut s = hsum_epi32(acc[t]);
            if B::SIGNED && !large {
                s -= B::OFFSET as i32 * hsum_epi32(_mm256_madd_epi16(scales, sums));
            }
            let mut f = r.d * s as f32;
            if let Some(m) = &r.mn {
                f -= r.dmin * hsum_epi32(_mm256_madd_epi16(load(m.as_ptr() as *const u8), sums)) as f32;
            }
            out[t] += f * ab.d;
        }
    }
    out
}

/// One row of a 256-value type × `N` tokens.
pub unsafe fn dot_low_bit<const N: usize>(ty: GgmlType, w: &[u8], a: [&[BlockQ8K]; N]) -> [f32; N] {
    match ty {
        GgmlType::Q2_K => dot_k::<K2, N>(w, a),
        GgmlType::Q3_K => dot_k::<K3, N>(w, a),
        GgmlType::Q5_K => dot_k::<K5, N>(w, a),
        GgmlType::Q6_K => dot_k::<K6, N>(w, a),
        GgmlType::Lut4 => dot_k::<Lut4, N>(w, a),
        GgmlType::IQ4_XS => dot_k::<Iq4Xs, N>(w, a),
        GgmlType::IQ2_XXS => dot_k::<Iq<16>, N>(w, a),
        GgmlType::IQ2_XS => dot_k::<Iq<17>, N>(w, a),
        GgmlType::IQ3_XXS => dot_k::<Iq<18>, N>(w, a),
        GgmlType::IQ1_S => dot_k::<Iq<19>, N>(w, a),
        GgmlType::IQ3_S => dot_k::<Iq<21>, N>(w, a),
        GgmlType::IQ2_S => dot_k::<Iq<22>, N>(w, a),
        GgmlType::IQ1_M => dot_k::<Iq<29>, N>(w, a),
        t => unreachable!("no 256-value kernel for {t:?}"),
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_iq4_nl(w: &[u8], a: &[BlockQ8_0]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * 18);
        let y = load(ab.qs.as_ptr() as *const u8);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(ld_f16(b) * ab.d), mul_sum_i8(iq4_unpack(b.add(2)), y), acc);
    }
    hsum_ps(acc)
}

#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn dot_q5_0(w: &[u8], a: &[BlockQ8_0]) -> f32 {
    let mut acc = _mm256_setzero_ps();
    // byte k of the high-bit word goes to values 8k .. 8k+7, bit j of it to value 8k+j
    let spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
    for (i, ab) in a.iter().enumerate() {
        let b = w.as_ptr().add(i * 22);
        let qh = _mm256_set1_epi32(std::ptr::read_unaligned(b.add(2) as *const i32));
        let set = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(qh, spread), bit), bit);
        let q = _mm_loadu_si128(b.add(6) as *const __m128i);
        let lo = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), _mm256_set1_epi8(15));
        // value = low + 16 * high - 16: subtract 16 where the high bit is clear
        let x = _mm256_sub_epi8(lo, _mm256_andnot_si256(set, _mm256_set1_epi8(16)));
        let y = load(ab.qs.as_ptr() as *const u8);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(ld_f16(b) * ab.d), mul_sum_i8(x, y), acc);
    }
    hsum_ps(acc)
}

/// Quantize activations for the 256-value kernels.
#[target_feature(enable = "avx2,fma,f16c")]
pub unsafe fn quantize_q8_k(x: &[f32], out: &mut [BlockQ8K]) {
    let sign = _mm256_set1_ps(-0.0);
    for (x, o) in x.chunks_exact(QK_K).zip(out) {
        let mut m = _mm256_setzero_ps();
        for k in 0..QK_K / 8 {
            m = _mm256_max_ps(m, _mm256_andnot_ps(sign, _mm256_loadu_ps(x.as_ptr().add(8 * k))));
        }
        let mut t = [0.0f32; 8];
        _mm256_storeu_ps(t.as_mut_ptr(), m);
        let amax = t.iter().copied().fold(0.0, f32::max);
        if amax == 0.0 {
            *o = BlockQ8K::default();
            continue;
        }
        // the sign of the scale does not matter for the product
        let scale = _mm256_set1_ps(127.0 / amax);
        for k in 0..QK_K / 32 {
            let q = |j: usize| _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(x.as_ptr().add(32 * k + 8 * j)), scale));
            let p = _mm256_packs_epi16(_mm256_packs_epi32(q(0), q(1)), _mm256_packs_epi32(q(2), q(3)));
            // the packs work per 128-bit lane: restore the order of the 4-byte groups
            let p = _mm256_permutevar8x32_epi32(p, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
            _mm256_storeu_si256(o.qs.as_mut_ptr().add(32 * k) as *mut __m256i, p);
            // sums of 16 bytes: pairs to int16, then to int32, then across
            let s = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1), p), _mm256_set1_epi16(1));
            let s = _mm256_hadd_epi32(s, s);
            let s = _mm256_hadd_epi32(s, s);
            o.bsums[2 * k] = _mm256_extract_epi32::<0>(s) as i16;
            o.bsums[2 * k + 1] = _mm256_extract_epi32::<4>(s) as i16;
        }
        o.d = amax / 127.0;
    }
}

// ---------------------------------------------------------------------------------------
// 8-token tiles (prompt processing). Four weights are repeated for all tokens and multiplied
// with four activations of each, so the sums of a group of 16 weights are scaled once for 8
// tokens. Weights are made unsigned by an offset, which the activation sums take out again.
// ---------------------------------------------------------------------------------------

/// Plain AVX2, and the two encodings of `VPDPBUSD` (laptops since Alder Lake; servers and
/// laptops since Ice Lake and Zen 4).
pub const AVX2: u8 = 0;
pub const AVX_VNNI: u8 = 1;
pub const AVX512_VNNI: u8 = 2;

/// `acc + u · y` over groups of four bytes, `u` unsigned. As assembly because the intrinsics
/// need a newer compiler than the rest of the crate.
#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dpbusd<const V: u8>(acc: __m256i, u: __m256i, y: *const i8) -> __m256i {
    let mut acc = acc;
    if V == AVX_VNNI {
        std::arch::asm!("{{vex}} vpdpbusd {a}, {u}, ymmword ptr [{y}]", a = inout(ymm_reg) acc, u = in(ymm_reg) u, y = in(reg) y,
            options(pure, readonly, nostack, preserves_flags));
    } else {
        std::arch::asm!("{{evex}} vpdpbusd {a}, {u}, ymmword ptr [{y}]", a = inout(ymm_reg) acc, u = in(ymm_reg) u, y = in(reg) y,
            options(pure, readonly, nostack, preserves_flags));
    }
    acc
}

/// One weight row × `8 M` tokens; the same numbers as [`dot_k`].
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn oct_k<B: BlockK, const V: u8, const M: usize>(w: &[u8], a: [&[OctQ8K]; M]) -> [[f32; 8]; M] {
    debug_assert!(w.len() >= a[0].len() * B::BYTES);
    let mut out = [_mm256_setzero_ps(); M];
    for i in 0..a[0].len() {
        let r = B::decode(w.as_ptr().add(i * B::BYTES));
        let u = r.v.as_ptr() as *const i32;
        let mut sum = [_mm256_setzero_si256(); M];
        for j in 0..16 {
            let mut part = [_mm256_setzero_si256(); M];
            let sc16 = _mm256_set1_epi16(r.sc[j]);
            for g in 4 * j..4 * j + 4 {
                let x = _mm256_set1_epi32(*u.add(g));
                for t in 0..M {
                    let y = a[t].get_unchecked(i).qs.as_ptr().add(32 * g);
                    if V != AVX2 {
                        part[t] = dpbusd::<V>(part[t], x, y);
                    } else {
                        let p = _mm256_maddubs_epi16(x, load(y as *const u8));
                        if B::SMALL {
                            part[t] = _mm256_add_epi16(part[t], p);
                        } else {
                            sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(p, sc16));
                        }
                    }
                }
            }
            for t in 0..M {
                if V != AVX2 {
                    sum[t] = _mm256_add_epi32(sum[t], _mm256_mullo_epi32(part[t], _mm256_set1_epi32(r.sc[j] as i32)));
                } else if B::SMALL {
                    sum[t] = _mm256_add_epi32(sum[t], _mm256_madd_epi16(part[t], sc16));
                }
            }
        }
        // what the offset added, or the mins of the unsigned formats
        let c = r.mn.as_ref().unwrap_or(&r.sc);
        let mut corr = [_mm256_setzero_si256(); M];
        for p in 0..8 {
            let c = _mm256_set1_epi32(std::ptr::read_unaligned(c.as_ptr().add(2 * p) as *const i32));
            for t in 0..M {
                let s = load(a[t].get_unchecked(i).sums.as_ptr().add(16 * p) as *const u8);
                corr[t] = _mm256_add_epi32(corr[t], _mm256_madd_epi16(s, c));
            }
        }
        for t in 0..M {
            let mut s = sum[t];
            if B::SIGNED {
                s = _mm256_sub_epi32(s, _mm256_mullo_epi32(corr[t], _mm256_set1_epi32(B::OFFSET as u8 as i32)));
            }
            let mut f = _mm256_mul_ps(_mm256_set1_ps(r.d), _mm256_cvtepi32_ps(s));
            if r.mn.is_some() {
                f = _mm256_sub_ps(f, _mm256_mul_ps(_mm256_set1_ps(r.dmin), _mm256_cvtepi32_ps(corr[t])));
            }
            out[t] = _mm256_add_ps(out[t], _mm256_mul_ps(f, _mm256_loadu_ps(a[t].get_unchecked(i).d.as_ptr())));
        }
    }
    std::mem::transmute_copy(&out)
}

/// A block of 32 weights: values made unsigned by `OFFSET`, and their scale.
trait Block32 {
    const BYTES: usize;
    const OFFSET: i32;
    /// Sums of 16 products fit int16.
    const SMALL: bool = false;
    unsafe fn decode(b: *const u8) -> __m256i;
}

struct B8;
struct B4;
struct B5;
struct BNl;

impl Block32 for B8 {
    const BYTES: usize = 34;
    const OFFSET: i32 = 128;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> __m256i {
        _mm256_add_epi8(load(b.add(2)), _mm256_set1_epi8(-128))
    }
}

impl Block32 for B4 {
    const BYTES: usize = 18;
    const OFFSET: i32 = 8;
    const SMALL: bool = true;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> __m256i {
        let q = _mm_loadu_si128(b.add(2) as *const __m128i);
        _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), _mm256_set1_epi8(15))
    }
}

impl Block32 for B5 {
    const BYTES: usize = 22;
    const OFFSET: i32 = 16;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> __m256i {
        let spread = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
        let bit = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
        let qh = _mm256_set1_epi32(std::ptr::read_unaligned(b.add(2) as *const i32));
        let set = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(qh, spread), bit), bit);
        let q = _mm_loadu_si128(b.add(6) as *const __m128i);
        let lo = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q, 4), q), _mm256_set1_epi8(15));
        _mm256_or_si256(lo, _mm256_and_si256(set, _mm256_set1_epi8(16)))
    }
}

impl Block32 for BNl {
    const BYTES: usize = 18;
    const OFFSET: i32 = 128;
    #[inline(always)]
    unsafe fn decode(b: *const u8) -> __m256i {
        _mm256_add_epi8(iq4_unpack(b.add(2)), _mm256_set1_epi8(-128))
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn oct_32<B: Block32, const V: u8, const M: usize>(w: &[u8], a: [&[OctQ8_0]; M]) -> [[f32; 8]; M] {
    debug_assert!(w.len() >= a[0].len() * B::BYTES);
    let ones = _mm256_set1_epi16(1);
    let mut out = [_mm256_setzero_ps(); M];
    for i in 0..a[0].len() {
        let b = w.as_ptr().add(i * B::BYTES);
        let u = [B::decode(b)];
        let u = u.as_ptr() as *const i32;
        let mut sum = [_mm256_setzero_si256(); M];
        for g in 0..8 {
            let x = _mm256_set1_epi32(*u.add(g));
            for t in 0..M {
                let y = a[t].get_unchecked(i).qs.as_ptr().add(32 * g);
                sum[t] = if V != AVX2 {
                    dpbusd::<V>(sum[t], x, y)
                } else {
                    let p = _mm256_maddubs_epi16(x, load(y as *const u8));
                    if B::SMALL {
                        _mm256_add_epi16(sum[t], p)
                    } else {
                        _mm256_add_epi32(sum[t], _mm256_madd_epi16(p, ones))
                    }
                };
            }
        }
        let d = _mm256_set1_ps(ld_f16(b));
        for t in 0..M {
            let ab = a[t].get_unchecked(i);
            let s = if V == AVX2 && B::SMALL { _mm256_madd_epi16(sum[t], ones) } else { sum[t] };
            let s = _mm256_sub_epi32(s, _mm256_mullo_epi32(load(ab.sums.as_ptr() as *const u8), _mm256_set1_epi32(B::OFFSET)));
            out[t] = _mm256_fmadd_ps(_mm256_mul_ps(d, _mm256_loadu_ps(ab.d.as_ptr())), _mm256_cvtepi32_ps(s), out[t]);
        }
    }
    std::mem::transmute_copy(&out)
}

/// Does an 8-token tile exist for this type? Without VNNI, products of large values
/// saturate, so those types keep the 4-token kernels.
pub fn has_oct(ty: GgmlType, vnni: u8) -> bool {
    use GgmlType::*;
    match ty {
        Q8_0 | IQ4_NL | IQ4_XS => vnni != AVX2,
        Q4_0 | Q5_0 | Q2_K | Q3_K | Q4_K | Q5_K | Q6_K | Lut4 => true,
        _ => iq::can_repack(ty),
    }
}

/// One row × `8 M` tokens, for the types of [`has_oct`] with 256-value blocks.
pub unsafe fn oct_q8k<const V: u8, const M: usize>(ty: GgmlType, w: &[u8], a: [&[OctQ8K]; M]) -> [[f32; 8]; M] {
    match ty {
        GgmlType::Q2_K => oct_k::<K2, V, M>(w, a),
        GgmlType::Q3_K => oct_k::<K3, V, M>(w, a),
        GgmlType::Q4_K => oct_k::<K4, V, M>(w, a),
        GgmlType::Q5_K => oct_k::<K5, V, M>(w, a),
        GgmlType::Q6_K => oct_k::<K6, V, M>(w, a),
        GgmlType::Lut4 => oct_k::<Lut4, V, M>(w, a),
        GgmlType::IQ4_XS => oct_k::<Iq4Xs, V, M>(w, a),
        GgmlType::IQ2_XXS => oct_k::<Iq<16>, V, M>(w, a),
        GgmlType::IQ2_XS => oct_k::<Iq<17>, V, M>(w, a),
        GgmlType::IQ3_XXS => oct_k::<Iq<18>, V, M>(w, a),
        GgmlType::IQ1_S => oct_k::<Iq<19>, V, M>(w, a),
        GgmlType::IQ3_S => oct_k::<Iq<21>, V, M>(w, a),
        GgmlType::IQ2_S => oct_k::<Iq<22>, V, M>(w, a),
        GgmlType::IQ1_M => oct_k::<Iq<29>, V, M>(w, a),
        t => unreachable!("no 8-token tile for {t:?}"),
    }
}

/// One row × `8 M` tokens, for the types of [`has_oct`] with 32-value blocks.
pub unsafe fn oct_q8_0<const V: u8, const M: usize>(ty: GgmlType, w: &[u8], a: [&[OctQ8_0]; M]) -> [[f32; 8]; M] {
    match ty {
        GgmlType::Q8_0 => oct_32::<B8, V, M>(w, a),
        GgmlType::Q4_0 => oct_32::<B4, V, M>(w, a),
        GgmlType::Q5_0 => oct_32::<B5, V, M>(w, a),
        GgmlType::IQ4_NL => oct_32::<BNl, V, M>(w, a),
        t => unreachable!("no 8-token tile for {t:?}"),
    }
}
