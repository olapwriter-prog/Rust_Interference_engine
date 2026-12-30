//! Compute kernels with runtime CPU feature dispatch.
//!
//! * aarch64 (all current phones): NEON baseline, `SDOT` (Armv8.2 dotprod — Cortex-A55/A75
//!   and newer, every Apple A-series since A11) and `SMMLA` (Armv8.6 i8mm — Cortex-X2/A710
//!   and newer, Snapdragon 8 Gen 1+, Dimensity 9000+, Tensor G2+, Apple A15+) are detected
//!   at runtime so a single binary runs optimally on old and new devices.
//! * x86_64: AVX2+FMA+F16C (Intel since Haswell 2013, AMD since Excavator / Zen), VNNI for
//!   prompts where present, and SSSE3 for the CPUs before AVX2 (2010–2013 Westmere / Sandy
//!   Bridge / Ivy Bridge Xeons, Opteron 4100/6100 and Bulldozer / Piledriver).
//! * Everything else: portable scalar code.

#[cfg(target_arch = "x86_64")]
pub(crate) mod avx2;
pub mod matmul;
#[cfg(target_arch = "aarch64")]
pub(crate) mod neon;
#[cfg(target_arch = "x86_64")]
pub(crate) mod ssse3;

use crate::quant::{reference, BlockQ8K, BlockQ8_0, GgmlType, OctQ8K, OctQ8_0, PairQ8K, PairQ8_0, QK, QK_K};
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, Default)]
pub struct CpuFeatures {
    pub neon: bool,
    pub dotprod: bool,
    pub i8mm: bool,
    pub fp16: bool,
    pub sve: bool,
    pub sme: bool,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
    /// `pmaddubsw` & co (every x86_64 server CPU since 2010; Intel since 2006).
    pub ssse3: bool,
    /// `VPDPBUSD` with 256-bit registers: in the AVX-512 and in the plain AVX encoding
    pub avx512_vnni: bool,
    pub avx_vnni: bool,
}

impl CpuFeatures {
    fn detect() -> Self {
        let mut f = CpuFeatures::default();
        #[cfg(target_arch = "aarch64")]
        {
            f.neon = std::arch::is_aarch64_feature_detected!("neon");
            f.dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
            f.i8mm = std::arch::is_aarch64_feature_detected!("i8mm");
            f.fp16 = std::arch::is_aarch64_feature_detected!("fp16");
            f.sve = std::arch::is_aarch64_feature_detected!("sve");
            f.sme = false; // detection not yet stable in Rust
        }
        #[cfg(target_arch = "x86_64")]
        {
            f.avx2 = is_x86_feature_detected!("avx2");
            f.fma = is_x86_feature_detected!("fma");
            f.f16c = is_x86_feature_detected!("f16c");
            f.ssse3 = is_x86_feature_detected!("ssse3");
            f.avx512_vnni = is_x86_feature_detected!("avx512vnni") && is_x86_feature_detected!("avx512vl");
            // CPUID leaf 7, subleaf 1, EAX bit 4 (the detection macro needs a newer compiler)
            #[allow(unused_unsafe)]
            let leaf = |l, s| unsafe { std::arch::x86_64::__cpuid_count(l, s) };
            f.avx_vnni = f.avx2 && leaf(0, 0).eax >= 7 && leaf(7, 0).eax >= 1 && leaf(7, 1).eax >> 4 & 1 == 1;
        }
        // Allow forcing slower paths for testing / A-B benchmarking.
        if let Ok(v) = std::env::var("RIE_DISABLE") {
            for flag in v.split(',') {
                match flag.trim() {
                    "dotprod" => f.dotprod = false,
                    "i8mm" => f.i8mm = false,
                    "neon" => {
                        f.neon = false;
                        f.dotprod = false;
                        f.i8mm = false;
                    }
                    "avx2" => f.avx2 = false,
                    "ssse3" => f.ssse3 = false,
                    "avx512" => f.avx512_vnni = false,
                    "vnni" => {
                        f.avx512_vnni = false;
                        f.avx_vnni = false;
                    }
                    "simd" => {
                        f.neon = false;
                        f.dotprod = false;
                        f.i8mm = false;
                        f.avx2 = false;
                        f.ssse3 = false;
                    }
                    _ => {}
                }
            }
        }
        f
    }

    #[inline]
    pub fn get() -> &'static CpuFeatures {
        static F: OnceLock<CpuFeatures> = OnceLock::new();
        F.get_or_init(CpuFeatures::detect)
    }

    #[inline]
    pub(crate) fn x86_simd(&self) -> bool {
        self.avx2 && self.fma && self.f16c
    }

    /// The SSSE3 int8 kernels: x86 CPUs without the AVX2 set.
    #[inline]
    pub(crate) fn x86_ssse3(&self) -> bool {
        self.ssse3 && !self.x86_simd()
    }

    pub fn describe(&self) -> String {
        let mut v = Vec::new();
        for (on, name) in [
            (self.neon, "NEON"),
            (self.dotprod, "DOTPROD"),
            (self.i8mm, "I8MM"),
            (self.fp16, "FP16"),
            (self.sve, "SVE"),
            (self.sme, "SME"),
            (self.avx2, "AVX2"),
            (self.fma, "FMA"),
            (self.f16c, "F16C"),
            (self.ssse3, "SSSE3"),
            (self.avx512_vnni, "AVX512-VNNI"),
            (self.avx_vnni, "AVX-VNNI"),
        ] {
            if on {
                v.push(name);
            }
        }
        if v.is_empty() {
            "scalar".into()
        } else {
            v.join(" ")
        }
    }

    /// Name of the int8 kernel family that will be used.
    pub fn kernel_name(&self) -> &'static str {
        if self.i8mm && self.dotprod {
            "neon-i8mm"
        } else if self.dotprod {
            "neon-dotprod"
        } else if self.neon {
            "neon"
        } else if self.x86_simd() && (self.avx512_vnni || self.avx_vnni) {
            "avx2-vnni"
        } else if self.x86_simd() {
            "avx2"
        } else if self.ssse3 {
            "ssse3"
        } else {
            "scalar"
        }
    }
}

/// Quantized activation row in whichever format the weight type needs.
#[derive(Clone, Copy)]
pub enum ActRow<'a> {
    F32(&'a [f32]),
    Q8_0(&'a [BlockQ8_0]),
    Q8K(&'a [BlockQ8K]),
}

/// Dot product of one weight row (`n` elements, raw ggml blocks) with an activation row.
#[inline]
pub fn vec_dot(ty: GgmlType, w: &[u8], a: ActRow<'_>, n: usize) -> f32 {
    let f = CpuFeatures::get();
    match (ty, a) {
        (GgmlType::F32, ActRow::F32(x)) => dot_f32_bytes(w, x, n),
        (GgmlType::F16, ActRow::F32(x)) => dot_f16_f32(as_u16(w, n), &x[..n]),
        (GgmlType::BF16, ActRow::F32(x)) => {
            let w = as_u16(w, n);
            let mut s = 0.0f32;
            for i in 0..n {
                s += f32::from_bits((w[i] as u32) << 16) * x[i];
            }
            s
        }
        (GgmlType::F8_E4M3, ActRow::F32(x)) => {
            let lut = crate::quant::fp8_e4m3_table();
            w[..n].iter().zip(&x[..n]).map(|(&b, &v)| lut[b as usize] * v).sum()
        }
        (GgmlType::Q8_0, ActRow::Q8_0(a)) => {
            let a = &a[..n / QK];
            #[cfg(target_arch = "aarch64")]
            if f.neon {
                return unsafe { neon::dot_q8_0(f, w, a) };
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_simd() {
                return unsafe { avx2::dot_q8_0(w, a) };
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_ssse3() {
                return unsafe { ssse3::dot_q8_0(w, a) };
            }
            reference::vec_dot_q8_0(w, a)
        }
        (GgmlType::Q4_0, ActRow::Q8_0(a)) => {
            let a = &a[..n / QK];
            #[cfg(target_arch = "aarch64")]
            if f.neon {
                return unsafe { neon::dot_q4_0(f, w, a) };
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_simd() {
                return unsafe { avx2::dot_q4_0(w, a) };
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_ssse3() {
                return unsafe { ssse3::dot_q4_0(w, a) };
            }
            reference::vec_dot_q4_0(w, a)
        }
        (GgmlType::Q4_1, ActRow::Q8_0(a)) => {
            let a = &a[..n / QK];
            #[cfg(target_arch = "aarch64")]
            if f.neon {
                return unsafe { neon::dot_q4_1(f, w, a) };
            }
            reference::vec_dot_q4_1(w, a)
        }
        (GgmlType::Q5_0, ActRow::Q8_0(a)) => {
            let a = &a[..n / QK];
            #[cfg(target_arch = "aarch64")]
            if f.neon {
                return unsafe { neon::dot_q5_0(f, w, a) };
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_simd() {
                return unsafe { avx2::dot_q5_0(w, a) };
            }
            reference::vec_dot_q5_0(w, a)
        }
        (GgmlType::Q5_1, ActRow::Q8_0(a)) => {
            let a = &a[..n / QK];
            #[cfg(target_arch = "aarch64")]
            if f.neon {
                return unsafe { neon::dot_q5_1(f, w, a) };
            }
            reference::vec_dot_q5_1(w, a)
        }
        (GgmlType::Q4_K, ActRow::Q8K(a)) => {
            let a = &a[..n / QK_K];
            #[cfg(target_arch = "aarch64")]
            if f.neon {
                return unsafe { neon::dot_q4_k(f, w, a) };
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_simd() {
                return unsafe { avx2::dot_q4_q5_k::<false>(w, a) };
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_ssse3() {
                return unsafe { ssse3::dot_q4_k(w, a) };
            }
            reference::vec_dot_q4_k(w, a)
        }
        (GgmlType::Q5_K, ActRow::Q8K(a)) => {
            let a = &a[..n / QK_K];
            #[cfg(target_arch = "aarch64")]
            if f.neon {
                return unsafe { neon::dot_q5_k(f, w, a) };
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_simd() {
                return unsafe { avx2::dot_q4_q5_k::<true>(w, a) };
            }
            reference::vec_dot_q5_k(w, a)
        }
        (GgmlType::Q6_K, ActRow::Q8K(a)) => {
            let a = &a[..n / QK_K];
            #[cfg(target_arch = "aarch64")]
            if f.neon {
                return unsafe { neon::dot_q6_k(f, w, a) };
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_simd() {
                return unsafe { avx2::dot_q6_k(w, a) };
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_ssse3() {
                return unsafe { ssse3::dot_q6_k(w, a) };
            }
            reference::vec_dot_q6_k(w, a)
        }
        (GgmlType::MXFP4, ActRow::Q8_0(a)) => reference::vec_dot_mxfp4(w, &a[..n / QK]),
        (GgmlType::NVFP4, ActRow::Q8_0(a)) => reference::vec_dot_nvfp4(w, &a[..n / QK]),
        (GgmlType::IQ4_NL, ActRow::Q8_0(a)) => {
            let a = &a[..n / QK];
            #[cfg(target_arch = "aarch64")]
            if f.neon {
                return unsafe { neon::dot_iq4_nl(f, w, a) };
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_simd() {
                return unsafe { avx2::dot_iq4_nl(w, a) };
            }
            reference::vec_dot_iq4_nl(w, a)
        }
        (_, ActRow::Q8K(a)) if is_low_bit(ty) => {
            let a = &a[..n / QK_K];
            assert!(w.len() >= ty.row_bytes(n));
            #[cfg(target_arch = "aarch64")]
            if f.neon {
                return unsafe { neon::dot_low_bit(f, ty, w, [a]) }[0];
            }
            #[cfg(target_arch = "x86_64")]
            if f.x86_simd() {
                // SAFETY: AVX2 was detected and the row holds as many blocks as the activations.
                return unsafe {
                    match ty {
                        GgmlType::Q3_K => avx2::dot_q3_k(w, a),
                        GgmlType::Lut4 => avx2::dot_lut4(w, a),
                        _ => {
                            let [r] = avx2::dot_low_bit(ty, w, [a]);
                            r
                        }
                    }
                };
            }
            reference::vec_dot_k_generic(ty, w, a)
        }
        _ => panic!("vec_dot: activation format does not match weight type {ty:?}"),
    }
}

/// Types served by the generic 256-value kernels: Q2_K, Q3_K, IQ1-IQ3, IQ4_XS and Lut4.
#[inline]
fn is_low_bit(ty: GgmlType) -> bool {
    matches!(ty, GgmlType::Q2_K | GgmlType::Q3_K | GgmlType::IQ4_XS | GgmlType::Lut4) || crate::quant::iq::can_repack(ty)
}

/// One weight row dotted with four activation rows (prompt processing). Returns `None`
/// when no 4-token kernel exists for this type on this CPU.
#[inline]
#[allow(unused_variables)]
pub(crate) fn vec_dot_x4(ty: GgmlType, w: &[u8], a: [ActRow<'_>; 4]) -> Option<[f32; 4]> {
    let f = CpuFeatures::get();
    macro_rules! q8_0 {
        () => {
            match a {
                [ActRow::Q8_0(a0), ActRow::Q8_0(a1), ActRow::Q8_0(a2), ActRow::Q8_0(a3)] => [a0, a1, a2, a3],
                _ => return None,
            }
        };
    }
    macro_rules! q8k {
        () => {
            match a {
                [ActRow::Q8K(a0), ActRow::Q8K(a1), ActRow::Q8K(a2), ActRow::Q8K(a3)] => [a0, a1, a2, a3],
                _ => return None,
            }
        };
    }
    #[cfg(target_arch = "aarch64")]
    if f.neon {
        return unsafe {
            match (ty, f.dotprod) {
                (GgmlType::Q8_0, true) => Some(neon::dot4_q8_0(w, q8_0!())),
                (GgmlType::Q8_0, false) => Some(neon::x4_neon::dot4_q8_0(w, q8_0!())),
                (GgmlType::Q4_0, true) => Some(neon::dot4_q4_0(w, q8_0!())),
                (GgmlType::Q4_0, false) => Some(neon::x4_neon::dot4_q4_0(w, q8_0!())),
                (GgmlType::Q4_K, true) => Some(neon::dot4_q4_k(w, q8k!())),
                (GgmlType::Q4_K, false) => Some(neon::x4_neon::dot4_q4_k(w, q8k!())),
                (GgmlType::Q6_K, true) => Some(neon::dot4_q6_k(w, q8k!())),
                (GgmlType::Q6_K, false) => Some(neon::x4_neon::dot4_q6_k(w, q8k!())),
                _ if is_low_bit(ty) => Some(neon::dot_low_bit(f, ty, w, q8k!())),
                _ => None,
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    if f.x86_simd() {
        return unsafe {
            match ty {
                GgmlType::Q8_0 => Some(avx2::dot4_q8_0(w, q8_0!())),
                GgmlType::Q4_0 => Some(avx2::dot4_q4_0(w, q8_0!())),
                GgmlType::Q4_K => Some(avx2::dot4_q4_k(w, q8k!())),
                _ if is_low_bit(ty) || matches!(ty, GgmlType::Q5_K | GgmlType::Q6_K) => Some(avx2::dot_low_bit(ty, w, q8k!())),
                _ => None,
            }
        };
    }
    #[cfg(target_arch = "x86_64")]
    if f.x86_ssse3() {
        return unsafe {
            match ty {
                GgmlType::Q8_0 => Some(ssse3::dot4_q8_0(w, q8_0!())),
                GgmlType::Q4_0 => Some(ssse3::dot4_q4_0(w, q8_0!())),
                GgmlType::Q4_K => Some(ssse3::dot4_q4_k(w, q8k!())),
                _ => None,
            }
        };
    }
    None
}

#[inline]
pub(crate) fn has_x4(ty: GgmlType) -> bool {
    let f = CpuFeatures::get();
    if cfg!(target_arch = "aarch64") && f.neon {
        matches!(ty, GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_K | GgmlType::Q6_K) || is_low_bit(ty)
    } else if cfg!(target_arch = "x86_64") && f.x86_simd() {
        matches!(ty, GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_K | GgmlType::Q5_K | GgmlType::Q6_K) || is_low_bit(ty)
    } else if cfg!(target_arch = "x86_64") && f.ssse3 {
        matches!(ty, GgmlType::Q8_0 | GgmlType::Q4_0 | GgmlType::Q4_K)
    } else {
        false
    }
}

/// Activation pairs of `P` × 2 tokens, in the format the weight type needs.
#[derive(Clone, Copy)]
pub(crate) enum ActPairs<'a, const P: usize> {
    Q8_0([&'a [PairQ8_0]; P]),
    Q8K([&'a [PairQ8K]; P]),
}

/// Two weight rows × `2 P` tokens using `SMMLA`: `[w0·a0, w0·a1, w1·a0, w1·a1]` per pair.
/// Only for the types and CPUs of [`has_mmla`].
#[inline]
#[allow(unused_variables)]
pub(crate) fn mmla_tile<const P: usize>(ty: GgmlType, w: [&[u8]; 2], a: ActPairs<'_, P>) -> [[f32; 4]; P] {
    debug_assert!(has_mmla(ty));
    #[cfg(target_arch = "aarch64")]
    // SAFETY: callers check `has_mmla`; rows hold as many blocks as the activations.
    unsafe {
        match (ty, a) {
            (GgmlType::Q8_0, ActPairs::Q8_0(a)) => return neon::tile_q8_0(w, a),
            (GgmlType::Q4_0, ActPairs::Q8_0(a)) => return neon::tile_q4_0(w, a),
            (GgmlType::Q5_0, ActPairs::Q8_0(a)) => return neon::tile_q5_0(w, a),
            (GgmlType::Q4_K, ActPairs::Q8K(a)) => return neon::tile_q4_k(w, a),
            (GgmlType::Q5_K, ActPairs::Q8K(a)) => return neon::tile_q5_k(w, a),
            (GgmlType::Q6_K, ActPairs::Q8K(a)) => return neon::tile_q6_k(w, a),
            (GgmlType::IQ4_NL, ActPairs::Q8_0(a)) => return neon::tile_iq4_nl(w, a),
            (_, ActPairs::Q8K(a)) => return neon::tile_low_bit(ty, w, a),
            _ => {}
        }
    }
    unreachable!("no SMMLA tile for {ty:?}")
}

/// Does [`mmla_tile`] support this weight type on this CPU?
#[inline]
pub(crate) fn has_mmla(ty: GgmlType) -> bool {
    use GgmlType::*;
    cfg!(target_arch = "aarch64")
        && CpuFeatures::get().i8mm
        && (is_low_bit(ty) || matches!(ty, Q8_0 | Q4_0 | Q5_0 | Q4_K | Q5_K | Q6_K | IQ4_NL))
}

/// Activations of `M` × 8 tokens, in the format the weight type needs.
#[derive(Clone, Copy)]
pub(crate) enum ActOcts<'a, const M: usize> {
    Q8_0([&'a [OctQ8_0]; M]),
    Q8K([&'a [OctQ8K]; M]),
}

#[cfg(target_arch = "x86_64")]
fn vnni() -> u8 {
    let f = CpuFeatures::get();
    if f.avx512_vnni {
        avx2::AVX512_VNNI
    } else if f.avx_vnni {
        avx2::AVX_VNNI
    } else {
        avx2::AVX2
    }
}

/// Does [`oct_tile`] support this weight type on this CPU?
#[inline]
pub(crate) fn has_oct(ty: GgmlType) -> bool {
    #[cfg(target_arch = "x86_64")]
    return CpuFeatures::get().x86_simd() && avx2::has_oct(ty, vnni());
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = ty;
        false
    }
}

/// One weight row × `8 M` tokens. Only for the types and CPUs of [`has_oct`].
#[inline]
#[allow(unused_variables)]
pub(crate) fn oct_tile<const M: usize>(ty: GgmlType, w: &[u8], a: ActOcts<'_, M>) -> [[f32; 8]; M] {
    debug_assert!(has_oct(ty));
    #[cfg(target_arch = "x86_64")]
    // SAFETY: callers check `has_oct`; the row holds as many blocks as the activations.
    unsafe {
        match (a, vnni()) {
            (ActOcts::Q8K(a), avx2::AVX512_VNNI) => avx2::oct_q8k::<{ avx2::AVX512_VNNI }, M>(ty, w, a),
            (ActOcts::Q8K(a), avx2::AVX_VNNI) => avx2::oct_q8k::<{ avx2::AVX_VNNI }, M>(ty, w, a),
            (ActOcts::Q8K(a), _) => avx2::oct_q8k::<{ avx2::AVX2 }, M>(ty, w, a),
            (ActOcts::Q8_0(a), avx2::AVX512_VNNI) => avx2::oct_q8_0::<{ avx2::AVX512_VNNI }, M>(ty, w, a),
            (ActOcts::Q8_0(a), avx2::AVX_VNNI) => avx2::oct_q8_0::<{ avx2::AVX_VNNI }, M>(ty, w, a),
            (ActOcts::Q8_0(a), _) => avx2::oct_q8_0::<{ avx2::AVX2 }, M>(ty, w, a),
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    unreachable!("no 8-token tile for {ty:?}")
}

#[inline]
fn as_u16(w: &[u8], n: usize) -> &[u16] {
    assert!(w.len() >= n * 2);
    // f16 data in GGUF is 32-byte aligned in the file and rows are even-sized: alignment holds.
    let (pre, mid, _) = unsafe { w[..n * 2].align_to::<u16>() };
    assert!(pre.is_empty(), "unaligned f16 tensor data");
    mid
}

#[inline]
fn dot_f32_bytes(w: &[u8], x: &[f32], n: usize) -> f32 {
    let (pre, mid, _) = unsafe { w[..n * 4].align_to::<f32>() };
    if pre.is_empty() {
        dot_f32(mid, &x[..n])
    } else {
        let mut s = 0.0;
        for i in 0..n {
            s += f32::from_le_bytes(w[i * 4..i * 4 + 4].try_into().unwrap()) * x[i];
        }
        s
    }
}

pub fn quantize_q8_0(x: &[f32], out: &mut [BlockQ8_0]) {
    #[cfg(target_arch = "aarch64")]
    if CpuFeatures::get().neon {
        return unsafe { neon::quantize_q8_0(x, out) };
    }
    #[cfg(target_arch = "x86_64")]
    if CpuFeatures::get().x86_simd() {
        return unsafe { avx2::quantize_q8_0(x, out) };
    }
    crate::quant::quantize_row_q8_0_scalar(x, out)
}

// ---------------------------------------------------------------------------------------
// Float kernels used by attention, norms and the KV cache.
// ---------------------------------------------------------------------------------------

#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    if CpuFeatures::get().neon {
        return unsafe { neon::dot_f32(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if CpuFeatures::get().x86_simd() {
        return unsafe { avx2::dot_f32(a, b) };
    }
    // 4 independent accumulators let the compiler vectorise.
    let mut acc = [0.0f32; 8];
    let chunks = a.len() / 8;
    for i in 0..chunks {
        for k in 0..8 {
            acc[k] += a[i * 8 + k] * b[i * 8 + k];
        }
    }
    let mut s: f32 = acc.iter().sum();
    for i in chunks * 8..a.len() {
        s += a[i] * b[i];
    }
    s
}

/// Dot of an f16 vector (raw bits) with an f32 vector.
#[inline]
pub fn dot_f16_f32(a: &[u16], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    if CpuFeatures::get().neon {
        return unsafe { neon::dot_f16_f32(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if CpuFeatures::get().x86_simd() {
        return unsafe { avx2::dot_f16_f32(a, b) };
    }
    a.iter().zip(b).map(|(&h, &x)| half::f16::from_bits(h).to_f32() * x).sum()
}

/// `y += alpha * x` with `x` stored as f16.
#[inline]
pub fn axpy_f16(y: &mut [f32], alpha: f32, x: &[u16]) {
    debug_assert_eq!(x.len(), y.len());
    #[cfg(target_arch = "aarch64")]
    if CpuFeatures::get().neon {
        return unsafe { neon::axpy_f16(y, alpha, x) };
    }
    #[cfg(target_arch = "x86_64")]
    if CpuFeatures::get().x86_simd() {
        return unsafe { avx2::axpy_f16(y, alpha, x) };
    }
    for (o, &h) in y.iter_mut().zip(x) {
        *o += alpha * half::f16::from_bits(h).to_f32();
    }
}

/// Convert f32 → f16 bits (round to nearest even).
#[inline]
pub fn f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    debug_assert_eq!(src.len(), dst.len());
    #[cfg(target_arch = "aarch64")]
    if CpuFeatures::get().neon {
        return unsafe { neon::f32_to_f16(src, dst) };
    }
    #[cfg(target_arch = "x86_64")]
    if CpuFeatures::get().x86_simd() {
        return unsafe { avx2::f32_to_f16(src, dst) };
    }
    for (d, &s) in dst.iter_mut().zip(src) {
        *d = half::f16::from_f32(s).to_bits();
    }
}

/// Scalar f16 → f32 using the hardware converter where available.
#[inline(always)]
pub fn fp16_to_f32(bits: u16) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        neon::fp16_to_f32(bits)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        half::f16::from_bits(bits).to_f32()
    }
}
