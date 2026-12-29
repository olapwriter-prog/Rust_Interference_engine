//! Low-bit formats with codebooks: IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S,
//! the non-linear 4-bit IQ4_NL and IQ4_XS, and [`GgmlType::Lut4`], the in-memory format
//! low-bit weights are repacked to.
//!
//! An IQ block stores, for every 8 weights, an index into a codebook of magnitudes and 8
//! signs. All weights are small integers times a small integer scale, so dot products stay
//! exact in int32. Looking codebooks up is what makes these formats slow on CPUs: the loop
//! waits for the lookups, not for memory. No format uses more than 16 distinct integers,
//! though, so [`repack_row`] can store each weight as a 4-bit index into a 16-entry table
//! without any loss; one byte shuffle then decodes 16 weights.

use super::iq_tables as t;
use super::{f16_at, reference, GgmlType, QK_K};
use std::sync::OnceLock;

/// Values of the IQ4 formats.
pub const IQ4_VALUES: [i8; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];

/// Bytes of a [`GgmlType::Lut4`] block: f32 scale, table id (+3 unused), 16 int8 scales,
/// 128 bytes of codes (each 32 bytes hold 32 values in the low and the next 32 in the high
/// nibbles, like Q4_K).
pub const LUT4_BYTES: usize = 152;

/// Value tables of [`GgmlType::Lut4`] blocks, by id.
pub static LUT4_VALUES: [[i8; 16]; 5] = [
    [-9, -7, -1, 1, 7, 9, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],                    // IQ1 (times 8)
    [-43, -25, -8, 8, 25, 43, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],                // IQ2
    [-62, -52, -44, -36, -28, -20, -12, -4, 4, 12, 20, 28, 36, 44, 52, 62], // IQ3_XXS
    [-15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15],         // IQ3_S
    [-4, -3, -2, -1, 0, 1, 2, 3, 0, 0, 0, 0, 0, 0, 0, 0],                   // Q3_K
];

fn lut4_id(ty: GgmlType) -> Option<usize> {
    Some(match ty {
        GgmlType::IQ1_S | GgmlType::IQ1_M => 0,
        GgmlType::IQ2_XXS | GgmlType::IQ2_XS | GgmlType::IQ2_S => 1,
        GgmlType::IQ3_XXS => 2,
        GgmlType::IQ3_S => 3,
        GgmlType::Q3_K => 4,
        _ => return None,
    })
}

/// Can weights of this type be repacked to [`GgmlType::Lut4`]?
pub fn can_repack(ty: GgmlType) -> bool {
    lut4_id(ty).is_some()
}

/// Expanded codebooks: 8 magnitudes per entry, first value in the lowest byte.
struct Books {
    iq2_xxs: [u64; 256],
    iq2_xs: [u64; 512],
    iq2_s: [u64; 1024],
    iq3_xxs: [u32; 256],
    iq3_s: [u32; 512],
    /// `8 * value + 1` and `8 * value - 1`
    iq1: [[u64; 2048]; 2],
    /// bit `j` set → byte `j` is 0xFF
    signs: [u64; 256],
}

fn books() -> &'static Books {
    static B: OnceLock<Box<Books>> = OnceLock::new();
    B.get_or_init(|| {
        let two = |e: u16, a: [i8; 3]| (0..8).fold(0u64, |v, j| v | (a[(e >> (2 * j)) as usize & 3] as u8 as u64) << (8 * j));
        let three = |e: u16, a: [u8; 8]| (0..4).fold(0u32, |v, j| v | (a[(e >> (3 * j)) as usize & 7] as u32) << (8 * j));
        let m2 = [8, 25, 43];
        Box::new(Books {
            iq2_xxs: t::IQ2_XXS.map(|e| two(e, m2)),
            iq2_xs: t::IQ2_XS.map(|e| two(e, m2)),
            iq2_s: t::IQ2_S.map(|e| two(e, m2)),
            iq3_xxs: t::IQ3_XXS.map(|e| three(e, [4, 12, 20, 28, 36, 44, 52, 62])),
            iq3_s: t::IQ3_S.map(|e| three(e, [1, 3, 5, 7, 9, 11, 13, 15])),
            iq1: [t::IQ1_S.map(|e| two(e, [-7, 1, 9])), t::IQ1_S.map(|e| two(e, [-9, -1, 7]))],
            signs: std::array::from_fn(|i| (0..8).fold(0u64, |v, j| if i >> j & 1 == 1 { v | 0xFF << (8 * j) } else { v })),
        })
    })
}

#[inline(always)]
fn u16_at(b: &[u8], i: usize) -> usize {
    u16::from_le_bytes([b[i], b[i + 1]]) as usize
}
#[inline(always)]
fn u32_at(b: &[u8], i: usize) -> usize {
    u32::from_le_bytes([b[i], b[i + 1], b[i + 2], b[i + 3]]) as usize
}

/// The 8 signs of a 7-bit index: the eighth makes the number of minus signs even.
#[inline(always)]
fn sign8(i: usize) -> usize {
    let i = i & 127;
    i | (i.count_ones() as usize & 1) << 7
}

/// Reader for the blocks of one codebook format (`ty`: IQ1, IQ2 or IQ3). Weight `8 i + j`
/// of a block is `d * scale[(8 i + j) / 16] * v`, where `v` is byte `j` of
/// `(mag ^ sign) - sign` (bytewise) for `(mag, sign) = group(b, i)`.
#[derive(Clone, Copy)]
pub struct Reader {
    books: &'static Books,
    ty: GgmlType,
}

impl Reader {
    #[inline(always)]
    pub fn new(ty: GgmlType) -> Self {
        Reader { books: books(), ty }
    }

    /// `(mag, sign)` of the 8 weights of group `i` (0..32).
    #[inline(always)]
    pub fn group(&self, b: &[u8], i: usize) -> (u64, u64) {
        (self.mag(b, i), self.books.signs[self.sign_bits(b, i) as usize])
    }

    /// Magnitudes of the 8 weights of group `i`, one per byte.
    #[inline(always)]
    pub fn mag(&self, b: &[u8], i: usize) -> u64 {
        let k = self.books;
        let l = i % 4;
        match self.ty {
            GgmlType::IQ2_XXS => k.iq2_xxs[b[2 + i / 4 * 8 + l] as usize],
            GgmlType::IQ2_XS => k.iq2_xs[u16_at(b, 2 + 2 * i) & 511],
            GgmlType::IQ2_S => {
                let hi = (b[66 + i / 4] >> (2 * l) & 3) as usize;
                k.iq2_s[b[2 + i] as usize | hi << 8]
            }
            GgmlType::IQ3_XXS => {
                let mag = |j: usize| k.iq3_xxs[b[2 + 2 * i + j] as usize] as u64;
                mag(0) | mag(1) << 32
            }
            GgmlType::IQ3_S => {
                let h = b[66 + i / 4] as usize >> (2 * l);
                let mag = |j: usize| k.iq3_s[b[2 + 2 * i + j] as usize | (h >> j & 1) << 8] as u64;
                mag(0) | mag(1) << 32
            }
            GgmlType::IQ1_S => {
                let h = u16_at(b, 34 + i / 4 * 2);
                k.iq1[h >> 15][b[2 + i] as usize | (h >> (3 * l) & 7) << 8]
            }
            GgmlType::IQ1_M => {
                let h = b[32 + i / 2] as usize >> (4 * (i % 2));
                k.iq1[h >> 3 & 1][b[i] as usize | (h & 7) << 8]
            }
            ty => unreachable!("{ty:?} has no codebook"),
        }
    }

    /// Bit `j`: is weight `j` of group `i` negated?
    #[inline(always)]
    pub fn sign_bits(&self, b: &[u8], i: usize) -> u8 {
        let l = i % 4;
        (match self.ty {
            GgmlType::IQ2_XXS => sign8(u32_at(b, 6 + i / 4 * 8) >> (7 * l)),
            GgmlType::IQ2_XS => sign8(u16_at(b, 2 + 2 * i) >> 9),
            GgmlType::IQ2_S => b[34 + i] as usize,
            GgmlType::IQ3_XXS => sign8(u32_at(b, 66 + i / 4 * 4) >> (7 * l)),
            GgmlType::IQ3_S => b[74 + i] as usize,
            _ => 0, // IQ1: the codebook holds signed values
        }) as u8
    }

    /// Scale of every 16 weights, and `d`.
    #[inline(always)]
    pub fn scales(&self, b: &[u8]) -> ([i32; 16], f32) {
        // nibble `i` of the bytes from `at`
        let nibble = |at: usize, i: usize| (b[at + i / 2] >> (4 * (i % 2)) & 15) as i32;
        let odd = |f: &dyn Fn(usize) -> i32| -> [i32; 16] { std::array::from_fn(|i| 2 * f(i) + 1) };
        match self.ty {
            GgmlType::IQ2_XXS => (odd(&|i| (b[9 + i / 2 * 8] >> 4) as i32), f16_at(b, 0) * 0.125),
            GgmlType::IQ2_XS => (odd(&|i| nibble(66, i)), f16_at(b, 0) * 0.125),
            GgmlType::IQ2_S => (odd(&|i| nibble(74, i)), f16_at(b, 0) * 0.125),
            GgmlType::IQ3_XXS => (odd(&|i| (b[69 + i / 2 * 4] >> 4) as i32), f16_at(b, 0) * 0.25),
            GgmlType::IQ3_S => (odd(&|i| nibble(106, i / 2)), f16_at(b, 0)),
            GgmlType::IQ1_S => (odd(&|i| (b[35 + i / 2 * 2] >> 4 & 7) as i32), f16_at(b, 0) * 0.125),
            GgmlType::IQ1_M => {
                let sc = [u16_at(b, 48), u16_at(b, 50), u16_at(b, 52), u16_at(b, 54)];
                let d = sc[0] >> 12 | sc[1] >> 8 & 0xF0 | sc[2] >> 4 & 0xF00 | sc[3] & 0xF000;
                (odd(&|i| (sc[i / 4] >> (3 * (i % 4)) & 7) as i32), f16_at(&(d as u16).to_le_bytes(), 0) * 0.125)
            }
            ty => unreachable!("{ty:?} has no codebook"),
        }
    }
}

/// Decode a block to integers: weight `j` is `d * scale[j / 16] * v[j]`. Returns `d`.
/// Covers every low-bit type without mins (all of this module plus Q3_K).
pub fn decode_ints(ty: GgmlType, b: &[u8], v: &mut [i8; QK_K], scale: &mut [i32; 16]) -> f32 {
    let mut nibbles = |codes: &[u8], lut: &[i8; 16]| {
        for (j, o) in v.iter_mut().enumerate() {
            let c = codes[j / 64 * 32 + j % 32];
            *o = lut[(if j / 32 % 2 == 0 { c & 15 } else { c >> 4 }) as usize];
        }
    };
    match ty {
        GgmlType::Lut4 => {
            nibbles(&b[24..], &LUT4_VALUES[b[4] as usize]);
            *scale = std::array::from_fn(|i| b[8 + i] as i8 as i32);
            f32::from_le_bytes([b[0], b[1], b[2], b[3]])
        }
        GgmlType::IQ4_XS => {
            for (j, o) in v.iter_mut().enumerate() {
                let c = b[8 + j / 32 * 16 + j % 16];
                *o = IQ4_VALUES[(if j / 16 % 2 == 0 { c & 15 } else { c >> 4 }) as usize];
            }
            *scale = iq4_xs_scales(b);
            f16_at(b, 0)
        }
        GgmlType::Q3_K => {
            *scale = reference::unpack_q3k_scales(&b[96..108]).map(i32::from);
            for (j, o) in v.iter_mut().enumerate() {
                let (i, plane) = (j % 32, j / 32);
                let low = b[32 + j / 128 * 32 + i] >> (2 * (plane % 4)) & 3;
                *o = low as i8 - if b[i] >> plane & 1 == 1 { 0 } else { 4 };
            }
            f16_at(b, 108)
        }
        _ => {
            let r = Reader::new(ty);
            for (i, o) in v.chunks_exact_mut(8).enumerate() {
                let (m, s) = r.group(b, i);
                for ((o, m), s) in o.iter_mut().zip(m.to_le_bytes()).zip(s.to_le_bytes()) {
                    *o = (m ^ s).wrapping_sub(s) as i8;
                }
            }
            let (sc, d) = r.scales(b);
            *scale = sc;
            d
        }
    }
}

/// The 6-bit scales of an IQ4_XS block, one per 16 weights.
#[inline(always)]
pub fn iq4_xs_scales(b: &[u8]) -> [i32; 16] {
    let high = u16_at(b, 2);
    std::array::from_fn(|k| {
        let i = k / 2;
        ((b[4 + i / 2] >> (4 * (i % 2)) & 15) as i32 | ((high >> (2 * i) & 3) << 4) as i32) - 32
    })
}

/// Repack one row of a low-bit type to [`GgmlType::Lut4`]. Every weight keeps its exact
/// value.
pub fn repack_row(ty: GgmlType, src: &[u8], dst: &mut [u8]) {
    let id = lut4_id(ty).expect("type can be repacked");
    let mut code = [0u8; 256];
    let used = [6, 6, 16, 16, 8][id];
    for (c, &v) in LUT4_VALUES[id][..used].iter().enumerate() {
        code[v as u8 as usize] = c as u8;
    }
    let (mut v, mut scale) = ([0i8; QK_K], [0i32; 16]);
    for (b, o) in src.chunks_exact(ty.block_bytes()).zip(dst.chunks_exact_mut(LUT4_BYTES)) {
        let d = decode_ints(ty, b, &mut v, &mut scale);
        o[..4].copy_from_slice(&d.to_le_bytes());
        o[4..8].copy_from_slice(&[id as u8, 0, 0, 0]);
        for i in 0..16 {
            o[8 + i] = scale[i] as i8 as u8;
        }
        for (i, c) in o[24..].iter_mut().enumerate() {
            let j = i / 32 * 64 + i % 32;
            *c = code[v[j] as u8 as usize] | code[v[j + 32] as u8 as usize] << 4;
        }
    }
}
