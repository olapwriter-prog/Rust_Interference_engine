use rie_core::quant::{dequantize_row, reference, GgmlType};

#[test]
fn q8_0_row_matches_scalar_reference() {
    let nb = 80usize;
    let mut src = Vec::with_capacity(nb * 34);
    let mut s: u32 = 12345;
    for b in 0..nb {
        let d = half::f16::from_f32(0.001 * (b as f32 + 1.0));
        src.extend_from_slice(&d.to_bits().to_le_bytes());
        for _ in 0..32 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            src.push((s >> 24) as u8);
        }
    }
    let mut fast = vec![0.0f32; nb * 32];
    dequantize_row(GgmlType::Q8_0, &src, &mut fast);
    let mut want = vec![0.0f32; nb * 32];
    for b in 0..nb {
        reference::dequantize_block(GgmlType::Q8_0, &src[b * 34..(b + 1) * 34], &mut want[b * 32..(b + 1) * 32]);
    }
    assert_eq!(fast, want);
}
