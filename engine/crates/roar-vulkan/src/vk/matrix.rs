//! Planar 128-byte-aligned SoA packing for `Q8_0` matrices.
//! Eliminates any dependency on `VK_EXT_scalar_block_layout`: pure Vulkan 1.1 `std430`.

use roar_core::gguf::quant::{Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMS};

/// Alignment for every tensor start and every row stride in both `qs` and `scales` planes.
pub const SOA_ALIGN_BYTES: usize = 128;
pub const SOA_ALIGN_WORDS: usize = SOA_ALIGN_BYTES / 4; // 32 u32 words

#[inline]
pub const fn align_up(v: usize, align: usize) -> usize {
    v.div_ceil(align) * align
}

/// Packed planar `Q8_0` matrix ready for direct upload into device SSBO slabs.
#[derive(Debug, Clone)]
pub struct PackedQ8SoA {
    pub rows: usize,
    pub cols: usize,
    /// Stride between consecutive rows in `qs` (in `u32` words, multiple of 32 = 128 B).
    pub row_qs_words: usize,
    /// Stride between consecutive rows in `scales` (in `u32` words, multiple of 32 = 128 B).
    pub row_sc_words: usize,
    /// Contiguous quantized bytes packed little-endian into `u32` words.
    pub qs: Vec<u32>,
    /// Contiguous `u16` IEEE-754 FP16 scales packed little-endian (lo=even block, hi=odd block).
    pub scales: Vec<u32>,
}

/// Compute `(row_qs_words, row_sc_words)` for a planar `Q8_0` matrix `[rows, cols]`.
#[inline]
pub const fn q8_0_soa_strides(cols: usize) -> (usize, usize) {
    let n_blocks = cols / Q8_0_BLOCK_ELEMS;
    let row_qs_words = align_up(n_blocks * 8, SOA_ALIGN_WORDS);
    let raw_sc_words = n_blocks.div_ceil(2);
    let row_sc_words = align_up(raw_sc_words, SOA_ALIGN_WORDS);
    (row_qs_words, row_sc_words)
}

/// Convert GGUF interleaved `Q8_0` bytes `[rows, cols]` directly into caller-provided
/// 128 B-aligned planar SoA `qs` and `scales` byte slices (zero intermediate `Vec` allocation!).
pub fn pack_q8_0_soa_into(
    src: &[u8],
    rows: usize,
    cols: usize,
    qs_dst: &mut [u8],
    sc_dst: &mut [u8],
) -> (usize, usize) {
    assert!(cols.is_multiple_of(Q8_0_BLOCK_ELEMS), "Q8_0 cols must be multiple of 32");
    let n_blocks = cols / Q8_0_BLOCK_ELEMS;
    let src_row_bytes = n_blocks * Q8_0_BLOCK_BYTES;
    assert!(src.len() >= rows * src_row_bytes, "Q8_0 source buffer truncated");

    let (row_qs_words, row_sc_words) = q8_0_soa_strides(cols);
    let row_qs_bytes = row_qs_words * 4;
    let row_sc_bytes = row_sc_words * 4;
    let q_used_bytes = n_blocks * 32;
    let sc_used_bytes = n_blocks * 2;
    assert!(qs_dst.len() >= rows * row_qs_bytes, "Q8_0 qs_dst truncated");
    assert!(sc_dst.len() >= rows * row_sc_bytes, "Q8_0 sc_dst truncated");

    for r in 0..rows {
        let srow = &src[r * src_row_bytes..(r + 1) * src_row_bytes];
        let dq = &mut qs_dst[r * row_qs_bytes..(r + 1) * row_qs_bytes];
        let ds = &mut sc_dst[r * row_sc_bytes..(r + 1) * row_sc_bytes];

        for b in 0..n_blocks {
            let blk = &srow[b * Q8_0_BLOCK_BYTES..(b + 1) * Q8_0_BLOCK_BYTES];
            // Scales are little-endian u16 packed sequentially (even=lo, odd=hi in u32).
            ds[b * 2] = blk[0];
            ds[b * 2 + 1] = blk[1];
            // Quantized i8[32] bytes copy verbatim in little-endian u32 order.
            let qb = b * 32;
            dq[qb..qb + 32].copy_from_slice(&blk[2..34]);
        }
        // Zero-fill 128 B alignment tail padding cleanly.
        if q_used_bytes < row_qs_bytes {
            dq[q_used_bytes..row_qs_bytes].fill(0);
        }
        if sc_used_bytes < row_sc_bytes {
            ds[sc_used_bytes..row_sc_bytes].fill(0);
        }
    }

    (row_qs_words, row_sc_words)
}

/// Convert GGUF interleaved `Q8_0` bytes `[rows, cols]` (`[f16 scale (2B), i8 qs[32]]`)
/// into planar 128 B-aligned SoA `qs` and `scales` planes.
pub fn pack_q8_0_soa(src: &[u8], rows: usize, cols: usize) -> PackedQ8SoA {
    let (row_qs_words, row_sc_words) = q8_0_soa_strides(cols);
    let mut qs = vec![0u32; rows * row_qs_words];
    let mut scales = vec![0u32; rows * row_sc_words];
    let qb = unsafe {
        std::slice::from_raw_parts_mut(qs.as_mut_ptr().cast::<u8>(), qs.len() * 4)
    };
    let sb = unsafe {
        std::slice::from_raw_parts_mut(scales.as_mut_ptr().cast::<u8>(), scales.len() * 4)
    };
    pack_q8_0_soa_into(src, rows, cols, qb, sb);

    PackedQ8SoA {
        rows,
        cols,
        row_qs_words,
        row_sc_words,
        qs,
        scales,
    }
}

/// Exact integer-bit FP16 -> FP32 mirror of `rk_common.glsl::f16_bits_to_f32`.
/// Used in tests to prove bit-exact parity across all 65,536 possible `u16` values!
pub fn glsl_f16_bits_to_f32_ref(h: u16) -> f32 {
    let h = u32::from(h);
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let mant = h & 0x03FF;

    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let fb = 31 - mant.leading_zeros() as i32; // GLSL findMSB(mant)
        let shift = (10 - fb) as u32;
        let m_norm = (mant << shift) & 0x03FF;
        let e_norm = ((113 - shift as i32) as u32) << 23;
        return f32::from_bits(sign | e_norm | (m_norm << 13));
    }
    if exp == 0x1F {
        let f_mant = if mant == 0 {
            0
        } else {
            (mant << 13) | 0x0040_0000
        };
        return f32::from_bits(sign | 0x7F80_0000 | f_mant);
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[cfg(test)]
mod tests {
    use super::*;
    use roar_core::gguf::quant::{dequantize_q8_0, f16_to_f32};

    #[test]
    fn f16_integer_decode_matches_all_65536_bit_patterns() {
        for bits in 0u16..=u16::MAX {
            let a = glsl_f16_bits_to_f32_ref(bits);
            let b = f16_to_f32(bits);
            if a.is_nan() && b.is_nan() {
                continue;
            }
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "mismatch at f16 bits=0x{bits:04x}: glsl={a:e} ref={b:e}"
            );
        }
    }

    #[test]
    fn pack_q8_0_soa_alignment_and_subnormal_scales() {
        // 3 rows x 96 cols (3 blocks/row): exercises odd block count + subnormal scales + -128!
        let rows = 3;
        let cols = 96;
        let n_blocks = cols / 32;
        let mut src = vec![0u8; rows * n_blocks * Q8_0_BLOCK_BYTES];
        let subnormal_scales: [u16; 3] = [0x0001, 0x0123, 0x03FF]; // all < 2^-14!
        for r in 0..rows {
            for b in 0..n_blocks {
                let off = (r * n_blocks + b) * Q8_0_BLOCK_BYTES;
                let sc = subnormal_scales[(r + b) % 3].to_le_bytes();
                src[off] = sc[0];
                src[off + 1] = sc[1];
                for i in 0..32 {
                    let q = if i == 0 {
                        -128i8
                    } else {
                        ((r * 13 + b * 7 + i * 5) % 255) as i32 as i8
                    };
                    src[off + 2 + i] = q as u8;
                }
            }
        }

        let packed = pack_q8_0_soa(&src, rows, cols);
        assert_eq!((packed.row_qs_words * 4) % 128, 0);
        assert_eq!((packed.row_sc_words * 4) % 128, 0);

        let mut ref_f32 = vec![0.0f32; rows * cols];
        dequantize_q8_0(&src, &mut ref_f32).unwrap();

        for r in 0..rows {
            for b in 0..n_blocks {
                let sc_word = packed.scales[r * packed.row_sc_words + (b >> 1)];
                let sc_bits = if (b & 1) == 0 {
                    (sc_word & 0xFFFF) as u16
                } else {
                    (sc_word >> 16) as u16
                };
                let d = glsl_f16_bits_to_f32_ref(sc_bits);
                assert!(d > 0.0 && d < 6.2e-5, "subnormal scale must not be FTZ'd");
                for i in 0..32 {
                    let w = packed.qs[r * packed.row_qs_words + b * 8 + (i >> 2)];
                    let shift = (i & 3) * 8;
                    let q = (((w >> shift) & 0xFF) as u8) as i8;
                    let val = f32::from(q) * d;
                    let expected = ref_f32[r * cols + b * 32 + i];
                    assert_eq!(val.to_bits(), expected.to_bits());
                }
            }
        }
    }
}
