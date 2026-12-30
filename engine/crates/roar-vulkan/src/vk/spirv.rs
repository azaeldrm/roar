pub const RK_CONV2D_SUB: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_conv2d_sub.spv"));
pub const RK_PW_CONV2D: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_pw_conv2d.spv"));
pub const RK_DW_CONV1D: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_dw_conv1d.spv"));
pub const RK_NORM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_norm.spv"));
pub const RK_NORM_SG: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_norm_sg.spv"));
pub const RK_ELEM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_elem.spv"));
pub const RK_ROPE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_rope.spv"));
pub const RK_Q8_GEMM_F32: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_q8_gemm_f32.spv"));
pub const RK_Q8_GEMM_F32_64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_q8_gemm_f32_64.spv"));
pub const RK_Q8_GEMM_SMALLM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_q8_gemm_smallm.spv"));
pub const RK_Q8_GEMV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_q8_gemv.spv"));
pub const RK_Q8_GEMV_SG: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_q8_gemv_sg.spv"));
pub const RK_Q8_GEMV_SG_SMALL: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_q8_gemv_sg_small.spv"));
pub const RK_F32_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_f32_gemm.spv"));
pub const RK_F16_GEMM: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_f16_gemm.spv"));
pub const RK_ENC_ATTN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_enc_attn.spv"));
pub const RK_ENC_ATTN_HD64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_enc_attn_hd64.spv"));
pub const RK_ENC_ATTN_HD64_SG: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_enc_attn_hd64_sg.spv"));
pub const RK_ENC_ATTN_HD64_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_enc_attn_hd64_f16.spv"));
pub const RK_ENC_ATTN_HD128_SG: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_enc_attn_hd128_sg.spv"));
pub const RK_REL_POS_SHIFT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_rel_pos_shift.spv"));
pub const RK_REL_POS_SHIFT_SG: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_rel_pos_shift_sg.spv"));
pub const RK_DEC_ATTN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_dec_attn.spv"));
pub const RK_DEC_ATTN_SG: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_dec_attn_sg.spv"));
pub const RK_KV_WRITE: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_kv_write.spv"));
pub const RK_KV_WRITE_F16: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_kv_write_f16.spv"));
pub const RK_ARGMAX_S1: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_argmax_s1.spv"));
pub const RK_ARGMAX_S2: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_argmax_s2.spv"));
pub const RK_WHISPER_PICK_S1: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_whisper_pick_s1.spv"));
pub const RK_WHISPER_PICK_S2: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_whisper_pick_s2.spv"));
pub const RK_Q8_GEMM_MALI: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_q8_gemm_mali.spv"));
pub const RK_QUANT_ACT: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_quant_act.spv"));
pub const RK_Q8_GEMM_DP4A: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_q8_gemm_dp4a.spv"));
pub const RK_Q8_GEMM_DP4A_64: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/rk_q8_gemm_dp4a_64.spv"));

pub const ALL_CORE_SHADERS: &[(&str, &[u8])] = &[
    ("rk_conv2d_sub", RK_CONV2D_SUB),
    ("rk_pw_conv2d", RK_PW_CONV2D),
    ("rk_dw_conv1d", RK_DW_CONV1D),
    ("rk_norm", RK_NORM),
    ("rk_norm_sg", RK_NORM_SG),
    ("rk_elem", RK_ELEM),
    ("rk_rope", RK_ROPE),
    ("rk_q8_gemm_f32", RK_Q8_GEMM_F32),
    ("rk_q8_gemm_f32_64", RK_Q8_GEMM_F32_64),
    ("rk_q8_gemm_smallm", RK_Q8_GEMM_SMALLM),
    ("rk_q8_gemv", RK_Q8_GEMV),
    ("rk_q8_gemv_sg", RK_Q8_GEMV_SG),
    ("rk_q8_gemv_sg_small", RK_Q8_GEMV_SG_SMALL),
    ("rk_f32_gemm", RK_F32_GEMM),
    ("rk_f16_gemm", RK_F16_GEMM),
    ("rk_enc_attn", RK_ENC_ATTN),
    ("rk_enc_attn_hd64", RK_ENC_ATTN_HD64),
    ("rk_enc_attn_hd64_sg", RK_ENC_ATTN_HD64_SG),
    ("rk_enc_attn_hd64_f16", RK_ENC_ATTN_HD64_F16),
    ("rk_enc_attn_hd128_sg", RK_ENC_ATTN_HD128_SG),
    ("rk_rel_pos_shift", RK_REL_POS_SHIFT),
    ("rk_rel_pos_shift_sg", RK_REL_POS_SHIFT_SG),
    ("rk_dec_attn", RK_DEC_ATTN),
    ("rk_dec_attn_sg", RK_DEC_ATTN_SG),
    ("rk_kv_write", RK_KV_WRITE),
    ("rk_kv_write_f16", RK_KV_WRITE_F16),
    ("rk_argmax_s1", RK_ARGMAX_S1),
    ("rk_argmax_s2", RK_ARGMAX_S2),
    ("rk_whisper_pick_s1", RK_WHISPER_PICK_S1),
    ("rk_whisper_pick_s2", RK_WHISPER_PICK_S2),
    ("rk_q8_gemm_mali", RK_Q8_GEMM_MALI),
    ("rk_quant_act", RK_QUANT_ACT),
];

/// Compute a 64-bit FNV-1a hash over all embedded SPIR-V blobs (used in pipeline cache key).
pub fn spirv_hash() -> u64 {
    const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const FNV_PRIME: u64 = 0x0100_0000_01b3;
    let mut h = FNV_OFFSET;
    for (_, bytes) in ALL_CORE_SHADERS {
        for &b in *bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(FNV_PRIME);
        }
    }
    for &b in RK_Q8_GEMM_DP4A {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    for &b in RK_Q8_GEMM_DP4A_64 {
        h ^= u64::from(b);
        h = h.wrapping_mul(FNV_PRIME);
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_spirv_modules_have_valid_magic_and_alignment() {
        const SPIRV_MAGIC: u32 = 0x0723_0203;
        for (name, bytes) in ALL_CORE_SHADERS {
            assert!(bytes.len() >= 20, "{name} spv too small");
            assert_eq!(bytes.len() % 4, 0, "{name} spv length not multiple of 4");
            let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            assert_eq!(magic, SPIRV_MAGIC, "{name} bad SPIR-V magic");
        }
        if cfg!(roar_has_dp4a) {
            for (name, bytes) in [
                ("rk_q8_gemm_dp4a", RK_Q8_GEMM_DP4A),
                ("rk_q8_gemm_dp4a_64", RK_Q8_GEMM_DP4A_64),
            ] {
                assert!(bytes.len() >= 20, "{name} spv too small");
                assert_eq!(bytes.len() % 4, 0, "{name} spv length not multiple of 4");
                let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
                assert_eq!(magic, SPIRV_MAGIC, "{name} bad SPIR-V magic");
            }
        }
    }
}
