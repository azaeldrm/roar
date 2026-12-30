//! Shared `#[repr(C)]` wire contract matching `engine/dsp/roar_dsp/roar_wire.h` byte-for-byte.

use std::mem::{offset_of, size_of};

pub const ROAR_DSP_MAGIC: u32 = 0x520A_D501;
pub const ROAR_DSP_WIRE_VER: u32 = 3;

pub const ROAR_DSP_MAX_SLABS: usize = 16;
pub const ROAR_DSP_MAX_ENC_LAYERS: usize = 64;
pub const ROAR_DSP_MAX_DEC_LAYERS: usize = 16;
pub const ROAR_DSP_MAX_SUB_STAGES: usize = 4;
pub const ROAR_DSP_MAX_PROMPT_LEN: usize = 32;
pub const ROAR_DSP_MAX_DECODE_CHUNK: usize = 16;
pub const ROAR_DSP_MAX_BOOST_NODES: usize = 4096;
pub const ROAR_DSP_MAX_BOOST_EDGES: usize = 8192;
pub const ROAR_DSP_MAX_PARAKEET_LAYERS: usize = 32;
pub const ROAR_DSP_MAX_WHISPER_ENC_LAYERS: usize = 36;
pub const ROAR_DSP_MAX_WHISPER_DEC_LAYERS: usize = 16;
pub const ROAR_DSP_MAX_WHISPER_PROMPT: usize = 256;
pub const ROAR_DSP_MAX_WHISPER_SUPPRESS: usize = 256;
pub const ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS: usize = 16;
pub const ROAR_DSP_MAX_WHISPER_LANES: usize = 8;

pub const ROAR_DSP_METHOD_PROBE: u32 = 0;
pub const ROAR_DSP_METHOD_CLOSE: u32 = 1;
pub const ROAR_DSP_METHOD_INIT: u32 = 2;
pub const ROAR_DSP_METHOD_COHERE_ENCODE: u32 = 3;
pub const ROAR_DSP_METHOD_COHERE_DECODE_CHUNK: u32 = 4;
pub const ROAR_DSP_METHOD_SHUTDOWN: u32 = 5;
pub const ROAR_DSP_METHOD_L2_DRAIN: u32 = 6;
pub const ROAR_DSP_METHOD_SELFTEST: u32 = 7;
pub const ROAR_DSP_METHOD_PARAKEET_ENCODE: u32 = 8;
pub const ROAR_DSP_METHOD_WHISPER_ENCODE: u32 = 9;
pub const ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK: u32 = 10;
pub const ROAR_DSP_METHOD_WHISPER_DECODE_BATCH: u32 = 11;

pub const ROAR_DTYPE_Q8_0: u32 = 0;
pub const ROAR_DTYPE_F32: u32 = 1;
pub const ROAR_DTYPE_F16: u32 = 2;

pub const ROAR_INIT_HMX_ENABLE: u32 = 1 << 0;
pub const ROAR_INIT_HMX_DISABLE_ATTN: u32 = 1 << 1;

pub const ROAR_ENC_FLAG_DUMP_LAYERS: u32 = 1 << 0;
pub const ROAR_ENC_FLAG_FORCE_HVX: u32 = 1 << 1;

pub const ROAR_DEC_FLAG_FIRST_CHUNK: u32 = 1 << 0;
pub const ROAR_DEC_FLAG_UPLOAD_BOOST: u32 = 1 << 1;
pub const ROAR_DEC_FLAG_USE_BOOST: u32 = 1 << 2;
pub const ROAR_DEC_FLAG_DUMP_LOGITS: u32 = 1 << 3;
pub const ROAR_DEC_FLAG_FORCE_NO_UDMA: u32 = 1 << 4;

pub const ROAR_PARAKEET_FLAG_XSCALING: u32 = 1 << 0;
pub const ROAR_PARAKEET_FLAG_KESTREL_MASKING: u32 = 1 << 1;
pub const ROAR_PARAKEET_FLAG_MASK_AFTER_POINTWISE: u32 = 1 << 2;
pub const ROAR_PARAKEET_FLAG_CONV_NORM_LN: u32 = 1 << 3;

pub const ROAR_WDEC_FLAG_FIRST_CHUNK: u32 = 1 << 0;
pub const ROAR_WDEC_FLAG_DUMP_LOGITS: u32 = 1 << 1;
pub const ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY: u32 = 1 << 2;
pub const ROAR_WDEC_FLAG_FORCE_NO_UDMA: u32 = 1 << 3;
pub const ROAR_WDEC_FLAG_ALLOW_HMX: u32 = 1 << 4;

pub const ROAR_SELFTEST_Q8_GEMV: u32 = 1;
pub const ROAR_SELFTEST_HMX_F16_GEMM: u32 = 2;
pub const ROAR_SELFTEST_HMX_BIDIR_ATTN: u32 = 3;
pub const ROAR_SELFTEST_DW_CONV1D: u32 = 4;
pub const ROAR_SELFTEST_RMS_NORM: u32 = 5;
pub const ROAR_SELFTEST_PHRASE_BOOST: u32 = 6;
pub const ROAR_SELFTEST_UDMA_COPY: u32 = 7;
pub const ROAR_SELFTEST_HMX_SWIGLU: u32 = 8;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarDspProbeOut {
    pub magic: u32,
    pub wire_ver: u32,
    pub dsp_arch: u32,
    pub vtcm_total_bytes: u32,
    pub vtcm_avail_bytes: u32,
    pub hvx_units: u32,
    pub hmx_compiled: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarDspInitIn {
    pub req_threads: u32,
    pub req_vtcm_bytes: u32,
    pub udma_mode: u32,
    pub hmx_flags: u32,
    pub reserved: [u32; 4],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarDspInitOut {
    pub status: i32,
    pub vtcm_bytes: u32,
    pub n_threads: u32,
    pub pwr_mask: u32,
    pub udma_ok: u32,
    pub udma_rc: i32,
    pub hmx_ok: u32,
    pub hmx_step: u32,
    pub hmx_rc: i32,
    pub reserved: [u32; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarMatDesc {
    pub slab_id: u32,
    pub qs_off: u32,
    pub sc_off: u32,
    pub rows: u32,
    pub cols: u32,
    pub row_stride: u32,
    pub sc_stride: u32,
    pub dtype: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarVecDesc {
    pub slab_id: u32,
    pub off: u32,
    pub len: u32,
    pub dtype: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarCohereEncLayerDesc {
    pub norm_ff1: RoarVecDesc,
    pub norm_attn: RoarVecDesc,
    pub attn_q_norm: RoarVecDesc,
    pub attn_k_norm: RoarVecDesc,
    pub norm_conv: RoarVecDesc,
    pub norm_ff2: RoarVecDesc,

    pub ff1_gate_w: RoarMatDesc,
    pub ff1_up_w: RoarMatDesc,
    pub ff1_down_w: RoarMatDesc,
    pub ff1_gate_b: RoarVecDesc,
    pub ff1_up_b: RoarVecDesc,
    pub ff1_down_b: RoarVecDesc,

    pub attn_q_w: RoarMatDesc,
    pub attn_k_w: RoarMatDesc,
    pub attn_v_w: RoarMatDesc,
    pub attn_out_w: RoarMatDesc,
    pub attn_out_b: RoarVecDesc,

    pub conv_pw1_w: RoarMatDesc,
    pub conv_pw2_w: RoarMatDesc,
    pub conv_pw1_b: RoarVecDesc,
    pub conv_pw2_b: RoarVecDesc,
    pub conv_dw_w: RoarVecDesc,
    pub conv_dw_b: RoarVecDesc,
    pub conv_bn_alpha: RoarVecDesc,
    pub conv_bn_beta: RoarVecDesc,

    pub ff2_gate_w: RoarMatDesc,
    pub ff2_up_w: RoarMatDesc,
    pub ff2_down_w: RoarMatDesc,
    pub ff2_gate_b: RoarVecDesc,
    pub ff2_up_b: RoarVecDesc,
    pub ff2_down_b: RoarVecDesc,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarCohereDecLayerDesc {
    pub norm_self: RoarVecDesc,
    pub self_q_norm: RoarVecDesc,
    pub self_k_norm: RoarVecDesc,
    pub norm_cross: RoarVecDesc,
    pub cross_q_norm: RoarVecDesc,
    pub cross_k_norm: RoarVecDesc,
    pub norm_ff: RoarVecDesc,

    pub self_q_w: RoarMatDesc,
    pub self_k_w: RoarMatDesc,
    pub self_v_w: RoarMatDesc,
    pub self_out_w: RoarMatDesc,

    pub cross_q_w: RoarMatDesc,
    pub cross_k_w: RoarMatDesc,
    pub cross_v_w: RoarMatDesc,
    pub cross_out_w: RoarMatDesc,

    pub ff_gate_w: RoarMatDesc,
    pub ff_up_w: RoarMatDesc,
    pub ff_down_w: RoarMatDesc,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RoarCohereModelDesc {
    pub slab_va: [u64; ROAR_DSP_MAX_SLABS],
    pub session_slab_va: u64,

    pub n_slabs: u32,
    pub session_slab_bytes: u32,

    pub enc_n_layers: u32,
    pub enc_d_model: u32,
    pub enc_n_heads: u32,
    pub enc_head_dim: u32,
    pub enc_d_ff: u32,
    pub enc_conv_kernel: u32,
    pub sub_n_stages: u32,
    pub sub_channels: u32,
    pub sub_kernel: u32,
    pub sub_stride: u32,
    pub n_mels: u32,
    pub max_enc_frames: u32,
    pub enc_ffn_scale: f32,
    pub enc_rms_eps: f32,
    pub enc_rope_theta: f32,
    pub _pad0: u32,

    pub dec_n_layers: u32,
    pub dec_d_model: u32,
    pub dec_n_heads: u32,
    pub dec_n_kv_heads: u32,
    pub dec_head_dim: u32,
    pub dec_d_ff: u32,
    pub vocab_size: u32,
    pub max_ctx: u32,
    pub dec_rms_eps: f32,
    pub dec_rope_theta: f32,
    pub eos_id: i32,
    pub _pad1: u32,

    pub conv0_w: RoarVecDesc,
    pub conv0_b: RoarVecDesc,
    pub dw_w: [RoarVecDesc; ROAR_DSP_MAX_SUB_STAGES],
    pub dw_b: [RoarVecDesc; ROAR_DSP_MAX_SUB_STAGES],
    pub pw_w: [RoarVecDesc; ROAR_DSP_MAX_SUB_STAGES],
    pub pw_b: [RoarVecDesc; ROAR_DSP_MAX_SUB_STAGES],
    pub pre_out_w: RoarMatDesc,
    pub pre_out_b: RoarVecDesc,

    pub enc_final_norm: RoarVecDesc,
    pub enc_dec_proj: RoarMatDesc,
    pub dec_embed: RoarMatDesc,
    pub dec_final_norm: RoarVecDesc,

    pub enc_layers: [RoarCohereEncLayerDesc; ROAR_DSP_MAX_ENC_LAYERS],
    pub dec_layers: [RoarCohereDecLayerDesc; ROAR_DSP_MAX_DEC_LAYERS],
}

impl Default for RoarCohereModelDesc {
    fn default() -> Self {
        Self {
            slab_va: [0; ROAR_DSP_MAX_SLABS],
            session_slab_va: 0,
            n_slabs: 0,
            session_slab_bytes: 0,
            enc_n_layers: 0,
            enc_d_model: 0,
            enc_n_heads: 0,
            enc_head_dim: 0,
            enc_d_ff: 0,
            enc_conv_kernel: 0,
            sub_n_stages: 0,
            sub_channels: 0,
            sub_kernel: 0,
            sub_stride: 0,
            n_mels: 0,
            max_enc_frames: 0,
            enc_ffn_scale: 0.0,
            enc_rms_eps: 0.0,
            enc_rope_theta: 0.0,
            _pad0: 0,
            dec_n_layers: 0,
            dec_d_model: 0,
            dec_n_heads: 0,
            dec_n_kv_heads: 0,
            dec_head_dim: 0,
            dec_d_ff: 0,
            vocab_size: 0,
            max_ctx: 0,
            dec_rms_eps: 0.0,
            dec_rope_theta: 0.0,
            eos_id: 0,
            _pad1: 0,
            conv0_w: RoarVecDesc::default(),
            conv0_b: RoarVecDesc::default(),
            dw_w: [RoarVecDesc::default(); ROAR_DSP_MAX_SUB_STAGES],
            dw_b: [RoarVecDesc::default(); ROAR_DSP_MAX_SUB_STAGES],
            pw_w: [RoarVecDesc::default(); ROAR_DSP_MAX_SUB_STAGES],
            pw_b: [RoarVecDesc::default(); ROAR_DSP_MAX_SUB_STAGES],
            pre_out_w: RoarMatDesc::default(),
            pre_out_b: RoarVecDesc::default(),
            enc_final_norm: RoarVecDesc::default(),
            enc_dec_proj: RoarMatDesc::default(),
            dec_embed: RoarMatDesc::default(),
            dec_final_norm: RoarVecDesc::default(),
            enc_layers: [RoarCohereEncLayerDesc::default(); ROAR_DSP_MAX_ENC_LAYERS],
            dec_layers: [RoarCohereDecLayerDesc::default(); ROAR_DSP_MAX_DEC_LAYERS],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarCohereEncodeIn {
    pub dump_va: u64,
    pub dump_cap_bytes: u64,
    pub n_mel_frames: u32,
    pub n_mel_valid: u32,
    pub flags: u32,
    pub reserved: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarCohereEncodeOut {
    pub dump_written_bytes: u64,
    pub status: i32,
    pub t_valid: u32,
    pub stem_us: u32,
    pub enc_us: u32,
    pub cross_kv_us: u32,
    pub hmx_used: u32,
    pub qkv_us: u32,
    pub attn_us: u32,
    pub conv_us: u32,
    pub ffn_us: u32,
    pub norm_us: u32,
    pub other_us: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarPhraseBoostHeaderWire {
    pub n_nodes: u32,
    pub n_edges: u32,
    pub eos_id: i32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarPhraseBoostNodeWire {
    pub fail: u16,
    pub child_off: u16,
    pub child_len: u16,
    pub _pad: u16,
    pub earned: f32,
    pub locked: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarPhraseBoostEdgeWire {
    pub token: i32,
    pub target: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RoarCohereDecodeIn {
    pub logits_dump_va: u64,
    pub logits_dump_cap: u64,
    pub t_valid: u32,
    pub n_past: u32,
    pub max_steps: u32,
    pub flags: u32,
    pub boost_state: u32,
    pub prompt_len: u32,
    pub eos_id: i32,
    pub max_ctx: u32,
    pub prompt_tokens: [i32; ROAR_DSP_MAX_PROMPT_LEN],
}

impl Default for RoarCohereDecodeIn {
    fn default() -> Self {
        Self {
            logits_dump_va: 0,
            logits_dump_cap: 0,
            t_valid: 0,
            n_past: 0,
            max_steps: 0,
            flags: 0,
            boost_state: 0,
            prompt_len: 0,
            eos_id: 0,
            max_ctx: 0,
            prompt_tokens: [0; ROAR_DSP_MAX_PROMPT_LEN],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarCohereDecodeOut {
    pub status: i32,
    pub n_generated: u32,
    pub new_n_past: u32,
    pub new_boost_state: u32,
    pub eos_hit: u32,
    pub decode_us: u32,
    pub udma_used: u32,
    pub logits_written_steps: u32,
    pub tokens: [i32; ROAR_DSP_MAX_DECODE_CHUNK],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarSelftestIn {
    pub op: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub nh: u32,
    pub hd: u32,
    pub flags: u32,
    pub extra_i32: i32,
    pub extra_f32: f32,
    pub row_stride: u32,
    pub sc_stride: u32,
    pub aux_u32: u32,
    pub aux_va: u64,
    pub aux2_va: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarSelftestOut {
    pub status: i32,
    pub elapsed_us: u32,
    pub out_i32: i32,
    pub out_u32: u32,
    pub out_f32: f32,
    pub reserved: [u32; 3],
}

/* ============================================================================
 * Method 8: Parakeet FastConformer Encoder
 * ============================================================================ */

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarParakeetEncLayerDesc {
    pub norm_ff1_w: RoarVecDesc,
    pub norm_ff1_b: RoarVecDesc,
    pub norm_attn_w: RoarVecDesc,
    pub norm_attn_b: RoarVecDesc,
    pub norm_conv_w: RoarVecDesc,
    pub norm_conv_b: RoarVecDesc,
    pub norm_ff2_w: RoarVecDesc,
    pub norm_ff2_b: RoarVecDesc,
    pub norm_out_w: RoarVecDesc,
    pub norm_out_b: RoarVecDesc,

    pub ff1_lin1_w: RoarMatDesc,
    pub ff1_lin1_b: RoarVecDesc,
    pub ff1_lin2_w: RoarMatDesc,
    pub ff1_lin2_b: RoarVecDesc,

    pub attn_q_w: RoarMatDesc,
    pub attn_q_b: RoarVecDesc,
    pub attn_k_w: RoarMatDesc,
    pub attn_k_b: RoarVecDesc,
    pub attn_v_w: RoarMatDesc,
    pub attn_v_b: RoarVecDesc,
    pub attn_pos_w: RoarMatDesc,
    pub attn_out_w: RoarMatDesc,
    pub attn_out_b: RoarVecDesc,
    pub pos_bias_u: RoarVecDesc,
    pub pos_bias_v: RoarVecDesc,

    pub conv_pw1_w: RoarMatDesc,
    pub conv_pw1_b: RoarVecDesc,
    pub conv_dw_w: RoarVecDesc,
    pub conv_dw_b: RoarVecDesc,
    pub conv_norm_a: RoarVecDesc,
    pub conv_norm_b: RoarVecDesc,
    pub conv_pw2_w: RoarMatDesc,
    pub conv_pw2_b: RoarVecDesc,

    pub ff2_lin1_w: RoarMatDesc,
    pub ff2_lin1_b: RoarVecDesc,
    pub ff2_lin2_w: RoarMatDesc,
    pub ff2_lin2_b: RoarVecDesc,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RoarParakeetModelDesc {
    pub slab_va: [u64; ROAR_DSP_MAX_SLABS],
    pub session_slab_va: u64,

    pub n_slabs: u32,
    pub session_slab_bytes: u32,

    pub enc_n_layers: u32,
    pub enc_d_model: u32,
    pub enc_n_heads: u32,
    pub enc_head_dim: u32,
    pub enc_d_ff: u32,
    pub enc_conv_kernel: u32,
    pub sub_channels: u32,
    pub n_mels: u32,
    pub max_enc_frames: u32,
    pub flags: u32,
    pub att_context_left: i32,
    pub att_context_right: i32,
    pub conv_context_left: i32,
    pub conv_context_right: i32,
    pub norm_eps: f32,
    pub _pad0: u32,

    pub conv0_w: RoarVecDesc,
    pub conv0_b: RoarVecDesc,
    pub conv2_w: RoarVecDesc,
    pub conv2_b: RoarVecDesc,
    pub conv3_w: RoarVecDesc,
    pub conv3_b: RoarVecDesc,
    pub conv5_w: RoarVecDesc,
    pub conv5_b: RoarVecDesc,
    pub conv6_w: RoarVecDesc,
    pub conv6_b: RoarVecDesc,
    pub pre_out_w: RoarMatDesc,
    pub pre_out_b: RoarVecDesc,

    pub layers: [RoarParakeetEncLayerDesc; ROAR_DSP_MAX_PARAKEET_LAYERS],
}

impl Default for RoarParakeetModelDesc {
    fn default() -> Self {
        Self {
            slab_va: [0; ROAR_DSP_MAX_SLABS],
            session_slab_va: 0,
            n_slabs: 0,
            session_slab_bytes: 0,
            enc_n_layers: 0,
            enc_d_model: 0,
            enc_n_heads: 0,
            enc_head_dim: 0,
            enc_d_ff: 0,
            enc_conv_kernel: 0,
            sub_channels: 0,
            n_mels: 0,
            max_enc_frames: 0,
            flags: 0,
            att_context_left: -1,
            att_context_right: -1,
            conv_context_left: -1,
            conv_context_right: -1,
            norm_eps: 1e-5,
            _pad0: 0,
            conv0_w: RoarVecDesc::default(),
            conv0_b: RoarVecDesc::default(),
            conv2_w: RoarVecDesc::default(),
            conv2_b: RoarVecDesc::default(),
            conv3_w: RoarVecDesc::default(),
            conv3_b: RoarVecDesc::default(),
            conv5_w: RoarVecDesc::default(),
            conv5_b: RoarVecDesc::default(),
            conv6_w: RoarVecDesc::default(),
            conv6_b: RoarVecDesc::default(),
            pre_out_w: RoarMatDesc::default(),
            pre_out_b: RoarVecDesc::default(),
            layers: [RoarParakeetEncLayerDesc::default(); ROAR_DSP_MAX_PARAKEET_LAYERS],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarParakeetEncodeIn {
    pub dump_va: u64,
    pub dump_cap_bytes: u64,
    pub n_mel_frames: u32,
    pub stage_valid_len: [u32; 4],
    pub flags: u32,
    pub reserved: [u32; 2],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarParakeetEncodeOut {
    pub dump_written_bytes: u64,
    pub status: i32,
    pub t_full: u32,
    pub t_valid: u32,
    pub stem_us: u32,
    pub enc_us: u32,
    pub hmx_used: u32,
    pub qkv_us: u32,
    pub attn_us: u32,
    pub conv_us: u32,
    pub ffn_us: u32,
    pub norm_us: u32,
    pub other_us: u32,
}

/* ============================================================================
 * Methods 9 & 10: OpenAI Whisper
 * ============================================================================ */

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarWhisperEncLayerDesc {
    pub norm_attn_w: RoarVecDesc,
    pub norm_attn_b: RoarVecDesc,
    pub attn_q_w: RoarMatDesc,
    pub attn_q_b: RoarVecDesc,
    pub attn_k_w: RoarMatDesc,
    pub attn_v_w: RoarMatDesc,
    pub attn_v_b: RoarVecDesc,
    pub attn_out_w: RoarMatDesc,
    pub attn_out_b: RoarVecDesc,

    pub norm_ffn_w: RoarVecDesc,
    pub norm_ffn_b: RoarVecDesc,
    pub ffn_fc1_w: RoarMatDesc,
    pub ffn_fc1_b: RoarVecDesc,
    pub ffn_fc2_w: RoarMatDesc,
    pub ffn_fc2_b: RoarVecDesc,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarWhisperDecLayerDesc {
    pub norm_self_w: RoarVecDesc,
    pub norm_self_b: RoarVecDesc,
    pub self_q_w: RoarMatDesc,
    pub self_q_b: RoarVecDesc,
    pub self_k_w: RoarMatDesc,
    pub self_v_w: RoarMatDesc,
    pub self_v_b: RoarVecDesc,
    pub self_out_w: RoarMatDesc,
    pub self_out_b: RoarVecDesc,

    pub norm_cross_w: RoarVecDesc,
    pub norm_cross_b: RoarVecDesc,
    pub cross_q_w: RoarMatDesc,
    pub cross_q_b: RoarVecDesc,
    pub cross_k_w: RoarMatDesc,
    pub cross_v_w: RoarMatDesc,
    pub cross_v_b: RoarVecDesc,
    pub cross_out_w: RoarMatDesc,
    pub cross_out_b: RoarVecDesc,

    pub norm_ffn_w: RoarVecDesc,
    pub norm_ffn_b: RoarVecDesc,
    pub ffn_fc1_w: RoarMatDesc,
    pub ffn_fc1_b: RoarVecDesc,
    pub ffn_fc2_w: RoarMatDesc,
    pub ffn_fc2_b: RoarVecDesc,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RoarWhisperModelDesc {
    pub slab_va: [u64; ROAR_DSP_MAX_SLABS],
    pub session_slab_va: u64,

    pub n_slabs: u32,
    pub session_slab_bytes: u32,

    pub enc_n_layers: u32,
    pub enc_d_model: u32,
    pub enc_n_heads: u32,
    pub enc_head_dim: u32,
    pub enc_ffn_dim: u32,
    pub n_mels: u32,
    pub enc_max_pos: u32,
    pub dec_n_layers: u32,
    pub dec_d_model: u32,
    pub dec_n_heads: u32,
    pub dec_head_dim: u32,
    pub dec_ffn_dim: u32,
    pub dec_max_ctx: u32,
    pub vocab_size: u32,
    pub norm_eps: f32,
    pub eos_id: i32,
    pub no_speech_id: i32,
    pub timestamp_begin: i32,
    pub _pad0: u32,
    pub _pad1: u32,

    pub conv0_w: RoarMatDesc,
    pub conv0_b: RoarVecDesc,
    pub conv1_w: RoarMatDesc,
    pub conv1_b: RoarVecDesc,

    pub enc_pos_emb: RoarVecDesc,
    pub enc_final_norm_w: RoarVecDesc,
    pub enc_final_norm_b: RoarVecDesc,
    pub dec_token_embd: RoarMatDesc,
    pub dec_pos_emb: RoarVecDesc,
    pub dec_final_norm_w: RoarVecDesc,
    pub dec_final_norm_b: RoarVecDesc,

    pub enc_layers: [RoarWhisperEncLayerDesc; ROAR_DSP_MAX_WHISPER_ENC_LAYERS],
    pub dec_layers: [RoarWhisperDecLayerDesc; ROAR_DSP_MAX_WHISPER_DEC_LAYERS],
}

impl Default for RoarWhisperModelDesc {
    fn default() -> Self {
        Self {
            slab_va: [0; ROAR_DSP_MAX_SLABS],
            session_slab_va: 0,
            n_slabs: 0,
            session_slab_bytes: 0,
            enc_n_layers: 0,
            enc_d_model: 0,
            enc_n_heads: 0,
            enc_head_dim: 0,
            enc_ffn_dim: 0,
            n_mels: 0,
            enc_max_pos: 0,
            dec_n_layers: 0,
            dec_d_model: 0,
            dec_n_heads: 0,
            dec_head_dim: 0,
            dec_ffn_dim: 0,
            dec_max_ctx: 0,
            vocab_size: 0,
            norm_eps: 1e-5,
            eos_id: 0,
            no_speech_id: 0,
            timestamp_begin: 0,
            _pad0: 0,
            _pad1: 0,
            conv0_w: RoarMatDesc::default(),
            conv0_b: RoarVecDesc::default(),
            conv1_w: RoarMatDesc::default(),
            conv1_b: RoarVecDesc::default(),
            enc_pos_emb: RoarVecDesc::default(),
            enc_final_norm_w: RoarVecDesc::default(),
            enc_final_norm_b: RoarVecDesc::default(),
            dec_token_embd: RoarMatDesc::default(),
            dec_pos_emb: RoarVecDesc::default(),
            dec_final_norm_w: RoarVecDesc::default(),
            dec_final_norm_b: RoarVecDesc::default(),
            enc_layers: [RoarWhisperEncLayerDesc::default(); ROAR_DSP_MAX_WHISPER_ENC_LAYERS],
            dec_layers: [RoarWhisperDecLayerDesc::default(); ROAR_DSP_MAX_WHISPER_DEC_LAYERS],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarWhisperEncodeIn {
    pub dump_va: u64,
    pub dump_cap_bytes: u64,
    pub n_mel_frames: u32,
    pub flags: u32,
    pub lane_kv_bytes: u32,
    pub _pad_kv: u32,
    pub lane_kv_va: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarWhisperEncodeOut {
    pub dump_written_bytes: u64,
    pub status: i32,
    pub t_enc: u32,
    pub stem_us: u32,
    pub enc_us: u32,
    pub cross_kv_us: u32,
    pub hmx_used: u32,
    pub qkv_us: u32,
    pub attn_us: u32,
    pub conv_us: u32,
    pub ffn_us: u32,
    pub norm_us: u32,
    pub other_us: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RoarWhisperDecodeIn {
    pub logits_dump_va: u64,
    pub logits_dump_cap: u64,
    pub lane_kv_va: u64,
    pub lane_kv_bytes: u32,
    pub _pad_kv: u32,
    pub t_enc: u32,
    pub n_past: u32,
    pub max_steps: u32,
    pub flags: u32,
    pub prompt_len: u32,
    pub sot_row_idx: i32,
    pub eos_id: i32,
    pub no_speech_id: i32,
    pub n_suppress: u32,
    pub n_begin_suppress: u32,
    pub is_begin_step: u32,
    pub _pad0: u32,
    pub prompt_tokens: [i32; ROAR_DSP_MAX_WHISPER_PROMPT],
    pub suppress_tokens: [i32; ROAR_DSP_MAX_WHISPER_SUPPRESS],
    pub begin_suppress_tokens: [i32; ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS],
}

impl Default for RoarWhisperDecodeIn {
    fn default() -> Self {
        Self {
            logits_dump_va: 0,
            logits_dump_cap: 0,
            lane_kv_va: 0,
            lane_kv_bytes: 0,
            _pad_kv: 0,
            t_enc: 0,
            n_past: 0,
            max_steps: 0,
            flags: 0,
            prompt_len: 0,
            sot_row_idx: -1,
            eos_id: 0,
            no_speech_id: -1,
            n_suppress: 0,
            n_begin_suppress: 0,
            is_begin_step: 0,
            _pad0: 0,
            prompt_tokens: [0; ROAR_DSP_MAX_WHISPER_PROMPT],
            suppress_tokens: [0; ROAR_DSP_MAX_WHISPER_SUPPRESS],
            begin_suppress_tokens: [0; ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarWhisperDecodeOut {
    pub status: i32,
    pub n_generated: u32,
    pub new_n_past: u32,
    pub eos_hit: u32,
    pub decode_us: u32,
    pub udma_used: u32,
    pub logits_written_steps: u32,
    pub sot_no_speech_prob: f32,
    pub tokens: [i32; ROAR_DSP_MAX_DECODE_CHUNK],
    pub token_logprobs: [f32; ROAR_DSP_MAX_DECODE_CHUNK],
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct RoarWhisperDecodeBatchIn {
    pub lane_kv_va: [u64; ROAR_DSP_MAX_WHISPER_LANES],
    pub lane_kv_bytes: [u32; ROAR_DSP_MAX_WHISPER_LANES],
    pub t_enc: [u32; ROAR_DSP_MAX_WHISPER_LANES],
    pub n_past: [u32; ROAR_DSP_MAX_WHISPER_LANES],
    pub prompt_len: [u32; ROAR_DSP_MAX_WHISPER_LANES],
    pub sot_row_idx: [i32; ROAR_DSP_MAX_WHISPER_LANES],
    pub is_begin_step: [u32; ROAR_DSP_MAX_WHISPER_LANES],
    pub lane_active_mask: u32,
    pub n_lanes: u32,
    pub max_steps: u32,
    pub flags: u32,
    pub eos_id: i32,
    pub no_speech_id: i32,
    pub n_suppress: u32,
    pub n_begin_suppress: u32,
    pub prompt_tokens: [[i32; ROAR_DSP_MAX_WHISPER_PROMPT]; ROAR_DSP_MAX_WHISPER_LANES],
    pub suppress_tokens: [i32; ROAR_DSP_MAX_WHISPER_SUPPRESS],
    pub begin_suppress_tokens: [i32; ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS],
}

impl Default for RoarWhisperDecodeBatchIn {
    fn default() -> Self {
        Self {
            lane_kv_va: [0; ROAR_DSP_MAX_WHISPER_LANES],
            lane_kv_bytes: [0; ROAR_DSP_MAX_WHISPER_LANES],
            t_enc: [0; ROAR_DSP_MAX_WHISPER_LANES],
            n_past: [0; ROAR_DSP_MAX_WHISPER_LANES],
            prompt_len: [0; ROAR_DSP_MAX_WHISPER_LANES],
            sot_row_idx: [-1; ROAR_DSP_MAX_WHISPER_LANES],
            is_begin_step: [0; ROAR_DSP_MAX_WHISPER_LANES],
            lane_active_mask: 0,
            n_lanes: 0,
            max_steps: 0,
            flags: 0,
            eos_id: 0,
            no_speech_id: -1,
            n_suppress: 0,
            n_begin_suppress: 0,
            prompt_tokens: [[0; ROAR_DSP_MAX_WHISPER_PROMPT]; ROAR_DSP_MAX_WHISPER_LANES],
            suppress_tokens: [0; ROAR_DSP_MAX_WHISPER_SUPPRESS],
            begin_suppress_tokens: [0; ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS],
        }
    }
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct RoarWhisperDecodeBatchOut {
    pub status: i32,
    pub decode_us: u32,
    pub udma_used: u32,
    pub hmx_used: u32,
    pub n_generated: [u32; ROAR_DSP_MAX_WHISPER_LANES],
    pub new_n_past: [u32; ROAR_DSP_MAX_WHISPER_LANES],
    pub eos_hit: [u32; ROAR_DSP_MAX_WHISPER_LANES],
    pub sot_no_speech_prob: [f32; ROAR_DSP_MAX_WHISPER_LANES],
    pub tokens: [[i32; ROAR_DSP_MAX_DECODE_CHUNK]; ROAR_DSP_MAX_WHISPER_LANES],
    pub token_logprobs: [[f32; ROAR_DSP_MAX_DECODE_CHUNK]; ROAR_DSP_MAX_WHISPER_LANES],
}

const _: () = {
    assert!(size_of::<RoarDspProbeOut>() == 32);
    assert!(size_of::<RoarDspInitIn>() == 32);
    assert!(size_of::<RoarDspInitOut>() == 48);
    assert!(size_of::<RoarMatDesc>() == 32);
    assert!(size_of::<RoarVecDesc>() == 16);
    assert!(size_of::<RoarCohereEncLayerDesc>() == 12 * 32 + 19 * 16);
    assert!(size_of::<RoarCohereDecLayerDesc>() == 11 * 32 + 7 * 16);
    assert!(offset_of!(RoarCohereModelDesc, session_slab_va) == 128);
    assert!(offset_of!(RoarCohereModelDesc, n_slabs) == 136);
    assert!(size_of::<RoarCohereModelDesc>().is_multiple_of(8));
    assert!(size_of::<RoarCohereEncodeIn>() == 32);
    assert!(size_of::<RoarCohereEncodeOut>() == 56);
    assert!(size_of::<RoarPhraseBoostHeaderWire>() == 16);
    assert!(size_of::<RoarPhraseBoostNodeWire>() == 16);
    assert!(size_of::<RoarPhraseBoostEdgeWire>() == 8);
    assert!(size_of::<RoarCohereDecodeIn>() == 176);
    assert!(size_of::<RoarCohereDecodeOut>() == 96);
    assert!(size_of::<RoarSelftestIn>() == 64);
    assert!(size_of::<RoarSelftestOut>() == 32);
    assert!(size_of::<RoarParakeetEncLayerDesc>() == 11 * 32 + 26 * 16);
    assert!(offset_of!(RoarParakeetModelDesc, session_slab_va) == 128);
    assert!(offset_of!(RoarParakeetModelDesc, n_slabs) == 136);
    assert!(size_of::<RoarParakeetModelDesc>().is_multiple_of(8));
    assert!(size_of::<RoarParakeetEncodeIn>() == 48);
    assert!(size_of::<RoarParakeetEncodeOut>() == 56);
    assert!(size_of::<RoarWhisperEncLayerDesc>() == 6 * 32 + 9 * 16);
    assert!(size_of::<RoarWhisperDecLayerDesc>() == 10 * 32 + 14 * 16);
    assert!(offset_of!(RoarWhisperModelDesc, session_slab_va) == 128);
    assert!(offset_of!(RoarWhisperModelDesc, n_slabs) == 136);
    assert!(size_of::<RoarWhisperModelDesc>().is_multiple_of(8));
    assert!(size_of::<RoarWhisperEncodeIn>() == 40);
    assert!(offset_of!(RoarWhisperEncodeIn, lane_kv_bytes) == 24);
    assert!(offset_of!(RoarWhisperEncodeIn, lane_kv_va) == 32);
    assert!(size_of::<RoarWhisperEncodeOut>() == 56);
    assert!(size_of::<RoarWhisperDecodeIn>() == 2192);
    assert!(offset_of!(RoarWhisperDecodeIn, lane_kv_va) == 16);
    assert!(offset_of!(RoarWhisperDecodeIn, lane_kv_bytes) == 24);
    assert!(offset_of!(RoarWhisperDecodeIn, t_enc) == 32);
    assert!(offset_of!(RoarWhisperDecodeIn, prompt_tokens) == 80);
    assert!(offset_of!(RoarWhisperDecodeIn, suppress_tokens) == 1104);
    assert!(offset_of!(RoarWhisperDecodeIn, begin_suppress_tokens) == 2128);
    assert!(size_of::<RoarWhisperDecodeOut>() == 160);
    assert!(size_of::<RoarWhisperDecodeBatchIn>() == 9568);
    assert!(offset_of!(RoarWhisperDecodeBatchIn, lane_kv_bytes) == 64);
    assert!(offset_of!(RoarWhisperDecodeBatchIn, t_enc) == 96);
    assert!(offset_of!(RoarWhisperDecodeBatchIn, n_past) == 128);
    assert!(offset_of!(RoarWhisperDecodeBatchIn, prompt_len) == 160);
    assert!(offset_of!(RoarWhisperDecodeBatchIn, sot_row_idx) == 192);
    assert!(offset_of!(RoarWhisperDecodeBatchIn, is_begin_step) == 224);
    assert!(offset_of!(RoarWhisperDecodeBatchIn, lane_active_mask) == 256);
    assert!(offset_of!(RoarWhisperDecodeBatchIn, prompt_tokens) == 288);
    assert!(offset_of!(RoarWhisperDecodeBatchIn, suppress_tokens) == 8480);
    assert!(offset_of!(RoarWhisperDecodeBatchIn, begin_suppress_tokens) == 9504);
    assert!(size_of::<RoarWhisperDecodeBatchOut>() == 1168);
    assert!(offset_of!(RoarWhisperDecodeBatchOut, n_generated) == 16);
    assert!(offset_of!(RoarWhisperDecodeBatchOut, new_n_past) == 48);
    assert!(offset_of!(RoarWhisperDecodeBatchOut, eos_hit) == 80);
    assert!(offset_of!(RoarWhisperDecodeBatchOut, sot_no_speech_prob) == 112);
    assert!(offset_of!(RoarWhisperDecodeBatchOut, tokens) == 144);
    assert!(offset_of!(RoarWhisperDecodeBatchOut, token_logprobs) == 656);
};
