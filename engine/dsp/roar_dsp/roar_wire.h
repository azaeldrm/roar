/* SPDX-License-Identifier: MIT
 * Shared host <-> Hexagon DSP wire contract for Roar Slice 2 (Cohere Transcribe 2).
 * Every struct uses explicit 8-byte alignment for u64 fields and zero implicit padding,
 * so layouts are byte-for-byte identical on ILP32 Hexagon and LP64 x86_64/aarch64 hosts.
 */
#ifndef ROAR_DSP_WIRE_H
#define ROAR_DSP_WIRE_H

#include <stddef.h>
#include <stdint.h>

#define ROAR_DSP_MAGIC             0x520AD501u
#define ROAR_DSP_WIRE_VER          3u

#define ROAR_DSP_MAX_SLABS         16u
#define ROAR_DSP_MAX_ENC_LAYERS    64u
#define ROAR_DSP_MAX_DEC_LAYERS    16u
#define ROAR_DSP_MAX_SUB_STAGES    4u
#define ROAR_DSP_MAX_PROMPT_LEN    32u
#define ROAR_DSP_MAX_DECODE_CHUNK  16u
#define ROAR_DSP_MAX_BOOST_NODES   4096u
#define ROAR_DSP_MAX_BOOST_EDGES   8192u
#define ROAR_DSP_MAX_PARAKEET_LAYERS       32u
#define ROAR_DSP_MAX_WHISPER_ENC_LAYERS    36u
#define ROAR_DSP_MAX_WHISPER_DEC_LAYERS    16u
#define ROAR_DSP_MAX_WHISPER_PROMPT        256u
#define ROAR_DSP_MAX_WHISPER_SUPPRESS      256u
#define ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS 16u
#define ROAR_DSP_MAX_WHISPER_LANES          8u

/* FastRPC method IDs (packed in sc = (method<<24)|(n_in<<16)|(n_out<<8)) */
enum {
    ROAR_DSP_METHOD_PROBE                = 0u,
    ROAR_DSP_METHOD_CLOSE                = 1u,
    ROAR_DSP_METHOD_INIT                 = 2u,
    ROAR_DSP_METHOD_COHERE_ENCODE        = 3u,
    ROAR_DSP_METHOD_COHERE_DECODE_CHUNK  = 4u,
    ROAR_DSP_METHOD_SHUTDOWN             = 5u,
    ROAR_DSP_METHOD_L2_DRAIN             = 6u,
    ROAR_DSP_METHOD_SELFTEST             = 7u,
    ROAR_DSP_METHOD_PARAKEET_ENCODE      = 8u,
    ROAR_DSP_METHOD_WHISPER_ENCODE       = 9u,
    ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK = 10u,
    ROAR_DSP_METHOD_WHISPER_DECODE_BATCH = 11u,
};

/* Weight matrix dtypes */
enum {
    ROAR_DTYPE_Q8_0 = 0u, /* 128B-aligned planar SoA: qs[rows, row_stride] i8 + sc[rows, sc_stride] u16 */
    ROAR_DTYPE_F32  = 1u,
    ROAR_DTYPE_F16  = 2u,
};

/* Init flags */
enum {
    ROAR_INIT_HMX_ENABLE       = 1u << 0,
    ROAR_INIT_HMX_DISABLE_ATTN = 1u << 1,
};

/* Encode flags */
enum {
    ROAR_ENC_FLAG_DUMP_LAYERS     = 1u << 0,
    ROAR_ENC_FLAG_FORCE_HVX       = 1u << 1, /* bypass HMX for A/B testing */
};

/* Decode flags */
enum {
    ROAR_DEC_FLAG_FIRST_CHUNK      = 1u << 0, /* run prompt prefill (prompt_len tokens) before decode loop */
    ROAR_DEC_FLAG_UPLOAD_BOOST     = 1u << 1, /* parse in[2] PhraseBoost trie and cache in DSP session */
    ROAR_DEC_FLAG_USE_BOOST        = 1u << 2, /* apply cached PhraseBoost trie during greedy argmax */
    ROAR_DEC_FLAG_DUMP_LOGITS      = 1u << 3, /* write pre-boost step logits to logits_dump_va */
    ROAR_DEC_FLAG_FORCE_NO_UDMA    = 1u << 4, /* disable UDMA for A/B testing */
};

/* Parakeet model flags */
enum {
    ROAR_PARAKEET_FLAG_XSCALING             = 1u << 0,
    ROAR_PARAKEET_FLAG_KESTREL_MASKING      = 1u << 1,
    ROAR_PARAKEET_FLAG_MASK_AFTER_POINTWISE = 1u << 2,
    ROAR_PARAKEET_FLAG_CONV_NORM_LN         = 1u << 3,
};

/* Whisper decode flags */
enum {
    ROAR_WDEC_FLAG_FIRST_CHUNK        = 1u << 0, /* run prompt prefill (prompt_len tokens) before decode loop */
    ROAR_WDEC_FLAG_DUMP_LOGITS        = 1u << 1, /* write raw pre-suppression step logits to logits_dump_va */
    ROAR_WDEC_FLAG_RETURN_LOGITS_ONLY = 1u << 2, /* run prompt_tokens forward and return last-row raw logits in out[1] */
    ROAR_WDEC_FLAG_FORCE_NO_UDMA      = 1u << 3, /* disable UDMA for A/B testing */
    ROAR_WDEC_FLAG_ALLOW_HMX          = 1u << 4, /* allow HMX on batched decode when n_act >= ROAR_HMX_MIN_BATCH */
};

/* Method 7 kernel selftest ops */
enum {
    ROAR_SELFTEST_Q8_GEMV          = 1u,
    ROAR_SELFTEST_HMX_F16_GEMM     = 2u,
    ROAR_SELFTEST_HMX_BIDIR_ATTN   = 3u,
    ROAR_SELFTEST_DW_CONV1D        = 4u,
    ROAR_SELFTEST_RMS_NORM         = 5u,
    ROAR_SELFTEST_PHRASE_BOOST     = 6u,
    ROAR_SELFTEST_UDMA_COPY        = 7u,
    ROAR_SELFTEST_HMX_SWIGLU       = 8u,
};

/* Method 0 output */
typedef struct {
    uint32_t magic;
    uint32_t wire_ver;
    uint32_t dsp_arch;
    uint32_t vtcm_total_bytes;
    uint32_t vtcm_avail_bytes;
    uint32_t hvx_units;
    uint32_t hmx_compiled;
    uint32_t reserved;
} RoarDspProbeOut;
_Static_assert(sizeof(RoarDspProbeOut) == 32u, "RoarDspProbeOut size");

/* Method 2 input/output */
typedef struct {
    uint32_t req_threads;
    uint32_t req_vtcm_bytes;
    uint32_t udma_mode; /* 0=off, 1=src_bypass(default), 2=allocating */
    uint32_t hmx_flags; /* ROAR_INIT_HMX_* */
    uint32_t reserved[4];
} RoarDspInitIn;
_Static_assert(sizeof(RoarDspInitIn) == 32u, "RoarDspInitIn size");

typedef struct {
    int32_t  status; /* 0=ok, 1=retry(vtcm busy), <0=fatal */
    uint32_t vtcm_bytes;
    uint32_t n_threads;
    uint32_t pwr_mask;
    uint32_t udma_ok;
    int32_t  udma_rc;
    uint32_t hmx_ok;
    uint32_t hmx_step;
    int32_t  hmx_rc;
    uint32_t reserved[3];
} RoarDspInitOut;
_Static_assert(sizeof(RoarDspInitOut) == 48u, "RoarDspInitOut size");

/* Matrix & vector descriptors addressed relative to slab_va[slab_id] */
typedef struct {
    uint32_t slab_id;
    uint32_t qs_off;      /* 128B-aligned byte offset of qs (Q8_0) or data (F32/F16) */
    uint32_t sc_off;      /* 128B-aligned byte offset of f16 scales (Q8_0), else 0 */
    uint32_t rows;        /* out_features */
    uint32_t cols;        /* in_features */
    uint32_t row_stride;  /* bytes per row in qs plane (multiple of 128 for Q8_0) */
    uint32_t sc_stride;   /* bytes per row in sc plane (multiple of 128 for Q8_0) */
    uint32_t dtype;       /* ROAR_DTYPE_* */
} RoarMatDesc;
_Static_assert(sizeof(RoarMatDesc) == 32u, "RoarMatDesc size");

typedef struct {
    uint32_t slab_id;
    uint32_t off;         /* byte offset in slab */
    uint32_t len;         /* number of elements (0 = absent) */
    uint32_t dtype;       /* ROAR_DTYPE_F32 */
} RoarVecDesc;
_Static_assert(sizeof(RoarVecDesc) == 16u, "RoarVecDesc size");

typedef struct {
    /* Norms */
    RoarVecDesc norm_ff1;
    RoarVecDesc norm_attn;
    RoarVecDesc attn_q_norm;
    RoarVecDesc attn_k_norm;
    RoarVecDesc norm_conv;
    RoarVecDesc norm_ff2;

    /* FF1 */
    RoarMatDesc ff1_gate_w;
    RoarMatDesc ff1_up_w;
    RoarMatDesc ff1_down_w;
    RoarVecDesc ff1_gate_b;
    RoarVecDesc ff1_up_b;
    RoarVecDesc ff1_down_b;

    /* MHSA */
    RoarMatDesc attn_q_w;
    RoarMatDesc attn_k_w;
    RoarMatDesc attn_v_w;
    RoarMatDesc attn_out_w;
    RoarVecDesc attn_out_b;

    /* Conv module (folded eval BN) */
    RoarMatDesc conv_pw1_w;
    RoarMatDesc conv_pw2_w;
    RoarVecDesc conv_pw1_b;
    RoarVecDesc conv_pw2_b;
    RoarVecDesc conv_dw_w;      /* [d_enc * enc_conv_kernel] F32 */
    RoarVecDesc conv_dw_b;      /* [d_enc] F32 */
    RoarVecDesc conv_bn_alpha;  /* [d_enc] F32 */
    RoarVecDesc conv_bn_beta;   /* [d_enc] F32 */

    /* FF2 */
    RoarMatDesc ff2_gate_w;
    RoarMatDesc ff2_up_w;
    RoarMatDesc ff2_down_w;
    RoarVecDesc ff2_gate_b;
    RoarVecDesc ff2_up_b;
    RoarVecDesc ff2_down_b;
} RoarCohereEncLayerDesc;
_Static_assert(sizeof(RoarCohereEncLayerDesc) == 12u * 32u + 19u * 16u, "RoarCohereEncLayerDesc size");

typedef struct {
    RoarVecDesc norm_self;
    RoarVecDesc self_q_norm;
    RoarVecDesc self_k_norm;
    RoarVecDesc norm_cross;
    RoarVecDesc cross_q_norm;
    RoarVecDesc cross_k_norm;
    RoarVecDesc norm_ff;

    RoarMatDesc self_q_w;
    RoarMatDesc self_k_w;
    RoarMatDesc self_v_w;
    RoarMatDesc self_out_w;

    RoarMatDesc cross_q_w;
    RoarMatDesc cross_k_w;
    RoarMatDesc cross_v_w;
    RoarMatDesc cross_out_w;

    RoarMatDesc ff_gate_w;
    RoarMatDesc ff_up_w;
    RoarMatDesc ff_down_w;
} RoarCohereDecLayerDesc;
_Static_assert(sizeof(RoarCohereDecLayerDesc) == 11u * 32u + 7u * 16u, "RoarCohereDecLayerDesc size");

typedef struct {
    uint64_t slab_va[ROAR_DSP_MAX_SLABS];
    uint64_t session_slab_va;

    uint32_t n_slabs;
    uint32_t session_slab_bytes;

    /* Encoder hparams */
    uint32_t enc_n_layers;
    uint32_t enc_d_model;
    uint32_t enc_n_heads;
    uint32_t enc_head_dim;
    uint32_t enc_d_ff;
    uint32_t enc_conv_kernel;
    uint32_t sub_n_stages;
    uint32_t sub_channels;
    uint32_t sub_kernel;
    uint32_t sub_stride;
    uint32_t n_mels;
    uint32_t max_enc_frames;
    float    enc_ffn_scale;
    float    enc_rms_eps;
    float    enc_rope_theta;
    uint32_t _pad0;

    /* Decoder hparams */
    uint32_t dec_n_layers;
    uint32_t dec_d_model;
    uint32_t dec_n_heads;
    uint32_t dec_n_kv_heads;
    uint32_t dec_head_dim;
    uint32_t dec_d_ff;
    uint32_t vocab_size;
    uint32_t max_ctx;
    float    dec_rms_eps;
    float    dec_rope_theta;
    int32_t  eos_id;
    uint32_t _pad1;

    /* Subsampling stem weights (F32) + output linear */
    RoarVecDesc conv0_w;
    RoarVecDesc conv0_b;
    RoarVecDesc dw_w[ROAR_DSP_MAX_SUB_STAGES];
    RoarVecDesc dw_b[ROAR_DSP_MAX_SUB_STAGES];
    RoarVecDesc pw_w[ROAR_DSP_MAX_SUB_STAGES];
    RoarVecDesc pw_b[ROAR_DSP_MAX_SUB_STAGES];
    RoarMatDesc pre_out_w;
    RoarVecDesc pre_out_b;

    /* Bridge + tied LM head / embedding + final norms */
    RoarVecDesc enc_final_norm;
    RoarMatDesc enc_dec_proj;
    RoarMatDesc dec_embed;
    RoarVecDesc dec_final_norm;

    RoarCohereEncLayerDesc enc_layers[ROAR_DSP_MAX_ENC_LAYERS];
    RoarCohereDecLayerDesc dec_layers[ROAR_DSP_MAX_DEC_LAYERS];
} RoarCohereModelDesc;
_Static_assert(offsetof(RoarCohereModelDesc, session_slab_va) == 128u, "session_slab_va offset");
_Static_assert(offsetof(RoarCohereModelDesc, n_slabs) == 136u, "n_slabs offset");
_Static_assert((sizeof(RoarCohereModelDesc) % 8u) == 0u, "RoarCohereModelDesc 8B aligned");

/* Method 3 (op_cohere_encode) input/output */
typedef struct {
    uint64_t dump_va;
    uint64_t dump_cap_bytes;
    uint32_t n_mel_frames;
    uint32_t n_mel_valid;
    uint32_t flags;
    uint32_t reserved;
} RoarCohereEncodeIn;
_Static_assert(sizeof(RoarCohereEncodeIn) == 32u, "RoarCohereEncodeIn size");

typedef struct {
    uint64_t dump_written_bytes;
    int32_t  status;
    uint32_t t_valid;
    uint32_t stem_us;
    uint32_t enc_us;
    uint32_t cross_kv_us;
    uint32_t hmx_used;
    uint32_t qkv_us;
    uint32_t attn_us;
    uint32_t conv_us;
    uint32_t ffn_us;
    uint32_t norm_us;
    uint32_t other_us;
} RoarCohereEncodeOut;
_Static_assert(sizeof(RoarCohereEncodeOut) == 56u, "RoarCohereEncodeOut size");

/* Compact raw Aho-Corasick PhraseBoost wire structs (~9.6 KB for 200-tok budget) */
typedef struct {
    uint32_t n_nodes;
    uint32_t n_edges;
    int32_t  eos_id;
    uint32_t flags;
} RoarPhraseBoostHeaderWire;
_Static_assert(sizeof(RoarPhraseBoostHeaderWire) == 16u, "RoarPhraseBoostHeaderWire size");

typedef struct {
    uint16_t fail;
    uint16_t child_off;
    uint16_t child_len;
    uint16_t _pad;
    float    earned;
    float    locked;
} RoarPhraseBoostNodeWire;
_Static_assert(sizeof(RoarPhraseBoostNodeWire) == 16u, "RoarPhraseBoostNodeWire size");

typedef struct {
    int32_t  token;
    uint32_t target;
} RoarPhraseBoostEdgeWire;
_Static_assert(sizeof(RoarPhraseBoostEdgeWire) == 8u, "RoarPhraseBoostEdgeWire size");

/* Method 4 (op_cohere_decode_chunk) input/output */
typedef struct {
    uint64_t logits_dump_va;
    uint64_t logits_dump_cap;
    uint32_t t_valid;
    uint32_t n_past;
    uint32_t max_steps;
    uint32_t flags;
    uint32_t boost_state;
    uint32_t prompt_len;
    int32_t  eos_id;
    uint32_t max_ctx;
    int32_t  prompt_tokens[ROAR_DSP_MAX_PROMPT_LEN];
} RoarCohereDecodeIn;
_Static_assert(sizeof(RoarCohereDecodeIn) == 176u, "RoarCohereDecodeIn size");

typedef struct {
    int32_t  status;
    uint32_t n_generated;
    uint32_t new_n_past;
    uint32_t new_boost_state;
    uint32_t eos_hit;
    uint32_t decode_us;
    uint32_t udma_used;
    uint32_t logits_written_steps;
    int32_t  tokens[ROAR_DSP_MAX_DECODE_CHUNK];
} RoarCohereDecodeOut;
_Static_assert(sizeof(RoarCohereDecodeOut) == 96u, "RoarCohereDecodeOut size");

/* Method 7 (op_kernel_selftest) input/output */
typedef struct {
    uint32_t op;
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t nh;
    uint32_t hd;
    uint32_t flags;
    int32_t  extra_i32;
    float    extra_f32;
    uint32_t row_stride;
    uint32_t sc_stride;
    uint32_t aux_u32;
    uint64_t aux_va;
    uint64_t aux2_va;
} RoarSelftestIn;
_Static_assert(sizeof(RoarSelftestIn) == 64u, "RoarSelftestIn size");

typedef struct {
    int32_t  status;
    uint32_t elapsed_us;
    int32_t  out_i32;
    uint32_t out_u32;
    float    out_f32;
    uint32_t reserved[3];
} RoarSelftestOut;
_Static_assert(sizeof(RoarSelftestOut) == 32u, "RoarSelftestOut size");

/* ============================================================================
 * Method 8: Parakeet FastConformer Encoder (parakeet110m & parakeetUltra)
 * ============================================================================ */

typedef struct {
    /* LayerNorm weights + biases (eps = 1e-5) */
    RoarVecDesc norm_ff1_w;
    RoarVecDesc norm_ff1_b;
    RoarVecDesc norm_attn_w;
    RoarVecDesc norm_attn_b;
    RoarVecDesc norm_conv_w;
    RoarVecDesc norm_conv_b;
    RoarVecDesc norm_ff2_w;
    RoarVecDesc norm_ff2_b;
    RoarVecDesc norm_out_w;
    RoarVecDesc norm_out_b;

    /* FF1 (2-linear SiLU MLP) */
    RoarMatDesc ff1_lin1_w;
    RoarVecDesc ff1_lin1_b;
    RoarMatDesc ff1_lin2_w;
    RoarVecDesc ff1_lin2_b;

    /* RelPos MHSA */
    RoarMatDesc attn_q_w;
    RoarVecDesc attn_q_b;
    RoarMatDesc attn_k_w;
    RoarVecDesc attn_k_b;
    RoarMatDesc attn_v_w;
    RoarVecDesc attn_v_b;
    RoarMatDesc attn_pos_w;
    RoarMatDesc attn_out_w;
    RoarVecDesc attn_out_b;
    RoarVecDesc pos_bias_u;   /* [n_heads * head_dim] F32 */
    RoarVecDesc pos_bias_v;   /* [n_heads * head_dim] F32 */

    /* Conv module (PW1 -> GLU -> DW Conv1d -> BN/LN -> SiLU -> PW2) */
    RoarMatDesc conv_pw1_w;
    RoarVecDesc conv_pw1_b;
    RoarVecDesc conv_dw_w;    /* [d_model * enc_conv_kernel] F32 */
    RoarVecDesc conv_dw_b;    /* [d_model] F32 */
    RoarVecDesc conv_norm_a;  /* folded BN alpha or LN gamma [d_model] F32 */
    RoarVecDesc conv_norm_b;  /* folded BN beta  or LN beta  [d_model] F32 */
    RoarMatDesc conv_pw2_w;
    RoarVecDesc conv_pw2_b;

    /* FF2 (2-linear SiLU MLP) */
    RoarMatDesc ff2_lin1_w;
    RoarVecDesc ff2_lin1_b;
    RoarMatDesc ff2_lin2_w;
    RoarVecDesc ff2_lin2_b;
} RoarParakeetEncLayerDesc;
_Static_assert(sizeof(RoarParakeetEncLayerDesc) == 11u * 32u + 26u * 16u, "RoarParakeetEncLayerDesc size");

typedef struct {
    uint64_t slab_va[ROAR_DSP_MAX_SLABS];
    uint64_t session_slab_va;

    uint32_t n_slabs;
    uint32_t session_slab_bytes;

    uint32_t enc_n_layers;
    uint32_t enc_d_model;
    uint32_t enc_n_heads;
    uint32_t enc_head_dim;
    uint32_t enc_d_ff;
    uint32_t enc_conv_kernel;
    uint32_t sub_channels;
    uint32_t n_mels;
    uint32_t max_enc_frames;
    uint32_t flags;             /* ROAR_PARAKEET_FLAG_* */
    int32_t  att_context_left;  /* <0 = full */
    int32_t  att_context_right; /* <0 = full */
    int32_t  conv_context_left; /* <0 = symmetric */
    int32_t  conv_context_right;/* <0 = symmetric */
    float    norm_eps;
    uint32_t _pad0;

    /* 8x DwStriding Conv2d ReLU stem */
    RoarVecDesc conv0_w;
    RoarVecDesc conv0_b;
    RoarVecDesc conv2_w;
    RoarVecDesc conv2_b;
    RoarVecDesc conv3_w;
    RoarVecDesc conv3_b;
    RoarVecDesc conv5_w;
    RoarVecDesc conv5_b;
    RoarVecDesc conv6_w;
    RoarVecDesc conv6_b;
    RoarMatDesc pre_out_w;
    RoarVecDesc pre_out_b;

    RoarParakeetEncLayerDesc layers[ROAR_DSP_MAX_PARAKEET_LAYERS];
} RoarParakeetModelDesc;
_Static_assert(offsetof(RoarParakeetModelDesc, session_slab_va) == 128u, "Parakeet session_slab_va offset");
_Static_assert(offsetof(RoarParakeetModelDesc, n_slabs) == 136u, "Parakeet n_slabs offset");
_Static_assert((sizeof(RoarParakeetModelDesc) % 8u) == 0u, "RoarParakeetModelDesc 8B aligned");

typedef struct {
    uint64_t dump_va;
    uint64_t dump_cap_bytes;
    uint32_t n_mel_frames;
    uint32_t stage_valid_len[4]; /* [0]=mel_valid, [1..3]=after each stride-2 stage */
    uint32_t flags;              /* ROAR_ENC_FLAG_* */
    uint32_t reserved[2];
} RoarParakeetEncodeIn;
_Static_assert(sizeof(RoarParakeetEncodeIn) == 48u, "RoarParakeetEncodeIn size");

typedef struct {
    uint64_t dump_written_bytes;
    int32_t  status;
    uint32_t t_full;
    uint32_t t_valid;
    uint32_t stem_us;
    uint32_t enc_us;
    uint32_t hmx_used;
    uint32_t qkv_us;
    uint32_t attn_us;
    uint32_t conv_us;
    uint32_t ffn_us;
    uint32_t norm_us;
    uint32_t other_us;
} RoarParakeetEncodeOut;
_Static_assert(sizeof(RoarParakeetEncodeOut) == 56u, "RoarParakeetEncodeOut size");

/* ============================================================================
 * Methods 9 & 10: OpenAI Whisper (whisperSmall & whisper Large-v3-Turbo)
 * ============================================================================ */

typedef struct {
    RoarVecDesc norm_attn_w;
    RoarVecDesc norm_attn_b;
    RoarMatDesc attn_q_w;
    RoarVecDesc attn_q_b;
    RoarMatDesc attn_k_w;
    RoarMatDesc attn_v_w;
    RoarVecDesc attn_v_b;
    RoarMatDesc attn_out_w;
    RoarVecDesc attn_out_b;

    RoarVecDesc norm_ffn_w;
    RoarVecDesc norm_ffn_b;
    RoarMatDesc ffn_fc1_w;
    RoarVecDesc ffn_fc1_b;
    RoarMatDesc ffn_fc2_w;
    RoarVecDesc ffn_fc2_b;
} RoarWhisperEncLayerDesc;
_Static_assert(sizeof(RoarWhisperEncLayerDesc) == 6u * 32u + 9u * 16u, "RoarWhisperEncLayerDesc size");

typedef struct {
    RoarVecDesc norm_self_w;
    RoarVecDesc norm_self_b;
    RoarMatDesc self_q_w;
    RoarVecDesc self_q_b;
    RoarMatDesc self_k_w;
    RoarMatDesc self_v_w;
    RoarVecDesc self_v_b;
    RoarMatDesc self_out_w;
    RoarVecDesc self_out_b;

    RoarVecDesc norm_cross_w;
    RoarVecDesc norm_cross_b;
    RoarMatDesc cross_q_w;
    RoarVecDesc cross_q_b;
    RoarMatDesc cross_k_w;
    RoarMatDesc cross_v_w;
    RoarVecDesc cross_v_b;
    RoarMatDesc cross_out_w;
    RoarVecDesc cross_out_b;

    RoarVecDesc norm_ffn_w;
    RoarVecDesc norm_ffn_b;
    RoarMatDesc ffn_fc1_w;
    RoarVecDesc ffn_fc1_b;
    RoarMatDesc ffn_fc2_w;
    RoarVecDesc ffn_fc2_b;
} RoarWhisperDecLayerDesc;
_Static_assert(sizeof(RoarWhisperDecLayerDesc) == 10u * 32u + 14u * 16u, "RoarWhisperDecLayerDesc size");

typedef struct {
    uint64_t slab_va[ROAR_DSP_MAX_SLABS];
    uint64_t session_slab_va;

    uint32_t n_slabs;
    uint32_t session_slab_bytes;

    uint32_t enc_n_layers;
    uint32_t enc_d_model;
    uint32_t enc_n_heads;
    uint32_t enc_head_dim;
    uint32_t enc_ffn_dim;
    uint32_t n_mels;
    uint32_t enc_max_pos;
    uint32_t dec_n_layers;
    uint32_t dec_d_model;
    uint32_t dec_n_heads;
    uint32_t dec_head_dim;
    uint32_t dec_ffn_dim;
    uint32_t dec_max_ctx;
    uint32_t vocab_size;
    float    norm_eps;
    int32_t  eos_id;
    int32_t  no_speech_id;
    int32_t  timestamp_begin;
    uint32_t _pad0;
    uint32_t _pad1;

    /* 2x Conv1d GELU stem (weights stored as [d_model, c_in*3] matrices for im2col GEMM) */
    RoarMatDesc conv0_w;
    RoarVecDesc conv0_b;
    RoarMatDesc conv1_w;
    RoarVecDesc conv1_b;

    /* Learned positional embeddings + final LayerNorms + tied LM head / embedding */
    RoarVecDesc enc_pos_emb;      /* [enc_max_pos * enc_d_model] F32 */
    RoarVecDesc enc_final_norm_w;
    RoarVecDesc enc_final_norm_b;
    RoarMatDesc dec_token_embd;   /* [vocab_size, dec_d_model] */
    RoarVecDesc dec_pos_emb;      /* [dec_max_ctx * dec_d_model] F32 */
    RoarVecDesc dec_final_norm_w;
    RoarVecDesc dec_final_norm_b;

    RoarWhisperEncLayerDesc enc_layers[ROAR_DSP_MAX_WHISPER_ENC_LAYERS];
    RoarWhisperDecLayerDesc dec_layers[ROAR_DSP_MAX_WHISPER_DEC_LAYERS];
} RoarWhisperModelDesc;
_Static_assert(offsetof(RoarWhisperModelDesc, session_slab_va) == 128u, "Whisper session_slab_va offset");
_Static_assert(offsetof(RoarWhisperModelDesc, n_slabs) == 136u, "Whisper n_slabs offset");
_Static_assert((sizeof(RoarWhisperModelDesc) % 8u) == 0u, "RoarWhisperModelDesc 8B aligned");

typedef struct {
    uint64_t dump_va;
    uint64_t dump_cap_bytes;
    uint32_t n_mel_frames;
    uint32_t flags;        /* ROAR_ENC_FLAG_* */
    uint32_t lane_kv_bytes;
    uint32_t _pad_kv;
    uint64_t lane_kv_va;   /* 0 = use session_slab KV; else per-lane KV slab VA */
} RoarWhisperEncodeIn;
_Static_assert(sizeof(RoarWhisperEncodeIn) == 40u, "RoarWhisperEncodeIn size");

typedef struct {
    uint64_t dump_written_bytes;
    int32_t  status;
    uint32_t t_enc;
    uint32_t stem_us;
    uint32_t enc_us;
    uint32_t cross_kv_us;
    uint32_t hmx_used;
    uint32_t qkv_us;
    uint32_t attn_us;
    uint32_t conv_us;
    uint32_t ffn_us;
    uint32_t norm_us;
    uint32_t other_us;
} RoarWhisperEncodeOut;
_Static_assert(sizeof(RoarWhisperEncodeOut) == 56u, "RoarWhisperEncodeOut size");

typedef struct {
    uint64_t logits_dump_va;
    uint64_t logits_dump_cap;
    uint64_t lane_kv_va;     /* 0 = use session_slab KV; else per-lane KV slab VA */
    uint32_t lane_kv_bytes;
    uint32_t _pad_kv;
    uint32_t t_enc;
    uint32_t n_past;
    uint32_t max_steps;
    uint32_t flags;          /* ROAR_WDEC_FLAG_* */
    uint32_t prompt_len;
    int32_t  sot_row_idx;    /* >=0 to compute sot_no_speech_prob from that prefill row */
    int32_t  eos_id;
    int32_t  no_speech_id;
    uint32_t n_suppress;
    uint32_t n_begin_suppress;
    uint32_t is_begin_step;  /* 1 if begin_suppress applies to step 0 of this call */
    uint32_t _pad0;
    int32_t  prompt_tokens[ROAR_DSP_MAX_WHISPER_PROMPT];
    int32_t  suppress_tokens[ROAR_DSP_MAX_WHISPER_SUPPRESS];
    int32_t  begin_suppress_tokens[ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS];
} RoarWhisperDecodeIn;
_Static_assert(sizeof(RoarWhisperDecodeIn) == 2192u, "RoarWhisperDecodeIn size");

typedef struct {
    int32_t  status;
    uint32_t n_generated;
    uint32_t new_n_past;
    uint32_t eos_hit;
    uint32_t decode_us;
    uint32_t udma_used;
    uint32_t logits_written_steps;
    float    sot_no_speech_prob;
    int32_t  tokens[ROAR_DSP_MAX_DECODE_CHUNK];
    float    token_logprobs[ROAR_DSP_MAX_DECODE_CHUNK];
} RoarWhisperDecodeOut;
_Static_assert(sizeof(RoarWhisperDecodeOut) == 160u, "RoarWhisperDecodeOut size");

/* Method 11: Batched multi-lane Whisper Decode (B = 1..ROAR_DSP_MAX_WHISPER_LANES)
 * Invariant: at most one active lane may pass lane_kv_va == 0 (session_slab KV), and
 * all active lanes with non-zero lane_kv_va must reference disjoint KV byte ranges.
 * Supported flags subset: FIRST_CHUNK, FORCE_NO_UDMA, ALLOW_HMX. */
typedef struct {
    uint64_t lane_kv_va[ROAR_DSP_MAX_WHISPER_LANES];      /* 64 B: 0 = session_slab KV (max 1 active lane) */
    uint32_t lane_kv_bytes[ROAR_DSP_MAX_WHISPER_LANES];   /* 32 B */
    uint32_t t_enc[ROAR_DSP_MAX_WHISPER_LANES];           /* 32 B */
    uint32_t n_past[ROAR_DSP_MAX_WHISPER_LANES];          /* 32 B */
    uint32_t prompt_len[ROAR_DSP_MAX_WHISPER_LANES];      /* 32 B */
    int32_t  sot_row_idx[ROAR_DSP_MAX_WHISPER_LANES];     /* 32 B: >=0 to compute sot_no_speech_prob */
    uint32_t is_begin_step[ROAR_DSP_MAX_WHISPER_LANES];   /* 32 B: 1 if begin_suppress on step 0 */
    uint32_t lane_active_mask;                            /* bit b = lane b active */
    uint32_t n_lanes;                                     /* 1..ROAR_DSP_MAX_WHISPER_LANES */
    uint32_t max_steps;                                   /* 1..ROAR_DSP_MAX_DECODE_CHUNK */
    uint32_t flags;                                       /* ROAR_WDEC_FLAG_{FIRST_CHUNK,FORCE_NO_UDMA,ALLOW_HMX} */
    int32_t  eos_id;
    int32_t  no_speech_id;
    uint32_t n_suppress;
    uint32_t n_begin_suppress;
    int32_t  prompt_tokens[ROAR_DSP_MAX_WHISPER_LANES][ROAR_DSP_MAX_WHISPER_PROMPT];
    int32_t  suppress_tokens[ROAR_DSP_MAX_WHISPER_SUPPRESS];
    int32_t  begin_suppress_tokens[ROAR_DSP_MAX_WHISPER_BEGIN_SUPPRESS];
} RoarWhisperDecodeBatchIn;
_Static_assert(sizeof(RoarWhisperDecodeBatchIn) == 9568u, "RoarWhisperDecodeBatchIn size");

typedef struct {
    int32_t  status;
    uint32_t decode_us;
    uint32_t udma_used;
    uint32_t hmx_used;
    uint32_t n_generated[ROAR_DSP_MAX_WHISPER_LANES];
    uint32_t new_n_past[ROAR_DSP_MAX_WHISPER_LANES];
    uint32_t eos_hit[ROAR_DSP_MAX_WHISPER_LANES];
    float    sot_no_speech_prob[ROAR_DSP_MAX_WHISPER_LANES];
    int32_t  tokens[ROAR_DSP_MAX_WHISPER_LANES][ROAR_DSP_MAX_DECODE_CHUNK];
    float    token_logprobs[ROAR_DSP_MAX_WHISPER_LANES][ROAR_DSP_MAX_DECODE_CHUNK];
} RoarWhisperDecodeBatchOut;
_Static_assert(sizeof(RoarWhisperDecodeBatchOut) == 1168u, "RoarWhisperDecodeBatchOut size");

#endif /* ROAR_DSP_WIRE_H */
