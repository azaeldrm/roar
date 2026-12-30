/* SPDX-License-Identifier: MIT
 * Internal C contracts between DSP runtime/math kernels (roar_layout, roar_workers,
 * roar_udma, roar_q8_hvx, roar_hmx_f16, roar_hmx_attn) and speech pipelines
 * (roar_speech_ops, roar_phrase_boost, roar_cohere_enc, roar_cohere_dec, roar_dsp_skel).
 * Included inside the single-TU roar_dsp_skel.c before the *.inc files.
 */
#ifndef ROAR_DSP_INTERNAL_H
#define ROAR_DSP_INTERNAL_H

#include "roar_wire.h"

#ifdef __hexagon__
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>
#define ROAR_NOINLINE __attribute__((noinline))
#define ROAR_ALIGN128 __attribute__((aligned(128)))
#else
#include "verify/hvx_host_emu.h"
#define ROAR_NOINLINE __attribute__((noinline))
#define ROAR_ALIGN128 __attribute__((aligned(128)))
#endif

/* FastRPC ILP32 / Host-sim buffer ABI */
typedef struct {
    void  *pv;
    size_t nLen;
} roar_remote_buf_t;

typedef union {
    roar_remote_buf_t buf;
    uint32_t          h;
    uint64_t          h64;
} roar_remote_arg_t;

#ifdef __hexagon__
_Static_assert(sizeof(roar_remote_buf_t) == 8u, "Hexagon remote_buf must be 8 B");
_Static_assert(offsetof(roar_remote_buf_t, nLen) == 4u, "Hexagon remote_buf.nLen offset 4");
_Static_assert(sizeof(roar_remote_arg_t) == 8u, "Hexagon remote_arg must be 8 B");
#endif

static inline const uint8_t *roar_slab_ptr(
    const uint64_t *slab_va,
    uint32_t n_slabs,
    uint32_t slab_id,
    uint32_t off) {
    if (slab_id >= n_slabs || slab_va[slab_id] == 0u) return NULL;
    return (const uint8_t *)(uintptr_t)slab_va[slab_id] + off;
}

static inline const float *roar_vec_f32_raw(
    const uint64_t *slab_va,
    uint32_t n_slabs,
    const RoarVecDesc *v) {
    if (!v || v->len == 0u) return NULL;
    return (const float *)roar_slab_ptr(slab_va, n_slabs, v->slab_id, v->off);
}

static inline const float *roar_vec_f32_ptr(
    const RoarCohereModelDesc *m,
    const RoarVecDesc *v) {
    if (!v || v->len == 0u) return NULL;
    return (const float *)roar_slab_ptr(m->slab_va, m->n_slabs, v->slab_id, v->off);
}

/* HMX dispatch mode passed as allow_hmx (0 = HVX only, 1 = FP16 HMX) */
static inline int roar_hmx_mode_from_enc_flags(int hmx_ready, uint32_t enc_flags) {
    if (!hmx_ready || (enc_flags & ROAR_ENC_FLAG_FORCE_HVX)) return 0;
    return 1;
}

/* Forward declarations provided by roar_workers.inc / roar_layout.inc */
static uint8_t *roar_vtcm_ptr(uint32_t off);
static uint32_t roar_vtcm_bytes(void);
static const float *roar_f16_lut(void);
static uint64_t roar_qtimer_now(void);
static uint32_t roar_qtimer_us(uint64_t dt_ticks);
static void roar_hvx_enter(void);
static void roar_hvx_leave(void);
static void roar_hmx_enter(void);
static void roar_hmx_leave(void);
static void roar_parallel_for(
    uint32_t total,
    void (*fn)(uint32_t tid, uint32_t n_threads, uint32_t start, uint32_t end, void *arg),
    void *arg);
static void roar_op_probe(RoarDspProbeOut *out);
static int32_t roar_op_init(const RoarDspInitIn *in, RoarDspInitOut *out);
static void roar_op_shutdown(void);
static int roar_hmx_is_ready(void);
static int roar_hmx_attn_enabled(void);
static int roar_udma_is_ready(void);

/* Forward declarations provided by roar_q8_hvx.inc / roar_hmx_f16.inc / roar_hmx_attn.inc / roar_udma.inc */
static void roar_q8_gemv_f32(
    const uint8_t *qs_base,
    const uint16_t *sc_base,
    uint32_t rows,
    uint32_t cols,
    uint32_t row_stride,
    uint32_t sc_stride,
    const float *x,
    const float *bias,
    float *y,
    int use_udma);

static void roar_q8_gemm_f32(
    const uint8_t *qs_base,
    const uint16_t *sc_base,
    uint32_t rows,
    uint32_t cols,
    uint32_t row_stride,
    uint32_t sc_stride,
    const float *x,
    uint32_t batch,
    const float *bias,
    float *y,
    int allow_hmx,
    int use_udma);

static void roar_hmx_swiglu_f32(
    const RoarMatDesc *gate_w,
    const float *gate_b,
    const RoarMatDesc *up_w,
    const float *up_b,
    const RoarMatDesc *down_w,
    const float *down_b,
    const uint64_t *slab_va,
    uint32_t n_slabs,
    const float *x,
    uint32_t batch,
    float *y,
    float *scratch_f32,
    int allow_hmx,
    int use_udma);

static void roar_enc_bidir_attn_f32(
    const float *q,
    const float *k,
    const float *v,
    uint32_t t_valid,
    uint32_t n_heads,
    uint32_t head_dim,
    float *out,
    int allow_hmx);

static void roar_q8_embed_lookup_f32(
    const RoarMatDesc *embed,
    const uint64_t *slab_va,
    uint32_t n_slabs,
    uint32_t tok_id,
    float *out);

static int roar_q8_qkv_hvx_f32(
    const uint64_t *slab_va,
    uint32_t n_slabs,
    const RoarMatDesc *w_q, const float *b_q, float *y_q,
    const RoarMatDesc *w_k, const float *b_k, float *y_k,
    const RoarMatDesc *w_v, const float *b_v, float *y_v,
    const float *x,
    uint32_t batch,
    int use_udma);

static void roar_dec_kv_store_f16(
    const float *src_f32,
    uint16_t *kv_head_major,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t max_pos,
    uint32_t pos_start,
    uint32_t n_tok);

static void roar_dec_batch_kv_store_f16(
    const float *src_f32,
    uint16_t *const *kv_ptrs,
    const uint32_t *pos_arr,
    uint32_t n_lanes,
    uint32_t n_heads,
    uint32_t head_dim,
    uint32_t max_pos);

static void roar_dec_gqa_attn_f16(
    const float *q_f32,
    const uint16_t *k_cache,
    const uint16_t *v_cache,
    uint32_t n_tok,
    uint32_t past_len,
    uint32_t max_pos,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    int is_causal,
    uint32_t kv_len,
    float *out_f32);

static void roar_dec_batch_gqa_attn_f16(
    const float *q_f32,
    const uint16_t *const *k_ptrs,
    const uint16_t *const *v_ptrs,
    const uint32_t *kv_lens,
    uint32_t n_lanes,
    uint32_t max_pos,
    uint32_t n_q_heads,
    uint32_t n_kv_heads,
    uint32_t head_dim,
    float *out_f32);

static int32_t roar_udma_copy_test(
    const void *src_ddr,
    void *dst_ddr,
    uint32_t n_bytes);

/* General matrix linear dispatch (supports Q8_0, F32, and F16) */
static inline void roar_mat_linear_raw_f32(
    const uint64_t *slab_va,
    uint32_t n_slabs,
    const RoarMatDesc *w,
    const float *bp,
    const float *x,
    uint32_t batch,
    float *y,
    int allow_hmx,
    int use_udma) {
    const uint8_t *qs = roar_slab_ptr(slab_va, n_slabs, w->slab_id, w->qs_off);
    const uint16_t *sc = (const uint16_t *)roar_slab_ptr(slab_va, n_slabs, w->slab_id, w->sc_off);
    if (w->dtype == ROAR_DTYPE_Q8_0) {
        roar_q8_gemm_f32(qs, sc, w->rows, w->cols, w->row_stride, w->sc_stride,
                         x, batch, bp, y, allow_hmx, use_udma);
    } else if (w->dtype == ROAR_DTYPE_F32) {
        const float *wf = (const float *)qs;
        uint32_t rs = w->row_stride / 4u;
        for (uint32_t t = 0u; t < batch; t++) {
            const float *xt = x + (size_t)t * w->cols;
            float *yt = y + (size_t)t * w->rows;
            for (uint32_t r = 0u; r < w->rows; r++) {
                const float *wr = wf + (size_t)r * rs;
                float acc = bp ? bp[r] : 0.0f;
                for (uint32_t c = 0u; c < w->cols; c++) acc += wr[c] * xt[c];
                yt[r] = acc;
            }
        }
    } else if (w->dtype == ROAR_DTYPE_F16) {
        const uint16_t *wh = (const uint16_t *)qs;
        const float *lut = roar_f16_lut();
        uint32_t rs = w->row_stride / 2u;
        for (uint32_t t = 0u; t < batch; t++) {
            const float *xt = x + (size_t)t * w->cols;
            float *yt = y + (size_t)t * w->rows;
            for (uint32_t r = 0u; r < w->rows; r++) {
                const uint16_t *wr = wh + (size_t)r * rs;
                float acc = bp ? bp[r] : 0.0f;
                for (uint32_t c = 0u; c < w->cols; c++) acc += lut[wr[c]] * xt[c];
                yt[r] = acc;
            }
        }
    }
}

/* Helpers provided by roar_mat_dispatch */
static inline void roar_mat_linear_f32(
    const RoarCohereModelDesc *m,
    const RoarMatDesc *w,
    const RoarVecDesc *b,
    const float *x,
    uint32_t batch,
    float *y,
    int allow_hmx,
    int use_udma) {
    roar_mat_linear_raw_f32(
        m->slab_va, m->n_slabs, w, roar_vec_f32_ptr(m, b), x, batch, y, allow_hmx, use_udma);
}

/* Forward declarations provided by roar_phrase_boost.inc / roar_cohere_{enc,dec}.inc
 * / roar_parakeet_enc.inc / roar_whisper_{enc,dec}.inc */
static int32_t roar_op_cohere_encode(
    const RoarCohereEncodeIn *in,
    const RoarCohereModelDesc *m,
    const float *mel,
    RoarCohereEncodeOut *out);

static int32_t roar_op_cohere_decode_chunk(
    const RoarCohereDecodeIn *in,
    const RoarCohereModelDesc *m,
    const uint8_t *boost_bytes,
    uint32_t boost_bytes_len,
    RoarCohereDecodeOut *out);

static int32_t roar_op_parakeet_encode(
    const RoarParakeetEncodeIn *in,
    const RoarParakeetModelDesc *m,
    const float *mel,
    float *enc_out,
    uint32_t enc_out_cap_elems,
    RoarParakeetEncodeOut *out);

static int32_t roar_op_whisper_encode(
    const RoarWhisperEncodeIn *in,
    const RoarWhisperModelDesc *m,
    const float *mel,
    RoarWhisperEncodeOut *out);

static int32_t roar_op_whisper_decode_chunk(
    const RoarWhisperDecodeIn *in,
    const RoarWhisperModelDesc *m,
    float *logits_out,
    uint32_t logits_out_cap_elems,
    RoarWhisperDecodeOut *out);

static int32_t roar_op_whisper_decode_batch(
    const RoarWhisperDecodeBatchIn *in,
    const RoarWhisperModelDesc *m,
    RoarWhisperDecodeBatchOut *out);

#endif /* ROAR_DSP_INTERNAL_H */
