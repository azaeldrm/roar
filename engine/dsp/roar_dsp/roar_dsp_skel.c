/* SPDX-License-Identifier: MIT
 * Single translation unit for Roar Hexagon DSP skeleton (libroar_dsp_skel_v{73,75,79}.so).
 * Exports ONLY roar_dsp_skel_handle_invoke.
 * Zero C++ static destructors, zero printf, zero spoken-word logging.
 */
#include "roar_internal.h"
#include "roar_layout.inc"
#include "roar_math.inc"
#include "roar_udma.inc"
#include "roar_workers.inc"
#include "roar_q8_hvx.inc"
#include "roar_hmx_i8.inc"
#include "roar_hmx_f16.inc"
#include "roar_hmx_attn.inc"
#include "roar_speech_ops.inc"
#include "roar_phrase_boost.inc"
#include "roar_cohere_enc.inc"
#include "roar_cohere_dec.inc"
#include "roar_parakeet_enc.inc"
#include "roar_whisper_enc.inc"
#include "roar_whisper_dec.inc"

/* ============================================================================
 * Method 7: Kernel Selftest Dispatcher (PC host-sim & on-device bring-up)
 * ============================================================================ */

static int32_t roar_op_kernel_selftest(
    uint32_t n_in,
    uint32_t n_out,
    roar_remote_arg_t *pra,
    const RoarSelftestIn *in,
    RoarSelftestOut *out) {
    if (!in || !out) return -1;
    roar_zero_bytes((uint8_t *)out, (uint32_t)sizeof(*out));

    int32_t rc = 0;
    uint64_t t0 = roar_qtimer_now();

    switch (in->op) {
    case ROAR_SELFTEST_Q8_GEMV: {
        if (n_in < 4u || n_out < 2u) { rc = -1; break; }
        const uint8_t *qs = (const uint8_t *)pra[1].buf.pv;
        const uint16_t *sc = (const uint16_t *)pra[2].buf.pv;
        const float *x = (const float *)pra[3].buf.pv;
        const float *bias = (const float *)(uintptr_t)in->aux_va;
        float *y = (float *)pra[n_in + 1u].buf.pv;
        int use_udma = (roar_udma_is_ready() && !(in->flags & ROAR_DEC_FLAG_FORCE_NO_UDMA)) ? 1 : 0;
        roar_q8_gemv_f32(qs, sc, in->m, in->k, in->row_stride, in->sc_stride, x, bias, y, use_udma);
        out->out_u32 = (uint32_t)use_udma;
        break;
    }

    case ROAR_SELFTEST_HMX_F16_GEMM: {
        if (n_in < 4u || n_out < 2u) { rc = -1; break; }
        const uint8_t *qs = (const uint8_t *)pra[1].buf.pv;
        const uint16_t *sc = (const uint16_t *)pra[2].buf.pv;
        const float *x = (const float *)pra[3].buf.pv;
        const float *bias = (const float *)(uintptr_t)in->aux_va;
        float *y = (float *)pra[n_in + 1u].buf.pv;
        int allow_hmx = (roar_hmx_is_ready() && !(in->flags & ROAR_ENC_FLAG_FORCE_HVX))
                            ? ROAR_HMX_MODE_F16_ONLY
                            : ROAR_HMX_MODE_OFF;
        int use_udma = (roar_udma_is_ready() && !(in->flags & ROAR_DEC_FLAG_FORCE_NO_UDMA)) ? 1 : 0;
        roar_q8_gemm_f32(qs, sc, in->n, in->k, in->row_stride, in->sc_stride,
                         x, in->m, bias, y, allow_hmx, use_udma);
        out->out_u32 = (allow_hmx != ROAR_HMX_MODE_OFF) ? 1u : 0u;
        break;
    }

    case ROAR_SELFTEST_HMX_W8A8_GEMM: {
        if (n_in < 4u || n_out < 2u) { rc = -1; break; }
        const uint8_t *qs = (const uint8_t *)pra[1].buf.pv;
        const uint16_t *sc = (const uint16_t *)pra[2].buf.pv;
        const float *x = (const float *)pra[3].buf.pv;
        const float *bias = (const float *)(uintptr_t)in->aux_va;
        float *y = (float *)pra[n_in + 1u].buf.pv;
        int use_udma = (roar_udma_is_ready() && !(in->flags & ROAR_DEC_FLAG_FORCE_NO_UDMA)) ? 1 : 0;
        int force_w8a8 = (in->flags & ROAR_ENC_FLAG_FORCE_W8A8_HMX) ? 1 : 0;
        int used = 0;
        if (roar_hmx_is_ready() && !(in->flags & ROAR_ENC_FLAG_FORCE_HVX)) {
            used = roar_hmx_i8_q8_gemm_f32(qs, sc, in->n, in->k, in->row_stride, in->sc_stride,
                                           x, in->m, bias, y, use_udma, force_w8a8);
        }
        if (!used) {
            int fb_mode = (roar_hmx_is_ready() && !(in->flags & ROAR_ENC_FLAG_FORCE_HVX))
                              ? ROAR_HMX_MODE_F16_ONLY
                              : ROAR_HMX_MODE_OFF;
            roar_q8_gemm_f32(qs, sc, in->n, in->k, in->row_stride, in->sc_stride,
                             x, in->m, bias, y, fb_mode, use_udma);
        }
        out->out_u32 = (uint32_t)used;
        break;
    }

    case ROAR_SELFTEST_HMX_BIDIR_ATTN: {
        if (n_in < 4u || n_out < 2u) { rc = -1; break; }
        const float *q = (const float *)pra[1].buf.pv;
        const float *k = (const float *)pra[2].buf.pv;
        const float *v = (const float *)pra[3].buf.pv;
        float *y = (float *)pra[n_in + 1u].buf.pv;
        int allow_hmx = (roar_hmx_is_ready() && roar_hmx_attn_enabled() &&
                         !(in->flags & ROAR_ENC_FLAG_FORCE_HVX)) ? 1 : 0;
        roar_enc_bidir_attn_f32(q, k, v, in->m, in->nh, in->hd, y, allow_hmx);
        out->out_u32 = (uint32_t)allow_hmx;
        break;
    }

    case ROAR_SELFTEST_DW_CONV1D: {
        if (n_in < 6u || n_out < 2u) { rc = -1; break; }
        const float *x = (const float *)pra[1].buf.pv;
        const float *dw_w = (const float *)pra[2].buf.pv;
        const float *dw_b = (const float *)pra[3].buf.pv;
        const float *bn_a = (const float *)pra[4].buf.pv;
        const float *bn_b = (const float *)pra[5].buf.pv;
        float *y = (float *)pra[n_in + 1u].buf.pv;
        uint32_t tv = (in->aux_u32 != 0u) ? in->aux_u32 : in->m;
        roar_dw_conv1d_bn_silu_f32(x, dw_w, dw_b, bn_a, bn_b, in->m, tv, in->n, in->k, y);
        break;
    }

    case ROAR_SELFTEST_RMS_NORM: {
        if (n_in < 3u || n_out < 2u) { rc = -1; break; }
        const float *x = (const float *)pra[1].buf.pv;
        const float *w = (const float *)pra[2].buf.pv;
        float *y = (float *)pra[n_in + 1u].buf.pv;
        roar_rms_norm_rows_f32(x, w, in->extra_f32, in->m, in->n, y);
        break;
    }

    case ROAR_SELFTEST_PHRASE_BOOST: {
        if (n_in < 3u) { rc = -1; break; }
        const float *logits_in = (const float *)pra[1].buf.pv;
        const uint8_t *boost_bytes = (const uint8_t *)pra[2].buf.pv;
        uint32_t boost_len = (uint32_t)pra[2].buf.nLen;
        uint32_t vocab = in->m;
        if (pra[1].buf.nLen < (size_t)vocab * sizeof(float)) { rc = -2; break; }

        /* Use caller-supplied output buffer if present, else mutate logits_in directly. */
        float *work_logits = NULL;
        if (n_out >= 2u && pra[n_in + 1u].buf.pv &&
            pra[n_in + 1u].buf.nLen >= (size_t)vocab * sizeof(float)) {
            work_logits = (float *)pra[n_in + 1u].buf.pv;
            roar_copy_f32(work_logits, logits_in, vocab);
        } else {
            work_logits = (float *)(uintptr_t)logits_in;
        }

        RoarPhraseBoostHeaderWire hdr;
        if (in->aux_va != 0u && in->aux2_va != 0u) {
            RoarPhraseBoostNodeWire *nodes = (RoarPhraseBoostNodeWire *)(uintptr_t)in->aux_va;
            RoarPhraseBoostEdgeWire *edges = (RoarPhraseBoostEdgeWire *)(uintptr_t)in->aux2_va;
            rc = roar_phrase_boost_upload(boost_bytes, boost_len, &hdr, nodes, edges);
            if (rc == 0) {
                uint32_t st = in->aux_u32;
                int32_t chosen = roar_phrase_boost_pick(
                    work_logits, vocab, in->extra_i32, &hdr, nodes, edges, &st, NULL);
                out->out_i32 = chosen;
                out->out_u32 = st;
            }
        } else {
            /* Zero-extra-slab path: read directly after validating header/bounds. */
            if (boost_len < (uint32_t)sizeof(RoarPhraseBoostHeaderWire)) { rc = -3; break; }
            memcpy(&hdr, boost_bytes, sizeof(hdr));
            uint64_t nbytes = (uint64_t)hdr.n_nodes * sizeof(RoarPhraseBoostNodeWire);
            uint64_t ebytes = (uint64_t)hdr.n_edges * sizeof(RoarPhraseBoostEdgeWire);
            if (hdr.n_nodes > ROAR_DSP_MAX_BOOST_NODES ||
                hdr.n_edges > ROAR_DSP_MAX_BOOST_EDGES ||
                (uint64_t)boost_len < sizeof(hdr) + nbytes + ebytes) {
                rc = -4;
                break;
            }
            const RoarPhraseBoostNodeWire *nodes =
                (const RoarPhraseBoostNodeWire *)(boost_bytes + sizeof(hdr));
            const RoarPhraseBoostEdgeWire *edges =
                (const RoarPhraseBoostEdgeWire *)(boost_bytes + sizeof(hdr) + nbytes);
            uint32_t st = in->aux_u32;
            int32_t chosen = roar_phrase_boost_pick(
                work_logits, vocab, in->extra_i32, &hdr, nodes, edges, &st, NULL);
            out->out_i32 = chosen;
            out->out_u32 = st;
        }
        break;
    }

    case ROAR_SELFTEST_UDMA_COPY: {
        const void *src = (n_in >= 2u && pra[1].buf.pv)
                              ? pra[1].buf.pv
                              : (const void *)(uintptr_t)in->aux_va;
        void *dst = (n_out >= 2u && pra[n_in + 1u].buf.pv)
                        ? pra[n_in + 1u].buf.pv
                        : (void *)(uintptr_t)in->aux2_va;
        if (!src || !dst || in->m == 0u) { rc = -1; break; }
        rc = roar_udma_copy_test(src, dst, in->m);
        break;
    }

    case ROAR_SELFTEST_HMX_SWIGLU: {
        if (n_in < 3u || n_out < 3u) { rc = -1; break; }
        const float *x = (const float *)pra[1].buf.pv;
        const RoarMatDesc *mats = (const RoarMatDesc *)pra[2].buf.pv;
        if (pra[2].buf.nLen < 3u * sizeof(RoarMatDesc) || in->aux_va == 0u) { rc = -2; break; }
        const uint64_t *slab_va = (const uint64_t *)(uintptr_t)in->aux_va;
        uint32_t n_slabs = in->aux_u32;
        float *y = (float *)pra[n_in + 1u].buf.pv;
        float *scratch = (float *)pra[n_in + 2u].buf.pv;
        int allow_hmx = (roar_hmx_is_ready() && !(in->flags & ROAR_ENC_FLAG_FORCE_HVX))
                            ? ROAR_HMX_MODE_F16_ONLY
                            : ROAR_HMX_MODE_OFF;
        int use_udma = (roar_udma_is_ready() && !(in->flags & ROAR_DEC_FLAG_FORCE_NO_UDMA)) ? 1 : 0;
        roar_hmx_swiglu_f32(&mats[0], NULL, &mats[1], NULL, &mats[2], NULL,
                            slab_va, n_slabs, x, in->m, y, scratch, allow_hmx, use_udma);
        out->out_u32 = (allow_hmx != ROAR_HMX_MODE_OFF) ? 1u : 0u;
        break;
    }

    case ROAR_SELFTEST_HMX_W8A8_SWIGLU: {
        if (n_in < 3u || n_out < 3u) { rc = -1; break; }
        const float *x = (const float *)pra[1].buf.pv;
        const RoarMatDesc *mats = (const RoarMatDesc *)pra[2].buf.pv;
        if (pra[2].buf.nLen < 3u * sizeof(RoarMatDesc) || in->aux_va == 0u) { rc = -2; break; }
        const uint64_t *slab_va = (const uint64_t *)(uintptr_t)in->aux_va;
        uint32_t n_slabs = in->aux_u32;
        float *y = (float *)pra[n_in + 1u].buf.pv;
        float *scratch = (float *)pra[n_in + 2u].buf.pv;
        int use_udma = (roar_udma_is_ready() && !(in->flags & ROAR_DEC_FLAG_FORCE_NO_UDMA)) ? 1 : 0;
        int force_w8a8 = (in->flags & ROAR_ENC_FLAG_FORCE_W8A8_HMX) ? 1 : 0;
        int used = 0;
        if (roar_hmx_is_ready() && !(in->flags & ROAR_ENC_FLAG_FORCE_HVX)) {
            used = roar_hmx_i8_swiglu_f32(&mats[0], NULL, &mats[1], NULL, &mats[2], NULL,
                                          slab_va, n_slabs, x, in->m, y, use_udma, force_w8a8);
        }
        if (!used) {
            int fb_mode = (roar_hmx_is_ready() && !(in->flags & ROAR_ENC_FLAG_FORCE_HVX))
                              ? ROAR_HMX_MODE_F16_ONLY
                              : ROAR_HMX_MODE_OFF;
            roar_hmx_swiglu_f32(&mats[0], NULL, &mats[1], NULL, &mats[2], NULL,
                                slab_va, n_slabs, x, in->m, y, scratch, fb_mode, use_udma);
        }
        out->out_u32 = (uint32_t)used;
        break;
    }

    default:
        rc = -99;
        break;
    }

    uint64_t t1 = roar_qtimer_now();
    out->elapsed_us = roar_qtimer_us(t1 - t0);
    out->status = rc;
    return rc;
}

/* ============================================================================
 * FastRPC Entry Point (Sole Exported Symbol)
 * ============================================================================ */

__attribute__((visibility("default")))
int roar_dsp_skel_handle_invoke(uint64_t handle, uint32_t sc, roar_remote_arg_t *pra) {
    if (!pra) return -1;

    uint32_t method = (sc >> 24) & 0x1fu;
    uint32_t n_in   = (sc >> 16) & 0xffu;
    uint32_t n_out  = (sc >> 8)  & 0xffu;

    /* FastRPC handle64 lifecycle (h == 0): method 0 opens a handle in pra[2].h64; method 1 closes. */
    if (handle == 0ULL && method == 0u) {
        pra[2].h64 = (uint64_t)ROAR_DSP_MAGIC;
        return 0;
    }
    if (handle == 0ULL && method == 1u) {
        roar_op_shutdown();
        return 0;
    }

    switch (method) {
    case ROAR_DSP_METHOD_PROBE: {
        if (n_out < 1u || !pra[n_in].buf.pv ||
            pra[n_in].buf.nLen < sizeof(RoarDspProbeOut)) {
            return -1;
        }
        roar_op_probe((RoarDspProbeOut *)pra[n_in].buf.pv);
        return 0;
    }

    case ROAR_DSP_METHOD_CLOSE:
    case ROAR_DSP_METHOD_SHUTDOWN: {
        roar_op_shutdown();
        return 0;
    }

    case ROAR_DSP_METHOD_INIT: {
        if (n_in < 1u || n_out < 1u ||
            !pra[0].buf.pv || pra[0].buf.nLen < sizeof(RoarDspInitIn) ||
            !pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(RoarDspInitOut)) {
            return -1;
        }
        return roar_op_init((const RoarDspInitIn *)pra[0].buf.pv,
                            (RoarDspInitOut *)pra[n_in].buf.pv);
    }

    case ROAR_DSP_METHOD_COHERE_ENCODE: {
        if (n_in < 3u || n_out < 1u ||
            !pra[0].buf.pv || pra[0].buf.nLen < sizeof(RoarCohereEncodeIn) ||
            !pra[1].buf.pv || pra[1].buf.nLen < sizeof(RoarCohereModelDesc) ||
            !pra[2].buf.pv ||
            !pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(RoarCohereEncodeOut)) {
            return -1;
        }
        const RoarCohereEncodeIn *ein = (const RoarCohereEncodeIn *)pra[0].buf.pv;
        const RoarCohereModelDesc *m = (const RoarCohereModelDesc *)pra[1].buf.pv;
        uint64_t mel_bytes = (uint64_t)m->n_mels * (uint64_t)ein->n_mel_frames * sizeof(float);
        if ((uint64_t)pra[2].buf.nLen < mel_bytes) return -2;

        roar_hvx_enter();
        roar_hmx_enter();
        int32_t rc = roar_op_cohere_encode(
            ein, m, (const float *)pra[2].buf.pv,
            (RoarCohereEncodeOut *)pra[n_in].buf.pv);
        roar_hmx_leave();
        roar_hvx_leave();
        return rc;
    }

    case ROAR_DSP_METHOD_COHERE_DECODE_CHUNK: {
        if (n_in < 2u || n_out < 1u ||
            !pra[0].buf.pv || pra[0].buf.nLen < sizeof(RoarCohereDecodeIn) ||
            !pra[1].buf.pv || pra[1].buf.nLen < sizeof(RoarCohereModelDesc) ||
            !pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(RoarCohereDecodeOut)) {
            return -1;
        }
        const uint8_t *boost_bytes = (n_in >= 3u) ? (const uint8_t *)pra[2].buf.pv : NULL;
        uint32_t boost_len = (n_in >= 3u) ? (uint32_t)pra[2].buf.nLen : 0u;

        roar_hvx_enter();
        int32_t rc = roar_op_cohere_decode_chunk(
            (const RoarCohereDecodeIn *)pra[0].buf.pv,
            (const RoarCohereModelDesc *)pra[1].buf.pv,
            boost_bytes, boost_len,
            (RoarCohereDecodeOut *)pra[n_in].buf.pv);
        roar_hvx_leave();
        return rc;
    }

    case ROAR_DSP_METHOD_L2_DRAIN: {
        return 0;
    }

    case ROAR_DSP_METHOD_SELFTEST: {
        if (n_in < 1u || n_out < 1u ||
            !pra[0].buf.pv || pra[0].buf.nLen < sizeof(RoarSelftestIn) ||
            !pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(RoarSelftestOut)) {
            return -1;
        }
        roar_hvx_enter();
        roar_hmx_enter();
        int32_t rc = roar_op_kernel_selftest(
            n_in, n_out, pra,
            (const RoarSelftestIn *)pra[0].buf.pv,
            (RoarSelftestOut *)pra[n_in].buf.pv);
        roar_hmx_leave();
        roar_hvx_leave();
        return rc;
    }

    case ROAR_DSP_METHOD_PARAKEET_ENCODE: {
        if (n_in < 3u || n_out < 2u ||
            !pra[0].buf.pv || pra[0].buf.nLen < sizeof(RoarParakeetEncodeIn) ||
            !pra[1].buf.pv || pra[1].buf.nLen < sizeof(RoarParakeetModelDesc) ||
            !pra[2].buf.pv ||
            !pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(RoarParakeetEncodeOut) ||
            !pra[n_in + 1u].buf.pv) {
            return -1;
        }
        const RoarParakeetEncodeIn *pin = (const RoarParakeetEncodeIn *)pra[0].buf.pv;
        const RoarParakeetModelDesc *pm = (const RoarParakeetModelDesc *)pra[1].buf.pv;
        uint64_t mel_bytes = (uint64_t)pm->n_mels * (uint64_t)pin->n_mel_frames * sizeof(float);
        if ((uint64_t)pra[2].buf.nLen < mel_bytes) return -2;

        roar_hvx_enter();
        roar_hmx_enter();
        int32_t rc = roar_op_parakeet_encode(
            pin, pm, (const float *)pra[2].buf.pv,
            (float *)pra[n_in + 1u].buf.pv,
            (uint32_t)(pra[n_in + 1u].buf.nLen / sizeof(float)),
            (RoarParakeetEncodeOut *)pra[n_in].buf.pv);
        roar_hmx_leave();
        roar_hvx_leave();
        return rc;
    }

    case ROAR_DSP_METHOD_WHISPER_ENCODE: {
        if (n_in < 3u || n_out < 1u ||
            !pra[0].buf.pv || pra[0].buf.nLen < sizeof(RoarWhisperEncodeIn) ||
            !pra[1].buf.pv || pra[1].buf.nLen < sizeof(RoarWhisperModelDesc) ||
            !pra[2].buf.pv ||
            !pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(RoarWhisperEncodeOut)) {
            return -1;
        }
        const RoarWhisperEncodeIn *win = (const RoarWhisperEncodeIn *)pra[0].buf.pv;
        const RoarWhisperModelDesc *wm = (const RoarWhisperModelDesc *)pra[1].buf.pv;
        uint64_t mel_bytes = (uint64_t)wm->n_mels * (uint64_t)win->n_mel_frames * sizeof(float);
        if ((uint64_t)pra[2].buf.nLen < mel_bytes) return -2;

        roar_hvx_enter();
        roar_hmx_enter();
        int32_t rc = roar_op_whisper_encode(
            win, wm, (const float *)pra[2].buf.pv,
            (RoarWhisperEncodeOut *)pra[n_in].buf.pv);
        roar_hmx_leave();
        roar_hvx_leave();
        return rc;
    }

    case ROAR_DSP_METHOD_WHISPER_DECODE_CHUNK: {
        if (n_in < 2u || n_out < 1u ||
            !pra[0].buf.pv || pra[0].buf.nLen < sizeof(RoarWhisperDecodeIn) ||
            !pra[1].buf.pv || pra[1].buf.nLen < sizeof(RoarWhisperModelDesc) ||
            !pra[n_in].buf.pv || pra[n_in].buf.nLen < sizeof(RoarWhisperDecodeOut)) {
            return -1;
        }
        float *logits_out = (n_out >= 2u && pra[n_in + 1u].buf.pv)
                                ? (float *)pra[n_in + 1u].buf.pv
                                : NULL;
        uint32_t logits_cap = (n_out >= 2u && pra[n_in + 1u].buf.pv)
                                  ? (uint32_t)(pra[n_in + 1u].buf.nLen / sizeof(float))
                                  : 0u;

        roar_hvx_enter();
        roar_hmx_enter();
        int32_t rc = roar_op_whisper_decode_chunk(
            (const RoarWhisperDecodeIn *)pra[0].buf.pv,
            (const RoarWhisperModelDesc *)pra[1].buf.pv,
            logits_out, logits_cap,
            (RoarWhisperDecodeOut *)pra[n_in].buf.pv);
        roar_hmx_leave();
        roar_hvx_leave();
        return rc;
    }

    default:
        return -1;
    }
}
