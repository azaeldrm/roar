// SPDX-License-Identifier: MIT
// Compatibility shims allowing ggml-hexagon (from llama.cpp @ ddf69902) to compile against
// transcribe.cpp 0.6.0's older ggml core without modifying the core headers or sources.
#pragma once

#include "ggml.h"

#ifdef __cplusplus
extern "C" {
#endif

// Scale of src[i] set by ggml_mul_mat_ext / ggml_mul_mat_id_ext in newer ggml (llama.cpp @ ddf69902
// ggml-impl.h). transcribe.cpp 0.6.0 has neither *_ext op, so these slots are always NULL.
static inline const struct ggml_tensor * ggml_get_src_scale(const struct ggml_tensor * op, int i) {
    GGML_ASSERT(i == 0 || i == 1);
    switch (op->op) {
        case GGML_OP_MUL_MAT:    return op->src[2 + i];
        case GGML_OP_MUL_MAT_ID: return op->src[3 + i];
        default:                 return NULL;
    }
}

// Quantized types that require an external scale tensor in newer ggml (llama.cpp @ ddf69902 ggml.c).
static inline bool ggml_needs_scale(enum ggml_type type) {
    GGML_ASSERT(type >= 0);
    GGML_ASSERT(type < GGML_TYPE_COUNT);
    switch (type) {
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

// Flash-attention bias predicates from newer ggml (llama.cpp @ ddf69902 ggml-impl.h).
// In transcribe.cpp 0.6.0, ggml_flash_attn_ext_add_indexed_bias stores table in src[6] and
// indices in src[7] (always together), so both helpers agree with ggml_flash_attn_ext_has_indexed_bias.
static inline bool ggml_flash_attn_ext_has_bias(const struct ggml_tensor * a) {
    return a->op == GGML_OP_FLASH_ATTN_EXT && a->src[6] != NULL;
}

static inline bool ggml_flash_attn_ext_bias_is_indexed(const struct ggml_tensor * a) {
    return ggml_flash_attn_ext_has_bias(a) && a->src[7] != NULL;
}

#ifdef __cplusplus
}
#endif
