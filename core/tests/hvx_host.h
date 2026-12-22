/* SPDX-License-Identifier: MIT
 *
 * Minimal scalar host emulations of the HVX and HMX intrinsics used by
 * core/hexagon/htp/hmx-utils.h, so the real DSP header can be compiled and
 * unit-tested on the host CPU.
 *
 * Semantics from upstream LLVM Hexagon headers (hvx_hexagon_protos.h,
 * hmx_hexagon_protos.h) and Qualcomm HVX/HMX Programmer's Reference Manuals.
 */
#ifndef ROAR_TESTS_HVX_HOST_H
#define ROAR_TESTS_HVX_HOST_H

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>

#ifndef __HEXAGON_ARCH__

using __fp16 = uint16_t;

struct alignas(128) HVX_Vector {
    uint8_t b[128];
};

struct HVX_UVector {
    uint8_t b[128];
    operator HVX_Vector() const {
        HVX_Vector v;
        std::memcpy(v.b, b, sizeof(v.b));
        return v;
    }
};

struct HVX_VectorPair {
    HVX_Vector lo;
    HVX_Vector hi;
};

struct HVX_VectorPred {
    uint8_t mask[128];
};

/* Test observability hooks for scatter bounds checks and bias loads. */
inline uint32_t  hvx_host_scatter_oob_count = 0;
inline uintptr_t hvx_host_last_bias_rs      = 0;
inline uint32_t  hvx_host_bias_load_count   = 0;

/* HVX: Vd = #0 (hvx_hexagon_protos.h Q6_V_vzero). */
static inline HVX_Vector Q6_V_vzero(void) {
    HVX_Vector v = {};
    return v;
}

/* HVX: Vd = vsplat(Rt) - broadcast 32-bit word across 32 lanes (Q6_V_vsplat_R). */
static inline HVX_Vector Q6_V_vsplat_R(int32_t rt) {
    HVX_Vector v;
    const uint32_t u = static_cast<uint32_t>(rt);
    for (int i = 0; i < 32; ++i) {
        std::memcpy(v.b + i * 4, &u, 4);
    }
    return v;
}

/* HVX: Vd.w = vadd(Vu.w, Vv.w) - 32-lane wrapping word add (Q6_Vw_vadd_VwVw). */
static inline HVX_Vector Q6_Vw_vadd_VwVw(HVX_Vector vu, HVX_Vector vv) {
    HVX_Vector out;
    for (int i = 0; i < 32; ++i) {
        uint32_t a = 0, b = 0;
        std::memcpy(&a, vu.b + i * 4, 4);
        std::memcpy(&b, vv.b + i * 4, 4);
        const uint32_t s = a + b;
        std::memcpy(out.b + i * 4, &s, 4);
    }
    return out;
}

/* HVX: Qd = vsetq(Rt) - byte predicate mask[i] = (i < (Rt & 127)) (Q6_Q_vsetq_R). */
static inline HVX_VectorPred Q6_Q_vsetq_R(int32_t rt) {
    HVX_VectorPred q = {};
    const uint32_t n = static_cast<uint32_t>(rt) & 127u;
    for (uint32_t i = 0; i < 128u; ++i) {
        q.mask[i] = (i < n) ? 1u : 0u;
    }
    return q;
}

/* HVX: Vdd = vshuff(Vu, Vv, Rt) (Q6_W_vshuff_VVR).
 * For negative power-of-2 Rt = -k (k in {1, 2, 4, 8, 16, 32, 64}), interleaves
 * k-byte elements of Vv (even positions) and Vu (odd positions) into {lo, hi}.
 */
static inline HVX_VectorPair Q6_W_vshuff_VVR(HVX_Vector vu, HVX_Vector vv, int32_t rt) {
    assert(rt < 0);
    const uint32_t k = static_cast<uint32_t>(-rt);
    assert(k >= 1u && k <= 64u && (k & (k - 1u)) == 0u);

    uint8_t out[256];
    const uint32_t n_elems = 128u / k;
    for (uint32_t i = 0; i < n_elems; ++i) {
        std::memcpy(out + (2u * i + 0u) * k, vv.b + i * k, k);
        std::memcpy(out + (2u * i + 1u) * k, vu.b + i * k, k);
    }

    HVX_VectorPair pair;
    std::memcpy(pair.lo.b, out, 128);
    std::memcpy(pair.hi.b, out + 128, 128);
    return pair;
}

/* HVX: lo/hi halves of HVX_VectorPair (Q6_V_lo_W, Q6_V_hi_W). */
static inline HVX_Vector Q6_V_lo_W(HVX_VectorPair w) { return w.lo; }
static inline HVX_Vector Q6_V_hi_W(HVX_VectorPair w) { return w.hi; }

/* HVX: vscatter(Rt, Mu, Vv.w).w = Vw (Q6_vscatter_RMVwV).
 * Scatters 32 word lanes to (uint8_t *)Rt + (Vv.w[k] & ~3) when within [0, Mu].
 */
static inline void Q6_vscatter_RMVwV(uintptr_t rt, uint32_t mu, HVX_Vector vv, HVX_Vector vw) {
    auto * base = reinterpret_cast<uint8_t *>(rt);
    for (int k = 0; k < 32; ++k) {
        uint32_t raw_off = 0;
        std::memcpy(&raw_off, vv.b + 4 * k, 4);
        const uint32_t off = raw_off & ~3u;
        if (off <= mu && off + 3u <= mu) {
            std::memcpy(base + off, vw.b + 4 * k, 4);
        } else {
            ++hvx_host_scatter_oob_count;
        }
    }
}

/* HVX: if (Qs) vscatter(Rt, Mu, Vv.w).w = Vw (Q6_vscatter_QRMVwV).
 * Predicated word scatter; each byte b of lane k writes iff Qs.mask[4*k + b] != 0.
 */
static inline void Q6_vscatter_QRMVwV(HVX_VectorPred qs, uintptr_t rt, uint32_t mu, HVX_Vector vv, HVX_Vector vw) {
    auto * base = reinterpret_cast<uint8_t *>(rt);
    for (int k = 0; k < 32; ++k) {
        uint32_t raw_off = 0;
        std::memcpy(&raw_off, vv.b + 4 * k, 4);
        const uint32_t off = raw_off & ~3u;
        for (int b = 0; b < 4; ++b) {
            if (qs.mask[4 * k + b]) {
                if (off + static_cast<uint32_t>(b) <= mu) {
                    base[off + b] = vw.b[4 * k + b];
                } else {
                    ++hvx_host_scatter_oob_count;
                }
            }
        }
    }
}

/* HMX: bias = mxmem2(Rs) (hmx_hexagon_protos.h Q6_bias_mxmem2_A). */
static inline void Q6_bias_mxmem2_A(void * rs) {
    hvx_host_last_bias_rs = reinterpret_cast<uintptr_t>(rs);
    ++hvx_host_bias_load_count;
}

#endif /* !__HEXAGON_ARCH__ */

#endif /* ROAR_TESTS_HVX_HOST_H */
