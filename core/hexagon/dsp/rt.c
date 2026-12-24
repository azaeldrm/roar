//===-- rt.c - Zero-SDK Hexagon DSP compiler & libm/libc runtime helpers ---===//
//
// Half-precision conversion routines (__truncsfhf2, __extendhfsf2) are ported
// from the LLVM Project compiler-rt (fp_trunc_impl.inc, fp_extend_impl.inc,
// llvm/llvm-project @ a3d24e4a), under the
// Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
// Integer division/modulo, single-precision libm helpers, and minimal snprintf
// avoid importing symbols that are not guaranteed by unsigned CDSP firmware
// (not present in oxstack/oxe open_abi/imports.txt). All math helpers avoid
// double-precision arithmetic so Hexagon codegen emits zero soft-double calls.
//===----------------------------------------------------------------------===//

#include <stdarg.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef ROAR_RT_TEST_PREFIX
#define ROAR_RT_CAT2(a, b) a##b
#define ROAR_RT_CAT(a, b)  ROAR_RT_CAT2(a, b)
#define RT_SYM(name)       ROAR_RT_CAT(ROAR_RT_TEST_PREFIX, name)
#else
#define RT_SYM(name)       name
#endif

static inline uint32_t rt_f32_to_u32(float x) {
    uint32_t u;
    __builtin_memcpy(&u, &x, sizeof(u));
    return u;
}

static inline float rt_u32_to_f32(uint32_t u) {
    float x;
    __builtin_memcpy(&x, &u, sizeof(x));
    return x;
}
// One translation unit, so the DSP library stays the same code as when this was one file.
#include "rt_div.inc"
#include "rt_half.inc"
#include "rt_math.inc"
#include "rt_printf.inc"
