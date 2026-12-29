// SPDX-License-Identifier: MIT
// Freestanding assert.h for Hexagon DSP (matches oxe open_abi/runtime.h, MIT).
#ifndef ROAR_DSP_ASSERT_H
#define ROAR_DSP_ASSERT_H

#ifdef NDEBUG
#define assert(expr) ((void)0)
#else
extern _Noreturn void abort(void);
#define assert(expr) ((expr) ? (void)0 : abort())
#endif

#endif /* ROAR_DSP_ASSERT_H */
