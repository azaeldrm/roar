// SPDX-License-Identifier: MIT
// Freestanding math.h for Hexagon DSP.
// Single-precision math functions not guaranteed by firmware (floorf, ceilf,
// sqrtf, sinf, cosf, logf, expf, powf) are implemented in core/hexagon/dsp/rt_math.inc.
#ifndef ROAR_DSP_MATH_H
#define ROAR_DSP_MATH_H

#define INFINITY (__builtin_inff())
#define NAN      (__builtin_nanf(""))

#define isnan(x)    __builtin_isnan(x)
#define isinf(x)    __builtin_isinf(x)
#define isfinite(x) __builtin_isfinite(x)

#define fabsf(x) __builtin_fabsf(x)
#define fabs(x)  __builtin_fabs(x)

extern float  floorf(float x);
extern float  ceilf(float x);
extern float  roundf(float x);
extern float  truncf(float x);
extern float  sqrtf(float x);
extern float  sinf(float x);
extern float  cosf(float x);
extern float  logf(float x);
extern float  expf(float x);
extern float  powf(float x, float y);
extern float  fmaxf(float x, float y);
extern float  fminf(float x, float y);
extern float  copysignf(float x, float y);
extern double ldexp(double x, int exp);

#endif /* ROAR_DSP_MATH_H */
