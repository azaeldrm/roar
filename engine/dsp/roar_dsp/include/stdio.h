// SPDX-License-Identifier: MIT
// Freestanding stdio.h for Hexagon DSP.
// snprintf/vsnprintf are provided in core/hexagon/dsp/rt_printf.inc so the DSP library
// does not depend on unproven firmware stdio exports.
#ifndef ROAR_DSP_STDIO_H
#define ROAR_DSP_STDIO_H

#include <stdarg.h>
#include <stddef.h>

typedef struct roar_dsp_file FILE;

extern int snprintf(char *buf, size_t size, const char *fmt, ...);
extern int vsnprintf(char *buf, size_t size, const char *fmt, va_list ap);
extern int printf(const char *fmt, ...);

#endif /* ROAR_DSP_STDIO_H */
