// SPDX-License-Identifier: MIT
// Freestanding string.h for Hexagon DSP.
// Maps memcpy/memset to compiler builtins (as in oxe open_abi/runtime.h, MIT) so
// constant-size bit casts and copies stay inline under -ffreestanding.
#ifndef ROAR_DSP_STRING_H
#define ROAR_DSP_STRING_H

#include <stddef.h>

extern void  *memcpy(void *restrict dst, const void *restrict src, size_t n);
extern void  *memmove(void *dst, const void *src, size_t n);
extern void  *memset(void *dst, int c, size_t n);
extern int    memcmp(const void *a, const void *b, size_t n);
extern size_t strlen(const char *s);
extern int    strcmp(const char *a, const char *b);
extern int    strncmp(const char *a, const char *b, size_t n);
extern char  *strncpy(char *restrict dst, const char *restrict src, size_t n);

#define memcpy  __builtin_memcpy
#define memset  __builtin_memset

#endif /* ROAR_DSP_STRING_H */
