// SPDX-License-Identifier: MIT
// Freestanding stdlib.h for Hexagon DSP.
// Allocator/abort imports verified in oxe open_abi/imports.txt (MIT):
// calloc, memalign, free, abort.
#ifndef ROAR_DSP_STDLIB_H
#define ROAR_DSP_STDLIB_H

#include <stddef.h>

#define EXIT_SUCCESS 0
#define EXIT_FAILURE 1

extern void          *calloc(size_t nmemb, size_t size);
extern void          *malloc(size_t size);
extern void          *memalign(size_t alignment, size_t size);
extern void           free(void *ptr);
extern _Noreturn void abort(void);

static inline int abs(int x) {
    return x < 0 ? -x : x;
}

static inline long labs(long x) {
    return x < 0 ? -x : x;
}

#endif /* ROAR_DSP_STDLIB_H */
