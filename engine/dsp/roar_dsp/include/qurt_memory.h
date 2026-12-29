// SPDX-License-Identifier: MIT
// Open QuRT memory header.
// qurt_mem_cache_clean's enum constants have no public source and a wrong
// "invalidate all" enum could corrupt dirty lines. Do NOT provide a silent shim:
// any call to qurt_mem_cache_clean must fail the build; use roar-dcache.h instead.
#ifndef ROAR_DSP_QURT_MEMORY_H
#define ROAR_DSP_QURT_MEMORY_H

#include <stddef.h>
#include <stdint.h>

typedef unsigned int qurt_addr_t;

extern int qurt_mem_cache_clean(qurt_addr_t addr, size_t size, int opcode, int type)
    __attribute__((error("qurt_mem_cache_clean enum values are unverified; use roar-dcache range flush")));

#endif /* ROAR_DSP_QURT_MEMORY_H */
