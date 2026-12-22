// SPDX-License-Identifier: MIT
// Open DSP memory mapping declarations.
// HAP_PROT_READ/WRITE and HAP_mmap/HAP_munmap: oxstack/oxe open_abi/runtime.h (MIT).
// HAP_mmap2/HAP_munmap2: weak with safe fallback to HAP_mmap/HAP_munmap on firmware
// that only exports the 32-bit-size symbols.
// HAP_mem_request: weak with safe fallback returning AEE_EUNSUPPORTED (unused on v75;
// main.c only calls it under __HVX_ARCH__ > 79). Payload layout has no public source.
#ifndef ROAR_DSP_HAP_MEM_H
#define ROAR_DSP_HAP_MEM_H

#include <AEEStdErr.h>
#include <stddef.h>
#include <stdint.h>

// Protection flags from oxe open_abi/runtime.h (MIT).
enum {
    HAP_PROT_READ  = 1,
    HAP_PROT_WRITE = 2,
};

extern void *HAP_mmap(void *addr, int len, int prot, int flags, int fd, int offset)
    __attribute__((visibility("default")));
extern int   HAP_munmap(void *addr, int len)
    __attribute__((visibility("default")));

// Optional 64-bit-length variants (called by ggml main.c when __HVX_ARCH__ > 73).
// Distinct inline wrapper names + macros avoid colliding with the __asm__ symbol names.
extern void *roar_weak_HAP_mmap2(void *addr, size_t len, int prot, int flags, int fd, int offset)
    __asm__("HAP_mmap2") __attribute__((weak, visibility("default")));
extern int roar_weak_HAP_munmap2(void *addr, size_t len)
    __asm__("HAP_munmap2") __attribute__((weak, visibility("default")));

static inline void *roar_HAP_mmap2(void *addr, size_t len, int prot, int flags, int fd, int offset) {
    if (roar_weak_HAP_mmap2) {
        return roar_weak_HAP_mmap2(addr, len, prot, flags, fd, offset);
    }
    if (len > (size_t)0x7fffffffu) {
        return (void *)-1;
    }
    return HAP_mmap(addr, (int)len, prot, flags, fd, offset);
}

static inline int roar_HAP_munmap2(void *addr, size_t len) {
    if (roar_weak_HAP_munmap2) {
        return roar_weak_HAP_munmap2(addr, len);
    }
    if (len > (size_t)0x7fffffffu) {
        return AEE_EBADPARM;
    }
    return HAP_munmap(addr, (int)len);
}

#define HAP_mmap2   roar_HAP_mmap2
#define HAP_munmap2 roar_HAP_munmap2

// UNPROVEN (needs probing on the phone if v81+ extended mmap is ever enabled):
// HAP_mem_req_payload_t layout and HAP_MEM_* constants have no public source.
// On v75 (__HVX_ARCH__ == 75), main.c never compiles or calls HAP_mem_request.
enum {
    HAP_MEM_MAP                 = 0,
    HAP_MEM_UNMAP               = 0,
    HAP_MEM_CACHE_NON_SHARED    = 0,
    HAP_MEM_FLAGS_EXTENDED_MAP  = 0,
};

typedef struct {
    uint32_t request_id;
    union {
        struct {
            uint64_t len;
            uint32_t prot;
            uint32_t flags;
            uint32_t fd;
            uint64_t dsp_va;
        } mmap;
        struct {
            uint64_t dsp_va;
            uint64_t len;
        } munmap;
    };
} HAP_mem_req_payload_t;

extern int roar_weak_HAP_mem_request(HAP_mem_req_payload_t *payload)
    __asm__("HAP_mem_request") __attribute__((weak, visibility("default")));

static inline int roar_HAP_mem_request(HAP_mem_req_payload_t *payload) {
    (void)payload;
    // Do not invoke roar_weak_HAP_mem_request with an unverified payload layout.
    return AEE_EUNSUPPORTED;
}

#define HAP_mem_request roar_HAP_mem_request

#endif /* ROAR_DSP_HAP_MEM_H */
