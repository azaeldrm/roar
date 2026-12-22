// SPDX-License-Identifier: MIT
// Minimal host-test FastRPC remote.h definitions for test_iface_loopback when
// external qualcomm/fastrpc headers are not present.
// Wire macros and struct layouts match BSD-3 qualcomm/fastrpc inc/remote.h.
#ifndef ROAR_IFACE_TEST_REMOTE_H
#define ROAR_IFACE_TEST_REMOTE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define REMOTE_SCALARS_METHOD_ATTR(dwScalars) (((dwScalars) >> 29) & 0x7u)
#define REMOTE_SCALARS_METHOD(dwScalars)      (((dwScalars) >> 24) & 0x1fu)
#define REMOTE_SCALARS_INBUFS(dwScalars)      (((dwScalars) >> 16) & 0xffu)
#define REMOTE_SCALARS_OUTBUFS(dwScalars)     (((dwScalars) >> 8) & 0xffu)
#define REMOTE_SCALARS_INHANDLES(dwScalars)   (((dwScalars) >> 4) & 0x0fu)
#define REMOTE_SCALARS_OUTHANDLES(dwScalars)  ((dwScalars) & 0x0fu)

#define REMOTE_SCALARS_MAKEX(nAttr, nMethod, nIn, nOut, noIn, noOut) \
    ((((uint32_t)(nAttr)   & 0x7u)  << 29) | \
     (((uint32_t)(nMethod) & 0x1fu) << 24) | \
     (((uint32_t)(nIn)     & 0xffu) << 16) | \
     (((uint32_t)(nOut)    & 0xffu) << 8)  | \
     (((uint32_t)(noIn)    & 0x0fu) << 4)  | \
      ((uint32_t)(noOut)   & 0x0fu))

#define REMOTE_SCALARS_MAKE(nMethod, nIn, nOut) REMOTE_SCALARS_MAKEX(0, nMethod, nIn, nOut, 0, 0)

#define REMOTE_SCALARS_LENGTH(sc) (REMOTE_SCALARS_INBUFS(sc) +    \
                                   REMOTE_SCALARS_OUTBUFS(sc) +   \
                                   REMOTE_SCALARS_INHANDLES(sc) + \
                                   REMOTE_SCALARS_OUTHANDLES(sc))

typedef uint32_t remote_handle;
typedef uint64_t remote_handle64;

typedef struct {
    void  *pv;
    size_t nLen;
} remote_buf;

typedef struct {
    int32_t  fd;
    uint32_t offset;
} remote_dma_handle;

typedef union {
    remote_buf        buf;
    remote_handle     h;
    remote_handle64   h64;
    remote_dma_handle dma;
} remote_arg;

int remote_handle64_open(const char *name, remote_handle64 *ph);
int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg *pra);
int remote_handle64_close(remote_handle64 h);

#ifdef __cplusplus
}
#endif

#endif /* ROAR_IFACE_TEST_REMOTE_H */
