// SPDX-License-Identifier: MIT
// Minimal host-test FastRPC base typedefs for test_iface_loopback when external
// qualcomm/fastrpc headers are not present. Matches BSD-3 qualcomm/fastrpc inc/AEEStdDef.h.
#ifndef ROAR_IFACE_TEST_AEESTDDEF_H
#define ROAR_IFACE_TEST_AEESTDDEF_H

#include <stdint.h>

typedef int      AEEResult;
typedef uint32_t uint32;
typedef uint64_t uint64;
typedef int32_t  int32;
typedef int64_t  int64;
typedef uint8_t  boolean;

#ifndef TRUE
#define TRUE 1
#endif
#ifndef FALSE
#define FALSE 0
#endif

#endif /* ROAR_IFACE_TEST_AEESTDDEF_H */
