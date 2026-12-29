// SPDX-License-Identifier: MIT
// Minimal host-test FastRPC error codes for test_iface_loopback when external
// qualcomm/fastrpc headers are not present. Matches BSD-3 qualcomm/fastrpc inc/AEEStdErr.h.
#ifndef ROAR_IFACE_TEST_AEESTDERR_H
#define ROAR_IFACE_TEST_AEESTDERR_H

#define DSP_AEE_EOFFSET 0x80000400

#if defined(__hexagon__)
#define AEE_EOFFSET DSP_AEE_EOFFSET
#else
#define AEE_EOFFSET 0x00000000
#endif

#define AEE_SUCCESS            0
#define AEE_EFAILED            (AEE_EOFFSET + 0x001)
#define AEE_ENOMEMORY          (AEE_EOFFSET + 0x002)
#define AEE_EVERSIONNOTSUPPORT (AEE_EOFFSET + 0x004)
#define AEE_EBADPARM           (AEE_EOFFSET + 0x00E)
#define AEE_EUNSUPPORTED       (AEE_EOFFSET + 0x014)
#define AEE_EITEMBUSY          (AEE_EOFFSET + 0x01D)

#endif /* ROAR_IFACE_TEST_AEESTDERR_H */
