// SPDX-License-Identifier: MIT
// Thin wrapper over BSD-3 qualcomm/fastrpc inc/AEEStdDef.h (via #include_next).
// Adds the legacy C typedefs (uint32, boolean, TRUE/FALSE) used by ggml htp/main.c;
// boolean = 1 byte matches oxe open_abi/resources.h (MIT) and runtime.h (MIT).
#ifndef ROAR_DSP_AEESTDDEF_WRAP_H
#define ROAR_DSP_AEESTDDEF_WRAP_H

#include_next <AEEStdDef.h>

#include <stdint.h>

#ifndef _UINT32_DEFINED
typedef uint32_t uint32;
#define _UINT32_DEFINED
#endif

#ifndef _BOOLEAN_DEFINED
typedef uint8_t boolean;
#define _BOOLEAN_DEFINED
#endif

#ifndef FALSE
#define FALSE 0
#endif

#ifndef TRUE
#define TRUE 1
#endif

#endif /* ROAR_DSP_AEESTDDEF_WRAP_H */
