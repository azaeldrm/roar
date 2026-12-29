// SPDX-License-Identifier: MIT
// Thin wrapper over BSD-3 qualcomm/fastrpc inc/HAP_farf.h (via #include_next).
// - Makes HAP_setFARFRuntimeLoggingParams weak, returning AEE_EUNSUPPORTED when absent.
// - Disables FARF in release builds (as in oxe open_abi/runtime.h, MIT) so no
//   unchecked HAP_debug / vsnprintf calls are emitted.
// - In HTP_DEBUG builds, routes FARF only through weak HAP_debug_v2 when non-null.
#ifndef ROAR_DSP_HAP_FARF_WRAP_H
#define ROAR_DSP_HAP_FARF_WRAP_H

#include <AEEStdErr.h>
#include_next <HAP_farf.h>

extern int roar_weak_HAP_setFARFRuntimeLoggingParams(
    unsigned int mask, const char *files[], unsigned short numberOfFiles)
    __asm__("HAP_setFARFRuntimeLoggingParams") __attribute__((weak, visibility("default")));

static inline int roar_HAP_setFARFRuntimeLoggingParams(
    unsigned int mask, const char *files[], unsigned short numberOfFiles) {
    if (roar_weak_HAP_setFARFRuntimeLoggingParams) {
        return roar_weak_HAP_setFARFRuntimeLoggingParams(mask, files, numberOfFiles);
    }
    return AEE_EUNSUPPORTED;
}

#define HAP_setFARFRuntimeLoggingParams roar_HAP_setFARFRuntimeLoggingParams

extern void roar_weak_HAP_debug_v2(int level, const char *file, int line, const char *format, ...)
    __asm__("HAP_debug_v2") __attribute__((weak, visibility("default")));

#undef FARF
#if defined(HTP_DEBUG) && HTP_DEBUG
#define _ROAR_FARF_0(x, ...) ((void)0)
#define _ROAR_FARF_1(x, ...) \
    do { \
        if (roar_weak_HAP_debug_v2) { \
            roar_weak_HAP_debug_v2(FARF_##x##_LEVEL, __FILENAME__, __LINE__, ##__VA_ARGS__); \
        } \
    } while (0)
#define FARF(x, ...) _FARF_PASTE(_ROAR_FARF_, _FARF_VAL(FARF_##x))(x, ##__VA_ARGS__)
#else
#define FARF(x, ...) ((void)0)
#endif

#endif /* ROAR_DSP_HAP_FARF_WRAP_H */
