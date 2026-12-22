// SPDX-License-Identifier: MIT
// Roar-specific host hooks for the zero-SDK Hexagon FastRPC driver (core/hexagon/host/htp-drv.cpp).
#pragma once

#ifdef __cplusplus
extern "C" {
#endif

// Overrides the DSP library search directory used by htp_lib_dir(). NULL or empty clears the override
// so htp_lib_dir() falls back to GGML_HEXAGON_LIBHTP_DIR and ADSP_LIBRARY_PATH.
void roar_hexagon_set_dsp_lib_dir(const char * dir);

#ifdef __cplusplus
}
#endif
