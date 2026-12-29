// SPDX-License-Identifier: MIT
// Open QuRT HVX ownership declarations.
// Source: oxstack/oxe npu/oxn/dsp/open_abi/threads.h @ fd0f0088 (MIT).
#ifndef ROAR_DSP_QURT_HVX_H
#define ROAR_DSP_QURT_HVX_H

enum {
    QURT_HVX_MODE_128B = 1,
};

extern int qurt_hvx_lock(int mode);
extern int qurt_hvx_unlock(void);
extern int qurt_hvx_get_units(void);

#endif /* ROAR_DSP_QURT_HVX_H */
