// SPDX-License-Identifier: MIT
// Open QuRT futex declarations used by ggml work-queue.c, hmx-queue.c, dma-proxy.c.
// UNPROVEN on phone unsigned PD (not in Step 1 or oxe imports.txt); listed in report.
#ifndef ROAR_DSP_QURT_FUTEX_H
#define ROAR_DSP_QURT_FUTEX_H

extern int qurt_futex_wait(void *lock, unsigned int val);
extern int qurt_futex_wake(void *lock, unsigned int n_threads);

#endif /* ROAR_DSP_QURT_FUTEX_H */
