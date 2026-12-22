// SPDX-License-Identifier: MIT
// Thin wrapper over BSD-3 qualcomm/fastrpc inc/dspqueue.h (via #include_next).
// Makes dspqueue_read_noblock optional (weak), falling back to dspqueue_read(..., 0)
// which dspqueue.h documents as non-blocking ("zero for non-blocking behavior").
#ifndef ROAR_DSP_DSPQUEUE_WRAP_H
#define ROAR_DSP_DSPQUEUE_WRAP_H

#include_next <dspqueue.h>

extern AEEResult roar_weak_dspqueue_read_noblock(
    dspqueue_t queue, uint32_t *flags,
    uint32_t max_buffers, uint32_t *num_buffers, struct dspqueue_buffer *buffers,
    uint32_t max_message_length, uint32_t *message_length, uint8_t *message)
    __asm__("dspqueue_read_noblock") __attribute__((weak, visibility("default")));

static inline AEEResult roar_dspqueue_read_noblock(
    dspqueue_t queue, uint32_t *flags,
    uint32_t max_buffers, uint32_t *num_buffers, struct dspqueue_buffer *buffers,
    uint32_t max_message_length, uint32_t *message_length, uint8_t *message) {
    if (roar_weak_dspqueue_read_noblock) {
        return roar_weak_dspqueue_read_noblock(
            queue, flags, max_buffers, num_buffers, buffers,
            max_message_length, message_length, message);
    }
    return dspqueue_read(
        queue, flags, max_buffers, num_buffers, buffers,
        max_message_length, message_length, message, 0);
}

#define dspqueue_read_noblock roar_dspqueue_read_noblock

#endif /* ROAR_DSP_DSPQUEUE_WRAP_H */
