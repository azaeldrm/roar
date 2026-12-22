// SPDX-License-Identifier: MIT
// Explicit user-mode range cache maintenance (dccleaninva + syncht) for Hexagon DSP.
// Replaces qurt_mem_cache_clean(0, 0, ...) whole-cache calls without relying on
// unverified QuRT cache-clean enum constants.
// Range-splitting across the HVX work queue follows ggml's older htp-dcache.c (MIT).
//
// Weight-flush caching assumption (when ROAR_DCACHE_FLUSH_ALL is not enabled):
//   Weight tensors (flagged HTP_TENSOR_WEIGHT by ggml-hexagon.cpp on USAGE_WEIGHTS
//   buffers) are assumed immutable on the host after their first DSP use while the
//   backing DMA-buf remains mapped. Each weight VA range is flushed+invalidated before
//   its first DSP use after its buffer is mapped, and not flushed again until that
//   mmap slot is unmapped/remapped (or the tensor transitions to HTP_TENSOR_TILED via
//   host runtime repacking). Non-weight tensors and all op destinations (including any
//   op destination flagged HTP_TENSOR_WEIGHT) are still flushed unconditionally.
//   Build with -DROAR_DCACHE_FLUSH_ALL=1 to flush all weights on every batch_start
//   for A/B correctness/speed comparison on device.
#ifndef ROAR_DCACHE_H
#define ROAR_DCACHE_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// L1D line size on Hexagon v73+ is 64 B (matches hex_l2flush in hex-utils.h).
#define ROAR_DCACHE_LINE_SIZE         64u
#define ROAR_DCACHE_BLOCK_SIZE        (ROAR_DCACHE_LINE_SIZE * 8u) // 512 B per worker chunk
#define ROAR_DCACHE_WQ_THRESHOLD      (4u * 1024u)
#define ROAR_DCACHE_MAX_MERGED_RANGES 64u

// Fixed per-session tracker for weight ranges already cleaned+invalidated since their
// backing mmap slot was mapped. Shared pool across up to 64 mmap slots (HTP_MAX_MMAPS).
#define ROAR_DCACHE_MAX_MMAP_SLOTS    64u
#define ROAR_DCACHE_WEIGHT_MAX_RANGES 512u

struct roar_dcache_range {
    uint32_t start; // 64-byte aligned inclusive start VA
    uint32_t end;   // 64-byte aligned exclusive end VA (start < end)
};

struct roar_dcache_set {
    struct roar_dcache_range ranges[ROAR_DCACHE_MAX_MERGED_RANGES];
    uint32_t                 count;
    uint64_t                 total_bytes;
};

struct roar_dcache_split_range {
    uint32_t start;
    uint32_t end;
    uint32_t block_first;
    uint32_t n_blocks;
};

struct roar_dcache_plan {
    struct roar_dcache_split_range ranges[ROAR_DCACHE_MAX_MERGED_RANGES];
    uint32_t                       n_ranges;
    uint32_t                       total_blocks;
    uint32_t                       blocks_per_worker;
    uint32_t                       n_workers;
};

struct roar_dcache_weight_entry {
    uint32_t start; // 64-byte aligned inclusive start VA
    uint32_t end;   // 64-byte aligned exclusive end VA (start < end)
    uint8_t  key;   // (mmap_slot << 1) | (tiled ? 1 : 0)
    uint8_t  pad[3];
};

struct roar_dcache_weight_cache {
    struct roar_dcache_weight_entry entries[ROAR_DCACHE_WEIGHT_MAX_RANGES];
    uint32_t count;
    uint32_t slot_fd[ROAR_DCACHE_MAX_MMAP_SLOTS];
    uint32_t slot_base[ROAR_DCACHE_MAX_MMAP_SLOTS];
    uint64_t slot_size[ROAR_DCACHE_MAX_MMAP_SLOTS];
    uint8_t  slot_valid[ROAR_DCACHE_MAX_MMAP_SLOTS];
};

typedef void (*roar_dcache_flush_cb_t)(const struct roar_dcache_set *set, void *user);
typedef void (*roar_dcache_slice_cb_t)(uint32_t start, uint32_t end, void *user);

// Plain-C range set & work-split API (host-testable on PC without Hexagon headers).
void roar_dcache_set_init(struct roar_dcache_set *set);

// Adds [addr, addr + size) aligned outward to 64 B, optionally clamped to
// [clamp_base, clamp_base + clamp_size) when clamp_size > 0.
// Maintains ranges sorted, disjoint, and non-adjacent (merges overlapping and adjacent ranges).
// If the set is full (64 disjoint ranges) and a new disjoint range arrives, invokes
// overflow_flush(set, user) before clearing and inserting the new range so no range is
// dropped and no unmapped gap between separate buffers is ever flushed.
void roar_dcache_set_add(struct roar_dcache_set *set,
                         uint64_t addr, uint64_t size,
                         uint64_t clamp_base, uint64_t clamp_size,
                         roar_dcache_flush_cb_t overflow_flush, void *user);

void roar_dcache_plan_build(struct roar_dcache_plan *plan,
                            const struct roar_dcache_set *set,
                            uint32_t n_workers);

void roar_dcache_plan_slice(const struct roar_dcache_plan *plan,
                            uint32_t worker_idx,
                            roar_dcache_slice_cb_t cb, void *user);

// Plain-C per-mmap weight flush tracker (host-testable on PC without Hexagon headers).
void roar_dcache_weights_init(struct roar_dcache_weight_cache *wc);
void roar_dcache_weights_clear_slot(struct roar_dcache_weight_cache *wc, uint32_t slot);

// Queries [addr, addr + size) (clamped to [clamp_base, clamp_base + clamp_size) and
// aligned outward to 64 B) against tracked clean weight ranges for (slot, tiled).
// Auto-clears the slot if (fd, clamp_base, clamp_size) differs from the recorded mapping.
// Invokes emit_uncovered(u_start, u_end, user) for every sub-range not yet recorded clean,
// then merges the full aligned [s, e) into the tracker. If the tracker is full and [s, e)
// cannot merge into any existing entry, leaves [s, e) unrecorded so future calls flush
// rather than skip. Returns true if recorded (or already covered), false if table was full.
bool roar_dcache_weights_query_and_add(struct roar_dcache_weight_cache *wc,
                                       uint32_t slot, uint32_t fd,
                                       uint64_t addr, uint64_t size,
                                       uint64_t clamp_base, uint64_t clamp_size,
                                       bool tiled,
                                       roar_dcache_slice_cb_t emit_uncovered, void *user);

#if defined(__hexagon__)
struct htp_context;
struct htp_buf_desc;
struct htp_tensor;
struct htp_op_desc;

// Start-of-batch range clean+invalidate: called AFTER prep_op_bufs, prep_tensors, and
// work_queue_wakeup so all tensor VAs are mapped and HVX workers are awake.
// Weight tensors already recorded clean in wcache for their current mmap slot are skipped
// unless ROAR_DCACHE_FLUSH_ALL=1 or wcache is NULL.
void roar_dcache_flush_batch_start(struct htp_context *ctx,
                                   struct roar_dcache_weight_cache *wcache,
                                   const struct htp_buf_desc *bufs, uint32_t n_bufs,
                                   const struct htp_tensor *tens, uint32_t n_tens);

// End-of-batch range clean+invalidate: called AFTER dma_proxy_flush and hmx_queue_flush
// and BEFORE work_queue_suspend so HVX workers can parallelize large flushes.
void roar_dcache_flush_batch_end(struct htp_context *ctx,
                                 const struct htp_buf_desc *bufs, uint32_t n_bufs,
                                 const struct htp_tensor *tens, uint32_t n_tens,
                                 const struct htp_op_desc *ops, uint32_t n_ops);
#endif

#endif /* ROAR_DCACHE_H */
