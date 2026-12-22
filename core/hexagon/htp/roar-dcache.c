// SPDX-License-Identifier: MIT
// User-mode range cache maintenance (dccleaninva + syncht) for Hexagon DSP.
// Range merging and block-based work-queue splitting follow ggml's htp-dcache.c (MIT).
#include "roar-dcache.h"

#include <string.h>

static inline uint32_t roar_align_down_u32(uint32_t v, uint32_t a) {
    return v & ~(a - 1u);
}

static inline uint32_t roar_align_up_u32(uint32_t v, uint32_t a) {
    uint32_t rem = v & (a - 1u);
    if (rem == 0) {
        return v;
    }
    uint32_t add = a - rem;
    if (v > UINT32_MAX - add) {
        return UINT32_MAX & ~(a - 1u);
    }
    return v + add;
}

static bool roar_clamp_and_align(uint64_t addr, uint64_t size,
                                 uint64_t clamp_base, uint64_t clamp_size,
                                 uint32_t *out_s, uint32_t *out_e) {
    if (size == 0 || addr == 0) {
        return false;
    }
    // 32-bit DSP VA space check (extended >32-bit VAs cannot use 32-bit dccleaninva).
    if (addr > (uint64_t)UINT32_MAX) {
        return false;
    }
    uint64_t end64 = (size > (uint64_t)UINT32_MAX - addr) ? (uint64_t)UINT32_MAX : (addr + size);

    if (clamp_size > 0) {
        if (clamp_base > (uint64_t)UINT32_MAX) {
            return false;
        }
        uint64_t clamp_end = (clamp_size > (uint64_t)UINT32_MAX - clamp_base)
                           ? (uint64_t)UINT32_MAX
                           : (clamp_base + clamp_size);
        if (addr < clamp_base) addr = clamp_base;
        if (end64 > clamp_end) end64 = clamp_end;
        if (end64 <= addr) {
            return false;
        }
    }

    uint32_t s = roar_align_down_u32((uint32_t)addr, ROAR_DCACHE_LINE_SIZE);
    uint32_t e = roar_align_up_u32((uint32_t)end64, ROAR_DCACHE_LINE_SIZE);
    if (e <= s) {
        return false;
    }
    *out_s = s;
    *out_e = e;
    return true;
}

void roar_dcache_set_init(struct roar_dcache_set *set) {
    set->count = 0;
    set->total_bytes = 0;
}

static void roar_dcache_set_recompute_total(struct roar_dcache_set *set) {
    uint64_t total = 0;
    for (uint32_t i = 0; i < set->count; i++) {
        total += (uint64_t)(set->ranges[i].end - set->ranges[i].start);
    }
    set->total_bytes = total;
}

void roar_dcache_set_add(struct roar_dcache_set *set,
                         uint64_t addr, uint64_t size,
                         uint64_t clamp_base, uint64_t clamp_size,
                         roar_dcache_flush_cb_t overflow_flush, void *user) {
    if (!set) {
        return;
    }
    uint32_t s = 0, e = 0;
    if (!roar_clamp_and_align(addr, size, clamp_base, clamp_size, &s, &e)) {
        return;
    }

    // Find [lo, hi) of existing ranges that overlap or touch [s, e].
    // Ranges are sorted by start and strictly disjoint & non-adjacent (r[i].end < r[i+1].start).
    uint32_t lo = 0;
    while (lo < set->count && set->ranges[lo].end < s) {
        lo++;
    }
    uint32_t hi = lo;
    while (hi < set->count && set->ranges[hi].start <= e) {
        hi++;
    }

    if (lo < hi) {
        if (set->ranges[lo].start < s) s = set->ranges[lo].start;
        if (set->ranges[hi - 1].end > e) e = set->ranges[hi - 1].end;
        set->ranges[lo].start = s;
        set->ranges[lo].end   = e;
        uint32_t removed = (hi - lo) - 1u;
        if (removed > 0) {
            for (uint32_t i = hi; i < set->count; i++) {
                set->ranges[i - removed] = set->ranges[i];
            }
            set->count -= removed;
        }
        roar_dcache_set_recompute_total(set);
        return;
    }

    // Disjoint new range. If full, flush current ranges first rather than bridging unmapped holes.
    if (set->count == ROAR_DCACHE_MAX_MERGED_RANGES) {
        if (overflow_flush) {
            overflow_flush(set, user);
        }
        roar_dcache_set_init(set);
        lo = 0;
    }

    for (uint32_t i = set->count; i > lo; i--) {
        set->ranges[i] = set->ranges[i - 1];
    }
    set->ranges[lo].start = s;
    set->ranges[lo].end   = e;
    set->count++;
    set->total_bytes += (uint64_t)(e - s);
}

void roar_dcache_plan_build(struct roar_dcache_plan *plan,
                            const struct roar_dcache_set *set,
                            uint32_t n_workers) {
    memset(plan, 0, sizeof(*plan));
    if (!set || set->count == 0) {
        return;
    }
    if (n_workers == 0) {
        n_workers = 1;
    }

    uint32_t block_acc = 0;
    for (uint32_t i = 0; i < set->count; i++) {
        const struct roar_dcache_range *r = &set->ranges[i];
        uint32_t len = r->end - r->start;
        uint32_t n_blocks = (len + ROAR_DCACHE_BLOCK_SIZE - 1u) / ROAR_DCACHE_BLOCK_SIZE;
        plan->ranges[i].start       = r->start;
        plan->ranges[i].end         = r->end;
        plan->ranges[i].block_first = block_acc;
        plan->ranges[i].n_blocks    = n_blocks;
        block_acc += n_blocks;
    }

    plan->n_ranges          = set->count;
    plan->total_blocks      = block_acc;
    plan->n_workers         = n_workers;
    plan->blocks_per_worker = (block_acc + n_workers - 1u) / n_workers;
}

void roar_dcache_plan_slice(const struct roar_dcache_plan *plan,
                            uint32_t worker_idx,
                            roar_dcache_slice_cb_t cb, void *user) {
    if (!plan || !cb || plan->total_blocks == 0 || worker_idx >= plan->n_workers) {
        return;
    }

    const uint32_t gb_first = worker_idx * plan->blocks_per_worker;
    if (gb_first >= plan->total_blocks) {
        return;
    }
    uint32_t gb_last = gb_first + plan->blocks_per_worker;
    if (gb_last > plan->total_blocks) {
        gb_last = plan->total_blocks;
    }

    for (uint32_t r = 0; r < plan->n_ranges; r++) {
        const struct roar_dcache_split_range *rg = &plan->ranges[r];
        const uint32_t rb_first = rg->block_first;
        const uint32_t rb_last  = rg->block_first + rg->n_blocks;

        const uint32_t lo = gb_first > rb_first ? gb_first : rb_first;
        const uint32_t hi = gb_last  < rb_last  ? gb_last  : rb_last;
        if (lo >= hi) {
            continue;
        }

        const uint32_t s = rg->start + (lo - rb_first) * ROAR_DCACHE_BLOCK_SIZE;
        uint32_t e = rg->start + (hi - rb_first) * ROAR_DCACHE_BLOCK_SIZE;
        if (e > rg->end) {
            e = rg->end;
        }
        if (e > s) {
            cb(s, e, user);
        }
    }
}

void roar_dcache_weights_init(struct roar_dcache_weight_cache *wc) {
    if (!wc) {
        return;
    }
    memset(wc, 0, sizeof(*wc));
}

void roar_dcache_weights_clear_slot(struct roar_dcache_weight_cache *wc, uint32_t slot) {
    if (!wc || slot >= ROAR_DCACHE_MAX_MMAP_SLOTS) {
        return;
    }
    wc->slot_valid[slot] = 0;
    wc->slot_fd[slot]    = 0;
    wc->slot_base[slot]  = 0;
    wc->slot_size[slot]  = 0;

    const uint8_t key0 = (uint8_t)(slot << 1);
    const uint8_t key1 = (uint8_t)(key0 | 1u);
    uint32_t dst = 0;
    for (uint32_t i = 0; i < wc->count; i++) {
        const uint8_t k = wc->entries[i].key;
        if (k != key0 && k != key1) {
            if (dst != i) {
                wc->entries[dst] = wc->entries[i];
            }
            dst++;
        }
    }
    wc->count = dst;
}

bool roar_dcache_weights_query_and_add(struct roar_dcache_weight_cache *wc,
                                       uint32_t slot, uint32_t fd,
                                       uint64_t addr, uint64_t size,
                                       uint64_t clamp_base, uint64_t clamp_size,
                                       bool tiled,
                                       roar_dcache_slice_cb_t emit_uncovered, void *user) {
    uint32_t s = 0, e = 0;
    if (!roar_clamp_and_align(addr, size, clamp_base, clamp_size, &s, &e)) {
        return true;
    }
    if (!wc || slot >= ROAR_DCACHE_MAX_MMAP_SLOTS || clamp_base > (uint64_t)UINT32_MAX) {
        if (emit_uncovered) {
            emit_uncovered(s, e, user);
        }
        return false;
    }

    const uint32_t base32 = (uint32_t)clamp_base;
    if (!wc->slot_valid[slot] ||
        wc->slot_fd[slot] != fd ||
        wc->slot_base[slot] != base32 ||
        wc->slot_size[slot] != clamp_size) {
        roar_dcache_weights_clear_slot(wc, slot);
        wc->slot_valid[slot] = 1;
        wc->slot_fd[slot]    = fd;
        wc->slot_base[slot]  = base32;
        wc->slot_size[slot]  = clamp_size;
    }

    const uint8_t key = (uint8_t)((slot << 1) | (tiled ? 1u : 0u));

    // Locate contiguous run [k_lo, k_hi) for this (slot, tiled) key.
    uint32_t k_lo = 0;
    while (k_lo < wc->count && wc->entries[k_lo].key < key) {
        k_lo++;
    }
    uint32_t k_hi = k_lo;
    while (k_hi < wc->count && wc->entries[k_hi].key == key) {
        k_hi++;
    }

    // Emit every uncovered sub-range of [s, e) \ tracked[k_lo..k_hi).
    bool had_uncovered = false;
    uint32_t cur = s;
    for (uint32_t i = k_lo; i < k_hi && cur < e; i++) {
        if (wc->entries[i].end <= cur) {
            continue;
        }
        if (wc->entries[i].start > cur) {
            uint32_t gap_end = wc->entries[i].start < e ? wc->entries[i].start : e;
            had_uncovered = true;
            if (emit_uncovered) {
                emit_uncovered(cur, gap_end, user);
            }
        }
        if (wc->entries[i].end > cur) {
            cur = wc->entries[i].end;
        }
    }
    if (cur < e) {
        had_uncovered = true;
        if (emit_uncovered) {
            emit_uncovered(cur, e, user);
        }
    }

    if (!had_uncovered) {
        return true; // Already 100% covered.
    }

    // Merge [s, e) into [k_lo, k_hi), maintaining sorted, disjoint, non-adjacent entries.
    uint32_t m_lo = k_lo;
    while (m_lo < k_hi && wc->entries[m_lo].end < s) {
        m_lo++;
    }
    uint32_t m_hi = m_lo;
    while (m_hi < k_hi && wc->entries[m_hi].start <= e) {
        m_hi++;
    }

    if (m_lo < m_hi) {
        if (wc->entries[m_lo].start < s) s = wc->entries[m_lo].start;
        if (wc->entries[m_hi - 1].end > e) e = wc->entries[m_hi - 1].end;
        wc->entries[m_lo].start = s;
        wc->entries[m_lo].end   = e;
        uint32_t removed = (m_hi - m_lo) - 1u;
        if (removed > 0) {
            for (uint32_t i = m_hi; i < wc->count; i++) {
                wc->entries[i - removed] = wc->entries[i];
            }
            wc->count -= removed;
        }
        return true;
    }

    // Strictly disjoint new entry. If the table is full, do NOT record it so future
    // calls flush conservatively rather than skipping an untracked weight range.
    if (wc->count == ROAR_DCACHE_WEIGHT_MAX_RANGES) {
        return false;
    }

    // m_lo is the sorted insertion index within [k_lo, k_hi].
    for (uint32_t i = wc->count; i > m_lo; i--) {
        wc->entries[i] = wc->entries[i - 1];
    }
    wc->entries[m_lo].start  = s;
    wc->entries[m_lo].end    = e;
    wc->entries[m_lo].key    = key;
    wc->entries[m_lo].pad[0] = 0;
    wc->entries[m_lo].pad[1] = 0;
    wc->entries[m_lo].pad[2] = 0;
    wc->count++;
    return true;
}

#if defined(__hexagon__)

#include "hex-utils.h"
#include "htp-ctx.h"
#include "htp-ops.h"
#include "htp-trace.h"
#include "work-queue.h"

_Static_assert(HTP_MAX_MMAPS <= ROAR_DCACHE_MAX_MMAP_SLOTS,
               "ROAR_DCACHE_MAX_MMAP_SLOTS must cover HTP_MAX_MMAPS");

static void roar_dcache_flush_slice_hw(uint32_t start, uint32_t end, void *user) {
    (void)user;
    if (end > start) {
        hex_l2flush((void *)(uintptr_t)start, (size_t)(end - start));
    }
}

static void roar_dcache_wq_worker(const htp_thread_t *th, unsigned int n, unsigned int i, void *data) {
    (void)n;
    const struct roar_dcache_plan *plan = (const struct roar_dcache_plan *)data;
    htp_trace_event_start(th->trace, HTP_TRACE_EVT_L2FLUSH, i);
    roar_dcache_plan_slice(plan, (uint32_t)i, roar_dcache_flush_slice_hw, NULL);
    htp_trace_event_stop(th->trace, HTP_TRACE_EVT_L2FLUSH, i);
}

static void roar_dcache_flush_set_cb(const struct roar_dcache_set *set, void *user) {
    struct htp_context *ctx = (struct htp_context *)user;
    if (!set || set->count == 0 || set->total_bytes == 0) {
        return;
    }

    if (set->total_bytes >= ROAR_DCACHE_WQ_THRESHOLD && ctx->n_hvx > 1 && ctx->hvx_queue) {
        struct roar_dcache_plan plan;
        roar_dcache_plan_build(&plan, set, ctx->n_hvx);
        work_queue_run(ctx->hvx_queue, roar_dcache_wq_worker, &plan, ctx->n_hvx);
    } else {
        htp_trace_event_start(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);
        for (uint32_t i = 0; i < set->count; i++) {
            const struct roar_dcache_range *r = &set->ranges[i];
            hex_l2flush((void *)(uintptr_t)r->start, (size_t)(r->end - r->start));
        }
        htp_trace_event_stop(&ctx->trace[0], HTP_TRACE_EVT_L2FLUSH, 0);
    }
}

static inline void roar_dcache_add_tensor(struct roar_dcache_set *set,
                                          struct htp_context *ctx,
                                          const struct htp_buf_desc *bufs, uint32_t n_bufs,
                                          const struct htp_tensor *t) {
    if (!t || t->size == 0 || t->bi >= n_bufs) {
        return;
    }
    if (t->flags & HTP_TENSOR_FENCE) {
        // Synchronization fences manage their own cache line in htp-fence.h.
        return;
    }
    const struct htp_buf_desc *b = &bufs[t->bi];
    if (!b->base || b->size == 0 || (b->flags & HTP_BUF_EXTENDED)) {
        return;
    }
    roar_dcache_set_add(set, t->data, t->size, b->base, b->size, roar_dcache_flush_set_cb, ctx);
}

#if !(defined(ROAR_DCACHE_FLUSH_ALL) && ROAR_DCACHE_FLUSH_ALL)
static int roar_dcache_find_mmap_slot(const struct htp_context *ctx, const struct htp_buf_desc *b) {
    for (uint32_t i = 0; i < HTP_MAX_MMAPS; i++) {
        const struct htp_mmap *m = &ctx->mmap[i];
        if (m->size != 0 && m->fd == b->fd && m->base == b->base && m->flags == b->flags) {
            return (int)i;
        }
    }
    return -1;
}

struct roar_dcache_weight_emit_ctx {
    struct roar_dcache_set *set;
    struct htp_context     *ctx;
    uint64_t                clamp_base;
    uint64_t                clamp_size;
};

static void roar_dcache_weight_emit_cb(uint32_t start, uint32_t end, void *user) {
    struct roar_dcache_weight_emit_ctx *ec = (struct roar_dcache_weight_emit_ctx *)user;
    if (end > start) {
        roar_dcache_set_add(ec->set, (uint64_t)start, (uint64_t)(end - start),
                            ec->clamp_base, ec->clamp_size,
                            roar_dcache_flush_set_cb, ec->ctx);
    }
}
#endif

void roar_dcache_flush_batch_start(struct htp_context *ctx,
                                   struct roar_dcache_weight_cache *wcache,
                                   const struct htp_buf_desc *bufs, uint32_t n_bufs,
                                   const struct htp_tensor *tens, uint32_t n_tens) {
    struct roar_dcache_set set;
    roar_dcache_set_init(&set);

#if defined(ROAR_DCACHE_FLUSH_ALL) && ROAR_DCACHE_FLUSH_ALL
    (void)wcache;
    // Baseline mode: flush+invalidate every non-fence, non-extended tensor on every batch.
    for (uint32_t i = 0; i < n_tens; i++) {
        roar_dcache_add_tensor(&set, ctx, bufs, n_bufs, &tens[i]);
    }
#else
    // Fast mode: flush non-weight tensors on every batch, and flush each weight range once
    // before its first DSP use after its backing mmap slot is mapped (re-flushing if the
    // slot is remapped or the tensor transitions from untiled to HTP_TENSOR_TILED).
    for (uint32_t i = 0; i < n_tens; i++) {
        const struct htp_tensor *t = &tens[i];
        if (!t || t->size == 0 || t->bi >= n_bufs || (t->flags & HTP_TENSOR_FENCE)) {
            continue;
        }
        const struct htp_buf_desc *b = &bufs[t->bi];
        if (!b->base || b->size == 0 || (b->flags & HTP_BUF_EXTENDED)) {
            continue;
        }
        if ((t->flags & HTP_TENSOR_WEIGHT) && wcache != NULL) {
            int slot = roar_dcache_find_mmap_slot(ctx, b);
            if (slot >= 0) {
                struct roar_dcache_weight_emit_ctx ec = {
                    .set        = &set,
                    .ctx        = ctx,
                    .clamp_base = b->base,
                    .clamp_size = b->size,
                };
                (void)roar_dcache_weights_query_and_add(
                    wcache, (uint32_t)slot, b->fd,
                    t->data, t->size, b->base, b->size,
                    (t->flags & HTP_TENSOR_TILED) != 0,
                    roar_dcache_weight_emit_cb, &ec);
                continue;
            }
        }
        roar_dcache_set_add(&set, t->data, t->size, b->base, b->size, roar_dcache_flush_set_cb, ctx);
    }
#endif

    roar_dcache_flush_set_cb(&set, ctx);
}

void roar_dcache_flush_batch_end(struct htp_context *ctx,
                                 const struct htp_buf_desc *bufs, uint32_t n_bufs,
                                 const struct htp_tensor *tens, uint32_t n_tens,
                                 const struct htp_op_desc *ops, uint32_t n_ops) {
    struct roar_dcache_set set;
    roar_dcache_set_init(&set);

    // 1. Every op destination tensor unconditionally (except fences / extended buffers),
    //    guaranteeing all DSP-written outputs (including weight-flagged destinations) reach
    //    DDR before host get_tensor or DMA reads.
    for (uint32_t i = 0; i < n_ops; i++) {
        for (uint32_t k = 0; k < HTP_OP_MAX_OUTPUTS; k++) {
            uint16_t di = ops[i].dst[k];
            if (di != 0xffffu && di < n_tens) {
                roar_dcache_add_tensor(&set, ctx, bufs, n_bufs, &tens[di]);
            }
        }
    }

    // 2. Every non-weight, non-fence tensor in the batch (covers compute inputs read via
    //    CPU memcpy in htp-tensor.c, aliased views, and prevents stale compute lines across batches).
    for (uint32_t i = 0; i < n_tens; i++) {
        if (!(tens[i].flags & HTP_TENSOR_WEIGHT)) {
            roar_dcache_add_tensor(&set, ctx, bufs, n_bufs, &tens[i]);
        }
    }

    // 3. Persistent DDR scratchpad (512 KiB) used by ops for CPU/HVX + DMA scratch.
    if (ctx->ddr_spad_base && ctx->ddr_spad_size > 0) {
        roar_dcache_set_add(&set, (uint64_t)(uintptr_t)ctx->ddr_spad_base,
                            (uint64_t)ctx->ddr_spad_size,
                            (uint64_t)(uintptr_t)ctx->ddr_spad_base,
                            (uint64_t)ctx->ddr_spad_size,
                            roar_dcache_flush_set_cb, ctx);
    }

    roar_dcache_flush_set_cb(&set, ctx);
}

#endif /* __hexagon__ */
