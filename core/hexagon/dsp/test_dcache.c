// SPDX-License-Identifier: MIT
// PC unit tests for core/hexagon/htp/roar-dcache.{h,c}.
// Compares range merging, overflow flushing, clamping, and multi-worker block splitting
// against an exact byte/line bitmap over many randomized tensor layouts.
#include "roar-dcache.h"

#undef NDEBUG
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ARENA_BASE  0x10000000u
#define ARENA_BYTES (512u * 1024u)
#define ARENA_LINES (ARENA_BYTES / ROAR_DCACHE_LINE_SIZE)

static uint64_t g_rng = 0x517cc1b727220a95ull;
static uint32_t next_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 0x2545f4914f6cdd1dull) >> 32);
}

struct bitmap_ctx {
    uint8_t flushed_lines[ARENA_LINES]; // count of times each 64B line was flushed
    uint32_t overflow_calls;
    uint32_t n_workers;
};

static void record_slice(uint32_t start, uint32_t end, void *user) {
    struct bitmap_ctx *bm = (struct bitmap_ctx *)user;
    assert((start & (ROAR_DCACHE_LINE_SIZE - 1u)) == 0);
    assert((end   & (ROAR_DCACHE_LINE_SIZE - 1u)) == 0);
    assert(start < end);
    assert(start >= ARENA_BASE && end <= ARENA_BASE + ARENA_BYTES);
    for (uint32_t a = start; a < end; a += ROAR_DCACHE_LINE_SIZE) {
        uint32_t idx = (a - ARENA_BASE) / ROAR_DCACHE_LINE_SIZE;
        bm->flushed_lines[idx]++;
    }
}

static void flush_set_to_bitmap(const struct roar_dcache_set *set, void *user) {
    struct bitmap_ctx *bm = (struct bitmap_ctx *)user;
    bm->overflow_calls++;
    // Verify set invariant: sorted, strictly disjoint, non-adjacent, 64B-aligned.
    uint64_t sum = 0;
    for (uint32_t i = 0; i < set->count; i++) {
        uint32_t s = set->ranges[i].start;
        uint32_t e = set->ranges[i].end;
        assert(s < e);
        assert((s & (ROAR_DCACHE_LINE_SIZE - 1u)) == 0);
        assert((e & (ROAR_DCACHE_LINE_SIZE - 1u)) == 0);
        if (i > 0) {
            assert(set->ranges[i - 1].end < s); // strictly non-adjacent!
        }
        sum += (uint64_t)(e - s);
    }
    assert(sum == set->total_bytes);

    // Split across n_workers and verify every line in this set is visited EXACTLY ONCE.
    uint8_t set_seen[ARENA_LINES];
    memset(set_seen, 0, sizeof(set_seen));

    struct bitmap_ctx local;
    memset(&local, 0, sizeof(local));
    struct roar_dcache_plan plan;
    roar_dcache_plan_build(&plan, set, bm->n_workers);
    for (uint32_t w = 0; w < bm->n_workers; w++) {
        roar_dcache_plan_slice(&plan, w, record_slice, &local);
    }

    for (uint32_t i = 0; i < set->count; i++) {
        for (uint32_t a = set->ranges[i].start; a < set->ranges[i].end; a += ROAR_DCACHE_LINE_SIZE) {
            uint32_t idx = (a - ARENA_BASE) / ROAR_DCACHE_LINE_SIZE;
            set_seen[idx] = 1;
        }
    }
    for (uint32_t idx = 0; idx < ARENA_LINES; idx++) {
        assert(local.flushed_lines[idx] == set_seen[idx]);
        if (local.flushed_lines[idx]) {
            bm->flushed_lines[idx] = 1;
        }
    }
}

static void mark_expected(uint8_t expected[ARENA_LINES], uint32_t addr, uint32_t size,
                          uint32_t clamp_base, uint32_t clamp_size) {
    if (size == 0 || addr == 0) return;
    uint32_t s = addr;
    uint32_t e = addr + size;
    if (clamp_size > 0) {
        uint32_t ce = clamp_base + clamp_size;
        if (s < clamp_base) s = clamp_base;
        if (e > ce) e = ce;
        if (e <= s) return;
    }
    s = s & ~(ROAR_DCACHE_LINE_SIZE - 1u);
    e = (e + ROAR_DCACHE_LINE_SIZE - 1u) & ~(ROAR_DCACHE_LINE_SIZE - 1u);
    for (uint32_t a = s; a < e; a += ROAR_DCACHE_LINE_SIZE) {
        expected[(a - ARENA_BASE) / ROAR_DCACHE_LINE_SIZE] = 1;
    }
}

static void test_random_trials(void) {
    const uint32_t worker_counts[] = { 1, 2, 3, 4, 6, 8 };

    for (uint32_t trial = 0; trial < 300; trial++) {
        struct roar_dcache_set set;
        roar_dcache_set_init(&set);

        struct bitmap_ctx bm;
        memset(&bm, 0, sizeof(bm));
        bm.n_workers = worker_counts[trial % (sizeof(worker_counts) / sizeof(worker_counts[0]))];

        uint8_t expected[ARENA_LINES];
        memset(expected, 0, sizeof(expected));

        // Vary density: sparse (<64 disjoint), dense (heavy compute-buffer reuse), and overflow (>100 disjoint).
        uint32_t mode = trial % 3;
        uint32_t n_tensors = (mode == 0) ? 20u : (mode == 1) ? 150u : 220u;

        for (uint32_t t = 0; t < n_tensors; t++) {
            uint32_t off, sz;
            if (mode == 2) {
                // Force >64 disjoint non-adjacent ranges to exercise overflow flush callback.
                off = (t * 256u) % (ARENA_BYTES - 128u);
                sz  = 1u + (next_u32() % 64u);
            } else if (mode == 1) {
                // Heavy overlap inside a reused 32 KiB compute sub-region.
                off = next_u32() % (32u * 1024u);
                sz  = 1u + (next_u32() % 8192u);
            } else {
                off = next_u32() % (ARENA_BYTES - 1u);
                sz  = 1u + (next_u32() % 16384u);
                if (off + sz > ARENA_BYTES) sz = ARENA_BYTES - off;
            }
            uint32_t addr = ARENA_BASE + off;
            roar_dcache_set_add(&set, addr, sz, ARENA_BASE, ARENA_BYTES, flush_set_to_bitmap, &bm);
            mark_expected(expected, addr, sz, ARENA_BASE, ARENA_BYTES);
        }

        // Flush remaining ranges.
        flush_set_to_bitmap(&set, &bm);

        if (mode == 2) {
            assert(bm.overflow_calls >= 2); // overflow callback must have fired!
        }

        // Exact line-by-line equality against the reference bitmap:
        // every touched line flushed, ZERO untouched lines (no unmapped holes touched!).
        for (uint32_t idx = 0; idx < ARENA_LINES; idx++) {
            if (bm.flushed_lines[idx] != expected[idx]) {
                fprintf(stderr, "FAIL trial=%u line=%u got=%u expected=%u\n",
                        trial, idx, bm.flushed_lines[idx], expected[idx]);
                exit(1);
            }
        }
    }
    printf("PASS roar-dcache random bitmap trials (300 trials x 1..8 workers, overlap + overflow)\n");
}

static void test_edge_cases(void) {
    struct roar_dcache_set set;
    roar_dcache_set_init(&set);

    // Adjacent 64B ranges must merge into 1 range.
    roar_dcache_set_add(&set, ARENA_BASE + 0, 64, ARENA_BASE, ARENA_BYTES, NULL, NULL);
    roar_dcache_set_add(&set, ARENA_BASE + 128, 64, ARENA_BASE, ARENA_BYTES, NULL, NULL);
    assert(set.count == 2);
    // Bridge the exact middle 64B gap -> collapses all 3 into 1!
    roar_dcache_set_add(&set, ARENA_BASE + 64, 64, ARENA_BASE, ARENA_BYTES, NULL, NULL);
    assert(set.count == 1);
    assert(set.ranges[0].start == ARENA_BASE && set.ranges[0].end == ARENA_BASE + 192);
    assert(set.total_bytes == 192);

    // Unaligned 1-byte tensor straddling a 64B line boundary flushes both lines.
    roar_dcache_set_init(&set);
    roar_dcache_set_add(&set, ARENA_BASE + 63, 2, ARENA_BASE, ARENA_BYTES, NULL, NULL);
    assert(set.count == 1);
    assert(set.ranges[0].start == ARENA_BASE && set.ranges[0].end == ARENA_BASE + 128);

    // Clamping prevents out-of-buffer flush, and >32-bit addresses / zero size are ignored.
    roar_dcache_set_init(&set);
    roar_dcache_set_add(&set, ARENA_BASE + ARENA_BYTES - 32, 4096, ARENA_BASE, ARENA_BYTES, NULL, NULL);
    assert(set.count == 1);
    assert(set.ranges[0].start == ARENA_BASE + ARENA_BYTES - 64);
    assert(set.ranges[0].end   == ARENA_BASE + ARENA_BYTES);

    roar_dcache_set_add(&set, 0, 128, ARENA_BASE, ARENA_BYTES, NULL, NULL);
    roar_dcache_set_add(&set, ARENA_BASE, 0, ARENA_BASE, ARENA_BYTES, NULL, NULL);
    roar_dcache_set_add(&set, 0x100000000ull, 4096, 0, 0, NULL, NULL);
    assert(set.count == 1);

    printf("PASS roar-dcache edge cases (adjacent merge, bridge, straddle, clamp, >32-bit)\n");
}

struct weight_emit_log {
    struct roar_dcache_range slices[64];
    uint32_t                 count;
    uint64_t                 total_bytes;
};

static void log_weight_slice(uint32_t start, uint32_t end, void *user) {
    struct weight_emit_log *lg = (struct weight_emit_log *)user;
    assert(start < end);
    assert((start & (ROAR_DCACHE_LINE_SIZE - 1u)) == 0);
    assert((end   & (ROAR_DCACHE_LINE_SIZE - 1u)) == 0);
    if (lg->count < 64) {
        lg->slices[lg->count].start = start;
        lg->slices[lg->count].end   = end;
    }
    lg->count++;
    lg->total_bytes += (uint64_t)(end - start);
}

static void assert_wcache_invariants(const struct roar_dcache_weight_cache *wc) {
    assert(wc->count <= ROAR_DCACHE_WEIGHT_MAX_RANGES);
    for (uint32_t i = 0; i < wc->count; i++) {
        assert(wc->entries[i].start < wc->entries[i].end);
        assert((wc->entries[i].start & (ROAR_DCACHE_LINE_SIZE - 1u)) == 0);
        assert((wc->entries[i].end   & (ROAR_DCACHE_LINE_SIZE - 1u)) == 0);
        if (i > 0) {
            assert(wc->entries[i - 1].key <= wc->entries[i].key);
            if (wc->entries[i - 1].key == wc->entries[i].key) {
                // Strictly disjoint and non-adjacent for same (slot, tiled).
                assert(wc->entries[i - 1].end < wc->entries[i].start);
            }
        }
    }
}

static void test_weight_tracker_edge_cases(void) {
    struct roar_dcache_weight_cache wc;
    roar_dcache_weights_init(&wc);
    struct weight_emit_log lg;

    // 1. First use of weight [0x1000, 0x2000) in slot 0 must flush; repeat use must skip.
    memset(&lg, 0, sizeof(lg));
    assert(roar_dcache_weights_query_and_add(
        &wc, 0, 10, ARENA_BASE + 0x1000, 0x1000, ARENA_BASE, ARENA_BYTES, false, log_weight_slice, &lg));
    assert(lg.count == 1 && lg.slices[0].start == ARENA_BASE + 0x1000 && lg.slices[0].end == ARENA_BASE + 0x2000);
    assert_wcache_invariants(&wc);

    memset(&lg, 0, sizeof(lg));
    assert(roar_dcache_weights_query_and_add(
        &wc, 0, 10, ARENA_BASE + 0x1000, 0x1000, ARENA_BASE, ARENA_BYTES, false, log_weight_slice, &lg));
    assert(lg.count == 0 && lg.total_bytes == 0); // skipped!

    // Sub-view inside already-flushed range must also skip.
    memset(&lg, 0, sizeof(lg));
    assert(roar_dcache_weights_query_and_add(
        &wc, 0, 10, ARENA_BASE + 0x1200, 0x400, ARENA_BASE, ARENA_BYTES, false, log_weight_slice, &lg));
    assert(lg.count == 0);

    // 2. Superset [0x0800, 0x2800) must flush ONLY uncovered prefix and suffix, then merge to 1 entry.
    memset(&lg, 0, sizeof(lg));
    assert(roar_dcache_weights_query_and_add(
        &wc, 0, 10, ARENA_BASE + 0x0800, 0x2000, ARENA_BASE, ARENA_BYTES, false, log_weight_slice, &lg));
    assert(lg.count == 2);
    assert(lg.slices[0].start == ARENA_BASE + 0x0800 && lg.slices[0].end == ARENA_BASE + 0x1000);
    assert(lg.slices[1].start == ARENA_BASE + 0x2000 && lg.slices[1].end == ARENA_BASE + 0x2800);
    assert(wc.count == 1 && wc.entries[0].start == ARENA_BASE + 0x0800 && wc.entries[0].end == ARENA_BASE + 0x2800);
    assert_wcache_invariants(&wc);

    // 3. Untiled -> HTP_TENSOR_TILED transition at the exact same VA MUST flush once, then skip!
    memset(&lg, 0, sizeof(lg));
    assert(roar_dcache_weights_query_and_add(
        &wc, 0, 10, ARENA_BASE + 0x0800, 0x2000, ARENA_BASE, ARENA_BYTES, true, log_weight_slice, &lg));
    assert(lg.count == 1 && lg.total_bytes == 0x2000);
    assert_wcache_invariants(&wc);

    memset(&lg, 0, sizeof(lg));
    assert(roar_dcache_weights_query_and_add(
        &wc, 0, 10, ARENA_BASE + 0x0800, 0x2000, ARENA_BASE, ARENA_BYTES, true, log_weight_slice, &lg));
    assert(lg.count == 0);

    // 4. Add a second slot (slot 3) and verify clear_slot(0) ONLY clears slot 0.
    memset(&lg, 0, sizeof(lg));
    assert(roar_dcache_weights_query_and_add(
        &wc, 3, 20, ARENA_BASE + 0x4000, 0x1000, ARENA_BASE, ARENA_BYTES, false, log_weight_slice, &lg));
    assert(lg.count == 1);

    roar_dcache_weights_clear_slot(&wc, 0);
    assert_wcache_invariants(&wc);

    // Slot 3 still skips!
    memset(&lg, 0, sizeof(lg));
    assert(roar_dcache_weights_query_and_add(
        &wc, 3, 20, ARENA_BASE + 0x4000, 0x1000, ARENA_BASE, ARENA_BYTES, false, log_weight_slice, &lg));
    assert(lg.count == 0);

    // Slot 0 must re-flush both untiled and tiled!
    memset(&lg, 0, sizeof(lg));
    assert(roar_dcache_weights_query_and_add(
        &wc, 0, 10, ARENA_BASE + 0x0800, 0x2000, ARENA_BASE, ARENA_BYTES, false, log_weight_slice, &lg));
    assert(lg.count == 1 && lg.total_bytes == 0x2000);

    // 5. Auto-invalidation if fd changes on the same slot without explicit clear_slot.
    memset(&lg, 0, sizeof(lg));
    assert(roar_dcache_weights_query_and_add(
        &wc, 0, 99, ARENA_BASE + 0x0800, 0x2000, ARENA_BASE, ARENA_BYTES, false, log_weight_slice, &lg));
    assert(lg.count == 1 && lg.total_bytes == 0x2000);

    // 6. Full table (> ROAR_DCACHE_WEIGHT_MAX_RANGES disjoint ranges) must NEVER skip!
    roar_dcache_weights_init(&wc);
    for (uint32_t i = 0; i < ROAR_DCACHE_WEIGHT_MAX_RANGES; i++) {
        memset(&lg, 0, sizeof(lg));
        bool ok = roar_dcache_weights_query_and_add(
            &wc, 0, 10, ARENA_BASE + i * 256u, 64u, ARENA_BASE, ARENA_BYTES, false, log_weight_slice, &lg);
        assert(ok && lg.count == 1 && lg.total_bytes == 64u);
    }
    assert(wc.count == ROAR_DCACHE_WEIGHT_MAX_RANGES);
    assert_wcache_invariants(&wc);

    // Extra disjoint range when full: must flush EVERY time (never skip!) and return false.
    uint32_t extra_addr = ARENA_BASE + ROAR_DCACHE_WEIGHT_MAX_RANGES * 256u;
    for (int rep = 0; rep < 3; rep++) {
        memset(&lg, 0, sizeof(lg));
        bool ok = roar_dcache_weights_query_and_add(
            &wc, 0, 10, extra_addr, 64u, ARENA_BASE, ARENA_BYTES, false, log_weight_slice, &lg);
        assert(!ok);
        assert(lg.count == 1 && lg.slices[0].start == extra_addr && lg.slices[0].end == extra_addr + 64u);
    }

    // Even when full, a range that touches/bridges existing entries MUST still merge and reduce count!
    memset(&lg, 0, sizeof(lg));
    bool merged = roar_dcache_weights_query_and_add(
        &wc, 0, 10, ARENA_BASE + 64u, 192u, ARENA_BASE, ARENA_BYTES, false, log_weight_slice, &lg);
    assert(merged);
    assert(lg.count == 1 && lg.slices[0].start == ARENA_BASE + 64u && lg.slices[0].end == ARENA_BASE + 256u);
    assert(wc.count == ROAR_DCACHE_WEIGHT_MAX_RANGES - 1u);
    assert_wcache_invariants(&wc);

    printf("PASS roar-dcache weight tracker edge cases (skip, partial, tiled, clear, remap, full-never-skip)\n");
}

struct weight_bm_step {
    uint8_t flushed_this_call[ARENA_LINES];
};

static void record_weight_bm(uint32_t start, uint32_t end, void *user) {
    struct weight_bm_step *st = (struct weight_bm_step *)user;
    assert((start & (ROAR_DCACHE_LINE_SIZE - 1u)) == 0);
    assert((end   & (ROAR_DCACHE_LINE_SIZE - 1u)) == 0);
    assert(start < end && start >= ARENA_BASE && end <= ARENA_BASE + ARENA_BYTES);
    for (uint32_t a = start; a < end; a += ROAR_DCACHE_LINE_SIZE) {
        uint32_t idx = (a - ARENA_BASE) / ROAR_DCACHE_LINE_SIZE;
        assert(st->flushed_this_call[idx] == 0); // never emit the same line twice in one call!
        st->flushed_this_call[idx] = 1;
    }
}

static void test_weight_tracker_random(void) {
    // Ground-truth simulation over 4 mmap slots x 2 tiled states.
    // Every line in a queried weight range that has NOT been flushed since the slot was
    // last mapped (for that tiled state) MUST be emitted by roar_dcache_weights_query_and_add!
    enum { N_SLOTS = 4, N_LINES_SMALL = 1024 }; // 64 KiB arena per slot
    const uint32_t slot_bytes = N_LINES_SMALL * ROAR_DCACHE_LINE_SIZE;

    struct roar_dcache_weight_cache wc;
    roar_dcache_weights_init(&wc);

    uint8_t clean_bm[N_SLOTS][2][N_LINES_SMALL];
    uint32_t slot_fd[N_SLOTS];
    memset(clean_bm, 0, sizeof(clean_bm));
    for (uint32_t s = 0; s < N_SLOTS; s++) slot_fd[s] = 100u + s;

    uint64_t total_queried_lines = 0;
    uint64_t total_flushed_lines = 0;
    uint64_t total_skipped_lines = 0;

    for (uint32_t step = 0; step < 1500; step++) {
        uint32_t slot = next_u32() % N_SLOTS;

        // Periodically unmap/remap a slot.
        if ((step % 150u) == 75u) {
            roar_dcache_weights_clear_slot(&wc, slot);
            slot_fd[slot] += 10u;
            memset(clean_bm[slot], 0, sizeof(clean_bm[slot]));
            assert_wcache_invariants(&wc);
            continue;
        }

        bool tiled = (next_u32() & 3u) == 0u;
        uint32_t off = next_u32() % (slot_bytes - 1u);
        uint32_t sz  = 1u + (next_u32() % 8192u);
        if (off + sz > slot_bytes) sz = slot_bytes - off;

        struct weight_bm_step st;
        memset(&st, 0, sizeof(st));
        uint32_t addr = ARENA_BASE + off;
        bool recorded = roar_dcache_weights_query_and_add(
            &wc, slot, slot_fd[slot], addr, sz, ARENA_BASE, slot_bytes, tiled, record_weight_bm, &st);
        assert_wcache_invariants(&wc);

        uint32_t s_line = off / ROAR_DCACHE_LINE_SIZE;
        uint32_t e_line = (off + sz + ROAR_DCACHE_LINE_SIZE - 1u) / ROAR_DCACHE_LINE_SIZE;
        for (uint32_t l = 0; l < N_LINES_SMALL; l++) {
            if (l >= s_line && l < e_line) {
                total_queried_lines++;
                if (!clean_bm[slot][tiled ? 1 : 0][l]) {
                    // MUST be flushed — never skip an unflushed line!
                    assert(st.flushed_this_call[l] == 1);
                    total_flushed_lines++;
                    if (recorded) {
                        clean_bm[slot][tiled ? 1 : 0][l] = 1;
                    }
                } else {
                    // Already clean: must NOT be flushed again!
                    assert(st.flushed_this_call[l] == 0);
                    total_skipped_lines++;
                }
            } else {
                // Outside queried range: must NEVER be emitted!
                assert(st.flushed_this_call[l] == 0);
            }
        }
    }

    assert(total_skipped_lines > total_flushed_lines); // sanity check: caching actually skipped repeat flushes!
    printf("PASS roar-dcache weight tracker random stress (1500 ops: %llu queried, %llu flushed, %llu skipped)\n",
           (unsigned long long)total_queried_lines,
           (unsigned long long)total_flushed_lines,
           (unsigned long long)total_skipped_lines);
}

int main(void) {
    test_edge_cases();
    test_random_trials();
    test_weight_tracker_edge_cases();
    test_weight_tracker_random();
    printf("ALL DCACHE TESTS PASSED\n");
    return 0;
}
