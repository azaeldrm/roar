/* SPDX-License-Identifier: MIT
 * Host unit test suite verifying Hexagon DSP resource lease acquisition,
 * partial-grant rejection, rollback of power/VTCM/HMX resources, and
 * clean shutdown in roar_workers.inc (compiled with ROAR_DSP_WORKERS_HOST_TEST).
 *
 * Build & run (v73 and v75+ power paths):
 *   cc -O2 -pthread -Wall -Wextra -Wno-unused-function -Wno-psabi -Werror \
 *      -DROAR_DSP_WORKERS_HOST_TEST=1 \
 *      -Iengine/dsp/roar_dsp -idirafter engine/dsp/roar_dsp/include \
 *      engine/dsp/roar_dsp/verify/test_workers_lease.c -o /tmp/test_workers_lease_v73 -lm
 *   /tmp/test_workers_lease_v73
 *
 *   cc -O2 -pthread -Wall -Wextra -Wno-unused-function -Wno-psabi -Werror \
 *      -DROAR_DSP_WORKERS_HOST_TEST=1 -D__HVX_ARCH__=75 \
 *      -Iengine/dsp/roar_dsp -idirafter engine/dsp/roar_dsp/include \
 *      engine/dsp/roar_dsp/verify/test_workers_lease.c -o /tmp/test_workers_lease_v75 -lm
 *   /tmp/test_workers_lease_v75
 */
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../roar_internal.h"
#include "../roar_layout.inc"
#include "../roar_math.inc"

/* Minimal stubs for unused forward declarations in roar_internal.h */
static int32_t roar_udma_copy_test(const void *src_ddr, void *dst_ddr, uint32_t n_bytes) {
    if (!src_ddr || !dst_ddr) return -1;
    memcpy(dst_ddr, src_ddr, n_bytes);
    return 0;
}

static void roar_q8_gemm_f32(
    const uint8_t *qs_base, const uint16_t *sc_base,
    uint32_t rows, uint32_t cols, uint32_t row_stride, uint32_t sc_stride,
    const float *x, uint32_t batch, const float *bias, float *y,
    int allow_hmx, int use_udma) {
    (void)qs_base; (void)sc_base; (void)rows; (void)cols; (void)row_stride; (void)sc_stride;
    (void)x; (void)batch; (void)bias; (void)y; (void)allow_hmx; (void)use_udma;
}

#include "../roar_workers.inc"

/* ============================================================================
 * Mock HAP / Compute Resource / QuRT state
 * ============================================================================ */

typedef struct {
    /* Injection knobs */
    int      query_vtcm_rc;
    unsigned total_vtcm;
    unsigned avail_vtcm;

    int fail_dcvs_up;
    int fail_hvx_up;
    int fail_hmx_v2_up;
    int fail_hmx_up;

    int fail_attr_init;
    int fail_set_vtcm_param;
    int fail_set_hmx_param;

    unsigned acquire_ret;       /* 0 simulates contention/failure */
    int      fail_get_vtcm_ptr;
    int      null_vtcm_ptr;
    unsigned grant_vtcm_bytes;

    int hmx_lock_rc;            /* 0 = success */

    /* Recorded calls & active resource counters */
    int apptype_calls;
    int dcvs_up_calls;
    int dcvs_down_calls;
    int hvx_up_calls;
    int hvx_down_calls;
    int hmx_v2_up_calls;
    int hmx_v2_down_calls;
    int hmx_up_calls;
    int hmx_down_calls;

    int attr_init_calls;
    int set_vtcm_param_calls;
    int set_hmx_param_calls;
    int acquire_calls;
    int release_calls;
    unsigned last_released_rctx;
    int hmx_lock_calls;
    int hmx_unlock_calls;

    int hvx_lock_calls;
    int hvx_unlock_calls;
    int thread_create_calls;
    int thread_join_calls;

    int last_hmx_param_val;
    unsigned last_req_vtcm;
    unsigned last_min_vtcm;
    int last_attr_had_hmx;
} MockState;

static MockState g_mock;
static uint8_t g_mock_vtcm[VTCM_TOTAL_BYTES] ROAR_ALIGN128;
static uint64_t g_mock_tick = 1000u;

static void mock_reset(void) {
    memset(&g_mock, 0, sizeof(g_mock));
    memset(&g_ctx, 0, sizeof(g_ctx));
    memset(&g_pool, 0, sizeof(g_pool));
    memset(g_worker_started, 0, sizeof(g_worker_started));
    memset(g_worker_tids, 0, sizeof(g_worker_tids));
    memset(g_mock_vtcm, 0, sizeof(g_mock_vtcm));

    g_mock.query_vtcm_rc    = 0;
    g_mock.total_vtcm       = VTCM_TOTAL_BYTES;
    g_mock.avail_vtcm       = VTCM_TOTAL_BYTES;
    g_mock.acquire_ret      = 0x4242u;
    g_mock.grant_vtcm_bytes = VTCM_TOTAL_BYTES;
    g_mock.hmx_lock_rc      = 0;
}

static int mock_net_dcvs(void)   { return g_mock.dcvs_up_calls - g_mock.dcvs_down_calls; }
static int mock_net_hvx(void)    { return g_mock.hvx_up_calls - g_mock.hvx_down_calls; }
static int mock_net_hmx(void)    { return (g_mock.hmx_up_calls - g_mock.hmx_down_calls) +
                                          (g_mock.hmx_v2_up_calls - g_mock.hmx_v2_down_calls); }
static int mock_any_power(void)  { return g_mock.apptype_calls + g_mock.dcvs_up_calls +
                                          g_mock.hvx_up_calls + g_mock.hmx_up_calls +
                                          g_mock.hmx_v2_up_calls; }
static int mock_net_leases(void) { return (g_mock.acquire_calls > 0 && g_mock.acquire_ret != 0u ? 1 : 0) -
                                          g_mock.release_calls; }

static int g_ctx_is_all_zero(void) {
    const uint8_t *p = (const uint8_t *)&g_ctx;
    for (size_t i = 0; i < sizeof(g_ctx); i++) {
        if (p[i] != 0u) return 0;
    }
    return 1;
}

/* Mocked external firmware symbols */
uint64_t HAP_perf_get_qtimer_count(void) { return g_mock_tick++; }
uint64_t HAP_perf_qtimer_count_to_us(uint64_t count) { return count; }

int HAP_power_set(void *context, HAP_power_request_t *req) {
    (void)context;
    if (!req) return -1;
    switch (req->type) {
    case HAP_power_set_apptype:
        g_mock.apptype_calls++;
        return 0;
    case HAP_power_set_DCVS_v3:
        if (req->dcvs_v3.set_dcvs_enable && req->dcvs_v3.dcvs_enable == 0u) {
            if (g_mock.fail_dcvs_up) return -1;
            g_mock.dcvs_up_calls++;
        } else {
            g_mock.dcvs_down_calls++;
        }
        return 0;
    case HAP_power_set_HVX:
        if (req->hvx.power_up) {
            if (g_mock.fail_hvx_up) return -1;
            g_mock.hvx_up_calls++;
        } else {
            g_mock.hvx_down_calls++;
        }
        return 0;
    case HAP_power_set_HMX:
        if (req->hmx.power_up) {
            if (g_mock.fail_hmx_up) return -1;
            g_mock.hmx_up_calls++;
        } else {
            g_mock.hmx_down_calls++;
        }
        return 0;
    case HAP_power_set_HMX_v2:
        if (req->hmx_v2.set_power && req->hmx_v2.power_up) {
            if (g_mock.fail_hmx_v2_up) return -1;
            g_mock.hmx_v2_up_calls++;
        } else {
            g_mock.hmx_v2_down_calls++;
        }
        return 0;
    default:
        return -1;
    }
}

int compute_resource_query_VTCM(
    unsigned idx,
    unsigned *total,
    compute_res_vtcm_page_t *max_page,
    unsigned *avail,
    compute_res_vtcm_page_t *avail_page) {
    (void)idx; (void)max_page; (void)avail_page;
    if (g_mock.query_vtcm_rc != 0) return g_mock.query_vtcm_rc;
    if (total) *total = g_mock.total_vtcm;
    if (avail) *avail = g_mock.avail_vtcm;
    return 0;
}

int compute_resource_attr_init(compute_res_attr_t *attr) {
    g_mock.attr_init_calls++;
    if (g_mock.fail_attr_init) return -1;
    if (attr) memset(attr, 0, sizeof(*attr));
    g_mock.last_attr_had_hmx = 0;
    return 0;
}

int compute_resource_attr_set_vtcm_param_v2(
    compute_res_attr_t *attr, unsigned req, unsigned min_sz, unsigned single_page) {
    (void)attr; (void)single_page;
    g_mock.set_vtcm_param_calls++;
    g_mock.last_req_vtcm = req;
    g_mock.last_min_vtcm = min_sz;
    return g_mock.fail_set_vtcm_param ? -1 : 0;
}

int compute_resource_attr_set_hmx_param(compute_res_attr_t *attr, int enable) {
    (void)attr;
    g_mock.set_hmx_param_calls++;
    g_mock.last_hmx_param_val = enable;
    if (enable) g_mock.last_attr_had_hmx = 1;
    return g_mock.fail_set_hmx_param ? -1 : 0;
}

unsigned compute_resource_acquire(compute_res_attr_t *attr, unsigned timeout_us) {
    (void)attr; (void)timeout_us;
    g_mock.acquire_calls++;
    return g_mock.acquire_ret;
}

int compute_resource_attr_get_vtcm_ptr_v2(
    compute_res_attr_t *attr, void **ptr, unsigned *sz) {
    (void)attr;
    if (g_mock.fail_get_vtcm_ptr) return -1;
    if (ptr) *ptr = g_mock.null_vtcm_ptr ? NULL : (void *)g_mock_vtcm;
    if (sz)  *sz  = g_mock.grant_vtcm_bytes;
    return 0;
}

int compute_resource_release(unsigned rctx) {
    g_mock.release_calls++;
    g_mock.last_released_rctx = rctx;
    return 0;
}

int compute_resource_hmx_lock(unsigned rctx) {
    (void)rctx;
    g_mock.hmx_lock_calls++;
    return g_mock.hmx_lock_rc;
}

int compute_resource_hmx_unlock(unsigned rctx) {
    (void)rctx;
    g_mock.hmx_unlock_calls++;
    return 0;
}

typedef struct {
    void (*entry)(void *);
    void *arg;
} MockThreadArgs;

static pthread_t g_mock_pthreads[ROAR_MAX_WORKERS + 1u];
static MockThreadArgs g_mock_targs[ROAR_MAX_WORKERS + 1u];

static void *mock_pthread_trampoline(void *p) {
    MockThreadArgs *a = (MockThreadArgs *)p;
    a->entry(a->arg);
    return NULL;
}

int qurt_hvx_lock(int mode) {
    (void)mode;
    __atomic_fetch_add(&g_mock.hvx_lock_calls, 1, __ATOMIC_RELAXED);
    return 0;
}

int qurt_hvx_unlock(void) {
    __atomic_fetch_add(&g_mock.hvx_unlock_calls, 1, __ATOMIC_RELAXED);
    return 0;
}

int qurt_hvx_get_units(void) { return 4; }

int qurt_sysenv_get_max_hw_threads(qurt_sysenv_max_hthreads_t *mh) {
    if (mh) mh->max_hthreads = 4u;
    return 0;
}

int qurt_thread_create(
    qurt_thread_t *tid, const qurt_thread_attr_t *attr, void (*entry)(void *), void *arg) {
    (void)attr;
    int idx = ++g_mock.thread_create_calls;
    if (idx >= (int)(ROAR_MAX_WORKERS + 1u)) return QURT_ENOTHREAD;
    g_mock_targs[idx].entry = entry;
    g_mock_targs[idx].arg   = arg;
    if (pthread_create(&g_mock_pthreads[idx], NULL, mock_pthread_trampoline, &g_mock_targs[idx]) != 0) {
        g_mock.thread_create_calls--;
        return QURT_ENOTHREAD;
    }
    if (tid) *tid = (qurt_thread_t)idx;
    return 0;
}

int qurt_thread_join(qurt_thread_t tid, int *status) {
    g_mock.thread_join_calls++;
    if (tid > 0u && tid < (ROAR_MAX_WORKERS + 1u)) {
        (void)pthread_join(g_mock_pthreads[tid], NULL);
    }
    if (status) *status = 0;
    return 0;
}

_Noreturn void qurt_thread_exit(int status) {
    (void)status;
    pthread_exit(NULL);
}

qurt_thread_t qurt_thread_get_id(void) { return 1u; }
int qurt_thread_get_priority(qurt_thread_t tid) { (void)tid; return 192; }

/* ============================================================================
 * Assertion helper
 * ============================================================================ */

static int g_failures = 0;

#define CHECK(cond, msg)                                                      \
    do {                                                                      \
        if (!(cond)) {                                                        \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __func__, __LINE__, (msg)); \
            g_failures++;                                                     \
        }                                                                     \
    } while (0)

static RoarDspInitIn make_init_in(uint32_t hmx_flags, uint32_t udma_mode) {
    RoarDspInitIn in;
    memset(&in, 0, sizeof(in));
    in.req_vtcm_bytes = VTCM_TOTAL_BYTES;
    in.req_threads    = 4u;
    in.udma_mode      = udma_mode;
    in.hmx_flags      = hmx_flags;
    return in;
}

/* ============================================================================
 * Tests
 * ============================================================================ */

static void test_total_vtcm_too_small(void) {
    mock_reset();
    g_mock.total_vtcm = 4u * 1024u * 1024u;
    g_mock.avail_vtcm = 4u * 1024u * 1024u;
    RoarDspInitIn in = make_init_in(ROAR_INIT_HMX_ENABLE, 0u);
    RoarDspInitOut out;

    int32_t rc = roar_op_init(&in, &out);
    CHECK(rc == -4, "rc == -4");
    CHECK(out.status == -4, "out.status == -4");
    CHECK(out.pwr_mask == 0u, "out.pwr_mask == 0");
    CHECK(out.vtcm_bytes == 0u, "out.vtcm_bytes == 0");
    CHECK(out.hmx_ok == 0u, "out.hmx_ok == 0");
    CHECK(mock_any_power() == 0, "zero power votes");
    CHECK(g_mock.acquire_calls == 0, "zero acquire calls");
    CHECK(g_ctx_is_all_zero(), "g_ctx completely zeroed");
}

static void test_avail_vtcm_busy(void) {
    mock_reset();
    g_mock.total_vtcm = VTCM_TOTAL_BYTES;
    g_mock.avail_vtcm = 2u * 1024u * 1024u;
    RoarDspInitIn in = make_init_in(ROAR_INIT_HMX_ENABLE, 0u);
    RoarDspInitOut out;

    /* Poison g_ctx (uninitialized) to verify stale fields are wiped */
    memset(&g_ctx, 0x5a, sizeof(g_ctx));
    g_ctx.initialized = 0;

    int32_t rc = roar_op_init(&in, &out);
    CHECK(rc == 0, "rc == 0");
    CHECK(out.status == 1, "out.status == 1 (BUSY)");
    CHECK(out.pwr_mask == 0u, "out.pwr_mask == 0");
    CHECK(out.vtcm_bytes == 0u, "out.vtcm_bytes == 0");
    CHECK(out.hmx_ok == 0u, "out.hmx_ok == 0");
    CHECK(mock_any_power() == 0, "zero power votes");
    CHECK(g_mock.acquire_calls == 0, "zero acquire calls");
    CHECK(g_ctx_is_all_zero(), "g_ctx completely zeroed");
}

static void test_hmx_power_vote_fails_no_fallback(void) {
    mock_reset();
    g_mock.fail_hmx_v2_up = 1;
    g_mock.fail_hmx_up    = 1;
    RoarDspInitIn in = make_init_in(ROAR_INIT_HMX_ENABLE, 0u);
    RoarDspInitOut out;

    int32_t rc = roar_op_init(&in, &out);
    CHECK(rc == 0, "rc == 0");
    CHECK(out.status == 1, "out.status == 1 (BUSY)");
    CHECK(out.pwr_mask == 0u, "out.pwr_mask == 0");
    CHECK(out.vtcm_bytes == 0u, "out.vtcm_bytes == 0");
    CHECK(out.hmx_ok == 0u, "out.hmx_ok == 0");
    CHECK(out.hmx_step == 5u, "out.hmx_step == 5");
    CHECK(out.hmx_rc == -1, "out.hmx_rc == -1");
    CHECK(g_mock.dcvs_up_calls == 1 && mock_net_dcvs() == 0, "DCVS voted up and rolled back");
    CHECK(g_mock.hvx_up_calls == 1 && mock_net_hvx() == 0, "HVX voted up and rolled back");
    CHECK(mock_net_hmx() == 0, "HMX net votes == 0");
    CHECK(g_mock.acquire_calls == 0, "NO VTCM-only fallback acquire");
    CHECK(g_ctx_is_all_zero(), "g_ctx completely zeroed");
}

static void test_hvx_power_vote_fails_rolls_back(void) {
    mock_reset();
    g_mock.fail_hvx_up = 1;
    RoarDspInitIn in = make_init_in(ROAR_INIT_HMX_ENABLE, 0u);
    RoarDspInitOut out;

    int32_t rc = roar_op_init(&in, &out);
    CHECK(rc == 0, "rc == 0");
    CHECK(out.status == 1, "out.status == 1 (BUSY)");
    CHECK(out.pwr_mask == 0u, "out.pwr_mask == 0");
    CHECK(out.vtcm_bytes == 0u, "out.vtcm_bytes == 0");
    CHECK(out.hmx_ok == 0u, "out.hmx_ok == 0");
    CHECK(mock_net_dcvs() == 0, "DCVS rolled back");
    CHECK(mock_net_hvx() == 0, "HVX net votes == 0");
    CHECK(mock_net_hmx() == 0, "HMX rolled back (if voted)");
    CHECK(g_mock.acquire_calls == 0, "zero acquire calls");
    CHECK(g_ctx_is_all_zero(), "g_ctx completely zeroed");
}

static void test_hmx_attr_setup_fails_no_fallback(void) {
    mock_reset();
    g_mock.fail_set_hmx_param = 1;
    RoarDspInitIn in = make_init_in(ROAR_INIT_HMX_ENABLE, 0u);
    RoarDspInitOut out;

    int32_t rc = roar_op_init(&in, &out);
    CHECK(rc == -2, "rc == -2");
    CHECK(out.status == -2, "out.status == -2");
    CHECK(out.pwr_mask == 0u, "out.pwr_mask == 0");
    CHECK(out.vtcm_bytes == 0u, "out.vtcm_bytes == 0");
    CHECK(out.hmx_ok == 0u, "out.hmx_ok == 0");
    CHECK(out.hmx_step == 6u, "out.hmx_step == 6");
    CHECK(out.hmx_rc == -1, "out.hmx_rc == -1");
    CHECK(mock_net_dcvs() == 0, "DCVS rolled back");
    CHECK(mock_net_hvx() == 0, "HVX rolled back");
    CHECK(mock_net_hmx() == 0, "HMX rolled back");
    CHECK(g_mock.acquire_calls == 0, "NO VTCM-only fallback acquire");
    CHECK(g_ctx_is_all_zero(), "g_ctx completely zeroed");
}

static void test_acquire_returns_zero_rolls_back(void) {
    mock_reset();
    g_mock.acquire_ret = 0u;
    RoarDspInitIn in = make_init_in(ROAR_INIT_HMX_ENABLE, 0u);
    RoarDspInitOut out;

    int32_t rc = roar_op_init(&in, &out);
    CHECK(rc == 0, "rc == 0");
    CHECK(out.status == 1, "out.status == 1 (BUSY)");
    CHECK(out.pwr_mask == 0u, "out.pwr_mask == 0");
    CHECK(out.vtcm_bytes == 0u, "out.vtcm_bytes == 0");
    CHECK(out.hmx_ok == 0u, "out.hmx_ok == 0");
    CHECK(out.hmx_step == 8u, "out.hmx_step == 8");
    CHECK(out.hmx_rc == -1, "out.hmx_rc == -1");
    CHECK(g_mock.acquire_calls == 1, "exactly 1 acquire attempt (no fallback)");
    CHECK(g_mock.release_calls == 0, "nothing to release when rctx==0");
    CHECK(mock_net_dcvs() == 0, "DCVS rolled back");
    CHECK(mock_net_hvx() == 0, "HVX rolled back");
    CHECK(mock_net_hmx() == 0, "HMX rolled back");
    CHECK(g_ctx_is_all_zero(), "g_ctx completely zeroed");
}

static void test_get_vtcm_ptr_fails_rolls_back(void) {
    mock_reset();
    g_mock.fail_get_vtcm_ptr = 1;
    RoarDspInitIn in = make_init_in(ROAR_INIT_HMX_ENABLE, 0u);
    RoarDspInitOut out;

    int32_t rc = roar_op_init(&in, &out);
    CHECK(rc == -3, "rc == -3");
    CHECK(out.status == -3, "out.status == -3");
    CHECK(out.pwr_mask == 0u, "out.pwr_mask == 0");
    CHECK(out.vtcm_bytes == 0u, "out.vtcm_bytes == 0");
    CHECK(out.hmx_ok == 0u, "out.hmx_ok == 0");
    CHECK(g_mock.release_calls == 1 && g_mock.last_released_rctx == 0x4242u, "rctx released");
    CHECK(mock_net_dcvs() == 0 && mock_net_hvx() == 0 && mock_net_hmx() == 0, "all votes rolled back");
    CHECK(g_ctx_is_all_zero(), "g_ctx completely zeroed");
}

static void test_partial_vtcm_grant_rolls_back(void) {
    mock_reset();
    g_mock.grant_vtcm_bytes = 4u * 1024u * 1024u; /* less than requested 8 MiB */
    RoarDspInitIn in = make_init_in(ROAR_INIT_HMX_ENABLE, 0u);
    RoarDspInitOut out;

    int32_t rc = roar_op_init(&in, &out);
    CHECK(rc == 0, "rc == 0");
    CHECK(out.status == 1, "out.status == 1 (BUSY)");
    CHECK(out.pwr_mask == 0u, "out.pwr_mask == 0");
    CHECK(out.vtcm_bytes == 0u, "out.vtcm_bytes == 0");
    CHECK(out.hmx_ok == 0u, "out.hmx_ok == 0");
    CHECK(g_mock.release_calls == 1 && g_mock.last_released_rctx == 0x4242u, "rctx released");
    CHECK(g_mock.hmx_lock_calls == 0, "hmx_lock not attempted on partial VTCM");
    CHECK(mock_net_dcvs() == 0 && mock_net_hvx() == 0 && mock_net_hmx() == 0, "all votes rolled back");
    CHECK(g_ctx_is_all_zero(), "g_ctx completely zeroed");
}

static void test_hmx_lock_fails_rolls_back(void) {
    mock_reset();
    g_mock.hmx_lock_rc = -17;
    RoarDspInitIn in = make_init_in(ROAR_INIT_HMX_ENABLE, 0u);
    RoarDspInitOut out;

    int32_t rc = roar_op_init(&in, &out);
    CHECK(rc == 0, "rc == 0");
    CHECK(out.status == 1, "out.status == 1 (BUSY)");
    CHECK(out.pwr_mask == 0u, "out.pwr_mask == 0");
    CHECK(out.vtcm_bytes == 0u, "out.vtcm_bytes == 0");
    CHECK(out.hmx_ok == 0u, "out.hmx_ok == 0");
    CHECK(out.hmx_step == 8u, "out.hmx_step == 8");
    CHECK(out.hmx_rc == -17, "out.hmx_rc == -17");
    CHECK(g_mock.acquire_calls == 1, "acquired once");
    CHECK(g_mock.hmx_lock_calls == 1, "hmx_lock called once");
    CHECK(g_mock.hmx_unlock_calls == 0, "hmx_unlock NOT called when lock failed");
    CHECK(g_mock.release_calls == 1 && g_mock.last_released_rctx == 0x4242u, "rctx released");
    CHECK(mock_net_leases() == 0, "zero leaked leases");
    CHECK(mock_net_dcvs() == 0 && mock_net_hvx() == 0 && mock_net_hmx() == 0, "all votes rolled back");
    CHECK(g_ctx.initialized == 0, "g_ctx.initialized == 0");
    CHECK(g_ctx_is_all_zero(), "g_ctx completely zeroed");
}

static void test_clean_success_and_shutdown(void) {
    mock_reset();
    RoarDspInitIn in = make_init_in(ROAR_INIT_HMX_ENABLE, 1u);
    RoarDspInitOut out;

    int32_t rc = roar_op_init(&in, &out);
    CHECK(rc == 0, "rc == 0");
    CHECK(out.status == 0, "out.status == 0");
    CHECK(out.hmx_ok == 1u, "out.hmx_ok == 1");
    CHECK(out.hmx_step == 0u, "out.hmx_step == 0");
    CHECK(out.hmx_rc == 0, "out.hmx_rc == 0");
    CHECK(out.vtcm_bytes == VTCM_TOTAL_BYTES, "out.vtcm_bytes == req_vtcm");
    CHECK(out.n_threads == 4u, "out.n_threads == 4");
    CHECK(out.udma_ok == 1u, "out.udma_ok == 1");
    CHECK(g_ctx.initialized == 1, "g_ctx.initialized == 1");
    CHECK(g_ctx.hmx_locked == 0, "hmx unlocked while idle");
    CHECK(g_ctx.hvx_master_locked == 0, "hvx unlocked while idle");
    CHECK(g_mock.last_req_vtcm == VTCM_TOTAL_BYTES && g_mock.last_min_vtcm == VTCM_TOTAL_BYTES,
          "requested full VTCM (Rule 4)");
    CHECK(g_mock.last_attr_had_hmx == 1, "requested HMX param");
    CHECK(g_mock.acquire_calls == 1, "1 acquire");
    CHECK(g_mock.release_calls == 0, "not yet released");
    CHECK(g_mock.hmx_lock_calls == 1 && g_mock.hmx_unlock_calls == 1, "hmx lock+unlock balanced");
    CHECK(mock_net_dcvs() == 1 && mock_net_hvx() == 1 && mock_net_hmx() == 1, "all 3 votes active");

    roar_op_shutdown();
    CHECK(g_mock.release_calls == 1 && g_mock.last_released_rctx == 0x4242u, "rctx released on shutdown");
    CHECK(mock_net_leases() == 0, "zero leaked leases after shutdown");
    CHECK(mock_net_dcvs() == 0 && mock_net_hvx() == 0 && mock_net_hmx() == 0, "all votes released on shutdown");
    CHECK(g_mock.thread_create_calls == 3 && g_mock.thread_join_calls == 3, "all 3 workers joined");
    CHECK(g_mock.hvx_lock_calls == g_mock.hvx_unlock_calls && g_mock.hvx_lock_calls == 4,
          "hvx lock+unlock balanced across master + 3 workers");
    CHECK(g_ctx_is_all_zero(), "g_ctx completely zeroed after shutdown");
}

static void test_explicit_vtcm_only(void) {
    mock_reset();
    RoarDspInitIn in = make_init_in(0u /* want_hmx = 0 */, 0u);
    RoarDspInitOut out;

    int32_t rc = roar_op_init(&in, &out);
    CHECK(rc == 0, "rc == 0");
    CHECK(out.status == 0, "out.status == 0");
    CHECK(out.hmx_ok == 0u, "out.hmx_ok == 0");
    CHECK(out.hmx_step == 1u, "out.hmx_step == 1 (explicitly disabled)");
    CHECK(out.vtcm_bytes == VTCM_TOTAL_BYTES, "out.vtcm_bytes == req_vtcm");
    CHECK(g_mock.set_hmx_param_calls == 0, "never set hmx param");
    CHECK(g_mock.hmx_up_calls == 0 && g_mock.hmx_v2_up_calls == 0, "never voted HMX power");
    CHECK(g_mock.hmx_lock_calls == 0, "never locked HMX");
    CHECK(mock_net_dcvs() == 1 && mock_net_hvx() == 1 && mock_net_hmx() == 0, "DCVS+HVX active, HMX 0");

    roar_op_shutdown();
    CHECK(g_mock.release_calls == 1, "rctx released");
    CHECK(mock_net_dcvs() == 0 && mock_net_hvx() == 0 && mock_net_hmx() == 0, "all votes released");
    CHECK(g_ctx_is_all_zero(), "g_ctx completely zeroed");
}

int main(void) {
    (void)g_act_sc_ddr;
    test_total_vtcm_too_small();
    test_avail_vtcm_busy();
    test_hmx_power_vote_fails_no_fallback();
    test_hvx_power_vote_fails_rolls_back();
    test_hmx_attr_setup_fails_no_fallback();
    test_acquire_returns_zero_rolls_back();
    test_get_vtcm_ptr_fails_rolls_back();
    test_partial_vtcm_grant_rolls_back();
    test_hmx_lock_fails_rolls_back();
    test_clean_success_and_shutdown();
    test_explicit_vtcm_only();

    if (g_failures != 0) {
        fprintf(stderr, "test_workers_lease FAILED (%d assertion failures)\n", g_failures);
        return 1;
    }
#if defined(__HVX_ARCH__) && (__HVX_ARCH__ >= 75)
    printf("PASS: test_workers_lease (arch=v%d, 11 tests)\n", (int)__HVX_ARCH__);
#else
    printf("PASS: test_workers_lease (arch=v73, 11 tests)\n");
#endif
    return 0;
}
