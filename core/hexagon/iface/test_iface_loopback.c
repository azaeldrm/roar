// SPDX-License-Identifier: MIT
// PC loopback test: runs htp_iface_stub.c -> fake FastRPC transport -> htp_iface_skel.c
// for all 9 methods (open, start, stop, mmap, munmap, profiler, etm, hwinfo, close),
// plus error propagation and malformed scalar/length rejection checks.
#include "htp_iface.h"
#include "htp_iface_wire.h"

#undef NDEBUG
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

extern int htp_iface_skel_handle_invoke(remote_handle64 handle, uint32_t sc, remote_arg *pra);

// ---------------------------------------------------------------------------
// Mock DSP-side implementations (linked with -DHTP_IFACE_IMPL_PREFIX=mock_)
// ---------------------------------------------------------------------------

static struct {
    char      last_uri[256];
    uint64_t  open_handle;
    uint64_t  last_h;
    uint32_t  sess_id;
    uint64_t  dsp_queue_id;
    uint32_t  n_hvx;
    uint32_t  n_hmx;
    uint64_t  vtcm_size;
    uint64_t  max_vmem;
    uint32_t  power_mode;
    int       stop_calls;
    uint32_t  mmap_fd;
    uint64_t  mmap_size;
    uint32_t  munmap_fd;
    uint32_t  prof_mode;
    uint32_t  prof_events[8];
    uint32_t  etm_enable;
    int       close_calls;
    AEEResult inject_err;
} g_mock;

AEEResult mock_htp_iface_open(const char *uri, remote_handle64 *h) {
    if (g_mock.inject_err) return g_mock.inject_err;
    snprintf(g_mock.last_uri, sizeof(g_mock.last_uri), "%s", uri);
    *h = g_mock.open_handle;
    return AEE_SUCCESS;
}

AEEResult mock_htp_iface_close(remote_handle64 h) {
    g_mock.last_h = h;
    g_mock.close_calls++;
    return g_mock.inject_err ? g_mock.inject_err : AEE_SUCCESS;
}

AEEResult mock_htp_iface_start(remote_handle64 h, uint32_t sess_id, uint64_t dsp_queue_id,
                               uint32_t n_hvx, uint32_t n_hmx, uint64_t vtcm_size,
                               uint64_t max_vmem, uint32_t power_mode) {
    g_mock.last_h       = h;
    g_mock.sess_id      = sess_id;
    g_mock.dsp_queue_id = dsp_queue_id;
    g_mock.n_hvx        = n_hvx;
    g_mock.n_hmx        = n_hmx;
    g_mock.vtcm_size    = vtcm_size;
    g_mock.max_vmem     = max_vmem;
    g_mock.power_mode   = power_mode;
    return g_mock.inject_err ? g_mock.inject_err : AEE_SUCCESS;
}

AEEResult mock_htp_iface_stop(remote_handle64 h) {
    g_mock.last_h = h;
    g_mock.stop_calls++;
    return g_mock.inject_err ? g_mock.inject_err : AEE_SUCCESS;
}

AEEResult mock_htp_iface_mmap(remote_handle64 h, uint32_t fd, uint64_t size) {
    g_mock.last_h    = h;
    g_mock.mmap_fd   = fd;
    g_mock.mmap_size = size;
    return g_mock.inject_err ? g_mock.inject_err : AEE_SUCCESS;
}

AEEResult mock_htp_iface_munmap(remote_handle64 h, uint32_t fd) {
    g_mock.last_h    = h;
    g_mock.munmap_fd = fd;
    return g_mock.inject_err ? g_mock.inject_err : AEE_SUCCESS;
}

AEEResult mock_htp_iface_profiler(remote_handle64 h, uint32_t mode, const struct htp_iface_pmu_conf *pmu) {
    g_mock.last_h    = h;
    g_mock.prof_mode = mode;
    memcpy(g_mock.prof_events, pmu->events, sizeof(g_mock.prof_events));
    return g_mock.inject_err ? g_mock.inject_err : AEE_SUCCESS;
}

AEEResult mock_htp_iface_etm(remote_handle64 h, uint32_t enable) {
    g_mock.last_h     = h;
    g_mock.etm_enable = enable;
    return g_mock.inject_err ? g_mock.inject_err : AEE_SUCCESS;
}

AEEResult mock_htp_iface_hwinfo(remote_handle64 h, unsigned int *n_threads, unsigned int *n_hvx,
                                unsigned int *n_hmx, unsigned long long *vtcm_size) {
    g_mock.last_h = h;
    if (g_mock.inject_err) return g_mock.inject_err;
    *n_threads = 6;
    *n_hvx     = 4;
    *n_hmx     = 1;
    *vtcm_size = 8ull * 1024 * 1024;
    return AEE_SUCCESS;
}

// ---------------------------------------------------------------------------
// Fake FastRPC transport matching qualcomm/fastrpc src/mod_table.c framing
// ---------------------------------------------------------------------------

int remote_handle64_open(const char *name, remote_handle64 *ph) {
    remote_arg args[3];
    memset(args, 0, sizeof(args));
    int32_t len = (int32_t)(strlen(name) + 1);
    args[0].buf.pv   = &len;
    args[0].buf.nLen = sizeof(len);
    args[1].buf.pv   = (void *)name;
    args[1].buf.nLen = (size_t)len;
    int err = htp_iface_skel_handle_invoke(0, REMOTE_SCALARS_MAKEX(0, 0, 2, 0, 0, 1), args);
    if (err == AEE_SUCCESS) {
        *ph = args[2].h64;
    }
    return err;
}

int remote_handle64_close(remote_handle64 h) {
    remote_arg args[1];
    memset(args, 0, sizeof(args));
    args[0].h64 = h;
    return htp_iface_skel_handle_invoke(0, REMOTE_SCALARS_MAKEX(0, 1, 0, 0, 1, 0), args);
}

int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg *pra) {
    return htp_iface_skel_handle_invoke(h, dwScalars, pra);
}

int main(void) {
    memset(&g_mock, 0, sizeof(g_mock));
    g_mock.open_handle = 0x1122334455667788ull;

    // 1. open
    remote_handle64 h = 0;
    const char *uri = "file:///libggml-htp-v75.so?htp_iface_skel_handle_invoke&_modver=1.0&_dom=cdsp";
    assert(htp_iface_open(uri, &h) == AEE_SUCCESS);
    assert(h == g_mock.open_handle);
    assert(strcmp(g_mock.last_uri, uri) == 0);

    // 2. hwinfo
    unsigned int nt = 0, nhvx = 0, nhmx = 0;
    unsigned long long vtcm = 0;
    assert(htp_iface_hwinfo(h, &nt, &nhvx, &nhmx, &vtcm) == AEE_SUCCESS);
    assert(g_mock.last_h == h);
    assert(nt == 6 && nhvx == 4 && nhmx == 1 && vtcm == 8ull * 1024 * 1024);

    // 3. start
    assert(htp_iface_start(h, 7u, 0xdeadbeefcafebabeull, 4u, 1u, 8388608ull, 3221225472ull, 7u) == AEE_SUCCESS);
    assert(g_mock.last_h == h);
    assert(g_mock.sess_id == 7u);
    assert(g_mock.dsp_queue_id == 0xdeadbeefcafebabeull);
    assert(g_mock.n_hvx == 4u && g_mock.n_hmx == 1u);
    assert(g_mock.vtcm_size == 8388608ull && g_mock.max_vmem == 3221225472ull);
    assert(g_mock.power_mode == 7u);

    // 4. mmap / munmap
    assert(htp_iface_mmap(h, 42u, 0x123456789abcdef0ull) == AEE_SUCCESS);
    assert(g_mock.mmap_fd == 42u && g_mock.mmap_size == 0x123456789abcdef0ull);
    assert(htp_iface_munmap(h, 42u) == AEE_SUCCESS);
    assert(g_mock.munmap_fd == 42u);

    // 5. profiler
    struct htp_iface_pmu_conf pmu = { .events = { 1, 2, 3, 4, 5, 6, 7, 8 } };
    assert(htp_iface_profiler(h, 3u, &pmu) == AEE_SUCCESS);
    assert(g_mock.prof_mode == 3u);
    for (int i = 0; i < 8; i++) {
        assert(g_mock.prof_events[i] == (uint32_t)(i + 1));
    }

    // 6. etm
    assert(htp_iface_etm(h, 1u) == AEE_SUCCESS);
    assert(g_mock.etm_enable == 1u);
    assert(htp_iface_etm(h, 0u) == AEE_SUCCESS);
    assert(g_mock.etm_enable == 0u);

    // 7. stop
    assert(htp_iface_stop(h) == AEE_SUCCESS);
    assert(g_mock.stop_calls == 1);

    // 8. close
    assert(htp_iface_close(h) == AEE_SUCCESS);
    assert(g_mock.close_calls == 1 && g_mock.last_h == h);

    // 9. Error propagation & NULL checks in stub
    assert(htp_iface_open(NULL, &h) == AEE_EBADPARM);
    assert(htp_iface_open(uri, NULL) == AEE_EBADPARM);
    assert(htp_iface_profiler(h, 1u, NULL) == AEE_EBADPARM);
    assert(htp_iface_hwinfo(h, NULL, &nhvx, &nhmx, &vtcm) == AEE_EBADPARM);

    g_mock.inject_err = AEE_ENOMEMORY;
    assert(htp_iface_start(h, 0, 0, 0, 0, 0, 0, 0) == AEE_ENOMEMORY);
    assert(htp_iface_hwinfo(h, &nt, &nhvx, &nhmx, &vtcm) == AEE_ENOMEMORY);
    g_mock.inject_err = AEE_SUCCESS;

    // 10. Malformed skel invocations: wrong lengths, NULL pra/pv, bad scalar, unterminated URI, attribute bits
    {
        uint8_t buf[64] = {0};
        remote_arg bad[3];
        memset(bad, 0, sizeof(bad));

        // Unknown method ID
        assert(htp_iface_skel_handle_invoke(h, REMOTE_SCALARS_MAKE(15, 0, 0), NULL) == AEE_EUNSUPPORTED);

        // Wrong buffer lengths for every method with buffers
        bad[0].buf.pv = buf;
        bad[0].buf.nLen = sizeof(struct htp_iface_wire_start_in) - 1;
        assert(htp_iface_skel_handle_invoke(h, HTP_IFACE_SC_START, bad) == AEE_EBADPARM);
        bad[0].buf.nLen = sizeof(struct htp_iface_wire_start_in) + 1;
        assert(htp_iface_skel_handle_invoke(h, HTP_IFACE_SC_START, bad) == AEE_EBADPARM);
        assert(htp_iface_skel_handle_invoke(h, HTP_IFACE_SC_START, NULL) == AEE_EBADPARM);

        bad[0].buf.nLen = sizeof(struct htp_iface_wire_mmap_in) - 1;
        assert(htp_iface_skel_handle_invoke(h, HTP_IFACE_SC_MMAP, bad) == AEE_EBADPARM);
        bad[0].buf.nLen = sizeof(struct htp_iface_wire_munmap_in) + 4;
        assert(htp_iface_skel_handle_invoke(h, HTP_IFACE_SC_MUNMAP, bad) == AEE_EBADPARM);
        bad[0].buf.nLen = sizeof(struct htp_iface_wire_profiler_in) - 4;
        assert(htp_iface_skel_handle_invoke(h, HTP_IFACE_SC_PROFILER, bad) == AEE_EBADPARM);
        bad[0].buf.nLen = 0;
        assert(htp_iface_skel_handle_invoke(h, HTP_IFACE_SC_ETM, bad) == AEE_EBADPARM);
        bad[0].buf.nLen = sizeof(struct htp_iface_wire_hwinfo_out) - 1;
        assert(htp_iface_skel_handle_invoke(h, HTP_IFACE_SC_HWINFO, bad) == AEE_EBADPARM);

        // Unterminated URI in open
        int32_t bad_len = 4;
        char nonul[4] = { 'a', 'b', 'c', 'd' };
        bad[0].buf.pv = &bad_len; bad[0].buf.nLen = 4;
        bad[1].buf.pv = nonul;    bad[1].buf.nLen = 4;
        assert(htp_iface_skel_handle_invoke(0, HTP_IFACE_SC_OPEN, bad) == AEE_EBADPARM);

        // Negative URI length in open
        bad_len = -1;
        assert(htp_iface_skel_handle_invoke(0, HTP_IFACE_SC_OPEN, bad) == AEE_EBADPARM);

        // Wrong scalar counts for stop
        assert(htp_iface_skel_handle_invoke(h, REMOTE_SCALARS_MAKE(HTP_IFACE_MID_STOP, 1, 0), bad) == AEE_EBADPARM);

        // Attribute bits (bits 31..29) set in scalar must still succeed
        uint32_t sc_with_attr = REMOTE_SCALARS_MAKEX(3, HTP_IFACE_MID_STOP, 0, 0, 0, 0);
        assert(htp_iface_skel_handle_invoke(h, sc_with_attr, NULL) == AEE_SUCCESS);
        assert(g_mock.stop_calls == 2);
    }

    printf("ALL IFACE LOOPBACK TESTS PASSED (9 methods + negative/length checks)\n");
    return 0;
}
