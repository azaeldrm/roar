// SPDX-License-Identifier: MIT
// Host-side FastRPC stub for htp_iface over remote_handle64_* (replaces qaic stub).
// FastRPC transport API: qualcomm/fastrpc inc/remote.h @ cee3789f (BSD-3-Clause).
#include "htp_iface.h"
#include "htp_iface_wire.h"

#include <string.h>

AEEResult htp_iface_open(const char *uri, remote_handle64 *h) {
    if (!uri || !h) {
        return AEE_EBADPARM;
    }
    return remote_handle64_open(uri, h);
}

AEEResult htp_iface_close(remote_handle64 h) {
    return remote_handle64_close(h);
}

AEEResult htp_iface_start(remote_handle64 h, uint32_t sess_id, uint64_t dsp_queue_id,
                          uint32_t n_hvx, uint32_t n_hmx, uint64_t vtcm_size,
                          uint64_t max_vmem, uint32_t power_mode) {
    struct htp_iface_wire_start_in in;
    memset(&in, 0, sizeof(in));
    in.dsp_queue_id = dsp_queue_id;
    in.vtcm_size    = vtcm_size;
    in.max_vmem     = max_vmem;
    in.sess_id      = sess_id;
    in.n_hvx        = n_hvx;
    in.n_hmx        = n_hmx;
    in.power_mode   = power_mode;

    remote_arg pra[1];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv   = &in;
    pra[0].buf.nLen = sizeof(in);

    return remote_handle64_invoke(h, HTP_IFACE_SC_START, pra);
}

AEEResult htp_iface_stop(remote_handle64 h) {
    return remote_handle64_invoke(h, HTP_IFACE_SC_STOP, NULL);
}

AEEResult htp_iface_mmap(remote_handle64 h, uint32_t fd, uint64_t size) {
    struct htp_iface_wire_mmap_in in;
    memset(&in, 0, sizeof(in));
    in.size = size;
    in.fd   = fd;

    remote_arg pra[1];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv   = &in;
    pra[0].buf.nLen = sizeof(in);

    return remote_handle64_invoke(h, HTP_IFACE_SC_MMAP, pra);
}

AEEResult htp_iface_munmap(remote_handle64 h, uint32_t fd) {
    struct htp_iface_wire_munmap_in in;
    in.fd = fd;

    remote_arg pra[1];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv   = &in;
    pra[0].buf.nLen = sizeof(in);

    return remote_handle64_invoke(h, HTP_IFACE_SC_MUNMAP, pra);
}

AEEResult htp_iface_profiler(remote_handle64 h, uint32_t mode, const struct htp_iface_pmu_conf *pmu) {
    if (!pmu) {
        return AEE_EBADPARM;
    }

    struct htp_iface_wire_profiler_in in;
    memset(&in, 0, sizeof(in));
    in.mode = mode;
    memcpy(in.events, pmu->events, sizeof(in.events));

    remote_arg pra[1];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv   = &in;
    pra[0].buf.nLen = sizeof(in);

    return remote_handle64_invoke(h, HTP_IFACE_SC_PROFILER, pra);
}

AEEResult htp_iface_etm(remote_handle64 h, uint32_t enable) {
    struct htp_iface_wire_etm_in in;
    in.enable = enable;

    remote_arg pra[1];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv   = &in;
    pra[0].buf.nLen = sizeof(in);

    return remote_handle64_invoke(h, HTP_IFACE_SC_ETM, pra);
}

AEEResult htp_iface_hwinfo(remote_handle64 h, unsigned int *n_threads, unsigned int *n_hvx,
                           unsigned int *n_hmx, unsigned long long *vtcm_size) {
    if (!n_threads || !n_hvx || !n_hmx || !vtcm_size) {
        return AEE_EBADPARM;
    }

    struct htp_iface_wire_hwinfo_out out;
    memset(&out, 0, sizeof(out));

    remote_arg pra[1];
    memset(pra, 0, sizeof(pra));
    pra[0].buf.pv   = &out;
    pra[0].buf.nLen = sizeof(out);

    AEEResult err = remote_handle64_invoke(h, HTP_IFACE_SC_HWINFO, pra);
    if (err == AEE_SUCCESS) {
        *n_threads = (unsigned int)out.n_threads;
        *n_hvx     = (unsigned int)out.n_hvx;
        *n_hmx     = (unsigned int)out.n_hmx;
        *vtcm_size = (unsigned long long)out.vtcm_size;
    }
    return err;
}
