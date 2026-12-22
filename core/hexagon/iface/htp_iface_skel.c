// SPDX-License-Identifier: MIT
// DSP-side FastRPC skeleton for htp_iface (replaces qaic skel).
// Exports only htp_iface_skel_handle_invoke. Validates scalars and every buffer
// length before dispatching to the DSP-side htp_iface_* implementations in main.c.
#include "htp_iface.h"
#include "htp_iface_wire.h"

#include <string.h>

#ifdef HTP_IFACE_IMPL_PREFIX
#define HTP_IMPL_CAT2(a, b) a##b
#define HTP_IMPL_CAT(a, b)  HTP_IMPL_CAT2(a, b)
#define HTP_IMPL(name)      HTP_IMPL_CAT(HTP_IFACE_IMPL_PREFIX, name)
extern AEEResult HTP_IMPL(htp_iface_open)(const char *uri, remote_handle64 *h);
extern AEEResult HTP_IMPL(htp_iface_close)(remote_handle64 h);
extern AEEResult HTP_IMPL(htp_iface_start)(remote_handle64 h, uint32_t sess_id, uint64_t dsp_queue_id,
                                           uint32_t n_hvx, uint32_t n_hmx, uint64_t vtcm_size,
                                           uint64_t max_vmem, uint32_t power_mode);
extern AEEResult HTP_IMPL(htp_iface_stop)(remote_handle64 h);
extern AEEResult HTP_IMPL(htp_iface_mmap)(remote_handle64 h, uint32_t fd, uint64_t size);
extern AEEResult HTP_IMPL(htp_iface_munmap)(remote_handle64 h, uint32_t fd);
extern AEEResult HTP_IMPL(htp_iface_profiler)(remote_handle64 h, uint32_t mode, const struct htp_iface_pmu_conf *pmu);
extern AEEResult HTP_IMPL(htp_iface_etm)(remote_handle64 h, uint32_t enable);
extern AEEResult HTP_IMPL(htp_iface_hwinfo)(remote_handle64 h, unsigned int *n_threads, unsigned int *n_hvx,
                                            unsigned int *n_hmx, unsigned long long *vtcm_size);
#else
#define HTP_IMPL(name) name
#endif

#if defined(__hexagon__)
_Static_assert(sizeof(void *) == 4, "Hexagon DSP is ILP32");
_Static_assert(sizeof(remote_arg) == 8, "remote_arg is 8 bytes on Hexagon DSP");
#endif

__attribute__((visibility("default")))
int htp_iface_skel_handle_invoke(remote_handle64 handle, uint32_t sc, remote_arg *pra) {
    const uint32_t sc_clean = HTP_IFACE_SCALAR_NOATTR(sc);
    const uint32_t mid = REMOTE_SCALARS_METHOD(sc);

    switch (mid) {
        case HTP_IFACE_MID_OPEN: {
            if (sc_clean != HTP_IFACE_SC_OPEN || !pra) {
                return AEE_EBADPARM;
            }
            if (!pra[0].buf.pv || pra[0].buf.nLen != sizeof(int32_t)) {
                return AEE_EBADPARM;
            }
            int32_t uri_len = 0;
            memcpy(&uri_len, pra[0].buf.pv, sizeof(uri_len));
            if (uri_len <= 0 || !pra[1].buf.pv || pra[1].buf.nLen < (size_t)uri_len) {
                return AEE_EBADPARM;
            }
            const char *uri = (const char *)pra[1].buf.pv;
            if (uri[uri_len - 1] != '\0') {
                return AEE_EBADPARM;
            }
            remote_handle64 out_h = 0;
            AEEResult err = HTP_IMPL(htp_iface_open)(uri, &out_h);
            if (err == AEE_SUCCESS) {
                pra[2].h64 = out_h;
            }
            return err;
        }

        case HTP_IFACE_MID_CLOSE: {
            if (sc_clean != HTP_IFACE_SC_CLOSE || !pra) {
                return AEE_EBADPARM;
            }
            return HTP_IMPL(htp_iface_close)(pra[0].h64);
        }

        case HTP_IFACE_MID_START: {
            if (sc_clean != HTP_IFACE_SC_START || !pra ||
                !pra[0].buf.pv || pra[0].buf.nLen != sizeof(struct htp_iface_wire_start_in)) {
                return AEE_EBADPARM;
            }
            struct htp_iface_wire_start_in in;
            memcpy(&in, pra[0].buf.pv, sizeof(in));
            return HTP_IMPL(htp_iface_start)(handle, in.sess_id, in.dsp_queue_id,
                                             in.n_hvx, in.n_hmx, in.vtcm_size,
                                             in.max_vmem, in.power_mode);
        }

        case HTP_IFACE_MID_STOP: {
            if (sc_clean != HTP_IFACE_SC_STOP) {
                return AEE_EBADPARM;
            }
            return HTP_IMPL(htp_iface_stop)(handle);
        }

        case HTP_IFACE_MID_MMAP: {
            if (sc_clean != HTP_IFACE_SC_MMAP || !pra ||
                !pra[0].buf.pv || pra[0].buf.nLen != sizeof(struct htp_iface_wire_mmap_in)) {
                return AEE_EBADPARM;
            }
            struct htp_iface_wire_mmap_in in;
            memcpy(&in, pra[0].buf.pv, sizeof(in));
            return HTP_IMPL(htp_iface_mmap)(handle, in.fd, in.size);
        }

        case HTP_IFACE_MID_MUNMAP: {
            if (sc_clean != HTP_IFACE_SC_MUNMAP || !pra ||
                !pra[0].buf.pv || pra[0].buf.nLen != sizeof(struct htp_iface_wire_munmap_in)) {
                return AEE_EBADPARM;
            }
            struct htp_iface_wire_munmap_in in;
            memcpy(&in, pra[0].buf.pv, sizeof(in));
            return HTP_IMPL(htp_iface_munmap)(handle, in.fd);
        }

        case HTP_IFACE_MID_PROFILER: {
            if (sc_clean != HTP_IFACE_SC_PROFILER || !pra ||
                !pra[0].buf.pv || pra[0].buf.nLen != sizeof(struct htp_iface_wire_profiler_in)) {
                return AEE_EBADPARM;
            }
            struct htp_iface_wire_profiler_in in;
            memcpy(&in, pra[0].buf.pv, sizeof(in));
            struct htp_iface_pmu_conf pmu;
            memcpy(pmu.events, in.events, sizeof(pmu.events));
            return HTP_IMPL(htp_iface_profiler)(handle, in.mode, &pmu);
        }

        case HTP_IFACE_MID_ETM: {
            if (sc_clean != HTP_IFACE_SC_ETM || !pra ||
                !pra[0].buf.pv || pra[0].buf.nLen != sizeof(struct htp_iface_wire_etm_in)) {
                return AEE_EBADPARM;
            }
            struct htp_iface_wire_etm_in in;
            memcpy(&in, pra[0].buf.pv, sizeof(in));
            return HTP_IMPL(htp_iface_etm)(handle, in.enable);
        }

        case HTP_IFACE_MID_HWINFO: {
            if (sc_clean != HTP_IFACE_SC_HWINFO || !pra ||
                !pra[0].buf.pv || pra[0].buf.nLen != sizeof(struct htp_iface_wire_hwinfo_out)) {
                return AEE_EBADPARM;
            }
            unsigned int n_threads = 0, n_hvx = 0, n_hmx = 0;
            unsigned long long vtcm_size = 0;
            AEEResult err = HTP_IMPL(htp_iface_hwinfo)(handle, &n_threads, &n_hvx, &n_hmx, &vtcm_size);
            if (err == AEE_SUCCESS) {
                struct htp_iface_wire_hwinfo_out out;
                memset(&out, 0, sizeof(out));
                out.vtcm_size = (uint64_t)vtcm_size;
                out.n_threads = (uint32_t)n_threads;
                out.n_hvx     = (uint32_t)n_hvx;
                out.n_hmx     = (uint32_t)n_hmx;
                memcpy(pra[0].buf.pv, &out, sizeof(out));
            }
            return err;
        }

        default:
            return AEE_EUNSUPPORTED;
    }
}
