// SPDX-License-Identifier: MIT
// Hand-written FastRPC interface header replacing qaic output for
// ggml/src/ggml-hexagon/htp/htp_iface.idl.
// Public symbol names and parameter types match ggml-hexagon/stub/htp_iface.h
// (compatible with both LP64 host C++ callers and ILP32 Hexagon DSP C impl).
#ifndef ROAR_HTP_IFACE_H
#define ROAR_HTP_IFACE_H

#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <remote.h>

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct htp_iface_pmu_conf {
    uint32_t events[8];
} htp_iface_pmu_conf;

AEEResult htp_iface_open(const char *uri, remote_handle64 *h);
AEEResult htp_iface_close(remote_handle64 h);
AEEResult htp_iface_start(remote_handle64 h, uint32_t sess_id, uint64_t dsp_queue_id,
                          uint32_t n_hvx, uint32_t n_hmx, uint64_t vtcm_size,
                          uint64_t max_vmem, uint32_t power_mode);
AEEResult htp_iface_stop(remote_handle64 h);
AEEResult htp_iface_mmap(remote_handle64 h, uint32_t fd, uint64_t size);
AEEResult htp_iface_munmap(remote_handle64 h, uint32_t fd);
AEEResult htp_iface_profiler(remote_handle64 h, uint32_t mode, const struct htp_iface_pmu_conf *pmu);
AEEResult htp_iface_etm(remote_handle64 h, uint32_t enable);
AEEResult htp_iface_hwinfo(remote_handle64 h, unsigned int *n_threads, unsigned int *n_hvx,
                           unsigned int *n_hmx, unsigned long long *vtcm_size);

#ifdef __cplusplus
}
#endif

#endif /* ROAR_HTP_IFACE_H */
