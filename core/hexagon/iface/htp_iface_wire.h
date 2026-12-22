// SPDX-License-Identifier: MIT
// Shared FastRPC wire layout between htp_iface_stub.c (host) and htp_iface_skel.c (DSP).
// Open (method 0) and close (method 1) scalars and arg order follow qualcomm/fastrpc
// src/mod_table.c @ cee3789f (BSD-3-Clause):
//   open:  REMOTE_SCALARS_MAKEX(0, 0, 2, 0, 0, 1) -> pra[0]=int32 len, pra[1]=uri, pra[2].h64=out handle
//   close: REMOTE_SCALARS_MAKEX(0, 1, 0, 0, 1, 0) -> pra[0].h64=in handle
// Methods 2..8 are private to this stub/skel pair and use fixed-width, explicitly padded structs.
#ifndef ROAR_HTP_IFACE_WIRE_H
#define ROAR_HTP_IFACE_WIRE_H

#include <remote.h>
#include <stddef.h>
#include <stdint.h>

// Mask out top 3 method attribute bits (bits 31..29) when comparing scalars.
#define HTP_IFACE_SCALAR_NOATTR(sc) ((uint32_t)(sc) & 0x1fffffffu)

enum {
    HTP_IFACE_MID_OPEN     = 0,
    HTP_IFACE_MID_CLOSE    = 1,
    HTP_IFACE_MID_START    = 2,
    HTP_IFACE_MID_STOP     = 3,
    HTP_IFACE_MID_MMAP     = 4,
    HTP_IFACE_MID_MUNMAP   = 5,
    HTP_IFACE_MID_PROFILER = 6,
    HTP_IFACE_MID_ETM      = 7,
    HTP_IFACE_MID_HWINFO   = 8,
};

#define HTP_IFACE_SC_OPEN     REMOTE_SCALARS_MAKEX(0, HTP_IFACE_MID_OPEN,     2, 0, 0, 1)
#define HTP_IFACE_SC_CLOSE    REMOTE_SCALARS_MAKEX(0, HTP_IFACE_MID_CLOSE,    0, 0, 1, 0)
#define HTP_IFACE_SC_START    REMOTE_SCALARS_MAKEX(0, HTP_IFACE_MID_START,    1, 0, 0, 0)
#define HTP_IFACE_SC_STOP     REMOTE_SCALARS_MAKEX(0, HTP_IFACE_MID_STOP,     0, 0, 0, 0)
#define HTP_IFACE_SC_MMAP     REMOTE_SCALARS_MAKEX(0, HTP_IFACE_MID_MMAP,     1, 0, 0, 0)
#define HTP_IFACE_SC_MUNMAP   REMOTE_SCALARS_MAKEX(0, HTP_IFACE_MID_MUNMAP,   1, 0, 0, 0)
#define HTP_IFACE_SC_PROFILER REMOTE_SCALARS_MAKEX(0, HTP_IFACE_MID_PROFILER, 1, 0, 0, 0)
#define HTP_IFACE_SC_ETM      REMOTE_SCALARS_MAKEX(0, HTP_IFACE_MID_ETM,      1, 0, 0, 0)
#define HTP_IFACE_SC_HWINFO   REMOTE_SCALARS_MAKEX(0, HTP_IFACE_MID_HWINFO,   0, 1, 0, 0)

struct htp_iface_wire_start_in {
    uint64_t dsp_queue_id;
    uint64_t vtcm_size;
    uint64_t max_vmem;
    uint32_t sess_id;
    uint32_t n_hvx;
    uint32_t n_hmx;
    uint32_t power_mode;
};

struct htp_iface_wire_mmap_in {
    uint64_t size;
    uint32_t fd;
    uint32_t reserved;
};

struct htp_iface_wire_munmap_in {
    uint32_t fd;
};

struct htp_iface_wire_profiler_in {
    uint32_t mode;
    uint32_t events[8];
};

struct htp_iface_wire_etm_in {
    uint32_t enable;
};

struct htp_iface_wire_hwinfo_out {
    uint64_t vtcm_size;
    uint32_t n_threads;
    uint32_t n_hvx;
    uint32_t n_hmx;
    uint32_t reserved;
};

// Verify identical ABI layout on both LP64 host and ILP32 Hexagon DSP.
_Static_assert(sizeof(struct htp_iface_wire_start_in) == 40, "start_in size");
_Static_assert(offsetof(struct htp_iface_wire_start_in, dsp_queue_id) == 0,  "start_in.dsp_queue_id");
_Static_assert(offsetof(struct htp_iface_wire_start_in, vtcm_size)    == 8,  "start_in.vtcm_size");
_Static_assert(offsetof(struct htp_iface_wire_start_in, max_vmem)     == 16, "start_in.max_vmem");
_Static_assert(offsetof(struct htp_iface_wire_start_in, sess_id)      == 24, "start_in.sess_id");
_Static_assert(offsetof(struct htp_iface_wire_start_in, n_hvx)        == 28, "start_in.n_hvx");
_Static_assert(offsetof(struct htp_iface_wire_start_in, n_hmx)        == 32, "start_in.n_hmx");
_Static_assert(offsetof(struct htp_iface_wire_start_in, power_mode)   == 36, "start_in.power_mode");

_Static_assert(sizeof(struct htp_iface_wire_mmap_in) == 16, "mmap_in size");
_Static_assert(offsetof(struct htp_iface_wire_mmap_in, size)     == 0,  "mmap_in.size");
_Static_assert(offsetof(struct htp_iface_wire_mmap_in, fd)       == 8,  "mmap_in.fd");
_Static_assert(offsetof(struct htp_iface_wire_mmap_in, reserved) == 12, "mmap_in.reserved");

_Static_assert(sizeof(struct htp_iface_wire_munmap_in) == 4, "munmap_in size");
_Static_assert(offsetof(struct htp_iface_wire_munmap_in, fd) == 0, "munmap_in.fd");

_Static_assert(sizeof(struct htp_iface_wire_profiler_in) == 36, "profiler_in size");
_Static_assert(offsetof(struct htp_iface_wire_profiler_in, mode)   == 0, "profiler_in.mode");
_Static_assert(offsetof(struct htp_iface_wire_profiler_in, events) == 4, "profiler_in.events");

_Static_assert(sizeof(struct htp_iface_wire_etm_in) == 4, "etm_in size");
_Static_assert(offsetof(struct htp_iface_wire_etm_in, enable) == 0, "etm_in.enable");

_Static_assert(sizeof(struct htp_iface_wire_hwinfo_out) == 24, "hwinfo_out size");
_Static_assert(offsetof(struct htp_iface_wire_hwinfo_out, vtcm_size) == 0,  "hwinfo_out.vtcm_size");
_Static_assert(offsetof(struct htp_iface_wire_hwinfo_out, n_threads) == 8,  "hwinfo_out.n_threads");
_Static_assert(offsetof(struct htp_iface_wire_hwinfo_out, n_hvx)     == 12, "hwinfo_out.n_hvx");
_Static_assert(offsetof(struct htp_iface_wire_hwinfo_out, n_hmx)     == 16, "hwinfo_out.n_hmx");
_Static_assert(offsetof(struct htp_iface_wire_hwinfo_out, reserved)  == 20, "hwinfo_out.reserved");

#endif /* ROAR_HTP_IFACE_WIRE_H */
