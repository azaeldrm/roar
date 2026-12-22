// SPDX-License-Identifier: MIT
// Link-time stub for libcdsprpc.so (SONAME libcdsprpc.so).
// Never packaged into an APK; at runtime the Android dynamic linker resolves these symbols from the
// device's /vendor/lib64/libcdsprpc.so.
//
// Symbol names from qualcomm/fastrpc @ cee3789f (BSD-3):
//   inc/rpcmem.h, inc/remote.h, inc/dspqueue.h, src/symbols.lst.
// Optional symbols (rpcmem_alloc2, dspqueue_read_noblock, remote_system_request) are referenced weakly
// by core/hexagon/host/htp-drv.cpp so older libcdsprpc.so versions load cleanly without them.

#define CDSPRPC_EXPORT __attribute__((visibility("default")))
#define CDSPRPC_STUB(name) \
    CDSPRPC_EXPORT void name(void); \
    CDSPRPC_EXPORT void name(void) {}

CDSPRPC_STUB(rpcmem_alloc)
CDSPRPC_STUB(rpcmem_alloc2)
CDSPRPC_STUB(rpcmem_free)
CDSPRPC_STUB(rpcmem_to_fd)

CDSPRPC_STUB(fastrpc_mmap)
CDSPRPC_STUB(fastrpc_munmap)

CDSPRPC_STUB(dspqueue_create)
CDSPRPC_STUB(dspqueue_close)
CDSPRPC_STUB(dspqueue_export)
CDSPRPC_STUB(dspqueue_write)
CDSPRPC_STUB(dspqueue_read)
CDSPRPC_STUB(dspqueue_read_noblock)

CDSPRPC_STUB(remote_handle64_open)
CDSPRPC_STUB(remote_handle64_invoke)
CDSPRPC_STUB(remote_handle64_close)
CDSPRPC_STUB(remote_handle_control)
CDSPRPC_STUB(remote_handle64_control)
CDSPRPC_STUB(remote_session_control)
CDSPRPC_STUB(remote_system_request)
