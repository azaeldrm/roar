// SPDX-License-Identifier: MIT
// Zero-SDK host FastRPC driver for ggml-hexagon.
// Implements htp-drv.h by linking directly against libcdsprpc.so (no dlopen/dlsym).
//
// FastRPC declarations, error codes, and domain constants come from qualcomm/fastrpc @ cee3789f (BSD-3):
// inc/AEEStdErr.h, inc/remote.h, inc/rpcmem.h, inc/dspqueue.h.
// Optional symbols (rpcmem_alloc2, dspqueue_read_noblock, remote_system_request) use weak references
// so builds run cleanly on devices whose libcdsprpc.so omits them.

#include "ggml-impl.h"
#include "htp-drv.h"
#include "roar-htp-drv.h"

#include <climits>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <string>
#include <vector>

extern int opt_verbose;

#ifndef HEX_VERBOSE
#define HEX_VERBOSE(...) \
    if (opt_verbose) GGML_LOG_DEBUG(__VA_ARGS__)
#endif

// Weak declaration for dspqueue_read_noblock (optional in older libcdsprpc.so).
// rpcmem_alloc2 and remote_system_request are already marked #pragma weak in htp-drv.h.
#pragma weak dspqueue_read_noblock

namespace {

// Process-lifetime state with no static destructor (avoids teardown order issues).
struct DspDirState {
    std::mutex  mu;
    std::string dir;
};

DspDirState & dsp_dir_state() {
    static auto * s = new DspDirState{};
    return *s;
}

// Static domain table from qualcomm/fastrpc @ cee3789f inc/remote.h (BSD-3).
domain g_domains[] = {
    { ADSP_DOMAIN_ID,  ADSP_DOMAIN  },
    { MDSP_DOMAIN_ID,  MDSP_DOMAIN  },
    { SDSP_DOMAIN_ID,  SDSP_DOMAIN  },
    { CDSP_DOMAIN_ID,  CDSP_DOMAIN  },
    { CDSP1_DOMAIN_ID, CDSP1_DOMAIN },
};

std::string normalize_dir(const std::filesystem::path & p) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path abs_p = fs::canonical(p, ec);
    if (ec) {
        abs_p = fs::absolute(p, ec);
    }
    if (ec) {
        return {};
    }
    std::string s = abs_p.string();
    if (!s.empty() && s.back() != '/') {
        s.push_back('/');
    }
    return s;
}

bool dir_has_htp_skel(const std::filesystem::path & d) {
    namespace fs = std::filesystem;
    std::error_code ec;
    for (const auto & entry : fs::directory_iterator(d, ec)) {
        if (ec) {
            break;
        }
        const std::string fn = entry.path().filename().string();
        if (fn.rfind("libggml-htp-", 0) == 0) {
            return true;
        }
    }
    return false;
}

std::vector<std::string> split_search_path(const char * raw) {
    std::vector<std::string> out;
    if (!raw || !raw[0]) {
        return out;
    }
    const char * p = raw;
    while (*p) {
        const char * end = p;
        while (*end && *end != ';' && *end != ':') {
            ++end;
        }
        if (end > p) {
            out.emplace_back(p, static_cast<size_t>(end - p));
        }
        if (!*end) {
            break;
        }
        p = end + 1;
    }
    return out;
}

}  // namespace

extern "C" void roar_hexagon_set_dsp_lib_dir(const char * dir) {
    DspDirState & st = dsp_dir_state();
    std::lock_guard<std::mutex> lock(st.mu);
    st.dir = (dir && dir[0]) ? dir : "";
}

int htpdrv_init(void) {
    // Non-weak symbols (rpcmem_alloc/free/to_fd, dspqueue_*, remote_handle64_{open,invoke,close})
    // are guaranteed resolved by the dynamic linker; verify the ones marked #pragma weak in htp-drv.h.
    if (!fastrpc_mmap || !fastrpc_munmap ||
        !remote_handle_control || !remote_handle64_control || !remote_session_control) {
        GGML_LOG_ERROR("ggml-hex: required libcdsprpc.so symbols are missing\n");
        return AEE_EUNABLETOLOAD;
    }
    return AEE_SUCCESS;
}

domain * htpdrv_get_domain(int domain_id) {
    for (auto & d : g_domains) {
        if (d.id == domain_id) {
            return &d;
        }
    }
    return nullptr;
}

int htpdrv_get_arch(int domain_id, int * arch) {
    if (!arch) {
        return AEE_EBADPARM;
    }
    if (!remote_handle_control) {
        GGML_LOG_ERROR("ggml-hex: remote_handle_control is not supported on this device\n");
        return AEE_EUNSUPPORTEDAPI;
    }

    struct remote_dsp_capability arch_ver {};
    arch_ver.domain       = static_cast<uint32_t>(domain_id);
    arch_ver.attribute_ID = ARCH_VER;
    arch_ver.capability   = 0;

    const int err = remote_handle_control(DSPRPC_GET_DSP_INFO, &arch_ver, sizeof(arch_ver));
    if ((err & 0xff) == (AEE_EUNSUPPORTEDAPI & 0xff)) {
        GGML_LOG_ERROR("ggml-hex: FastRPC capability API is not supported on this device\n");
        return AEE_EUNSUPPORTEDAPI;
    }
    if (err != AEE_SUCCESS) {
        GGML_LOG_ERROR("ggml-hex: FastRPC capability query failed (err %d)\n", err);
        return err;
    }

    const uint32_t val = arch_ver.capability & 0xff;
    *arch = static_cast<int>((val >> 4) * 10 + (val & 0x0f));
    return AEE_SUCCESS;
}

bool htpdrv_has_read_noblock(void) {
    return dspqueue_read_noblock != nullptr;
}

void * htpdrv_rpcmem_alloc2(int heapid, uint32_t flags, size_t size) {
    if (rpcmem_alloc2) {
        return rpcmem_alloc2(heapid, flags, size);
    }
    if (size > static_cast<size_t>(INT_MAX)) {
        return nullptr;
    }
    return rpcmem_alloc(heapid, flags, static_cast<int>(size));
}

AEEResult htpdrv_dspqueue_read(dspqueue_t               queue,
                               uint32_t *               flags,
                               uint32_t                 max_buffers,
                               uint32_t *               num_buffers,
                               struct dspqueue_buffer * buffers,
                               uint32_t                 max_message_length,
                               uint32_t *               message_length,
                               uint8_t *                message,
                               uint32_t                 timeout_us) {
    if (timeout_us == 0 && dspqueue_read_noblock) {
        return dspqueue_read_noblock(queue, flags, max_buffers, num_buffers, buffers,
                                     max_message_length, message_length, message);
    }
    return dspqueue_read(queue, flags, max_buffers, num_buffers, buffers,
                         max_message_length, message_length, message, timeout_us);
}

int htpdrv_remote_system_request(system_req_payload * req) {
    if (!remote_system_request) {
        return AEE_EUNSUPPORTEDAPI;
    }
    return remote_system_request(req);
}

// Directory of libggml-htp-v*.so with a trailing slash, or empty if unresolved.
// Resolution order: caller parameter (roar_hexagon_set_dsp_lib_dir), GGML_HEXAGON_LIBHTP_DIR,
// then ADSP_LIBRARY_PATH (preferring an entry containing libggml-htp-*).
std::string htp_lib_dir() {
    namespace fs = std::filesystem;

    {
        DspDirState & st = dsp_dir_state();
        std::lock_guard<std::mutex> lock(st.mu);
        if (!st.dir.empty()) {
            std::error_code ec;
            fs::path p(st.dir);
            if (fs::is_directory(p, ec)) {
                return normalize_dir(p);
            }
            std::string raw = st.dir;
            if (raw.back() != '/') {
                raw.push_back('/');
            }
            return raw;
        }
    }

    if (const char * env_dir = std::getenv("GGML_HEXAGON_LIBHTP_DIR"); env_dir && env_dir[0]) {
        std::error_code ec;
        fs::path p(env_dir);
        if (fs::is_directory(p, ec)) {
            return normalize_dir(p);
        }
        std::string raw = env_dir;
        if (raw.back() != '/') {
            raw.push_back('/');
        }
        return raw;
    }

    const char * adsp_path = std::getenv("ADSP_LIBRARY_PATH");
    if (!adsp_path || !adsp_path[0]) {
        adsp_path = std::getenv("DSP_LIBRARY_PATH");
    }
    if (adsp_path && adsp_path[0]) {
        std::string first_existing;
        for (const std::string & entry : split_search_path(adsp_path)) {
            std::error_code ec;
            fs::path p(entry);
            if (!fs::is_directory(p, ec)) {
                continue;
            }
            if (dir_has_htp_skel(p)) {
                return normalize_dir(p);
            }
            if (first_existing.empty()) {
                first_existing = normalize_dir(p);
            }
        }
        if (!first_existing.empty()) {
            return first_existing;
        }
    }

    return {};
}

int htpdrv_set_dsp_search_path(int domain_id, const std::string & path, const char * dev_name) {
    GGML_UNUSED(domain_id);
    GGML_UNUSED(path);
    GGML_UNUSED(dev_name);
    // FASTRPC_MANAGE_DSP_LIBRARY_PATH is not in qualcomm/fastrpc @ cee3789f inc/remote.h;
    // returning AEE_EUNSUPPORTEDAPI directs ggml-hexagon to fall back to htpdrv_set_dsp_env_path.
    return AEE_EUNSUPPORTEDAPI;
}

void htpdrv_set_dsp_env_path(const std::string & path, const char * dev_name) {
    if (path.empty()) {
        return;
    }
    std::string clean_path = path;
    while (clean_path.size() > 1 && clean_path.back() == '/') {
        clean_path.pop_back();
    }

    const char * name = dev_name ? dev_name : "driver";
    HEX_VERBOSE("ggml-hex: %s setting DSP search path via process env to %s\n", name, clean_path.c_str());

    // FastRPC's apps_std_fopen_with_env uses ';' as the path delimiter (qualcomm/fastrpc apps_std_imp.c).
    static const char * const env_names[] = {
        "ADSP_LIBRARY_PATH",
        "CDSP_LIBRARY_PATH",
        "CDSP1_LIBRARY_PATH",
        "CDSP2_LIBRARY_PATH",
        "CDSP3_LIBRARY_PATH",
    };
    for (const char * env_name : env_names) {
        const char * cur = std::getenv(env_name);
        if (cur && cur[0]) {
            bool already = false;
            for (const std::string & e : split_search_path(cur)) {
                if (e == clean_path) {
                    already = true;
                    break;
                }
            }
            if (!already) {
                std::string combined = clean_path + ";" + cur;
                setenv(env_name, combined.c_str(), 1);
            }
        } else {
            setenv(env_name, clean_path.c_str(), 1);
        }
    }
}
