# Zero-SDK Hexagon (HMX/HVX) Backend

Builds `ggml-hexagon` (W8A8 + FP16 HMX and HVX kernels) into Roar for Android `arm64-v8a` without
any Qualcomm Hexagon SDK. Hexagon is built and enabled by default on `arm64-v8a` (opt out with
`-ProarHexagon=false` in Gradle or `-DROAR_HEXAGON=OFF` in CMake).

## Architecture

The integration splits cleanly into four pieces under `core/hexagon/`:

- **`core/hexagon/host/`** — Phone-side (AArch64) FastRPC host glue:
  - `htp-drv.cpp`: implements `ggml-hexagon`'s `htp-drv.h` by linking directly against `libcdsprpc.so`
    (no `dlopen`/`dlsym`, satisfying `core/cmake/check-imports.cmake`). Optional symbols
    (`rpcmem_alloc2`, `dspqueue_read_noblock`, `remote_system_request`) use weak references with safe
    fallbacks. Resolves the DSP skeleton directory from the caller parameter
    (`roar_engine_params::dsp_lib_dir` via `roar_hexagon_set_dsp_lib_dir`), then
    `GGML_HEXAGON_LIBHTP_DIR`, then `ADSP_LIBRARY_PATH`.
  - `cdsprpc-stub.c`: generates a link-time stub `libcdsprpc.so` (`SONAME libcdsprpc.so`) linked with
    `-L<stub-dir> -lcdsprpc` so Android packaging never bundles it; at runtime Bionic loads the
    device's `/vendor/lib64/libcdsprpc.so`.
  - `ggml-compat.h`: compatibility shims (`ggml_get_src_scale`, `ggml_needs_scale`,
    `ggml_flash_attn_ext_has_bias`, `ggml_flash_attn_ext_bias_is_indexed`) so the pinned
    `ggml-hexagon` compiles against `transcribe.cpp` 0.6.0's older `ggml` core without editing the
    core.
- **`core/hexagon/iface/`** — Hand-written FastRPC stub/skeleton (`htp_iface.h`, `htp_iface_stub.c`,
  `htp_iface_skel.c`, `htp_iface_wire.h`) replacing `qaic` for `htp/htp_iface.idl`.
- **`core/hexagon/htp/`** — Clean-room `hmx-utils.h` replacement (upstream `htp/hmx-utils.h` is
  removed immediately upon extraction by `core/cmake/prepare-hexagon-src.cmake`).
- **`core/hexagon/dsp/`** — Standalone CMake project that compiles `libggml-htp-v75.so` with
  upstream Apache-2.0 LLVM (`--target=hexagon-unknown-unknown-elf -mcpu=hexagonv75 -mhvx=v75
  -mhvx-length=128b -mhmx -nostdlib -shared`, 4 KB pages), open runtime headers, `rt.c` compiler/math
  helpers, and strict ELF import/export verification (`check_dsp_elf.py`).

### Source isolation & split encoder/decoder execution

- `core/cmake/transcribe.cmake` keeps `transcribe_src` (used by `libroar.so`, `libroar_vulkan.so`,
  host `roar_core`, and JVM tests) free of the replaced `ggml-hexagon` tree. Only the Hexagon build
  stages a separate `transcribe_hexagon_src` copy with `ggml/src/ggml-hexagon` swapped in and
  `core/patches/ggml-hexagon-host.patch` applied.
- `core/patches/transcribe-decoder-device.patch` adds `decoder_backend` and `decoder_device` to
  `transcribe_model_load_params` (with `TRANSCRIBE_DECODER_DEVICE` env fallback) so Whisper and
  Cohere Transcribe 2 place encoder weights and graphs on Hexagon (`HTP0`) and `"dec.*"` weights,
  KV caches, and decoder graphs on CPU or Vulkan GPU.
- `core/include/roar.h` exposes `ROAR_BACKEND_HEXAGON` along with `decoder_backend` and `dsp_lib_dir`
  in `roar_engine_params`.

## How to build

All upstream URLs and SHA-256 hashes are pinned in `core/models.json` (`llamaCpp`, `fastrpc`, and
`hexagonToolchain`). First build the pinned upstream LLVM (Hexagon target only):

```bash
scripts/build-hexagon-toolchain.sh [dest]
```

By default this installs into `.local/toolchain/llvm-hmx/build` (discovered automatically by Gradle).
For a custom destination, set `ROAR_HEXAGON_TOOLCHAIN=<dest>/build` (or pass
`-ProarHexagonToolchain=<dest>/build` to Gradle).

### Android JNI library (`libroar_hexagon.so` + `libggml-htp-v75.so`)

Hexagon is enabled by default (`ROAR_HEXAGON=ON`) on `arm64-v8a`; pass `-DROAR_HEXAGON_LLVM=<path/to/llvm/bin>`
(or `<path/to/llvm-build>`) when invoking CMake directly, or `-DROAR_HEXAGON=OFF` to opt out:

```bash
cmake -S android-core/src/main/cpp -B build-arm64 -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK/build/cmake/android.toolchain.cmake" \
  -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-31 -DANDROID_STL=c++_static \
  -DROAR_HEXAGON=ON \
  -DROAR_HEXAGON_LLVM=/path/to/llvm-hmx/build/bin
cmake --build build-arm64 --target roar_hexagon
```

Offline/cached overrides supported by `core/cmake/transcribe.cmake`:
`ROAR_TRANSCRIBE_URL`, `ROAR_VULKAN_HEADERS_LOCAL`, `ROAR_SPIRV_HEADERS_LOCAL`,
`ROAR_LLAMA_CPP_LOCAL`, `ROAR_FASTRPC_LOCAL`, `ROAR_GGML_HEXAGON_DIR_OVERRIDE`,
`ROAR_FASTRPC_INC_OVERRIDE`.

## Provenance

| Component | Source / Pin | License | Notes |
|---|---|---|---|
| `ggml-hexagon` backend (`ggml/src/ggml-hexagon/`, minus `htp/hmx-utils.h`) | `ggml-org/llama.cpp` @ `ddf69902` (pinned in `core/models.json` `llamaCpp`) | MIT | Fetched by CMake; `htp/hmx-utils.h` deleted immediately on extract. `fuse_mul_mat_add` shape check (`src2->ne[0] != dst->ne[0]`) is already fixed in this revision. |
| FastRPC host/DSP headers (`remote.h`, `rpcmem.h`, `dspqueue.h`, `AEEStdErr.h`, `AEEStdDef.h`, `HAP_farf.h`) | `qualcomm/fastrpc` @ `cee3789f` (pinned in `core/models.json` `fastrpc`) | BSD-3-Clause | Used directly for `htp-drv.cpp`, `cdsprpc-stub.c`, `core/hexagon/iface/`, and `core/hexagon/dsp/`. |
| Clean-room `core/hexagon/htp/hmx-utils.h` | Qualcomm HMX PRM `80-N2040-62` Rev. AA (FP16), Google XNNPACK HMX templates (INT8), upstream LLVM `hmx_hexagon_protos.h` | MIT (derived from public manual / BSD-3 / Apache-2.0) | Replaces upstream `htp/hmx-utils.h` completely. |
| DSP runtime headers (`core/hexagon/dsp/include/`) | `qualcomm/fastrpc` @ `cee3789f`, `oxstack/oxe` `open_abi` (MIT), `qualcomm/hexagon-mlir` `HMXPower.h` (BSD-3), device symbol verification | MIT / BSD-3-Clause | Zero Qualcomm Hexagon SDK headers. Optional firmware symbols declared weak. |
| DSP compiler/math helpers (`core/hexagon/dsp/rt.c` and its `rt_*.inc` parts) | Upstream `llvm/llvm-project` `compiler-rt` (`a3d24e4a`) + minimal clean-room helpers | Apache-2.0 WITH LLVM-exception | Half-float conversions, integer division, single-precision math. |
| Hexagon toolchain (`ROAR_HEXAGON_LLVM`) | Upstream `llvm/llvm-project` (`a3d24e4a`, Clang 24 Hexagon target) | Apache-2.0 WITH LLVM-exception | Built from source, Hexagon target only; compiles and links `libggml-htp-v75.so` with `lld`. |
| Host FastRPC driver, stub, compat shim, split-decoder patch | Written for Roar (`core/hexagon/host/`, `core/patches/`) | MIT | Direct `-lcdsprpc` link, weak refs for optional symbols, zero `dlopen`. |
