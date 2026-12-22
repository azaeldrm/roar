# SPDX-License-Identifier: MIT
# Standalone zero-SDK Hexagon DSP library build for libggml-htp-v75.so.
# Usage:
#   cmake -S core/hexagon/dsp -B <build> \
#     -DROAR_HEXAGON_LLVM=<llvm-bin-dir> \
#     -DGGML_HEXAGON_DIR=<path/to/ggml-hexagon> \
#     -DFASTRPC_INC=<path/to/fastrpc/inc>
#   cmake --build <build>
cmake_minimum_required(VERSION 3.22)
project(roar-hexagon-dsp NONE)

set(ROAR_HEXAGON_LLVM "" CACHE PATH "Path to upstream Hexagon LLVM bin directory (clang, ld.lld, llvm-mc)")
set(GGML_HEXAGON_DIR "" CACHE PATH "Path to ggml-hexagon root containing ggml/src/ggml-hexagon/htp")
set(FASTRPC_INC "" CACHE PATH "Path to BSD-3 qualcomm/fastrpc inc/ directory")
set(ROAR_HMX_UTILS_DIR "${CMAKE_CURRENT_LIST_DIR}/../htp" CACHE PATH "Directory containing clean-room hmx-utils.h")
set(DSP_VERSION "v75" CACHE STRING "Hexagon DSP architecture version (default: v75)")
option(HEXAGON_HTP_DEBUG "Enable HTP_DEBUG step-encoded start errors and weak FARF_ALWAYS/ERROR diagnostics" OFF)
option(ROAR_DCACHE_FLUSH_ALL "Flush all weight ranges on every batch_start (baseline for A/B comparison)" OFF)

if(NOT ROAR_HEXAGON_LLVM)
    message(FATAL_ERROR "Set -DROAR_HEXAGON_LLVM=<path to Hexagon LLVM bin directory>")
endif()
if(NOT GGML_HEXAGON_DIR)
    message(FATAL_ERROR "Set -DGGML_HEXAGON_DIR=<path to ggml-hexagon root>")
endif()
if(NOT FASTRPC_INC)
    message(FATAL_ERROR "Set -DFASTRPC_INC=<path to fastrpc/inc>")
endif()

find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(HEX_CLANG "${ROAR_HEXAGON_LLVM}/clang")
set(HEX_LLD   "${ROAR_HEXAGON_LLVM}/ld.lld")
set(HEX_MC    "${ROAR_HEXAGON_LLVM}/llvm-mc")
foreach(_tool IN ITEMS HEX_CLANG HEX_LLD HEX_MC)
    if(NOT EXISTS "${${_tool}}")
        message(FATAL_ERROR "Required Hexagon LLVM tool not found: ${${_tool}}")
    endif()
endforeach()

execute_process(
    COMMAND "${HEX_CLANG}" -print-resource-dir
    OUTPUT_VARIABLE HEX_CLANG_RESOURCE_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE _res_rc
)
if(NOT _res_rc EQUAL 0 OR NOT EXISTS "${HEX_CLANG_RESOURCE_DIR}/include")
    message(FATAL_ERROR "Failed to locate Clang resource headers via ${HEX_CLANG} -print-resource-dir")
endif()

set(GGML_ROOT    "${GGML_HEXAGON_DIR}/ggml")
set(GGML_HEX_DIR "${GGML_ROOT}/src/ggml-hexagon")
set(GGML_HTP_DIR "${GGML_HEX_DIR}/htp")

if(NOT EXISTS "${GGML_HTP_DIR}/main.c")
    message(FATAL_ERROR "ggml HTP sources not found under ${GGML_HTP_DIR}")
endif()
if(NOT EXISTS "${ROAR_HMX_UTILS_DIR}/hmx-utils.h")
    message(FATAL_ERROR "hmx-utils.h not found in ROAR_HMX_UTILS_DIR=${ROAR_HMX_UTILS_DIR}")
endif()
if(NOT EXISTS "${FASTRPC_INC}/remote.h" OR NOT EXISTS "${FASTRPC_INC}/dspqueue.h")
    message(FATAL_ERROR "BSD-3 FastRPC headers not found in FASTRPC_INC=${FASTRPC_INC}")
endif()

# Map DSP_VERSION (e.g. v75) to CPU and ELF arch flag.
string(REGEX REPLACE "^v" "" DSP_ARCH_NUM "${DSP_VERSION}")
set(HEX_CPU "hexagon${DSP_VERSION}")
set(HEX_ARCH_FLAG "0x${DSP_ARCH_NUM}")

set(DSP_INCLUDE_DIR "${CMAKE_CURRENT_LIST_DIR}/include")
set(IFACE_DIR       "${CMAKE_CURRENT_LIST_DIR}/../iface")
set(PATCH_FILE      "${CMAKE_CURRENT_LIST_DIR}/../../patches/ggml-hexagon-dsp.patch")
set(LINKER_SCRIPT   "${CMAKE_CURRENT_LIST_DIR}/v75.ld")
set(EXPORTS_MAP     "${CMAKE_CURRENT_LIST_DIR}/exports.map")
set(ALLOWLIST_FILE  "${CMAKE_CURRENT_LIST_DIR}/imports-allowlist.txt")
set(CHECK_ELF_PY    "${CMAKE_CURRENT_LIST_DIR}/check_dsp_elf.py")
set(SWIV_PY         "${GGML_HTP_DIR}/htp-swiv.py")

# Stage patched copies of main.c, unary-ops.c, and flash-attn-ops.c in the build tree if GGML_HEXAGON_DIR is unpatched.
set(STAGED_ROOT             "${CMAKE_CURRENT_BINARY_DIR}/staged")
set(STAGED_HTP_DIR          "${STAGED_ROOT}/ggml/src/ggml-hexagon/htp")
set(STAGED_MAIN_C           "${STAGED_HTP_DIR}/main.c")
set(STAGED_UNARY_OPS_C      "${STAGED_HTP_DIR}/unary-ops.c")
set(STAGED_FLASH_ATTN_OPS_C "${STAGED_HTP_DIR}/flash-attn-ops.c")
file(MAKE_DIRECTORY "${STAGED_HTP_DIR}")
file(READ "${GGML_HTP_DIR}/main.c" _main_src)
file(READ "${GGML_HTP_DIR}/unary-ops.c" _unary_src)
file(READ "${GGML_HTP_DIR}/flash-attn-ops.c" _fa_src)
if(NOT _main_src MATCHES "roar_gelu_erf_f16_lut_prepare" OR NOT _unary_src MATCHES "roar-gelu-lut\\.h" OR NOT _fa_src MATCHES "fa_softmax_quad_s_max_nomask")
    find_program(PATCH_EXE patch REQUIRED)
    add_custom_command(
        OUTPUT "${STAGED_MAIN_C}" "${STAGED_UNARY_OPS_C}" "${STAGED_FLASH_ATTN_OPS_C}"
        COMMAND "${CMAKE_COMMAND}" -E copy "${GGML_HTP_DIR}/main.c" "${STAGED_MAIN_C}"
        COMMAND "${CMAKE_COMMAND}" -E copy "${GGML_HTP_DIR}/unary-ops.c" "${STAGED_UNARY_OPS_C}"
        COMMAND "${CMAKE_COMMAND}" -E copy "${GGML_HTP_DIR}/flash-attn-ops.c" "${STAGED_FLASH_ATTN_OPS_C}"
        COMMAND "${PATCH_EXE}" --quiet --forward -p1 -F0 -d "${STAGED_ROOT}" -i "${PATCH_FILE}"
        DEPENDS "${GGML_HTP_DIR}/main.c" "${GGML_HTP_DIR}/unary-ops.c" "${GGML_HTP_DIR}/flash-attn-ops.c" "${PATCH_FILE}"
        COMMENT "Applying ggml-hexagon-dsp.patch to staged HTP sources"
        VERBATIM
    )
    set(MAIN_C_SRC           "${STAGED_MAIN_C}")
    set(UNARY_OPS_C_SRC      "${STAGED_UNARY_OPS_C}")
    set(FLASH_ATTN_OPS_C_SRC "${STAGED_FLASH_ATTN_OPS_C}")
else()
    set(MAIN_C_SRC           "${GGML_HTP_DIR}/main.c")
    set(UNARY_OPS_C_SRC      "${GGML_HTP_DIR}/unary-ops.c")
    set(FLASH_ATTN_OPS_C_SRC "${GGML_HTP_DIR}/flash-attn-ops.c")
endif()

set(GGML_HTP_SOURCES
    "${MAIN_C_SRC}"
    "${GGML_HTP_DIR}/work-queue.c"
    "${GGML_HTP_DIR}/dma-queue.c"
    "${GGML_HTP_DIR}/dma-proxy.c"
    "${GGML_HTP_DIR}/hmx-queue.c"
    "${GGML_HTP_DIR}/htp-tensor.c"
    "${GGML_HTP_DIR}/matmul-ops.c"
    "${GGML_HTP_DIR}/matmul-hmx-w8a8.c"
    "${GGML_HTP_DIR}/matmul-hmx-f16.c"
    "${GGML_HTP_DIR}/matmul-hvx.c"
    "${FLASH_ATTN_OPS_C_SRC}"
    "${GGML_HTP_DIR}/gated-delta-net-ops.c"
    "${GGML_HTP_DIR}/binary-ops.c"
    "${UNARY_OPS_C_SRC}"
    "${GGML_HTP_DIR}/sum-rows-ops.c"
    "${GGML_HTP_DIR}/softmax-ops.c"
    "${GGML_HTP_DIR}/glu-ops.c"
    "${GGML_HTP_DIR}/rope-ops.c"
    "${GGML_HTP_DIR}/set-rows-ops.c"
    "${GGML_HTP_DIR}/get-rows-ops.c"
    "${GGML_HTP_DIR}/cpy-ops.c"
    "${GGML_HTP_DIR}/gather-rows.c"
    "${GGML_HTP_DIR}/repeat-ops.c"
    "${GGML_HTP_DIR}/ssm-conv.c"
    "${GGML_HTP_DIR}/ssm-scan-ops.c"
    "${GGML_HTP_DIR}/cumsum-ops.c"
    "${GGML_HTP_DIR}/top-k-mask-ops.c"
    "${GGML_HTP_DIR}/fill-ops.c"
    "${GGML_HTP_DIR}/timestep-ops.c"
    "${GGML_HTP_DIR}/concat-ops.c"
    "${GGML_HTP_DIR}/diag-ops.c"
    "${GGML_HTP_DIR}/solve-tri-ops.c"
    "${GGML_HTP_DIR}/pad-ops.c"
    "${GGML_HTP_DIR}/argsort-ops.c"
    "${GGML_HTP_DIR}/im2col-ops.c"
    "${GGML_HTP_DIR}/conv2d-ops.c"
    "${GGML_HTP_DIR}/conv2d-dw-ops.c"
    "${GGML_HTP_DIR}/roll-ops.c"
    "${GGML_HTP_DIR}/pool-ops.c"
    "${GGML_HTP_DIR}/upscale-ops.c"
    "${GGML_HTP_DIR}/allreduce-ops.c"
    "${GGML_HTP_DIR}/dsv4-hc-ops.c"
    "${GGML_HTP_DIR}/lightning-indexer-ops.c"
    "${CMAKE_CURRENT_LIST_DIR}/../htp/roar-dcache.c"
    "${CMAKE_CURRENT_LIST_DIR}/../htp/roar-gelu-lut.c"
    "${IFACE_DIR}/htp_iface_skel.c"
    "${CMAKE_CURRENT_LIST_DIR}/rt.c"
)

set(HEX_CFLAGS
    --target=hexagon-unknown-unknown-elf
    "-mcpu=${HEX_CPU}"
    "-mhvx=${DSP_VERSION}"
    -mhvx-length=128b
    -mhmx
    -O2
    -G0
    -fPIC
    -fvisibility=hidden
    -fno-strict-aliasing
    -fno-stack-protector
    -fno-zero-initialized-in-bss
    -ffunction-sections
    -fdata-sections
    -ffreestanding
    -nostdinc
    -isystem "${HEX_CLANG_RESOURCE_DIR}/include"
    -isystem "${DSP_INCLUDE_DIR}"
    -isystem "${FASTRPC_INC}"
    "-I${ROAR_HMX_UTILS_DIR}"
    "-I${CMAKE_CURRENT_LIST_DIR}/../htp"
    "-I${IFACE_DIR}"
    "-I${GGML_ROOT}/include"
    "-I${GGML_ROOT}/src"
    "-I${GGML_HEX_DIR}"
    "-I${GGML_HTP_DIR}"
)

if(HEXAGON_HTP_DEBUG)
    list(APPEND HEX_CFLAGS -DHTP_DEBUG=1)
else()
    list(APPEND HEX_CFLAGS -DNDEBUG=1)
endif()
if(ROAR_DCACHE_FLUSH_ALL)
    list(APPEND HEX_CFLAGS -DROAR_DCACHE_FLUSH_ALL=1)
endif()

set(OBJ_DIR "${CMAKE_CURRENT_BINARY_DIR}/obj")
file(MAKE_DIRECTORY "${OBJ_DIR}")

set(DSP_OBJECTS "")
foreach(_src IN LISTS GGML_HTP_SOURCES)
    get_filename_component(_base "${_src}" NAME_WE)
    set(_obj "${OBJ_DIR}/${_base}.o")
    set(_dep "${OBJ_DIR}/${_base}.d")
    add_custom_command(
        OUTPUT "${_obj}"
        COMMAND "${HEX_CLANG}" ${HEX_CFLAGS} -MD -MF "${_dep}" -c "${_src}" -o "${_obj}"
        DEPENDS "${_src}"
        DEPFILE "${_dep}"
        COMMENT "Building Hexagon DSP object ${_base}.o"
        VERBATIM
    )
    list(APPEND DSP_OBJECTS "${_obj}")
endforeach()

# Generate empty stub DSOs solely to record DT_NEEDED for firmware libc.so and libgcc.so
# (same pattern as oxstack/oxe npu/oxn/dsp/build-open-llvm.sh, MIT).
set(STUB_DIR "${CMAKE_CURRENT_BINARY_DIR}/stub_dso")
file(MAKE_DIRECTORY "${STUB_DIR}")
set(EMPTY_OBJ "${STUB_DIR}/empty.o")
add_custom_command(
    OUTPUT "${EMPTY_OBJ}"
    COMMAND "${HEX_MC}" -triple=hexagon "-mcpu=${HEX_CPU}" -filetype=obj /dev/null -o "${EMPTY_OBJ}"
    COMMENT "Generating empty Hexagon object for firmware DT_NEEDED stubs"
    VERBATIM
)

set(STUB_DSOS "")
foreach(_lib IN ITEMS libc.so libgcc.so)
    set(_stub "${STUB_DIR}/${_lib}")
    add_custom_command(
        OUTPUT "${_stub}"
        COMMAND "${HEX_LLD}" -shared -soname "${_lib}" "${EMPTY_OBJ}" -o "${_stub}"
        DEPENDS "${EMPTY_OBJ}"
        COMMENT "Generating empty DT_NEEDED stub ${_lib}"
        VERBATIM
    )
    list(APPEND STUB_DSOS "${_stub}")
endforeach()

set(DSP_SONAME "libggml-htp-${DSP_VERSION}.so")
set(DSP_RAW_SO "${CMAKE_CURRENT_BINARY_DIR}/${DSP_SONAME}.unswiv")
set(DSP_OUT_SO "${CMAKE_CURRENT_BINARY_DIR}/${DSP_SONAME}")

add_custom_command(
    OUTPUT "${DSP_RAW_SO}"
    COMMAND "${HEX_LLD}"
        -shared
        -soname "${DSP_SONAME}"
        --hash-style=sysv
        --gc-sections
        -Bsymbolic
        --version-script "${EXPORTS_MAP}"
        -T "${LINKER_SCRIPT}"
        -z nognustack
        -z norelro
        -z max-page-size=4096
        -z common-page-size=4096
        --allow-shlib-undefined
        -o "${DSP_RAW_SO}"
        ${DSP_OBJECTS}
        --no-as-needed ${STUB_DSOS}
    DEPENDS ${DSP_OBJECTS} ${STUB_DSOS} "${LINKER_SCRIPT}" "${EXPORTS_MAP}"
    COMMENT "Linking ${DSP_SONAME}"
    VERBATIM
)

add_custom_command(
    OUTPUT "${DSP_OUT_SO}"
    COMMAND "${Python3_EXECUTABLE}" -I "${SWIV_PY}" -i "${DSP_RAW_SO}" -o "${DSP_OUT_SO}"
    COMMAND "${Python3_EXECUTABLE}" -I "${CHECK_ELF_PY}"
        --so "${DSP_OUT_SO}"
        --allowlist "${ALLOWLIST_FILE}"
        --soname "${DSP_SONAME}"
        --export htp_iface_skel_handle_invoke
        --arch-flag "${HEX_ARCH_FLAG}"
    DEPENDS "${DSP_RAW_SO}" "${SWIV_PY}" "${CHECK_ELF_PY}" "${ALLOWLIST_FILE}"
    COMMENT "Adding SWIV section and verifying ELF/exports/imports for ${DSP_SONAME}"
    VERBATIM
)

add_custom_target(ggml-htp-dsp ALL DEPENDS "${DSP_OUT_SO}")
