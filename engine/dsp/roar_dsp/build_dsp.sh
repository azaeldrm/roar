#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# Builds libroar_dsp_skel_v{73,75,79}.so using pinned upstream LLVM Hexagon toolchain,
# links against v75.ld + exports.map + empty libc.so/libgcc.so stubs, strips debug
# symbols, verifies ELF hygiene via check_dsp_elf.py, and writes .sha256 sidecar.
#
# Usage:
#   build_dsp.sh [--arch v73|v75|v79] [--out <dir>] [--src <file.c>] [--fastrpc-inc <dir>]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
COMMON_ROOT="$(git -C "${REPO_ROOT}" rev-parse --git-common-dir 2>/dev/null || true)"
if [[ -n "${COMMON_ROOT}" ]]; then
    COMMON_ROOT="$(cd "${REPO_ROOT}" && cd "${COMMON_ROOT}/.." && pwd)"
else
    COMMON_ROOT="${REPO_ROOT}"
fi
ARCH="v75"
OUT_DIR=""
SRC_FILE="${SCRIPT_DIR}/roar_dsp_skel.c"
FASTRPC_INC=""
TOOLCHAIN="${ROAR_HEXAGON_TOOLCHAIN:-}"
if [[ -z "${TOOLCHAIN}" ]]; then
    for cand in \
        "${REPO_ROOT}/.local/toolchain/llvm-hmx/build" \
        "${COMMON_ROOT}/.local/toolchain/llvm-hmx/build"; do
        if [[ -x "${cand}/bin/clang" ]]; then
            TOOLCHAIN="${cand}"
            break
        fi
    done
fi

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)        ARCH="$2"; shift 2 ;;
        --out)         OUT_DIR="$2"; shift 2 ;;
        --src)         SRC_FILE="$2"; shift 2 ;;
        --fastrpc-inc) FASTRPC_INC="$2"; shift 2 ;;
        --toolchain)   TOOLCHAIN="$2"; shift 2 ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

case "${ARCH}" in
    v73) ARCH_FLAG="0x73" ;;
    v75) ARCH_FLAG="0x75" ;;
    v79) ARCH_FLAG="0x79" ;;
    *) echo "Unsupported arch: ${ARCH} (expected v73, v75, or v79)" >&2; exit 2 ;;
esac

if [[ -z "${OUT_DIR}" ]]; then
    OUT_DIR="${SCRIPT_DIR}/build/${ARCH}"
fi
mkdir -p "${OUT_DIR}"

if [[ -z "${FASTRPC_INC}" ]]; then
    for cand in \
        "${SCRIPT_DIR}/include" \
        "${COMMON_ROOT}/.local/hmx-dev/src/fastrpc/inc"; do
        if [[ -f "${cand}/AEEStdErr.h" ]]; then
            FASTRPC_INC="${cand}"
            break
        fi
    done
fi
if [[ -z "${FASTRPC_INC}" || ! -f "${FASTRPC_INC}/AEEStdErr.h" ]]; then
    echo "FastRPC include dir with AEEStdErr.h not found (pass --fastrpc-inc <dir>)" >&2
    exit 1
fi

HEX_CLANG="${TOOLCHAIN}/bin/clang"
HEX_LLD="${TOOLCHAIN}/bin/ld.lld"
HEX_MC="${TOOLCHAIN}/bin/llvm-mc"
for tool in "${HEX_CLANG}" "${HEX_LLD}" "${HEX_MC}"; do
    if [[ ! -x "${tool}" ]]; then
        echo "Missing Hexagon LLVM tool: ${tool}" >&2
        exit 1
    fi
done

if [[ ! -f "${SRC_FILE}" ]]; then
    echo "Source file not found: ${SRC_FILE}" >&2
    exit 1
fi

RESOURCE_DIR="$("${HEX_CLANG}" -print-resource-dir)"
CPU="hexagon${ARCH}"
SONAME="libroar_dsp_skel_${ARCH}.so"
OBJ_FILE="${OUT_DIR}/roar_dsp_skel_${ARCH}.o"
RAW_SO="${OUT_DIR}/${SONAME}.raw"
OUT_SO="${OUT_DIR}/${SONAME}"
STUB_DIR="${OUT_DIR}/stub_dso"
mkdir -p "${STUB_DIR}"

# Build empty DT_NEEDED stub DSOs for firmware libc.so and libgcc.so.
EMPTY_OBJ="${STUB_DIR}/empty.o"
"${HEX_MC}" -triple=hexagon "-mcpu=${CPU}" -filetype=obj /dev/null -o "${EMPTY_OBJ}"
"${HEX_LLD}" -shared -soname libc.so "${EMPTY_OBJ}" -o "${STUB_DIR}/libc.so"
"${HEX_LLD}" -shared -soname libgcc.so "${EMPTY_OBJ}" -o "${STUB_DIR}/libgcc.so"

EXTRA_CFLAGS=()
if [[ -n "${ROAR_DSP_EXTRA_CFLAGS:-}" ]]; then
    # shellcheck disable=SC2206
    EXTRA_CFLAGS=(${ROAR_DSP_EXTRA_CFLAGS})
fi

# Compile single translation unit with strict path prefix stripping (zero host path leaks).
"${HEX_CLANG}" \
    --target=hexagon-unknown-unknown-elf \
    "-mcpu=${CPU}" \
    "-mhvx=${ARCH}" \
    -mhvx-length=128b \
    -mhmx \
    -O3 \
    -G0 \
    -fPIC \
    -fvisibility=hidden \
    -fno-math-errno \
    -fno-trapping-math \
    -ffinite-math-only \
    -fno-strict-aliasing \
    -fno-stack-protector \
    -ffunction-sections \
    -fdata-sections \
    -ffreestanding \
    -nostdinc \
    -Wall -Wextra -Wno-unused-function -Werror \
    "${EXTRA_CFLAGS[@]}" \
    "-ffile-prefix-map=${COMMON_ROOT}=roar" \
    "-ffile-prefix-map=${REPO_ROOT}=roar" \
    "-ffile-prefix-map=${HOME:-/nonexistent}=u" \
    "-ffile-prefix-map=${SCRIPT_DIR}=roar_dsp" \
    "-ffile-prefix-map=${FASTRPC_INC}=fastrpc_inc" \
    "-ffile-prefix-map=${TOOLCHAIN}=llvm" \
    -isystem "${RESOURCE_DIR}/include" \
    -isystem "${SCRIPT_DIR}/include" \
    -isystem "${FASTRPC_INC}" \
    "-I${SCRIPT_DIR}" \
    -c "${SRC_FILE}" \
    -o "${OBJ_FILE}"

# Link against v75.ld, exports.map, and empty firmware DT_NEEDED stubs; strip debug sections.
"${HEX_LLD}" \
    -shared \
    -soname "${SONAME}" \
    --hash-style=sysv \
    --gc-sections \
    -Bsymbolic \
    --strip-all \
    --version-script "${SCRIPT_DIR}/exports.map" \
    -T "${SCRIPT_DIR}/v75.ld" \
    -z nognustack \
    -z norelro \
    -z max-page-size=4096 \
    -z common-page-size=4096 \
    --allow-shlib-undefined \
    -o "${OUT_SO}" \
    "${OBJ_FILE}" \
    --no-as-needed "${STUB_DIR}/libc.so" "${STUB_DIR}/libgcc.so"

# Verify ELF structure, exports, import allowlist, and zero host path leaks.
python3 -I "${SCRIPT_DIR}/check_dsp_elf.py" \
    --so "${OUT_SO}" \
    --allowlist "${SCRIPT_DIR}/imports-allowlist.txt" \
    --soname "${SONAME}" \
    --export roar_dsp_skel_handle_invoke \
    --arch-flag "${ARCH_FLAG}"

(cd "${OUT_DIR}" && sha256sum "${SONAME}" | awk '{print tolower($1)}' > "${SONAME}.sha256")
echo "BUILT: ${OUT_SO}"
cat "${OUT_SO}.sha256"
