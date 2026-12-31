#!/usr/bin/env bash
# Verifies that a Roar Android AAR meets all packaging, ABI, ELF, alignment,
# export, manifest, ProGuard, attribution, and zero-SDK invariants.
#
# Usage: scripts/verify-aar.sh [--no-hexagon] [--header <path>] [--self-test] <path-to-aar>
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/lib/cli.sh"
HEADER_PATH="${ROOT_DIR}/core/include/roar.h"
HEXAGON=1
SELF_TEST=0
AAR_PATH=""

usage() {
  cat <<EOF
Usage: $(basename "$0") [--no-hexagon] [--header <path>] [--self-test] <path-to-aar>

Verifies a Roar Android AAR against all release invariants:
  1. Zero forbidden proprietary/legacy entries in AAR and classes.jar
     (QNN, ONNX Runtime, roar_npu, Qualcomm AI Hub, SNPE, LiteRT, vendor notices)
  2. Zero leaked driver stubs, retired legacy libraries, or DSP/STL libraries under jni/
     (libvulkan.so, libOpenCL.so, libcdsprpc.so, libroar_vulkan.so, libroar_hexagon.so,
      libroar_opencl.so, libggml-htp*.so, libc++_shared.so)
  3. jni/ contains only supported ABIs (arm64-v8a, x86_64) and zero ELF32 binaries
  4. Required arm64-v8a ELF64 AArch64 library: unified libroar.so
  5. Required x86_64 ELF64 x86-64 library: unified libroar.so
  6. Both libroar.so libraries have PT_LOAD alignment >= 16384, DT_NEEDED subset of
     {libandroid.so, liblog.so, libm.so, libdl.so, libc.so}, zero forbidden imports
     (fork/execlp/execve/prctl/system; dlopen is allowlisted at source level),
     no libc++_shared.so dependency, and no build-machine path leaks
  7. All 3 Hexagon DSP skeletons assets/dsp/libroar_dsp_skel_v{73,75,79}.so + .sha256
     are valid ELF32 Hexagon (e_machine=164) with matching hash and zero build-machine
     path leaks (or zero assets/dsp/ entries with --no-hexagon)
  8. AndroidManifest.xml declares libcdsprpc.so with required="false" and does not
     declare retired libOpenCL.so
  9. proguard.txt keeps Core, NativeLogBridge, NativeHardwareBridge, and
     TranscribeListener (and does not keep retired SpeechOpencl/SpeechCpu/SpeechVulkan/SpeechHexagon)
 10. classes.jar present and contains non-empty META-INF/roar/{LICENSE,NOTICE,LICENSES.md}
 11. Both libroar.so libraries export exactly the roar_* functions from roar.h plus
     JNI symbols

Options:
  --no-hexagon        Verify a CPU + Vulkan only AAR (Hexagon files must be absent)
  --header <path>     Path to roar.h (default: <repo>/core/include/roar.h)
  --self-test         Verify <path-to-aar>, then tamper copies for each rule and assert
                      each copy is rejected for the expected reason
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-hexagon)
      HEXAGON=0
      shift
      ;;
    --header)
      require_opt_arg "$1" "$#"
      HEADER_PATH="$2"
      shift 2
      ;;
    --self-test)
      SELF_TEST=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
    *)
      if [[ -n "${AAR_PATH}" ]]; then
        echo "ERROR: Unexpected extra argument: $1" >&2
        usage >&2
        exit 1
      fi
      AAR_PATH="$1"
      shift
      ;;
  esac
done

if [[ -z "${AAR_PATH}" ]]; then
  echo "ERROR: Missing <path-to-aar>" >&2
  usage >&2
  exit 1
fi
if [[ ! -f "${AAR_PATH}" ]]; then
  echo "ERROR: AAR not found: ${AAR_PATH}" >&2
  exit 1
fi
if [[ ! -f "${HEADER_PATH}" ]]; then
  echo "ERROR: Header not found: ${HEADER_PATH}" >&2
  exit 1
fi

run_verify() {
  local target_aar="$1"
  python3 -B "${ROOT_DIR}/scripts/verify-aar/verify.py" "${target_aar}" "${HEADER_PATH}" "${HEXAGON}"
}

# Always verify the input AAR first.
run_verify "${AAR_PATH}"

if [[ "${SELF_TEST}" -eq 1 ]]; then
  echo ""
  echo "=== Running verify-aar.sh --self-test against tampered copies ==="
  TMP_DIR="$(mktemp -d)"
  trap 'rm -rf "${TMP_DIR}"' EXIT

  python3 -B "${ROOT_DIR}/scripts/verify-aar/self_test.py" \
    "${AAR_PATH}" "${HEADER_PATH}" "${HEXAGON}" "${TMP_DIR}" "$0"
fi
