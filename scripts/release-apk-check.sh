#!/bin/bash
# Verifies that a consuming Android app's release APK packages Roar properly:
#   - Required arm64-v8a unified library: libroar.so
#   - Multi-gen Hexagon DSP assets assets/dsp/libroar_dsp_skel_v{73,75,79}.so match their .sha256 sidecars
#     and have ELF e_machine=164 (with --no-hexagon, all assets/dsp/ entries must be absent)
#   - Every lib/**/*.so entry is compressed (expo.useLegacyPackaging=true)
#   - Every 64-bit Roar library (lib/arm64-v8a/libroar.so, lib/x86_64/libroar.so) has PT_LOAD alignment >= 16384
#   - No forbidden proprietary/legacy files anywhere in the APK (libQnn*.so, libonnxruntime*.so, libroar_npu.so, or their notices)
#   - No retired legacy libraries (libroar_vulkan.so, libroar_hexagon.so, libroar_opencl.so, libggml-htp*.so)
#   - No leaked driver stubs or DSP binaries under lib/ (libvulkan.so, libOpenCL.so, libcdsprpc.so, libggml-htp*.so, libroar_dsp_skel*.so)
#   - APK stays under MAX_MB (default 100 MB, override via MAX_MB=...)
#
# Usage: scripts/release-apk-check.sh [--no-hexagon] <path/to/app-release.apk>
set -euo pipefail

HEXAGON=1
APK=""
while [ "$#" -gt 0 ]; do
  case "$1" in
    --no-hexagon)
      HEXAGON=0
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--no-hexagon] <path/to/app-release.apk>"
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      echo "Usage: $0 [--no-hexagon] <path/to/app-release.apk>" >&2
      exit 1
      ;;
    *)
      if [ -n "${APK}" ]; then
        echo "Unexpected argument: $1" >&2
        echo "Usage: $0 [--no-hexagon] <path/to/app-release.apk>" >&2
        exit 1
      fi
      APK="$1"
      shift
      ;;
  esac
done

[ -n "${APK}" ] && [ -f "${APK}" ] || { echo "Usage: $0 [--no-hexagon] <path/to/app-release.apk>" >&2; exit 1; }

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK:?}"' EXIT

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print tolower($1)}'
  else
    shasum -a 256 "$1" | awk '{print tolower($1)}'
  fi
}

check_elf() {
  local mode="$1"
  local file="$2"
  local label="$3"
  if command -v python3 >/dev/null 2>&1; then
    python3 - "$mode" "$file" "$label" <<'PY'
import struct, sys

mode, path, label = sys.argv[1], sys.argv[2], sys.argv[3]
with open(path, "rb") as f:
    data = f.read()

if len(data) < 20 or data[:4] != b"\x7fELF":
    sys.stderr.write(f"release APK: {label} is not a valid ELF file\n")
    sys.exit(1)

ei_class, ei_data = data[4], data[5]
if ei_data == 1:
    endian = "<"
elif ei_data == 2:
    endian = ">"
else:
    sys.stderr.write(f"release APK: {label} has invalid ELF endianness ({ei_data})\n")
    sys.exit(1)

if mode == "hexagon":
    e_machine = struct.unpack_from(endian + "H", data, 18)[0]
    if e_machine != 164:
        sys.stderr.write(f"release APK: {label} has ELF e_machine={e_machine}, expected 164 (Hexagon)\n")
        sys.exit(1)
    sys.exit(0)

if mode == "align16k":
    if ei_class != 2 or len(data) < 64:
        sys.stderr.write(f"release APK: {label} is not a 64-bit ELF file\n")
        sys.exit(1)
    e_phoff = struct.unpack_from(endian + "Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from(endian + "HH", data, 54)
    if e_phentsize < 56 or e_phnum == 0:
        sys.stderr.write(f"release APK: {label} has invalid ELF program headers\n")
        sys.exit(1)
    loads = 0
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if off + 56 > len(data):
            sys.stderr.write(f"release APK: {label} has truncated ELF program header {i}\n")
            sys.exit(1)
        p_type = struct.unpack_from(endian + "I", data, off)[0]
        if p_type == 1:  # PT_LOAD
            loads += 1
            p_align = struct.unpack_from(endian + "Q", data, off + 48)[0]
            if p_align < 16384:
                sys.stderr.write(f"release APK: {label} PT_LOAD segment {i} has alignment {p_align}, expected >= 16384\n")
                sys.exit(1)
    if loads == 0:
        sys.stderr.write(f"release APK: {label} has no PT_LOAD segments\n")
        sys.exit(1)
    sys.exit(0)

sys.stderr.write(f"unknown check_elf mode: {mode}\n")
sys.exit(1)
PY
  elif command -v node >/dev/null 2>&1; then
    node - "$mode" "$file" "$label" <<'JS'
const fs = require("node:fs");
const [mode, file, label] = process.argv.slice(2);
const buf = fs.readFileSync(file);
if (buf.length < 20 || buf[0] !== 0x7f || buf[1] !== 0x45 || buf[2] !== 0x4c || buf[3] !== 0x46) {
  console.error(`release APK: ${label} is not a valid ELF file`);
  process.exit(1);
}
const eiClass = buf[4];
const eiData = buf[5];
if (eiData !== 1 && eiData !== 2) {
  console.error(`release APK: ${label} has invalid ELF endianness (${eiData})`);
  process.exit(1);
}
const le = eiData === 1;
const u16 = (o) => (le ? buf.readUInt16LE(o) : buf.readUInt16BE(o));
const u32 = (o) => (le ? buf.readUInt32LE(o) : buf.readUInt32BE(o));
const u64 = (o) => Number(le ? buf.readBigUInt64LE(o) : buf.readBigUInt64BE(o));

if (mode === "hexagon") {
  const eMachine = u16(18);
  if (eMachine !== 164) {
    console.error(`release APK: ${label} has ELF e_machine=${eMachine}, expected 164 (Hexagon)`);
    process.exit(1);
  }
  process.exit(0);
}

if (mode === "align16k") {
  if (eiClass !== 2 || buf.length < 64) {
    console.error(`release APK: ${label} is not a 64-bit ELF file`);
    process.exit(1);
  }
  const ePhoff = u64(32);
  const ePhentsize = u16(54);
  const ePhnum = u16(56);
  if (ePhentsize < 56 || ePhnum === 0) {
    console.error(`release APK: ${label} has invalid ELF program headers`);
    process.exit(1);
  }
  let loads = 0;
  for (let i = 0; i < ePhnum; i++) {
    const off = ePhoff + i * ePhentsize;
    if (off + 56 > buf.length) {
      console.error(`release APK: ${label} has truncated ELF program header ${i}`);
      process.exit(1);
    }
    if (u32(off) === 1) {
      loads++;
      const pAlign = u64(off + 48);
      if (pAlign < 16384) {
        console.error(`release APK: ${label} PT_LOAD segment ${i} has alignment ${pAlign}, expected >= 16384`);
        process.exit(1);
      }
    }
  }
  if (loads === 0) {
    console.error(`release APK: ${label} has no PT_LOAD segments`);
    process.exit(1);
  }
  process.exit(0);
}
console.error(`unknown check_elf mode: ${mode}`);
process.exit(1);
JS
  else
    echo "release APK check requires python3 or node to inspect ELF headers" >&2
    exit 1
  fi
}

ENTRIES="${WORK}/entries.txt"
unzip -Z1 "${APK}" > "${ENTRIES}" || { echo "release APK is not a valid ZIP archive: ${APK}" >&2; exit 1; }

has_entry() {
  grep -Fxq "$1" "${ENTRIES}"
}

# 1. Forbid proprietary QNN, ONNX Runtime, libroar_npu.so, and their notices anywhere in the APK.
FORBIDDEN="$(grep -iE '(^|/)(libQnn[^/]*\.so|libonnxruntime[^/]*\.so|libroar_npu\.so)$|((qnn|onnxruntime).*notice|notice.*(qnn|onnxruntime))' "${ENTRIES}" || true)"
if [ -n "${FORBIDDEN}" ]; then
  echo "release APK contains forbidden QNN/ONNX Runtime/roar_npu files:" >&2
  echo "${FORBIDDEN}" | head -5 >&2
  exit 1
fi

# Forbid retired legacy libraries (libroar_vulkan.so, libroar_hexagon.so, libroar_opencl.so, libggml-htp*.so) anywhere in the APK.
RETIRED_OPENCL="$(grep -iE '(^|/)libroar_opencl\.so$' "${ENTRIES}" || true)"
if [ -n "${RETIRED_OPENCL}" ]; then
  echo "release APK packages retired OpenCL library libroar_opencl.so (must not be included):" >&2
  echo "${RETIRED_OPENCL}" | head -5 >&2
  exit 1
fi

RETIRED_LEGACY="$(grep -iE '(^|/)(libroar_vulkan\.so|libroar_hexagon\.so|libggml-htp[^/]*\.so)$' "${ENTRIES}" || true)"
if [ -n "${RETIRED_LEGACY}" ]; then
  echo "release APK packages retired legacy native/DSP library (must not be included):" >&2
  echo "${RETIRED_LEGACY}" | head -5 >&2
  exit 1
fi

# Forbid vendor/system driver stubs and DSP binaries under lib/ (jniLibs) in both modes.
# (Host apps like React Native / Hermes legitimately ship libc++_shared.so; Roar's AAR forbids it in verify-aar.sh.)
LEAKED_LIBS="$(grep -E '^lib/[^/]+/(libvulkan\.so|libOpenCL\.so|libcdsprpc\.so|libggml-htp[^/]*\.so|libroar_dsp_skel[^/]*\.so)$' "${ENTRIES}" || true)"
if [ -n "${LEAKED_LIBS}" ]; then
  echo "release APK packages forbidden stub or DSP libraries under lib/:" >&2
  echo "${LEAKED_LIBS}" | head -5 >&2
  exit 1
fi

# 2. Native libraries must be compressed (expo.useLegacyPackaging=true).
STORED="$(unzip -v "${APK}" | awk '$NF ~ /^lib\/.*\.so$/ && $2 == "Stored" { print "  " $NF }')"
if [ -n "${STORED}" ]; then
  echo "release APK stores $(echo "${STORED}" | wc -l | tr -d '[:space:]') native libraries uncompressed, e.g.:" >&2
  echo "${STORED}" | head -3 >&2
  echo "Ensure expo.useLegacyPackaging=true (Roar Expo plugin) or packaging.jniLibs.useLegacyPackaging=true is enabled" >&2
  exit 1
fi

# 3. Required unified arm64-v8a library and multi-gen Hexagon DSP asset checks.
has_entry "lib/arm64-v8a/libroar.so" || { echo "release APK is missing lib/arm64-v8a/libroar.so" >&2; exit 1; }

if [ "${HEXAGON}" -eq 1 ]; then
  for arch in v73 v75 v79; do
    skel="assets/dsp/libroar_dsp_skel_${arch}.so"
    sha="${skel}.sha256"
    has_entry "${skel}" || { echo "release APK is missing ${skel}" >&2; exit 1; }
    has_entry "${sha}" || { echo "release APK is missing ${sha}" >&2; exit 1; }

    unzip -p "${APK}" "${skel}" > "${WORK}/dsp_${arch}.so"
    unzip -p "${APK}" "${sha}" > "${WORK}/dsp_${arch}.sha256"
    WANT_HASH="$(tr -d '\r\n' < "${WORK}/dsp_${arch}.sha256")"
    if ! [[ "${WANT_HASH}" =~ ^[0-9a-f]{64}$ ]]; then
      echo "release APK has invalid SHA-256 file ${sha} (expected bare 64 lowercase hex chars)" >&2
      exit 1
    fi
    GOT_HASH="$(sha256_file "${WORK}/dsp_${arch}.so")"
    if [ "${GOT_HASH}" != "${WANT_HASH}" ]; then
      echo "release APK has mismatched DSP hash for ${skel} (got ${GOT_HASH}, want ${WANT_HASH})" >&2
      exit 1
    fi
    check_elf hexagon "${WORK}/dsp_${arch}.so" "${skel}"
  done
else
  HEX_FOUND="$(grep -E '^assets/dsp/' "${ENTRIES}" || true)"
  if [ -n "${HEX_FOUND}" ]; then
    echo "release APK built with --no-hexagon still contains Hexagon files:" >&2
    echo "${HEX_FOUND}" | head -5 >&2
    exit 1
  fi
fi

# 4. Every 64-bit Roar native library must have PT_LOAD segments aligned >= 16384 (16 KB page-size ready).
while IFS= read -r lib; do
  [ -n "${lib}" ] || continue
  unzip -p "${APK}" "${lib}" > "${WORK}/roar.so"
  check_elf align16k "${WORK}/roar.so" "${lib}"
done < <(grep -E '^lib/(arm64-v8a|x86_64)/libroar.*\.so$' "${ENTRIES}" || true)

# 5. APK size limit.
MAX_MB="${MAX_MB:-100}"
SIZE_BYTES="$(wc -c < "${APK}" | tr -d '[:space:]')"
MAX_BYTES=$(( MAX_MB * 1048576 ))
SIZE_MB=$(( SIZE_BYTES / 1048576 ))
if [ "${SIZE_BYTES}" -gt "${MAX_BYTES}" ]; then
  echo "release APK is ${SIZE_MB} MB (${SIZE_BYTES} bytes), over ${MAX_MB} MB (override with MAX_MB=... if intentional)" >&2
  exit 1
fi

MODE_DESC="Hexagon NPU + Vulkan GPU + CPU"
[ "${HEXAGON}" -eq 0 ] && MODE_DESC="Vulkan GPU + CPU (--no-hexagon)"
echo "roar release APK check passed: ${MODE_DESC}, 16 KB aligned, native libraries compressed (${SIZE_MB} MB)"
