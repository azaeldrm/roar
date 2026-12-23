#!/usr/bin/env bash
# Packages prebuilt Roar Android release artifacts without rebuilding native code:
#   - roar-android-<ver>.aar
#   - roar-android-<ver>-maven.zip
#   - roar-native-android-<ver>.tar.gz
#   - roar-<ver>.tgz
#   - SHA256SUMS.txt
#
# Usage: scripts/package-release.sh --version <ver> --aar <path> --maven-zip <path> --out <dir> [--no-verify]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

VERSION=""
AAR_PATH=""
MAVEN_ZIP_PATH=""
OUT_DIR=""
NO_VERIFY=0

usage() {
  cat <<EOF
Usage: $(basename "$0") --version <ver> --aar <path> --maven-zip <path> --out <dir> [--no-verify]

Packages prebuilt Roar release artifacts (no native compilation), validates all
archives by re-reading them after packing, and writes SHA256SUMS.txt.

Required options:
  --version <ver>       Release version label (e.g. v0.2.0 or 0.2.0; valid semver
                        after stripping at most one leading 'v')
  --aar <path>          Path to prebuilt Android release AAR
  --maven-zip <path>    Path to prebuilt local Maven repository zip
  --out <dir>           Output directory for packaged release artifacts

Optional options:
  --no-verify           Skip running scripts/verify-aar.sh before packaging
  -h, --help            Show this help message

Outputs written to --out:
  roar-android-<ver>.aar
  roar-android-<ver>-maven.zip
  roar-native-android-<ver>.tar.gz
  roar-<ver>.tgz
  SHA256SUMS.txt
EOF
}

require_opt_arg() {
  local opt="$1"
  local remaining="$2"
  if [[ "${remaining}" -lt 2 ]]; then
    echo "ERROR: Option ${opt} requires a value." >&2
    usage >&2
    exit 1
  fi
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      require_opt_arg "$1" "$#"
      VERSION="$2"
      shift 2
      ;;
    --aar)
      require_opt_arg "$1" "$#"
      AAR_PATH="$2"
      shift 2
      ;;
    --maven-zip)
      require_opt_arg "$1" "$#"
      MAVEN_ZIP_PATH="$2"
      shift 2
      ;;
    --out)
      require_opt_arg "$1" "$#"
      OUT_DIR="$2"
      shift 2
      ;;
    --no-verify)
      NO_VERIFY=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

missing_args=0
for pair in \
  "--version:${VERSION}" \
  "--aar:${AAR_PATH}" \
  "--maven-zip:${MAVEN_ZIP_PATH}" \
  "--out:${OUT_DIR}"; do
  opt_name="${pair%%:*}"
  opt_val="${pair#*:}"
  if [[ -z "${opt_val}" ]]; then
    echo "ERROR: Missing required option ${opt_name}" >&2
    missing_args=1
  fi
done
if [[ "${missing_args}" -ne 0 ]]; then
  usage >&2
  exit 1
fi

STRIPPED_VERSION="${VERSION#v}"
SEMVER_RE='^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-((0|[1-9][0-9]*|[0-9]*[a-zA-Z-][0-9a-zA-Z-]*)(\.(0|[1-9][0-9]*|[0-9]*[a-zA-Z-][0-9a-zA-Z-]*))*))?(\+([0-9a-zA-Z-]+(\.[0-9a-zA-Z-]+)*))?$'
if ! [[ "${STRIPPED_VERSION}" =~ ${SEMVER_RE} ]]; then
  echo "ERROR: Invalid --version '${VERSION}' (must be valid semver after stripping an optional single leading 'v')." >&2
  exit 1
fi

for req in \
  "${AAR_PATH}" \
  "${MAVEN_ZIP_PATH}" \
  "${ROOT_DIR}/core/include/roar.h" \
  "${ROOT_DIR}/LICENSE" \
  "${ROOT_DIR}/NOTICE" \
  "${ROOT_DIR}/LICENSES.md" \
  "${ROOT_DIR}/package.json"; do
  if [[ ! -f "${req}" ]]; then
    echo "ERROR: Required file not found: ${req}" >&2
    exit 1
  fi
done

TSC_BIN="${ROOT_DIR}/node_modules/typescript/bin/tsc"
if [[ ! -f "${TSC_BIN}" ]]; then
  echo "ERROR: TypeScript compiler not found at ${TSC_BIN}. Run 'npm ci' first." >&2
  exit 1
fi

AAR_ABS="$(cd "$(dirname "${AAR_PATH}")" && pwd)/$(basename "${AAR_PATH}")"
MAVEN_ZIP_ABS="$(cd "$(dirname "${MAVEN_ZIP_PATH}")" && pwd)/$(basename "${MAVEN_ZIP_PATH}")"

if [[ -n "${SOURCE_DATE_EPOCH:-}" ]]; then
  if ! [[ "${SOURCE_DATE_EPOCH}" =~ ^[0-9]+$ ]]; then
    echo "ERROR: SOURCE_DATE_EPOCH must be a non-negative integer (got '${SOURCE_DATE_EPOCH}')" >&2
    exit 1
  fi
  TAR_EPOCH="${SOURCE_DATE_EPOCH}"
else
  TAR_EPOCH="$(git -C "${ROOT_DIR}" log -1 --format=%ct 2>/dev/null || true)"
  if ! [[ "${TAR_EPOCH}" =~ ^[0-9]+$ ]]; then
    TAR_EPOCH="0"
  fi
fi

# 1. Verify the input AAR (unless --no-verify).
if [[ "${NO_VERIFY}" -eq 1 ]]; then
  echo "WARNING: --no-verify set; skipping scripts/verify-aar.sh"
else
  echo "=== Verifying input AAR ==="
  "${ROOT_DIR}/scripts/verify-aar.sh" "${AAR_ABS}"
fi

# 2. Verify that --maven-zip contains a byte-identical AAR under the stripped version directory.
echo "=== Checking Maven zip matches --aar and version ${STRIPPED_VERSION} ==="
python3 - "${AAR_ABS}" "${MAVEN_ZIP_ABS}" "${STRIPPED_VERSION}" <<'PY'
import sys
import zipfile

aar_path, maven_zip_path, ver = sys.argv[1], sys.argv[2], sys.argv[3]
prefix = "dev/azaeldrm/roar/roar-android/"
expected_aar = f"{prefix}{ver}/roar-android-{ver}.aar"
expected_pom = f"{prefix}{ver}/roar-android-{ver}.pom"

try:
    with zipfile.ZipFile(maven_zip_path, "r") as zf:
        names = zf.namelist()
        name_set = set(names)
        if expected_aar not in name_set:
            print(f"ERROR: Maven zip missing expected AAR entry: {expected_aar}", file=sys.stderr)
            sys.exit(1)
        if expected_pom not in name_set:
            print(f"ERROR: Maven zip missing expected POM entry: {expected_pom}", file=sys.stderr)
            sys.exit(1)

        # Ensure no mismatched version directory exists under dev/azaeldrm/roar/roar-android/.
        version_dirs = set()
        for n in names:
            if n.startswith(prefix):
                rest = n[len(prefix):]
                if "/" in rest:
                    version_dirs.add(rest.split("/", 1)[0])
        if version_dirs != {ver}:
            print(
                f"ERROR: Maven zip version directories {sorted(version_dirs)} do not match expected ['{ver}']",
                file=sys.stderr,
            )
            sys.exit(1)

        with open(aar_path, "rb") as f:
            aar_bytes = f.read()
        zip_aar_bytes = zf.read(expected_aar)
        if zip_aar_bytes != aar_bytes:
            print(
                f"ERROR: {expected_aar} inside Maven zip ({len(zip_aar_bytes)} bytes) is not byte-identical to --aar ({len(aar_bytes)} bytes)",
                file=sys.stderr,
            )
            sys.exit(1)
except (zipfile.BadZipFile, OSError) as exc:
    print(f"ERROR: Failed to read Maven zip {maven_zip_path}: {exc}", file=sys.stderr)
    sys.exit(1)

print(f"  OK: {expected_aar} is byte-identical to --aar")
PY

WORK_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "${WORK_DIR}"
}
trap cleanup EXIT

NATIVE_STAGE="${WORK_DIR}/native"
NPM_STAGE="${WORK_DIR}/npm-stage"
NPM_CACHE="${WORK_DIR}/npm-cache"
PACK_OUT="${WORK_DIR}/pack-out"
mkdir -p "${NATIVE_STAGE}" "${NPM_STAGE}" "${NPM_CACHE}" "${PACK_OUT}"

# 3. Extract prebuilt native libraries and Hexagon DSP asset from the verified AAR.
echo "=== Extracting prebuilt native libraries from AAR ==="
python3 - "${AAR_ABS}" "${NATIVE_STAGE}" <<'PY'
import os
import sys
import zipfile

aar_path, out_root = sys.argv[1], sys.argv[2]
mapping = [
    ("jni/arm64-v8a/libroar.so", "lib/arm64-v8a/libroar.so", 0o755),
    ("jni/arm64-v8a/libroar_vulkan.so", "lib/arm64-v8a/libroar_vulkan.so", 0o755),
    ("jni/arm64-v8a/libroar_opencl.so", "lib/arm64-v8a/libroar_opencl.so", 0o755),
    ("jni/arm64-v8a/libroar_hexagon.so", "lib/arm64-v8a/libroar_hexagon.so", 0o755),
    ("jni/x86_64/libroar.so", "lib/x86_64/libroar.so", 0o755),
    ("assets/dsp/libggml-htp-v75.so", "dsp/libggml-htp-v75.so", 0o755),
    ("assets/dsp/libggml-htp-v75.so.sha256", "dsp/libggml-htp-v75.so.sha256", 0o644),
]

with zipfile.ZipFile(aar_path, "r") as zf:
    names = set(zf.namelist())
    missing = [src for src, _, _ in mapping if src not in names]
    if missing:
        print(f"ERROR: AAR is missing required native files for packaging: {missing}", file=sys.stderr)
        sys.exit(1)
    for src, dst_rel, mode in mapping:
        dst = os.path.join(out_root, dst_rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        with open(dst, "wb") as f:
            f.write(zf.read(src))
        os.chmod(dst, mode)
PY

mkdir -p "${NATIVE_STAGE}/include"
cp -f "${ROOT_DIR}/core/include/roar.h" "${NATIVE_STAGE}/include/roar.h"
cp -f "${ROOT_DIR}/LICENSE" "${NATIVE_STAGE}/LICENSE"
cp -f "${ROOT_DIR}/NOTICE" "${NATIVE_STAGE}/NOTICE"
cp -f "${ROOT_DIR}/LICENSES.md" "${NATIVE_STAGE}/LICENSES.md"
chmod 0644 \
  "${NATIVE_STAGE}/include/roar.h" \
  "${NATIVE_STAGE}/LICENSE" \
  "${NATIVE_STAGE}/NOTICE" \
  "${NATIVE_STAGE}/LICENSES.md"

cat > "${NATIVE_STAGE}/README-native.txt" <<EOF
Roar Native Android Bundle (${VERSION})
=======================================

Minimum Android API level: minSdk 31 (Android 12)

Contents
--------
  lib/arm64-v8a/libroar.so          ELF64 AArch64 C ABI CPU engine + JNI (Core, SpeechCpu)
  lib/arm64-v8a/libroar_vulkan.so   ELF64 AArch64 C ABI Vulkan GPU + CPU engine + JNI (SpeechVulkan)
  lib/arm64-v8a/libroar_opencl.so   ELF64 AArch64 JNI-only library for Adreno OpenCL GPU (SpeechOpencl)
  lib/arm64-v8a/libroar_hexagon.so  ELF64 AArch64 C ABI Hexagon v75 NPU + Vulkan GPU + CPU engine + JNI (SpeechHexagon)
  lib/x86_64/libroar.so             ELF64 x86-64 C ABI CPU engine + JNI (Android emulators)
  dsp/libggml-htp-v75.so            ELF32 Hexagon v75 DSP library (assets/dsp/, never jniLibs)
  dsp/libggml-htp-v75.so.sha256     SHA-256 checksum for dsp/libggml-htp-v75.so
  include/roar.h                    Roar C ABI header (extern "C", zero exceptions)
  LICENSE                           MIT license for Roar
  NOTICE                            Third-party attributions and pinned upstream hashes
  LICENSES.md                       Full third-party license texts
  README-native.txt                 This file

Which Library to Link (Link Exactly ONE)
----------------------------------------
Three libraries export the full roar_* C ABI declared in include/roar.h (with
internal symbol binding via -Bsymbolic). Link EXACTLY ONE of them into your
binary — do not link two roar_* libraries together:

  1. lib/<abi>/libroar.so (arm64-v8a, x86_64) — CPU engine.
     Needs: only standard Android NDK libraries (libandroid.so, liblog.so,
     libm.so, libdl.so, libc.so).

  2. lib/arm64-v8a/libroar_vulkan.so — Vulkan GPU + CPU engine.
     Needs: Android's system libvulkan.so (public NDK library; no
     <uses-native-library> needed, and NEVER package libvulkan.so). Set
     ep.pipeline_cache_dir to a writable app cache folder so warm loads reuse
     compiled Vulkan pipelines.

  3. lib/arm64-v8a/libroar_hexagon.so — Hexagon v75 NPU + Vulkan GPU + CPU
     engine (no OpenCL).
     Needs:
       - Android's system libvulkan.so (never packaged)
       - The device's libcdsprpc.so: declare
         <uses-native-library android:name="libcdsprpc.so" android:required="false" />
         in AndroidManifest.xml (never package libcdsprpc.so)
       - dsp/libggml-htp-v75.so extracted to an app-private directory (never in
         jniLibs/, verified against dsp/libggml-htp-v75.so.sha256) and passed
         in ep.dsp_lib_dir
       - ep.pipeline_cache_dir set to a writable app cache folder

  Note: lib/arm64-v8a/libroar_opencl.so exports only JNI symbols (SpeechOpencl)
  for Roar's Kotlin/Android API and cannot be linked from C/C++.

Linking from C / C++ (CMake)
----------------------------
Extract this archive into a directory (for example ROAR_NATIVE_DIR) and import
EXACTLY ONE library (for example libroar_vulkan.so or libroar_hexagon.so on
arm64-v8a, and libroar.so on x86_64):

  if(ANDROID_ABI STREQUAL "arm64-v8a")
    set(ROAR_LIB "\${ROAR_NATIVE_DIR}/lib/arm64-v8a/libroar_vulkan.so")
    # Or libroar_hexagon.so (NPU + Vulkan + CPU) or libroar.so (CPU only).
  else()
    set(ROAR_LIB "\${ROAR_NATIVE_DIR}/lib/\${ANDROID_ABI}/libroar.so")
  endif()

  add_library(roar SHARED IMPORTED)
  set_target_properties(roar PROPERTIES
    IMPORTED_LOCATION "\${ROAR_LIB}"
    INTERFACE_INCLUDE_DIRECTORIES "\${ROAR_NATIVE_DIR}/include"
  )
  target_link_libraries(your_target PRIVATE roar)

Package that single chosen library in your APK's jniLibs/\${ANDROID_ABI}/ and
require minSdk 31 or higher. Do NOT place dsp/libggml-htp-v75.so inside jniLibs/
and do NOT package libvulkan.so, libOpenCL.so, or libcdsprpc.so.

C Example (Vulkan and Hexagon)
------------------------------
  #include "roar.h"
  #include <stdio.h>

  int transcribe_pcm(const char *model_path, const char *cache_dir,
                     const char *dsp_dir, const float *samples, size_t count) {
    roar_engine_params ep;
    roar_engine_params_init(&ep);
    ep.model_path = model_path;
    ep.threads = 4;
    ep.pipeline_cache_dir = cache_dir; /* persistent VkPipelineCache dir */

    /* Vulkan GPU (link libroar_vulkan.so): */
    ep.backend = ROAR_BACKEND_VULKAN;

    /* Or Hexagon v75 NPU encoder + Vulkan GPU decoder (link libroar_hexagon.so): */
    /* ep.backend = ROAR_BACKEND_HEXAGON;                                         */
    /* ep.decoder_backend = ROAR_BACKEND_VULKAN;                                  */
    /* ep.dsp_lib_dir = dsp_dir;                                                  */
    /* Or use ep.backend = ROAR_BACKEND_AUTO to try Hexagon -> GPU -> CPU.        */

    roar_engine *engine = NULL;
    const char *detail = NULL;
    if (roar_engine_load(&ep, &engine, &detail) != ROAR_OK) {
      fprintf(stderr, "roar load failed: %s\n", detail ? detail : "unknown");
      return 1;
    }

    roar_result *result = NULL;
    if (roar_transcribe_long(engine, samples, count, 1, NULL, &result) == ROAR_OK) {
      puts(roar_result_text(result));
    }
    roar_result_free(result);
    roar_engine_free(engine);
    return 0;
  }

Using with a Local Roar Android/Expo Checkout (-ProarPrebuiltDir)
-----------------------------------------------------------------
This archive's directory layout matches Roar's prebuilt Gradle mode directly.
Extract this tarball into a directory <dir> and pass:

  -ProarPrebuiltDir=<dir>

(or set ROAR_PREBUILT_DIR=<dir> in the environment) when building with Gradle.
Gradle will package the requested ABIs and dsp/libggml-htp-v75.so without requiring
the Android NDK, CMake, or the LLVM Hexagon toolchain.

Licences
--------
Roar is MIT-licensed (see LICENSE). Bundled third-party components and full license
texts are listed in NOTICE and LICENSES.md; retain all three when redistributing.
EOF
chmod 0644 "${NATIVE_STAGE}/README-native.txt"
find "${NATIVE_STAGE}" -type d -exec chmod 0755 {} +

AAR_FILENAME="roar-android-${VERSION}.aar"
MAVEN_ZIP_FILENAME="roar-android-${VERSION}-maven.zip"
NATIVE_TARBALL_NAME="roar-native-android-${VERSION}.tar.gz"
NPM_TGZ_NAME="roar-${VERSION}.tgz"

mkdir -p "${OUT_DIR}"
OUT_DIR_ABS="$(cd "${OUT_DIR}" && pwd)"

echo "=== Creating deterministic native tarball: ${OUT_DIR_ABS}/${NATIVE_TARBALL_NAME} ==="
tar --sort=name \
    --mtime="@${TAR_EPOCH}" \
    --owner=0 --group=0 --numeric-owner \
    -cf - -C "${NATIVE_STAGE}" \
    dsp include lib LICENSE LICENSES.md NOTICE README-native.txt \
  | gzip -n -9 > "${OUT_DIR_ABS}/${NATIVE_TARBALL_NAME}"

# 4. Stage a clean copy of the repo for the prebuilt npm/Expo tarball (leaving git tree untouched).
echo "=== Staging npm/Expo release package ==="
python3 - "${ROOT_DIR}" "${NPM_STAGE}" "${STRIPPED_VERSION}" <<'PY'
import json
import os
import shutil
import subprocess
import sys

root_dir, stage_dir, stripped_ver = sys.argv[1], sys.argv[2], sys.argv[3]

raw = subprocess.check_output(
    ["git", "-C", root_dir, "ls-files", "-co", "--exclude-standard", "-z"]
)
skip_prefixes = (
    "dist/",
    "android-core/prebuilt/",
    "android-core/build/",
    "android-core/.cxx/",
    "android-core/.gradle/",
    "android-core/.kotlin/",
    "android/build/",
    "android/.cxx/",
    "android/.gradle/",
    "android/.kotlin/",
    "core/build/",
    "jvm/build/",
    ".local/",
    "node_modules/",
)

for entry in raw.split(b"\x00"):
    if not entry:
        continue
    rel = entry.decode("utf-8")
    if rel in ("dist", "android-core/prebuilt", ".local", "node_modules") or rel.startswith(skip_prefixes):
        continue
    src = os.path.join(root_dir, rel)
    if not os.path.isfile(src) or os.path.islink(src):
        continue
    dst = os.path.join(stage_dir, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)

pkg_path = os.path.join(stage_dir, "package.json")
with open(pkg_path, "r", encoding="utf-8") as f:
    pkg = json.load(f)
pkg["version"] = stripped_ver
with open(pkg_path, "w", encoding="utf-8") as f:
    json.dump(pkg, f, indent=2)
    f.write("\n")
PY

# Compile TypeScript dist/ into the stage using the repo's node_modules without touching ROOT_DIR/dist.
ln -s "${ROOT_DIR}/node_modules" "${NPM_STAGE}/node_modules"
node "${TSC_BIN}" -p "${NPM_STAGE}/tsconfig.build.json"
rm -f "${NPM_STAGE}/node_modules"

# Populate android-core/prebuilt/{lib,dsp} from the verified AAR extraction.
mkdir -p "${NPM_STAGE}/android-core/prebuilt"
cp -a "${NATIVE_STAGE}/lib" "${NPM_STAGE}/android-core/prebuilt/lib"
cp -a "${NATIVE_STAGE}/dsp" "${NPM_STAGE}/android-core/prebuilt/dsp"

echo "=== Packing npm/Expo release tarball ==="
(
  cd "${NPM_STAGE}"
  npm_config_cache="${NPM_CACHE}" npm pack --ignore-scripts --pack-destination "${PACK_OUT}" >/dev/null
)

RAW_TGZ="$(find "${PACK_OUT}" -maxdepth 1 -type f -name '*.tgz' | head -n 1)"
if [[ -z "${RAW_TGZ}" ]] || [[ ! -f "${RAW_TGZ}" ]]; then
  echo "ERROR: npm pack did not produce a .tgz archive in ${PACK_OUT}" >&2
  exit 1
fi

# Normalize tar ordering, ownership, mtime, and gzip header mtime for byte-for-byte determinism
# while preserving every file's mode (including executable bits on scripts and gradlew).
python3 - "${RAW_TGZ}" "${OUT_DIR_ABS}/${NPM_TGZ_NAME}" "${TAR_EPOCH}" <<'PY'
import gzip
import io
import sys
import tarfile

src_tgz, dst_tgz, epoch = sys.argv[1], sys.argv[2], int(sys.argv[3])

with tarfile.open(src_tgz, "r:gz") as tin:
    members = sorted(tin.getmembers(), key=lambda m: m.name)
    entries = []
    for m in members:
        data = None
        if m.isfile():
            fobj = tin.extractfile(m)
            data = fobj.read() if fobj is not None else b""
        entries.append((m, data))

with open(dst_tgz, "wb") as raw_out:
    with gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, compresslevel=9, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tout:
            for m, data in entries:
                info = tarfile.TarInfo(name=m.name)
                info.type = m.type
                info.mode = m.mode
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.mtime = epoch
                info.pax_headers = {}
                if m.isfile():
                    info.size = len(data)
                    tout.addfile(info, io.BytesIO(data))
                elif m.isdir():
                    tout.addfile(info)
                else:
                    print(f"ERROR: Unexpected non-file/non-dir entry in npm tarball: {m.name}", file=sys.stderr)
                    sys.exit(1)
PY

copy_if_different() {
  local src="$1"
  local dst="$2"
  if [[ ! "${src}" -ef "${dst}" ]]; then
    cp -f "${src}" "${dst}"
  fi
}

echo "=== Copying canonical release artifacts into ${OUT_DIR_ABS} ==="
copy_if_different "${AAR_ABS}" "${OUT_DIR_ABS}/${AAR_FILENAME}"
copy_if_different "${MAVEN_ZIP_ABS}" "${OUT_DIR_ABS}/${MAVEN_ZIP_FILENAME}"

# 5. Re-read and validate both packed archives.
echo "=== Validating packed native tarball and npm tarball ==="
python3 - \
  "${OUT_DIR_ABS}/${NATIVE_TARBALL_NAME}" \
  "${OUT_DIR_ABS}/${NPM_TGZ_NAME}" \
  "${NATIVE_STAGE}" \
  "${STRIPPED_VERSION}" <<'PY'
import hashlib
import json
import os
import re
import struct
import sys
import tarfile

native_tgz, npm_tgz, native_stage, stripped_ver = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
errors: list[str] = []

FORBIDDEN_PATTERNS = [
    re.compile(r"(^|/)[^/]*qnn[^/]*$", re.IGNORECASE),
    re.compile(r"onnxruntime", re.IGNORECASE),
    re.compile(r"roar_npu", re.IGNORECASE),
    re.compile(r"qaihub|aihub\.qualcomm|qualcomm[-_ ]?ai[-_ ]?hub", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*snpe[^/]*$", re.IGNORECASE),
    re.compile(r"(^|/)[^/]*litert[^/]*$", re.IGNORECASE),
    re.compile(r"hexagon[-_]?sdk", re.IGNORECASE),
    re.compile(r"(^|/)libvulkan\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libOpenCL\.so$", re.IGNORECASE),
    re.compile(r"(^|/)lib(?:cdsp|adsp|mdsp|sdsp)rpc[^/]*\.so$", re.IGNORECASE),
    re.compile(r"(^|/)libc\+\+_shared\.so$", re.IGNORECASE),
]

BUILD_PATH_RE = re.compile(
    rb"(/(?:srv|home|Users|github/workspace)/[^\x00-\x1f\"'\s<>]{0,120}|(?<![A-Za-z0-9._/-])/tmp/[^\x00-\x1f\"'\s<>]{0,120})"
)


def check_elf64_align(label: str, data: bytes, exp_machine: int):
    if len(data) < 64 or data[:4] != b"\x7fELF":
        errors.append(f"{label}: not a valid ELF64 binary")
        return
    ei_class, ei_data = data[4], data[5]
    if ei_class != 2 or ei_data != 1:
        errors.append(f"{label}: expected ELF64 little-endian, got class={ei_class}, data={ei_data}")
        return
    e_machine = struct.unpack_from("<H", data, 18)[0]
    if e_machine != exp_machine:
        errors.append(f"{label}: expected e_machine={exp_machine}, got {e_machine}")
        return
    e_phoff = struct.unpack_from("<Q", data, 32)[0]
    e_phentsize, e_phnum = struct.unpack_from("<HH", data, 54)
    if e_phentsize < 56 or e_phnum == 0 or e_phoff + e_phnum * e_phentsize > len(data):
        errors.append(f"{label}: invalid or truncated program headers")
        return
    loads = 0
    for i in range(e_phnum):
        off = e_phoff + i * e_phentsize
        if struct.unpack_from("<I", data, off)[0] == 1:
            loads += 1
            p_align = struct.unpack_from("<Q", data, off + 48)[0]
            if p_align < 16384:
                errors.append(f"{label}: PT_LOAD {i} alignment {p_align} < 16384")
    if loads == 0:
        errors.append(f"{label}: has no PT_LOAD segments")


def check_elf32_hex(label: str, data: bytes):
    if len(data) < 52 or data[:4] != b"\x7fELF":
        errors.append(f"{label}: not a valid ELF32 binary")
        return
    ei_class, ei_data = data[4], data[5]
    e_machine = struct.unpack_from("<H", data, 18)[0]
    if ei_class != 1 or ei_data != 1 or e_machine != 164:
        errors.append(f"{label}: expected ELF32 little-endian Hexagon (164), got class={ei_class}, data={ei_data}, machine={e_machine}")


def check_no_build_paths(label: str, data: bytes):
    m = BUILD_PATH_RE.search(data)
    if m:
        errors.append(f"{label}: contains build-machine path leak: {m.group(1).decode('utf-8', errors='replace')}")


# Validate native tarball.
expected_native_files = {
    "lib/arm64-v8a/libroar.so",
    "lib/arm64-v8a/libroar_vulkan.so",
    "lib/arm64-v8a/libroar_opencl.so",
    "lib/arm64-v8a/libroar_hexagon.so",
    "lib/x86_64/libroar.so",
    "dsp/libggml-htp-v75.so",
    "dsp/libggml-htp-v75.so.sha256",
    "include/roar.h",
    "LICENSE",
    "NOTICE",
    "LICENSES.md",
    "README-native.txt",
}

native_files: dict[str, bytes] = {}
with tarfile.open(native_tgz, "r:gz") as tf:
    for m in tf.getmembers():
        if m.name.startswith("./") or m.name.startswith("/"):
            errors.append(f"native tarball entry has disallowed prefix: {m.name}")
        for pat in FORBIDDEN_PATTERNS:
            if pat.search(m.name):
                errors.append(f"native tarball contains forbidden entry: {m.name}")
                break
        if m.isfile():
            fobj = tf.extractfile(m)
            native_files[m.name] = fobj.read() if fobj is not None else b""
        elif not m.isdir():
            errors.append(f"native tarball has non-regular entry: {m.name}")

missing_native = sorted(expected_native_files - set(native_files))
extra_native = sorted(set(native_files) - expected_native_files)
if missing_native:
    errors.append(f"native tarball missing files: {missing_native}")
if extra_native:
    errors.append(f"native tarball has unexpected files: {extra_native}")

if not missing_native:
    for lib, mach in (
        ("lib/arm64-v8a/libroar.so", 183),
        ("lib/arm64-v8a/libroar_vulkan.so", 183),
        ("lib/arm64-v8a/libroar_opencl.so", 183),
        ("lib/arm64-v8a/libroar_hexagon.so", 183),
        ("lib/x86_64/libroar.so", 62),
    ):
        check_elf64_align(f"native:{lib}", native_files[lib], mach)
        check_no_build_paths(f"native:{lib}", native_files[lib])
    dsp_bytes = native_files["dsp/libggml-htp-v75.so"]
    check_elf32_hex("native:dsp/libggml-htp-v75.so", dsp_bytes)
    check_no_build_paths("native:dsp/libggml-htp-v75.so", dsp_bytes)
    sha_parts = native_files["dsp/libggml-htp-v75.so.sha256"].decode("utf-8", errors="replace").strip().split()
    want_sha = sha_parts[0].lower() if sha_parts else ""
    got_sha = hashlib.sha256(dsp_bytes).hexdigest()
    if not re.fullmatch(r"[0-9a-f]{64}", want_sha) or got_sha != want_sha:
        errors.append(f"native tarball DSP SHA-256 mismatch: got {got_sha}, expected {want_sha!r}")
    check_no_build_paths("native:README-native.txt", native_files["README-native.txt"])
    print(f"  OK: native tarball validated ({len(native_files)} files, 16 KB aligned, DSP hash verified)")

# Validate npm tarball.
npm_members: dict[str, tarfile.TarInfo] = {}
npm_files: dict[str, bytes] = {}
unwanted_npm = [
    (re.compile(r"^package/(?:node_modules|\.local)/"), "node_modules or .local"),
    (re.compile(r"^package/(?:.*\/)?(?:build|\.cxx|\.gradle|\.kotlin)/"), "build output"),
    (re.compile(r"^package/core/tests/"), "C++ tests"),
    (re.compile(r"^package/(?:android|android-core)/src/test/"), "Kotlin tests"),
    (re.compile(r"^package/(?:jvm|bench)/"), "jvm/bench harness"),
    (re.compile(r"\.test\.(?:ts|js|mjs)$"), "JS/TS test file"),
]

with tarfile.open(npm_tgz, "r:gz") as tf:
    for m in tf.getmembers():
        npm_members[m.name] = m
        for pat in FORBIDDEN_PATTERNS:
            if pat.search(m.name):
                errors.append(f"npm tarball contains forbidden entry: {m.name}")
                break
        for pat, why in unwanted_npm:
            if pat.search(m.name):
                errors.append(f"npm tarball contains unwanted {why}: {m.name}")
                break
        if m.isfile():
            fobj = tf.extractfile(m)
            npm_files[m.name] = fobj.read() if fobj is not None else b""

required_npm = [
    "package/package.json",
    "package/dist/index.js",
    "package/dist/index.d.ts",
    "package/app.plugin.js",
    "package/plugin/with-roar.js",
    "package/expo-module.config.json",
    "package/android/build.gradle",
    "package/android-core/build.gradle",
    "package/scripts/build-hexagon-toolchain.sh",
    "package/scripts/release-apk-check.sh",
    "package/LICENSE",
    "package/NOTICE",
    "package/LICENSES.md",
    "package/README.md",
]
for req in required_npm:
    if req not in npm_files:
        errors.append(f"npm tarball missing required file: {req}")

if "package/package.json" in npm_files:
    pkg = json.loads(npm_files["package/package.json"].decode("utf-8"))
    if pkg.get("version") != stripped_ver:
        errors.append(f"npm tarball package.json version is {pkg.get('version')!r}, expected {stripped_ver!r}")

# Check prebuilt files in npm tarball match the AAR's extracted files byte-for-byte.
prebuilt_rels = [
    "lib/arm64-v8a/libroar.so",
    "lib/arm64-v8a/libroar_vulkan.so",
    "lib/arm64-v8a/libroar_opencl.so",
    "lib/arm64-v8a/libroar_hexagon.so",
    "lib/x86_64/libroar.so",
    "dsp/libggml-htp-v75.so",
    "dsp/libggml-htp-v75.so.sha256",
]
for rel in prebuilt_rels:
    entry = f"package/android-core/prebuilt/{rel}"
    if entry not in npm_files:
        errors.append(f"npm tarball missing prebuilt file: {entry}")
    else:
        with open(os.path.join(native_stage, rel), "rb") as f:
            expected_bytes = f.read()
        if npm_files[entry] != expected_bytes:
            errors.append(f"npm tarball {entry} does not match AAR-extracted bytes")

# Verify executable bits preserved on gradlew and packaged scripts/*.sh.
exec_targets = ["package/android-core/gradlew"] + [
    n for n in npm_members if n.startswith("package/scripts/") and n.endswith(".sh")
]
for target in exec_targets:
    m = npm_members.get(target)
    if m is not None and (m.mode & 0o111) == 0:
        errors.append(f"npm tarball lost executable bit on {target} (mode={oct(m.mode)})")

if errors:
    for err in errors:
        print(f"ERROR: {err}", file=sys.stderr)
    sys.exit(1)

print(f"  OK: npm tarball validated ({len(npm_files)} files, version={stripped_ver}, prebuilt libs verified, exec bits intact)")
PY

sha256_write() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$@"
  else
    shasum -a 256 "$@"
  fi
}

sha256_check() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum -c "$1"
  else
    shasum -a 256 -c "$1"
  fi
}

ARTIFACTS=(
  "${AAR_FILENAME}"
  "${MAVEN_ZIP_FILENAME}"
  "${NATIVE_TARBALL_NAME}"
  "${NPM_TGZ_NAME}"
)

echo "=== Writing and validating ${OUT_DIR_ABS}/SHA256SUMS.txt ==="
(
  cd "${OUT_DIR_ABS}"
  sha256_write "${ARTIFACTS[@]}" > SHA256SUMS.txt
  sha256_check SHA256SUMS.txt
)
cat "${OUT_DIR_ABS}/SHA256SUMS.txt"
ls -lh "${OUT_DIR_ABS}/${AAR_FILENAME}" "${OUT_DIR_ABS}/${MAVEN_ZIP_FILENAME}" "${OUT_DIR_ABS}/${NATIVE_TARBALL_NAME}" "${OUT_DIR_ABS}/${NPM_TGZ_NAME}" "${OUT_DIR_ABS}/SHA256SUMS.txt"
echo "=== Release packaging PASSED (${OUT_DIR_ABS}) ==="
