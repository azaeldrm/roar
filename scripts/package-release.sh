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
source "${ROOT_DIR}/scripts/lib/cli.sh"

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

NODE_MODULES_DIR="${ROOT_DIR}/node_modules"
if [[ ! -d "${NODE_MODULES_DIR}" ]]; then
  COMMON_GIT_DIR="$(git -C "${ROOT_DIR}" rev-parse --git-common-dir 2>/dev/null || true)"
  if [[ -n "${COMMON_GIT_DIR}" ]]; then
    COMMON_ROOT="$(cd "${ROOT_DIR}" && cd "${COMMON_GIT_DIR}/.." && pwd)"
    if [[ -d "${COMMON_ROOT}/node_modules" ]]; then
      NODE_MODULES_DIR="${COMMON_ROOT}/node_modules"
    fi
  fi
fi
TSC_BIN="${NODE_MODULES_DIR}/typescript/bin/tsc"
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
python3 "${ROOT_DIR}/scripts/package-release/check_maven_zip.py" "${AAR_ABS}" "${MAVEN_ZIP_ABS}" "${STRIPPED_VERSION}"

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
python3 "${ROOT_DIR}/scripts/package-release/extract_native.py" "${AAR_ABS}" "${NATIVE_STAGE}"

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

sed "s/@VERSION@/${VERSION}/g" "${ROOT_DIR}/scripts/package-release/README-native.txt.in" > "${NATIVE_STAGE}/README-native.txt"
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
python3 "${ROOT_DIR}/scripts/package-release/stage_npm.py" "${ROOT_DIR}" "${NPM_STAGE}" "${STRIPPED_VERSION}"

# Compile TypeScript dist/ into the stage using the repo's node_modules without touching ROOT_DIR/dist.
ln -s "${NODE_MODULES_DIR}" "${NPM_STAGE}/node_modules"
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
python3 "${ROOT_DIR}/scripts/package-release/normalize_tgz.py" "${RAW_TGZ}" "${OUT_DIR_ABS}/${NPM_TGZ_NAME}" "${TAR_EPOCH}"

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
python3 "${ROOT_DIR}/scripts/package-release/validate_archives.py" \
  "${OUT_DIR_ABS}/${NATIVE_TARBALL_NAME}" \
  "${OUT_DIR_ABS}/${NPM_TGZ_NAME}" \
  "${NATIVE_STAGE}" \
  "${STRIPPED_VERSION}"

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
