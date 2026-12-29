#!/usr/bin/env bash
# Builds the Roar Android release AAR and local Maven repository zip from source
# for arm64-v8a and x86_64, verifies the resulting AAR with scripts/verify-aar.sh,
# and writes SHA256SUMS.txt into --out.
#
# Usage: scripts/build-aar.sh --version <ver> --out <dir> [--no-hexagon]
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "${ROOT_DIR}/scripts/lib/cli.sh"
ANDROID_CORE_DIR="${ROOT_DIR}/android-core"

VERSION=""
OUT_DIR=""
HEXAGON=1

usage() {
  cat <<EOF
Usage: $(basename "$0") --version <ver> --out <dir> [--no-hexagon]

Builds android-core release AAR and local Maven repository zip from source for
arm64-v8a and x86_64 using ./gradlew --no-daemon, verifies the AAR, and writes
SHA256SUMS.txt to --out.

Required options:
  --version <ver>    Release version label (e.g. v0.2.0 or 0.2.0; valid semver
                     after stripping at most one leading 'v')
  --out <dir>        Output directory for release artifacts and SHA256SUMS.txt

Optional options:
  --no-hexagon       Build CPU + Vulkan only (-ProarHexagon=false, no LLVM needed)
  -h, --help         Show this help message

Outputs written to --out:
  roar-android-<ver>.aar
  roar-android-<ver>-maven.zip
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
    --out)
      require_opt_arg "$1" "$#"
      OUT_DIR="$2"
      shift 2
      ;;
    --no-hexagon)
      HEXAGON=0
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
if [[ -z "${VERSION}" ]]; then
  echo "ERROR: Missing required option --version" >&2
  missing_args=1
fi
if [[ -z "${OUT_DIR}" ]]; then
  echo "ERROR: Missing required option --out" >&2
  missing_args=1
fi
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

# Resolve ANDROID_HOME: ANDROID_HOME -> ANDROID_SDK_ROOT -> ~/Android/Sdk.
if [[ -z "${ANDROID_HOME:-}" ]]; then
  if [[ -n "${ANDROID_SDK_ROOT:-}" ]]; then
    export ANDROID_HOME="${ANDROID_SDK_ROOT}"
  elif [[ -d "${HOME}/Android/Sdk" ]]; then
    export ANDROID_HOME="${HOME}/Android/Sdk"
  fi
fi
if [[ -z "${ANDROID_HOME:-}" ]] || [[ ! -d "${ANDROID_HOME}" ]]; then
  echo "ERROR: Android SDK not found. Set ANDROID_HOME (or ANDROID_SDK_ROOT) or install to ${HOME}/Android/Sdk." >&2
  exit 1
fi

# Ensure cargo is on PATH when installed via rustup.
if ! command -v cargo >/dev/null 2>&1 && [[ -d "${HOME}/.cargo/bin" ]]; then
  export PATH="${HOME}/.cargo/bin:${PATH}"
fi

# Never allow a stray prebuilt dir environment override during a release source build.
unset ROAR_PREBUILT_DIR

# Resolve git common root so running from a linked worktree finds the shared Hexagon LLVM toolchain.
COMMON_ROOT="${ROOT_DIR}"
_git_common_dir="$(git -C "${ROOT_DIR}" rev-parse --git-common-dir 2>/dev/null || true)"
if [[ -n "${_git_common_dir}" ]]; then
  if [[ "${_git_common_dir}" != /* ]]; then
    _git_common_dir="${ROOT_DIR}/${_git_common_dir}"
  fi
  if _parent="$(cd "${_git_common_dir}/.." 2>/dev/null && pwd)"; then
    COMMON_ROOT="${_parent}"
  fi
fi

# Fail fast before starting Gradle when Hexagon is enabled and the LLVM toolchain is missing.
TOOLCHAIN_ROOT=""
if [[ "${HEXAGON}" -eq 1 ]]; then
  if [[ -n "${ROAR_HEXAGON_TOOLCHAIN:-}" ]]; then
    if [[ "${ROAR_HEXAGON_TOOLCHAIN}" = /* ]]; then
      TOOLCHAIN_ROOT="${ROAR_HEXAGON_TOOLCHAIN}"
    else
      TOOLCHAIN_ROOT="$(pwd)/${ROAR_HEXAGON_TOOLCHAIN}"
    fi
  else
    TOOLCHAIN_ROOT="${ROOT_DIR}/.local/toolchain/llvm-hmx/build"
    if [[ ! -x "${TOOLCHAIN_ROOT}/bin/clang" && -x "${COMMON_ROOT}/.local/toolchain/llvm-hmx/build/bin/clang" ]]; then
      TOOLCHAIN_ROOT="${COMMON_ROOT}/.local/toolchain/llvm-hmx/build"
    fi
  fi

  missing_tools=()
  for tool in clang ld.lld llvm-mc; do
    if [[ ! -x "${TOOLCHAIN_ROOT}/bin/${tool}" ]]; then
      missing_tools+=("bin/${tool}")
    fi
  done
  if [[ "${#missing_tools[@]}" -gt 0 ]]; then
    echo "ERROR: Hexagon LLVM toolchain not found at ${TOOLCHAIN_ROOT} (missing: ${missing_tools[*]})." >&2
    echo "Build it once with: ${ROOT_DIR}/scripts/build-hexagon-toolchain.sh" >&2
    echo "Or set ROAR_HEXAGON_TOOLCHAIN, or pass --no-hexagon for CPU + Vulkan only." >&2
    exit 1
  fi
fi

if [[ ! -x "${ANDROID_CORE_DIR}/gradlew" ]]; then
  echo "ERROR: Gradle wrapper not found or not executable at ${ANDROID_CORE_DIR}/gradlew" >&2
  exit 1
fi

GRADLE_ARGS=(
  --no-daemon
  assembleRelease
  zipLocalMavenRepo
  "-ProarVersion=${STRIPPED_VERSION}"
  "-PreactNativeArchitectures=arm64-v8a,x86_64"
  "-ProarBuildFromSource=true"
)
if [[ "${HEXAGON}" -eq 1 ]]; then
  GRADLE_ARGS+=("-ProarHexagonToolchain=${TOOLCHAIN_ROOT}")
else
  GRADLE_ARGS+=("-ProarHexagon=false")
fi

echo "=== Building Roar Android release AAR and Maven repo (version=${VERSION}, maven=${STRIPPED_VERSION}) ==="
(
  cd "${ANDROID_CORE_DIR}"
  ./gradlew "${GRADLE_ARGS[@]}"
)

BUILT_AAR="${ANDROID_CORE_DIR}/build/outputs/aar/roar-android-core-release.aar"
BUILT_ZIP="${ANDROID_CORE_DIR}/build/distributions/roar-android-${STRIPPED_VERSION}-maven.zip"

if [[ ! -f "${BUILT_AAR}" ]]; then
  echo "ERROR: Expected release AAR not found at ${BUILT_AAR}" >&2
  exit 1
fi
if [[ ! -f "${BUILT_ZIP}" ]]; then
  echo "ERROR: Expected Maven repository zip not found at ${BUILT_ZIP}" >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"
OUT_DIR_ABS="$(cd "${OUT_DIR}" && pwd)"

AAR_FILENAME="roar-android-${VERSION}.aar"
MAVEN_ZIP_FILENAME="roar-android-${VERSION}-maven.zip"
OUT_AAR="${OUT_DIR_ABS}/${AAR_FILENAME}"
OUT_ZIP="${OUT_DIR_ABS}/${MAVEN_ZIP_FILENAME}"

cp -f "${BUILT_AAR}" "${OUT_AAR}"
cp -f "${BUILT_ZIP}" "${OUT_ZIP}"

echo "=== Verifying built AAR ==="
VERIFY_ARGS=()
if [[ "${HEXAGON}" -eq 0 ]]; then
  VERIFY_ARGS+=(--no-hexagon)
fi
"${ROOT_DIR}/scripts/verify-aar.sh" "${VERIFY_ARGS[@]}" "${OUT_AAR}"

echo "=== Writing ${OUT_DIR_ABS}/SHA256SUMS.txt ==="
(
  cd "${OUT_DIR_ABS}"
  sha256_write "${AAR_FILENAME}" "${MAVEN_ZIP_FILENAME}" > SHA256SUMS.txt
  sha256_check SHA256SUMS.txt
)
cat "${OUT_DIR_ABS}/SHA256SUMS.txt"
ls -lh "${OUT_AAR}" "${OUT_ZIP}" "${OUT_DIR_ABS}/SHA256SUMS.txt"
