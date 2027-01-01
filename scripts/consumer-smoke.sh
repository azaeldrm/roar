#!/usr/bin/env bash
# End-to-end consumer smoke checks for Roar release artifacts.
# Builds real Android and Expo consumer apps in a temporary directory outside git
# with ROAR_HEXAGON_TOOLCHAIN=/nonexistent and ROAR_PREBUILT_DIR unset to prove
# zero LLVM / zero Cargo / zero Roar native build is needed when consuming packaged releases.
#
# Usage:
#   scripts/consumer-smoke.sh --version V --release-dir DIR \
#     [--only maven|expo|expo-no-hexagon|prebuilt-dir]... [--work DIR] [--keep]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

EXPO_TEMPLATE="blank-typescript@sdk-58"
AGP_VERSION="9.2.1"
KOTLIN_VERSION="2.2.0"

usage() {
  cat <<EOF
Usage: $(basename "$0") --version VERSION --release-dir DIR [options]

Builds consumer apps from packaged Roar release files and validates every APK.

Required:
  --version VERSION       Release version as named in artifact files (e.g. v0.2.0 or 0.2.0).
  --release-dir DIR       Directory containing the packaged release files.

Options:
  --only CASE             Run only the named case (repeatable or comma-separated):
                          maven, expo, expo-no-hexagon, prebuilt-dir.
                          Default: all four cases.
  --work DIR              Working directory outside git (deleted on exit unless --keep).
  --keep                  Preserve the working directory after exit.
  -h, --help              Show this help and exit.

Environment:
  ANDROID_HOME            Android SDK path (falls back to ANDROID_SDK_ROOT or ~/Android/Sdk).
  ROAR_SMOKE_GRADLE_WORKERS  Optional --max-workers value for Gradle (defaults to 2 when CI=true).
EOF
}

VERSION=""
RELEASE_DIR=""
WORK_ARG=""
KEEP=0
SELECTED_CASES=()

add_cases() {
  local raw="$1"
  local IFS=','
  local c
  for c in $raw; do
    case "$c" in
      maven|expo|expo-no-hexagon|prebuilt-dir)
        SELECTED_CASES+=("$c")
        ;;
      *)
        echo "error: unknown --only case: $c (expected maven, expo, expo-no-hexagon, or prebuilt-dir)" >&2
        exit 2
        ;;
    esac
  done
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --version)
      [ "$#" -ge 2 ] || { echo "error: --version requires a value" >&2; exit 2; }
      VERSION="$2"
      shift 2
      ;;
    --version=*)
      VERSION="${1#*=}"
      shift
      ;;
    --release-dir)
      [ "$#" -ge 2 ] || { echo "error: --release-dir requires a value" >&2; exit 2; }
      RELEASE_DIR="$2"
      shift 2
      ;;
    --release-dir=*)
      RELEASE_DIR="${1#*=}"
      shift
      ;;
    --only)
      [ "$#" -ge 2 ] || { echo "error: --only requires a value" >&2; exit 2; }
      add_cases "$2"
      shift 2
      ;;
    --only=*)
      add_cases "${1#*=}"
      shift
      ;;
    --work)
      [ "$#" -ge 2 ] || { echo "error: --work requires a value" >&2; exit 2; }
      WORK_ARG="$2"
      shift 2
      ;;
    --work=*)
      WORK_ARG="${1#*=}"
      shift
      ;;
    --keep)
      KEEP=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "error: unknown argument: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

[ -n "$VERSION" ] || { echo "error: --version is required" >&2; usage >&2; exit 2; }
[ -n "$RELEASE_DIR" ] || { echo "error: --release-dir is required" >&2; usage >&2; exit 2; }

STRIPPED_VERSION="${VERSION#v}"
SEMVER_RE='^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(-[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?(\+[0-9A-Za-z-]+(\.[0-9A-Za-z-]+)*)?$'
if ! [[ "$STRIPPED_VERSION" =~ $SEMVER_RE ]]; then
  echo "error: invalid semver version '$VERSION' (stripped: '$STRIPPED_VERSION')" >&2
  exit 2
fi

if [ ! -d "$RELEASE_DIR" ]; then
  echo "error: --release-dir does not exist or is not a directory: $RELEASE_DIR" >&2
  exit 1
fi
RELEASE_DIR="$(cd "$RELEASE_DIR" && pwd)"

if [ "${#SELECTED_CASES[@]}" -eq 0 ]; then
  SELECTED_CASES=(maven expo expo-no-hexagon prebuilt-dir)
fi

case_selected() {
  local want="$1"
  local c
  for c in "${SELECTED_CASES[@]}"; do
    [ "$c" = "$want" ] && return 0
  done
  return 1
}

# Verify Android SDK location.
ANDROID_SDK="${ANDROID_HOME:-${ANDROID_SDK_ROOT:-}}"
if [ -z "$ANDROID_SDK" ] && [ -d "$HOME/Android/Sdk" ]; then
  ANDROID_SDK="$HOME/Android/Sdk"
fi
if [ -z "$ANDROID_SDK" ] || [ ! -d "$ANDROID_SDK" ]; then
  echo "error: Android SDK not found; set ANDROID_HOME" >&2
  exit 1
fi
export ANDROID_HOME="$ANDROID_SDK"
export ANDROID_SDK_ROOT="$ANDROID_SDK"

# Verify required tools for the selected cases.
require_cmd() {
  command -v "$1" >/dev/null 2>&1 || { echo "error: required command not found: $1" >&2; exit 1; }
}
require_cmd unzip
require_cmd python3
if case_selected maven; then
  require_cmd keytool
fi
if case_selected expo || case_selected expo-no-hexagon || case_selected prebuilt-dir; then
  require_cmd node
  require_cmd npm
  require_cmd npx
fi
if case_selected prebuilt-dir; then
  require_cmd tar
  require_cmd git
fi

# Verify required release files exist before doing any work.
MAVEN_ZIP="$RELEASE_DIR/roar-android-${VERSION}-maven.zip"
ROAR_TGZ="$RELEASE_DIR/roar-${VERSION}.tgz"
NATIVE_TARBALL="$RELEASE_DIR/roar-native-android-${VERSION}.tar.gz"

if case_selected maven && [ ! -f "$MAVEN_ZIP" ]; then
  echo "error: missing release file for maven case: $MAVEN_ZIP" >&2
  exit 1
fi
if { case_selected expo || case_selected expo-no-hexagon; } && [ ! -f "$ROAR_TGZ" ]; then
  echo "error: missing release file for expo case: $ROAR_TGZ" >&2
  exit 1
fi
if case_selected prebuilt-dir && [ ! -f "$NATIVE_TARBALL" ]; then
  echo "error: missing release file for prebuilt-dir case: $NATIVE_TARBALL" >&2
  exit 1
fi

# Resolve working directory outside the git repository.
GIT_TOP="$(git -C "$REPO_ROOT" rev-parse --show-toplevel 2>/dev/null || echo "$REPO_ROOT")"
GIT_TOP="$(cd "$GIT_TOP" && pwd -P)"

if [ -n "$WORK_ARG" ]; then
  WORK_DIR="$(python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$WORK_ARG")"
  case "$WORK_DIR" in
    "/"|"/tmp"|"/var/tmp"|"$HOME")
      echo "error: refusing unsafe --work directory: $WORK_DIR" >&2
      exit 2
      ;;
  esac
  if [ "$WORK_DIR" = "$GIT_TOP" ] || [[ "$WORK_DIR" == "$GIT_TOP/"* ]]; then
    echo "error: working directory must be outside the git repository ($GIT_TOP): $WORK_DIR" >&2
    exit 2
  fi
  if [ -e "$WORK_DIR" ]; then
    if [ ! -d "$WORK_DIR" ]; then
      echo "error: --work path exists and is not a directory: $WORK_DIR" >&2
      exit 2
    fi
    if [ -n "$(ls -A "$WORK_DIR")" ]; then
      echo "error: refusing existing non-empty --work directory: $WORK_DIR" >&2
      exit 2
    fi
  fi
  mkdir -p "$WORK_DIR"
else
  WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/roar-consumer-smoke.XXXXXX")"
  WORK_DIR="$(cd "$WORK_DIR" && pwd -P)"
fi

if [ "$WORK_DIR" = "$GIT_TOP" ] || [[ "$WORK_DIR" == "$GIT_TOP/"* ]]; then
  echo "error: working directory must be outside the git repository ($GIT_TOP): $WORK_DIR" >&2
  exit 2
fi

cleanup() {
  if [ "$KEEP" -eq 0 ] && [ -n "${WORK_DIR:-}" ] && [ -d "$WORK_DIR" ]; then
    rm -rf "$WORK_DIR"
  fi
}
trap cleanup EXIT

LOGS_DIR="$WORK_DIR/logs"
mkdir -p "$LOGS_DIR"

GRADLE_WORKERS="${ROAR_SMOKE_GRADLE_WORKERS:-}"
if [ -z "$GRADLE_WORKERS" ] && [ "${CI:-}" = "true" ]; then
  GRADLE_WORKERS="2"
fi

apk_size_mb() {
  local apk="$1"
  local bytes
  bytes="$(wc -c < "$apk" | tr -d '[:space:]')" || return 1
  awk -v b="$bytes" 'BEGIN { printf "%.1f MB", b / 1048576.0 }'
}

run_gradle() {
  local project_dir="$1"
  local log_file="$2"
  shift 2
  local extra=()
  if [ -n "$GRADLE_WORKERS" ]; then
    extra+=("--max-workers=$GRADLE_WORKERS")
  fi
  if ! (
    cd "$project_dir" &&
    env -u ROAR_PREBUILT_DIR \
      ROAR_HEXAGON_TOOLCHAIN=/nonexistent \
      ANDROID_HOME="$ANDROID_HOME" \
      ANDROID_SDK_ROOT="$ANDROID_HOME" \
      ./gradlew --no-daemon --console=plain "${extra[@]}" "$@"
  ) >"$log_file" 2>&1; then
    echo "--- Gradle failed (last 80 lines of $log_file) ---" >&2
    tail -n 80 "$log_file" >&2 || true
    return 1
  fi
}

assert_apk_and_build() {
  local case_name="$1"
  local apk="$2"
  local apk_check="$3"
  local hexagon="$4"
  local gradle_log="$5"
  shift 5
  local roar_dirs=("$@")

  if [ ! -f "$apk" ]; then
    echo "error [$case_name]: expected release APK not found at $apk" >&2
    return 1
  fi

  local check_args=()
  if [ "$hexagon" -eq 0 ]; then
    check_args+=(--no-hexagon)
  fi
  if ! bash "$apk_check" "${check_args[@]}" "$apk" >/dev/null; then
    echo "error [$case_name]: release-apk-check.sh failed for $apk" >&2
    bash "$apk_check" "${check_args[@]}" "$apk" >&2 || true
    return 1
  fi

  local entries="$WORK_DIR/${case_name}-apk-entries.txt"
  unzip -Z1 "$apk" > "$entries" || {
    echo "error [$case_name]: failed to list APK entries for $apk" >&2
    return 1
  }

  if ! grep -Fxq "lib/x86_64/libroar.so" "$entries"; then
    echo "error [$case_name]: APK is missing lib/x86_64/libroar.so" >&2
    return 1
  fi

  for retired in \
    "lib/arm64-v8a/libroar_vulkan.so" \
    "lib/arm64-v8a/libroar_hexagon.so" \
    "lib/x86_64/libroar_vulkan.so" \
    "lib/x86_64/libroar_hexagon.so" \
    "assets/dsp/libggml-htp-v75.so"; do
    if grep -Fxq "$retired" "$entries"; then
      echo "error [$case_name]: APK unexpectedly contains retired $retired" >&2
      return 1
    fi
  done

  if ! grep -Fxq "META-INF/roar/NOTICE" "$entries"; then
    echo "error [$case_name]: APK is missing META-INF/roar/NOTICE" >&2
    return 1
  fi

  if grep -Eq ':roar:(configureCMake|buildCMake|buildRustAndroidLibs|buildHexagonDspAssets)' "$gradle_log"; then
    echo "error [$case_name]: Gradle log shows a Roar native source build task ran:" >&2
    grep -E ':roar:(configureCMake|buildCMake|buildRustAndroidLibs|buildHexagonDspAssets)' "$gradle_log" | head -5 >&2
    return 1
  fi

  if [ "$case_name" = "maven" ] && grep -Eq '(configureCMake|buildCMake|buildRustAndroidLibs|buildHexagonDspAssets)' "$gradle_log"; then
    echo "error [$case_name]: Gradle log shows a native source build task ran in the Maven consumer app:" >&2
    grep -E '(configureCMake|buildCMake|buildRustAndroidLibs|buildHexagonDspAssets)' "$gradle_log" | head -5 >&2
    return 1
  fi

  local d cxx_found
  for d in "${roar_dirs[@]}"; do
    [ -d "$d" ] || continue
    cxx_found="$(find -L "$d" -maxdepth 3 -type d -name '.cxx' 2>/dev/null || true)"
    if [ -n "$cxx_found" ]; then
      echo "error [$case_name]: unexpected .cxx directory under $d:" >&2
      echo "$cxx_found" >&2
      return 1
    fi
  done
}

# --- Case 1: Plain Android Maven consumer ---
run_case_maven() {
  local repo_dir="$WORK_DIR/maven-repo"
  local app_dir="$WORK_DIR/maven-app"
  local log_file="$LOGS_DIR/maven.log"
  local apk="$app_dir/app/build/outputs/apk/release/app-release.apk"

  rm -rf "$repo_dir" "$app_dir" || return 1
  mkdir -p "$repo_dir" "$app_dir/app/src/main/java/dev/azaeldrm/roar/smoke" || return 1

  unzip -q "$MAVEN_ZIP" -d "$repo_dir" || {
    echo "error [maven]: failed to extract $MAVEN_ZIP" >&2
    return 1
  }

  cp "$REPO_ROOT/android-core/gradlew" "$app_dir/gradlew" || return 1
  cp "$REPO_ROOT/android-core/gradlew.bat" "$app_dir/gradlew.bat" || return 1
  mkdir -p "$app_dir/gradle/wrapper" || return 1
  cp "$REPO_ROOT/android-core/gradle/wrapper/gradle-wrapper.jar" "$app_dir/gradle/wrapper/" || return 1
  cp "$REPO_ROOT/android-core/gradle/wrapper/gradle-wrapper.properties" "$app_dir/gradle/wrapper/" || return 1
  chmod +x "$app_dir/gradlew" || return 1

  cat > "$app_dir/gradle.properties" <<'EOF' || return 1
org.gradle.jvmargs=-Xmx2g
android.useAndroidX=false
EOF

  cat > "$app_dir/settings.gradle" <<EOF || return 1
pluginManagement {
  repositories {
    google()
    mavenCentral()
    gradlePluginPortal()
  }
  resolutionStrategy {
    eachPlugin {
      if (requested.id.id == "com.android.application" || requested.id.id == "com.android.library") {
        useModule("com.android.tools.build:gradle:${AGP_VERSION}")
      } else if (requested.id.id == "org.jetbrains.kotlin.android") {
        useModule("org.jetbrains.kotlin:kotlin-gradle-plugin:${KOTLIN_VERSION}")
      }
    }
  }
}

dependencyResolutionManagement {
  repositoriesMode.set(RepositoriesMode.PREFER_SETTINGS)
  repositories {
    maven { url = uri(file("${repo_dir}")) }
    google()
    mavenCentral()
  }
}

rootProject.name = "roar-maven-smoke"
include ':app'
EOF

  keytool -genkeypair -noprompt \
    -keystore "$app_dir/smoke-release.jks" \
    -storepass smoke123 -keypass smoke123 \
    -alias smoke \
    -dname "CN=Roar Smoke, O=Roar, C=US" \
    -keyalg RSA -keysize 2048 -validity 2 >/dev/null 2>&1 || {
    echo "error [maven]: keytool failed to generate throwaway signing keystore" >&2
    return 1
  }

  cat > "$app_dir/app/build.gradle" <<EOF || return 1
plugins {
  id 'com.android.application'
}

if (extensions.findByName('kotlin') == null) {
  apply plugin: 'org.jetbrains.kotlin.android'
}

android {
  namespace 'dev.azaeldrm.roar.smoke'
  compileSdk 36

  defaultConfig {
    applicationId 'dev.azaeldrm.roar.smoke.maven'
    minSdk 31
    targetSdk 36
    versionCode 1
    versionName '1.0'
  }

  signingConfigs {
    release {
      storeFile file('../smoke-release.jks')
      storePassword 'smoke123'
      keyAlias 'smoke'
      keyPassword 'smoke123'
    }
  }

  buildTypes {
    release {
      debuggable false
      minifyEnabled true
      proguardFiles getDefaultProguardFile('proguard-android-optimize.txt')
      signingConfig signingConfigs.release
    }
  }

  compileOptions {
    sourceCompatibility JavaVersion.VERSION_17
    targetCompatibility JavaVersion.VERSION_17
  }

  packaging {
    jniLibs {
      useLegacyPackaging = true
    }
  }
}

dependencies {
  implementation "dev.azaeldrm.roar:roar-android:${STRIPPED_VERSION}"
}
EOF

  cat > "$app_dir/app/src/main/AndroidManifest.xml" <<'EOF' || return 1
<?xml version="1.0" encoding="utf-8"?>
<manifest xmlns:android="http://schemas.android.com/apk/res/android">
  <application android:label="Roar Maven Smoke">
    <activity
      android:name=".SmokeActivity"
      android:exported="true">
      <intent-filter>
        <action android:name="android.intent.action.MAIN" />
        <category android:name="android.intent.category.LAUNCHER" />
      </intent-filter>
    </activity>
  </application>
</manifest>
EOF

  cat > "$app_dir/app/src/main/java/dev/azaeldrm/roar/smoke/SmokeActivity.kt" <<'EOF' || return 1
package dev.azaeldrm.roar.smoke

import android.app.Activity
import android.os.Bundle
import android.widget.TextView
import dev.azaeldrm.roar.HardwareEvent
import dev.azaeldrm.roar.HardwareListener
import dev.azaeldrm.roar.ModelState
import dev.azaeldrm.roar.Roar
import dev.azaeldrm.roar.RoarException
import dev.azaeldrm.roar.RoarModelStore
import dev.azaeldrm.roar.RoarOptions
import dev.azaeldrm.roar.Route
import dev.azaeldrm.roar.TranscribeOptions
import dev.azaeldrm.roar.TranscribeResult
import java.io.File

class SmokeActivity : Activity() {
  private var store: RoarModelStore? = null

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)
    val modelStore = RoarModelStore(this, listener = RoarModelStore.Listener { _: ModelState -> })
    store = modelStore
    val first = modelStore.models.first()
    val state = modelStore.modelState(first)
    val info = StringBuilder()
    val options = RoarOptions(route = Route.AUTO, lowPriority = true, skipRoutes = emptySet())
    val txOptions = TranscribeOptions(language = "en")
    val hwListener = HardwareListener { event: HardwareEvent ->
      info.append("${event.type}:${event.route}:${event.reason}:${event.waitedMs}")
    }
    try {
      Roar.verifyModel(File(filesDir, "missing.gguf"))
    } catch (e: RoarException) {
      info.append("${e.kind}:${e.retryable}")
    }
    // Reference Roar.load / transcribe / yield / resume / close so R8 keeps the full public API.
    val smokeRef: (File) -> TranscribeResult = { file ->
      Roar.load(this, file, options).use { engine ->
        engine.hardwareListener = hwListener
        engine.yieldHardware(0)
        engine.resumeHardware()
        val res = engine.transcribe(FloatArray(0), txOptions)
        info.append("${engine.model.id}:${engine.route}:${res.route}:${res.swapMs}:${res.fallbackReason}")
        res
      }
    }
    val view = TextView(this)
    view.text = "${modelStore.models.size}:${state.status}:npu=${Roar.isSupported(this, Route.NPU)}:gpu=${Roar.isSupported(this, Route.GPU)}:${smokeRef.hashCode()}:$info"
    setContentView(view)
  }

  override fun onDestroy() {
    store?.close()
    store = null
    super.onDestroy()
  }
}
EOF

  rm -f "$apk" || return 1
  run_gradle "$app_dir" "$log_file" :app:assembleRelease || return 1

  assert_apk_and_build maven "$apk" "$REPO_ROOT/scripts/release-apk-check.sh" 1 "$log_file" "$app_dir" || return 1
  LAST_APK_SIZE="$(apk_size_mb "$apk")" || return 1

  if [ "$KEEP" -eq 0 ]; then
    rm -rf "$app_dir" "$repo_dir" || return 1
  fi
}

# --- Shared Expo consumer helpers ---
create_and_configure_expo_app() {
  local app_dir="$1"
  local android_pkg="$2"
  local roar_spec="$3"
  local log_file="$4"
  local parent_dir app_name

  parent_dir="$(dirname "$app_dir")" || return 1
  app_name="$(basename "$app_dir")" || return 1
  rm -rf "$app_dir" || return 1
  mkdir -p "$parent_dir" || return 1

  if ! (
    cd "$parent_dir" &&
    CI=1 npx --yes create-expo-app "$app_name" --template "$EXPO_TEMPLATE" --yes
  ) >"$log_file" 2>&1; then
    echo "--- create-expo-app failed (last 60 lines of $log_file) ---" >&2
    tail -n 60 "$log_file" >&2 || true
    return 1
  fi

  if ! (
    cd "$app_dir" &&
    npm install --no-audit --no-fund "$roar_spec"
  ) >>"$log_file" 2>&1; then
    echo "--- npm install $roar_spec failed (last 60 lines of $log_file) ---" >&2
    tail -n 60 "$log_file" >&2 || true
    return 1
  fi

  node - "$app_dir/app.json" "$android_pkg" <<'JS' || return 1
const fs = require("node:fs");
const [appJsonPath, androidPkg] = process.argv.slice(2);
const cfg = JSON.parse(fs.readFileSync(appJsonPath, "utf8"));
cfg.expo = cfg.expo || {};
cfg.expo.android = cfg.expo.android || {};
cfg.expo.android.package = androidPkg;
const plugins = Array.isArray(cfg.expo.plugins) ? cfg.expo.plugins : [];
if (!plugins.some((p) => p === "roar" || (Array.isArray(p) && p[0] === "roar"))) {
  plugins.push("roar");
}
cfg.expo.plugins = plugins;
fs.writeFileSync(appJsonPath, JSON.stringify(cfg, null, 2) + "\n");
JS

  cat > "$app_dir/App.tsx" <<'EOF' || return 1
import React from "react";
import { Text, View } from "react-native";
import {
  MODELS,
  gpuSupported,
  npuSupported,
  recommendedModel,
  useModelStates,
  vulkanSupported,
} from "roar";

export default function App() {
  const states = useModelStates();
  const model = recommendedModel({ gpu: gpuSupported(), npu: npuSupported() });
  const count = states ? Object.keys(states).length : 0;
  return (
    <View>
      <Text>{`${MODELS.length}:${model}:${count}:${vulkanSupported()}`}</Text>
    </View>
  );
}
EOF

  if ! (
    cd "$app_dir" &&
    CI=1 npx expo prebuild -p android --no-install
  ) >>"$log_file" 2>&1; then
    echo "--- expo prebuild failed (last 60 lines of $log_file) ---" >&2
    tail -n 60 "$log_file" >&2 || true
    return 1
  fi
}

EXPO_APP_DIR="$WORK_DIR/expo-app"
EXPO_APP_READY=0

ensure_expo_app() {
  if [ "$EXPO_APP_READY" -eq 1 ] && [ -d "$EXPO_APP_DIR/android" ]; then
    return 0
  fi
  create_and_configure_expo_app \
    "$EXPO_APP_DIR" \
    "dev.azaeldrm.roar.smoke.expo" \
    "$ROAR_TGZ" \
    "$LOGS_DIR/expo-setup.log" || return 1
  EXPO_APP_READY=1
}

# --- Case 2: Expo prebuilt consumer (Hexagon ON) ---
run_case_expo() {
  local log_file="$LOGS_DIR/expo.log"
  local apk="$EXPO_APP_DIR/android/app/build/outputs/apk/release/app-release.apk"
  local apk_check="$EXPO_APP_DIR/node_modules/roar/scripts/release-apk-check.sh"

  ensure_expo_app || return 1
  rm -f "$apk" || return 1
  run_gradle "$EXPO_APP_DIR/android" "$log_file" :app:assembleRelease || return 1

  assert_apk_and_build expo "$apk" "$apk_check" 1 "$log_file" "$EXPO_APP_DIR/node_modules/roar" || return 1
  LAST_APK_SIZE="$(apk_size_mb "$apk")" || return 1

  if [ "$KEEP" -eq 0 ] && ! case_selected expo-no-hexagon; then
    rm -rf "$EXPO_APP_DIR" || return 1
    EXPO_APP_READY=0
  fi
}

# --- Case 3: Expo prebuilt consumer (Hexagon OFF, reusing expo app folder) ---
run_case_expo_no_hexagon() {
  local log_file="$LOGS_DIR/expo-no-hexagon.log"
  local apk="$EXPO_APP_DIR/android/app/build/outputs/apk/release/app-release.apk"
  local apk_check="$EXPO_APP_DIR/node_modules/roar/scripts/release-apk-check.sh"

  ensure_expo_app || return 1
  rm -f "$apk" || return 1
  run_gradle "$EXPO_APP_DIR/android" "$log_file" :app:assembleRelease -ProarHexagon=false || return 1

  assert_apk_and_build expo-no-hexagon "$apk" "$apk_check" 0 "$log_file" "$EXPO_APP_DIR/node_modules/roar" || return 1
  LAST_APK_SIZE="$(apk_size_mb "$apk")" || return 1

  if [ "$KEEP" -eq 0 ]; then
    rm -rf "$EXPO_APP_DIR" || return 1
    EXPO_APP_READY=0
  fi
}

# --- Case 4: Source checkout with -ProarPrebuiltDir=<extracted native tarball> ---
run_case_prebuilt_dir() {
  local native_dir="$WORK_DIR/native-prebuilt"
  local src_dir="$WORK_DIR/roar-source"
  local app_dir="$WORK_DIR/prebuilt-app"
  local setup_log="$LOGS_DIR/prebuilt-dir-setup.log"
  local log_file="$LOGS_DIR/prebuilt-dir.log"
  local apk="$app_dir/android/app/build/outputs/apk/release/app-release.apk"

  rm -rf "$native_dir" "$src_dir" "$app_dir" || return 1
  mkdir -p "$native_dir" "$src_dir" || return 1

  tar -xzf "$NATIVE_TARBALL" -C "$native_dir" || {
    echo "error [prebuilt-dir]: failed to extract $NATIVE_TARBALL" >&2
    return 1
  }

  # Copy tracked and non-ignored source files from this checkout without mutating the repo.
  python3 - "$REPO_ROOT" "$src_dir" <<'PY' || return 1
import os, shutil, subprocess, sys

repo_root, dst_root = sys.argv[1], sys.argv[2]
raw = subprocess.check_output(
    ["git", "-C", repo_root, "ls-files", "-co", "--exclude-standard", "-z"]
)
for entry in raw.split(b"\x00"):
    if not entry:
        continue
    rel = entry.decode("utf-8")
    src = os.path.join(repo_root, rel)
    if not os.path.lexists(src) or os.path.isdir(src):
        continue
    dst = os.path.join(dst_root, rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.islink(src):
        os.symlink(os.readlink(src), dst)
    else:
        shutil.copy2(src, dst)
PY

  # Build dist/ directly into the copied source tree so the git checkout stays untouched.
  if [ -x "$REPO_ROOT/node_modules/.bin/tsc" ]; then
    "$REPO_ROOT/node_modules/.bin/tsc" -p "$REPO_ROOT/tsconfig.build.json" --outDir "$src_dir/dist" || return 1
  elif [ -f "$REPO_ROOT/dist/index.js" ]; then
    cp -a "$REPO_ROOT/dist" "$src_dir/dist" || return 1
  else
    echo "error [prebuilt-dir]: neither node_modules/.bin/tsc nor dist/index.js is available" >&2
    return 1
  fi

  if [ -e "$src_dir/android-core/prebuilt" ]; then
    echo "error [prebuilt-dir]: source copy unexpectedly contains android-core/prebuilt" >&2
    return 1
  fi

  create_and_configure_expo_app \
    "$app_dir" \
    "dev.azaeldrm.roar.smoke.prebuilt" \
    "file:$src_dir" \
    "$setup_log" || return 1

  # npm install file:... creates a symlink outside the app directory, so Metro needs
  # watchFolders + nodeModulesPaths to resolve peer dependencies (react, react-native).
  node - "$app_dir/metro.config.js" "$src_dir" <<'JS' || return 1
const fs = require("node:fs");
const [cfgPath, srcDir] = process.argv.slice(2);
const body = [
  'const path = require("node:path");',
  'const { getDefaultConfig } = require("expo/metro-config");',
  "",
  "const config = getDefaultConfig(__dirname);",
  `config.watchFolders = [path.resolve(${JSON.stringify(srcDir)})];`,
  'config.resolver.nodeModulesPaths = [path.resolve(__dirname, "node_modules")];',
  "module.exports = config;",
  "",
].join("\n");
fs.writeFileSync(cfgPath, body);
JS

  rm -f "$apk" || return 1
  run_gradle "$app_dir/android" "$log_file" :app:assembleRelease "-ProarPrebuiltDir=$native_dir" || return 1

  assert_apk_and_build prebuilt-dir "$apk" "$src_dir/scripts/release-apk-check.sh" 1 "$log_file" \
    "$src_dir" "$app_dir/node_modules/roar" || return 1
  LAST_APK_SIZE="$(apk_size_mb "$apk")" || return 1

  if [ "$KEEP" -eq 0 ]; then
    rm -rf "$app_dir" "$src_dir" "$native_dir" || return 1
  fi
}

FAILURES=0
RESULTS=()

for c in "${SELECTED_CASES[@]}"; do
  LAST_APK_SIZE=""
  rc=0
  case "$c" in
    maven)           run_case_maven           || rc=$? ;;
    expo)            run_case_expo            || rc=$? ;;
    expo-no-hexagon) run_case_expo_no_hexagon || rc=$? ;;
    prebuilt-dir)    run_case_prebuilt_dir    || rc=$? ;;
  esac
  if [ "$rc" -eq 0 ]; then
    line="PASS $c (${LAST_APK_SIZE})"
    echo "$line"
    RESULTS+=("$line")
  else
    line="FAIL $c (exit $rc)"
    echo "$line" >&2
    RESULTS+=("$line")
    FAILURES=$((FAILURES + 1))
  fi
done

if [ "$KEEP" -eq 1 ]; then
  echo "Kept working directory: $WORK_DIR"
fi

if [ "$FAILURES" -gt 0 ]; then
  exit 1
fi
