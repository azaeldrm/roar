# Development, Source Builds & Releasing

This guide covers building Roar's native libraries from source, running the verification suite, and cutting releases. For normal app installation using prebuilt GitHub Release artifacts, see [`README.md`](../README.md).

## Source Builds (Android & Expo)

Gradle chooses prebuilt vs. source mode in this priority order:

1. `-ProarBuildFromSource=true` or non-empty `-ProarArmArch=...` (including Expo plugin `{ "armArch": "..." }`) — **source build** via Cargo/NDK.
2. `-ProarPrebuiltDir=<path>` or env `ROAR_PREBUILT_DIR` — **prebuilt** from that directory (same `lib/<abi>/libroar.so` + `dsp/` layout as `roar-native-android-<ver>.tar.gz`).
3. Bundled `android-core/prebuilt/` (present inside `roar-<ver>.tgz`) — **prebuilt** automatically.
4. Otherwise (for example, a local git checkout with `"roar": "file:../roar"`) — **source build** via Cargo/NDK.

Pass `-ProarVersion=<ver>` to override the Gradle library version (a leading `v` is stripped; by default Gradle reads `package.json`).

### Prerequisites

Install the Android Rust targets and Android NDK (which bundles `glslc` for compiling custom Vulkan compute shaders in `engine/shaders/` — no external Vulkan SDK is required):

```sh
rustup target add aarch64-linux-android x86_64-linux-android
sdkmanager "ndk;27.1.12297006"
```

Because Hexagon NPU acceleration is enabled by default on `arm64-v8a`, build the pinned upstream Apache-2.0 LLVM Hexagon toolchain once outside `node_modules/` (so `npm ci` does not wipe it), then export `ROAR_HEXAGON_TOOLCHAIN`:

```sh
scripts/build-hexagon-toolchain.sh ~/.cache/roar-llvm-hmx
export ROAR_HEXAGON_TOOLCHAIN="$HOME/.cache/roar-llvm-hmx/build"
```

Gradle looks for the toolchain root (containing `bin/clang`) in this order:
1. `-ProarHexagonToolchain=/path/to/llvm-hmx/build`
2. Environment variable `ROAR_HEXAGON_TOOLCHAIN`
3. Default path `<roar>/.local/toolchain/llvm-hmx/build` (used when `scripts/build-hexagon-toolchain.sh` is run with no arguments)

Gradle sync, JVM tests, and `x86_64`-only emulator builds work without LLVM. For an `arm64-v8a` source build without Hexagon NPU support, pass `-ProarHexagon=false` (or `{ "hexagon": false }` in the Expo plugin).

### Local Checkout with Prebuilt Native Libraries

When developing against a local git checkout (`"roar": "file:../roar"`), you can skip compiling Rust/Hexagon by extracting `roar-native-android-<ver>.tar.gz` and setting `ROAR_PREBUILT_DIR`:

```sh
mkdir -p roar-native && tar xzf roar-native-android-v<version>.tar.gz -C roar-native
export ROAR_PREBUILT_DIR="$PWD/roar-native"
```

Because npm symlinks `file:` dependencies, configure Metro in the host Expo app to watch the checkout:

```js
// metro.config.js
const path = require("node:path");
const { getDefaultConfig } = require("expo/metro-config");

const config = getDefaultConfig(__dirname);
config.watchFolders = [path.resolve(__dirname, "../roar")];
config.resolver.nodeModulesPaths = [path.resolve(__dirname, "node_modules")];
module.exports = config;
```

### Plain Android Source Include

Include `android-core/` directly in `settings.gradle` (keeping `engine/` and `core/` beside it):

```groovy
// settings.gradle
include ':roar'
project(':roar').projectDir = file('../roar/android-core')

// app/build.gradle
android {
  packaging { jniLibs { useLegacyPackaging = true } }
}
dependencies {
  implementation project(':roar')
}
```

### Verifying a Release APK

```sh
node_modules/roar/scripts/release-apk-check.sh android/app/build/outputs/apk/release/app-release.apk
# Or for a build without Hexagon (-ProarHexagon=false):
node_modules/roar/scripts/release-apk-check.sh --no-hexagon android/app/build/outputs/apk/release/app-release.apk
```

---

## Running Tests

```sh
npm install
npm run check
```

Requires JDK 17, Rust (`cargo`), `unzip`, and `zip` (no Android SDK or LLVM Hexagon toolchain required). `npm run check` verifies:

- Model catalog generation (`core/models.json` → `Catalog.kt` & `src/catalog.ts`)
- TypeScript build, strict typecheck, and Jest unit tests (including `fixSpelling` regression suite)
- Expo Config Plugin, APK check, Hexagon toolchain script, AAR verification, release packaging, native contract, and repository policy tests
- Rust workspace tests (`engine/`)
- Pure-Kotlin JVM tests (`jvm/`) against a host build of `libroar.so` (`--features jni`)

To run real-model engine tests, set `ROAR_TEST_MODEL` (a `.gguf` path) and `ROAR_TEST_WAV`. Connector suites (`bindings/rust`, `bindings/go`, `bindings/flutter/roar_dart`, `bindings/flutter/roar_flutter`) run against a host `libroar.so`; see each connector's README.

---

## Releasing (Maintainers)

1. Update `"version"` in `package.json` (`android-core/build.gradle` and `android/build.gradle` read it automatically; `-ProarVersion` overrides it for tagged builds), plus the connector manifests enforced by `npm run test:policy`.
2. Update version tags in connector READMEs and `site/setup.html`.
3. If the LLVM Hexagon toolchain pin or `scripts/build-hexagon-toolchain.sh` changed, run `.github/workflows/release.yml` once via `workflow_dispatch` on `main` to warm the default-branch cache.
4. Create and push annotated tags `v<version>` and `bindings/go/v<version>` on the same commit:
   ```sh
   git tag -a v<version> -m "Roar v<version>"
   git tag -a bindings/go/v<version> -m "Roar Go bindings v<version>"
   git push origin main v<version> bindings/go/v<version>
   ```
   The release workflow runs `npm run check`, builds and verifies the AAR (`scripts/build-aar.sh`, `scripts/verify-aar.sh`), packages all archives (`scripts/package-release.sh`), runs end-to-end consumer smoke builds (`scripts/consumer-smoke.sh`), and publishes `roar-android-v<ver>.aar`, `roar-android-v<ver>-maven.zip`, `roar-native-android-v<ver>.tar.gz`, `roar-v<ver>.tgz`, and `SHA256SUMS.txt`.
