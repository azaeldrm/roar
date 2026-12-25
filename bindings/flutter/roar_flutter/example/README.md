# roar_flutter_example

Example Flutter app for `roar_flutter`.

## Android build

Download and unzip the `roar-android` Maven repository from GitHub Releases, then
point `ROAR_MAVEN_REPO` (or `-ProarMavenRepo=<dir>`) at the unzipped folder
(`android/build.gradle.kts` already wires it into `allprojects { repositories { ... } }`):

```sh
curl -fsSLO https://github.com/azaeldrm/roar/releases/download/v0.3.0/roar-android-v0.3.0-maven.zip
unzip -q roar-android-v0.3.0-maven.zip -d roar-maven
ROAR_MAVEN_REPO="$PWD/roar-maven" flutter build apk --release --target-platform android-arm64
```

## Linux build

Provide the directory containing `libroar.so` via `ROAR_LIB_DIR`:

```sh
ROAR_LIB_DIR=/path/to/libroar/dir flutter build linux --release
```
