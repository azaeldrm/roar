## Unreleased

* New built-in models: `parakeetUltra` and `parakeet110m`, and `RoarAndroidModelFamily.parakeet` for custom models.
* `RoarAndroid.recommendedModel()` returns `nano` on every device.

## 0.2.1

* OpenCL was removed from Roar: `RoarBackend.opencl` is deprecated, and Vulkan is the only GPU backend.
* `gpuSupported()` now equals `vulkanSupported()`.
* `RoarAndroid.recommendedModel()` returns `nano` on phones without a supported NPU.

## 0.2.0

* Initial Flutter plugin wrapping `roar_dart` with Android AAR integration, atomic Hexagon DSP extraction, Vulkan cache setup, single-library-per-process guard, and Linux/Windows CMake bundling.
