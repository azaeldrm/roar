import 'package:flutter/services.dart';

import 'channel_contract.dart';

/// Platform paths and ABI capabilities reported by the Android plugin.
final class RoarAndroidEnvironment {
  /// Creates a [RoarAndroidEnvironment].
  const RoarAndroidEnvironment({
    required this.dspLibDir,
    required this.vulkanCacheDir,
    required this.supportedAbis,
  });

  /// Directory containing the extracted Hexagon DSP skeleton libraries
  /// (`libroar_dsp_skel_v{73,75,79}.so`), or `null` if Hexagon assets are not
  /// packaged.
  final String? dspLibDir;

  /// App-private cache directory for Vulkan pipeline caches.
  final String? vulkanCacheDir;

  /// Android `Build.SUPPORTED_ABIS` in preference order.
  final List<String> supportedAbis;

  /// Whether `arm64-v8a` is supported by this device.
  bool get supportsArm64 => supportedAbis.contains('arm64-v8a');

  @override
  String toString() =>
      'RoarAndroidEnvironment(dspLibDir: $dspLibDir, '
      'vulkanCacheDir: $vulkanCacheDir, supportedAbis: $supportedAbis)';
}

/// Method channel bridge to `dev.azaeldrm.roar.flutter.RoarFlutterPlugin` for
/// direct FFI environment helpers.
abstract final class RoarPlatformChannel {
  /// MethodChannel name shared with the Android Kotlin plugin.
  static const String channelName = RoarChannelContract.methodChannelName;

  static const MethodChannel _channel = MethodChannel(channelName);

  /// Atomically extracts `assets/dsp/libroar_dsp_skel_v{73,75,79}.so` on
  /// Android and returns its directory path, or `null` if unavailable.
  static Future<String?> prepareHexagonDsp() {
    return _channel.invokeMethod<String>(
      RoarChannelContract.methodPrepareHexagonDsp,
    );
  }

  /// Returns the app-private cache directory for Vulkan pipeline caches.
  static Future<String?> getVulkanCacheDir() {
    return _channel.invokeMethod<String>(
      RoarChannelContract.methodGetVulkanCacheDir,
    );
  }

  /// Returns the device's supported ABIs (`Build.SUPPORTED_ABIS`).
  static Future<List<String>> getSupportedAbis() async {
    final result = await _channel.invokeListMethod<String>(
      RoarChannelContract.methodGetSupportedAbis,
    );
    return List<String>.unmodifiable(result ?? const <String>[]);
  }

  /// Fetches DSP directory, Vulkan cache directory, and supported ABIs in one call.
  static Future<RoarAndroidEnvironment> getEnvironment() async {
    final map = await _channel.invokeMapMethod<String, Object?>(
      RoarChannelContract.methodGetEnvironment,
    );
    final rawAbis = map?['supportedAbis'];
    final abis = rawAbis is List
        ? rawAbis.whereType<String>().toList(growable: false)
        : const <String>[];
    return RoarAndroidEnvironment(
      dspLibDir: map?['dspLibDir'] as String?,
      vulkanCacheDir: map?['vulkanCacheDir'] as String?,
      supportedAbis: List<String>.unmodifiable(abis),
    );
  }
}
