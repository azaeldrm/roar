import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'android_types.dart';
import 'channel_contract.dart';
import 'roar_flutter.dart';

/// Replaceable platform interface for Android's bundled `dev.azaeldrm.roar.Roar`
/// engine.
///
/// Swap [instance] in tests to exercise controllers and widgets without an
/// Android device.
abstract class RoarAndroidPlatform {
  /// The active platform implementation. Replace in tests or custom hosts.
  static RoarAndroidPlatform instance = MethodChannelRoarAndroidPlatform();

  /// Restores the default [MethodChannelRoarAndroidPlatform].
  @visibleForTesting
  static void resetInstance() {
    instance = MethodChannelRoarAndroidPlatform();
  }

  /// Whether Android's bundled Kotlin `Roar` engine is available on this host.
  bool get isAvailable;

  /// Built-in catalog model IDs (`["whisper", "whisperSmall", "nano", "cohere2b",
  /// "parakeetUltra", "parakeet110m"]`).
  Future<List<String>> models();

  /// Currently registered custom model IDs.
  Future<List<String>> registeredModels();

  /// Whether Hexagon v75 NPU + packaged DSP asset are supported on this phone.
  Future<bool> npuSupported();

  /// Whether the Vulkan GPU engine is usable on this phone (same as [vulkanSupported]).
  Future<bool> gpuSupported();

  /// Whether Vulkan GPU execution is supported and enabled on this phone.
  Future<bool> vulkanSupported();

  /// Refreshes and returns the download/readiness state of [model].
  Future<RoarModelState> modelState(String model);

  /// Starts or resumes downloading [model].
  Future<void> downloadModel(String model, {RoarDownloadOptions? options});

  /// Enables or disables downloads over metered mobile data.
  Future<void> setMobileDataDownloads(bool allow);

  /// Sets or clears (`url == null`) a persistent HTTPS download mirror for [id].
  Future<void> setModelMirror(String id, String? url);

  /// Stops work using [model], unloads it, and deletes its files.
  Future<void> deleteModel(String model);

  /// Registers a custom GGUF [model] and returns its current [RoarModelState].
  Future<RoarModelState> registerModel(RoarAndroidCustomModel model);

  /// Stops work using custom model [id], unloads it, and deletes downloaded files.
  Future<void> unregisterModel(String id);

  /// Checks whether `RECORD_AUDIO` permission is already granted.
  Future<bool> checkMicrophonePermission();

  /// Requests `RECORD_AUDIO` permission through the attached Android Activity.
  Future<RoarMicrophonePermission> requestMicrophonePermission();

  /// Opens the microphone and starts recording for [model] with optional [hints]
  /// and opt-in [live] transcript updates.
  Future<void> start(String model, {String? hints, bool live = false});

  /// Stops recording and returns the final transcript, or `null` if cancelled/idle.
  Future<RoarHeard?> stop({String? hints});

  /// Drops any active recording or aborts an in-flight transcription.
  Future<void> cancel();

  /// Transcribes a 16 kHz mono WAV file at [path] using [model].
  Future<RoarHeard?> transcribeFile(String model, String path, {String? hints});

  /// Preloads and warms up [model], returning load metadata or `null` if skipped.
  Future<RoarLoadResult?> load(String model);

  /// Queues unloading the currently loaded model; returns `true` if unloaded.
  Future<bool> unload();

  /// Broadcast stream of live microphone levels (~20 Hz while recording).
  Stream<RoarLevelEvent> get levelStream;

  /// Broadcast stream of live `{committed, partial}` transcript updates when
  /// started with `live: true`.
  Stream<RoarTranscriptEvent> get transcriptStream =>
      const Stream<RoarTranscriptEvent>.empty();

  /// Broadcast stream of model download and readiness updates.
  Stream<RoarModelState> get modelStateStream;
}

/// Default [RoarAndroidPlatform] backed by Flutter's MethodChannel and EventChannels.
class MethodChannelRoarAndroidPlatform extends RoarAndroidPlatform {
  /// Creates a [MethodChannelRoarAndroidPlatform].
  MethodChannelRoarAndroidPlatform({
    MethodChannel? methodChannel,
    EventChannel? levelChannel,
    EventChannel? transcriptChannel,
    EventChannel? modelStateChannel,
  }) : _methodChannel =
           methodChannel ??
           const MethodChannel(RoarChannelContract.methodChannelName),
       _levelChannel =
           levelChannel ??
           const EventChannel(RoarChannelContract.levelEventChannelName),
       _transcriptChannel =
           transcriptChannel ??
           const EventChannel(RoarChannelContract.transcriptEventChannelName),
       _modelStateChannel =
           modelStateChannel ??
           const EventChannel(RoarChannelContract.modelStateEventChannelName);

  final MethodChannel _methodChannel;
  final EventChannel _levelChannel;
  final EventChannel _transcriptChannel;
  final EventChannel _modelStateChannel;

  Stream<RoarLevelEvent>? _cachedLevelStream;
  Stream<RoarTranscriptEvent>? _cachedTranscriptStream;
  Stream<RoarModelState>? _cachedModelStateStream;

  @override
  bool get isAvailable => !kIsWeb && RoarFlutter.isAndroidHost;

  void _requireAvailable() {
    if (!isAvailable) {
      throw RoarVoiceError(
        RoarVoiceErrorCode.noContext,
        roarVoiceErrorLines[RoarVoiceErrorCode.noContext]!,
      );
    }
  }

  Future<T> _invoke<T>(String method, [Object? arguments]) async {
    _requireAvailable();
    try {
      return await _methodChannel.invokeMethod<T>(method, arguments) as T;
    } on PlatformException catch (e) {
      throw RoarVoiceError.fromError(e);
    } on MissingPluginException catch (e) {
      throw RoarVoiceError.fromError(e);
    }
  }

  Future<T?> _invokeNullable<T>(String method, [Object? arguments]) async {
    _requireAvailable();
    try {
      return await _methodChannel.invokeMethod<T>(method, arguments);
    } on PlatformException catch (e) {
      throw RoarVoiceError.fromError(e);
    } on MissingPluginException catch (e) {
      throw RoarVoiceError.fromError(e);
    }
  }

  @override
  Future<List<String>> models() async {
    _requireAvailable();
    try {
      final list = await _methodChannel.invokeListMethod<String>(
        RoarChannelContract.methodModels,
      );
      return List<String>.unmodifiable(list ?? const <String>[]);
    } on PlatformException catch (e) {
      throw RoarVoiceError.fromError(e);
    } on MissingPluginException catch (e) {
      throw RoarVoiceError.fromError(e);
    }
  }

  @override
  Future<List<String>> registeredModels() async {
    _requireAvailable();
    try {
      final list = await _methodChannel.invokeListMethod<String>(
        RoarChannelContract.methodRegisteredModels,
      );
      return List<String>.unmodifiable(list ?? const <String>[]);
    } on PlatformException catch (e) {
      throw RoarVoiceError.fromError(e);
    } on MissingPluginException catch (e) {
      throw RoarVoiceError.fromError(e);
    }
  }

  @override
  Future<bool> npuSupported() async =>
      (await _invokeNullable<bool>(RoarChannelContract.methodNpuSupported)) ??
      false;

  @override
  Future<bool> gpuSupported() async =>
      (await _invokeNullable<bool>(RoarChannelContract.methodGpuSupported)) ??
      false;

  @override
  Future<bool> vulkanSupported() async =>
      (await _invokeNullable<bool>(
        RoarChannelContract.methodVulkanSupported,
      )) ??
      false;

  @override
  Future<RoarModelState> modelState(String model) async {
    final map = await _invoke<Map<Object?, Object?>>(
      RoarChannelContract.methodModelState,
      <String, Object?>{'model': model},
    );
    return RoarModelState.fromMap(map);
  }

  @override
  Future<void> downloadModel(
    String model, {
    RoarDownloadOptions? options,
  }) async {
    await _invokeNullable<void>(
      RoarChannelContract.methodDownloadModel,
      <String, Object?>{
        'model': model,
        'mobileData': options?.mobileData ?? false,
        'url': options?.url,
        'sha256': options?.sha256,
      },
    );
  }

  @override
  Future<void> setMobileDataDownloads(bool allow) async {
    await _invokeNullable<void>(
      RoarChannelContract.methodSetMobileDataDownloads,
      <String, Object?>{'allow': allow},
    );
  }

  @override
  Future<void> setModelMirror(String id, String? url) async {
    await _invokeNullable<void>(
      RoarChannelContract.methodSetModelMirror,
      <String, Object?>{'id': id, 'url': url},
    );
  }

  @override
  Future<void> deleteModel(String model) async {
    await _invokeNullable<void>(
      RoarChannelContract.methodDeleteModel,
      <String, Object?>{'model': model},
    );
  }

  @override
  Future<RoarModelState> registerModel(RoarAndroidCustomModel model) async {
    final map = await _invoke<Map<Object?, Object?>>(
      RoarChannelContract.methodRegisterModel,
      <String, Object?>{'model': model.toMap()},
    );
    return RoarModelState.fromMap(map);
  }

  @override
  Future<void> unregisterModel(String id) async {
    await _invokeNullable<void>(
      RoarChannelContract.methodUnregisterModel,
      <String, Object?>{'id': id},
    );
  }

  @override
  Future<bool> checkMicrophonePermission() async =>
      (await _invokeNullable<bool>(
        RoarChannelContract.methodCheckMicrophonePermission,
      )) ??
      false;

  @override
  Future<RoarMicrophonePermission> requestMicrophonePermission() async {
    final raw = await _invokeNullable<String>(
      RoarChannelContract.methodRequestMicrophonePermission,
    );
    return RoarMicrophonePermission.fromWireName(raw);
  }

  @override
  Future<void> start(String model, {String? hints, bool live = false}) async {
    await _invokeNullable<void>(
      RoarChannelContract.methodStart,
      <String, Object?>{'model': model, 'hints': hints, if (live) 'live': true},
    );
  }

  @override
  Future<RoarHeard?> stop({String? hints}) async {
    final map = await _invokeNullable<Map<Object?, Object?>>(
      RoarChannelContract.methodStop,
      <String, Object?>{'hints': hints},
    );
    if (map == null) return null;
    return RoarHeard.fromMap(map);
  }

  @override
  Future<void> cancel() async {
    await _invokeNullable<void>(RoarChannelContract.methodCancel);
  }

  @override
  Future<RoarHeard?> transcribeFile(
    String model,
    String path, {
    String? hints,
  }) async {
    final map = await _invokeNullable<Map<Object?, Object?>>(
      RoarChannelContract.methodTranscribeFile,
      <String, Object?>{'model': model, 'path': path, 'hints': hints},
    );
    if (map == null) return null;
    return RoarHeard.fromMap(map);
  }

  @override
  Future<RoarLoadResult?> load(String model) async {
    final map = await _invokeNullable<Map<Object?, Object?>>(
      RoarChannelContract.methodLoad,
      <String, Object?>{'model': model},
    );
    if (map == null) return null;
    return RoarLoadResult.fromMap(map);
  }

  @override
  Future<bool> unload() async =>
      (await _invokeNullable<bool>(RoarChannelContract.methodUnload)) ?? false;

  @override
  Stream<RoarLevelEvent> get levelStream {
    if (!isAvailable) {
      return const Stream<RoarLevelEvent>.empty();
    }
    return _cachedLevelStream ??= _levelChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => RoarLevelEvent.fromMap(event as Map<Object?, Object?>));
  }

  @override
  Stream<RoarTranscriptEvent> get transcriptStream {
    if (!isAvailable) {
      return const Stream<RoarTranscriptEvent>.empty();
    }
    return _cachedTranscriptStream ??= _transcriptChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map(
          (event) =>
              RoarTranscriptEvent.fromMap(event as Map<Object?, Object?>),
        );
  }

  @override
  Stream<RoarModelState> get modelStateStream {
    if (!isAvailable) {
      return const Stream<RoarModelState>.empty();
    }
    return _cachedModelStateStream ??= _modelStateChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => RoarModelState.fromMap(event as Map<Object?, Object?>));
  }
}
