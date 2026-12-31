import 'dart:typed_data';

import 'package:flutter/foundation.dart';
import 'package:flutter/services.dart';

import 'android_types.dart';
import 'channel_contract.dart';
import 'roar_flutter.dart';

/// Replaceable platform interface for Android's Draft 7 `dev.azaeldrm.roar.Roar`
/// engine plus `RoarModelStore`, `RoarRecorder`, and `RoarWav` extras.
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

  // --- Draft 7 core engine contract ---

  /// Reports whether [route] is supported on this device.
  Future<bool> isSupported(Route route);

  /// Validates that the GGUF model file at [path] exists and is supported.
  Future<void> verifyModel(String path);

  /// Loads a model by catalog/custom [model] ID or direct file [path].
  Future<ModelInfo?> load({String? model, String? path, RoarOptions? options});

  /// Cancels any active work and unloads the currently loaded model.
  Future<bool> unload();

  /// Transcribes 16 kHz mono float PCM [samples] on the currently loaded model.
  Future<TranscribeResult> transcribe(
    Float32List samples, {
    TranscribeOptions? options,
  });

  /// Cancels [job] (or the current job when `job == 0`). Safe when idle.
  Future<void> cancel({int job = 0});

  /// Requests yielding NPU and GPU at the next safe point and waits up to [timeoutMs].
  Future<bool> yieldHardware({int timeoutMs = 1000});

  /// Resumes hardware use after [yieldHardware]. Never blocks.
  Future<void> resumeHardware();

  /// Whether the loaded engine is currently yielded.
  Future<bool> isHardwareYielded();

  /// Route the next job will try first, or `null` if no model is loaded.
  Future<Route?> currentRoute();

  /// Metadata describing the currently loaded model, or `null` if none is loaded.
  Future<ModelInfo?> modelInfo();

  // --- Model store extras ---

  /// Built-in catalog model IDs.
  Future<List<String>> models();

  /// Currently registered custom model IDs.
  Future<List<String>> registeredModels();

  /// Refreshes and returns the download/readiness state of [model].
  Future<RoarModelState> modelState(String model);

  /// Starts or resumes downloading [model].
  Future<void> downloadModel(String model, {RoarDownloadOptions? options});

  /// Enables or disables downloads over metered mobile data.
  Future<void> setMobileDataDownloads(bool allow);

  /// Sets or clears (`url == null`) a persistent HTTPS download mirror for [id].
  Future<void> setModelMirror(String id, String? url);

  /// Unloads [model] if loaded and deletes its downloaded files.
  Future<void> deleteModel(String model);

  /// Registers a custom GGUF [model] and returns its current [RoarModelState].
  Future<RoarModelState> registerModel(RoarAndroidCustomModel model);

  /// Unloads custom model [id] if loaded and deletes downloaded files.
  Future<void> unregisterModel(String id);

  // --- Microphone permission helpers ---

  /// Checks whether `RECORD_AUDIO` permission is already granted.
  Future<bool> checkMicrophonePermission();

  /// Requests `RECORD_AUDIO` permission through the attached Android Activity.
  Future<RoarMicrophonePermission> requestMicrophonePermission();

  // --- Recorder dictation & WAV file extras ---

  /// Opens the microphone and starts recording for [model] (or the loaded model).
  Future<void> start(
    String model, {
    String? hints,
    bool live = false,
    String? language,
    RoarOptions? options,
  });

  /// Stops recording and returns the combined [TranscribeResult], or `null` if idle.
  Future<TranscribeResult?> stop({String? hints});

  /// Transcribes a 16 kHz mono WAV file at [path] using [model] (or the loaded model).
  Future<TranscribeResult?> transcribeFile(
    String path, {
    String? model,
    String? hints,
    String? language,
    RoarOptions? options,
  });

  // --- Event streams ---

  /// Broadcast stream of live microphone levels (~20 Hz while recording).
  Stream<RoarLevelEvent> get levelStream;

  /// Broadcast stream of live `{committed, partial}` transcript updates.
  Stream<RoarTranscriptEvent> get transcriptStream =>
      const Stream<RoarTranscriptEvent>.empty();

  /// Broadcast stream of model download and readiness updates.
  Stream<RoarModelState> get modelStateStream;

  /// Broadcast stream of ordered Draft 7 hardware transition events.
  Stream<HardwareEvent> get hardwareEventStream =>
      const Stream<HardwareEvent>.empty();
}

/// Default [RoarAndroidPlatform] backed by Flutter's MethodChannel and EventChannels.
class MethodChannelRoarAndroidPlatform extends RoarAndroidPlatform {
  /// Creates a [MethodChannelRoarAndroidPlatform].
  MethodChannelRoarAndroidPlatform({
    MethodChannel? methodChannel,
    EventChannel? levelChannel,
    EventChannel? transcriptChannel,
    EventChannel? modelStateChannel,
    EventChannel? hardwareEventChannel,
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
           const EventChannel(RoarChannelContract.modelStateEventChannelName),
       _hardwareEventChannel =
           hardwareEventChannel ??
           const EventChannel(RoarChannelContract.hardwareEventChannelName);

  final MethodChannel _methodChannel;
  final EventChannel _levelChannel;
  final EventChannel _transcriptChannel;
  final EventChannel _modelStateChannel;
  final EventChannel _hardwareEventChannel;

  Stream<RoarLevelEvent>? _cachedLevelStream;
  Stream<RoarTranscriptEvent>? _cachedTranscriptStream;
  Stream<RoarModelState>? _cachedModelStateStream;
  Stream<HardwareEvent>? _cachedHardwareEventStream;

  @override
  bool get isAvailable => !kIsWeb && RoarFlutter.isAndroidHost;

  void _requireAvailable() {
    if (!isAvailable) {
      throw RoarVoiceError.core(
        ErrorKind.invalidUse,
        roarErrorLines[ErrorKind.invalidUse]!,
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
  Future<bool> isSupported(Route route) async =>
      (await _invokeNullable<bool>(
        RoarChannelContract.methodIsSupported,
        <String, Object?>{'route': route.wireName},
      )) ??
      false;

  @override
  Future<void> verifyModel(String path) async {
    await _invokeNullable<void>(
      RoarChannelContract.methodVerifyModel,
      <String, Object?>{'path': path},
    );
  }

  @override
  Future<ModelInfo?> load({
    String? model,
    String? path,
    RoarOptions? options,
  }) async {
    final map = await _invokeNullable<Map<Object?, Object?>>(
      RoarChannelContract.methodLoad,
      <String, Object?>{
        if (model != null) 'model': model,
        if (path != null) 'path': path,
        if (options != null) 'options': options.toMap(),
      },
    );
    if (map == null) return null;
    return ModelInfo.fromMap(map);
  }

  @override
  Future<bool> unload() async =>
      (await _invokeNullable<bool>(RoarChannelContract.methodUnload)) ?? false;

  @override
  Future<TranscribeResult> transcribe(
    Float32List samples, {
    TranscribeOptions? options,
  }) async {
    final map = await _invoke<Map<Object?, Object?>>(
      RoarChannelContract.methodTranscribe,
      <String, Object?>{
        'samples': samples,
        if (options != null) 'options': options.toMap(),
      },
    );
    return TranscribeResult.fromMap(map);
  }

  @override
  Future<void> cancel({int job = 0}) async {
    await _invokeNullable<void>(
      RoarChannelContract.methodCancel,
      job == 0 ? null : <String, Object?>{'job': job},
    );
  }

  @override
  Future<bool> yieldHardware({int timeoutMs = 1000}) async =>
      (await _invokeNullable<bool>(
        RoarChannelContract.methodYieldHardware,
        <String, Object?>{'timeoutMs': timeoutMs},
      )) ??
      true;

  @override
  Future<void> resumeHardware() async {
    await _invokeNullable<void>(RoarChannelContract.methodResumeHardware);
  }

  @override
  Future<bool> isHardwareYielded() async =>
      (await _invokeNullable<bool>(
        RoarChannelContract.methodIsHardwareYielded,
      )) ??
      false;

  @override
  Future<Route?> currentRoute() async {
    final raw = await _invokeNullable<String>(
      RoarChannelContract.methodCurrentRoute,
    );
    return raw == null ? null : Route.fromWireName(raw);
  }

  @override
  Future<ModelInfo?> modelInfo() async {
    final map = await _invokeNullable<Map<Object?, Object?>>(
      RoarChannelContract.methodModelInfo,
    );
    if (map == null) return null;
    return ModelInfo.fromMap(map);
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
  Future<void> start(
    String model, {
    String? hints,
    bool live = false,
    String? language,
    RoarOptions? options,
  }) async {
    await _invokeNullable<void>(
      RoarChannelContract.methodStart,
      <String, Object?>{
        'model': model,
        'hints': hints,
        if (live) 'live': true,
        if (language != null) 'language': language,
        if (options != null) 'options': options.toMap(),
      },
    );
  }

  @override
  Future<TranscribeResult?> stop({String? hints}) async {
    final map = await _invokeNullable<Map<Object?, Object?>>(
      RoarChannelContract.methodStop,
      <String, Object?>{'hints': hints},
    );
    if (map == null) return null;
    return TranscribeResult.fromMap(map);
  }

  @override
  Future<TranscribeResult?> transcribeFile(
    String path, {
    String? model,
    String? hints,
    String? language,
    RoarOptions? options,
  }) async {
    final map = await _invokeNullable<Map<Object?, Object?>>(
      RoarChannelContract.methodTranscribeFile,
      <String, Object?>{
        'path': path,
        if (model != null) 'model': model,
        'hints': hints,
        if (language != null) 'language': language,
        if (options != null) 'options': options.toMap(),
      },
    );
    if (map == null) return null;
    return TranscribeResult.fromMap(map);
  }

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

  @override
  Stream<HardwareEvent> get hardwareEventStream {
    if (!isAvailable) {
      return const Stream<HardwareEvent>.empty();
    }
    return _cachedHardwareEventStream ??= _hardwareEventChannel
        .receiveBroadcastStream()
        .where((event) => event is Map)
        .map((event) => HardwareEvent.fromMap(event as Map<Object?, Object?>));
  }
}
