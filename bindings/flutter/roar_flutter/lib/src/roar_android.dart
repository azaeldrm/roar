import 'dart:typed_data';

import 'android_types.dart';
import 'roar_android_platform.dart';

/// Typed Dart client for Android's bundled Draft 7 `dev.azaeldrm.roar.Roar`
/// engine, plus `RoarModelStore`, `RoarRecorder`, and `RoarWav` extras.
///
/// Note: using [RoarAndroid] and a direct FFI `RoarEngine` at the same time
/// loads and holds two separate models in memory.
class RoarAndroid {
  /// Creates a [RoarAndroid] client backed by [platform] (defaults to
  /// [RoarAndroidPlatform.instance]).
  const RoarAndroid({RoarAndroidPlatform? platform}) : _platform = platform;

  /// Default client using [RoarAndroidPlatform.instance].
  static const RoarAndroid instance = RoarAndroid();

  final RoarAndroidPlatform? _platform;

  RoarAndroidPlatform get _effectivePlatform =>
      _platform ?? RoarAndroidPlatform.instance;

  /// Whether Android's bundled Kotlin `Roar` engine is available on this platform.
  bool get isAvailable => _effectivePlatform.isAvailable;

  // --- Draft 7 core engine contract ---

  /// Whether [route] is supported on this device.
  Future<bool> isSupported(Route route) => _effectivePlatform.isSupported(route);

  /// Validates that the GGUF model file at [path] exists and is supported.
  Future<void> verifyModel(String path) => _effectivePlatform.verifyModel(path);

  /// Loads a model by catalog/custom [model] ID or direct file [path].
  Future<ModelInfo?> load({
    String? model,
    String? path,
    RoarOptions? options,
  }) => _effectivePlatform.load(model: model, path: path, options: options);

  /// Cancels any active work and unloads the currently loaded model.
  Future<bool> unload() => _effectivePlatform.unload();

  /// Transcribes 16 kHz mono float PCM [samples] on the currently loaded model.
  Future<TranscribeResult> transcribe(
    Float32List samples, {
    TranscribeOptions? options,
  }) => _effectivePlatform.transcribe(samples, options: options);

  /// Cancels [job] (or the current job when `job == 0`). Safe when idle.
  Future<void> cancel({int job = 0}) => _effectivePlatform.cancel(job: job);

  /// Requests yielding NPU and GPU at the next safe point and waits up to [timeoutMs].
  Future<bool> yieldHardware({int timeoutMs = 1000}) =>
      _effectivePlatform.yieldHardware(timeoutMs: timeoutMs);

  /// Resumes hardware use after [yieldHardware]. Never blocks.
  Future<void> resumeHardware() => _effectivePlatform.resumeHardware();

  /// Whether the loaded engine is currently yielded.
  Future<bool> isHardwareYielded() => _effectivePlatform.isHardwareYielded();

  /// Route the next job will try first, or `null` if no model is loaded.
  Future<Route?> currentRoute() => _effectivePlatform.currentRoute();

  /// Metadata describing the currently loaded model, or `null` if none is loaded.
  Future<ModelInfo?> modelInfo() => _effectivePlatform.modelInfo();

  // --- Model store extras ---

  /// Built-in catalog model IDs.
  Future<List<String>> models() => _effectivePlatform.models();

  /// Custom model IDs currently registered on this Android `RoarModelStore`.
  Future<List<String>> registeredModels() =>
      _effectivePlatform.registeredModels();

  /// Recommended default catalog model ID: `"nano"` on every device.
  Future<String> recommendedModel() async => 'nano';

  /// Refreshes and returns the current state of [model].
  Future<RoarModelState> modelState(String model) =>
      _effectivePlatform.modelState(model);

  /// Snapshot of every built-in catalog model's current state.
  Future<Map<String, RoarModelState>> allModelStates() async {
    final ids = await models();
    final states = <String, RoarModelState>{};
    for (final id in ids) {
      states[id] = await modelState(id);
    }
    return Map<String, RoarModelState>.unmodifiable(states);
  }

  /// Starts or resumes downloading [model].
  Future<void> downloadModel(
    String model, {
    bool mobileData = false,
    String? url,
    String? sha256,
  }) => _effectivePlatform.downloadModel(
    model,
    options: RoarDownloadOptions(
      mobileData: mobileData,
      url: url,
      sha256: sha256,
    ),
  );

  /// Enables or disables downloads over metered mobile data.
  Future<void> setMobileDataDownloads(bool allow) =>
      _effectivePlatform.setMobileDataDownloads(allow);

  /// Sets or clears (`url == null`) a persistent HTTPS mirror for [id].
  Future<void> setModelMirror(String id, String? url) =>
      _effectivePlatform.setModelMirror(id, url);

  /// Unloads [model] if loaded and deletes its downloaded files.
  Future<void> deleteModel(String model) =>
      _effectivePlatform.deleteModel(model);

  /// Registers a custom GGUF [model] in memory and returns its current state.
  Future<RoarModelState> registerModel(RoarAndroidCustomModel model) =>
      _effectivePlatform.registerModel(model);

  /// Unloads custom model [id] if loaded and deletes Roar-downloaded files.
  Future<void> unregisterModel(String id) =>
      _effectivePlatform.unregisterModel(id);

  // --- Microphone permission helpers ---

  /// Checks whether `RECORD_AUDIO` permission is already granted.
  Future<bool> checkMicrophonePermission() =>
      _effectivePlatform.checkMicrophonePermission();

  /// Requests `RECORD_AUDIO` permission through the attached Android Activity.
  Future<RoarMicrophonePermission> requestMicrophonePermission() =>
      _effectivePlatform.requestMicrophonePermission();

  // --- Recorder dictation & WAV file extras ---

  /// Opens the microphone and starts recording for [model].
  Future<void> start(
    String model, {
    String? hints,
    bool live = false,
    String? language,
    RoarOptions? options,
  }) => _effectivePlatform.start(
    model,
    hints: hints,
    live: live,
    language: language,
    options: options,
  );

  /// Stops recording and returns the final [TranscribeResult], or `null` if idle.
  Future<TranscribeResult?> stop({String? hints}) =>
      _effectivePlatform.stop(hints: hints);

  /// Transcribes a 16 kHz mono WAV file at [path].
  Future<TranscribeResult?> transcribeFile(
    String path, {
    String? model,
    String? hints,
    String? language,
    RoarOptions? options,
  }) => _effectivePlatform.transcribeFile(
    path,
    model: model,
    hints: hints,
    language: language,
    options: options,
  );

  // --- Event streams ---

  /// Broadcast stream of live microphone levels (~20 Hz while recording).
  Stream<RoarLevelEvent> get onLevel => _effectivePlatform.levelStream;

  /// Broadcast stream of live `{committed, partial}` transcript updates when
  /// started with `live: true`.
  Stream<RoarTranscriptEvent> get onTranscript =>
      _effectivePlatform.transcriptStream;

  /// Broadcast stream of model download/readiness state updates.
  Stream<RoarModelState> get onModelState =>
      _effectivePlatform.modelStateStream;

  /// Broadcast stream of ordered Draft 7 hardware transition events.
  Stream<HardwareEvent> get hardwareEvents =>
      _effectivePlatform.hardwareEventStream;
}
