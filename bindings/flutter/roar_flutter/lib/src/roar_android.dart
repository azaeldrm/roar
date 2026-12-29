import 'android_types.dart';
import 'roar_android_platform.dart';

/// Typed Dart client for Android's bundled `dev.azaeldrm.roar.Roar` engine.
///
/// Provides microphone recording, Android runtime permission handling,
/// SHA-256 verified downloads, custom GGUF registration, HTTPS mirrors,
/// NPU/Vulkan/CPU routing with fallback, and Vulkan crash protection.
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

  /// Built-in catalog model IDs (`["whisper", "whisperSmall", "nano", "cohere2b",
  /// "parakeetUltra", "parakeet110m"]`).
  Future<List<String>> models() => _effectivePlatform.models();

  /// Custom model IDs currently registered on this Android `Roar` instance.
  Future<List<String>> registeredModels() =>
      _effectivePlatform.registeredModels();

  /// Whether this phone has a supported Hexagon v75 NPU and packaged DSP asset.
  Future<bool> npuSupported() => _effectivePlatform.npuSupported();

  /// Whether the Vulkan GPU engine is usable on this phone (same as [vulkanSupported]).
  Future<bool> gpuSupported() => _effectivePlatform.gpuSupported();

  /// Whether the Vulkan GPU engine is usable on this phone.
  Future<bool> vulkanSupported() => _effectivePlatform.vulkanSupported();

  /// Recommended default catalog model ID: `"nano"` on every device.
  ///
  /// [npu] and [gpu] are accepted for compatibility and don't change the
  /// result.
  Future<String> recommendedModel({bool? npu, bool? gpu}) async => 'nano';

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

  /// Stops active work using [model], unloads it, and deletes its downloaded files.
  Future<void> deleteModel(String model) =>
      _effectivePlatform.deleteModel(model);

  /// Registers a custom GGUF [model] in memory and returns its current state.
  Future<RoarModelState> registerModel(RoarAndroidCustomModel model) =>
      _effectivePlatform.registerModel(model);

  /// Stops active work using custom model [id], unloads it, and deletes
  /// Roar-downloaded files (never deletes a caller-owned local `path` file).
  Future<void> unregisterModel(String id) =>
      _effectivePlatform.unregisterModel(id);

  /// Checks whether `RECORD_AUDIO` permission is already granted.
  Future<bool> checkMicrophonePermission() =>
      _effectivePlatform.checkMicrophonePermission();

  /// Requests `RECORD_AUDIO` permission through the attached Android Activity.
  Future<RoarMicrophonePermission> requestMicrophonePermission() =>
      _effectivePlatform.requestMicrophonePermission();

  /// Opens the microphone and starts recording for [model].
  ///
  /// When [live] is `true`, progressive `{committed, partial}` updates arrive
  /// on [onTranscript]. `committed + partial`, joined as-is, is the text so far.
  Future<void> start(String model, {String? hints, bool live = false}) =>
      _effectivePlatform.start(model, hints: hints, live: live);

  /// Stops recording and returns the final transcript, or `null` if cancelled/idle.
  Future<RoarHeard?> stop({String? hints}) =>
      _effectivePlatform.stop(hints: hints);

  /// Drops any active recording or aborts an in-flight transcription.
  Future<void> cancel() => _effectivePlatform.cancel();

  /// Transcribes a 16 kHz mono WAV file at [path] using [model].
  Future<RoarHeard?> transcribeFile(
    String model,
    String path, {
    String? hints,
  }) => _effectivePlatform.transcribeFile(model, path, hints: hints);

  /// Preloads and warms up [model], returning load metadata or `null` if skipped.
  Future<RoarLoadResult?> load(String model) => _effectivePlatform.load(model);

  /// Queues unloading the currently loaded model; returns `true` if unloaded.
  Future<bool> unload() => _effectivePlatform.unload();

  /// Broadcast stream of live microphone levels (~20 Hz while recording).
  Stream<RoarLevelEvent> get onLevel => _effectivePlatform.levelStream;

  /// Broadcast stream of live `{committed, partial}` transcript updates when
  /// started with `live: true`.
  Stream<RoarTranscriptEvent> get onTranscript =>
      _effectivePlatform.transcriptStream;

  /// Broadcast stream of model download/readiness state updates.
  Stream<RoarModelState> get onModelState =>
      _effectivePlatform.modelStateStream;
}
