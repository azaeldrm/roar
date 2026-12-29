/// Shared channel, method, event, permission, and error contract between Dart
/// and `dev.azaeldrm.roar.flutter.RoarFlutterPlugin`.
///
/// Kept in sync with `android/.../RoarContract.kt` (verified by contract tests).
abstract final class RoarChannelContract {
  /// MethodChannel name shared with the Android Kotlin plugin.
  static const String methodChannelName = 'dev.azaeldrm.roar.flutter/roar';

  /// EventChannel name streaming live microphone levels (`{level, ms}`).
  static const String levelEventChannelName = 'dev.azaeldrm.roar.flutter/level';

  /// EventChannel name streaming live transcripts (`{committed, partial}`).
  static const String transcriptEventChannelName =
      'dev.azaeldrm.roar.flutter/transcript';

  /// EventChannel name streaming model download/readiness transitions.
  static const String modelStateEventChannelName =
      'dev.azaeldrm.roar.flutter/model_state';

  // Direct-FFI environment helper methods (preserved from v0.2.0 pass 1).
  static const String methodPrepareHexagonDsp = 'prepareHexagonDsp';
  static const String methodGetVulkanCacheDir = 'getVulkanCacheDir';
  static const String methodGetSupportedAbis = 'getSupportedAbis';
  static const String methodGetEnvironment = 'getEnvironment';

  // Hardware capability and catalog methods.
  static const String methodModels = 'models';
  static const String methodRegisteredModels = 'registeredModels';
  static const String methodNpuSupported = 'npuSupported';
  static const String methodGpuSupported = 'gpuSupported';
  static const String methodVulkanSupported = 'vulkanSupported';

  // Model state, download, mirror, and custom model methods.
  static const String methodModelState = 'modelState';
  static const String methodDownloadModel = 'downloadModel';
  static const String methodSetMobileDataDownloads = 'setMobileDataDownloads';
  static const String methodSetModelMirror = 'setModelMirror';
  static const String methodDeleteModel = 'deleteModel';
  static const String methodRegisterModel = 'registerModel';
  static const String methodUnregisterModel = 'unregisterModel';

  // Microphone permission methods.
  static const String methodCheckMicrophonePermission =
      'checkMicrophonePermission';
  static const String methodRequestMicrophonePermission =
      'requestMicrophonePermission';

  // Dictation, file transcription, preload, and unload methods.
  static const String methodStart = 'start';
  static const String methodStop = 'stop';
  static const String methodCancel = 'cancel';
  static const String methodTranscribeFile = 'transcribeFile';
  static const String methodLoad = 'load';
  static const String methodUnload = 'unload';

  // Permission wire status values.
  static const String permissionGranted = 'granted';
  static const String permissionDenied = 'denied';
  static const String permissionPermanentlyDenied = 'permanentlyDenied';
  static const String permissionNoActivity = 'noActivity';

  // Error codes (matching dev.azaeldrm.roar.RoarException and src/errors.ts).
  static const String errorPermission = 'permission';
  static const String errorNoModel = 'noModel';
  static const String errorMic = 'mic';
  static const String errorSilent = 'silent';
  static const String errorMuted = 'muted';
  static const String errorMemory = 'memory';
  static const String errorLoad = 'load';
  static const String errorFailed = 'failed';
  static const String errorFile = 'file';
  static const String errorNoContext = 'noContext';
  static const String errorBadModel = 'badModel';
  static const String errorDuplicateModel = 'duplicateModel';
  static const String errorBadUrl = 'badUrl';
}
