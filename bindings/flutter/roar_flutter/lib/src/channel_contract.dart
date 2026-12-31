/// Shared channel, method, event, permission, and error contract between Dart
/// and `dev.azaeldrm.roar.flutter.RoarFlutterPlugin` (Draft 7).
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

  /// EventChannel name streaming Draft 7 hardware state transitions.
  static const String hardwareEventChannelName =
      'dev.azaeldrm.roar.flutter/hardware_event';

  // Direct-FFI environment helper methods.
  static const String methodPrepareHexagonDsp = 'prepareHexagonDsp';
  static const String methodGetVulkanCacheDir = 'getVulkanCacheDir';
  static const String methodGetSupportedAbis = 'getSupportedAbis';
  static const String methodGetEnvironment = 'getEnvironment';

  // Draft 7 core engine contract methods.
  static const String methodIsSupported = 'isSupported';
  static const String methodVerifyModel = 'verifyModel';
  static const String methodLoad = 'load';
  static const String methodUnload = 'unload';
  static const String methodTranscribe = 'transcribe';
  static const String methodCancel = 'cancel';
  static const String methodYieldHardware = 'yieldHardware';
  static const String methodResumeHardware = 'resumeHardware';
  static const String methodIsHardwareYielded = 'isHardwareYielded';
  static const String methodCurrentRoute = 'currentRoute';
  static const String methodModelInfo = 'modelInfo';

  // Model store catalog, state, download, mirror, and custom model methods.
  static const String methodModels = 'models';
  static const String methodRegisteredModels = 'registeredModels';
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

  // Recorder dictation and WAV file transcription extras.
  static const String methodStart = 'start';
  static const String methodStop = 'stop';
  static const String methodTranscribeFile = 'transcribeFile';

  // Permission wire status values.
  static const String permissionGranted = 'granted';
  static const String permissionDenied = 'denied';
  static const String permissionPermanentlyDenied = 'permanentlyDenied';
  static const String permissionNoActivity = 'noActivity';

  // Draft 7 camelCase ErrorKind codes (matching dev.azaeldrm.roar.ErrorKind).
  static const String errorInvalidUse = 'invalidUse';
  static const String errorOutOfMemory = 'outOfMemory';
  static const String errorModelInvalid = 'modelInvalid';
  static const String errorHardwareFailed = 'hardwareFailed';
  static const String errorNpuBusy = 'npuBusy';
  static const String errorEngineBusy = 'engineBusy';
  static const String errorCancelled = 'cancelled';
  static const String errorTimeout = 'timeout';
  static const String errorInput = 'input';
  static const String errorInputTooLong = 'inputTooLong';
  static const String errorPermission = 'permission';
  static const String errorInternal = 'internal';

  // RoarModelStore extra error codes (kept separate from ErrorKind).
  static const String errorBadModel = 'badModel';
  static const String errorDuplicateModel = 'duplicateModel';
  static const String errorBadUrl = 'badUrl';
  static const String errorNoModel = 'noModel';
}
