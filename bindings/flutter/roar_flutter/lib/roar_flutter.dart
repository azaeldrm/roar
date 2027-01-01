/// Flutter plugin for Roar on-device speech-to-text (shared engine contract).
///
/// Re-exports `package:roar_dart/roar_dart.dart` alongside:
/// - Plug-and-play Android engine, dictation, and model store ([RoarAndroid],
///   [RoarAndroidPlatform], [RoarDictationController],
///   [RoarModelStatesController], [RoarDictationBuilder]).
/// - Direct FFI helpers ([RoarFlutter], [RoarAndroidLibrary],
///   [RoarAndroidEnvironment], [RoarPlatformChannel]).
library;

export 'package:roar_dart/roar_dart.dart'
    hide
        ErrorKind,
        HardwareEvent,
        HardwareEventType,
        HardwareListener,
        HardwareReason,
        RoarEngine,
        RoarOptions,
        Route,
        TranscribeListener,
        TranscribeResult,
        transcribeFile;

export 'src/android_environment.dart'
    show RoarAndroidEnvironment, RoarPlatformChannel;
export 'src/android_types.dart'
    show
        ErrorKind,
        HardwareEvent,
        HardwareEventType,
        HardwareReason,
        ModelInfo,
        ModelStoreErrorCode,
        RoarAndroidCustomModel,
        RoarAndroidGpuBackend,
        RoarAndroidModelFamily,
        RoarDictationStatus,
        RoarDownloadOptions,
        RoarDownloadProblem,
        RoarLevelEvent,
        RoarMicrophonePermission,
        RoarModelState,
        RoarModelStatus,
        RoarOptions,
        RoarTranscriptEvent,
        RoarVoiceError,
        Route,
        TranscribeOptions,
        TranscribeResult,
        roarErrorLines,
        roarModelStoreErrorLines;
export 'src/channel_contract.dart' show RoarChannelContract;
export 'src/dictation_builder.dart' show RoarDictationBuilder;
export 'src/dictation_controller.dart'
    show RoarDictationController, roarAndroidUnavailableMessage;
export 'src/model_states_controller.dart' show RoarModelStatesController;
export 'src/roar_android.dart' show RoarAndroid;
export 'src/roar_android_platform.dart'
    show MethodChannelRoarAndroidPlatform, RoarAndroidPlatform;
export 'src/roar_flutter.dart'
    show RoarAndroidLibrary, RoarFfiEngine, RoarFlutter;
