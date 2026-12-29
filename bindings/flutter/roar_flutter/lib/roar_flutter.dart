/// Flutter plugin for Roar on-device speech-to-text.
///
/// Re-exports `package:roar_dart/roar_dart.dart` alongside:
/// - Plug-and-play Android dictation ([RoarDictationController],
///   [RoarModelStatesController], [RoarDictationBuilder], [RoarAndroid],
///   [RoarAndroidPlatform]).
/// - Direct FFI helpers ([RoarFlutter], [RoarAndroidLibrary],
///   [RoarAndroidEnvironment], [RoarPlatformChannel]).
library;

export 'package:roar_dart/roar_dart.dart';

export 'src/android_environment.dart'
    show RoarAndroidEnvironment, RoarPlatformChannel;
export 'src/android_types.dart'
    show
        RoarAndroidCustomModel,
        RoarAndroidGpuBackend,
        RoarAndroidModelFamily,
        RoarDictationStatus,
        RoarDownloadOptions,
        RoarDownloadProblem,
        RoarHeard,
        RoarLevelEvent,
        RoarLoadResult,
        RoarMicrophonePermission,
        RoarModelState,
        RoarModelStatus,
        RoarTranscriptEvent,
        RoarVoiceError,
        RoarVoiceErrorCode,
        roarVoiceErrorLines;
export 'src/channel_contract.dart' show RoarChannelContract;
export 'src/dictation_builder.dart' show RoarDictationBuilder;
export 'src/dictation_controller.dart'
    show RoarDictationController, roarAndroidUnavailableMessage;
export 'src/model_states_controller.dart' show RoarModelStatesController;
export 'src/roar_android.dart' show RoarAndroid;
export 'src/roar_android_platform.dart'
    show MethodChannelRoarAndroidPlatform, RoarAndroidPlatform;
export 'src/roar_flutter.dart' show RoarAndroidLibrary, RoarFlutter;
