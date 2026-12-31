/// Pure Dart FFI bindings, async worker-isolate engine, streaming dictation,
/// model store, and prompt hints for Roar on-device speech-to-text (Draft 7, ABI-1).
library;

export 'src/chunker.dart' show RoarChunker;
export 'src/dictation.dart'
    show
        DictationLevel,
        DictationResult,
        DictationSession,
        DictationTranscript,
        Pcm16ByteDecoder,
        decodePcm16Stream;
export 'src/engine.dart' show RoarEngine, transcribeFile;
export 'src/hints.dart' show buildHints, hintBudget, techWords, tokensIn;
export 'src/library.dart' show RoarLibrary;
export 'src/model_store.dart'
    show
        ModelDownloadProgress,
        ModelStore,
        ModelStoreErrorKind,
        ModelStoreException,
        RoarCustomModel,
        StoredModel,
        recommendedModel;
export 'src/pieces.dart' show RoarPieces;
export 'src/types.dart'
    show
        ErrorKind,
        HardwareEvent,
        HardwareEventType,
        HardwareListener,
        HardwareReason,
        RoarBlock,
        RoarCancelToken,
        RoarCancelledException,
        RoarChunkerParams,
        RoarCutReason,
        RoarException,
        RoarFinish,
        RoarFinishKind,
        RoarLogCallback,
        RoarLogLevel,
        RoarModelInfo,
        RoarMutedException,
        RoarOptions,
        RoarPiece,
        RoarSilentException,
        RoarSpan,
        RoarSplitPiece,
        RoarTimings,
        Route,
        TranscribeListener,
        TranscribeResult,
        currentJob,
        roarAbiVersion,
        roarMaxPieceSamples,
        roarMinPieceSamples,
        roarSampleRate;
