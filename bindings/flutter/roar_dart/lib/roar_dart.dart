/// Pure Dart FFI bindings, async worker-isolate engine, streaming dictation,
/// model store, and prompt hints for Roar on-device speech-to-text.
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
        RoarBackend,
        RoarBlock,
        RoarCancelToken,
        RoarCancelledException,
        RoarChunkerParams,
        RoarCutReason,
        RoarEngineOptions,
        RoarException,
        RoarFinish,
        RoarFinishKind,
        RoarLogCallback,
        RoarLogLevel,
        RoarModelInfo,
        RoarMutedException,
        RoarPiece,
        RoarSilentException,
        RoarSpan,
        RoarSplitPiece,
        RoarStatus,
        RoarTimings,
        Transcript,
        roarAbiVersion,
        roarMaxPieceSamples,
        roarMinPieceSamples,
        roarSampleRate;
