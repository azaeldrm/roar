import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'native_structs.dart';

/// Native signature for `roar_log_fn`.
typedef RoarLogFnNative =
    Void Function(Int32 level, Pointer<Utf8> line, Pointer<Void> user);

/// Hand-written low-level FFI bindings for Roar C ABI v2.
///
/// Covers all 60 callable functions in `roar.h` (all 62 exported symbols
/// except the unsized legacy initializers `roar_engine_params_init` and
/// `roar_model_info_init`, which must not be bound).
final class RoarBindings {
  /// Looks up all Roar ABI v2 symbols from [dylib].
  RoarBindings(this.dylib)
    : abiVersion = dylib.lookupFunction<Int32 Function(), int Function()>(
        'roar_abi_version',
      ),
      statusName = dylib
          .lookupFunction<
            Pointer<Utf8> Function(Int32),
            Pointer<Utf8> Function(int)
          >('roar_status_name'),
      stringFreePtr = dylib
          .lookup<NativeFunction<Void Function(Pointer<Utf8>)>>(
            'roar_string_free',
          ),
      logSet = dylib
          .lookupFunction<
            Void Function(
              Pointer<NativeFunction<RoarLogFnNative>>,
              Pointer<Void>,
            ),
            void Function(
              Pointer<NativeFunction<RoarLogFnNative>>,
              Pointer<Void>,
            )
          >('roar_log_set'),
      modelCount = dylib.lookupFunction<Int32 Function(), int Function()>(
        'roar_model_count',
      ),
      modelAt = dylib
          .lookupFunction<
            Int32 Function(Int32, Pointer<RoarModelInfoNative>),
            int Function(int, Pointer<RoarModelInfoNative>)
          >('roar_model_at'),
      modelFind = dylib
          .lookupFunction<
            Int32 Function(Pointer<Utf8>, Pointer<RoarModelInfoNative>),
            int Function(Pointer<Utf8>, Pointer<RoarModelInfoNative>)
          >('roar_model_find'),
      modelInfoInitSized = dylib
          .lookupFunction<
            Void Function(Pointer<RoarModelInfoNative>, Size),
            void Function(Pointer<RoarModelInfoNative>, int)
          >('roar_model_info_init_sized'),
      wavSamples = dylib
          .lookupFunction<
            Int64 Function(Pointer<Uint8>, Size, Pointer<Utf8>, Size),
            int Function(Pointer<Uint8>, int, Pointer<Utf8>, int)
          >('roar_wav_samples'),
      wavRead = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<Uint8>,
              Size,
              Pointer<Float>,
              Size,
              Pointer<Utf8>,
              Size,
            ),
            int Function(
              Pointer<Uint8>,
              int,
              Pointer<Float>,
              int,
              Pointer<Utf8>,
              int,
            )
          >('roar_wav_read'),
      wavSizePcm16 = dylib
          .lookupFunction<Size Function(Size), int Function(int)>(
            'roar_wav_size_pcm16',
          ),
      wavWritePcm16 = dylib
          .lookupFunction<
            Int32 Function(Pointer<Float>, Size, Pointer<Uint8>, Size),
            int Function(Pointer<Float>, int, Pointer<Uint8>, int)
          >('roar_wav_write_pcm16'),
      chunkerParamsInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarChunkerParamsNative>),
            void Function(Pointer<RoarChunkerParamsNative>)
          >('roar_chunker_params_init'),
      chunkerCreate = dylib
          .lookupFunction<
            Pointer<RoarChunkerOpaque> Function(
              Pointer<RoarChunkerParamsNative>,
            ),
            Pointer<RoarChunkerOpaque> Function(
              Pointer<RoarChunkerParamsNative>,
            )
          >('roar_chunker_create'),
      chunkerFreePtr = dylib
          .lookup<NativeFunction<Void Function(Pointer<RoarChunkerOpaque>)>>(
            'roar_chunker_free',
          ),
      chunkerFeed = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarChunkerOpaque>,
              Pointer<Int16>,
              Int32,
              Int32,
              Double,
              Pointer<RoarPieceNative>,
            ),
            int Function(
              Pointer<RoarChunkerOpaque>,
              Pointer<Int16>,
              int,
              int,
              double,
              Pointer<RoarPieceNative>,
            )
          >('roar_chunker_feed'),
      blockInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarBlockNative>),
            void Function(Pointer<RoarBlockNative>)
          >('roar_block_init'),
      chunkerCapture = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarChunkerOpaque>,
              Pointer<Int16>,
              Int32,
              Int32,
              Pointer<RoarBlockNative>,
            ),
            int Function(
              Pointer<RoarChunkerOpaque>,
              Pointer<Int16>,
              int,
              int,
              Pointer<RoarBlockNative>,
            )
          >('roar_chunker_capture'),
      finishInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarFinishNative>),
            void Function(Pointer<RoarFinishNative>)
          >('roar_finish_init'),
      chunkerFinish = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarChunkerOpaque>,
              Pointer<Int16>,
              Int32,
              Pointer<RoarFinishNative>,
            ),
            int Function(
              Pointer<RoarChunkerOpaque>,
              Pointer<Int16>,
              int,
              Pointer<RoarFinishNative>,
            )
          >('roar_chunker_finish'),
      chunkerSpeechSpan = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarChunkerOpaque>,
              Int32,
              Pointer<Int32>,
              Pointer<Int32>,
            ),
            int Function(
              Pointer<RoarChunkerOpaque>,
              int,
              Pointer<Int32>,
              Pointer<Int32>,
            )
          >('roar_chunker_speech_span'),
      chunkerDescribe = dylib
          .lookupFunction<
            Pointer<Utf8> Function(Pointer<RoarChunkerOpaque>),
            Pointer<Utf8> Function(Pointer<RoarChunkerOpaque>)
          >('roar_chunker_describe'),
      pieceSamples = dylib
          .lookupFunction<Size Function(Int32, Int32), int Function(int, int)>(
            'roar_piece_samples',
          ),
      pcm16ToFloat = dylib
          .lookupFunction<
            Int32 Function(Pointer<Int16>, Int32, Int32, Pointer<Float>, Size),
            int Function(Pointer<Int16>, int, int, Pointer<Float>, int)
          >('roar_pcm16_to_float'),
      split = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<Float>,
              Size,
              Int32,
              Pointer<Pointer<RoarPiecesOpaque>>,
            ),
            int Function(
              Pointer<Float>,
              int,
              int,
              Pointer<Pointer<RoarPiecesOpaque>>,
            )
          >('roar_split'),
      piecesCount = dylib
          .lookupFunction<
            Int32 Function(Pointer<RoarPiecesOpaque>),
            int Function(Pointer<RoarPiecesOpaque>)
          >('roar_pieces_count'),
      piecesGet = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarPiecesOpaque>,
              Int32,
              Pointer<RoarPieceNative>,
              Pointer<Pointer<Float>>,
              Pointer<Size>,
            ),
            int Function(
              Pointer<RoarPiecesOpaque>,
              int,
              Pointer<RoarPieceNative>,
              Pointer<Pointer<Float>>,
              Pointer<Size>,
            )
          >('roar_pieces_get'),
      piecesFreePtr = dylib
          .lookup<NativeFunction<Void Function(Pointer<RoarPiecesOpaque>)>>(
            'roar_pieces_free',
          ),
      mergeTexts = dylib
          .lookupFunction<
            Pointer<Utf8> Function(
              Pointer<Utf8>,
              Pointer<Utf8>,
              Int32,
              Pointer<Utf8>,
            ),
            Pointer<Utf8> Function(
              Pointer<Utf8>,
              Pointer<Utf8>,
              int,
              Pointer<Utf8>,
            )
          >('roar_merge_texts'),
      threadsFor = dylib
          .lookupFunction<
            Int32 Function(Pointer<Int64>, Int32, Int32),
            int Function(Pointer<Int64>, int, int)
          >('roar_threads_for'),
      cancellerCreate = dylib
          .lookupFunction<
            Pointer<RoarCancellerOpaque> Function(),
            Pointer<RoarCancellerOpaque> Function()
          >('roar_canceller_create'),
      cancel = dylib
          .lookupFunction<
            Void Function(Pointer<RoarCancellerOpaque>, Int64),
            void Function(Pointer<RoarCancellerOpaque>, int)
          >('roar_cancel'),
      cancellerFreePtr = dylib
          .lookup<NativeFunction<Void Function(Pointer<RoarCancellerOpaque>)>>(
            'roar_canceller_free',
          ),
      engineParamsInitSized = dylib
          .lookupFunction<
            Void Function(Pointer<RoarEngineParamsNative>, Size),
            void Function(Pointer<RoarEngineParamsNative>, int)
          >('roar_engine_params_init_sized'),
      engineLoad = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarEngineParamsNative>,
              Pointer<Pointer<RoarEngineOpaque>>,
              Pointer<Pointer<Utf8>>,
            ),
            int Function(
              Pointer<RoarEngineParamsNative>,
              Pointer<Pointer<RoarEngineOpaque>>,
              Pointer<Pointer<Utf8>>,
            )
          >('roar_engine_load'),
      engineFreePtr = dylib
          .lookup<NativeFunction<Void Function(Pointer<RoarEngineOpaque>)>>(
            'roar_engine_free',
          ),
      engineBackend = dylib
          .lookupFunction<
            Int32 Function(Pointer<RoarEngineOpaque>),
            int Function(Pointer<RoarEngineOpaque>)
          >('roar_engine_backend'),
      engineDecoderBackend = dylib
          .lookupFunction<
            Int32 Function(Pointer<RoarEngineOpaque>),
            int Function(Pointer<RoarEngineOpaque>)
          >('roar_engine_decoder_backend'),
      runParamsInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarRunParamsNative>),
            void Function(Pointer<RoarRunParamsNative>)
          >('roar_run_params_init'),
      transcribe = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarEngineOpaque>,
              Pointer<Float>,
              Size,
              Pointer<RoarRunParamsNative>,
              Pointer<Pointer<RoarResultOpaque>>,
            ),
            int Function(
              Pointer<RoarEngineOpaque>,
              Pointer<Float>,
              int,
              Pointer<RoarRunParamsNative>,
              Pointer<Pointer<RoarResultOpaque>>,
            )
          >('roar_transcribe'),
      transcribeLong = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarEngineOpaque>,
              Pointer<Float>,
              Size,
              Int32,
              Pointer<RoarRunParamsNative>,
              Pointer<Pointer<RoarResultOpaque>>,
            ),
            int Function(
              Pointer<RoarEngineOpaque>,
              Pointer<Float>,
              int,
              int,
              Pointer<RoarRunParamsNative>,
              Pointer<Pointer<RoarResultOpaque>>,
            )
          >('roar_transcribe_long'),
      resultText = dylib
          .lookupFunction<
            Pointer<Utf8> Function(Pointer<RoarResultOpaque>),
            Pointer<Utf8> Function(Pointer<RoarResultOpaque>)
          >('roar_result_text'),
      resultLanguage = dylib
          .lookupFunction<
            Pointer<Utf8> Function(Pointer<RoarResultOpaque>),
            Pointer<Utf8> Function(Pointer<RoarResultOpaque>)
          >('roar_result_language'),
      resultDetail = dylib
          .lookupFunction<
            Pointer<Utf8> Function(Pointer<RoarResultOpaque>),
            Pointer<Utf8> Function(Pointer<RoarResultOpaque>)
          >('roar_result_detail'),
      resultTimings = dylib
          .lookupFunction<
            RoarTimingsNative Function(Pointer<RoarResultOpaque>),
            RoarTimingsNative Function(Pointer<RoarResultOpaque>)
          >('roar_result_timings'),
      resultFreePtr = dylib
          .lookup<NativeFunction<Void Function(Pointer<RoarResultOpaque>)>>(
            'roar_result_free',
          ),
      liveParamsInitSized = dylib
          .lookupFunction<
            Void Function(Pointer<RoarLiveParamsNative>, Size),
            void Function(Pointer<RoarLiveParamsNative>, int)
          >('roar_live_params_init_sized'),
      liveCreate = dylib
          .lookupFunction<
            Pointer<RoarLiveOpaque> Function(Pointer<RoarLiveParamsNative>),
            Pointer<RoarLiveOpaque> Function(Pointer<RoarLiveParamsNative>)
          >('roar_live_create'),
      liveFreePtr = dylib
          .lookup<NativeFunction<Void Function(Pointer<RoarLiveOpaque>)>>(
            'roar_live_free',
          ),
      liveFedInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarLiveFedNative>),
            void Function(Pointer<RoarLiveFedNative>)
          >('roar_live_fed_init'),
      liveFeed = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarLiveOpaque>,
              Pointer<Int16>,
              Size,
              Pointer<RoarLiveFedNative>,
            ),
            int Function(
              Pointer<RoarLiveOpaque>,
              Pointer<Int16>,
              int,
              Pointer<RoarLiveFedNative>,
            )
          >('roar_live_feed'),
      liveFeedFloat = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarLiveOpaque>,
              Pointer<Float>,
              Size,
              Pointer<RoarLiveFedNative>,
            ),
            int Function(
              Pointer<RoarLiveOpaque>,
              Pointer<Float>,
              int,
              Pointer<RoarLiveFedNative>,
            )
          >('roar_live_feed_float'),
      liveFinish = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarLiveOpaque>,
              Pointer<Utf8>,
              Pointer<RoarFinishNative>,
            ),
            int Function(
              Pointer<RoarLiveOpaque>,
              Pointer<Utf8>,
              Pointer<RoarFinishNative>,
            )
          >('roar_live_finish'),
      liveUpdateInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarLiveUpdateNative>),
            void Function(Pointer<RoarLiveUpdateNative>)
          >('roar_live_update_init'),
      liveStep = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarLiveOpaque>,
              Pointer<RoarEngineOpaque>,
              Pointer<RoarCancellerOpaque>,
              Int64,
              Pointer<RoarLiveUpdateNative>,
            ),
            int Function(
              Pointer<RoarLiveOpaque>,
              Pointer<RoarEngineOpaque>,
              Pointer<RoarCancellerOpaque>,
              int,
              Pointer<RoarLiveUpdateNative>,
            )
          >('roar_live_step'),
      liveJobInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarLiveJobNative>),
            void Function(Pointer<RoarLiveJobNative>)
          >('roar_live_job_init'),
      liveNext = dylib
          .lookupFunction<
            Int32 Function(Pointer<RoarLiveOpaque>, Pointer<RoarLiveJobNative>),
            int Function(Pointer<RoarLiveOpaque>, Pointer<RoarLiveJobNative>)
          >('roar_live_next'),
      liveAudio = dylib
          .lookupFunction<
            Int32 Function(Pointer<RoarLiveOpaque>, Pointer<Float>, Size),
            int Function(Pointer<RoarLiveOpaque>, Pointer<Float>, int)
          >('roar_live_audio'),
      liveAccept = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarLiveOpaque>,
              Pointer<Utf8>,
              Pointer<Utf8>,
              Double,
              Int32,
            ),
            int Function(
              Pointer<RoarLiveOpaque>,
              Pointer<Utf8>,
              Pointer<Utf8>,
              double,
              int,
            )
          >('roar_live_accept'),
      liveText = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarLiveOpaque>,
              Pointer<RoarLiveUpdateNative>,
            ),
            int Function(Pointer<RoarLiveOpaque>, Pointer<RoarLiveUpdateNative>)
          >('roar_live_text') {
    stringFree = stringFreePtr.asFunction();
    chunkerFree = chunkerFreePtr.asFunction();
    piecesFree = piecesFreePtr.asFunction();
    cancellerFree = cancellerFreePtr.asFunction();
    engineFree = engineFreePtr.asFunction();
    resultFree = resultFreePtr.asFunction();
    liveFree = liveFreePtr.asFunction();
  }

  /// Complete list of the 60 C symbols bound by [RoarBindings].
  ///
  /// Deliberately excludes `roar_engine_params_init` and `roar_model_info_init`.
  static const List<String> boundSymbols = [
    'roar_abi_version',
    'roar_block_init',
    'roar_cancel',
    'roar_canceller_create',
    'roar_canceller_free',
    'roar_chunker_capture',
    'roar_chunker_create',
    'roar_chunker_describe',
    'roar_chunker_feed',
    'roar_chunker_finish',
    'roar_chunker_free',
    'roar_chunker_params_init',
    'roar_chunker_speech_span',
    'roar_engine_backend',
    'roar_engine_decoder_backend',
    'roar_engine_free',
    'roar_engine_load',
    'roar_engine_params_init_sized',
    'roar_finish_init',
    'roar_live_accept',
    'roar_live_audio',
    'roar_live_create',
    'roar_live_fed_init',
    'roar_live_feed',
    'roar_live_feed_float',
    'roar_live_finish',
    'roar_live_free',
    'roar_live_job_init',
    'roar_live_next',
    'roar_live_params_init_sized',
    'roar_live_step',
    'roar_live_text',
    'roar_live_update_init',
    'roar_log_set',
    'roar_merge_texts',
    'roar_model_at',
    'roar_model_count',
    'roar_model_find',
    'roar_model_info_init_sized',
    'roar_pcm16_to_float',
    'roar_piece_samples',
    'roar_pieces_count',
    'roar_pieces_free',
    'roar_pieces_get',
    'roar_result_detail',
    'roar_result_free',
    'roar_result_language',
    'roar_result_text',
    'roar_result_timings',
    'roar_run_params_init',
    'roar_split',
    'roar_status_name',
    'roar_string_free',
    'roar_threads_for',
    'roar_transcribe',
    'roar_transcribe_long',
    'roar_wav_read',
    'roar_wav_samples',
    'roar_wav_size_pcm16',
    'roar_wav_write_pcm16',
  ];

  /// Underlying dynamic library.
  final DynamicLibrary dylib;

  /// `roar_abi_version`
  final int Function() abiVersion;

  /// `roar_status_name`
  final Pointer<Utf8> Function(int status) statusName;

  /// Native function pointer for `roar_string_free`.
  final Pointer<NativeFunction<Void Function(Pointer<Utf8>)>> stringFreePtr;

  /// `roar_string_free`
  late final void Function(Pointer<Utf8> s) stringFree;

  /// `roar_log_set`
  final void Function(
    Pointer<NativeFunction<RoarLogFnNative>> fn,
    Pointer<Void> user,
  )
  logSet;

  /// `roar_model_count`
  final int Function() modelCount;

  /// `roar_model_at`
  final int Function(int index, Pointer<RoarModelInfoNative> out) modelAt;

  /// `roar_model_find`
  final int Function(Pointer<Utf8> id, Pointer<RoarModelInfoNative> out)
  modelFind;

  /// `roar_model_info_init_sized`
  final void Function(Pointer<RoarModelInfoNative> info, int structSize)
  modelInfoInitSized;

  /// `roar_wav_samples`
  final int Function(
    Pointer<Uint8> bytes,
    int size,
    Pointer<Utf8> error,
    int errorSize,
  )
  wavSamples;

  /// `roar_wav_read`
  final int Function(
    Pointer<Uint8> bytes,
    int size,
    Pointer<Float> out,
    int capacity,
    Pointer<Utf8> error,
    int errorSize,
  )
  wavRead;

  /// `roar_wav_size_pcm16`
  final int Function(int count) wavSizePcm16;

  /// `roar_wav_write_pcm16`
  final int Function(
    Pointer<Float> samples,
    int count,
    Pointer<Uint8> out,
    int capacity,
  )
  wavWritePcm16;

  /// `roar_chunker_params_init`
  final void Function(Pointer<RoarChunkerParamsNative> params)
  chunkerParamsInit;

  /// `roar_chunker_create`
  final Pointer<RoarChunkerOpaque> Function(
    Pointer<RoarChunkerParamsNative> params,
  )
  chunkerCreate;

  /// Native function pointer for `roar_chunker_free` (suitable for [NativeFinalizer]).
  final Pointer<NativeFunction<Void Function(Pointer<RoarChunkerOpaque>)>>
  chunkerFreePtr;

  /// `roar_chunker_free`
  late final void Function(Pointer<RoarChunkerOpaque> chunker) chunkerFree;

  /// `roar_chunker_feed`
  final int Function(
    Pointer<RoarChunkerOpaque> chunker,
    Pointer<Int16> pcm,
    int offset,
    int count,
    double rms,
    Pointer<RoarPieceNative> piece,
  )
  chunkerFeed;

  /// `roar_block_init`
  final void Function(Pointer<RoarBlockNative> block) blockInit;

  /// `roar_chunker_capture`
  final int Function(
    Pointer<RoarChunkerOpaque> chunker,
    Pointer<Int16> pcm,
    int offset,
    int count,
    Pointer<RoarBlockNative> out,
  )
  chunkerCapture;

  /// `roar_finish_init`
  final void Function(Pointer<RoarFinishNative> finish) finishInit;

  /// `roar_chunker_finish`
  final int Function(
    Pointer<RoarChunkerOpaque> chunker,
    Pointer<Int16> pcm,
    int strict,
    Pointer<RoarFinishNative> out,
  )
  chunkerFinish;

  /// `roar_chunker_speech_span`
  final int Function(
    Pointer<RoarChunkerOpaque> chunker,
    int strict,
    Pointer<Int32> start,
    Pointer<Int32> end,
  )
  chunkerSpeechSpan;

  /// `roar_chunker_describe`
  final Pointer<Utf8> Function(Pointer<RoarChunkerOpaque> chunker)
  chunkerDescribe;

  /// `roar_piece_samples`
  final int Function(int start, int end) pieceSamples;

  /// `roar_pcm16_to_float`
  final int Function(
    Pointer<Int16> pcm,
    int start,
    int end,
    Pointer<Float> out,
    int capacity,
  )
  pcm16ToFloat;

  /// `roar_split`
  final int Function(
    Pointer<Float> samples,
    int count,
    int strict,
    Pointer<Pointer<RoarPiecesOpaque>> out,
  )
  split;

  /// `roar_pieces_count`
  final int Function(Pointer<RoarPiecesOpaque> pieces) piecesCount;

  /// `roar_pieces_get`
  final int Function(
    Pointer<RoarPiecesOpaque> pieces,
    int index,
    Pointer<RoarPieceNative> piece,
    Pointer<Pointer<Float>> pcm,
    Pointer<Size> count,
  )
  piecesGet;

  /// Native function pointer for `roar_pieces_free` (suitable for [NativeFinalizer]).
  final Pointer<NativeFunction<Void Function(Pointer<RoarPiecesOpaque>)>>
  piecesFreePtr;

  /// `roar_pieces_free`
  late final void Function(Pointer<RoarPiecesOpaque> pieces) piecesFree;

  /// `roar_merge_texts`
  final Pointer<Utf8> Function(
    Pointer<Utf8> prev,
    Pointer<Utf8> next,
    int hasOverlap,
    Pointer<Utf8> hints,
  )
  mergeTexts;

  /// `roar_threads_for`
  final int Function(Pointer<Int64> maxFreqs, int count, int cores) threadsFor;

  /// `roar_canceller_create`
  final Pointer<RoarCancellerOpaque> Function() cancellerCreate;

  /// `roar_cancel`
  final void Function(Pointer<RoarCancellerOpaque> canceller, int job) cancel;

  /// Native function pointer for `roar_canceller_free` (suitable for [NativeFinalizer]).
  final Pointer<NativeFunction<Void Function(Pointer<RoarCancellerOpaque>)>>
  cancellerFreePtr;

  /// `roar_canceller_free`
  late final void Function(Pointer<RoarCancellerOpaque> canceller)
  cancellerFree;

  /// `roar_engine_params_init_sized`
  final void Function(Pointer<RoarEngineParamsNative> params, int structSize)
  engineParamsInitSized;

  /// `roar_engine_load`
  final int Function(
    Pointer<RoarEngineParamsNative> params,
    Pointer<Pointer<RoarEngineOpaque>> out,
    Pointer<Pointer<Utf8>> detail,
  )
  engineLoad;

  /// Native function pointer for `roar_engine_free` (suitable for [NativeFinalizer]).
  final Pointer<NativeFunction<Void Function(Pointer<RoarEngineOpaque>)>>
  engineFreePtr;

  /// `roar_engine_free`
  late final void Function(Pointer<RoarEngineOpaque> engine) engineFree;

  /// `roar_engine_backend`
  final int Function(Pointer<RoarEngineOpaque> engine) engineBackend;

  /// `roar_engine_decoder_backend`
  final int Function(Pointer<RoarEngineOpaque> engine) engineDecoderBackend;

  /// `roar_run_params_init`
  final void Function(Pointer<RoarRunParamsNative> params) runParamsInit;

  /// `roar_transcribe`
  final int Function(
    Pointer<RoarEngineOpaque> engine,
    Pointer<Float> samples,
    int count,
    Pointer<RoarRunParamsNative> params,
    Pointer<Pointer<RoarResultOpaque>> out,
  )
  transcribe;

  /// `roar_transcribe_long`
  final int Function(
    Pointer<RoarEngineOpaque> engine,
    Pointer<Float> samples,
    int count,
    int strict,
    Pointer<RoarRunParamsNative> params,
    Pointer<Pointer<RoarResultOpaque>> out,
  )
  transcribeLong;

  /// `roar_result_text`
  final Pointer<Utf8> Function(Pointer<RoarResultOpaque> result) resultText;

  /// `roar_result_language`
  final Pointer<Utf8> Function(Pointer<RoarResultOpaque> result) resultLanguage;

  /// `roar_result_detail`
  final Pointer<Utf8> Function(Pointer<RoarResultOpaque> result) resultDetail;

  /// `roar_result_timings`
  final RoarTimingsNative Function(Pointer<RoarResultOpaque> result)
  resultTimings;

  /// Native function pointer for `roar_result_free` (suitable for [NativeFinalizer]).
  final Pointer<NativeFunction<Void Function(Pointer<RoarResultOpaque>)>>
  resultFreePtr;

  /// `roar_result_free`
  late final void Function(Pointer<RoarResultOpaque> result) resultFree;

  /// `roar_live_params_init_sized`
  final void Function(Pointer<RoarLiveParamsNative> params, int structSize)
  liveParamsInitSized;

  /// `roar_live_create`
  final Pointer<RoarLiveOpaque> Function(Pointer<RoarLiveParamsNative> params)
  liveCreate;

  /// Native function pointer for `roar_live_free`.
  final Pointer<NativeFunction<Void Function(Pointer<RoarLiveOpaque>)>>
  liveFreePtr;

  /// `roar_live_free`
  late final void Function(Pointer<RoarLiveOpaque> live) liveFree;

  /// `roar_live_fed_init`
  final void Function(Pointer<RoarLiveFedNative> fed) liveFedInit;

  /// `roar_live_feed`
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<Int16> pcm,
    int count,
    Pointer<RoarLiveFedNative> out,
  )
  liveFeed;

  /// `roar_live_feed_float`
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<Float> samples,
    int count,
    Pointer<RoarLiveFedNative> out,
  )
  liveFeedFloat;

  /// `roar_live_finish`
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<Utf8> hints,
    Pointer<RoarFinishNative> out,
  )
  liveFinish;

  /// `roar_live_update_init`
  final void Function(Pointer<RoarLiveUpdateNative> update) liveUpdateInit;

  /// `roar_live_step`
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<RoarEngineOpaque> engine,
    Pointer<RoarCancellerOpaque> canceller,
    int job,
    Pointer<RoarLiveUpdateNative> out,
  )
  liveStep;

  /// `roar_live_job_init`
  final void Function(Pointer<RoarLiveJobNative> job) liveJobInit;

  /// `roar_live_next`
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<RoarLiveJobNative> job,
  )
  liveNext;

  /// `roar_live_audio`
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<Float> out,
    int capacity,
  )
  liveAudio;

  /// `roar_live_accept`
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<Utf8> text,
    Pointer<Utf8> language,
    double ms,
    int backend,
  )
  liveAccept;

  /// `roar_live_text`
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<RoarLiveUpdateNative> out,
  )
  liveText;
}
