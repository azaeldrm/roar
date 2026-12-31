import 'dart:ffi';

import 'package:ffi/ffi.dart';

import 'native_structs.dart';

export 'native_structs.dart'
    show RoarHardwareFnNative, RoarLogFnNative, RoarTranscribeFnNative;

/// Hand-written low-level FFI bindings for Roar C ABI v1 (Draft 7 contract).
///
/// Covers all 62 callable functions in `roar.h`.
final class RoarBindings {
  /// Looks up all 62 Roar ABI v1 symbols from [dylib].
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
      nextJob = dylib.lookupFunction<Int64 Function(), int Function()>(
        'roar_next_job',
      ),
      lastError = dylib
          .lookupFunction<
            Pointer<Utf8> Function(),
            Pointer<Utf8> Function()
          >('roar_last_error'),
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
      modelInfoInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarModelInfoNative>, Size),
            void Function(Pointer<RoarModelInfoNative>, int)
          >('roar_model_info_init'),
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
      optionsInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarOptionsNative>, Size),
            void Function(Pointer<RoarOptionsNative>, int)
          >('roar_options_init'),
      transcribeParamsInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarTranscribeParamsNative>, Size),
            void Function(Pointer<RoarTranscribeParamsNative>, int)
          >('roar_transcribe_params_init'),
      resultInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarResultNative>, Size),
            void Function(Pointer<RoarResultNative>, int)
          >('roar_result_init'),
      resultFreePtr = dylib
          .lookup<NativeFunction<Void Function(Pointer<RoarResultNative>)>>(
            'roar_result_free',
          ),
      load = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarOptionsNative>,
              Pointer<Pointer<RoarEngineOpaque>>,
            ),
            int Function(
              Pointer<RoarOptionsNative>,
              Pointer<Pointer<RoarEngineOpaque>>,
            )
          >('roar_load'),
      unloadPtr = dylib
          .lookup<NativeFunction<Void Function(Pointer<RoarEngineOpaque>)>>(
            'roar_unload',
          ),
      verifyModel = dylib
          .lookupFunction<
            Int32 Function(Pointer<Utf8>),
            int Function(Pointer<Utf8>)
          >('roar_verify_model'),
      getModelInfo = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarEngineOpaque>,
              Pointer<RoarModelInfoNative>,
            ),
            int Function(
              Pointer<RoarEngineOpaque>,
              Pointer<RoarModelInfoNative>,
            )
          >('roar_get_model_info'),
      transcribe = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarEngineOpaque>,
              Pointer<RoarTranscribeParamsNative>,
              Pointer<RoarResultNative>,
            ),
            int Function(
              Pointer<RoarEngineOpaque>,
              Pointer<RoarTranscribeParamsNative>,
              Pointer<RoarResultNative>,
            )
          >('roar_transcribe'),
      cancel = dylib
          .lookupFunction<
            Void Function(Pointer<RoarEngineOpaque>, Int64),
            void Function(Pointer<RoarEngineOpaque>, int)
          >('roar_cancel'),
      yieldHardware = dylib
          .lookupFunction<
            Int32 Function(Pointer<RoarEngineOpaque>, Int32),
            int Function(Pointer<RoarEngineOpaque>, int)
          >('roar_yield'),
      resumeHardware = dylib
          .lookupFunction<
            Int32 Function(Pointer<RoarEngineOpaque>),
            int Function(Pointer<RoarEngineOpaque>)
          >('roar_resume'),
      hardwareListenerSet = dylib
          .lookupFunction<
            Void Function(
              Pointer<RoarEngineOpaque>,
              Pointer<NativeFunction<RoarHardwareFnNative>>,
              Pointer<Void>,
            ),
            void Function(
              Pointer<RoarEngineOpaque>,
              Pointer<NativeFunction<RoarHardwareFnNative>>,
              Pointer<Void>,
            )
          >('roar_hardware_listener_set'),
      activeRoute = dylib
          .lookupFunction<
            Int32 Function(Pointer<RoarEngineOpaque>),
            int Function(Pointer<RoarEngineOpaque>)
          >('roar_active_route'),
      isHardwareYielded = dylib
          .lookupFunction<
            Int32 Function(Pointer<RoarEngineOpaque>),
            int Function(Pointer<RoarEngineOpaque>)
          >('roar_is_hardware_yielded'),
      isSupported = dylib
          .lookupFunction<
            Int32 Function(Int32, Pointer<Utf8>),
            int Function(int, Pointer<Utf8>)
          >('roar_is_supported'),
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
            Void Function(Pointer<RoarChunkerParamsNative>, Size),
            void Function(Pointer<RoarChunkerParamsNative>, int)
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
            Void Function(Pointer<RoarBlockNative>, Size),
            void Function(Pointer<RoarBlockNative>, int)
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
            Void Function(Pointer<RoarFinishNative>, Size),
            void Function(Pointer<RoarFinishNative>, int)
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
      liveParamsInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarLiveParamsNative>, Size),
            void Function(Pointer<RoarLiveParamsNative>, int)
          >('roar_live_params_init'),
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
            Void Function(Pointer<RoarLiveFedNative>, Size),
            void Function(Pointer<RoarLiveFedNative>, int)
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
            Void Function(Pointer<RoarLiveUpdateNative>, Size),
            void Function(Pointer<RoarLiveUpdateNative>, int)
          >('roar_live_update_init'),
      liveStep = dylib
          .lookupFunction<
            Int32 Function(
              Pointer<RoarLiveOpaque>,
              Pointer<RoarEngineOpaque>,
              Int64,
              Pointer<RoarLiveUpdateNative>,
            ),
            int Function(
              Pointer<RoarLiveOpaque>,
              Pointer<RoarEngineOpaque>,
              int,
              Pointer<RoarLiveUpdateNative>,
            )
          >('roar_live_step'),
      liveJobInit = dylib
          .lookupFunction<
            Void Function(Pointer<RoarLiveJobNative>, Size),
            void Function(Pointer<RoarLiveJobNative>, int)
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
    resultFree = resultFreePtr.asFunction();
    unload = unloadPtr.asFunction();
    chunkerFree = chunkerFreePtr.asFunction();
    piecesFree = piecesFreePtr.asFunction();
    liveFree = liveFreePtr.asFunction();
  }

  /// Complete list of the 62 C symbols bound by [RoarBindings].
  static const List<String> boundSymbols = [
    'roar_abi_version',
    'roar_block_init',
    'roar_cancel',
    'roar_chunker_capture',
    'roar_chunker_create',
    'roar_chunker_describe',
    'roar_chunker_feed',
    'roar_chunker_finish',
    'roar_chunker_free',
    'roar_chunker_params_init',
    'roar_chunker_speech_span',
    'roar_active_route',
    'roar_finish_init',
    'roar_get_model_info',
    'roar_hardware_listener_set',
    'roar_is_hardware_yielded',
    'roar_is_supported',
    'roar_last_error',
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
    'roar_live_params_init',
    'roar_live_step',
    'roar_live_text',
    'roar_live_update_init',
    'roar_load',
    'roar_log_set',
    'roar_merge_texts',
    'roar_model_at',
    'roar_model_count',
    'roar_model_find',
    'roar_model_info_init',
    'roar_next_job',
    'roar_options_init',
    'roar_pcm16_to_float',
    'roar_piece_samples',
    'roar_pieces_count',
    'roar_pieces_free',
    'roar_pieces_get',
    'roar_result_free',
    'roar_result_init',
    'roar_resume',
    'roar_split',
    'roar_status_name',
    'roar_string_free',
    'roar_threads_for',
    'roar_transcribe',
    'roar_transcribe_params_init',
    'roar_unload',
    'roar_verify_model',
    'roar_wav_read',
    'roar_wav_samples',
    'roar_wav_size_pcm16',
    'roar_wav_write_pcm16',
    'roar_yield',
  ];

  final DynamicLibrary dylib;
  final int Function() abiVersion;
  final Pointer<Utf8> Function(int status) statusName;
  final Pointer<NativeFunction<Void Function(Pointer<Utf8>)>> stringFreePtr;
  late final void Function(Pointer<Utf8> s) stringFree;
  final int Function() nextJob;
  final Pointer<Utf8> Function() lastError;
  final void Function(
    Pointer<NativeFunction<RoarLogFnNative>> fn,
    Pointer<Void> user,
  )
  logSet;
  final void Function(Pointer<RoarModelInfoNative> p, int structSize)
  modelInfoInit;
  final int Function() modelCount;
  final int Function(int index, Pointer<RoarModelInfoNative> out) modelAt;
  final int Function(Pointer<Utf8> id, Pointer<RoarModelInfoNative> out)
  modelFind;
  final void Function(Pointer<RoarOptionsNative> p, int structSize) optionsInit;
  final void Function(Pointer<RoarTranscribeParamsNative> p, int structSize)
  transcribeParamsInit;
  final void Function(Pointer<RoarResultNative> p, int structSize) resultInit;
  final Pointer<NativeFunction<Void Function(Pointer<RoarResultNative>)>>
  resultFreePtr;
  late final void Function(Pointer<RoarResultNative> p) resultFree;
  final int Function(
    Pointer<RoarOptionsNative> p,
    Pointer<Pointer<RoarEngineOpaque>> out,
  )
  load;
  final Pointer<NativeFunction<Void Function(Pointer<RoarEngineOpaque>)>>
  unloadPtr;
  late final void Function(Pointer<RoarEngineOpaque> engine) unload;
  final int Function(Pointer<Utf8> model) verifyModel;
  final int Function(
    Pointer<RoarEngineOpaque> engine,
    Pointer<RoarModelInfoNative> out,
  )
  getModelInfo;
  final int Function(
    Pointer<RoarEngineOpaque> engine,
    Pointer<RoarTranscribeParamsNative> p,
    Pointer<RoarResultNative> out,
  )
  transcribe;
  final void Function(Pointer<RoarEngineOpaque> engine, int job) cancel;
  final int Function(Pointer<RoarEngineOpaque> engine, int timeoutMs)
  yieldHardware;
  final int Function(Pointer<RoarEngineOpaque> engine) resumeHardware;
  final void Function(
    Pointer<RoarEngineOpaque> engine,
    Pointer<NativeFunction<RoarHardwareFnNative>> fn,
    Pointer<Void> user,
  )
  hardwareListenerSet;
  final int Function(Pointer<RoarEngineOpaque> engine) activeRoute;
  final int Function(Pointer<RoarEngineOpaque> engine) isHardwareYielded;
  final int Function(int route, Pointer<Utf8> dspLibDir) isSupported;
  final int Function(
    Pointer<Uint8> bytes,
    int size,
    Pointer<Utf8> error,
    int errorSize,
  )
  wavSamples;
  final int Function(
    Pointer<Uint8> bytes,
    int size,
    Pointer<Float> out,
    int capacity,
    Pointer<Utf8> error,
    int errorSize,
  )
  wavRead;
  final int Function(int count) wavSizePcm16;
  final int Function(
    Pointer<Float> samples,
    int count,
    Pointer<Uint8> out,
    int capacity,
  )
  wavWritePcm16;
  final void Function(Pointer<RoarChunkerParamsNative> p, int structSize)
  chunkerParamsInit;
  final Pointer<RoarChunkerOpaque> Function(
    Pointer<RoarChunkerParamsNative> params,
  )
  chunkerCreate;
  final Pointer<NativeFunction<Void Function(Pointer<RoarChunkerOpaque>)>>
  chunkerFreePtr;
  late final void Function(Pointer<RoarChunkerOpaque> chunker) chunkerFree;
  final int Function(
    Pointer<RoarChunkerOpaque> chunker,
    Pointer<Int16> pcm,
    int offset,
    int count,
    double rms,
    Pointer<RoarPieceNative> piece,
  )
  chunkerFeed;
  final void Function(Pointer<RoarBlockNative> p, int structSize) blockInit;
  final int Function(
    Pointer<RoarChunkerOpaque> chunker,
    Pointer<Int16> pcm,
    int offset,
    int count,
    Pointer<RoarBlockNative> out,
  )
  chunkerCapture;
  final void Function(Pointer<RoarFinishNative> p, int structSize) finishInit;
  final int Function(
    Pointer<RoarChunkerOpaque> chunker,
    Pointer<Int16> pcm,
    int strict,
    Pointer<RoarFinishNative> out,
  )
  chunkerFinish;
  final int Function(
    Pointer<RoarChunkerOpaque> chunker,
    int strict,
    Pointer<Int32> start,
    Pointer<Int32> end,
  )
  chunkerSpeechSpan;
  final Pointer<Utf8> Function(Pointer<RoarChunkerOpaque> chunker)
  chunkerDescribe;
  final int Function(int start, int end) pieceSamples;
  final int Function(
    Pointer<Int16> pcm,
    int start,
    int end,
    Pointer<Float> out,
    int capacity,
  )
  pcm16ToFloat;
  final int Function(
    Pointer<Float> samples,
    int count,
    int strict,
    Pointer<Pointer<RoarPiecesOpaque>> out,
  )
  split;
  final int Function(Pointer<RoarPiecesOpaque> pieces) piecesCount;
  final int Function(
    Pointer<RoarPiecesOpaque> pieces,
    int index,
    Pointer<RoarPieceNative> piece,
    Pointer<Pointer<Float>> pcm,
    Pointer<Size> count,
  )
  piecesGet;
  final Pointer<NativeFunction<Void Function(Pointer<RoarPiecesOpaque>)>>
  piecesFreePtr;
  late final void Function(Pointer<RoarPiecesOpaque> pieces) piecesFree;
  final Pointer<Utf8> Function(
    Pointer<Utf8> prev,
    Pointer<Utf8> next,
    int hasOverlap,
    Pointer<Utf8> hints,
  )
  mergeTexts;
  final int Function(Pointer<Int64> maxFreqs, int count, int cores) threadsFor;
  final void Function(Pointer<RoarLiveParamsNative> p, int structSize)
  liveParamsInit;
  final Pointer<RoarLiveOpaque> Function(Pointer<RoarLiveParamsNative> params)
  liveCreate;
  final Pointer<NativeFunction<Void Function(Pointer<RoarLiveOpaque>)>>
  liveFreePtr;
  late final void Function(Pointer<RoarLiveOpaque> live) liveFree;
  final void Function(Pointer<RoarLiveFedNative> p, int structSize) liveFedInit;
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<Int16> pcm,
    int count,
    Pointer<RoarLiveFedNative> out,
  )
  liveFeed;
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<Float> samples,
    int count,
    Pointer<RoarLiveFedNative> out,
  )
  liveFeedFloat;
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<Utf8> hints,
    Pointer<RoarFinishNative> out,
  )
  liveFinish;
  final void Function(Pointer<RoarLiveUpdateNative> p, int structSize)
  liveUpdateInit;
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<RoarEngineOpaque> engine,
    int job,
    Pointer<RoarLiveUpdateNative> out,
  )
  liveStep;
  final void Function(Pointer<RoarLiveJobNative> p, int structSize) liveJobInit;
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<RoarLiveJobNative> job,
  )
  liveNext;
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<Float> out,
    int capacity,
  )
  liveAudio;
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<Utf8> text,
    Pointer<Utf8> language,
    double ms,
    int route,
  )
  liveAccept;
  final int Function(
    Pointer<RoarLiveOpaque> live,
    Pointer<RoarLiveUpdateNative> out,
  )
  liveText;
}
