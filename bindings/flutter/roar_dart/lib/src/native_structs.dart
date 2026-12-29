import 'dart:ffi';

import 'package:ffi/ffi.dart';

/// Opaque native handle for `roar_chunker`.
final class RoarChunkerOpaque extends Opaque {}

/// Opaque native handle for `roar_pieces`.
final class RoarPiecesOpaque extends Opaque {}

/// Opaque native handle for `roar_canceller`.
final class RoarCancellerOpaque extends Opaque {}

/// Opaque native handle for `roar_engine`.
final class RoarEngineOpaque extends Opaque {}

/// Opaque native handle for `roar_result`.
final class RoarResultOpaque extends Opaque {}

/// Opaque native handle for `roar_live`.
final class RoarLiveOpaque extends Opaque {}

/// Native C struct layout for `roar_model_info`.
final class RoarModelInfoNative extends Struct {
  @Size()
  external int structSize;

  external Pointer<Utf8> id;

  external Pointer<Utf8> name;

  external Pointer<Utf8> fileName;

  @Uint64()
  external int size;

  external Pointer<Utf8> sha256;

  external Pointer<Utf8> url;

  @Int32()
  external int gpu;

  @Int32()
  external int hints;

  @Int32()
  external int strict;

  @Int32()
  external int npu;

  @Int32()
  external int npuDecoder;

  @Int32()
  external int gpuBackend;
}

/// Native C struct layout for `roar_piece`.
final class RoarPieceNative extends Struct {
  @Int32()
  external int index;

  @Int32()
  external int start;

  @Int32()
  external int end;

  @Int32()
  external int hasOverlap;

  @Int32()
  external int reason;
}

/// Native C struct layout for `roar_chunker_params`.
final class RoarChunkerParamsNative extends Struct {
  @Size()
  external int structSize;

  @Int32()
  external int rate;

  @Int32()
  external int minMs;

  @Int32()
  external int maxMs;

  @Int32()
  external int pauseMs;

  @Int32()
  external int fallbackWindowMs;

  @Int32()
  external int fallbackOverlapMs;

  @Double()
  external double voiceRms;
}

/// Native C struct layout for `roar_block`.
final class RoarBlockNative extends Struct {
  @Size()
  external int structSize;

  @Double()
  external double rms;

  @Float()
  external double level;

  @Int32()
  external int muted;

  @Int32()
  external int hasPiece;

  external RoarPieceNative piece;
}

/// Native C struct layout for `roar_finish`.
final class RoarFinishNative extends Struct {
  @Size()
  external int structSize;

  @Int32()
  external int kind;

  @Int32()
  external int start;

  @Int32()
  external int end;

  @Int32()
  external int hasTail;

  external RoarPieceNative tail;

  @Int64()
  external int audioMs;
}

/// Native C struct layout for `roar_engine_params`.
final class RoarEngineParamsNative extends Struct {
  @Size()
  external int structSize;

  external Pointer<Utf8> modelPath;

  @Int32()
  external int backend;

  @Int32()
  external int threads;

  @Int32()
  external int decoderBackend;

  external Pointer<Utf8> dspLibDir;

  external Pointer<Utf8> pipelineCacheDir;

  @Int32()
  external int lowPriority;
}

/// Native C struct layout for `roar_run_params`.
final class RoarRunParamsNative extends Struct {
  @Size()
  external int structSize;

  external Pointer<Utf8> hints;

  external Pointer<Utf8> language;

  external Pointer<RoarCancellerOpaque> canceller;

  @Int64()
  external int job;
}

/// Native C struct layout for `roar_timings`.
final class RoarTimingsNative extends Struct {
  @Double()
  external double melMs;

  @Double()
  external double encodeMs;

  @Double()
  external double decodeMs;

  @Double()
  external double totalMs;
}

/// Native C struct layout for `roar_live_params`.
final class RoarLiveParamsNative extends Struct {
  @Size()
  external int structSize;

  @Int32()
  external int firstMs;

  @Int32()
  external int intervalMs;

  @Int32()
  external int minMs;

  @Int32()
  external int maxMs;

  @Int32()
  external int pauseMs;

  @Int32()
  external int strict;

  external Pointer<Utf8> hints;

  external Pointer<Utf8> language;
}

/// Native C struct layout for `roar_live_fed`.
final class RoarLiveFedNative extends Struct {
  @Size()
  external int structSize;

  @Float()
  external double level;

  @Int32()
  external int muted;

  @Int32()
  external int ready;
}

/// Native C struct layout for `roar_live_update`.
final class RoarLiveUpdateNative extends Struct {
  @Size()
  external int structSize;

  external Pointer<Utf8> committed;

  external Pointer<Utf8> partial;

  external Pointer<Utf8> language;

  @Int32()
  external int changed;

  @Int32()
  external int ran;

  @Int32()
  external int done;
}

/// Native C struct layout for `roar_live_job`.
final class RoarLiveJobNative extends Struct {
  @Size()
  external int structSize;

  @Int32()
  external int finalPhrase;

  @Int32()
  external int start;

  @Int32()
  external int end;

  @Size()
  external int samples;

  external Pointer<Utf8> hints;

  external Pointer<Utf8> language;
}
