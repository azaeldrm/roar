import 'dart:ffi';

import 'package:ffi/ffi.dart';

/// Native signature for `roar_log_fn`.
typedef RoarLogFnNative =
    Void Function(Int32 level, Pointer<Utf8> line, Pointer<Void> user);

/// Native signature for `roar_hardware_fn`.
typedef RoarHardwareFnNative =
    Void Function(Pointer<RoarHardwareEventNative> event, Pointer<Void> user);

/// Native signature for `roar_transcribe_fn`.
typedef RoarTranscribeFnNative =
    Int32 Function(
      Pointer<Utf8> committed,
      Pointer<Utf8> partial,
      Pointer<Void> user,
    );

/// Opaque native handle for `roar_engine`.
final class RoarEngineOpaque extends Opaque {}

/// Opaque native handle for `roar_chunker`.
final class RoarChunkerOpaque extends Opaque {}

/// Opaque native handle for `roar_pieces`.
final class RoarPiecesOpaque extends Opaque {}

/// Opaque native handle for `roar_live`.
final class RoarLiveOpaque extends Opaque {}

/// Native C struct layout for `roar_hardware_event`.
final class RoarHardwareEventNative extends Struct {
  @Size()
  external int structSize;

  @Int32()
  external int type;

  @Int32()
  external int route;

  @Int32()
  external int reason;

  @Int64()
  external int job;

  @Double()
  external double waitedMs;
}

/// Native C struct layout for `roar_model_info`.
final class RoarModelInfoNative extends Struct {
  @Size()
  external int structSize;

  external Pointer<Utf8> id;

  external Pointer<Utf8> name;

  external Pointer<Utf8> family;

  external Pointer<Utf8> license;

  @Int64()
  external int memoryBytes;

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
}

/// Native C struct layout for `roar_options`.
final class RoarOptionsNative extends Struct {
  @Size()
  external int structSize;

  external Pointer<Utf8> modelPath;

  @Int32()
  external int route;

  @Int32()
  external int threads;

  @Int32()
  external int lowPriority;

  @Int32()
  external int npuWaitMs;

  external Pointer<Utf8> dspLibDir;

  external Pointer<Utf8> pipelineCacheDir;

  @Int32()
  external int strict;

  @Int32()
  external int disableVulkan;

  @Int32()
  external int skipRoutes;
}

/// Native C struct layout for `roar_transcribe_params`.
final class RoarTranscribeParamsNative extends Struct {
  @Size()
  external int structSize;

  external Pointer<Float> samples;

  @Size()
  external int sampleCount;

  @Int64()
  external int job;

  external Pointer<NativeFunction<RoarTranscribeFnNative>> listener;

  external Pointer<Void> listenerUser;

  external Pointer<Utf8> hints;

  external Pointer<Utf8> language;

  @Int32()
  external int strict;
}

/// Native C struct layout for `roar_result`.
final class RoarResultNative extends Struct {
  @Size()
  external int structSize;

  @Int64()
  external int job;

  @Int32()
  external int route;

  @Int32()
  external int fellBack;

  @Int32()
  external int fallbackReason;

  @Double()
  external double hardwareWaitMs;

  @Double()
  external double firstOutputMs;

  @Double()
  external double totalMs;

  @Int32()
  external int stopped;

  external Pointer<Utf8> text;

  external Pointer<Utf8> language;

  external Pointer<Utf8> routeDetail;

  @Int64()
  external int audioMs;

  @Double()
  external double melMs;

  @Double()
  external double encodeMs;

  @Double()
  external double decodeMs;

  @Double()
  external double swapMs;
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
