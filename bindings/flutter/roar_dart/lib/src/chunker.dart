import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:meta/meta.dart';

import 'native_structs.dart';
import 'raw_bindings.dart';
import 'types.dart';
import 'utf8_utils.dart';

const int _int32Max = 0x7fffffff;

final Finalizer<Pointer<Int16>> _pcmBufferFinalizer = Finalizer<Pointer<Int16>>(
  (ptr) {
    if (ptr != nullptr) {
      malloc.free(ptr);
    }
  },
);

/// Live audio chunker wrapping `roar_chunker` and owning its native PCM16 buffer.
///
/// Appends incoming 16 kHz mono signed 16-bit PCM blocks into a single growable
/// native buffer so Roar can emit overlapping piece indices without copying
/// audio twice.
///
/// Call [dispose] when finished. A [NativeFinalizer] also frees the native
/// chunker handle and PCM buffer if this object is garbage collected.
final class RoarChunker implements Finalizable {
  RoarChunker._(this._bindings, this._handle, this._chunkerFinalizer) {
    _chunkerFinalizer.attach(this, _handle.cast(), detach: this);
  }

  /// Creates a live chunker using [bindings] and optional [params].
  ///
  /// Throws [RoarException] with [ErrorKind.invalidUse] if [params] are invalid.
  factory RoarChunker.create(
    RoarBindings bindings,
    NativeFinalizer chunkerFinalizer, {
    RoarChunkerParams? params,
  }) {
    Pointer<RoarChunkerParamsNative> paramsPtr = nullptr;
    try {
      if (params != null) {
        paramsPtr = calloc<RoarChunkerParamsNative>();
        bindings.chunkerParamsInit(paramsPtr, sizeOf<RoarChunkerParamsNative>());
        final ref = paramsPtr.ref;
        if (params.rate != null) ref.rate = params.rate!;
        if (params.minMs != null) ref.minMs = params.minMs!;
        if (params.maxMs != null) ref.maxMs = params.maxMs!;
        if (params.pauseMs != null) ref.pauseMs = params.pauseMs!;
        if (params.fallbackWindowMs != null) {
          ref.fallbackWindowMs = params.fallbackWindowMs!;
        }
        if (params.fallbackOverlapMs != null) {
          ref.fallbackOverlapMs = params.fallbackOverlapMs!;
        }
        if (params.voiceRms != null) ref.voiceRms = params.voiceRms!;
      }
      final handle = bindings.chunkerCreate(paramsPtr);
      if (handle == nullptr) {
        throw RoarException(
          ErrorKind.invalidUse,
          'invalid chunker parameters or out of memory',
        );
      }
      return RoarChunker._(bindings, handle, chunkerFinalizer);
    } finally {
      if (paramsPtr != nullptr) {
        calloc.free(paramsPtr);
      }
    }
  }

  final RoarBindings _bindings;
  final NativeFinalizer _chunkerFinalizer;
  final Object _pcmToken = Object();

  Pointer<RoarChunkerOpaque> _handle;
  Pointer<Int16> _pcmPtr = nullptr;
  int _pcmCapacity = 0;
  int _sampleCount = 0;
  bool _disposed = false;

  /// Total number of PCM16 samples appended to this chunker so far.
  int get sampleCount {
    _ensureNotDisposed();
    return _sampleCount;
  }

  /// Whether [dispose] has been called.
  bool get isDisposed => _disposed;

  void _ensureNotDisposed() {
    if (_disposed) {
      throw StateError('RoarChunker has been disposed');
    }
  }

  int _appendPcm(Int16List pcm) {
    final offset = _sampleCount;
    final count = pcm.length;
    if (count == 0) {
      return offset;
    }
    if (count > _int32Max - offset) {
      throw RoarException(
        ErrorKind.invalidUse,
        'chunker sample count exceeds INT32_MAX',
      );
    }
    final needed = offset + count;
    if (needed > _pcmCapacity) {
      var nextCap = _pcmCapacity == 0 ? roarSampleRate : _pcmCapacity;
      while (nextCap < needed) {
        nextCap *= 2;
      }
      final nextPtr = malloc.allocate<Int16>(nextCap * sizeOf<Int16>());
      if (_sampleCount > 0 && _pcmPtr != nullptr) {
        nextPtr
            .asTypedList(_sampleCount)
            .setAll(0, _pcmPtr.asTypedList(_sampleCount));
      }
      if (_pcmPtr != nullptr) {
        _pcmBufferFinalizer.detach(_pcmToken);
        malloc.free(_pcmPtr);
      }
      _pcmPtr = nextPtr;
      _pcmCapacity = nextCap;
      _pcmBufferFinalizer.attach(this, _pcmPtr, detach: _pcmToken);
    }
    _pcmPtr.asTypedList(needed).setRange(offset, needed, pcm);
    _sampleCount = needed;
    return offset;
  }

  /// Appends [pcm] with a pre-computed [rms] (`0..1`) and feeds it to the chunker.
  ///
  /// Returns a [RoarPiece] when a cut fires, or `null` otherwise.
  RoarPiece? feed(Int16List pcm, {required double rms}) {
    _ensureNotDisposed();
    if (pcm.isEmpty) {
      return null;
    }
    final offset = _appendPcm(pcm);
    final piecePtr = calloc<RoarPieceNative>();
    try {
      final cut = _bindings.chunkerFeed(
        _handle,
        _pcmPtr,
        offset,
        pcm.length,
        rms,
        piecePtr,
      );
      if (cut == 0) {
        return null;
      }
      return _readPiece(piecePtr.ref);
    } finally {
      calloc.free(piecePtr);
    }
  }

  /// Appends [pcm], measures its amplitude/mute state, and feeds it to the chunker.
  ///
  /// If C reports that the block was muted (not fed) or returns an error, the
  /// appended samples are rolled back so buffer offsets stay aligned with C.
  RoarBlock capture(Int16List pcm) {
    _ensureNotDisposed();
    final prevCount = _sampleCount;
    final offset = _appendPcm(pcm);
    final blockPtr = calloc<RoarBlockNative>();
    try {
      _bindings.blockInit(blockPtr, sizeOf<RoarBlockNative>());
      final status = _bindings.chunkerCapture(
        _handle,
        _pcmPtr,
        offset,
        pcm.length,
        blockPtr,
      );
      if (status != 0) {
        _sampleCount = prevCount;
        throw RoarException(
          ErrorKind.fromCode(status),
          _bindings.lastError().toDartString(),
        );
      }
      final ref = blockPtr.ref;
      final muted = ref.muted != 0;
      if (muted) {
        _sampleCount = prevCount;
      }
      return RoarBlock(
        rms: ref.rms,
        level: ref.level,
        muted: muted,
        piece: ref.hasPiece != 0 ? _readPiece(ref.piece) : null,
      );
    } finally {
      calloc.free(blockPtr);
    }
  }

  /// Finalizes the recording and returns the [RoarFinish] decision.
  RoarFinish finish({bool strict = false}) {
    _ensureNotDisposed();
    final finishPtr = calloc<RoarFinishNative>();
    try {
      _bindings.finishInit(finishPtr, sizeOf<RoarFinishNative>());
      final status = _bindings.chunkerFinish(
        _handle,
        _pcmPtr,
        strict ? 1 : 0,
        finishPtr,
      );
      if (status != 0) {
        throw RoarException(
          ErrorKind.fromCode(status),
          _bindings.lastError().toDartString(),
        );
      }
      final ref = finishPtr.ref;
      return RoarFinish(
        kind: RoarFinishKind.fromCode(ref.kind),
        start: ref.start,
        end: ref.end,
        tail: ref.hasTail != 0 ? _readPiece(ref.tail) : null,
        audioMs: ref.audioMs,
      );
    } finally {
      calloc.free(finishPtr);
    }
  }

  /// Returns the speech span `[start, end)` of the recording, or `null` if
  /// nothing has been recorded.
  RoarSpan? speechSpan({bool strict = false}) {
    _ensureNotDisposed();
    final startPtr = calloc<Int32>();
    final endPtr = calloc<Int32>();
    try {
      final ok = _bindings.chunkerSpeechSpan(
        _handle,
        strict ? 1 : 0,
        startPtr,
        endPtr,
      );
      if (ok == 0) {
        return null;
      }
      return RoarSpan(start: startPtr.value, end: endPtr.value);
    } finally {
      calloc.free(startPtr);
      calloc.free(endPtr);
    }
  }

  /// Returns a diagnostic one-line summary of the chunker's cuts.
  String describe() {
    _ensureNotDisposed();
    final ptr = _bindings.chunkerDescribe(_handle);
    if (ptr == nullptr) {
      throw RoarException(ErrorKind.outOfMemory, 'chunker_describe');
    }
    try {
      return fromNativeUtf8(ptr, allowMalformed: true);
    } finally {
      _bindings.stringFree(ptr);
    }
  }

  /// Converts samples `[start, end)` from the chunker's owned PCM16 buffer into
  /// normalized float audio, padded with zeros to at least [capacity] (default
  /// `roar_piece_samples(start, end)`).
  Float32List pieceAudio(int start, int end, {int? capacity}) {
    _ensureNotDisposed();
    if (start < 0 || end < start || end > _sampleCount) {
      throw RoarException(
        ErrorKind.invalidUse,
        'slice [$start, $end) out of bounds for $_sampleCount samples',
      );
    }
    final outLen = capacity ?? _bindings.pieceSamples(start, end);
    if (outLen <= 0) {
      return Float32List(0);
    }
    final outPtr = malloc.allocate<Float>(outLen * sizeOf<Float>());
    try {
      final status = _bindings.pcm16ToFloat(
        _pcmPtr,
        start,
        end,
        outPtr,
        outLen,
      );
      if (status != 0) {
        throw RoarException(
          ErrorKind.fromCode(status),
          _bindings.lastError().toDartString(),
        );
      }
      return Float32List.fromList(outPtr.asTypedList(outLen));
    } finally {
      malloc.free(outPtr);
    }
  }

  /// Overrides [_sampleCount] to test the `INT32_MAX` offset guard without
  /// allocating multi-gigabyte PCM buffers.
  @visibleForTesting
  void setSampleCountForTesting(int count) {
    _ensureNotDisposed();
    _sampleCount = count;
  }

  /// Frees the native chunker and its PCM buffer. Safe to call multiple times.
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _chunkerFinalizer.detach(this);
    final handle = _handle;
    _handle = nullptr;
    if (handle != nullptr) {
      _bindings.chunkerFree(handle);
    }
    final pcm = _pcmPtr;
    _pcmPtr = nullptr;
    _pcmCapacity = 0;
    if (pcm != nullptr) {
      _pcmBufferFinalizer.detach(_pcmToken);
      malloc.free(pcm);
    }
  }
}

RoarPiece _readPiece(RoarPieceNative native) {
  return RoarPiece(
    index: native.index,
    start: native.start,
    end: native.end,
    hasOverlap: native.hasOverlap != 0,
    reason: RoarCutReason.fromCode(native.reason),
  );
}
