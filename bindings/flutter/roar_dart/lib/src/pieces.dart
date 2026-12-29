import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'native_structs.dart';
import 'raw_bindings.dart';
import 'types.dart';

final Finalizer<Pointer<Float>> _splitSamplesFinalizer =
    Finalizer<Pointer<Float>>((ptr) {
      if (ptr != nullptr) {
        malloc.free(ptr);
      }
    });

/// Owned result of offline splitting (`roar_split`).
///
/// Keeps the native input audio buffer alive for the lifetime of the native
/// `roar_pieces` handle, since piece slices may point directly into it.
///
/// Call [dispose] when done. A [NativeFinalizer] also releases native memory
/// if this object is garbage collected.
final class RoarPieces implements Finalizable {
  RoarPieces._(
    this._bindings,
    this._handle,
    this._samplesPtr,
    this._piecesFinalizer,
  ) {
    _piecesFinalizer.attach(this, _handle.cast(), detach: this);
    if (_samplesPtr != nullptr) {
      _splitSamplesFinalizer.attach(this, _samplesPtr, detach: _samplesToken);
    }
  }

  /// Splits [samples] into pieces of at most 30 seconds each.
  factory RoarPieces.split(
    RoarBindings bindings,
    NativeFinalizer piecesFinalizer,
    Float32List samples, {
    bool strict = false,
  }) {
    Pointer<Float> samplesPtr = nullptr;
    final outPtr = calloc<Pointer<RoarPiecesOpaque>>();
    try {
      if (samples.isNotEmpty) {
        samplesPtr = malloc.allocate<Float>(samples.length * sizeOf<Float>());
        samplesPtr.asTypedList(samples.length).setAll(0, samples);
      }
      final status = bindings.split(
        samplesPtr,
        samples.length,
        strict ? 1 : 0,
        outPtr,
      );
      if (status != RoarStatus.ok.code) {
        if (samplesPtr != nullptr) {
          malloc.free(samplesPtr);
        }
        throw RoarException(RoarStatus.fromCode(status), 'roar_split');
      }
      final handle = outPtr.value;
      if (handle == nullptr) {
        if (samplesPtr != nullptr) {
          malloc.free(samplesPtr);
        }
        throw const RoarException(
          RoarStatus.failed,
          'roar_split returned null',
        );
      }
      return RoarPieces._(bindings, handle, samplesPtr, piecesFinalizer);
    } finally {
      calloc.free(outPtr);
    }
  }

  final RoarBindings _bindings;
  final NativeFinalizer _piecesFinalizer;
  final Object _samplesToken = Object();

  Pointer<RoarPiecesOpaque> _handle;
  Pointer<Float> _samplesPtr;
  bool _disposed = false;

  /// Whether [dispose] has been called.
  bool get isDisposed => _disposed;

  void _ensureNotDisposed() {
    if (_disposed) {
      throw StateError('RoarPieces has been disposed');
    }
  }

  /// Number of pieces in this split result.
  int get length {
    _ensureNotDisposed();
    return _bindings.piecesCount(_handle);
  }

  /// Returns piece [index] and a Dart copy of its float audio samples.
  RoarSplitPiece pieceAt(int index) {
    _ensureNotDisposed();
    final piecePtr = calloc<RoarPieceNative>();
    final pcmOut = calloc<Pointer<Float>>();
    final countOut = calloc<Size>();
    try {
      final status = _bindings.piecesGet(
        _handle,
        index,
        piecePtr,
        pcmOut,
        countOut,
      );
      if (status != RoarStatus.ok.code) {
        throw RoarException(
          RoarStatus.fromCode(status),
          'roar_pieces_get($index)',
        );
      }
      final ref = piecePtr.ref;
      final piece = RoarPiece(
        index: ref.index,
        start: ref.start,
        end: ref.end,
        hasOverlap: ref.hasOverlap != 0,
        reason: RoarCutReason.fromCode(ref.reason),
      );
      final count = countOut.value;
      final pcmPtr = pcmOut.value;
      final audio = (count > 0 && pcmPtr != nullptr)
          ? Float32List.fromList(pcmPtr.asTypedList(count))
          : Float32List(0);
      return RoarSplitPiece(piece: piece, audio: audio);
    } finally {
      calloc.free(piecePtr);
      calloc.free(pcmOut);
      calloc.free(countOut);
    }
  }

  /// Alias for [pieceAt].
  RoarSplitPiece operator [](int index) => pieceAt(index);

  /// Materializes all pieces into a Dart [List].
  List<RoarSplitPiece> toList() {
    final n = length;
    return [for (var i = 0; i < n; i++) pieceAt(i)];
  }

  /// Frees the native split result and its backing audio buffer.
  ///
  /// Safe to call multiple times.
  void dispose() {
    if (_disposed) {
      return;
    }
    _disposed = true;
    _piecesFinalizer.detach(this);
    final handle = _handle;
    _handle = nullptr;
    if (handle != nullptr) {
      _bindings.piecesFree(handle);
    }
    final samples = _samplesPtr;
    _samplesPtr = nullptr;
    if (samples != nullptr) {
      _splitSamplesFinalizer.detach(_samplesToken);
      malloc.free(samples);
    }
  }
}
