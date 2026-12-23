import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'chunker.dart';
import 'log_shim.dart';
import 'native_structs.dart';
import 'pieces.dart';
import 'raw_bindings.dart';
import 'types.dart';
import 'utf8_utils.dart';

/// Entry point for the Roar native library (`libroar`).
///
/// Opens the dynamic library, verifies that its C ABI version matches
/// [roarAbiVersion], and exposes synchronous wrappers for the model catalog,
/// WAV I/O, live chunking, offline splitting, text merging, thread sizing,
/// PCM conversion, and logging.
final class RoarLibrary {
  RoarLibrary._(this.libraryPath, this.bindings)
    : _chunkerFinalizer = NativeFinalizer(bindings.chunkerFreePtr.cast()),
      _piecesFinalizer = NativeFinalizer(bindings.piecesFreePtr.cast());

  /// Opens the Roar shared library and verifies ABI compatibility.
  ///
  /// Lookup order:
  /// 1. Explicit [path], when non-null and non-empty.
  /// 2. `ROAR_LIB_DIR` environment variable + platform library name.
  /// 3. Platform default library name (`libroar.so`, `libroar.dylib`, or `roar.dll`).
  ///
  /// Throws [UnsupportedError] if `roar_abi_version()` does not equal
  /// [roarAbiVersion].
  factory RoarLibrary.open({String? path, Map<String, String>? environment}) {
    final resolved = resolveLibraryPath(path: path, environment: environment);
    final dylib = DynamicLibrary.open(resolved);
    final bindings = RoarBindings(dylib);
    final actualAbi = bindings.abiVersion();
    if (actualAbi != roarAbiVersion) {
      throw UnsupportedError(
        'Unsupported Roar ABI version: library reports $actualAbi, '
        'expected $roarAbiVersion.',
      );
    }
    return RoarLibrary._(resolved, bindings);
  }

  /// Resolves the library path or name that [RoarLibrary.open] will pass to
  /// [DynamicLibrary.open].
  static String resolveLibraryPath({
    String? path,
    Map<String, String>? environment,
  }) {
    if (path != null && path.isNotEmpty) {
      assertNoInteriorNul(path, 'path');
      return path;
    }
    final env = environment ?? Platform.environment;
    final libDir = env['ROAR_LIB_DIR'];
    final defaultName = defaultLibraryName();
    if (libDir != null && libDir.isNotEmpty) {
      assertNoInteriorNul(libDir, 'ROAR_LIB_DIR');
      final sep = Platform.pathSeparator;
      final trimmed = libDir.endsWith('/') || libDir.endsWith('\\')
          ? libDir.substring(0, libDir.length - 1)
          : libDir;
      return '$trimmed$sep$defaultName';
    }
    return defaultName;
  }

  /// Returns the default shared library filename for the current platform.
  static String defaultLibraryName() {
    if (Platform.isWindows) {
      return 'roar.dll';
    }
    if (Platform.isMacOS || Platform.isIOS) {
      return 'libroar.dylib';
    }
    return 'libroar.so';
  }

  /// Resolved library path or name passed to [DynamicLibrary.open].
  final String libraryPath;

  /// Low-level C ABI bindings.
  final RoarBindings bindings;

  final NativeFinalizer _chunkerFinalizer;
  final NativeFinalizer _piecesFinalizer;

  /// Returns the library's C ABI version (`roar_abi_version`).
  int get abiVersion => bindings.abiVersion();

  /// Returns the C status name for [status] (`roar_status_name`).
  String statusName(RoarStatus status) => statusNameFromCode(status.code);

  /// Returns the C status name for raw status code [code] (`roar_status_name`).
  String statusNameFromCode(int code) {
    final ptr = bindings.statusName(code);
    return ptr == nullptr ? 'unknown' : ptr.toDartString();
  }

  /// Installs a process-global log callback, or disables logging when `null`.
  ///
  /// Passing a non-null [callback] requires the native C log shim built by
  /// `hook/build.dart`. Passing `null` works even without the shim.
  void setLogCallback(RoarLogCallback? callback) {
    RoarLogBridge.setCallback(bindings, callback);
  }

  /// Number of models in Roar's built-in catalog (`roar_model_count`).
  int get modelCount => bindings.modelCount();

  /// Returns the catalog entry at [index] (`roar_model_at`).
  RoarModelInfo modelAt(int index) {
    final infoPtr = calloc<RoarModelInfoNative>();
    try {
      bindings.modelInfoInitSized(infoPtr, sizeOf<RoarModelInfoNative>());
      final status = bindings.modelAt(index, infoPtr);
      if (status != RoarStatus.ok.code) {
        throw RoarException(
          RoarStatus.fromCode(status),
          'roar_model_at($index)',
        );
      }
      return _readModelInfo(infoPtr.ref);
    } finally {
      calloc.free(infoPtr);
    }
  }

  /// Finds a catalog entry by [id] (`roar_model_find`).
  ///
  /// Throws [RoarException] with [RoarStatus.invalidArg] if [id] is unknown or
  /// contains interior NUL bytes.
  RoarModelInfo findModel(String id) {
    final idPtr = toNativeUtf8Checked(id, 'id');
    final infoPtr = calloc<RoarModelInfoNative>();
    try {
      bindings.modelInfoInitSized(infoPtr, sizeOf<RoarModelInfoNative>());
      final status = bindings.modelFind(idPtr, infoPtr);
      if (status != RoarStatus.ok.code) {
        throw RoarException(
          RoarStatus.fromCode(status),
          'unknown model id: $id',
        );
      }
      return _readModelInfo(infoPtr.ref);
    } finally {
      malloc.free(idPtr);
      calloc.free(infoPtr);
    }
  }

  /// Returns all catalog entries in `models.json` order.
  List<RoarModelInfo> get models {
    final count = modelCount;
    return [for (var i = 0; i < count; i++) modelAt(i)];
  }

  /// Returns the number of mono 16 kHz samples in a WAV file (`roar_wav_samples`).
  ///
  /// Throws [RoarException] with [RoarStatus.format] and Roar's error message
  /// if [bytes] is not a valid 16 kHz mono WAV.
  int wavSampleCount(Uint8List bytes) {
    final bytesPtr = bytes.isEmpty
        ? nullptr
        : malloc.allocate<Uint8>(bytes.length);
    final errPtr = calloc<Uint8>(256);
    try {
      if (bytesPtr != nullptr) {
        bytesPtr.asTypedList(bytes.length).setAll(0, bytes);
      }
      final samples = bindings.wavSamples(
        bytesPtr,
        bytes.length,
        errPtr.cast(),
        256,
      );
      if (samples < 0) {
        final detail = fromNullableNativeUtf8(
          errPtr.cast(),
          allowMalformed: true,
        );
        throw RoarException(
          RoarStatus.format,
          (detail != null && detail.isNotEmpty) ? detail : 'invalid WAV',
        );
      }
      return samples;
    } finally {
      if (bytesPtr != nullptr) {
        malloc.free(bytesPtr);
      }
      calloc.free(errPtr);
    }
  }

  /// Reads a 16 kHz mono WAV (16-bit PCM or 32-bit float) into float samples
  /// (`roar_wav_read`).
  ///
  /// Throws [RoarException] with [RoarStatus.format] and Roar's error message
  /// if [bytes] cannot be parsed.
  Float32List readWav(Uint8List bytes) {
    final bytesPtr = bytes.isEmpty
        ? nullptr
        : malloc.allocate<Uint8>(bytes.length);
    final errPtr = calloc<Uint8>(256);
    Pointer<Float> outPtr = nullptr;
    try {
      if (bytesPtr != nullptr) {
        bytesPtr.asTypedList(bytes.length).setAll(0, bytes);
      }
      final count = bindings.wavSamples(
        bytesPtr,
        bytes.length,
        errPtr.cast(),
        256,
      );
      if (count < 0) {
        final detail = fromNullableNativeUtf8(
          errPtr.cast(),
          allowMalformed: true,
        );
        throw RoarException(
          RoarStatus.format,
          (detail != null && detail.isNotEmpty) ? detail : 'invalid WAV',
        );
      }
      if (count == 0) {
        return Float32List(0);
      }
      outPtr = malloc.allocate<Float>(count * sizeOf<Float>());
      final status = bindings.wavRead(
        bytesPtr,
        bytes.length,
        outPtr,
        count,
        errPtr.cast(),
        256,
      );
      if (status != RoarStatus.ok.code) {
        final detail = fromNullableNativeUtf8(
          errPtr.cast(),
          allowMalformed: true,
        );
        throw RoarException(
          RoarStatus.fromCode(status),
          (detail != null && detail.isNotEmpty) ? detail : 'roar_wav_read',
        );
      }
      return Float32List.fromList(outPtr.asTypedList(count));
    } finally {
      if (outPtr != nullptr) {
        malloc.free(outPtr);
      }
      if (bytesPtr != nullptr) {
        malloc.free(bytesPtr);
      }
      calloc.free(errPtr);
    }
  }

  /// Returns the byte length of a 16-bit PCM WAV holding [sampleCount] samples
  /// (`roar_wav_size_pcm16`). Returns `0` if it would exceed WAV's 4 GB limit.
  int wavSizePcm16(int sampleCount) {
    if (sampleCount < 0) {
      throw const RoarException(
        RoarStatus.invalidArg,
        'sampleCount must be non-negative',
      );
    }
    return bindings.wavSizePcm16(sampleCount);
  }

  /// Encodes mono 16 kHz float [samples] into a 16-bit PCM WAV (`roar_wav_write_pcm16`).
  Uint8List writeWavPcm16(Float32List samples) {
    final byteCount = bindings.wavSizePcm16(samples.length);
    if (byteCount == 0) {
      throw const RoarException(
        RoarStatus.invalidArg,
        'WAV size exceeds 4 GB limit',
      );
    }
    final samplesPtr = samples.isEmpty
        ? nullptr
        : malloc.allocate<Float>(samples.length * sizeOf<Float>());
    final outPtr = malloc.allocate<Uint8>(byteCount);
    try {
      if (samplesPtr != nullptr) {
        samplesPtr.asTypedList(samples.length).setAll(0, samples);
      }
      final status = bindings.wavWritePcm16(
        samplesPtr,
        samples.length,
        outPtr,
        byteCount,
      );
      if (status != RoarStatus.ok.code) {
        throw RoarException(
          RoarStatus.fromCode(status),
          'roar_wav_write_pcm16',
        );
      }
      return Uint8List.fromList(outPtr.asTypedList(byteCount));
    } finally {
      if (samplesPtr != nullptr) {
        malloc.free(samplesPtr);
      }
      malloc.free(outPtr);
    }
  }

  /// Creates a live [RoarChunker] owning its native PCM16 buffer.
  RoarChunker createChunker({RoarChunkerParams? params}) {
    return RoarChunker.create(bindings, _chunkerFinalizer, params: params);
  }

  /// Splits a finished recording into pieces of at most 30 seconds (`roar_split`).
  RoarPieces split(Float32List samples, {bool strict = false}) {
    return RoarPieces.split(
      bindings,
      _piecesFinalizer,
      samples,
      strict: strict,
    );
  }

  /// Returns the float sample count for `[start, end)`, padded to at least
  /// [roarMinPieceSamples] (`roar_piece_samples`).
  int pieceSamples(int start, int end) => bindings.pieceSamples(start, end);

  /// Converts `pcm[start, end)` to normalized floats (`[-1, 1]`) and pads with
  /// trailing zeros up to [capacity] (`roar_pcm16_to_float`).
  ///
  /// When [capacity] is omitted, uses `pieceSamples(start, end)`, which pads
  /// short pieces up to [roarMinPieceSamples].
  Float32List pcm16ToFloat(
    Int16List pcm, {
    int start = 0,
    int? end,
    int? capacity,
  }) {
    final sliceEnd = end ?? pcm.length;
    if (start < 0 || sliceEnd < start || sliceEnd > pcm.length) {
      throw RoarException(
        RoarStatus.invalidArg,
        'slice [$start, $sliceEnd) out of bounds for ${pcm.length} samples',
      );
    }
    final outLen = capacity ?? bindings.pieceSamples(start, sliceEnd);
    if (outLen < 0) {
      throw const RoarException(
        RoarStatus.invalidArg,
        'capacity must be non-negative',
      );
    }
    final pcmPtr = pcm.isEmpty
        ? nullptr
        : malloc.allocate<Int16>(pcm.length * sizeOf<Int16>());
    final outPtr = outLen == 0
        ? nullptr
        : malloc.allocate<Float>(outLen * sizeOf<Float>());
    try {
      if (pcmPtr != nullptr) {
        pcmPtr.asTypedList(pcm.length).setAll(0, pcm);
      }
      final status = bindings.pcm16ToFloat(
        pcmPtr,
        start,
        sliceEnd,
        outPtr,
        outLen,
      );
      if (status != RoarStatus.ok.code) {
        throw RoarException(RoarStatus.fromCode(status), 'roar_pcm16_to_float');
      }
      if (outLen == 0 || outPtr == nullptr) {
        return Float32List(0);
      }
      return Float32List.fromList(outPtr.asTypedList(outLen));
    } finally {
      if (pcmPtr != nullptr) {
        malloc.free(pcmPtr);
      }
      if (outPtr != nullptr) {
        malloc.free(outPtr);
      }
    }
  }

  /// Merges the transcribed text of two consecutive pieces (`roar_merge_texts`).
  ///
  /// Rejects interior NUL bytes in [prev], [next], or [hints].
  String mergeTexts(
    String prev,
    String next, {
    bool hasOverlap = false,
    String? hints,
  }) {
    final prevPtr = toNativeUtf8Checked(prev, 'prev');
    final nextPtr = toNativeUtf8Checked(next, 'next');
    final hintsPtr = toNullableNativeUtf8Checked(hints, 'hints');
    try {
      final mergedPtr = bindings.mergeTexts(
        prevPtr,
        nextPtr,
        hasOverlap ? 1 : 0,
        hintsPtr,
      );
      if (mergedPtr == nullptr) {
        throw const RoarException(RoarStatus.oom, 'roar_merge_texts');
      }
      try {
        return fromNativeUtf8(mergedPtr, allowMalformed: true);
      } finally {
        bindings.stringFree(mergedPtr);
      }
    } finally {
      malloc.free(prevPtr);
      malloc.free(nextPtr);
      if (hintsPtr != nullptr) {
        malloc.free(hintsPtr);
      }
    }
  }

  /// Recommends a thread count (`2..6`) from per-core maximum frequencies and
  /// total core count (`roar_threads_for`).
  int threadsFor({List<int>? maxFreqs, required int cores}) {
    final freqs = maxFreqs;
    final freqsPtr = (freqs == null || freqs.isEmpty)
        ? nullptr
        : malloc.allocate<Int64>(freqs.length * sizeOf<Int64>());
    try {
      if (freqsPtr != nullptr && freqs != null) {
        freqsPtr.asTypedList(freqs.length).setAll(0, freqs);
      }
      return bindings.threadsFor(freqsPtr, freqs?.length ?? 0, cores);
    } finally {
      if (freqsPtr != nullptr) {
        malloc.free(freqsPtr);
      }
    }
  }
}

RoarModelInfo _readModelInfo(RoarModelInfoNative native) {
  return RoarModelInfo(
    id: fromNullableNativeUtf8(native.id) ?? '',
    name: fromNullableNativeUtf8(native.name) ?? '',
    fileName: fromNullableNativeUtf8(native.fileName) ?? '',
    size: native.size,
    sha256: fromNullableNativeUtf8(native.sha256) ?? '',
    url: fromNullableNativeUtf8(native.url) ?? '',
    gpu: native.gpu != 0,
    hints: native.hints != 0,
    strict: native.strict != 0,
    npu: native.npu != 0,
    npuDecoder: RoarBackend.fromCode(native.npuDecoder),
    gpuBackend: RoarBackend.fromCode(native.gpuBackend),
  );
}
