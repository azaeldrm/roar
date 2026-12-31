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
final class RoarLibrary {
  RoarLibrary._(this.libraryPath, this.bindings)
    : _chunkerFinalizer = NativeFinalizer(bindings.chunkerFreePtr.cast()),
      _piecesFinalizer = NativeFinalizer(bindings.piecesFreePtr.cast());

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

  static String defaultLibraryName() {
    if (Platform.isWindows) {
      return 'roar.dll';
    }
    if (Platform.isMacOS || Platform.isIOS) {
      return 'libroar.dylib';
    }
    return 'libroar.so';
  }

  final String libraryPath;
  final RoarBindings bindings;

  final NativeFinalizer _chunkerFinalizer;
  final NativeFinalizer _piecesFinalizer;

  int get abiVersion => bindings.abiVersion();

  int nextJob() => bindings.nextJob();

  String lastError() {
    final ptr = bindings.lastError();
    return ptr == nullptr ? '' : ptr.toDartString();
  }

  String statusName(int code) {
    final ptr = bindings.statusName(code);
    return ptr == nullptr ? 'UNKNOWN' : ptr.toDartString();
  }

  void verifyModel(String modelPath) {
    final pathPtr = toNativeUtf8Checked(modelPath, 'modelPath');
    try {
      final status = bindings.verifyModel(pathPtr);
      if (status != 0) {
        throw RoarException(ErrorKind.fromCode(status), lastError());
      }
    } finally {
      malloc.free(pathPtr);
    }
  }

  bool isSupported(Route route, {String? dspLibDir}) {
    final dspPtr = toNullableNativeUtf8Checked(dspLibDir, 'dspLibDir');
    try {
      return bindings.isSupported(route.code, dspPtr) != 0;
    } finally {
      if (dspPtr != nullptr) {
        malloc.free(dspPtr);
      }
    }
  }

  void setLogCallback(RoarLogCallback? callback) {
    RoarLogBridge.setCallback(bindings, callback);
  }

  int get modelCount => bindings.modelCount();

  RoarModelInfo modelAt(int index) {
    final infoPtr = calloc<RoarModelInfoNative>();
    try {
      bindings.modelInfoInit(infoPtr, sizeOf<RoarModelInfoNative>());
      final status = bindings.modelAt(index, infoPtr);
      if (status != 0) {
        throw RoarException(ErrorKind.fromCode(status), lastError());
      }
      return _readModelInfo(infoPtr.ref);
    } finally {
      calloc.free(infoPtr);
    }
  }

  RoarModelInfo findModel(String id) {
    final idPtr = toNativeUtf8Checked(id, 'id');
    final infoPtr = calloc<RoarModelInfoNative>();
    try {
      bindings.modelInfoInit(infoPtr, sizeOf<RoarModelInfoNative>());
      final status = bindings.modelFind(idPtr, infoPtr);
      if (status != 0) {
        throw RoarException(ErrorKind.fromCode(status), lastError());
      }
      return _readModelInfo(infoPtr.ref);
    } finally {
      malloc.free(idPtr);
      calloc.free(infoPtr);
    }
  }

  List<RoarModelInfo> get models {
    final count = modelCount;
    return [for (var i = 0; i < count; i++) modelAt(i)];
  }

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
          ErrorKind.input,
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
          ErrorKind.input,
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
      if (status != 0) {
        final detail = fromNullableNativeUtf8(
          errPtr.cast(),
          allowMalformed: true,
        );
        throw RoarException(
          ErrorKind.fromCode(status),
          (detail != null && detail.isNotEmpty) ? detail : lastError(),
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

  int wavSizePcm16(int sampleCount) {
    if (sampleCount < 0) {
      throw RoarException(
        ErrorKind.invalidUse,
        'sampleCount must be non-negative',
      );
    }
    return bindings.wavSizePcm16(sampleCount);
  }

  Uint8List writeWavPcm16(Float32List samples) {
    final byteCount = bindings.wavSizePcm16(samples.length);
    if (byteCount == 0) {
      throw RoarException(ErrorKind.invalidUse, 'WAV size exceeds 4 GB limit');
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
      if (status != 0) {
        throw RoarException(ErrorKind.fromCode(status), lastError());
      }
      return Uint8List.fromList(outPtr.asTypedList(byteCount));
    } finally {
      if (samplesPtr != nullptr) {
        malloc.free(samplesPtr);
      }
      malloc.free(outPtr);
    }
  }

  RoarChunker createChunker({RoarChunkerParams? params}) {
    return RoarChunker.create(bindings, _chunkerFinalizer, params: params);
  }

  RoarPieces split(Float32List samples, {bool strict = false}) {
    return RoarPieces.split(
      bindings,
      _piecesFinalizer,
      samples,
      strict: strict,
    );
  }

  int pieceSamples(int start, int end) => bindings.pieceSamples(start, end);

  Float32List pcm16ToFloat(
    Int16List pcm, {
    int start = 0,
    int? end,
    int? capacity,
  }) {
    final sliceEnd = end ?? pcm.length;
    if (start < 0 || sliceEnd < start || sliceEnd > pcm.length) {
      throw RoarException(
        ErrorKind.invalidUse,
        'slice [$start, $sliceEnd) out of bounds for ${pcm.length} samples',
      );
    }
    final outLen = capacity ?? bindings.pieceSamples(start, sliceEnd);
    if (outLen < 0) {
      throw RoarException(
        ErrorKind.invalidUse,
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
      if (status != 0) {
        throw RoarException(ErrorKind.fromCode(status), lastError());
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
        throw RoarException(ErrorKind.outOfMemory, 'roar_merge_texts');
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
    family: fromNullableNativeUtf8(native.family) ?? '',
    license: fromNullableNativeUtf8(native.license) ?? '',
    memoryBytes: native.memoryBytes,
    fileName: fromNullableNativeUtf8(native.fileName) ?? '',
    size: native.size,
    sha256: fromNullableNativeUtf8(native.sha256) ?? '',
    url: fromNullableNativeUtf8(native.url) ?? '',
    gpu: native.gpu != 0,
    hints: native.hints != 0,
    strict: native.strict != 0,
    npu: native.npu != 0,
  );
}
