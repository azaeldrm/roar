import 'dart:convert';
import 'dart:ffi';
import 'dart:io';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:roar_dart/roar_bindings.dart';
import 'package:roar_dart/roar_dart.dart';
import 'package:test/test.dart';

(int offset, int width) _measureField(
  int structSize,
  void Function(Pointer<Uint8> base) writeField,
) {
  final ptr = calloc.allocate<Uint8>(structSize);
  try {
    writeField(ptr);
    final bytes = ptr.asTypedList(structSize);
    var first = -1;
    var last = -1;
    for (var i = 0; i < bytes.length; i++) {
      if (bytes[i] != 0) {
        if (first == -1) first = i;
        last = i;
      }
    }
    expect(first, greaterThanOrEqualTo(0), reason: 'field write was all zeros');
    return (first, last - first + 1);
  } finally {
    calloc.free(ptr);
  }
}

double _nonZeroDouble() {
  final bd = ByteData(8);
  for (var i = 0; i < 8; i++) {
    bd.setUint8(i, 0x11 + i);
  }
  return bd.getFloat64(0, Endian.host);
}

double _nonZeroFloat() {
  final bd = ByteData(4);
  for (var i = 0; i < 4; i++) {
    bd.setUint8(i, 0x21 + i);
  }
  return bd.getFloat32(0, Endian.host);
}

final Pointer<Utf8> _nonZeroPtr = Pointer<Utf8>.fromAddress(0x0102030405060708);
const int _nonZeroInt64 = 0x1122334455667788;
const int _nonZeroInt32 = 0x11223344;

void _fillPiece(RoarPieceNative p) {
  p.index = _nonZeroInt32;
  p.start = _nonZeroInt32;
  p.end = _nonZeroInt32;
  p.hasOverlap = _nonZeroInt32;
  p.reason = _nonZeroInt32;
}

void main() {
  late RoarLibrary lib;
  late Map<String, Object?> layoutJson;

  setUpAll(() {
    lib = RoarLibrary.open();
    final raw = File('test/fixtures/layout-lp64.json').readAsStringSync();
    layoutJson = jsonDecode(raw) as Map<String, Object?>;
  });

  test('ABI version matches expected v1 and layout fixture', () {
    expect(lib.abiVersion, equals(roarAbiVersion));
    expect(roarAbiVersion, equals(1));
    expect(layoutJson['abi_version'], equals(roarAbiVersion));
  });

  test('all 62 C symbols are bound', () {
    expect(RoarBindings.boundSymbols.length, equals(62));
    expect(
      RoarBindings.boundSymbols.toSet().length,
      equals(62),
      reason: 'duplicate symbol in boundSymbols',
    );
    for (final sym in RoarBindings.boundSymbols) {
      expect(
        () => lib.bindings.dylib.lookup<Void>(sym),
        returnsNormally,
        reason: 'missing symbol $sym',
      );
    }
  });

  test('bundled src/roar.h matches ROAR_INCLUDE_DIR/roar.h', () {
    final incDir = Platform.environment['ROAR_INCLUDE_DIR'];
    if (incDir == null || incDir.isEmpty) {
      markTestSkipped('ROAR_INCLUDE_DIR is not set');
      return;
    }
    final upstream = File('$incDir${Platform.pathSeparator}roar.h');
    expect(upstream.existsSync(), isTrue);
    final local = File('src/roar.h');
    expect(local.existsSync(), isTrue);
    expect(local.readAsStringSync(), equals(upstream.readAsStringSync()));
  });

  test('all 13 struct sizes and field offsets match layout-lp64.json', () {
    if (sizeOf<IntPtr>() != 8) {
      markTestSkipped('layout-lp64.json applies to 64-bit LP64 hosts');
      return;
    }

    final structs = layoutJson['structs']! as Map<String, Object?>;
    expect(structs.length, equals(13));

    void checkStruct(
      String name,
      int actualSize,
      Map<String, void Function(Pointer<Uint8>)> writers,
    ) {
      final spec = structs[name]! as Map<String, Object?>;
      expect(actualSize, equals(spec['size']), reason: '$name size mismatch');
      final fields = spec['fields']! as Map<String, Object?>;
      expect(
        writers.keys.toSet(),
        equals(fields.keys.toSet()),
        reason: '$name field list mismatch',
      );
      for (final entry in writers.entries) {
        final expected = (fields[entry.key]! as List<Object?>).cast<int>();
        final (off, width) = _measureField(actualSize, entry.value);
        expect(
          [off, width],
          equals(expected),
          reason: '$name.${entry.key} [offset, width] mismatch',
        );
      }
    }

    final d = _nonZeroDouble();
    final f = _nonZeroFloat();

    checkStruct('roar_hardware_event', sizeOf<RoarHardwareEventNative>(), {
      'struct_size': (p) =>
          p.cast<RoarHardwareEventNative>().ref.structSize = _nonZeroInt64,
      'type': (p) => p.cast<RoarHardwareEventNative>().ref.type = _nonZeroInt32,
      'route': (p) =>
          p.cast<RoarHardwareEventNative>().ref.route = _nonZeroInt32,
      'reason': (p) =>
          p.cast<RoarHardwareEventNative>().ref.reason = _nonZeroInt32,
      'job': (p) => p.cast<RoarHardwareEventNative>().ref.job = _nonZeroInt64,
      'waited_ms': (p) => p.cast<RoarHardwareEventNative>().ref.waitedMs = d,
    });

    checkStruct('roar_model_info', sizeOf<RoarModelInfoNative>(), {
      'struct_size': (p) =>
          p.cast<RoarModelInfoNative>().ref.structSize = _nonZeroInt64,
      'id': (p) => p.cast<RoarModelInfoNative>().ref.id = _nonZeroPtr,
      'name': (p) => p.cast<RoarModelInfoNative>().ref.name = _nonZeroPtr,
      'family': (p) => p.cast<RoarModelInfoNative>().ref.family = _nonZeroPtr,
      'license': (p) => p.cast<RoarModelInfoNative>().ref.license = _nonZeroPtr,
      'memory_bytes': (p) =>
          p.cast<RoarModelInfoNative>().ref.memoryBytes = _nonZeroInt64,
      'file_name': (p) =>
          p.cast<RoarModelInfoNative>().ref.fileName = _nonZeroPtr,
      'size': (p) => p.cast<RoarModelInfoNative>().ref.size = _nonZeroInt64,
      'sha256': (p) => p.cast<RoarModelInfoNative>().ref.sha256 = _nonZeroPtr,
      'url': (p) => p.cast<RoarModelInfoNative>().ref.url = _nonZeroPtr,
      'gpu': (p) => p.cast<RoarModelInfoNative>().ref.gpu = _nonZeroInt32,
      'hints': (p) => p.cast<RoarModelInfoNative>().ref.hints = _nonZeroInt32,
      'strict': (p) => p.cast<RoarModelInfoNative>().ref.strict = _nonZeroInt32,
      'npu': (p) => p.cast<RoarModelInfoNative>().ref.npu = _nonZeroInt32,
    });

    checkStruct('roar_options', sizeOf<RoarOptionsNative>(), {
      'struct_size': (p) =>
          p.cast<RoarOptionsNative>().ref.structSize = _nonZeroInt64,
      'model_path': (p) =>
          p.cast<RoarOptionsNative>().ref.modelPath = _nonZeroPtr,
      'route': (p) => p.cast<RoarOptionsNative>().ref.route = _nonZeroInt32,
      'threads': (p) => p.cast<RoarOptionsNative>().ref.threads = _nonZeroInt32,
      'low_priority': (p) =>
          p.cast<RoarOptionsNative>().ref.lowPriority = _nonZeroInt32,
      'npu_wait_ms': (p) =>
          p.cast<RoarOptionsNative>().ref.npuWaitMs = _nonZeroInt32,
      'dsp_lib_dir': (p) =>
          p.cast<RoarOptionsNative>().ref.dspLibDir = _nonZeroPtr,
      'pipeline_cache_dir': (p) =>
          p.cast<RoarOptionsNative>().ref.pipelineCacheDir = _nonZeroPtr,
      'strict': (p) => p.cast<RoarOptionsNative>().ref.strict = _nonZeroInt32,
      'disable_vulkan': (p) =>
          p.cast<RoarOptionsNative>().ref.disableVulkan = _nonZeroInt32,
      'skip_routes': (p) =>
          p.cast<RoarOptionsNative>().ref.skipRoutes = _nonZeroInt32,
    });

    checkStruct('roar_transcribe_params', sizeOf<RoarTranscribeParamsNative>(), {
      'struct_size': (p) =>
          p.cast<RoarTranscribeParamsNative>().ref.structSize = _nonZeroInt64,
      'samples': (p) =>
          p.cast<RoarTranscribeParamsNative>().ref.samples = _nonZeroPtr.cast(),
      'sample_count': (p) =>
          p.cast<RoarTranscribeParamsNative>().ref.sampleCount = _nonZeroInt64,
      'job': (p) =>
          p.cast<RoarTranscribeParamsNative>().ref.job = _nonZeroInt64,
      'listener': (p) =>
          p.cast<RoarTranscribeParamsNative>().ref.listener =
              _nonZeroPtr.cast(),
      'listener_user': (p) =>
          p.cast<RoarTranscribeParamsNative>().ref.listenerUser =
              _nonZeroPtr.cast(),
      'hints': (p) =>
          p.cast<RoarTranscribeParamsNative>().ref.hints = _nonZeroPtr,
      'language': (p) =>
          p.cast<RoarTranscribeParamsNative>().ref.language = _nonZeroPtr,
      'strict': (p) =>
          p.cast<RoarTranscribeParamsNative>().ref.strict = _nonZeroInt32,
    });

    checkStruct('roar_result', sizeOf<RoarResultNative>(), {
      'struct_size': (p) =>
          p.cast<RoarResultNative>().ref.structSize = _nonZeroInt64,
      'job': (p) => p.cast<RoarResultNative>().ref.job = _nonZeroInt64,
      'route': (p) => p.cast<RoarResultNative>().ref.route = _nonZeroInt32,
      'fell_back': (p) =>
          p.cast<RoarResultNative>().ref.fellBack = _nonZeroInt32,
      'fallback_reason': (p) =>
          p.cast<RoarResultNative>().ref.fallbackReason = _nonZeroInt32,
      'hardware_wait_ms': (p) =>
          p.cast<RoarResultNative>().ref.hardwareWaitMs = d,
      'first_output_ms': (p) =>
          p.cast<RoarResultNative>().ref.firstOutputMs = d,
      'total_ms': (p) => p.cast<RoarResultNative>().ref.totalMs = d,
      'stopped': (p) => p.cast<RoarResultNative>().ref.stopped = _nonZeroInt32,
      'text': (p) => p.cast<RoarResultNative>().ref.text = _nonZeroPtr,
      'language': (p) => p.cast<RoarResultNative>().ref.language = _nonZeroPtr,
      'route_detail': (p) =>
          p.cast<RoarResultNative>().ref.routeDetail = _nonZeroPtr,
      'audio_ms': (p) => p.cast<RoarResultNative>().ref.audioMs = _nonZeroInt64,
      'mel_ms': (p) => p.cast<RoarResultNative>().ref.melMs = d,
      'encode_ms': (p) => p.cast<RoarResultNative>().ref.encodeMs = d,
      'decode_ms': (p) => p.cast<RoarResultNative>().ref.decodeMs = d,
      'swap_ms': (p) => p.cast<RoarResultNative>().ref.swapMs = d,
    });

    checkStruct('roar_piece', sizeOf<RoarPieceNative>(), {
      'index': (p) => p.cast<RoarPieceNative>().ref.index = _nonZeroInt32,
      'start': (p) => p.cast<RoarPieceNative>().ref.start = _nonZeroInt32,
      'end': (p) => p.cast<RoarPieceNative>().ref.end = _nonZeroInt32,
      'has_overlap': (p) =>
          p.cast<RoarPieceNative>().ref.hasOverlap = _nonZeroInt32,
      'reason': (p) => p.cast<RoarPieceNative>().ref.reason = _nonZeroInt32,
    });

    checkStruct('roar_chunker_params', sizeOf<RoarChunkerParamsNative>(), {
      'struct_size': (p) =>
          p.cast<RoarChunkerParamsNative>().ref.structSize = _nonZeroInt64,
      'rate': (p) => p.cast<RoarChunkerParamsNative>().ref.rate = _nonZeroInt32,
      'min_ms': (p) =>
          p.cast<RoarChunkerParamsNative>().ref.minMs = _nonZeroInt32,
      'max_ms': (p) =>
          p.cast<RoarChunkerParamsNative>().ref.maxMs = _nonZeroInt32,
      'pause_ms': (p) =>
          p.cast<RoarChunkerParamsNative>().ref.pauseMs = _nonZeroInt32,
      'fallback_window_ms': (p) =>
          p.cast<RoarChunkerParamsNative>().ref.fallbackWindowMs =
              _nonZeroInt32,
      'fallback_overlap_ms': (p) =>
          p.cast<RoarChunkerParamsNative>().ref.fallbackOverlapMs =
              _nonZeroInt32,
      'voice_rms': (p) => p.cast<RoarChunkerParamsNative>().ref.voiceRms = d,
    });

    checkStruct('roar_block', sizeOf<RoarBlockNative>(), {
      'struct_size': (p) =>
          p.cast<RoarBlockNative>().ref.structSize = _nonZeroInt64,
      'rms': (p) => p.cast<RoarBlockNative>().ref.rms = d,
      'level': (p) => p.cast<RoarBlockNative>().ref.level = f,
      'muted': (p) => p.cast<RoarBlockNative>().ref.muted = _nonZeroInt32,
      'has_piece': (p) =>
          p.cast<RoarBlockNative>().ref.hasPiece = _nonZeroInt32,
      'piece': (p) => _fillPiece(p.cast<RoarBlockNative>().ref.piece),
    });

    checkStruct('roar_finish', sizeOf<RoarFinishNative>(), {
      'struct_size': (p) =>
          p.cast<RoarFinishNative>().ref.structSize = _nonZeroInt64,
      'kind': (p) => p.cast<RoarFinishNative>().ref.kind = _nonZeroInt32,
      'start': (p) => p.cast<RoarFinishNative>().ref.start = _nonZeroInt32,
      'end': (p) => p.cast<RoarFinishNative>().ref.end = _nonZeroInt32,
      'has_tail': (p) => p.cast<RoarFinishNative>().ref.hasTail = _nonZeroInt32,
      'tail': (p) => _fillPiece(p.cast<RoarFinishNative>().ref.tail),
      'audio_ms': (p) => p.cast<RoarFinishNative>().ref.audioMs = _nonZeroInt64,
    });

    checkStruct('roar_live_params', sizeOf<RoarLiveParamsNative>(), {
      'struct_size': (p) =>
          p.cast<RoarLiveParamsNative>().ref.structSize = _nonZeroInt64,
      'first_ms': (p) =>
          p.cast<RoarLiveParamsNative>().ref.firstMs = _nonZeroInt32,
      'interval_ms': (p) =>
          p.cast<RoarLiveParamsNative>().ref.intervalMs = _nonZeroInt32,
      'min_ms': (p) => p.cast<RoarLiveParamsNative>().ref.minMs = _nonZeroInt32,
      'max_ms': (p) => p.cast<RoarLiveParamsNative>().ref.maxMs = _nonZeroInt32,
      'pause_ms': (p) =>
          p.cast<RoarLiveParamsNative>().ref.pauseMs = _nonZeroInt32,
      'strict': (p) =>
          p.cast<RoarLiveParamsNative>().ref.strict = _nonZeroInt32,
      'hints': (p) => p.cast<RoarLiveParamsNative>().ref.hints = _nonZeroPtr,
      'language': (p) =>
          p.cast<RoarLiveParamsNative>().ref.language = _nonZeroPtr,
    });

    checkStruct('roar_live_fed', sizeOf<RoarLiveFedNative>(), {
      'struct_size': (p) =>
          p.cast<RoarLiveFedNative>().ref.structSize = _nonZeroInt64,
      'level': (p) => p.cast<RoarLiveFedNative>().ref.level = f,
      'muted': (p) => p.cast<RoarLiveFedNative>().ref.muted = _nonZeroInt32,
      'ready': (p) => p.cast<RoarLiveFedNative>().ref.ready = _nonZeroInt32,
    });

    checkStruct('roar_live_update', sizeOf<RoarLiveUpdateNative>(), {
      'struct_size': (p) =>
          p.cast<RoarLiveUpdateNative>().ref.structSize = _nonZeroInt64,
      'committed': (p) =>
          p.cast<RoarLiveUpdateNative>().ref.committed = _nonZeroPtr,
      'partial': (p) =>
          p.cast<RoarLiveUpdateNative>().ref.partial = _nonZeroPtr,
      'language': (p) =>
          p.cast<RoarLiveUpdateNative>().ref.language = _nonZeroPtr,
      'changed': (p) =>
          p.cast<RoarLiveUpdateNative>().ref.changed = _nonZeroInt32,
      'ran': (p) => p.cast<RoarLiveUpdateNative>().ref.ran = _nonZeroInt32,
      'done': (p) => p.cast<RoarLiveUpdateNative>().ref.done = _nonZeroInt32,
    });

    checkStruct('roar_live_job', sizeOf<RoarLiveJobNative>(), {
      'struct_size': (p) =>
          p.cast<RoarLiveJobNative>().ref.structSize = _nonZeroInt64,
      'final_phrase': (p) =>
          p.cast<RoarLiveJobNative>().ref.finalPhrase = _nonZeroInt32,
      'start': (p) => p.cast<RoarLiveJobNative>().ref.start = _nonZeroInt32,
      'end': (p) => p.cast<RoarLiveJobNative>().ref.end = _nonZeroInt32,
      'samples': (p) => p.cast<RoarLiveJobNative>().ref.samples = _nonZeroInt64,
      'hints': (p) => p.cast<RoarLiveJobNative>().ref.hints = _nonZeroPtr,
      'language': (p) => p.cast<RoarLiveJobNative>().ref.language = _nonZeroPtr,
    });
  });
}
