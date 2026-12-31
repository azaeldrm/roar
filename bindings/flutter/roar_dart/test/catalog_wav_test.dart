import 'dart:math' as math;
import 'dart:typed_data';

import 'package:roar_dart/roar_dart.dart';
import 'package:test/test.dart';

void main() {
  late RoarLibrary lib;

  setUpAll(() {
    lib = RoarLibrary.open();
  });

  group('status names', () {
    test('returns expected C names for all ErrorKind values and unknown', () {
      expect(lib.statusName(0), equals('OK'));
      expect(lib.statusName(ErrorKind.invalidUse.code), equals('INVALID_USE'));
      expect(lib.statusName(ErrorKind.outOfMemory.code), equals('OUT_OF_MEMORY'));
      expect(lib.statusName(ErrorKind.modelInvalid.code), equals('MODEL_INVALID'));
      expect(lib.statusName(ErrorKind.hardwareFailed.code), equals('HARDWARE_FAILED'));
      expect(lib.statusName(ErrorKind.npuBusy.code), equals('NPU_BUSY'));
      expect(lib.statusName(ErrorKind.engineBusy.code), equals('ENGINE_BUSY'));
      expect(lib.statusName(ErrorKind.cancelled.code), equals('CANCELLED'));
      expect(lib.statusName(ErrorKind.timeout.code), equals('TIMEOUT'));
      expect(lib.statusName(ErrorKind.input.code), equals('INPUT'));
      expect(lib.statusName(ErrorKind.inputTooLong.code), equals('INPUT_TOO_LONG'));
      expect(lib.statusName(ErrorKind.permission.code), equals('PERMISSION'));
      expect(lib.statusName(ErrorKind.internal.code), equals('INTERNAL'));
      expect(lib.statusName(999), equals('unknown'));
    });
  });

  group('model catalog', () {
    test('lists 6 models and finds each by id', () {
      expect(lib.modelCount, equals(6));
      final all = lib.models;
      expect(all.length, equals(6));

      for (final entry in all) {
        expect(entry.id, isNotEmpty);
        expect(entry.name, isNotEmpty);
        expect(entry.fileName, isNotEmpty);
        expect(entry.size, greaterThan(0));
        expect(entry.sha256.length, equals(64));
        expect(entry.url, startsWith('https://'));

        final found = lib.findModel(entry.id);
        expect(found.id, equals(entry.id));
        expect(found.fileName, equals(entry.fileName));
        expect(found.size, equals(entry.size));
        expect(found.sha256, equals(entry.sha256));
      }
    });

    test('unknown id and out-of-range index fail with invalidArg', () {
      expect(
        () => lib.findModel('nonexistent-model-id'),
        throwsA(
          isA<RoarException>().having(
            (e) => e.kind,
            'status',
            ErrorKind.invalidUse,
          ),
        ),
      );
      expect(
        () => lib.modelAt(-1),
        throwsA(
          isA<RoarException>().having(
            (e) => e.kind,
            'status',
            ErrorKind.invalidUse,
          ),
        ),
      );
      expect(
        () => lib.modelAt(lib.modelCount),
        throwsA(
          isA<RoarException>().having(
            (e) => e.kind,
            'status',
            ErrorKind.invalidUse,
          ),
        ),
      );
    });
  });

  group('WAV round-trip and validation', () {
    test('writes and reads 16-bit PCM WAV accurately', () {
      const count = 4000;
      final input = Float32List(count);
      for (var i = 0; i < count; i++) {
        input[i] = 0.5 * math.sin(2 * math.pi * 440.0 * i / roarSampleRate);
      }

      final expectedBytes = lib.wavSizePcm16(count);
      expect(expectedBytes, equals(44 + count * 2));

      final wav = lib.writeWavPcm16(input);
      expect(wav.length, equals(expectedBytes));
      expect(lib.wavSampleCount(wav), equals(count));

      final roundTrip = lib.readWav(wav);
      expect(roundTrip.length, equals(count));
      for (var i = 0; i < count; i++) {
        expect((roundTrip[i] - input[i]).abs(), lessThan(1e-4));
      }
    });

    test('bad WAV fails with ErrorKind.input and a descriptive message', () {
      final garbage = Uint8List.fromList('not a wav file at all'.codeUnits);

      expect(
        () => lib.wavSampleCount(garbage),
        throwsA(
          isA<RoarException>()
              .having((e) => e.kind, 'kind', ErrorKind.input)
              .having((e) => e.detail, 'detail', isNotEmpty),
        ),
      );

      expect(
        () => lib.readWav(garbage),
        throwsA(
          isA<RoarException>()
              .having((e) => e.kind, 'kind', ErrorKind.input)
              .having((e) => e.detail, 'detail', isNotEmpty),
        ),
      );
    });
  });

  group('mergeTexts, threadsFor, pcm16ToFloat, interior NUL', () {
    test('mergeTexts joins without and with overlap', () {
      final joined = lib.mergeTexts(
        'hello world',
        'next sentence',
        hasOverlap: false,
      );
      expect(joined, contains('hello world'));
      expect(joined, contains('next sentence'));

      final overlapped = lib.mergeTexts(
        'the quick brown fox jumps',
        'brown fox jumps over the lazy dog',
        hasOverlap: true,
      );
      expect(overlapped, equals('the quick brown fox jumps over the lazy dog'));

      final withHints = lib.mergeTexts(
        'we talked about',
        'Roar today',
        hasOverlap: false,
        hints: 'Roar',
      );
      expect(withHints, equals('we talked about Roar today'));
    });

    test('threadsFor recommends 2..6 threads', () {
      final bigLittle = lib.threadsFor(
        maxFreqs: const [
          1800000,
          1800000,
          1800000,
          1800000,
          2800000,
          2800000,
          3000000,
          3200000,
        ],
        cores: 8,
      );
      expect(bigLittle, inInclusiveRange(2, 6));

      final fallback = lib.threadsFor(cores: 8);
      expect(fallback, inInclusiveRange(2, 6));
    });

    test(
      'pcm16ToFloat converts and pads short slices to roarMinPieceSamples',
      () {
        final pcm = Int16List.fromList([0, 16384, -32768, 8192]);
        expect(lib.pieceSamples(0, pcm.length), equals(roarMinPieceSamples));

        final padded = lib.pcm16ToFloat(pcm);
        expect(padded.length, equals(roarMinPieceSamples));
        expect(padded[0], closeTo(0.0, 1e-6));
        expect(padded[1], closeTo(0.5, 1e-4));
        expect(padded[2], closeTo(-1.0, 1e-6));
        expect(padded[3], closeTo(0.25, 1e-4));
        for (var i = pcm.length; i < padded.length; i++) {
          expect(padded[i], equals(0.0));
        }

        final custom = lib.pcm16ToFloat(pcm, start: 1, end: 3, capacity: 8);
        expect(custom.length, equals(8));
        expect(custom[0], closeTo(0.5, 1e-4));
        expect(custom[1], closeTo(-1.0, 1e-6));
        expect(custom.sublist(2), everyElement(equals(0.0)));
      },
    );

    test('interior NUL bytes are rejected in string arguments', () {
      expect(
        () => lib.findModel('whis\u0000per'),
        throwsA(
          isA<RoarException>().having(
            (e) => e.kind,
            'status',
            ErrorKind.invalidUse,
          ),
        ),
      );
      expect(
        () => lib.mergeTexts('a\u0000b', 'c'),
        throwsA(
          isA<RoarException>().having(
            (e) => e.kind,
            'status',
            ErrorKind.invalidUse,
          ),
        ),
      );
      expect(
        () => lib.mergeTexts('a', 'b\u0000c'),
        throwsA(
          isA<RoarException>().having(
            (e) => e.kind,
            'status',
            ErrorKind.invalidUse,
          ),
        ),
      );
      expect(
        () => lib.mergeTexts('a', 'b', hints: 'h\u0000i'),
        throwsA(
          isA<RoarException>().having(
            (e) => e.kind,
            'status',
            ErrorKind.invalidUse,
          ),
        ),
      );
      expect(
        () => RoarLibrary.open(path: 'lib\u0000roar.so'),
        throwsA(
          isA<RoarException>().having(
            (e) => e.kind,
            'status',
            ErrorKind.invalidUse,
          ),
        ),
      );
    });
  });
}
