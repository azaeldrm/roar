import 'dart:math' as math;
import 'dart:typed_data';

import 'package:roar_dart/roar_dart.dart';
import 'package:test/test.dart';

Int16List _tonePcm16(int samples, {double amp = 0.5, double freqHz = 440.0}) {
  final out = Int16List(samples);
  for (var i = 0; i < samples; i++) {
    out[i] =
        (amp * 32767.0 * math.sin(2 * math.pi * freqHz * i / roarSampleRate))
            .round();
  }
  return out;
}

Int16List _silencePcm16(int samples) => Int16List(samples);

void main() {
  late RoarLibrary lib;

  setUpAll(() {
    lib = RoarLibrary.open();
  });

  group('RoarChunker', () {
    test('bad params fail with RoarException(invalidArg)', () {
      expect(
        () => lib.createChunker(params: const RoarChunkerParams(rate: 0)),
        throwsA(
          isA<RoarException>().having(
            (e) => e.status,
            'status',
            RoarStatus.invalidArg,
          ),
        ),
      );
      expect(
        () => lib.createChunker(
          params: const RoarChunkerParams(minMs: 20000, maxMs: 5000),
        ),
        throwsA(
          isA<RoarException>().having(
            (e) => e.status,
            'status',
            RoarStatus.invalidArg,
          ),
        ),
      );
    });

    test('silent recording finishes as silent', () {
      final chunker = lib.createChunker();
      try {
        final block = _silencePcm16(1600);
        for (var i = 0; i < 15; i++) {
          chunker.capture(block);
        }
        final finish = chunker.finish(strict: true);
        expect(finish.kind, equals(RoarFinishKind.silent));
        expect(chunker.describe(), isNotEmpty);
      } finally {
        chunker.dispose();
      }
    });

    test('short loud speech finishes as single with speech span and audio', () {
      final chunker = lib.createChunker();
      try {
        final loud = _tonePcm16(1600); // 100 ms blocks
        RoarBlock? lastBlock;
        for (var i = 0; i < 20; i++) {
          lastBlock = chunker.capture(loud);
        }
        expect(lastBlock, isNotNull);
        expect(lastBlock!.rms, greaterThan(0.1));
        expect(lastBlock.level, greaterThan(0.1));
        expect(lastBlock.muted, isFalse);
        expect(lastBlock.hasPiece, isFalse);

        final span = chunker.speechSpan();
        expect(span, isNotNull);
        expect(span!.end, greaterThan(span.start));

        final finish = chunker.finish();
        expect(finish.kind, equals(RoarFinishKind.single));
        expect(finish.end, greaterThan(finish.start));
        expect(finish.audioMs, greaterThan(0));

        final audio = chunker.pieceAudio(finish.start, finish.end);
        expect(audio.length, greaterThanOrEqualTo(roarMinPieceSamples));
        expect(chunker.describe(), isNotEmpty);
      } finally {
        chunker.dispose();
      }
    });

    test('feed emits a pause cut and finishes as streamed', () {
      final chunker = lib.createChunker(
        params: const RoarChunkerParams(
          minMs: 2000,
          maxMs: 6000,
          pauseMs: 300,
          fallbackWindowMs: 1000,
          fallbackOverlapMs: 500,
          voiceRms: 0.01,
        ),
      );
      try {
        final loud = _tonePcm16(1600); // 100 ms
        final quiet = _silencePcm16(1600);
        final cuts = <RoarPiece>[];

        // 2.5 seconds of speech
        for (var i = 0; i < 25; i++) {
          final cut = chunker.feed(loud, rms: 0.3);
          if (cut != null) cuts.add(cut);
        }
        // 0.6 seconds of silence -> pause cut
        for (var i = 0; i < 6; i++) {
          final cut = chunker.feed(quiet, rms: 0.0);
          if (cut != null) cuts.add(cut);
        }
        // 1.0 second of trailing speech
        for (var i = 0; i < 10; i++) {
          final cut = chunker.feed(loud, rms: 0.3);
          if (cut != null) cuts.add(cut);
        }

        expect(cuts, isNotEmpty);
        expect(cuts.first.reason, equals(RoarCutReason.pause));
        expect(cuts.first.end, greaterThan(cuts.first.start));

        final cutAudio = chunker.pieceAudio(cuts.first.start, cuts.first.end);
        expect(cutAudio.length, greaterThanOrEqualTo(roarMinPieceSamples));

        final finish = chunker.finish();
        expect(finish.kind, equals(RoarFinishKind.streamed));
        expect(finish.hasTail, isTrue);
        expect(chunker.describe(), isNotEmpty);
      } finally {
        chunker.dispose();
      }
    });

    test('capture emits an edge cut on continuous loud speech', () {
      final chunker = lib.createChunker(
        params: const RoarChunkerParams(
          minMs: 2000,
          maxMs: 4000,
          pauseMs: 300,
          fallbackWindowMs: 1000,
          fallbackOverlapMs: 500,
          voiceRms: 0.01,
        ),
      );
      try {
        final loud = _tonePcm16(1600); // 100 ms
        final cuts = <RoarPiece>[];
        for (var i = 0; i < 50; i++) {
          final block = chunker.capture(loud);
          if (block.piece != null) {
            cuts.add(block.piece!);
          }
        }
        expect(cuts, isNotEmpty);
        expect(cuts.first.reason, equals(RoarCutReason.edge));
        final finish = chunker.finish();
        expect(finish.kind, equals(RoarFinishKind.streamed));
      } finally {
        chunker.dispose();
      }
    });

    test(
      'capture rolls back muted blocks so sampleCount matches C offsets',
      () {
        final chunker = lib.createChunker();
        try {
          final zeros = _silencePcm16(1600); // 100 ms exact zeros
          var mutedBlocks = 0;
          for (var i = 0; i < 12; i++) {
            final block = chunker.capture(zeros);
            if (block.muted) {
              mutedBlocks++;
            }
          }
          // First 9 blocks (14400 samples) are fed; once a full second of exact
          // zeros is reached (block 10..12), C flags muted=1 and does not feed
          // them, so sampleCount must stay at 14400 (not 19200).
          expect(mutedBlocks, equals(3));
          expect(chunker.sampleCount, equals(14400));

          // Subsequent loud speech stays aligned with C's offsets.
          final loud = _tonePcm16(1600);
          for (var i = 0; i < 5; i++) {
            final block = chunker.capture(loud);
            expect(block.muted, isFalse);
          }
          expect(chunker.sampleCount, equals(14400 + 5 * 1600));

          final finish = chunker.finish();
          expect(finish.kind, equals(RoarFinishKind.single));
          expect(finish.end, lessThanOrEqualTo(chunker.sampleCount));
          final audio = chunker.pieceAudio(finish.start, finish.end);
          expect(audio.length, greaterThanOrEqualTo(roarMinPieceSamples));
        } finally {
          chunker.dispose();
        }
      },
    );

    test(
      'int32 offset overflow past INT32_MAX is rejected with invalidArg',
      () {
        final chunker = lib.createChunker();
        try {
          chunker.setSampleCountForTesting(0x7fffffff - 10);
          final block = _tonePcm16(20);
          expect(
            () => chunker.feed(block, rms: 0.2),
            throwsA(
              isA<RoarException>().having(
                (e) => e.status,
                'status',
                RoarStatus.invalidArg,
              ),
            ),
          );
          expect(
            () => chunker.capture(block),
            throwsA(
              isA<RoarException>().having(
                (e) => e.status,
                'status',
                RoarStatus.invalidArg,
              ),
            ),
          );
          expect(chunker.sampleCount, equals(0x7fffffff - 10));
        } finally {
          chunker.dispose();
        }
      },
    );

    test('double dispose is safe and use after dispose throws StateError', () {
      final chunker = lib.createChunker();
      chunker.dispose();
      chunker.dispose();
      expect(chunker.isDisposed, isTrue);

      expect(() => chunker.sampleCount, throwsStateError);
      expect(() => chunker.feed(_tonePcm16(160), rms: 0.1), throwsStateError);
      expect(() => chunker.capture(_tonePcm16(160)), throwsStateError);
      expect(chunker.finish, throwsStateError);
      expect(chunker.speechSpan, throwsStateError);
      expect(chunker.describe, throwsStateError);
      expect(() => chunker.pieceAudio(0, 0), throwsStateError);
    });
  });

  group('RoarPieces (split)', () {
    test('splits > 30 s recording into multiple pieces with valid audio', () {
      // 45 seconds of speech with a 1-second pause at 20 s
      const totalSamples = 45 * roarSampleRate;
      final audio = Float32List(totalSamples);
      for (var i = 0; i < totalSamples; i++) {
        final sec = i / roarSampleRate;
        if (sec >= 20.0 && sec < 21.0) {
          audio[i] = 0.0;
        } else {
          audio[i] = 0.4 * math.sin(2 * math.pi * 300.0 * i / roarSampleRate);
        }
      }

      final pieces = lib.split(audio);
      try {
        expect(pieces.length, greaterThanOrEqualTo(2));
        final all = pieces.toList();
        expect(all.length, equals(pieces.length));
        for (var i = 0; i < all.length; i++) {
          final item = all[i];
          expect(item.piece.index, equals(i));
          expect(item.piece.end, greaterThan(item.piece.start));
          expect(
            item.piece.end - item.piece.start,
            lessThanOrEqualTo(roarMaxPieceSamples),
          );
          expect(item.audio.length, greaterThanOrEqualTo(roarMinPieceSamples));
        }
      } finally {
        pieces.dispose();
      }

      // Double dispose is safe; use after dispose throws StateError.
      pieces.dispose();
      expect(pieces.isDisposed, isTrue);
      expect(() => pieces.length, throwsStateError);
      expect(() => pieces[0], throwsStateError);
    });

    test('split of empty audio returns 0 pieces', () {
      final pieces = lib.split(Float32List(0));
      try {
        expect(pieces.length, equals(0));
        expect(pieces.toList(), isEmpty);
      } finally {
        pieces.dispose();
      }
    });

    test(
      'split pads audio shorter than 1.1 s with zeros to roarMinPieceSamples',
      () {
        const shortLen = 4000; // 0.25 s
        final audio = Float32List(shortLen);
        for (var i = 0; i < shortLen; i++) {
          audio[i] = 0.25;
        }

        final pieces = lib.split(audio);
        try {
          expect(pieces.length, equals(1));
          final item = pieces[0];
          expect(item.piece.start, equals(0));
          expect(item.piece.end, equals(shortLen));
          expect(item.audio.length, equals(roarMinPieceSamples));
          for (var i = 0; i < shortLen; i++) {
            expect(item.audio[i], closeTo(0.25, 1e-6));
          }
          for (var i = shortLen; i < item.audio.length; i++) {
            expect(item.audio[i], equals(0.0));
          }
        } finally {
          pieces.dispose();
        }
      },
    );
  });
}
