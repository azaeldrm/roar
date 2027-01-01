import 'dart:async';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:roar_dart/roar_dart.dart';
import 'package:roar_dart/src/dictation.dart' show DictationTranscriber;
import 'package:roar_dart/src/engine.dart' show RoarLiveStepResult;
import 'package:test/test.dart';

Int16List _tonePcm16(int samples, {double amp = 0.45, double freqHz = 440.0}) {
  final out = Int16List(samples);
  for (var i = 0; i < samples; i++) {
    out[i] =
        (amp * 32767.0 * math.sin(2 * math.pi * freqHz * i / roarSampleRate))
            .round();
  }
  return out;
}

Int16List _silencePcm16(int samples) => Int16List(samples);

Int16List _floatToPcm16(Float32List samples) {
  final out = Int16List(samples.length);
  for (var i = 0; i < samples.length; i++) {
    final v = (samples[i].clamp(-1.0, 1.0) * 32767.0).round();
    out[i] = v.clamp(-32768, 32767);
  }
  return out;
}

Uint8List _int16ToLeBytes(Int16List samples) {
  final out = Uint8List(samples.length * 2);
  final bd = ByteData.sublistView(out);
  for (var i = 0; i < samples.length; i++) {
    bd.setInt16(i * 2, samples[i], Endian.little);
  }
  return out;
}

final class _FakeCall {
  const _FakeCall({
    required this.isLong,
    required this.strict,
    required this.sampleCount,
    required this.hints,
    required this.language,
  });

  final bool isLong;
  final bool strict;
  final int sampleCount;
  final String? hints;
  final String? language;
}

final class _FakeTranscriber implements DictationTranscriber {
  _FakeTranscriber({
    this.route = Route.gpu,
    this.delay = Duration.zero,
    this.handler,
  });

  @override
  final Route route;
  final Duration delay;
  final Future<TranscribeResult> Function(
    int callIndex,
    _FakeCall call,
    RoarCancelToken? token,
  )?
  handler;

  final List<_FakeCall> calls = [];
  int cancelledCalls = 0;

  Future<TranscribeResult> _run(_FakeCall call, RoarCancelToken? token) async {
    final idx = calls.length;
    calls.add(call);
    if (token != null && token.isCancelled) {
      cancelledCalls++;
      throw RoarCancelledException('cancelled before start');
    }
    if (handler != null) {
      return handler!(idx, call, token);
    }
    if (delay > Duration.zero) {
      final completer = Completer<void>();
      final timer = Timer(delay, () {
        if (!completer.isCompleted) completer.complete();
      });
      void onCancel() {
        timer.cancel();
        if (!completer.isCompleted) {
          completer.completeError(RoarCancelledException('fake cancel'));
        }
      }

      token?.addListener(onCancel);
      try {
        await completer.future;
      } catch (e) {
        if (e is RoarCancelledException) {
          cancelledCalls++;
        }
        rethrow;
      } finally {
        token?.removeListener(onCancel);
      }
    }
    if (token != null && token.isCancelled) {
      cancelledCalls++;
      throw RoarCancelledException('cancelled');
    }
    // Simulate a model that reports detected language when auto-detecting and
    // returns the passed language (or null if the model doesn't report it).
    final reportedLang = call.language ?? 'en';
    return TranscribeResult(
      job: idx,
      route: route,
      fellBack: false,
      fallbackReason: null,
      hardwareWaitMs: 0.0,
      firstOutputMs: 0.0,
      totalMs: 17.0,
      stopped: false,
      text: 'piece$idx words here',
      language: reportedLang,
      routeDetail: 'ok',
      audioMs: 1000,
      melMs: 2.0,
      encodeMs: 10.0,
      decodeMs: 5.0,
    );
  }

  @override
  Future<TranscribeResult> transcribe(
    Float32List samples, {
    String? hints,
    String? language,
    bool? strict,
    RoarCancelToken? cancelToken,
  }) => _run(
    _FakeCall(
      isLong: false,
      strict: strict ?? false,
      sampleCount: samples.length,
      hints: hints,
      language: language,
    ),
    cancelToken,
  );

  @override
  Future<RoarLiveStepResult> runLiveStep({
    required int liveAddress,
    RoarCancelToken? cancelToken,
  }) => throw UnimplementedError('use live_dictation_test.dart for live mode');

  @override
  bool releaseLive(int liveAddress) => false;
}

void main() {
  late RoarLibrary lib;

  setUpAll(() {
    lib = RoarLibrary.open();
  });

  group('PCM16 byte stream decoder', () {
    test('handles odd byte boundaries and signed edge values', () async {
      final expected = Int16List.fromList([
        0,
        1,
        -1,
        32767,
        -32768,
        12345,
        -23456,
        255,
        -256,
      ]);
      final bytes = _int16ToLeBytes(expected);

      // Split into deliberately awkward odd-sized chunks plus 1 dangling byte.
      final chunks = <List<int>>[
        bytes.sublist(0, 1), // 1 byte
        bytes.sublist(1, 4), // 3 bytes -> completes sample 0 and 1
        const [], // empty chunk
        bytes.sublist(4, 9), // 5 bytes -> 2 samples + 1 carry
        bytes.sublist(9, 10), // 1 byte -> completes sample 4
        bytes.sublist(10, 17), // 7 bytes
        [bytes[17], 0x7f], // completes last sample + 1 trailing odd byte
      ];

      final decoded = <int>[];
      await for (final block in decodePcm16Stream(
        Stream.fromIterable(chunks),
      )) {
        decoded.addAll(block);
      }
      expect(decoded, equals(expected));
    });
  });

  group('DictationSession (fake transcriber + real chunker isolate)', () {
    test('regroups irregular block sizes and reports ~20 Hz levels', () async {
      final fake = _FakeTranscriber();
      final levels = <DictationLevel>[];
      final cbLevels = <int>[];

      final session = DictationSession.withTranscriber(
        transcriber: fake,
        library: lib,
        onLevel: (lv, ms) => cbLevels.add(ms),
      );
      final sub = session.levels.listen(levels.add);
      try {
        // Feed 1.5 seconds (24000 samples) in irregular chunks of 137 samples
        // (leaving a partial last block processed on finish).
        final tone = _tonePcm16(24000);
        for (var i = 0; i < tone.length; i += 137) {
          final end = math.min(i + 137, tone.length);
          session.feed(Int16List.sublistView(tone, i, end));
        }

        final result = await session.finish();
        expect(result.pieces, equals(1));
        expect(result.language, equals('en'));
        expect(result.audioMs, greaterThan(0));
        expect(result.timings.totalMs, closeTo(17.0, 1e-6));
        expect(result.waitAfterStopMs, greaterThanOrEqualTo(0));
        // Privacy: toString must never contain text.
        expect(result.toString(), isNot(contains('piece0')));
        expect(cbLevels.length, equals(30)); // 1500 ms / 50 ms = 30 blocks
        expect(levels.length, equals(30));
        expect(levels.last.elapsedMs, equals(1500));
        expect(levels.last.level, inInclusiveRange(0.0, 1.0));
      } finally {
        await sub.cancel();
      }
    });

    test(
      'muted mic emits RoarMutedException at once on levels and again on finish',
      () async {
        final fake = _FakeTranscriber();
        final session = DictationSession.withTranscriber(
          transcriber: fake,
          library: lib,
        );

        final streamErr = Completer<Object>();
        final sub = session.levels.listen(
          (_) {},
          onError: (Object err) {
            if (!streamErr.isCompleted) streamErr.complete(err);
          },
        );
        try {
          final zeros = _silencePcm16(800);
          // Feed 1.2 seconds of exact zeros -> muted fires at 1.0 s.
          for (var i = 0; i < 24; i++) {
            if (session.isMuted) break;
            session.feed(zeros);
          }

          final reported = await streamErr.future.timeout(
            const Duration(seconds: 5),
          );
          expect(reported, isA<RoarMutedException>());
          expect(session.isMuted, isTrue);

          // Subsequent feed also throws RoarMutedException.
          expect(() => session.feed(zeros), throwsA(isA<RoarMutedException>()));

          // finish() reports RoarMutedException again.
          await expectLater(
            session.finish(),
            throwsA(isA<RoarMutedException>()),
          );
          expect(fake.calls, isEmpty);
        } finally {
          await sub.cancel();
        }
      },
    );

    test('silent recording finishes with RoarSilentException', () async {
      final fake = _FakeTranscriber();
      final session = DictationSession.withTranscriber(
        transcriber: fake,
        library: lib,
        strict: true,
      );
      // Feed very faint non-zero noise (below voice_rms, not exact zeros so not muted).
      final quiet = Int16List.fromList(List<int>.filled(16000, 1));
      session.feed(quiet);

      await expectLater(session.finish(), throwsA(isA<RoarSilentException>()));
      expect(fake.calls, isEmpty);
    });

    test(
      'empty or whitespace final text throws RoarSilentException in single and streamed modes',
      () async {
        final emptyFake = _FakeTranscriber(
          handler: (_, _, _) async => const TranscribeResult(
            job: 0,
            route: Route.gpu,
            fellBack: false,
            fallbackReason: null,
            hardwareWaitMs: 0.0,
            firstOutputMs: 0.0,
            totalMs: 4.0,
            stopped: false,
            text: '   \n\t  ',
            language: 'en',
            routeDetail: 'ok',
            audioMs: 1000,
            melMs: 1.0,
            encodeMs: 2.0,
            decodeMs: 1.0,
          ),
        );

        // Single mode (loud speech triggers VAD, model returns whitespace).
        final singleSession = DictationSession.withTranscriber(
          transcriber: emptyFake,
          library: lib,
        );
        singleSession.feed(_tonePcm16(16000));
        await expectLater(
          singleSession.finish(),
          throwsA(isA<RoarSilentException>()),
        );
        expect(emptyFake.calls.length, equals(1));

        // Streamed mode (multiple cuts + tail, all return empty/whitespace).
        final streamedFake = _FakeTranscriber(
          handler: (_, _, _) async => const TranscribeResult(
            job: 0,
            route: Route.gpu,
            fellBack: false,
            fallbackReason: null,
            hardwareWaitMs: 0.0,
            firstOutputMs: 0.0,
            totalMs: 4.0,
            stopped: false,
            text: '',
            language: 'en',
            routeDetail: 'ok',
            audioMs: 1000,
            melMs: 1.0,
            encodeMs: 2.0,
            decodeMs: 1.0,
          ),
        );
        final streamedSession = DictationSession.withTranscriber(
          transcriber: streamedFake,
          library: lib,
          chunkerParams: const RoarChunkerParams(
            minMs: 2000,
            maxMs: 4000,
            pauseMs: 300,
            fallbackWindowMs: 1000,
            fallbackOverlapMs: 500,
            voiceRms: 0.01,
          ),
        );
        streamedSession.feed(_tonePcm16(55 * 1600));
        await expectLater(
          streamedSession.finish(),
          throwsA(isA<RoarSilentException>()),
        );
        expect(streamedFake.calls.length, greaterThanOrEqualTo(2));
      },
    );

    test(
      'catalog strict/hints flags gate hints (nano omits hints, whisperSmall passes hints)',
      () async {
        final nanoFake = _FakeTranscriber();
        final nanoSession = DictationSession.withTranscriber(
          transcriber: nanoFake,
          library: lib,
          modelId: 'nano',
          hints: 'RoarVoice, Hexagon',
        );
        nanoSession.feed(_tonePcm16(16000));
        await nanoSession.finish();
        expect(nanoFake.calls.single.hints, isNull);

        final whisperFake = _FakeTranscriber();
        final whisperSession = DictationSession.withTranscriber(
          transcriber: whisperFake,
          library: lib,
          modelId: 'whisperSmall',
          hints: 'RoarVoice, Hexagon',
        );
        whisperSession.feed(_tonePcm16(16000));
        await whisperSession.finish();
        expect(whisperFake.calls.single.hints, equals('RoarVoice, Hexagon'));

        // StoredModel strict/hints flags propagate directly.
        final storedNoHints = StoredModel(
          id: 'custom-strict',
          file: File('unused.gguf'),
          strict: true,
          hints: false,
        );
        final storedFake = _FakeTranscriber();
        final storedSession = DictationSession.withTranscriber(
          transcriber: storedFake,
          library: lib,
          storedModel: storedNoHints,
          hints: 'RoarVoice',
        );
        storedSession.feed(_tonePcm16(16000));
        await storedSession.finish();
        expect(storedFake.calls.single.hints, isNull);
      },
    );

    test(
      'streaming multi-piece carries detected language, explicit language, and merges overlaps',
      () async {
        // 1. Auto-detect: piece 0 returns 'fr', later pieces receive 'fr'.
        final autoFake = _FakeTranscriber(
          handler: (idx, call, _) async {
            final texts = [
              'the quick brown fox',
              'brown fox jumps over',
              'the lazy dog',
            ];
            return TranscribeResult(
              job: idx,
              route: Route.gpu,
              fellBack: false,
              fallbackReason: null,
              hardwareWaitMs: 0.0,
              firstOutputMs: 0.0,
              totalMs: 9.0,
              stopped: false,
              text: texts[idx % texts.length],
              language: idx == 0 ? 'fr' : null,
              routeDetail: 'ok',
              audioMs: 1000,
              melMs: 1.0,
              encodeMs: 5.0,
              decodeMs: 3.0,
            );
          },
        );

        final autoSession = DictationSession.withTranscriber(
          transcriber: autoFake,
          library: lib,
          chunkerParams: const RoarChunkerParams(
            minMs: 2000,
            maxMs: 4000,
            pauseMs: 300,
            fallbackWindowMs: 1000,
            fallbackOverlapMs: 500,
            voiceRms: 0.01,
          ),
        );
        // 5.5 s continuous speech forces an edge cut with overlap, then tail on finish.
        autoSession.feed(_tonePcm16(55 * 1600));
        final autoResult = await autoSession.finish();

        expect(autoFake.calls.length, greaterThanOrEqualTo(2));
        expect(autoFake.calls[0].language, isNull);
        expect(autoFake.calls[1].language, equals('fr'));
        expect(autoResult.language, equals('fr'));
        expect(autoResult.pieces, equals(autoFake.calls.length));
        expect(
          autoResult.timings.totalMs,
          closeTo(9.0 * autoResult.pieces, 1e-6),
        );
        // Overlap merge deduplicated "brown fox".
        expect(autoResult.text, equals('the quick brown fox jumps over'));

        // 2. Explicit language: passed to ALL pieces and reported even though C returns null.
        final explicitFake = _FakeTranscriber();
        final explicitSession = DictationSession.withTranscriber(
          transcriber: explicitFake,
          library: lib,
          language: 'es',
          chunkerParams: const RoarChunkerParams(
            minMs: 2000,
            maxMs: 4000,
            pauseMs: 300,
            fallbackWindowMs: 1000,
            fallbackOverlapMs: 500,
            voiceRms: 0.01,
          ),
        );
        explicitSession.feed(_tonePcm16(55 * 1600));
        final explicitResult = await explicitSession.finish();
        expect(explicitFake.calls.length, greaterThanOrEqualTo(2));
        for (final c in explicitFake.calls) {
          expect(c.language, equals('es'));
        }
        expect(explicitResult.language, equals('es'));
      },
    );

    test(
      'failed piece stops later pieces and surfaces error on levels and finish',
      () async {
        final fake = _FakeTranscriber(
          handler: (idx, call, _) async {
            if (idx == 0) {
              throw RoarException(ErrorKind.internal, 'boom on piece 0');
            }
            return const TranscribeResult(
              job: 0,
              route: Route.gpu,
              fellBack: false,
              fallbackReason: null,
              hardwareWaitMs: 0.0,
              firstOutputMs: 0.0,
              totalMs: 3.0,
              stopped: false,
              text: 'should never run',
              language: 'en',
              routeDetail: 'ok',
              audioMs: 1000,
              melMs: 1.0,
              encodeMs: 1.0,
              decodeMs: 1.0,
            );
          },
        );

        final session = DictationSession.withTranscriber(
          transcriber: fake,
          library: lib,
          chunkerParams: const RoarChunkerParams(
            minMs: 2000,
            maxMs: 4000,
            pauseMs: 300,
            fallbackWindowMs: 1000,
            fallbackOverlapMs: 500,
            voiceRms: 0.01,
          ),
        );

        final streamErr = Completer<Object>();
        final sub = session.levels.listen(
          (_) {},
          onError: (Object err) {
            if (!streamErr.isCompleted) streamErr.complete(err);
          },
        );
        try {
          // Feed 9 seconds -> emits 2 pieces before finish + tail.
          session.feed(_tonePcm16(90 * 1600));
          await expectLater(
            session.finish(),
            throwsA(
              isA<RoarException>().having(
                (e) => e.detail,
                'detail',
                contains('boom on piece 0'),
              ),
            ),
          );
          final err = await streamErr.future.timeout(
            const Duration(seconds: 5),
          );
          expect(err, isA<RoarException>());
          // Piece 1 and tail must never have been submitted to the transcriber!
          expect(fake.calls.length, equals(1));
        } finally {
          await sub.cancel();
        }
      },
    );

    test(
      'finish twice throws StateError; feed/finish after cancel throws cancelled',
      () async {
        final fake = _FakeTranscriber();
        final s1 = DictationSession.withTranscriber(
          transcriber: fake,
          library: lib,
        );
        s1.feed(_tonePcm16(16000));
        final f1 = s1.finish();
        await expectLater(s1.finish(), throwsStateError);
        await f1;
        expect(() => s1.feed(_tonePcm16(800)), throwsStateError);

        final s2 = DictationSession.withTranscriber(
          transcriber: fake,
          library: lib,
        );
        s2.cancel();
        s2.cancel(); // double cancel is safe
        expect(
          () => s2.feed(_tonePcm16(800)),
          throwsA(isA<RoarCancelledException>()),
        );
        await expectLater(s2.finish(), throwsA(isA<RoarCancelledException>()));
      },
    );

    test(
      'throwing onLevel callback does not break session; onLevel calling cancel does not deadlock',
      () async {
        // 1. Throwing callback.
        final fake1 = _FakeTranscriber();
        final s1 = DictationSession.withTranscriber(
          transcriber: fake1,
          library: lib,
          onLevel: (_, _) => throw StateError('user callback bug'),
        );
        s1.feed(_tonePcm16(16000));
        final res = await s1.finish();
        expect(res.pieces, equals(1));

        // 2. Callback calls cancel() on 3rd level update.
        final fake2 = _FakeTranscriber();
        var seen = 0;
        late DictationSession s2;
        s2 = DictationSession.withTranscriber(
          transcriber: fake2,
          library: lib,
          onLevel: (_, _) {
            seen++;
            if (seen == 3) {
              s2.cancel();
            }
          },
        );
        s2.feed(_tonePcm16(16000));
        await expectLater(s2.finish(), throwsA(isA<RoarCancelledException>()));
        expect(s2.isCancelled, isTrue);
      },
    );

    test(
      'feedStream handles odd PCM16 byte chunks and stops on cancel',
      () async {
        final fake = _FakeTranscriber();
        final session = DictationSession.withTranscriber(
          transcriber: fake,
          library: lib,
        );
        final raw = _int16ToLeBytes(_tonePcm16(16000));
        // Emit in odd 333-byte chunks.
        final chunks = <List<int>>[];
        for (var i = 0; i < raw.length; i += 333) {
          chunks.add(raw.sublist(i, math.min(i + 333, raw.length)));
        }
        await session.feedStream(Stream.fromIterable(chunks));
        final result = await session.finish();
        expect(result.pieces, equals(1));
        expect(result.audioMs, greaterThan(0));

        // Cancelling mid-stream cancels the source subscription cleanly.
        var subscriptionCancelled = false;
        final controller = StreamController<List<int>>(
          onCancel: () => subscriptionCancelled = true,
        );
        final s2 = DictationSession.withTranscriber(
          transcriber: fake,
          library: lib,
        );
        final pump = s2.feedStream(controller.stream);
        controller.add(raw.sublist(0, 1600));
        await Future<void>.delayed(const Duration(milliseconds: 20));
        s2.cancel();
        await pump.timeout(const Duration(seconds: 5));
        expect(subscriptionCancelled, isTrue);
        await controller.close();
      },
    );

    test('single finish over 30 s transcribes in one call', () async {
      final fake = _FakeTranscriber();
      final session = DictationSession.withTranscriber(
        transcriber: fake,
        library: lib,
        chunkerParams: const RoarChunkerParams(
          minMs: 40000,
          maxMs: 40000,
          pauseMs: 350,
          fallbackWindowMs: 5000,
          fallbackOverlapMs: 1000,
          voiceRms: 0.01,
        ),
      );
      // 32 seconds of continuous tone -> single finish with > 30 s audio.
      session.feed(_tonePcm16(32 * roarSampleRate));
      final res = await session.finish();
      expect(res.pieces, equals(1));
      expect(fake.calls.single.sampleCount, greaterThan(roarMaxPieceSamples));
    });

    test('CPU route defaults minMs to 30000 vs non-CPU 12000', () async {
      // 16 s speech + 1 s silence + 2 s speech:
      // - With non-CPU (minMs=12000): cuts at pause -> 2 pieces.
      // - With CPU (minMs=30000): no cut before finish -> 1 piece.
      final audio = Int16List(19 * roarSampleRate);
      audio.setRange(0, 16 * roarSampleRate, _tonePcm16(16 * roarSampleRate));
      audio.setRange(
        17 * roarSampleRate,
        19 * roarSampleRate,
        _tonePcm16(2 * roarSampleRate),
      );

      final gpuFake = _FakeTranscriber(route: Route.gpu);
      final gpuSession = DictationSession.withTranscriber(
        transcriber: gpuFake,
        library: lib,
      );
      gpuSession.feed(audio);
      final gpuRes = await gpuSession.finish();
      expect(gpuRes.pieces, equals(2));

      final cpuFake = _FakeTranscriber(route: Route.cpu);
      final cpuSession = DictationSession.withTranscriber(
        transcriber: cpuFake,
        library: lib,
      );
      cpuSession.feed(audio);
      final cpuRes = await cpuSession.finish();
      expect(cpuRes.pieces, equals(1));
    });

    test(
      'concurrency stress: 25 rounds of streaming, cancel during finish, and recovery',
      timeout: const Timeout(Duration(minutes: 2)),
      () async {
        final tone5s = _tonePcm16(5 * roarSampleRate);
        for (var round = 0; round < 25; round++) {
          final fake = _FakeTranscriber(
            delay: const Duration(milliseconds: 15),
          );
          final session = DictationSession.withTranscriber(
            transcriber: fake,
            library: lib,
            chunkerParams: const RoarChunkerParams(
              minMs: 1500,
              maxMs: 3000,
              pauseMs: 250,
              fallbackWindowMs: 500,
              fallbackOverlapMs: 300,
              voiceRms: 0.01,
            ),
            onLevel: round.isEven ? (_, _) {} : (_, _) => throw Exception('ok'),
          );

          final sub = session.levels.listen((_) {}, onError: (_) {});
          try {
            for (var off = 0; off < tone5s.length; off += 1600) {
              session.feed(Int16List.sublistView(tone5s, off, off + 1600));
            }
            if (round % 3 == 0) {
              // Cancel during finish.
              final fin = session.finish();
              Timer(const Duration(milliseconds: 5), session.cancel);
              await expectLater(fin, throwsA(isA<RoarCancelledException>()));
            } else if (round % 3 == 1) {
              // Cancel immediately before finish.
              session.cancel();
              await expectLater(
                session.finish(),
                throwsA(isA<RoarCancelledException>()),
              );
            } else {
              // Normal completion.
              final res = await session.finish();
              expect(res.pieces, greaterThanOrEqualTo(2));
              expect(res.language, equals('en'));
            }
          } finally {
            await sub.cancel();
          }
        }
      },
    );
  });

  final modelPath = Platform.environment['ROAR_TEST_MODEL'];
  final wavPath = Platform.environment['ROAR_TEST_WAV'];
  final skipReason =
      (modelPath == null ||
          modelPath.isEmpty ||
          wavPath == null ||
          wavPath.isEmpty)
      ? 'ROAR_TEST_MODEL and ROAR_TEST_WAV must be set to run real model tests'
      : null;

  group(
    'Real model: transcribeFile, DictationSession, and clean process exit',
    skip: skipReason,
    () {
      late Float32List jfkFloat;
      late Int16List jfkPcm16;
      late RoarEngine engine;
      late Directory tempDir;

      setUpAll(() async {
        tempDir = await Directory.systemTemp.createTemp('roar_dictation_test_');
        jfkFloat = lib.readWav(await File(wavPath!).readAsBytes());
        jfkPcm16 = _floatToPcm16(jfkFloat);
        engine = await RoarEngine.load(
          RoarOptions(
            modelPath: modelPath!,
            route: Route.auto,
            threads: 4,
          ),
          library: lib,
        );
      });

      tearDownAll(() async {
        await engine.dispose();
        if (await tempDir.exists()) {
          await tempDir.delete(recursive: true);
        }
      });

      test(
        'transcribeFile works for <= 30 s and > 30 s WAVs (engine method and top-level helper)',
        timeout: const Timeout(Duration(minutes: 3)),
        () async {
          // Short WAV via engine.transcribeFile.
          final shortRes = await engine.transcribeFile(
            wavPath!,
            modelId: 'whisperSmall',
          );
          expect(shortRes.text.trim().isNotEmpty, isTrue);
          expect(shortRes.language, equals('en'));
          expect(shortRes.timings.totalMs, greaterThan(0));

          // Long WAV (> 30 s: 3x jfk + 1 s silences) via engine.transcribeFile.
          final gap = Float32List(roarSampleRate);
          final longFloat = Float32List(jfkFloat.length * 3 + gap.length * 2);
          var pos = 0;
          for (var i = 0; i < 3; i++) {
            longFloat.setRange(pos, pos + jfkFloat.length, jfkFloat);
            pos += jfkFloat.length;
            if (i < 2) {
              pos += gap.length;
            }
          }
          expect(longFloat.length, greaterThan(roarMaxPieceSamples));
          final longWavFile = File('${tempDir.path}/long.wav');
          await longWavFile.writeAsBytes(lib.writeWavPcm16(longFloat));

          final longRes = await engine.transcribeFile(
            longWavFile.path,
            modelId: 'whisperSmall',
          );
          expect(longRes.text.trim().isNotEmpty, isTrue);
          expect(longRes.timings.totalMs, greaterThan(0));

          // One-call top-level transcribeFile loads and disposes cleanly.
          final oneShot = await transcribeFile(
            wavPath,
            modelPath: modelPath!,
            modelId: 'whisperSmall',
            library: lib,
            threads: 4,
          );
          expect(oneShot.text.trim().isNotEmpty, isTrue);
          expect(oneShot.timings.totalMs, greaterThan(0));
        },
      );

      test(
        'streaming DictationSession looped > 30 s with silences matches full transcribe without blocking UI isolate',
        timeout: const Timeout(Duration(minutes: 3)),
        () async {
          // Build 3x jfk with 1.0 s silence gaps (~35 s total).
          final gapSamples = roarSampleRate;
          final totalSamples = jfkPcm16.length * 3 + gapSamples * 2;
          final fullPcm16 = Int16List(totalSamples);
          final fullFloat = Float32List(totalSamples);
          var pos = 0;
          for (var i = 0; i < 3; i++) {
            fullPcm16.setRange(pos, pos + jfkPcm16.length, jfkPcm16);
            fullFloat.setRange(pos, pos + jfkFloat.length, jfkFloat);
            pos += jfkPcm16.length;
            if (i < 2) {
              pos += gapSamples;
            }
          }
          expect(totalSamples, greaterThan(roarMaxPieceSamples));

          // Feed faster than real time in realistic irregular mic byte chunks (100 ms +/- odd bytes)
          // with minMs: 12000 so multiple streaming pieces are cut while feeding.
          final session = DictationSession(
            engine: engine,
            modelId: 'whisperSmall',
            minMs: 12000,
          );

          final levelEvents = <DictationLevel>[];
          final sub = session.levels.listen(levelEvents.add);
          var maxTickGapMs = 0;
          var lastTickMs = DateTime.now().millisecondsSinceEpoch;
          final timer = Timer.periodic(const Duration(milliseconds: 20), (_) {
            final now = DateTime.now().millisecondsSinceEpoch;
            final gap = now - lastTickMs;
            if (gap > maxTickGapMs) maxTickGapMs = gap;
            lastTickMs = now;
          });

          final DictationResult streamed;
          try {
            final rawBytes = _int16ToLeBytes(fullPcm16);
            // 1601 bytes per chunk (~50 ms + odd byte boundary!).
            const chunkSize = 1601;
            for (var i = 0; i < rawBytes.length; i += chunkSize) {
              final end = math.min(i + chunkSize, rawBytes.length);
              session.feedBytes(Uint8List.sublistView(rawBytes, i, end));
              if ((i ~/ chunkSize) % 20 == 0) {
                // Yield briefly so levels and background cuts interleave.
                await Future<void>.delayed(Duration.zero);
              }
            }
            streamed = await session.finish();
          } finally {
            timer.cancel();
            await sub.cancel();
          }

          // Compare against full transcribe WITHOUT printing either transcript.
          final offline = await engine.transcribe(fullFloat);
          final streamedWords = streamed.text
              .trim()
              .split(RegExp(r'\s+'))
              .where((w) => w.isNotEmpty)
              .length;
          final offlineWords = offline.text
              .trim()
              .split(RegExp(r'\s+'))
              .where((w) => w.isNotEmpty)
              .length;

          expect(streamed.pieces, greaterThanOrEqualTo(2));
          expect(streamed.language, equals('en'));
          expect(streamed.audioMs, greaterThan(30000));
          expect(streamed.timings.totalMs, greaterThan(0));
          expect(streamed.waitAfterStopMs, greaterThanOrEqualTo(0));
          expect(streamed.toString(), isNot(contains(streamed.text.trim())));
          expect(levelEvents.length, greaterThan(500));
          expect(streamedWords, greaterThan(20));
          expect(offlineWords, greaterThan(20));
          // Both paths should produce comparable word counts (within 40%).
          expect(
            (streamedWords - offlineWords).abs(),
            lessThan(offlineWords * 0.4 + 10),
          );
          // Calling isolate stayed responsive (no major stall).
          expect(maxTickGapMs, lessThan(250));
        },
      );

      test(
        '3 rounds of real-model DictationSession cancel and immediate recovery on same engine',
        timeout: const Timeout(Duration(minutes: 3)),
        () async {
          for (var round = 0; round < 3; round++) {
            final session = DictationSession(
              engine: engine,
              modelId: 'whisperSmall',
              minMs: 12000,
            );
            // Feed ~24 s of speech so piece 0 starts transcribing.
            session.feed(jfkPcm16);
            session.feed(jfkPcm16);
            session.feed(_silencePcm16(roarSampleRate));
            session.feed(jfkPcm16);

            final fin = session.finish();
            Timer(const Duration(milliseconds: 120), session.cancel);
            await expectLater(fin, throwsA(isA<RoarCancelledException>()));
          }

          // Engine MUST still work cleanly right after repeated cancels.
          final recovery = DictationSession(
            engine: engine,
            modelId: 'whisperSmall',
          );
          recovery.feed(jfkPcm16);
          final res = await recovery.finish();
          expect(res.text.trim().isNotEmpty, isTrue);
          expect(res.language, equals('en'));
        },
      );

      test(
        'StoredModel works end-to-end with RoarEngine.openModel, transcribeFile, and DictationSession',
        timeout: const Timeout(Duration(minutes: 2)),
        () async {
          final store = ModelStore(directory: tempDir, library: lib);
          store.register(
            RoarCustomModel(
              id: 'test-local-whisper',
              path: modelPath!,
              strict: false,
              hints: true,
            ),
          );
          final stored = await store.ensureModel('test-local-whisper');
          expect(stored.id, equals('test-local-whisper'));
          expect(stored.strict, isFalse);
          expect(stored.hints, isTrue);

          final oneShot = await transcribeFile(
            wavPath!,
            storedModel: stored,
            library: lib,
            threads: 4,
          );
          expect(oneShot.text.trim().isNotEmpty, isTrue);

          final opened = await RoarEngine.openModel(
            stored,
            library: lib,
            threads: 4,
          );
          try {
            expect(opened.storedModel, equals(stored));
            final viaEngine = await opened.transcribeFile(wavPath);
            expect(viaEngine.text.trim().isNotEmpty, isTrue);

            final session = DictationSession(engine: opened);
            session.feed(jfkPcm16);
            final dictated = await session.finish();
            expect(dictated.text.trim().isNotEmpty, isTrue);
            expect(dictated.language, equals('en'));
          } finally {
            await opened.dispose();
          }
        },
      );

      test(
        'process exits on its own with code 0 after DictationSession, ModelStore.verify, and engine.dispose',
        timeout: const Timeout(Duration(minutes: 2)),
        () async {
          final proc = await Process.run(
            Platform.resolvedExecutable,
            ['run', 'test/exit_check_helper.dart'],
            environment: Platform.environment,
          ).timeout(const Duration(seconds: 90));
          expect(
            proc.exitCode,
            equals(0),
            reason: 'helper stderr: ${proc.stderr}',
          );
        },
      );
    },
  );
}
