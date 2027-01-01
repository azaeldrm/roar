import 'dart:async';
import 'dart:io';
import 'dart:typed_data';

import 'package:roar_dart/roar_dart.dart';
import 'package:test/test.dart';

Float32List _repeatAudio(Float32List clip, int times) {
  final out = Float32List(clip.length * times);
  for (var i = 0; i < times; i++) {
    out.setRange(i * clip.length, (i + 1) * clip.length, clip);
  }
  return out;
}

void main() {
  late RoarLibrary lib;

  setUpAll(() {
    lib = RoarLibrary.open();
  });

  group('RoarEngine error handling (no model required)', () {
    test(
      'loading a missing model file fails with ErrorKind.modelInvalid and detail',
      () async {
        await expectLater(
          RoarEngine.load(
            const RoarOptions(
              modelPath: 'definitely-missing-roar-model.gguf',
              threads: 4,
            ),
            library: lib,
          ),
          throwsA(
            isA<RoarException>()
                .having((e) => e.kind, 'kind', ErrorKind.modelInvalid)
                .having((e) => e.detail, 'detail', isNotEmpty),
          ),
        );
      },
    );

    test(
      'invalid skipRoutes combinations fail with ErrorKind.invalidUse before spawning',
      () async {
        await expectLater(
          RoarEngine.load(
            const RoarOptions(
              modelPath: 'model.gguf',
              skipRoutes: {Route.auto},
            ),
            library: lib,
          ),
          throwsA(
            isA<RoarException>().having(
              (e) => e.kind,
              'kind',
              ErrorKind.invalidUse,
            ),
          ),
        );
        await expectLater(
          RoarEngine.load(
            const RoarOptions(
              modelPath: 'model.gguf',
              skipRoutes: {Route.npu, Route.gpu, Route.cpu},
            ),
            library: lib,
          ),
          throwsA(
            isA<RoarException>().having(
              (e) => e.kind,
              'kind',
              ErrorKind.invalidUse,
            ),
          ),
        );
      },
    );

    test(
      'interior NUL in RoarOptions is rejected before spawning',
      () async {
        await expectLater(
          RoarEngine.load(
            const RoarOptions(modelPath: 'bad\u0000model.gguf'),
            library: lib,
          ),
          throwsA(
            isA<RoarException>().having(
              (e) => e.kind,
              'status',
              ErrorKind.invalidUse,
            ),
          ),
        );
        await expectLater(
          RoarEngine.load(
            const RoarOptions(
              modelPath: 'model.gguf',
              dspLibDir: 'dsp\u0000dir',
            ),
            library: lib,
          ),
          throwsA(
            isA<RoarException>().having(
              (e) => e.kind,
              'status',
              ErrorKind.invalidUse,
            ),
          ),
        );
        await expectLater(
          RoarEngine.load(
            const RoarOptions(
              modelPath: 'model.gguf',
              pipelineCacheDir: 'cache\u0000dir',
            ),
            library: lib,
          ),
          throwsA(
            isA<RoarException>().having(
              (e) => e.kind,
              'status',
              ErrorKind.invalidUse,
            ),
          ),
        );
      },
    );

    test('TranscribeResult.toString() hides the transcribed text', () {
      const sentinel = 'classified-test-phrase-never-logged';
      const t = TranscribeResult(
        job: 1,
        route: Route.cpu,
        fellBack: false,
        fallbackReason: null,
        hardwareWaitMs: 0.0,
        firstOutputMs: 0.0,
        totalMs: 6.0,
        stopped: false,
        text: sentinel,
        language: 'en',
        routeDetail: 'ok',
        audioMs: 1000,
        melMs: 1.0,
        encodeMs: 2.0,
        decodeMs: 3.0,
      );
      expect(t.toString(), isNot(contains(sentinel)));
    });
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
    'RoarEngine real model',
    skip: skipReason,
    timeout: const Timeout(Duration(minutes: 3)),
    () {
      late Float32List sampleAudio;
      late RoarEngine engine;
      late Duration singleRunDuration;

      setUpAll(() async {
        final wavBytes = await File(wavPath!).readAsBytes();
        sampleAudio = lib.readWav(wavBytes);
        engine = await RoarEngine.load(
          RoarOptions(
            modelPath: modelPath!,
            route: Route.cpu,
            threads: 4,
          ),
          library: lib,
        );
      });

      tearDownAll(() async {
        await engine.dispose();
      });

      test(
        'route is CPU and interior NUL in run params is rejected',
        () async {
          expect(engine.route, equals(Route.cpu));

          await expectLater(
            engine.transcribe(sampleAudio, hints: 'bad\u0000hint'),
            throwsA(
              isA<RoarException>().having(
                (e) => e.kind,
                'status',
                ErrorKind.invalidUse,
              ),
            ),
          );
          await expectLater(
            engine.transcribe(sampleAudio, language: 'e\u0000n'),
            throwsA(
              isA<RoarException>().having(
                (e) => e.kind,
                'status',
                ErrorKind.invalidUse,
              ),
            ),
          );
        },
      );

      test(
        'transcribe succeeds with timings > 0 while calling isolate timer keeps firing',
        () async {
          var timerTicks = 0;
          final timer = Timer.periodic(const Duration(milliseconds: 10), (_) {
            timerTicks++;
          });
          final sw = Stopwatch()..start();
          final TranscribeResult transcript;
          try {
            transcript = await engine.transcribe(sampleAudio);
          } finally {
            sw.stop();
            timer.cancel();
          }
          singleRunDuration = sw.elapsed;

          // Never print transcript.text; assert only non-emptiness and privacy.
          final trimmed = transcript.text.trim();
          expect(trimmed.isNotEmpty, isTrue);
          expect(transcript.toString().contains(trimmed), isFalse);
          expect(transcript.timings.totalMs, greaterThan(0));
          expect(transcript.timings.encodeMs, greaterThan(0));
          expect(transcript.timings.decodeMs, greaterThan(0));
          expect(transcript.language, equals('en'));
          expect(
            timerTicks,
            greaterThanOrEqualTo(3),
            reason:
                'periodic timer must keep firing on the calling isolate during FFI',
          );

          // Explicit language is returned when the model uses it.
          final forced = await engine.transcribe(sampleAudio, language: 'en');
          expect(forced.text.trim().isNotEmpty, isTrue);
          expect(forced.language, equals('en'));
        },
      );

      test(
        'transcribe handles > 30 s audio with timings > 0 and returns explicit language',
        timeout: const Timeout(Duration(minutes: 3)),
        () async {
          // Loop sample audio past 30 s so transcribe exercises splitting + merging.
          final repeats = (35 * roarSampleRate ~/ sampleAudio.length) + 1;
          final longAudio = _repeatAudio(sampleAudio, repeats);
          expect(longAudio.length, greaterThan(roarMaxPieceSamples));

          final transcript = await engine.transcribe(longAudio);
          expect(transcript.text.trim().isNotEmpty, isTrue);
          expect(transcript.language, equals('en'));
          expect(transcript.timings.totalMs, greaterThan(0));

          final forcedLong = await engine.transcribe(
            sampleAudio,
            language: 'en',
          );
          expect(forcedLong.text.trim().isNotEmpty, isTrue);
          expect(forcedLong.language, equals('en'));
        },
      );

      test(
        'cancel before start throws RoarCancelledException immediately',
        () async {
          final token = RoarCancelToken()..cancel();
          await expectLater(
            engine.transcribe(sampleAudio, cancelToken: token),
            throwsA(isA<RoarCancelledException>()),
          );
        },
      );

      test(
        'cancel during a run stops early and engine remains usable afterward',
        () async {
          // Loop audio so a full run would take multiple clips.
          const repeats = 6;
          final longAudio = _repeatAudio(sampleAudio, repeats);
          final token = RoarCancelToken();

          final sw = Stopwatch()..start();
          final future = engine.transcribe(longAudio, cancelToken: token);
          Timer(const Duration(milliseconds: 150), token.cancel);

          await expectLater(future, throwsA(isA<RoarCancelledException>()));
          sw.stop();

          // Expected full run for 6x clips is roughly >= 2x singleRunDuration (at least 2 full 30 s pieces).
          final fullEstimateMs = (singleRunDuration.inMilliseconds * 2).clamp(
            1500,
            60000,
          );
          expect(
            sw.elapsedMilliseconds,
            lessThan(fullEstimateMs),
            reason:
                'cancelled run should return well before a full multi-piece run',
          );

          // Engine must still be usable after a cancel.
          final after = await engine.transcribe(sampleAudio);
          expect(after.text.trim().isNotEmpty, isTrue);
        },
      );

      test(
        'queued jobs run in FIFO order and cancelling a queued job never enters C',
        () async {
          final events = <String>[];
          final queuedToken = RoarCancelToken();

          final job1 = engine.transcribe(sampleAudio).then((t) {
            expect(t.text.trim().isNotEmpty, isTrue);
            events.add('job1_done');
          });
          final job2 = engine
              .transcribe(sampleAudio, cancelToken: queuedToken)
              .then<void>(
                (_) => fail('job2 should have been cancelled while queued'),
                onError: (Object err) {
                  expect(err, isA<RoarCancelledException>());
                  events.add('job2_cancelled');
                },
              );
          final job3 = engine.transcribe(sampleAudio).then((t) {
            expect(t.text.trim().isNotEmpty, isTrue);
            events.add('job3_done');
          });

          // Cancel job2 while job1 is still running in C.
          queuedToken.cancel();

          await Future.wait([job1, job2, job3]);
          expect(events, equals(['job2_cancelled', 'job1_done', 'job3_done']));
        },
      );

      test(
        'queued job snapshots audio at enqueue so caller buffer reuse does not corrupt it',
        () async {
          final mutableBuf = Float32List.fromList(sampleAudio);

          // Job 1 occupies the worker; job 2 waits in the queue.
          final job1Future = engine.transcribe(sampleAudio);
          final job2Future = engine.transcribe(mutableBuf);

          // Immediately wipe the caller's buffer while job 2 is still queued.
          mutableBuf.fillRange(0, mutableBuf.length, 0.0);

          final results = await Future.wait([job1Future, job2Future]);
          final t1 = results[0].text.trim();
          final t2 = results[1].text.trim();
          // Compare without printing either transcript.
          expect(t1.isNotEmpty, isTrue);
          expect(t2.isNotEmpty, isTrue);
          expect(t2 == t1, isTrue);
        },
      );

      test(
        'dispose during a run cancels it, waits, frees, and rejects further calls',
        () async {
          final tempEngine = await RoarEngine.load(
            RoarOptions(
              modelPath: modelPath!,
              route: Route.cpu,
              threads: 4,
            ),
            library: lib,
          );

          final longAudio = _repeatAudio(sampleAudio, 6);
          final runFuture = tempEngine.transcribe(longAudio);
          final queuedFuture = tempEngine.transcribe(sampleAudio);

          await Future<void>.delayed(const Duration(milliseconds: 100));
          final disposeFuture = tempEngine.dispose();

          // Queued job must be cancelled cleanly.
          await expectLater(
            queuedFuture,
            throwsA(isA<RoarCancelledException>()),
          );

          // Active job must be cancelled (or complete cleanly) before dispose completes.
          await expectLater(runFuture, throwsA(isA<RoarCancelledException>()));
          await disposeFuture;

          // Double dispose is safe.
          await tempEngine.dispose();
          expect(tempEngine.isDisposed, isTrue);

          // Use after dispose is a StateError, not a crash.
          await expectLater(
            tempEngine.transcribe(sampleAudio),
            throwsStateError,
          );
        },
      );

      test(
        'pending futures complete with StateError when worker dies unexpectedly',
        () async {
          final doomedEngine = await RoarEngine.load(
            RoarOptions(
              modelPath: modelPath!,
              route: Route.cpu,
              threads: 4,
            ),
            library: lib,
          );

          final activeFuture = doomedEngine.transcribe(sampleAudio);
          final queuedFuture = doomedEngine.transcribe(sampleAudio);

          await Future<void>.delayed(const Duration(milliseconds: 50));
          doomedEngine.killWorkerForTesting();

          await expectLater(activeFuture, throwsStateError);
          await expectLater(queuedFuture, throwsStateError);
          await doomedEngine.dispose();
        },
      );
    },
  );
}
