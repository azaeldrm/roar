import 'dart:async';
import 'dart:ffi';
import 'dart:io';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:roar_dart/roar_bindings.dart';
import 'package:roar_dart/roar_dart.dart';
import 'package:roar_dart/src/dictation.dart' show DictationTranscriber;
import 'package:roar_dart/src/engine.dart' show RoarLiveStepResult;
import 'package:roar_dart/src/utf8_utils.dart';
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

Int16List _quietPcm16(int samples) {
  final out = Int16List(samples);
  for (var i = 0; i < samples; i++) {
    out[i] = i.isOdd ? 3 : -3;
  }
  return out;
}

Int16List _zeroPcm16(int samples) => Int16List(samples);

final class _ScriptedLiveTranscriber implements DictationTranscriber {
  _ScriptedLiveTranscriber(
    this.library, {
    required this.onJob,
    this.deferRelease = false,
  });

  final RoarLibrary library;
  final Future<({String? text, String? language, RoarStatus status})> Function(
    int callIndex,
    bool finalPhrase,
    String? hints,
    String? language,
    int sampleCount,
    RoarCancelToken? cancelToken,
  )
  onJob;

  @override
  final RoarBackend backend = RoarBackend.vulkan;
  final bool deferRelease;

  int callIndex = 0;
  int releaseCount = 0;
  int? lastReleasedAddress;
  final List<int> freedAddresses = [];

  @override
  Future<Transcript> transcribe(
    Float32List samples, {
    String? hints,
    String? language,
    RoarCancelToken? cancelToken,
  }) => throw UnimplementedError();

  @override
  Future<Transcript> transcribeLong(
    Float32List samples, {
    bool strict = false,
    String? hints,
    String? language,
    RoarCancelToken? cancelToken,
  }) => throw UnimplementedError();

  @override
  Future<RoarLiveStepResult> runLiveStep({
    required int liveAddress,
    RoarCancelToken? cancelToken,
  }) async {
    final bindings = library.bindings;
    final live = Pointer<RoarLiveOpaque>.fromAddress(liveAddress);
    final jobPtr = calloc<RoarLiveJobNative>();
    final updatePtr = calloc<RoarLiveUpdateNative>();
    Pointer<Float> audioPtr = nullptr;
    Pointer<Utf8> textPtr = nullptr;
    Pointer<Utf8> langPtr = nullptr;
    try {
      bindings.liveJobInit(jobPtr);
      var ran = false;
      var isFinal = false;
      var status = RoarStatus.ok;
      if (bindings.liveNext(live, jobPtr) != 0) {
        ran = true;
        final jobRef = jobPtr.ref;
        isFinal = jobRef.finalPhrase != 0;
        final sampleCount = jobRef.samples;
        if (sampleCount > 0) {
          audioPtr = malloc.allocate<Float>(sampleCount * sizeOf<Float>());
          final audioStatus = bindings.liveAudio(live, audioPtr, sampleCount);
          if (audioStatus != RoarStatus.ok.code) {
            status = RoarStatus.fromCode(audioStatus);
          }
        }
        final hints = fromNullableNativeUtf8(
          jobRef.hints,
          allowMalformed: true,
        );
        final lang = fromNullableNativeUtf8(
          jobRef.language,
          allowMalformed: true,
        );
        if (status == RoarStatus.ok) {
          final outcome = await onJob(
            callIndex++,
            isFinal,
            hints,
            lang,
            sampleCount,
            cancelToken,
          );
          if (outcome.status == RoarStatus.cancelled) {
            throw const RoarCancelledException('scripted cancel');
          }
          if (outcome.text != null) {
            textPtr = outcome.text!.toNativeUtf8();
          }
          if (outcome.language != null) {
            langPtr = outcome.language!.toNativeUtf8();
          }
          final accepted = bindings.liveAccept(
            live,
            textPtr,
            langPtr,
            50.0,
            backend.code,
          );
          status = (outcome.status != RoarStatus.ok && isFinal)
              ? outcome.status
              : RoarStatus.fromCode(accepted);
        }
      }
      bindings.liveUpdateInit(updatePtr);
      bindings.liveText(live, updatePtr);
      final u = updatePtr.ref;
      final committed =
          fromNullableNativeUtf8(u.committed, allowMalformed: true) ?? '';
      final partial =
          fromNullableNativeUtf8(u.partial, allowMalformed: true) ?? '';
      final language = fromNullableNativeUtf8(u.language, allowMalformed: true);
      if (status != RoarStatus.ok) {
        throw RoarException(status, 'scripted failure');
      }
      return RoarLiveStepResult(
        status: status,
        detail: 'ok',
        committed: committed,
        partial: partial,
        language: language,
        changed: u.changed != 0,
        ran: ran,
        done: u.done != 0,
        finalPhrase: isFinal,
        timings: RoarTimings(
          melMs: ran ? 2.0 : 0.0,
          encodeMs: ran ? 30.0 : 0.0,
          decodeMs: ran ? 18.0 : 0.0,
          totalMs: ran ? 50.0 : 0.0,
        ),
      );
    } finally {
      if (textPtr != nullptr) malloc.free(textPtr);
      if (langPtr != nullptr) malloc.free(langPtr);
      if (audioPtr != nullptr) malloc.free(audioPtr);
      calloc.free(updatePtr);
      calloc.free(jobPtr);
    }
  }

  @override
  bool releaseLive(int liveAddress) {
    releaseCount++;
    lastReleasedAddress = liveAddress;
    if (!deferRelease) {
      return false;
    }
    return true;
  }

  void completeDeferredRelease() {
    final addr = lastReleasedAddress;
    if (addr != null) {
      library.bindings.liveFree(Pointer<RoarLiveOpaque>.fromAddress(addr));
      freedAddresses.add(addr);
      lastReleasedAddress = null;
    }
  }
}

void main() {
  late RoarLibrary lib;

  setUpAll(() {
    lib = RoarLibrary.open();
  });

  group('DictationTranscript value type', () {
    test('joins committed and partial as-is and hides text in toString', () {
      const t = DictationTranscript(
        committed: 'Hello world',
        partial: ' from Roar',
      );
      expect(t.text, equals('Hello world from Roar'));
      expect(t.toString(), isNot(contains('Hello')));
      expect(t.toString(), isNot(contains('Roar')));
      expect(
        t,
        equals(
          const DictationTranscript(
            committed: 'Hello world',
            partial: ' from Roar',
          ),
        ),
      );
    });
  });

  group('DictationSession live mode (real roar_live + scripted engine)', () {
    test('live: false leaves transcripts stream empty', () async {
      final session = DictationSession.withTranscriber(
        transcriber: _ScriptedLiveTranscriber(
          lib,
          onJob: (_, _, _, _, _, _) async =>
              (text: 'unused', language: 'en', status: RoarStatus.ok),
        ),
        library: lib,
        live: false,
      );
      expect(await session.transcripts.isEmpty, isTrue);
      session.cancel();
    });

    test(
      'emits progressive guesses, monotonic committed, and final result',
      () async {
        final events = <DictationTranscript>[];
        final cbEvents = <DictationTranscript>[];
        final levels = <DictationLevel>[];

        final responses = <String>[
          'Hello.',
          'Hello there.',
          'And welcome.',
          'And welcome to Roar.',
        ];
        final fake = _ScriptedLiveTranscriber(
          lib,
          onJob: (idx, isFinal, hints, lang, samples, token) async {
            final text = idx < responses.length
                ? responses[idx]
                : 'And welcome to Roar.';
            return (text: text, language: 'en', status: RoarStatus.ok);
          },
        );

        final session = DictationSession.withTranscriber(
          transcriber: fake,
          library: lib,
          live: true,
          hints: 'Roar',
          onTranscript: cbEvents.add,
        );
        final txSub = session.transcripts.listen(events.add);
        final lvSub = session.levels.listen(levels.add);
        try {
          session.feed(_tonePcm16(40000)); // 2.5 s -> crosses min_ms & guesses
          await Future<void>.delayed(const Duration(milliseconds: 20));
          session.feed(_quietPcm16(12800)); // 0.8 s pause -> locks phrase 1
          await Future<void>.delayed(const Duration(milliseconds: 20));
          session.feed(_tonePcm16(24000)); // 1.5 s -> guess 2
          await Future<void>.delayed(const Duration(milliseconds: 20));

          final result = await session.finish(hints: 'Roar');
          expect(result.text, isNotEmpty);
          expect(result.language, equals('en'));
          expect(result.pieces, greaterThanOrEqualTo(2));
          expect(result.audioMs, greaterThan(0));
          expect(result.timings.totalMs, greaterThan(0));
          expect(result.toString(), isNot(contains(result.text)));
          expect(levels, isNotEmpty);

          expect(events, equals(cbEvents));
          expect(events, isNotEmpty);
          var prevCommitted = '';
          for (final e in events) {
            expect(e.committed.startsWith(prevCommitted), isTrue);
            expect(e.text, equals(e.committed + e.partial));
            prevCommitted = e.committed;
          }
          expect(events.last.committed, equals(result.text));
          expect(events.last.partial, isEmpty);
        } finally {
          await txSub.cancel();
          await lvSub.cancel();
        }
      },
    );

    test(
      'silence finishes with RoarSilentException and no partial text',
      () async {
        final fake = _ScriptedLiveTranscriber(
          lib,
          onJob: (_, _, _, _, _, _) async =>
              (text: 'should not run', language: 'en', status: RoarStatus.ok),
        );
        final session = DictationSession.withTranscriber(
          transcriber: fake,
          library: lib,
          live: true,
        );
        session.feed(_quietPcm16(32000));
        await expectLater(
          session.finish(),
          throwsA(isA<RoarSilentException>()),
        );
        expect(fake.callIndex, equals(0));
      },
    );

    test('muted mic emits RoarMutedException on levels and finish', () async {
      final fake = _ScriptedLiveTranscriber(
        lib,
        onJob: (_, _, _, _, _, _) async =>
            (text: 'unused', language: 'en', status: RoarStatus.ok),
      );
      final session = DictationSession.withTranscriber(
        transcriber: fake,
        library: lib,
        live: true,
      );
      final errors = <Object>[];
      final lvSub = session.levels.listen((_) {}, onError: errors.add);
      try {
        session.feed(_zeroPcm16(17600)); // 1.1 s exact zeros
        await Future<void>.delayed(Duration.zero);
        expect(session.isMuted, isTrue);
        expect(errors, hasLength(1));
        expect(errors.first, isA<RoarMutedException>());
        await expectLater(session.finish(), throwsA(isA<RoarMutedException>()));
      } finally {
        await lvSub.cancel();
      }
    });

    test(
      'cancelling while a live step is in flight defers native free to worker',
      () async {
        final stepStarted = Completer<void>();
        final stepGate = Completer<void>();
        final fake = _ScriptedLiveTranscriber(
          lib,
          deferRelease: true,
          onJob: (idx, isFinal, hints, lang, samples, token) async {
            if (!stepStarted.isCompleted) stepStarted.complete();
            await stepGate.future;
            if (token != null && token.isCancelled) {
              return (text: null, language: null, status: RoarStatus.cancelled);
            }
            return (text: 'late text', language: 'en', status: RoarStatus.ok);
          },
        );
        final updates = <DictationTranscript>[];
        final session = DictationSession.withTranscriber(
          transcriber: fake,
          library: lib,
          live: true,
          onTranscript: updates.add,
        );
        session.feed(_tonePcm16(24000));
        await stepStarted.future;

        session.cancel();
        expect(session.isCancelled, isTrue);
        // Handle was transferred to worker, not freed while step was still running.
        expect(fake.releaseCount, equals(1));
        expect(fake.lastReleasedAddress, isNotNull);

        stepGate.complete();
        await Future<void>.delayed(const Duration(milliseconds: 20));
        // Now the worker can safely free the handle.
        fake.completeDeferredRelease();
        expect(fake.freedAddresses, hasLength(1));
        expect(updates, isEmpty);
      },
    );

    test(
      'handles UTF-8 multilingual text and failed final phrase errors',
      () async {
        final fake = _ScriptedLiveTranscriber(
          lib,
          onJob: (idx, isFinal, hints, lang, samples, token) async {
            if (!isFinal) {
              return (text: '你好', language: 'zh', status: RoarStatus.ok);
            }
            return (text: null, language: null, status: RoarStatus.failed);
          },
        );
        final updates = <DictationTranscript>[];
        final session = DictationSession.withTranscriber(
          transcriber: fake,
          library: lib,
          live: true,
          onTranscript: updates.add,
        );
        final errors = <Object>[];
        final lvSub = session.levels.listen((_) {}, onError: errors.add);
        try {
          session.feed(_tonePcm16(24000));
          await Future<void>.delayed(const Duration(milliseconds: 20));
          expect(updates.any((u) => u.partial == '你好'), isTrue);
          await expectLater(session.finish(), throwsA(isA<RoarException>()));
          expect(errors, isNotEmpty);
        } finally {
          await lvSub.cancel();
        }
      },
    );
  });

  group('DictationSession live mode (real engine + real clip)', () {
    final modelPath = Platform.environment['ROAR_TEST_MODEL'];
    final wavPath = Platform.environment['ROAR_TEST_WAV'];
    final hasRealModel =
        modelPath != null &&
        modelPath.isNotEmpty &&
        wavPath != null &&
        wavPath.isNotEmpty &&
        File(modelPath).existsSync() &&
        File(wavPath).existsSync();

    test(
      'runs real live dictation on a real WAV clip with monotonic committed text',
      () async {
        final wavBytes = await File(wavPath!).readAsBytes();
        final floats = lib.readWav(wavBytes);
        final pcm = Int16List(floats.length);
        for (var i = 0; i < floats.length; i++) {
          pcm[i] = (floats[i].clamp(-1.0, 1.0) * 32767.0).round();
        }

        final engine = await RoarEngine.load(
          RoarEngineOptions(
            modelPath: modelPath!,
            backend: RoarBackend.cpu,
            threads: 4,
          ),
          library: lib,
        );
        try {
          final updates = <DictationTranscript>[];
          final session = DictationSession(
            engine: engine,
            live: true,
            strict: false,
            onTranscript: updates.add,
          );
          // Feed in 100 ms blocks so live guesses have a chance to fire.
          const step = 1600;
          for (var i = 0; i < pcm.length; i += step) {
            final end = math.min(i + step, pcm.length);
            session.feed(Int16List.sublistView(pcm, i, end));
            await Future<void>.delayed(const Duration(milliseconds: 20));
          }
          final result = await session.finish();
          expect(result.text.trim(), isNotEmpty);
          expect(result.pieces, greaterThanOrEqualTo(1));
          expect(result.audioMs, greaterThan(0));
          expect(result.timings.totalMs, greaterThan(0));
          expect(updates, isNotEmpty);
          var prev = '';
          for (final u in updates) {
            expect(u.committed.startsWith(prev), isTrue);
            expect(u.text, equals(u.committed + u.partial));
            prev = u.committed;
          }
          expect(updates.last.committed, equals(result.text));
          expect(updates.last.partial, isEmpty);
        } finally {
          await engine.dispose();
        }
      },
      skip: hasRealModel
          ? false
          : 'Set ROAR_TEST_MODEL and ROAR_TEST_WAV (plus ROAR_LIB_DIR) to run real live dictation.',
      timeout: const Timeout(Duration(minutes: 2)),
    );
  });
}
