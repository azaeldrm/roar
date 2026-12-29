import 'dart:async';
import 'dart:collection';
import 'dart:ffi';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';
import 'package:meta/meta.dart';

import 'chunker.dart';
import 'engine.dart';
import 'library.dart';
import 'model_store.dart';
import 'native_structs.dart';
import 'raw_bindings.dart';
import 'types.dart';
import 'utf8_utils.dart';

part 'dictation/chunker_worker.dart';
part 'dictation/live_state.dart';
part 'dictation/state.dart';

/// 50 ms at 16 kHz mono: the regrouping block size fed to `roar_chunker_capture`.
const int _blockSamples = 800;

final Finalizer<_DictationBackend> _sessionFinalizer =
    Finalizer<_DictationBackend>((state) => state.cancel());

/// Live transcript snapshot emitted while speaking when `live: true`.
///
/// [committed] only ever grows during a dictation. [partial] is a guess that
/// may change, shrink, or become empty, and brings its own leading space when
/// one belongs between the two. [text] is `committed + partial`, joined as-is.
///
/// [toString] intentionally omits spoken text to prevent leaks into logs.
@immutable
final class DictationTranscript {
  /// Creates a [DictationTranscript].
  const DictationTranscript({required this.committed, required this.partial});

  /// Locked text emitted so far. Only grows during a dictation.
  final String committed;

  /// Tentative text for the active phrase (may change or shrink).
  final String partial;

  /// Full text so far: `committed + partial`, joined exactly as they are.
  String get text => committed + partial;

  @override
  bool operator ==(Object other) =>
      other is DictationTranscript &&
      other.committed == committed &&
      other.partial == partial;

  @override
  int get hashCode => Object.hash(committed, partial);

  @override
  String toString() =>
      'DictationTranscript(committed: ${committed.length}, '
      'partial: ${partial.length})';
}

abstract interface class _DictationBackend {
  Stream<DictationLevel> get levels;
  Stream<DictationTranscript> get transcripts;
  bool get isCancelled;
  bool get isFinished;
  bool get isMuted;
  bool get canFeed;

  void addStopListener(void Function() listener);
  void removeStopListener(void Function() listener);
  void checkFeedAllowed();
  void feed(Int16List samples);
  Future<DictationResult> finish({String? finalHints});
  void cancel();
}

/// Audio level and elapsed capture time emitted by [DictationSession.levels].
final class DictationLevel {
  /// Creates a [DictationLevel].
  const DictationLevel({required this.level, required this.elapsedMs});

  /// Waveform level from `0.0` (-60 dBFS) to `1.0`.
  final double level;

  /// Total captured audio duration in milliseconds so far.
  final int elapsedMs;

  @override
  String toString() => 'DictationLevel(level: $level, elapsedMs: $elapsedMs)';
}

/// Completed result of a [DictationSession].
///
/// [toString] intentionally omits [text] to prevent spoken words from leaking
/// into logs or diagnostic output.
final class DictationResult {
  /// Creates a [DictationResult].
  const DictationResult({
    required this.text,
    required this.language,
    required this.audioMs,
    required this.pieces,
    required this.timings,
    required this.waitAfterStopMs,
  });

  /// Final merged transcript text.
  final String text;

  /// Language used for transcription: the explicit language passed to the
  /// session, or the language detected on the first piece, or `null` if none.
  final String? language;

  /// Speech duration including margins, in milliseconds.
  final int audioMs;

  /// Number of transcribed pieces.
  final int pieces;

  /// Summed timings across all transcribed pieces.
  final RoarTimings timings;

  /// Wall-clock milliseconds waited after [DictationSession.finish] was called.
  final int waitAfterStopMs;

  @override
  String toString() =>
      'DictationResult(language: $language, audioMs: $audioMs, '
      'pieces: $pieces, waitAfterStopMs: $waitAfterStopMs, timings: $timings)';
}

/// Stateful decoder that converts arbitrary chunks of little-endian 16-bit
/// signed PCM bytes (as delivered by microphone packages) into [Int16List]
/// sample buffers, preserving any dangling odd byte across chunks.
final class Pcm16ByteDecoder {
  int? _carryByte;

  /// Decodes [bytes] into signed 16-bit samples, prepending any single byte
  /// left over from the previous call.
  ///
  /// Returns an empty [Int16List] if fewer than 2 bytes are available.
  Int16List decode(List<int> bytes) {
    if (bytes.isEmpty) {
      return Int16List(0);
    }
    final carry = _carryByte;
    final totalBytes = bytes.length + (carry != null ? 1 : 0);
    final sampleCount = totalBytes ~/ 2;
    if (sampleCount == 0) {
      _carryByte = bytes[0] & 0xff;
      return Int16List(0);
    }

    final out = Int16List(sampleCount);
    var srcIndex = 0;
    var dstIndex = 0;

    if (carry != null) {
      final lo = carry;
      final hi = bytes[0] & 0xff;
      var value = lo | (hi << 8);
      if (value >= 0x8000) {
        value -= 0x10000;
      }
      out[dstIndex++] = value;
      srcIndex = 1;
      _carryByte = null;
    }

    while (srcIndex + 1 < bytes.length) {
      final lo = bytes[srcIndex] & 0xff;
      final hi = bytes[srcIndex + 1] & 0xff;
      var value = lo | (hi << 8);
      if (value >= 0x8000) {
        value -= 0x10000;
      }
      out[dstIndex++] = value;
      srcIndex += 2;
    }

    if (srcIndex < bytes.length) {
      _carryByte = bytes[srcIndex] & 0xff;
    }
    return out;
  }

  /// Drops any leftover odd byte.
  void reset() {
    _carryByte = null;
  }
}

/// Converts a stream of little-endian 16-bit PCM byte chunks (as delivered by
/// microphone packages) into a stream of [Int16List] sample blocks, handling
/// odd byte boundaries across chunks.
///
/// Any single trailing byte left over when [bytes] closes is ignored.
Stream<Int16List> decodePcm16Stream(Stream<List<int>> bytes) async* {
  final decoder = Pcm16ByteDecoder();
  await for (final chunk in bytes) {
    final samples = decoder.decode(chunk);
    if (samples.isNotEmpty) {
      yield samples;
    }
  }
}

/// Internal transcription interface allowing [DictationSession] to be driven by
/// a real [RoarEngine] or a fast fake transcriber in concurrency tests.
@visibleForTesting
abstract interface class DictationTranscriber {
  /// Encoder backend used for chunker `minMs` defaulting.
  RoarBackend get backend;

  /// Transcribes one piece (at most 30 s).
  Future<Transcript> transcribe(
    Float32List samples, {
    String? hints,
    String? language,
    RoarCancelToken? cancelToken,
  });

  /// Transcribes audio of any length.
  Future<Transcript> transcribeLong(
    Float32List samples, {
    bool strict = false,
    String? hints,
    String? language,
    RoarCancelToken? cancelToken,
  });

  /// Runs one `roar_live` step on [liveAddress].
  Future<RoarLiveStepResult> runLiveStep({
    required int liveAddress,
    RoarCancelToken? cancelToken,
  });

  /// Transfers freeing of [liveAddress] to the worker after pending steps.
  /// Returns `false` if the caller must free it directly.
  bool releaseLive(int liveAddress);
}

final class _EngineTranscriber implements DictationTranscriber {
  const _EngineTranscriber(this._engine);

  final RoarEngine _engine;

  @override
  RoarBackend get backend => _engine.backend;

  @override
  Future<Transcript> transcribe(
    Float32List samples, {
    String? hints,
    String? language,
    RoarCancelToken? cancelToken,
  }) => _engine.transcribe(
    samples,
    hints: hints,
    language: language,
    cancelToken: cancelToken,
  );

  @override
  Future<Transcript> transcribeLong(
    Float32List samples, {
    bool strict = false,
    String? hints,
    String? language,
    RoarCancelToken? cancelToken,
  }) => _engine.transcribeLong(
    samples,
    strict: strict,
    hints: hints,
    language: language,
    cancelToken: cancelToken,
  );

  @override
  Future<RoarLiveStepResult> runLiveStep({
    required int liveAddress,
    RoarCancelToken? cancelToken,
  }) => _engine.runLiveStep(liveAddress: liveAddress, cancelToken: cancelToken);

  @override
  bool releaseLive(int liveAddress) => _engine.releaseLive(liveAddress);
}

/// Streaming dictation session built on top of [RoarEngine].
///
/// Accepts 16 kHz mono signed 16-bit PCM in blocks of any size via [feed],
/// [feedBytes], or [feedStream]. Audio is regrouped into 50 ms (800-sample)
/// blocks and chunked on a background isolate so capture and float conversion
/// never block the calling isolate. Cut pieces are transcribed serially on
/// [RoarEngine]'s worker isolate while capture continues.
///
/// Memory: the chunker retains the full recording's PCM16 buffer for overlap
/// offsets (~115 MB per hour of audio) until [finish] or [cancel] completes.
///
/// Always call [finish] or [cancel] when done. Dropping an unfinished session
/// cancels it on garbage collection via a [Finalizer].
final class DictationSession {
  /// Starts a new streaming dictation session backed by [engine].
  ///
  /// Speech-detection strictness (`strict`) and hint support (`acceptsHints`)
  /// are taken from [storedModel], [model], [modelId] (looked up in the C
  /// catalog), or [RoarEngine.storedModel] (when loaded via
  /// [RoarEngine.openModel]). For custom models, set [strict] (defaults to
  /// `false`) and [acceptsHints] (defaults to `true`). Hints are not passed to
  /// a model that does not accept them.
  ///
  /// [minMs] defaults to `30000` when the engine encodes on CPU and `12000`
  /// otherwise (when [live] is `false`). When [live] is `true`, Roar's live
  /// streaming defaults apply unless [minMs] or [chunkerParams] specify values.
  ///
  /// When [live] is `true`, progressive [DictationTranscript] updates are
  /// emitted on [transcripts] and [onTranscript] while speaking.
  factory DictationSession({
    required RoarEngine engine,
    RoarLibrary? library,
    StoredModel? storedModel,
    RoarModelInfo? model,
    String? modelId,
    bool? strict,
    bool? acceptsHints,
    String? hints,
    String? language,
    int? minMs,
    RoarChunkerParams? chunkerParams,
    bool live = false,
    void Function(double level, int elapsedMs)? onLevel,
    void Function(DictationTranscript transcript)? onTranscript,
  }) {
    if (engine.isDisposed) {
      throw StateError('RoarEngine has been disposed');
    }
    return DictationSession.withTranscriber(
      transcriber: _EngineTranscriber(engine),
      library: library ?? engine.library,
      storedModel: storedModel ?? engine.storedModel,
      model: model,
      modelId: modelId,
      strict: strict,
      acceptsHints: acceptsHints,
      hints: hints,
      language: language,
      minMs: minMs,
      chunkerParams: chunkerParams,
      live: live,
      onLevel: onLevel,
      onTranscript: onTranscript,
    );
  }

  /// Creates a [DictationSession] with an injectable [DictationTranscriber] for
  /// testing concurrency and error paths without running a real model.
  @visibleForTesting
  factory DictationSession.withTranscriber({
    required DictationTranscriber transcriber,
    required RoarLibrary library,
    StoredModel? storedModel,
    RoarModelInfo? model,
    String? modelId,
    bool? strict,
    bool? acceptsHints,
    String? hints,
    String? language,
    int? minMs,
    RoarChunkerParams? chunkerParams,
    bool live = false,
    void Function(double level, int elapsedMs)? onLevel,
    void Function(DictationTranscript transcript)? onTranscript,
  }) {
    if (modelId != null) {
      assertNoInteriorNul(modelId, 'modelId');
    }
    if (hints != null) {
      assertNoInteriorNul(hints, 'hints');
    }
    if (language != null) {
      assertNoInteriorNul(language, 'language');
    }

    final RoarModelInfo? resolvedModel =
        model ?? (modelId != null ? library.findModel(modelId) : null);
    final effectiveStrict =
        strict ?? resolvedModel?.strict ?? storedModel?.strict ?? false;
    final effectiveAcceptsHints =
        acceptsHints ?? resolvedModel?.hints ?? storedModel?.hints ?? true;

    final normalizedLanguage = _normalizeLanguage(language);
    if (live) {
      final state = _LiveDictationState(
        transcriber: transcriber,
        library: library,
        strict: effectiveStrict,
        acceptsHints: effectiveAcceptsHints,
        initialHints: hints,
        initialLanguage: normalizedLanguage,
        minMs: minMs ?? chunkerParams?.minMs,
        maxMs: chunkerParams?.maxMs,
        pauseMs: chunkerParams?.pauseMs,
        onLevel: onLevel,
        onTranscript: onTranscript,
      );
      return DictationSession._(state);
    }

    final effectiveMinMs =
        minMs ??
        chunkerParams?.minMs ??
        (transcriber.backend == RoarBackend.cpu ? 30000 : 12000);

    final effectiveParams = RoarChunkerParams(
      rate: chunkerParams?.rate,
      minMs: effectiveMinMs,
      maxMs: chunkerParams?.maxMs,
      pauseMs: chunkerParams?.pauseMs,
      fallbackWindowMs: chunkerParams?.fallbackWindowMs,
      fallbackOverlapMs: chunkerParams?.fallbackOverlapMs,
      voiceRms: chunkerParams?.voiceRms,
    );

    final state = _DictationState(
      transcriber: transcriber,
      library: library,
      strict: effectiveStrict,
      acceptsHints: effectiveAcceptsHints,
      initialHints: hints,
      initialLanguage: normalizedLanguage,
      chunkerParams: effectiveParams,
      onLevel: onLevel,
    );
    return DictationSession._(state);
  }

  DictationSession._(this._state) {
    _sessionFinalizer.attach(this, _state, detach: this);
  }

  final _DictationBackend _state;
  final Pcm16ByteDecoder _byteDecoder = Pcm16ByteDecoder();

  /// Stream of level (`0.0..1.0`) and elapsed audio duration updates (~20 Hz).
  ///
  /// Fatal session errors (such as [RoarMutedException] or a failed piece
  /// transcription) are also delivered as stream errors to active listeners.
  Stream<DictationLevel> get levels => _state.levels;

  /// Stream of live `{committed, partial}` transcript updates when `live: true`.
  ///
  /// Empty when `live` is `false`.
  Stream<DictationTranscript> get transcripts => _state.transcripts;

  /// Whether [cancel] has been called.
  bool get isCancelled => _state.isCancelled;

  /// Whether [finish] has been called.
  bool get isFinished => _state.isFinished;

  /// Whether capture stopped due to a muted microphone.
  bool get isMuted => _state.isMuted;

  /// Feeds 16 kHz mono signed 16-bit PCM [samples] of any length.
  ///
  /// Never waits for transcription. Throws [RoarCancelledException] after
  /// [cancel], [RoarMutedException] after mute detection, or [StateError]
  /// after [finish].
  void feed(Int16List samples) {
    _state.feed(samples);
  }

  /// Feeds little-endian 16-bit PCM [bytes] (such as microphone plugin chunks),
  /// carrying any dangling odd byte to the next call.
  void feedBytes(List<int> bytes) {
    _state.checkFeedAllowed();
    final samples = _byteDecoder.decode(bytes);
    if (samples.isNotEmpty) {
      _state.feed(samples);
    }
  }

  /// Consumes a [Stream] of little-endian PCM16 byte chunks into this session,
  /// handling odd byte boundaries.
  ///
  /// Cancels the input subscription and returns cleanly if [cancel], mute
  /// detection, or [finish] stops the session while the stream is active.
  Future<void> feedStream(Stream<List<int>> pcmBytes) {
    _state.checkFeedAllowed();
    final completer = Completer<void>();
    late StreamSubscription<List<int>> sub;

    void stopOnSessionEnd() {
      if (!completer.isCompleted) {
        completer.complete();
      }
      unawaited(sub.cancel());
    }

    _state.addStopListener(stopOnSessionEnd);
    sub = pcmBytes.listen(
      (chunk) {
        if (!_state.canFeed) {
          stopOnSessionEnd();
          return;
        }
        try {
          feedBytes(chunk);
        } catch (_) {
          stopOnSessionEnd();
        }
      },
      onError: (Object error, StackTrace stackTrace) {
        _state.removeStopListener(stopOnSessionEnd);
        if (!completer.isCompleted) {
          completer.completeError(error, stackTrace);
        }
      },
      onDone: () {
        _state.removeStopListener(stopOnSessionEnd);
        if (!completer.isCompleted) {
          completer.complete();
        }
      },
      cancelOnError: true,
    );

    return completer.future.whenComplete(() {
      _state.removeStopListener(stopOnSessionEnd);
    });
  }

  /// Finishes the recording, waits for any in-flight and trailing pieces to
  /// finish transcribing, merges piece texts, and returns the [DictationResult].
  ///
  /// Optionally accepts updated [hints] for the final piece and text merging.
  ///
  /// Throws:
  /// - [RoarSilentException] when no speech was heard or the final transcript
  ///   is empty.
  /// - [RoarMutedException] when the microphone produced 1 second of zeros.
  /// - [RoarCancelledException] when cancelled before or during [finish].
  /// - [StateError] if [finish] is called more than once.
  Future<DictationResult> finish({String? hints}) {
    if (hints != null) {
      assertNoInteriorNul(hints, 'hints');
    }
    _sessionFinalizer.detach(this);
    return _state.finish(finalHints: hints);
  }

  /// Cancels the session immediately, aborting any running piece on the engine
  /// and freeing the background chunker. Safe to call at any time (including
  /// during [finish] or inside `onLevel`) and safe to call multiple times.
  ///
  /// The underlying [RoarEngine] remains usable afterwards.
  void cancel() {
    _sessionFinalizer.detach(this);
    _state.cancel();
  }
}

String? _normalizeLanguage(String? language) {
  if (language == null) {
    return null;
  }
  final trimmed = language.trim();
  return trimmed.isEmpty ? null : trimmed;
}
