import 'dart:async';
import 'dart:collection';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:meta/meta.dart';

import 'chunker.dart';
import 'engine.dart';
import 'library.dart';
import 'model_store.dart';
import 'types.dart';
import 'utf8_utils.dart';

/// 50 ms at 16 kHz mono: the regrouping block size fed to `roar_chunker_capture`.
const int _blockSamples = 800;

final Finalizer<_DictationState> _sessionFinalizer = Finalizer<_DictationState>(
  (state) => state.cancel(),
);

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
  /// otherwise.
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
    void Function(double level, int elapsedMs)? onLevel,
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
      onLevel: onLevel,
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
    void Function(double level, int elapsedMs)? onLevel,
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

  final _DictationState _state;
  final Pcm16ByteDecoder _byteDecoder = Pcm16ByteDecoder();

  /// Stream of level (`0.0..1.0`) and elapsed audio duration updates (~20 Hz).
  ///
  /// Fatal session errors (such as [RoarMutedException] or a failed piece
  /// transcription) are also delivered as stream errors to active listeners.
  Stream<DictationLevel> get levels => _state.levels;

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

final class _QueuedPiece {
  const _QueuedPiece({
    required this.piece,
    required this.audio,
    required this.hints,
  });

  final RoarPiece piece;
  final Float32List audio;
  final String? hints;
}

final class _DictationState {
  _DictationState({
    required DictationTranscriber transcriber,
    required RoarLibrary library,
    required bool strict,
    required bool acceptsHints,
    required String? initialHints,
    required String? initialLanguage,
    required RoarChunkerParams chunkerParams,
    required void Function(double level, int elapsedMs)? onLevel,
  }) : _transcriber = transcriber,
       _library = library,
       _strict = strict,
       _acceptsHints = acceptsHints,
       _initialHints = initialHints,
       _lockedLanguage = initialLanguage,
       _onLevel = onLevel {
    _spawnChunker(chunkerParams);
  }

  final DictationTranscriber _transcriber;
  final RoarLibrary _library;
  final bool _strict;
  final bool _acceptsHints;
  final String? _initialHints;
  final void Function(double level, int elapsedMs)? _onLevel;

  final StreamController<DictationLevel> _levelsController =
      StreamController<DictationLevel>.broadcast();

  final ReceivePort _chunkerReplyPort = ReceivePort();
  final ReceivePort _chunkerExitPort = ReceivePort();
  final ReceivePort _chunkerErrorPort = ReceivePort();
  StreamSubscription<Object?>? _chunkerReplySub;
  StreamSubscription<Object?>? _chunkerExitSub;
  StreamSubscription<Object?>? _chunkerErrorSub;
  SendPort? _chunkerPort;
  Isolate? _chunkerIsolate;
  bool _chunkerPortsClosed = false;
  bool _chunkerReady = false;
  bool _chunkerDone = false;

  final List<Object> _pendingChunkerCmds = [];
  final Queue<_QueuedPiece> _pieceQueue = Queue<_QueuedPiece>();
  final List<void Function()> _stopListeners = [];

  String? _lockedLanguage;
  String? _finalHints;
  String _assembled = '';
  int _transcribedPieces = 0;
  double _melMs = 0.0;
  double _encodeMs = 0.0;
  double _decodeMs = 0.0;
  double _totalMs = 0.0;

  bool _cancelled = false;
  bool _muted = false;
  bool _finishRequested = false;
  bool _finishFinalizing = false;
  bool _pumping = false;

  Object? _fatalError;
  StackTrace? _fatalStack;
  _ChunkerFinishedMsg? _chunkerFinishMsg;
  Completer<DictationResult>? _finishCompleter;
  Stopwatch? _finishSw;
  RoarCancelToken? _activeCancelToken;

  Stream<DictationLevel> get levels => _levelsController.stream;
  bool get isCancelled => _cancelled;
  bool get isFinished => _finishRequested;
  bool get isMuted => _muted;
  bool get canFeed => !_cancelled && !_muted && !_finishRequested;

  void addStopListener(void Function() listener) {
    if (!canFeed) {
      listener();
      return;
    }
    _stopListeners.add(listener);
  }

  void removeStopListener(void Function() listener) {
    _stopListeners.remove(listener);
  }

  void _notifyStopListeners() {
    if (_stopListeners.isEmpty) {
      return;
    }
    final listeners = List<void Function()>.of(_stopListeners);
    _stopListeners.clear();
    for (final fn in listeners) {
      try {
        fn();
      } catch (_) {
        // Never allow listener errors to break cleanup.
      }
    }
  }

  String? _modelHints(String? hints) => _acceptsHints ? hints : null;

  void _spawnChunker(RoarChunkerParams params) {
    _chunkerReplySub = _chunkerReplyPort.listen(_onChunkerMessage);
    _chunkerErrorSub = _chunkerErrorPort.listen((_) {
      _onChunkerCrash('Roar chunker isolate crashed');
    });
    _chunkerExitSub = _chunkerExitPort.listen((_) {
      if (!_chunkerDone && !_cancelled && !_muted && _fatalError == null) {
        _onChunkerCrash('Roar chunker isolate exited unexpectedly');
      } else {
        _closeChunkerPorts();
      }
    });

    final init = _ChunkerInit(
      libraryPath: _library.libraryPath,
      rate: params.rate,
      minMs: params.minMs,
      maxMs: params.maxMs,
      pauseMs: params.pauseMs,
      fallbackWindowMs: params.fallbackWindowMs,
      fallbackOverlapMs: params.fallbackOverlapMs,
      voiceRms: params.voiceRms,
      replyPort: _chunkerReplyPort.sendPort,
    );

    unawaited(
      Isolate.spawn(
        _chunkerWorkerMain,
        init,
        onExit: _chunkerExitPort.sendPort,
        onError: _chunkerErrorPort.sendPort,
        errorsAreFatal: true,
        debugName: 'roar_dictation_chunker',
      ).then(
        (iso) {
          _chunkerIsolate = iso;
          if (_cancelled && _chunkerReady && _chunkerPort != null) {
            _chunkerPort!.send(const _ChunkerCancelCmd());
            _closeChunkerPorts();
          }
        },
        onError: (Object err, StackTrace st) {
          _onFatalError(err, st);
        },
      ),
    );
  }

  void checkFeedAllowed() {
    if (_cancelled) {
      throw const RoarCancelledException('dictation session was cancelled');
    }
    if (_muted) {
      throw const RoarMutedException();
    }
    if (_finishRequested) {
      throw StateError('DictationSession has already finished');
    }
  }

  void feed(Int16List samples) {
    checkFeedAllowed();
    if (_fatalError != null) {
      return;
    }
    if (samples.isEmpty) {
      return;
    }
    final cmd = _ChunkerFeedCmd(
      transferable: TransferableTypedData.fromList([samples]),
      sampleCount: samples.length,
    );
    _sendOrQueueChunkerCmd(cmd);
  }

  Future<DictationResult> finish({String? finalHints}) {
    if (_cancelled) {
      return Future<DictationResult>.error(
        const RoarCancelledException('dictation session was cancelled'),
      );
    }
    if (_finishRequested) {
      return Future<DictationResult>.error(
        StateError('DictationSession.finish() has already been called'),
      );
    }
    _finishRequested = true;
    _finalHints = finalHints ?? _initialHints;
    _finishSw = Stopwatch()..start();
    _notifyStopListeners();

    final completer = Completer<DictationResult>();
    _finishCompleter = completer;

    if (_muted) {
      completer.completeError(const RoarMutedException());
      return completer.future;
    }
    if (_fatalError != null) {
      _closeLevels();
      completer.completeError(_fatalError!, _fatalStack);
      return completer.future;
    }

    _sendOrQueueChunkerCmd(_ChunkerFinishCmd(strict: _strict));
    return completer.future;
  }

  void cancel() {
    if (_cancelled) {
      return;
    }
    _cancelled = true;
    _pendingChunkerCmds.clear();
    _pieceQueue.clear();
    _notifyStopListeners();

    final token = _activeCancelToken;
    _activeCancelToken = null;
    token?.cancel();

    final port = _chunkerPort;
    if (port != null) {
      _chunkerPort = null;
      port.send(const _ChunkerCancelCmd());
      _closeChunkerPorts();
    } else if (_chunkerIsolate != null && !_chunkerReady) {
      // Leave replyPort open briefly until _ChunkerReady arrives so the worker
      // receives _ChunkerCancelCmd and disposes its native handle cleanly.
    }

    _closeLevels();

    final completer = _finishCompleter;
    if (completer != null && !completer.isCompleted) {
      completer.completeError(
        const RoarCancelledException('dictation session was cancelled'),
      );
    }
  }

  void _sendOrQueueChunkerCmd(Object cmd) {
    final port = _chunkerPort;
    if (port != null) {
      port.send(cmd);
    } else {
      _pendingChunkerCmds.add(cmd);
    }
  }

  void _onChunkerMessage(Object? message) {
    if (message is _ChunkerReadyMsg) {
      _chunkerReady = true;
      if (_cancelled || _muted || _fatalError != null) {
        message.cmdPort.send(const _ChunkerCancelCmd());
        _closeChunkerPorts();
        return;
      }
      _chunkerPort = message.cmdPort;
      for (final cmd in _pendingChunkerCmds) {
        message.cmdPort.send(cmd);
      }
      _pendingChunkerCmds.clear();
      return;
    }

    if (message is _ChunkerErrorMsg) {
      _chunkerDone = true;
      _closeChunkerPorts();
      final status = RoarStatus.fromCode(message.statusCode);
      _onFatalError(RoarException(status, message.detail), StackTrace.current);
      return;
    }

    if (message is _ChunkerMutedMsg) {
      _chunkerDone = true;
      _closeChunkerPorts();
      if (_cancelled || _muted) {
        return;
      }
      _muted = true;
      _pieceQueue.clear();
      _notifyStopListeners();
      final token = _activeCancelToken;
      _activeCancelToken = null;
      token?.cancel();

      const err = RoarMutedException();
      _emitStreamError(err, StackTrace.current);
      _closeLevels();
      final completer = _finishCompleter;
      if (completer != null && !completer.isCompleted) {
        completer.completeError(err);
      }
      return;
    }

    if (message is _ChunkerBlockMsg) {
      if (_cancelled || _muted || _fatalError != null) {
        return;
      }
      final cb = _onLevel;
      if (cb != null) {
        try {
          cb(message.level, message.elapsedMs);
        } catch (_) {
          // User callback errors must never break the session.
        }
      }
      if (_cancelled || _muted) {
        return;
      }
      if (!_levelsController.isClosed) {
        _levelsController.add(
          DictationLevel(level: message.level, elapsedMs: message.elapsedMs),
        );
      }
      final piece = message.piece;
      if (piece != null && message.pieceAudio != null && !_cancelled) {
        final audio = message.pieceAudio!.materialize().asFloat32List(
          0,
          message.pieceAudioLen,
        );
        _pieceQueue.addLast(
          _QueuedPiece(piece: piece, audio: audio, hints: _initialHints),
        );
        unawaited(_pumpPieces());
      }
      return;
    }

    if (message is _ChunkerFinishedMsg) {
      _chunkerDone = true;
      _chunkerPort = null;
      _closeChunkerPorts();
      if (_cancelled || _muted) {
        return;
      }
      _chunkerFinishMsg = message;
      _maybeCompleteFinish();
    }
  }

  void _onChunkerCrash(String reason) {
    _chunkerDone = true;
    _closeChunkerPorts();
    if (_cancelled || _muted) {
      return;
    }
    _onFatalError(StateError(reason), StackTrace.current);
  }

  void _onFatalError(Object error, StackTrace stackTrace) {
    if (_cancelled || _muted || _fatalError != null) {
      return;
    }
    _fatalError = error;
    _fatalStack = stackTrace;
    _pieceQueue.clear();
    _notifyStopListeners();

    final port = _chunkerPort;
    if (port != null) {
      _chunkerPort = null;
      port.send(const _ChunkerCancelCmd());
    }
    _closeChunkerPorts();

    _emitStreamError(error, stackTrace);
    _closeLevels();

    final completer = _finishCompleter;
    if (completer != null && !completer.isCompleted) {
      completer.completeError(error, stackTrace);
    }
  }

  Future<void> _pumpPieces() async {
    if (_pumping || _cancelled || _muted || _fatalError != null) {
      return;
    }
    _pumping = true;
    try {
      while (_pieceQueue.isNotEmpty &&
          !_cancelled &&
          !_muted &&
          _fatalError == null) {
        final item = _pieceQueue.removeFirst();
        final token = RoarCancelToken();
        _activeCancelToken = token;
        try {
          final transcript = await _transcriber.transcribe(
            item.audio,
            hints: _modelHints(item.hints),
            language: _lockedLanguage,
            cancelToken: token,
          );
          if (_cancelled || _muted) {
            return;
          }
          _recordTranscript(
            transcript,
            hasOverlap: item.piece.hasOverlap,
            mergeHints: item.hints,
          );
        } catch (err, st) {
          if (_cancelled || _muted) {
            return;
          }
          _onFatalError(err, st);
          return;
        } finally {
          if (identical(_activeCancelToken, token)) {
            _activeCancelToken = null;
          }
        }
      }
    } finally {
      _pumping = false;
      _maybeCompleteFinish();
    }
  }

  void _maybeCompleteFinish() {
    if (!_finishRequested || !_chunkerDone || _pumping || _finishFinalizing) {
      return;
    }
    final completer = _finishCompleter;
    if (completer == null || completer.isCompleted) {
      return;
    }
    if (_cancelled) {
      completer.completeError(
        const RoarCancelledException('dictation session was cancelled'),
      );
      return;
    }
    if (_muted) {
      completer.completeError(const RoarMutedException());
      return;
    }
    if (_fatalError != null) {
      _closeLevels();
      completer.completeError(_fatalError!, _fatalStack);
      return;
    }
    final msg = _chunkerFinishMsg;
    if (msg == null) {
      return;
    }
    _finishFinalizing = true;
    unawaited(_finalize(msg, completer));
  }

  Future<void> _finalize(
    _ChunkerFinishedMsg msg,
    Completer<DictationResult> completer,
  ) async {
    try {
      switch (msg.kind) {
        case RoarFinishKind.silent:
          _closeLevels();
          if (!completer.isCompleted) {
            completer.completeError(const RoarSilentException());
          }
          return;

        case RoarFinishKind.single:
          final audio = msg.audio!.materialize().asFloat32List(0, msg.audioLen);
          final token = RoarCancelToken();
          _activeCancelToken = token;
          final Transcript transcript;
          try {
            if (audio.length > roarMaxPieceSamples) {
              transcript = await _transcriber.transcribeLong(
                audio,
                strict: _strict,
                hints: _modelHints(_finalHints),
                language: _lockedLanguage,
                cancelToken: token,
              );
            } else {
              transcript = await _transcriber.transcribe(
                audio,
                hints: _modelHints(_finalHints),
                language: _lockedLanguage,
                cancelToken: token,
              );
            }
          } finally {
            if (identical(_activeCancelToken, token)) {
              _activeCancelToken = null;
            }
          }
          if (_cancelled) {
            if (!completer.isCompleted) {
              completer.completeError(
                const RoarCancelledException('dictation session was cancelled'),
              );
            }
            return;
          }
          _recordTranscript(
            transcript,
            hasOverlap: false,
            mergeHints: _finalHints,
          );
          break;

        case RoarFinishKind.streamed:
          final tail = msg.tail;
          if (tail != null && msg.audio != null) {
            final tailAudio = msg.audio!.materialize().asFloat32List(
              0,
              msg.audioLen,
            );
            final token = RoarCancelToken();
            _activeCancelToken = token;
            final Transcript transcript;
            try {
              transcript = await _transcriber.transcribe(
                tailAudio,
                hints: _modelHints(_finalHints),
                language: _lockedLanguage,
                cancelToken: token,
              );
            } finally {
              if (identical(_activeCancelToken, token)) {
                _activeCancelToken = null;
              }
            }
            if (_cancelled) {
              if (!completer.isCompleted) {
                completer.completeError(
                  const RoarCancelledException(
                    'dictation session was cancelled',
                  ),
                );
              }
              return;
            }
            _recordTranscript(
              transcript,
              hasOverlap: tail.hasOverlap,
              mergeHints: _finalHints,
            );
          }
          break;
      }

      final finalText = _assembled.trim();
      _closeLevels();
      if (finalText.isEmpty) {
        if (!completer.isCompleted) {
          completer.completeError(const RoarSilentException());
        }
        return;
      }
      if (!completer.isCompleted) {
        completer.complete(
          DictationResult(
            text: finalText,
            language: _lockedLanguage,
            audioMs: msg.audioMs,
            pieces: _transcribedPieces,
            timings: RoarTimings(
              melMs: _melMs,
              encodeMs: _encodeMs,
              decodeMs: _decodeMs,
              totalMs: _totalMs,
            ),
            waitAfterStopMs: _finishSw?.elapsedMilliseconds ?? 0,
          ),
        );
      }
    } catch (err, st) {
      if (_cancelled) {
        if (!completer.isCompleted) {
          completer.completeError(
            const RoarCancelledException('dictation session was cancelled'),
          );
        }
        return;
      }
      _emitStreamError(err, st);
      _closeLevels();
      if (!completer.isCompleted) {
        completer.completeError(err, st);
      }
    }
  }

  void _recordTranscript(
    Transcript transcript, {
    required bool hasOverlap,
    required String? mergeHints,
  }) {
    final detected = transcript.language;
    if (_lockedLanguage == null && detected != null && detected.isNotEmpty) {
      _lockedLanguage = detected;
    }
    final pieceText = transcript.text.trim();
    if (_assembled.isEmpty) {
      _assembled = pieceText;
    } else if (pieceText.isNotEmpty) {
      _assembled = _library.mergeTexts(
        _assembled,
        pieceText,
        hasOverlap: hasOverlap,
        hints: mergeHints,
      );
    }
    _transcribedPieces++;
    _melMs += transcript.timings.melMs;
    _encodeMs += transcript.timings.encodeMs;
    _decodeMs += transcript.timings.decodeMs;
    _totalMs += transcript.timings.totalMs;
  }

  void _emitStreamError(Object error, StackTrace stackTrace) {
    if (!_levelsController.isClosed && _levelsController.hasListener) {
      _levelsController.addError(error, stackTrace);
    }
  }

  void _closeLevels() {
    if (!_levelsController.isClosed) {
      unawaited(_levelsController.close());
    }
  }

  void _closeChunkerPorts() {
    if (_chunkerPortsClosed) {
      return;
    }
    _chunkerPortsClosed = true;
    unawaited(_chunkerReplySub?.cancel());
    unawaited(_chunkerExitSub?.cancel());
    unawaited(_chunkerErrorSub?.cancel());
    _chunkerReplyPort.close();
    _chunkerExitPort.close();
    _chunkerErrorPort.close();
  }
}

final class _ChunkerInit {
  const _ChunkerInit({
    required this.libraryPath,
    required this.rate,
    required this.minMs,
    required this.maxMs,
    required this.pauseMs,
    required this.fallbackWindowMs,
    required this.fallbackOverlapMs,
    required this.voiceRms,
    required this.replyPort,
  });

  final String libraryPath;
  final int? rate;
  final int? minMs;
  final int? maxMs;
  final int? pauseMs;
  final int? fallbackWindowMs;
  final int? fallbackOverlapMs;
  final double? voiceRms;
  final SendPort replyPort;
}

final class _ChunkerReadyMsg {
  const _ChunkerReadyMsg(this.cmdPort);
  final SendPort cmdPort;
}

final class _ChunkerErrorMsg {
  const _ChunkerErrorMsg(this.statusCode, this.detail);
  final int statusCode;
  final String? detail;
}

final class _ChunkerMutedMsg {
  const _ChunkerMutedMsg();
}

final class _ChunkerBlockMsg {
  const _ChunkerBlockMsg({
    required this.level,
    required this.elapsedMs,
    this.piece,
    this.pieceAudio,
    this.pieceAudioLen = 0,
  });

  final double level;
  final int elapsedMs;
  final RoarPiece? piece;
  final TransferableTypedData? pieceAudio;
  final int pieceAudioLen;
}

final class _ChunkerFinishedMsg {
  const _ChunkerFinishedMsg({
    required this.kind,
    required this.audioMs,
    this.tail,
    this.audio,
    this.audioLen = 0,
  });

  final RoarFinishKind kind;
  final int audioMs;
  final RoarPiece? tail;
  final TransferableTypedData? audio;
  final int audioLen;
}

final class _ChunkerFeedCmd {
  const _ChunkerFeedCmd({
    required this.transferable,
    required this.sampleCount,
  });

  final TransferableTypedData transferable;
  final int sampleCount;
}

final class _ChunkerFinishCmd {
  const _ChunkerFinishCmd({required this.strict});
  final bool strict;
}

final class _ChunkerCancelCmd {
  const _ChunkerCancelCmd();
}

void _chunkerWorkerMain(_ChunkerInit init) {
  final RoarLibrary library;
  final RoarChunker chunker;
  final sampleRate = init.rate ?? roarSampleRate;
  try {
    library = RoarLibrary.open(path: init.libraryPath);
    chunker = library.createChunker(
      params: RoarChunkerParams(
        rate: init.rate,
        minMs: init.minMs,
        maxMs: init.maxMs,
        pauseMs: init.pauseMs,
        fallbackWindowMs: init.fallbackWindowMs,
        fallbackOverlapMs: init.fallbackOverlapMs,
        voiceRms: init.voiceRms,
      ),
    );
  } on RoarException catch (e) {
    init.replyPort.send(_ChunkerErrorMsg(e.status.code, e.detail));
    return;
  }

  final cmdPort = ReceivePort();
  init.replyPort.send(_ChunkerReadyMsg(cmdPort.sendPort));

  final pending = Int16List(_blockSamples);
  var pendingLen = 0;
  var totalCapturedSamples = 0;
  var closed = false;

  void shutdown() {
    if (closed) {
      return;
    }
    closed = true;
    chunker.dispose();
    cmdPort.close();
  }

  bool captureBlock(Int16List block) {
    final res = chunker.capture(block);
    if (res.muted) {
      init.replyPort.send(const _ChunkerMutedMsg());
      shutdown();
      return false;
    }
    totalCapturedSamples += block.length;
    final elapsedMs = (totalCapturedSamples * 1000) ~/ sampleRate;
    final piece = res.piece;
    if (piece != null) {
      final audio = chunker.pieceAudio(piece.start, piece.end);
      init.replyPort.send(
        _ChunkerBlockMsg(
          level: res.level,
          elapsedMs: elapsedMs,
          piece: piece,
          pieceAudio: TransferableTypedData.fromList([audio]),
          pieceAudioLen: audio.length,
        ),
      );
    } else {
      init.replyPort.send(
        _ChunkerBlockMsg(level: res.level, elapsedMs: elapsedMs),
      );
    }
    return true;
  }

  cmdPort.listen((message) {
    if (closed) {
      return;
    }
    try {
      if (message is _ChunkerCancelCmd) {
        shutdown();
        return;
      }

      if (message is _ChunkerFeedCmd) {
        final samples = message.transferable.materialize().asInt16List(
          0,
          message.sampleCount,
        );
        var offset = 0;
        final len = samples.length;

        if (pendingLen > 0) {
          final need = _blockSamples - pendingLen;
          final take = (len - offset) < need ? (len - offset) : need;
          pending.setRange(pendingLen, pendingLen + take, samples, offset);
          pendingLen += take;
          offset += take;
          if (pendingLen == _blockSamples) {
            pendingLen = 0;
            if (!captureBlock(pending)) {
              return;
            }
          }
        }

        while (len - offset >= _blockSamples) {
          final view = Int16List.sublistView(
            samples,
            offset,
            offset + _blockSamples,
          );
          offset += _blockSamples;
          if (!captureBlock(view)) {
            return;
          }
        }

        if (offset < len) {
          final rem = len - offset;
          pending.setRange(0, rem, samples, offset);
          pendingLen = rem;
        }
        return;
      }

      if (message is _ChunkerFinishCmd) {
        if (pendingLen > 0) {
          final tailBlock = Int16List.sublistView(pending, 0, pendingLen);
          pendingLen = 0;
          if (!captureBlock(tailBlock)) {
            return;
          }
        }

        final fin = chunker.finish(strict: message.strict);
        switch (fin.kind) {
          case RoarFinishKind.silent:
            init.replyPort.send(
              _ChunkerFinishedMsg(
                kind: RoarFinishKind.silent,
                audioMs: fin.audioMs,
              ),
            );
            break;
          case RoarFinishKind.single:
            final audio = chunker.pieceAudio(fin.start, fin.end);
            init.replyPort.send(
              _ChunkerFinishedMsg(
                kind: RoarFinishKind.single,
                audioMs: fin.audioMs,
                audio: TransferableTypedData.fromList([audio]),
                audioLen: audio.length,
              ),
            );
            break;
          case RoarFinishKind.streamed:
            final tail = fin.tail;
            if (tail != null) {
              final audio = chunker.pieceAudio(tail.start, tail.end);
              init.replyPort.send(
                _ChunkerFinishedMsg(
                  kind: RoarFinishKind.streamed,
                  audioMs: fin.audioMs,
                  tail: tail,
                  audio: TransferableTypedData.fromList([audio]),
                  audioLen: audio.length,
                ),
              );
            } else {
              init.replyPort.send(
                _ChunkerFinishedMsg(
                  kind: RoarFinishKind.streamed,
                  audioMs: fin.audioMs,
                ),
              );
            }
            break;
        }
        shutdown();
      }
    } on RoarException catch (e) {
      init.replyPort.send(_ChunkerErrorMsg(e.status.code, e.detail));
      shutdown();
    } catch (e) {
      init.replyPort.send(_ChunkerErrorMsg(RoarStatus.failed.code, '$e'));
      shutdown();
    }
  });
}
