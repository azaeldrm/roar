part of '../dictation.dart';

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

final class _DictationState implements _DictationBackend {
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

  @override
  Stream<DictationLevel> get levels => _levelsController.stream;
  @override
  Stream<DictationTranscript> get transcripts =>
      const Stream<DictationTranscript>.empty();
  @override
  bool get isCancelled => _cancelled;
  @override
  bool get isFinished => _finishRequested;
  @override
  bool get isMuted => _muted;
  @override
  bool get canFeed => !_cancelled && !_muted && !_finishRequested;

  @override
  void addStopListener(void Function() listener) {
    if (!canFeed) {
      listener();
      return;
    }
    _stopListeners.add(listener);
  }

  @override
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

  @override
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

  @override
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

  @override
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

  @override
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
