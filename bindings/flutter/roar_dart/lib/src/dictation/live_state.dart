part of '../dictation.dart';

final class _LiveDictationState implements _DictationBackend {
  _LiveDictationState({
    required DictationTranscriber transcriber,
    required RoarLibrary library,
    required bool strict,
    required bool acceptsHints,
    required String? initialHints,
    required String? initialLanguage,
    required int? minMs,
    required int? maxMs,
    required int? pauseMs,
    required void Function(double level, int elapsedMs)? onLevel,
    required void Function(DictationTranscript transcript)? onTranscript,
  }) : _transcriber = transcriber,
       _library = library,
       _acceptsHints = acceptsHints,
       _language = initialLanguage,
       _onLevel = onLevel,
       _onTranscript = onTranscript {
    _live = _createNativeLive(
      library.bindings,
      strict: strict,
      hints: acceptsHints ? initialHints : null,
      language: initialLanguage,
      minMs: minMs,
      maxMs: maxMs,
      pauseMs: pauseMs,
    );
    _liveAddress = _live.address;
  }

  final DictationTranscriber _transcriber;
  final RoarLibrary _library;
  final bool _acceptsHints;
  final void Function(double level, int elapsedMs)? _onLevel;
  final void Function(DictationTranscript transcript)? _onTranscript;

  final StreamController<DictationLevel> _levelsController =
      StreamController<DictationLevel>.broadcast();
  final StreamController<DictationTranscript> _transcriptsController =
      StreamController<DictationTranscript>.broadcast();

  final List<void Function()> _stopListeners = [];
  final Int16List _pending = Int16List(_blockSamples);
  int _pendingLen = 0;
  int _totalFedSamples = 0;

  late final Pointer<RoarLiveOpaque> _live;
  late final int _liveAddress;

  String? _language;
  String _lastCommitted = '';
  int _audioMs = 0;
  int _transcribedPieces = 0;
  double _melMs = 0.0;
  double _encodeMs = 0.0;
  double _decodeMs = 0.0;
  double _totalMs = 0.0;

  bool _cancelled = false;
  bool _muted = false;
  bool _finishRequested = false;
  bool _done = false;
  bool _workPending = false;
  bool _pumping = false;
  bool _stepInFlight = false;
  bool _callerDone = false;
  bool _released = false;
  bool _freed = false;

  Object? _fatalError;
  StackTrace? _fatalStack;
  Completer<DictationResult>? _finishCompleter;
  Stopwatch? _finishSw;
  RoarCancelToken? _activeCancelToken;

  static Pointer<RoarLiveOpaque> _createNativeLive(
    RoarBindings bindings, {
    required bool strict,
    required String? hints,
    required String? language,
    required int? minMs,
    required int? maxMs,
    required int? pauseMs,
  }) {
    final paramsPtr = calloc<RoarLiveParamsNative>();
    Pointer<Utf8> hintsPtr = nullptr;
    Pointer<Utf8> langPtr = nullptr;
    try {
      bindings.liveParamsInit(paramsPtr, sizeOf<RoarLiveParamsNative>());
      final ref = paramsPtr.ref;
      if (minMs != null) ref.minMs = minMs;
      if (maxMs != null) ref.maxMs = maxMs;
      if (pauseMs != null) ref.pauseMs = pauseMs;
      ref.strict = strict ? 1 : 0;
      if (hints != null) {
        hintsPtr = toNativeUtf8Checked(hints, 'hints');
        ref.hints = hintsPtr;
      }
      if (language != null) {
        langPtr = toNativeUtf8Checked(language, 'language');
        ref.language = langPtr;
      }
      final handle = bindings.liveCreate(paramsPtr);
      if (handle == nullptr) {
        throw RoarException(
          ErrorKind.invalidUse,
          'invalid live dictation parameters or out of memory',
        );
      }
      return handle;
    } finally {
      if (hintsPtr != nullptr) malloc.free(hintsPtr);
      if (langPtr != nullptr) malloc.free(langPtr);
      calloc.free(paramsPtr);
    }
  }

  @override
  Stream<DictationLevel> get levels => _levelsController.stream;

  @override
  Stream<DictationTranscript> get transcripts => _transcriptsController.stream;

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

  @override
  void checkFeedAllowed() {
    if (_cancelled) {
      throw RoarCancelledException('dictation session was cancelled');
    }
    if (_muted) {
      throw RoarMutedException();
    }
    if (_finishRequested) {
      throw StateError('DictationSession has already finished');
    }
  }

  @override
  void feed(Int16List samples) {
    checkFeedAllowed();
    if (_fatalError != null || _callerDone || _released || samples.isEmpty) {
      return;
    }

    var offset = 0;
    final len = samples.length;

    if (_pendingLen > 0) {
      final need = _blockSamples - _pendingLen;
      final take = (len - offset) < need ? (len - offset) : need;
      _pending.setRange(_pendingLen, _pendingLen + take, samples, offset);
      _pendingLen += take;
      offset += take;
      if (_pendingLen == _blockSamples) {
        _pendingLen = 0;
        if (!_feedBlock(_pending)) {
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
      if (!_feedBlock(view)) {
        return;
      }
    }

    if (offset < len) {
      final rem = len - offset;
      _pending.setRange(0, rem, samples, offset);
      _pendingLen = rem;
    }
  }

  bool _feedBlock(Int16List block) {
    if (_cancelled || _muted || _fatalError != null || _callerDone) {
      return false;
    }
    final bindings = _library.bindings;
    final pcmPtr = malloc.allocate<Int16>(block.length * sizeOf<Int16>());
    final fedPtr = calloc<RoarLiveFedNative>();
    final double level;
    final bool muted;
    final bool ready;
    try {
      pcmPtr.asTypedList(block.length).setAll(0, block);
      bindings.liveFedInit(fedPtr, sizeOf<RoarLiveFedNative>());
      final status = bindings.liveFeed(_live, pcmPtr, block.length, fedPtr);
      if (status != 0) {
        _onFatalError(
          RoarException(
            ErrorKind.fromCode(status),
            bindings.lastError().toDartString(),
          ),
          StackTrace.current,
        );
        return false;
      }
      final ref = fedPtr.ref;
      level = ref.level;
      muted = ref.muted != 0;
      ready = ref.ready != 0;
    } finally {
      malloc.free(pcmPtr);
      calloc.free(fedPtr);
    }

    if (muted) {
      _onMuted();
      return false;
    }

    _totalFedSamples += block.length;
    final elapsedMs = (_totalFedSamples * 1000) ~/ roarSampleRate;
    final cb = _onLevel;
    if (cb != null) {
      try {
        cb(level, elapsedMs);
      } catch (_) {
        // User callback errors must never break the session.
      }
    }
    if (_cancelled || _muted) {
      return false;
    }
    if (!_levelsController.isClosed) {
      _levelsController.add(DictationLevel(level: level, elapsedMs: elapsedMs));
    }

    if (ready) {
      _workPending = true;
      _pump();
    }
    return true;
  }

  @override
  Future<DictationResult> finish({String? finalHints}) {
    if (_cancelled) {
      return Future<DictationResult>.error(
        RoarCancelledException('dictation session was cancelled'),
      );
    }
    if (_finishRequested) {
      return Future<DictationResult>.error(
        StateError('DictationSession.finish() has already been called'),
      );
    }
    _finishRequested = true;
    _finishSw = Stopwatch()..start();
    _notifyStopListeners();

    final completer = Completer<DictationResult>();
    _finishCompleter = completer;

    if (_muted) {
      completer.completeError(RoarMutedException());
      return completer.future;
    }
    if (_fatalError != null) {
      _closeStreams();
      completer.completeError(_fatalError!, _fatalStack);
      return completer.future;
    }

    if (_pendingLen > 0) {
      final tail = Int16List.sublistView(_pending, 0, _pendingLen);
      _pendingLen = 0;
      if (!_feedBlock(tail)) {
        return completer.future;
      }
    }

    final bindings = _library.bindings;
    final finishPtr = calloc<RoarFinishNative>();
    Pointer<Utf8> hintsPtr = nullptr;
    try {
      final effectiveHints = _modelHints(finalHints);
      if (effectiveHints != null) {
        hintsPtr = toNativeUtf8Checked(effectiveHints, 'hints');
      }
      bindings.finishInit(finishPtr, sizeOf<RoarFinishNative>());
      final status = bindings.liveFinish(_live, hintsPtr, finishPtr);
      if (status != 0) {
        _onFatalError(
          RoarException(
            ErrorKind.fromCode(status),
            bindings.lastError().toDartString(),
          ),
          StackTrace.current,
        );
        return completer.future;
      }
      _audioMs = finishPtr.ref.audioMs;
    } finally {
      if (hintsPtr != nullptr) malloc.free(hintsPtr);
      calloc.free(finishPtr);
    }

    _workPending = true;
    _pump();
    return completer.future;
  }

  void _pump() {
    if (_pumping || _cancelled || _muted || _fatalError != null || _done) {
      return;
    }
    unawaited(_pumpLoop());
  }

  Future<void> _pumpLoop() async {
    _pumping = true;
    try {
      var keepStepping = false;
      while (!_cancelled &&
          !_muted &&
          _fatalError == null &&
          !_done &&
          (_workPending || _finishRequested || keepStepping)) {
        _workPending = false;
        keepStepping = false;

        final token = RoarCancelToken();
        _activeCancelToken = token;
        _stepInFlight = true;
        final RoarLiveStepResult step;
        try {
          step = await _transcriber.runLiveStep(
            liveAddress: _liveAddress,
            cancelToken: token,
          );
        } catch (err, st) {
          _stepInFlight = false;
          if (identical(_activeCancelToken, token)) {
            _activeCancelToken = null;
          }
          if (_cancelled || _muted) {
            return;
          }
          _onFatalError(err, st);
          return;
        } finally {
          _stepInFlight = false;
          if (identical(_activeCancelToken, token)) {
            _activeCancelToken = null;
          }
        }

        if (_cancelled || _muted) {
          return;
        }

        _melMs += step.timings.melMs;
        _encodeMs += step.timings.encodeMs;
        _decodeMs += step.timings.decodeMs;
        _totalMs += step.timings.totalMs;
        if (step.ran && step.finalPhrase && step.statusCode == 0) {
          _transcribedPieces++;
        }
        final detected = step.language;
        if (_language == null && detected != null && detected.isNotEmpty) {
          _language = detected;
        }

        if (step.changed) {
          final update = DictationTranscript(
            committed: step.committed,
            partial: step.partial,
          );
          final cb = _onTranscript;
          if (cb != null) {
            try {
              cb(update);
            } catch (_) {
              // User callback errors must never break the session.
            }
          }
          if (_cancelled || _muted) {
            return;
          }
          if (!_transcriptsController.isClosed) {
            _transcriptsController.add(update);
          }
        }

        if (step.done) {
          _done = true;
          _lastCommitted = step.committed;
          _callerDone = true;
          _releaseLive();
          _closeStreams();

          final completer = _finishCompleter;
          if (completer != null && !completer.isCompleted) {
            if (_lastCommitted.trim().isEmpty) {
              completer.completeError(RoarSilentException());
            } else {
              completer.complete(
                DictationResult(
                  text: _lastCommitted,
                  language: _language,
                  audioMs: _audioMs,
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
          }
          return;
        }

        keepStepping = step.ran;
      }
    } finally {
      _pumping = false;
    }
  }

  void _onMuted() {
    if (_cancelled || _muted) {
      return;
    }
    _muted = true;
    _callerDone = true;
    _notifyStopListeners();

    final token = _activeCancelToken;
    _activeCancelToken = null;
    token?.cancel();

    _releaseLive();

    final err = RoarMutedException();
    _emitStreamError(err, StackTrace.current);
    _closeStreams();
    final completer = _finishCompleter;
    if (completer != null && !completer.isCompleted) {
      completer.completeError(err);
    }
  }

  void _onFatalError(Object error, StackTrace stackTrace) {
    if (_cancelled || _muted || _fatalError != null) {
      return;
    }
    _fatalError = error;
    _fatalStack = stackTrace;
    _callerDone = true;
    _notifyStopListeners();

    final token = _activeCancelToken;
    _activeCancelToken = null;
    token?.cancel();

    _releaseLive();

    _emitStreamError(error, stackTrace);
    _closeStreams();
    final completer = _finishCompleter;
    if (completer != null && !completer.isCompleted) {
      completer.completeError(error, stackTrace);
    }
  }

  @override
  void cancel() {
    if (_cancelled) {
      return;
    }
    _cancelled = true;
    _callerDone = true;
    _notifyStopListeners();

    final token = _activeCancelToken;
    _activeCancelToken = null;
    token?.cancel();

    _releaseLive();
    _closeStreams();

    final completer = _finishCompleter;
    if (completer != null && !completer.isCompleted) {
      completer.completeError(
        RoarCancelledException('dictation session was cancelled'),
      );
    }
  }

  void _releaseLive() {
    if (_released || _freed) {
      return;
    }
    _released = true;
    if (_stepInFlight) {
      if (!_transcriber.releaseLive(_liveAddress)) {
        _freeLiveDirect();
      }
      return;
    }
    _freeLiveDirect();
  }

  void _freeLiveDirect() {
    if (_freed) {
      return;
    }
    _freed = true;
    _library.bindings.liveFree(_live);
  }

  void _emitStreamError(Object error, StackTrace stackTrace) {
    if (!_levelsController.isClosed && _levelsController.hasListener) {
      _levelsController.addError(error, stackTrace);
    }
  }

  void _closeStreams() {
    if (!_levelsController.isClosed) {
      unawaited(_levelsController.close());
    }
    if (!_transcriptsController.isClosed) {
      unawaited(_transcriptsController.close());
    }
  }
}
