import 'dart:async';

import 'package:flutter/foundation.dart';

import 'android_types.dart';
import 'roar_android_platform.dart';

/// Per-platform coordinator ensuring at most one active UI dictation lease and
/// strict FIFO ordering of native `start`/`stop`/`cancel` calls.
final class _PlatformDictationCoordinator {
  static final Expando<_PlatformDictationCoordinator> _byPlatform =
      Expando<_PlatformDictationCoordinator>('roarDictationCoordinator');

  static _PlatformDictationCoordinator of(RoarAndroidPlatform platform) {
    return _byPlatform[platform] ??= _PlatformDictationCoordinator();
  }

  Object? _activeLease;
  Future<void> _nativeChain = Future<void>.value();

  bool tryAcquire(Object runToken) {
    if (_activeLease != null && !identical(_activeLease, runToken)) {
      return false;
    }
    _activeLease = runToken;
    return true;
  }

  void release(Object runToken) {
    if (identical(_activeLease, runToken)) {
      _activeLease = null;
    }
  }

  Future<T> enqueueNative<T>(Future<T> Function() action) {
    final completer = Completer<T>();
    final prev = _nativeChain;
    _nativeChain = prev.then((_) async {
      try {
        final value = await action();
        if (!completer.isCompleted) completer.complete(value);
      } catch (e, st) {
        if (!completer.isCompleted) completer.completeError(e, st);
      }
    });
    return completer.future;
  }

  void awaitBeforeNext(Future<void> pending) {
    final prev = _nativeChain;
    _nativeChain = Future.wait<void>(<Future<void>>[
      prev,
      pending.catchError((Object _) {}),
    ]).then((_) {});
  }
}

final class _DictationRun {
  _DictationRun({required this.id, required this.live}) : leaseToken = Object();

  final int id;
  final bool live;
  final Object leaseToken;

  StreamSubscription<RoarLevelEvent>? levelSub;
  StreamSubscription<RoarTranscriptEvent>? transcriptSub;
  bool cancelled = false;
  bool nativeQueued = false;
  bool nativeStarted = false;
  bool nativeCancelQueued = false;
  bool inStop = false;

  void cancelLevelSub() {
    final sub = levelSub;
    levelSub = null;
    if (sub != null) {
      unawaited(sub.cancel());
    }
  }

  void cancelTranscriptSub() {
    final sub = transcriptSub;
    transcriptSub = null;
    if (sub != null) {
      unawaited(sub.cancel());
    }
  }

  void cancelEventSubs() {
    cancelLevelSub();
    cancelTranscriptSub();
  }
}

/// User-facing explanation reported by controllers on non-Android platforms.
const String roarAndroidUnavailableMessage =
    'Android microphone dictation is not available on this platform. '
    'Use DictationSession from roar_dart with a 16 kHz PCM microphone stream.';

/// Stateful Flutter `ChangeNotifier` controller for on-device Android dictation
/// built on the Draft 7 [RoarAndroidPlatform] contract.
class RoarDictationController extends ChangeNotifier {
  /// Creates a [RoarDictationController] for [model].
  RoarDictationController({
    required String model,
    String? hints,
    String Function()? hintsBuilder,
    bool live = false,
    void Function(TranscribeResult result)? onResult,
    String Function(String text, String hints, TranscribeResult result)?
    postProcess,
    Map<String, String>? errorLines,
    Future<RoarMicrophonePermission> Function()? requestMicrophone,
    RoarAndroidPlatform? platform,
  }) : _model = model,
       _hints = hints,
       _hintsBuilder = hintsBuilder,
       _live = live,
       _onResult = onResult,
       _postProcess = postProcess,
       _errorLines = errorLines == null
           ? null
           : Map<String, String>.unmodifiable(errorLines),
       _requestMicrophone = requestMicrophone,
       _platform = platform ?? RoarAndroidPlatform.instance {
    _subscribeModelState();
  }

  final RoarAndroidPlatform _platform;

  _PlatformDictationCoordinator get _coordinator =>
      _PlatformDictationCoordinator.of(_platform);

  String _model;
  String? _hints;
  String Function()? _hintsBuilder;
  bool _live;
  void Function(TranscribeResult result)? _onResult;
  String Function(String text, String hints, TranscribeResult result)?
  _postProcess;
  Map<String, String>? _errorLines;
  Future<RoarMicrophonePermission> Function()? _requestMicrophone;

  RoarDictationStatus _status = RoarDictationStatus.idle;
  double _level = 0.0;
  int _elapsedMs = 0;
  String _committed = '';
  String _partial = '';
  RoarVoiceError? _error;
  RoarModelState? _modelState;
  RoarMicrophonePermission? _lastPermissionStatus;

  bool _disposed = false;
  int _nextRunId = 0;
  int _modelQuerySeq = 0;
  _DictationRun? _activeRun;

  StreamSubscription<RoarModelState>? _modelStateSub;

  /// Current dictation lifecycle status.
  RoarDictationStatus get status => _status;

  /// Live normalized microphone level (`0.0..1.0`) while recording.
  double get level => _level;

  /// Elapsed recording duration in milliseconds while recording.
  int get elapsedMs => _elapsedMs;

  /// Whether opt-in live transcript updates are enabled for new dictations.
  bool get live => _live;

  /// Locked text emitted so far during a live run (`""` when not live).
  String get committed => _committed;

  /// Tentative text for the active phrase during a live run (`""` when not live).
  String get partial => _partial;

  /// Last dictation or download error, or `null`.
  RoarVoiceError? get error => _error;

  /// Selected model ID (built-in catalog ID or registered custom model ID).
  String get model => _model;

  /// Latest download/readiness state for [model], or `null` when unavailable.
  RoarModelState? get modelState => _modelState;

  /// Most recent microphone permission outcome from [start], if any.
  RoarMicrophonePermission? get lastPermissionStatus => _lastPermissionStatus;

  /// Whether Android dictation is available on this platform.
  bool get isAvailable => _platform.isAvailable;

  /// Human-readable explanation when [isAvailable] is `false`, else `null`.
  String? get unavailableReason =>
      isAvailable ? null : roarAndroidUnavailableMessage;

  /// Whether [dispose] has been called on this controller.
  bool get isDisposed => _disposed;

  /// Updates controller options (for example when a widget rebuilds).
  void updateOptions({
    String? model,
    String? hints,
    bool clearHints = false,
    String Function()? hintsBuilder,
    bool clearHintsBuilder = false,
    bool? live,
    void Function(TranscribeResult result)? onResult,
    bool clearOnResult = false,
    String Function(String text, String hints, TranscribeResult result)?
    postProcess,
    bool clearPostProcess = false,
    Map<String, String>? errorLines,
    bool clearErrorLines = false,
    Future<RoarMicrophonePermission> Function()? requestMicrophone,
    bool clearRequestMicrophone = false,
  }) {
    if (_disposed) return;

    if (clearHints) {
      _hints = null;
    } else if (hints != null) {
      _hints = hints;
    }

    if (clearHintsBuilder) {
      _hintsBuilder = null;
    } else if (hintsBuilder != null) {
      _hintsBuilder = hintsBuilder;
    }

    if (live != null) {
      _live = live;
    }

    if (clearOnResult) {
      _onResult = null;
    } else if (onResult != null) {
      _onResult = onResult;
    }

    if (clearPostProcess) {
      _postProcess = null;
    } else if (postProcess != null) {
      _postProcess = postProcess;
    }

    if (clearErrorLines) {
      _errorLines = null;
    } else if (errorLines != null) {
      _errorLines = Map<String, String>.unmodifiable(errorLines);
    }

    if (clearRequestMicrophone) {
      _requestMicrophone = null;
    } else if (requestMicrophone != null) {
      _requestMicrophone = requestMicrophone;
    }

    if (model != null && model != _model) {
      _model = model;
      _modelState = null;
      _safeNotify();
      unawaited(refreshModelState());
    }
  }

  /// Clears [error] if non-null.
  void clearError() {
    if (_disposed || _error == null) return;
    _error = null;
    _safeNotify();
  }

  /// Refreshes [modelState] from the Android plugin.
  Future<void> refreshModelState() async {
    if (_disposed || !isAvailable) return;
    final seq = ++_modelQuerySeq;
    final targetModel = _model;
    try {
      final state = await _platform.modelState(targetModel);
      if (_disposed || seq != _modelQuerySeq || targetModel != _model) return;
      if (_modelState != state) {
        _modelState = state;
        _safeNotify();
      }
    } catch (_) {
      // Initial or background state refresh must never crash callers.
    }
  }

  /// Starts or resumes downloading [model].
  Future<void> download({
    bool mobileData = false,
    String? url,
    String? sha256,
  }) async {
    if (_disposed) return;
    if (!isAvailable) {
      _error = RoarVoiceError.core(
        ErrorKind.invalidUse,
        _lineForCore(ErrorKind.invalidUse),
      );
      _safeNotify();
      return;
    }
    try {
      await _platform.downloadModel(
        _model,
        options: RoarDownloadOptions(
          mobileData: mobileData,
          url: url,
          sha256: sha256,
        ),
      );
    } catch (e) {
      if (_disposed) return;
      _error = RoarVoiceError.fromError(e, errorLines: _errorLines);
      _safeNotify();
    }
  }

  /// Starts a new dictation session.
  Future<void> start() async {
    if (_disposed || _status != RoarDictationStatus.idle) return;

    if (!isAvailable) {
      _error = RoarVoiceError.core(
        ErrorKind.invalidUse,
        _lineForCore(ErrorKind.invalidUse),
      );
      _safeNotify();
      return;
    }

    final useLive = _live;
    final run = _DictationRun(id: ++_nextRunId, live: useLive);
    if (!_coordinator.tryAcquire(run.leaseToken)) {
      _error = RoarVoiceError.core(
        ErrorKind.engineBusy,
        _lineForCore(ErrorKind.engineBusy),
      );
      _safeNotify();
      return;
    }

    final chosenModel = _model;
    _activeRun = run;
    _status = RoarDictationStatus.starting;
    _error = null;
    _level = 0.0;
    _elapsedMs = 0;
    _committed = '';
    _partial = '';
    _safeNotify();

    // 1. Verify model readiness BEFORE prompting for microphone permission.
    RoarModelState state;
    try {
      state = await _platform.modelState(chosenModel);
    } catch (e) {
      if (!_isCurrentRun(run)) return;
      _failStart(run, RoarVoiceError.fromError(e, errorLines: _errorLines));
      return;
    }

    if (!_isCurrentRun(run)) return;
    if (chosenModel == _model) {
      _modelState = state;
    }
    if (!state.isReady) {
      _failStart(
        run,
        RoarVoiceError.modelStore(
          ModelStoreErrorCode.noModel,
          _lineForStore(ModelStoreErrorCode.noModel),
        ),
      );
      return;
    }

    // 2. Request microphone permission.
    RoarMicrophonePermission perm;
    try {
      final requester = _requestMicrophone;
      perm = requester != null
          ? await requester()
          : await _platform.requestMicrophonePermission();
    } catch (e) {
      if (!_isCurrentRun(run)) return;
      _failStart(run, RoarVoiceError.fromError(e, errorLines: _errorLines));
      return;
    }

    if (!_isCurrentRun(run)) return;
    _lastPermissionStatus = perm;
    if (perm != RoarMicrophonePermission.granted) {
      _failStart(
        run,
        RoarVoiceError.core(
          ErrorKind.permission,
          _lineForCore(ErrorKind.permission),
        ),
      );
      return;
    }

    // 3. Evaluate caller hints before starting native recording.
    final String startHints;
    try {
      startHints = _readHints();
    } catch (_) {
      _cleanupRunWithoutError(run);
      rethrow;
    }

    if (!_isCurrentRun(run)) return;

    // 4. Enqueue native start() in FIFO order.
    run.nativeQueued = true;

    try {
      await _coordinator.enqueueNative<void>(() async {
        if (run.cancelled || _disposed) return;
        _subscribeLevel(run);
        if (run.live) {
          _subscribeTranscript(run);
        }
        await _platform.start(
          chosenModel,
          hints: startHints.isEmpty ? null : startHints,
          live: run.live,
        );
        run.nativeStarted = true;
      });
    } catch (e) {
      run.cancelEventSubs();
      _coordinator.release(run.leaseToken);
      if (!_isCurrentRun(run)) return;
      _failStart(run, RoarVoiceError.fromError(e, errorLines: _errorLines));
      return;
    }

    if (!_isCurrentRun(run)) {
      run.cancelEventSubs();
      _coordinator.release(run.leaseToken);
      if (run.nativeStarted && !run.nativeCancelQueued) {
        _scheduleNativeCancelFor(run);
      }
      return;
    }

    _status = RoarDictationStatus.recording;
    _safeNotify();
  }

  /// Stops recording and returns the final transcript, or `null` when idle,
  /// already transcribing, cancelled, or when an error occurs (stored in [error]).
  Future<String?> stop() async {
    final run = _activeRun;
    if (_disposed ||
        run == null ||
        _status == RoarDictationStatus.idle ||
        _status == RoarDictationStatus.transcribing) {
      return null;
    }

    if (_status == RoarDictationStatus.starting) {
      _cancelRun(run);
      return null;
    }

    final String stopHints;
    try {
      stopHints = _readHints();
    } catch (_) {
      _cancelRun(run);
      rethrow;
    }

    run.cancelLevelSub();
    run.inStop = true;
    _status = RoarDictationStatus.transcribing;
    _level = 0.0;
    _safeNotify();

    TranscribeResult? result;
    try {
      result = await _coordinator.enqueueNative<TranscribeResult?>(() {
        if (run.cancelled || _disposed) {
          return Future<TranscribeResult?>.value(null);
        }
        return _platform.stop(hints: stopHints.isEmpty ? null : stopHints);
      });
    } catch (e) {
      run.inStop = false;
      run.cancelTranscriptSub();
      _coordinator.release(run.leaseToken);
      if (!_isCurrentRun(run)) return null;
      _activeRun = null;
      _status = RoarDictationStatus.idle;
      _level = 0.0;
      _elapsedMs = 0;
      _committed = '';
      _partial = '';
      _error = RoarVoiceError.fromError(e, errorLines: _errorLines);
      _safeNotify();
      return null;
    }

    run.inStop = false;
    run.nativeStarted = false;
    run.cancelTranscriptSub();
    _coordinator.release(run.leaseToken);

    if (!_isCurrentRun(run)) return null;

    _activeRun = null;
    _status = RoarDictationStatus.idle;
    _level = 0.0;
    _elapsedMs = 0;

    if (result == null) {
      _committed = '';
      _partial = '';
      _safeNotify();
      return null;
    }

    final trimmed = result.text.trim();
    if (trimmed.isEmpty) {
      _committed = '';
      _partial = '';
      _error = RoarVoiceError.core(
        ErrorKind.input,
        _lineForCore(ErrorKind.input),
      );
      _safeNotify();
      return null;
    }

    if (!run.live) {
      _committed = '';
      _partial = '';
      _safeNotify();

      _onResult?.call(result);
      final post = _postProcess;
      return post != null ? post(trimmed, stopHints, result) : trimmed;
    }

    var finalText = trimmed;
    _committed = trimmed;
    _partial = '';
    try {
      _onResult?.call(result);
      final post = _postProcess;
      if (post != null) {
        finalText = post(trimmed, stopHints, result);
        if (!_disposed &&
            _activeRun == null &&
            _status == RoarDictationStatus.idle) {
          _committed = finalText;
        }
      }
    } finally {
      _safeNotify();
    }
    return finalText;
  }

  /// Cancels only this controller's own active start, recording, or transcription.
  void cancel() {
    if (_disposed) return;
    final run = _activeRun;
    if (run == null) return;
    _cancelRun(run);
  }

  @override
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _modelQuerySeq++;
    unawaited(_modelStateSub?.cancel());
    _modelStateSub = null;
    final run = _activeRun;
    if (run != null) {
      _cancelRun(run, notify: false);
    }
    super.dispose();
  }

  bool _isCurrentRun(_DictationRun run) =>
      !_disposed && !run.cancelled && identical(_activeRun, run);

  void _cancelRun(_DictationRun run, {bool notify = true}) {
    run.cancelled = true;
    run.cancelEventSubs();
    _coordinator.release(run.leaseToken);

    if (identical(_activeRun, run)) {
      _activeRun = null;
      _status = RoarDictationStatus.idle;
      _level = 0.0;
      _elapsedMs = 0;
      _committed = '';
      _partial = '';
    }

    if (run.inStop) {
      if (!run.nativeCancelQueued) {
        run.nativeCancelQueued = true;
        final abortFuture = _platform.cancel().catchError((Object _) {});
        _coordinator.awaitBeforeNext(abortFuture);
      }
    } else if (run.nativeQueued) {
      _scheduleNativeCancelFor(run);
    }

    if (notify) {
      _safeNotify();
    }
  }

  void _scheduleNativeCancelFor(_DictationRun run) {
    if (run.nativeCancelQueued) return;
    run.nativeCancelQueued = true;
    unawaited(
      _coordinator.enqueueNative<void>(() async {
        if (!run.nativeStarted) return;
        run.nativeStarted = false;
        try {
          await _platform.cancel();
        } catch (_) {
          // Best-effort cleanup of superseded native recording.
        }
      }),
    );
  }

  void _cleanupRunWithoutError(_DictationRun run) {
    run.cancelled = true;
    run.cancelEventSubs();
    _coordinator.release(run.leaseToken);
    if (identical(_activeRun, run)) {
      _activeRun = null;
      _status = RoarDictationStatus.idle;
      _level = 0.0;
      _elapsedMs = 0;
      _committed = '';
      _partial = '';
      _safeNotify();
    }
  }

  void _failStart(_DictationRun run, RoarVoiceError err) {
    run.cancelled = true;
    run.cancelEventSubs();
    _coordinator.release(run.leaseToken);
    if (identical(_activeRun, run)) {
      _activeRun = null;
      _status = RoarDictationStatus.idle;
      _level = 0.0;
      _elapsedMs = 0;
      _committed = '';
      _partial = '';
      _error = err;
      _safeNotify();
    }
  }

  void _subscribeModelState() {
    if (!isAvailable) return;
    _modelStateSub = _platform.modelStateStream.listen((state) {
      if (_disposed || state.model != _model) return;
      if (_modelState != state) {
        _modelState = state;
        _safeNotify();
      }
    }, onError: (Object _) {});
    unawaited(refreshModelState());
  }

  void _subscribeLevel(_DictationRun run) {
    run.cancelLevelSub();
    run.levelSub = _platform.levelStream.listen((event) {
      if (!_isCurrentRun(run)) return;
      _level = event.level;
      _elapsedMs = event.ms;
      _safeNotify();
    }, onError: (Object _) {});
  }

  void _subscribeTranscript(_DictationRun run) {
    run.cancelTranscriptSub();
    run.transcriptSub = _platform.transcriptStream.listen((event) {
      if (!_isCurrentRun(run)) return;
      if (_committed == event.committed && _partial == event.partial) return;
      _committed = event.committed;
      _partial = event.partial;
      _safeNotify();
    }, onError: (Object _) {});
  }

  String _readHints() {
    final fn = _hintsBuilder;
    if (fn != null) return fn();
    return _hints ?? '';
  }

  String _lineForCore(ErrorKind kind) {
    final custom = _errorLines?[kind.wireName];
    if (custom != null && custom.isNotEmpty) return custom;
    return roarErrorLines[kind]!;
  }

  String _lineForStore(ModelStoreErrorCode code) {
    final custom = _errorLines?[code.wireName];
    if (custom != null && custom.isNotEmpty) return custom;
    return roarModelStoreErrorLines[code]!;
  }

  void _safeNotify() {
    if (!_disposed) {
      notifyListeners();
    }
  }
}
