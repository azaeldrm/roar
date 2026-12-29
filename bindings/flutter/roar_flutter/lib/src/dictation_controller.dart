import 'dart:async';

import 'package:flutter/foundation.dart';

import 'android_types.dart';
import 'roar_android_platform.dart';

/// Per-platform coordinator ensuring:
/// 1. At most one active UI dictation lease per [RoarAndroidPlatform], keyed by
///    a unique per-run token so an old run can never release a newer run's lease.
/// 2. Strict FIFO ordering of native `start`, `stop`, and `cancel` operations
///    across all controllers sharing a platform, so a new `start()` only reaches
///    native after any superseded `start()` has settled and been cancelled.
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

  /// Runs [action] on the platform's FIFO native operation queue.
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

  /// Joins an out-of-band abort (e.g. cancelling an in-flight `stop()`) onto
  /// the tail of the native queue so any subsequent `start()` waits for both
  /// the aborted `stop()` and the `cancel()` to settle.
  void awaitBeforeNext(Future<void> pending) {
    final prev = _nativeChain;
    _nativeChain = Future.wait<void>(<Future<void>>[
      prev,
      pending.catchError((Object _) {}),
    ]).then((_) {});
  }
}

/// Per-run state owned exclusively by one dictation attempt.
///
/// An old run may only cancel its own [levelSub], release its own [leaseToken],
/// and mutate controller state while it is still the controller's active run.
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

/// Stateful Flutter `ChangeNotifier` controller for on-device Android dictation.
///
/// Mirrors Expo's `useRoarDictation` + `createRecorder` lifecycle rules:
/// - Checks model readiness before prompting for microphone permission.
/// - Ignores [start] unless [status] is [RoarDictationStatus.idle].
/// - Calling [stop] while [RoarDictationStatus.starting] cancels cleanly and
///   returns `null`.
/// - Drops stale asynchronous responses from superseded or cancelled runs.
/// - [dispose] cancels only this controller's own recording and never calls
///   [notifyListeners] afterwards.
/// - Two controllers sharing a platform never steal or cancel each other's
///   recording, and native `start`/`stop`/`cancel` calls are serialized per
///   platform so a new `start` only reaches native after a superseded `start`
///   has settled and been cancelled.
/// - On platforms other than Android, reports [isAvailable] as `false` with a
///   clear [unavailableReason] instead of throwing `MissingPluginException`.
///
/// Note: Expo's Cohere spelling repair (`fixSpelling`) is not ported; supply
/// [postProcess] if you want custom transcript cleanup.
class RoarDictationController extends ChangeNotifier {
  /// Creates a [RoarDictationController] for [model].
  ///
  /// Pass either a static [hints] string or a dynamic [hintsBuilder] function
  /// evaluated at [start] and [stop] (if both are provided, [hintsBuilder] takes
  /// precedence).
  RoarDictationController({
    required String model,
    String? hints,
    String Function()? hintsBuilder,
    bool live = false,
    void Function(RoarHeard heard)? onHeard,
    String Function(String text, String hints, RoarHeard heard)? postProcess,
    Map<RoarVoiceErrorCode, String>? errorLines,
    Future<RoarMicrophonePermission> Function()? requestMicrophone,
    RoarAndroidPlatform? platform,
  }) : _model = model,
       _hints = hints,
       _hintsBuilder = hintsBuilder,
       _live = live,
       _onHeard = onHeard,
       _postProcess = postProcess,
       _errorLines = errorLines == null
           ? null
           : Map<RoarVoiceErrorCode, String>.unmodifiable(errorLines),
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
  void Function(RoarHeard heard)? _onHeard;
  String Function(String text, String hints, RoarHeard heard)? _postProcess;
  Map<RoarVoiceErrorCode, String>? _errorLines;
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
  ///
  /// Reset on [start] and [cancel]. Updates continue while [status] is
  /// [RoarDictationStatus.transcribing]. On a live run, [stop] sets this to
  /// the text it returns (after `postProcess`). `committed + partial`, joined
  /// as-is, is the text so far.
  String get committed => _committed;

  /// Tentative text for the active phrase during a live run (`""` when not live).
  ///
  /// May change or shrink. Reset on [start], [cancel], and [stop].
  String get partial => _partial;

  /// Last dictation or download error, or `null`.
  RoarVoiceError? get error => _error;

  /// Selected model ID (built-in catalog ID or registered custom model ID).
  String get model => _model;

  /// Latest download/readiness state for [model], or `null` when unavailable
  /// or not yet loaded.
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
  ///
  /// Changing [model] refreshes [modelState] for the new model.
  void updateOptions({
    String? model,
    String? hints,
    bool clearHints = false,
    String Function()? hintsBuilder,
    bool clearHintsBuilder = false,
    bool? live,
    void Function(RoarHeard heard)? onHeard,
    bool clearOnHeard = false,
    String Function(String text, String hints, RoarHeard heard)? postProcess,
    bool clearPostProcess = false,
    Map<RoarVoiceErrorCode, String>? errorLines,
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

    if (clearOnHeard) {
      _onHeard = null;
    } else if (onHeard != null) {
      _onHeard = onHeard;
    }

    if (clearPostProcess) {
      _postProcess = null;
    } else if (postProcess != null) {
      _postProcess = postProcess;
    }

    if (clearErrorLines) {
      _errorLines = null;
    } else if (errorLines != null) {
      _errorLines = Map<RoarVoiceErrorCode, String>.unmodifiable(errorLines);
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
      _error = RoarVoiceError(
        RoarVoiceErrorCode.noContext,
        _lineFor(RoarVoiceErrorCode.noContext),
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
  ///
  /// Ignored unless [status] is [RoarDictationStatus.idle]. Checks that [model]
  /// is ready before requesting microphone permission. Never steals an active
  /// recording owned by another controller. If `hintsBuilder` throws, state and
  /// lease are cleaned up before rethrowing the caller's error.
  Future<void> start() async {
    if (_disposed || _status != RoarDictationStatus.idle) return;

    if (!isAvailable) {
      _error = RoarVoiceError(
        RoarVoiceErrorCode.noContext,
        _lineFor(RoarVoiceErrorCode.noContext),
      );
      _safeNotify();
      return;
    }

    final useLive = _live;
    final run = _DictationRun(id: ++_nextRunId, live: useLive);
    if (!_coordinator.tryAcquire(run.leaseToken)) {
      _error = RoarVoiceError(
        RoarVoiceErrorCode.mic,
        _lineFor(RoarVoiceErrorCode.mic),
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
        RoarVoiceError(
          RoarVoiceErrorCode.noModel,
          _lineFor(RoarVoiceErrorCode.noModel),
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
        RoarVoiceError(
          RoarVoiceErrorCode.permission,
          _lineFor(RoarVoiceErrorCode.permission),
        ),
      );
      return;
    }

    // 3. Evaluate caller hints before starting native recording; clean up if app code throws.
    final String startHints;
    try {
      startHints = _readHints();
    } catch (_) {
      _cleanupRunWithoutError(run);
      rethrow;
    }

    if (!_isCurrentRun(run)) return;

    // 4. Enqueue native start() in FIFO order; subscribe levels only when this run reaches native.
    run.nativeQueued = true;

    try {
      await _coordinator.enqueueNative<void>(() async {
        // If this run was cancelled before reaching the front of the native queue,
        // skip calling native start() entirely.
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
      // Only clean up THIS run's resources; never touch a newer run.
      run.cancelEventSubs();
      _coordinator.release(run.leaseToken);
      if (!_isCurrentRun(run)) return;
      _failStart(run, RoarVoiceError.fromError(e, errorLines: _errorLines));
      return;
    }

    if (!_isCurrentRun(run)) {
      // Superseded while native start() was in flight. Cancel only this run's
      // own event subs and release only its own token; cleanup cancel was already
      // queued behind start() on _coordinator (or queue one now if somehow not).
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
  ///
  /// Calling [stop] while [status] is [RoarDictationStatus.starting] cancels
  /// the start cleanly and returns `null`. If `hintsBuilder` throws, the active
  /// recording is cancelled, state and lease are cleaned up, and the error is
  /// rethrown to the caller.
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

    // Evaluate caller hints before entering transcribing; if app code throws,
    // cancel the active recording so the mic never stays open and rethrow.
    final String stopHints;
    try {
      stopHints = _readHints();
    } catch (_) {
      _cancelRun(run);
      rethrow;
    }

    // Stop level updates immediately; keep transcript updates alive until
    // native stop() settles so live text does not freeze during transcribing.
    run.cancelLevelSub();
    run.inStop = true;
    _status = RoarDictationStatus.transcribing;
    _level = 0.0;
    _safeNotify();

    RoarHeard? heard;
    try {
      heard = await _coordinator.enqueueNative<RoarHeard?>(() {
        if (run.cancelled || _disposed) return Future<RoarHeard?>.value(null);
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

    if (heard == null) {
      _committed = '';
      _partial = '';
      _safeNotify();
      return null;
    }

    final trimmed = heard.text.trim();
    if (trimmed.isEmpty) {
      _committed = '';
      _partial = '';
      _error = RoarVoiceError(
        RoarVoiceErrorCode.silent,
        _lineFor(RoarVoiceErrorCode.silent),
      );
      _safeNotify();
      return null;
    }

    if (!run.live) {
      _committed = '';
      _partial = '';
      _safeNotify();

      // Run consumer callbacks outside native error handling so app bugs are
      // never disguised as transcription failures.
      _onHeard?.call(heard);
      final post = _postProcess;
      return post != null ? post(trimmed, stopHints, heard) : trimmed;
    }

    // Live run: clear partial and settle committed before running app callbacks
    // so an exception in onHeard/postProcess still leaves the controller idle
    // and notifies listeners. Notify in finally so observers see the final
    // post-processed text without an intermediate flash.
    var finalText = trimmed;
    _committed = trimmed;
    _partial = '';
    try {
      _onHeard?.call(heard);
      final post = _postProcess;
      if (post != null) {
        finalText = post(trimmed, stopHints, heard);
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
  ///
  /// Updates UI state to [RoarDictationStatus.idle] immediately while ordering
  /// native cleanup before any subsequent `start()`.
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
      // Abort an in-flight native stop() immediately (cannot wait behind stop()
      // on the chain) and ensure any later start() waits for this cancel too.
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
        // Only invoke native cancel if this run actually started natively;
        // if start() failed or was skipped before calling native, nothing to cancel.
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

  String _lineFor(RoarVoiceErrorCode code) {
    final custom = _errorLines?[code];
    if (custom != null && custom.isNotEmpty) return custom;
    return roarVoiceErrorLines[code]!;
  }

  void _safeNotify() {
    if (!_disposed) {
      notifyListeners();
    }
  }
}
