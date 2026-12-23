import 'dart:async';

import 'package:flutter/foundation.dart';

import 'android_types.dart';
import 'dictation_controller.dart';
import 'roar_android_platform.dart';

/// Tracks every built-in catalog model's live download/readiness state on
/// Android, mirroring Expo's `useModelStates`.
///
/// Ignores download events for custom registered models so [states] keys stay
/// strictly the built-in catalog IDs. On non-Android platforms, reports
/// [isAvailable] as `false` and [states] as `null` without throwing
/// `MissingPluginException`.
class RoarModelStatesController extends ChangeNotifier {
  /// Creates a [RoarModelStatesController].
  ///
  /// When [allowMobileData] is provided, subscribes to model state events
  /// BEFORE syncing the mobile-data setting so resumed downloads never miss
  /// state transitions.
  RoarModelStatesController({
    bool? allowMobileData,
    RoarAndroidPlatform? platform,
  }) : _platform = platform ?? RoarAndroidPlatform.instance {
    _init(allowMobileData: allowMobileData);
  }

  final RoarAndroidPlatform _platform;

  Map<String, RoarModelState>? _states;
  Set<String> _catalogIds = const <String>{};
  bool _loading = false;
  RoarVoiceError? _error;
  bool _disposed = false;
  int _refreshSeq = 0;

  StreamSubscription<RoarModelState>? _sub;

  /// Whether Android model management is available on this platform.
  bool get isAvailable => _platform.isAvailable;

  /// Human-readable explanation when [isAvailable] is `false`, else `null`.
  String? get unavailableReason =>
      isAvailable ? null : roarAndroidUnavailableMessage;

  /// Unmodifiable snapshot of built-in catalog model states, or `null` when
  /// unavailable or before the initial snapshot completes.
  Map<String, RoarModelState>? get states => _states == null
      ? null
      : Map<String, RoarModelState>.unmodifiable(_states!);

  /// Whether the initial or manual refresh is in progress.
  bool get isLoading => _loading;

  /// Last error encountered by a refresh, download, or delete call.
  RoarVoiceError? get error => _error;

  /// Whether [dispose] has been called.
  bool get isDisposed => _disposed;

  void _init({bool? allowMobileData}) {
    if (!isAvailable) return;

    // Subscribe BEFORE syncing allowMobileData so resumed downloads never drop events.
    _sub = _platform.modelStateStream.listen((event) {
      if (_disposed) return;
      if (!_catalogIds.contains(event.model)) return;
      final current = _states;
      if (current == null) return;
      if (current[event.model] == event) return;
      _states = <String, RoarModelState>{...current, event.model: event};
      _safeNotify();
    }, onError: (Object _) {});

    unawaited(_bootstrap(allowMobileData: allowMobileData));
  }

  Future<void> _bootstrap({bool? allowMobileData}) async {
    await refresh();
    if (_disposed || allowMobileData == null) return;
    await setAllowMobileData(allowMobileData);
  }

  /// Refreshes all built-in catalog model states from the Android plugin.
  Future<void> refresh() async {
    if (_disposed || !isAvailable) return;
    final seq = ++_refreshSeq;
    _loading = true;
    _safeNotify();

    try {
      final ids = await _platform.models();
      if (_disposed || seq != _refreshSeq) return;
      _catalogIds = Set<String>.unmodifiable(ids);
      final next = <String, RoarModelState>{};
      for (final id in ids) {
        final state = await _platform.modelState(id);
        if (_disposed || seq != _refreshSeq) return;
        next[id] = state;
      }
      _states = next;
      _error = null;
      _loading = false;
      _safeNotify();
    } catch (e) {
      if (_disposed || seq != _refreshSeq) return;
      _error = RoarVoiceError.fromError(e);
      _loading = false;
      _safeNotify();
    }
  }

  /// Updates whether downloads may run over metered mobile data.
  Future<void> setAllowMobileData(bool allow) async {
    if (_disposed || !isAvailable) return;
    try {
      await _platform.setMobileDataDownloads(allow);
    } catch (e) {
      if (_disposed) return;
      _error = RoarVoiceError.fromError(e);
      _safeNotify();
    }
  }

  /// Starts or resumes downloading [model].
  Future<void> download(
    String model, {
    bool mobileData = false,
    String? url,
    String? sha256,
  }) async {
    if (_disposed) return;
    if (!isAvailable) {
      _error = RoarVoiceError(
        RoarVoiceErrorCode.noContext,
        roarVoiceErrorLines[RoarVoiceErrorCode.noContext]!,
      );
      _safeNotify();
      return;
    }
    try {
      await _platform.downloadModel(
        model,
        options: RoarDownloadOptions(
          mobileData: mobileData,
          url: url,
          sha256: sha256,
        ),
      );
    } catch (e) {
      if (_disposed) return;
      _error = RoarVoiceError.fromError(e);
      _safeNotify();
    }
  }

  /// Deletes [model]'s downloaded or partial files and refreshes its state.
  Future<void> deleteModel(String model) async {
    if (_disposed) return;
    if (!isAvailable) {
      _error = RoarVoiceError(
        RoarVoiceErrorCode.noContext,
        roarVoiceErrorLines[RoarVoiceErrorCode.noContext]!,
      );
      _safeNotify();
      return;
    }
    try {
      await _platform.deleteModel(model);
      if (_disposed) return;
      await refresh();
    } catch (e) {
      if (_disposed) return;
      _error = RoarVoiceError.fromError(e);
      _safeNotify();
    }
  }

  @override
  void dispose() {
    if (_disposed) return;
    _disposed = true;
    _refreshSeq++;
    unawaited(_sub?.cancel());
    _sub = null;
    super.dispose();
  }

  void _safeNotify() {
    if (!_disposed) {
      notifyListeners();
    }
  }
}
