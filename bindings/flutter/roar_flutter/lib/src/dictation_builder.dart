import 'package:flutter/widgets.dart';

import 'android_types.dart';
import 'dictation_controller.dart';
import 'roar_android_platform.dart';

/// Builder widget that connects a [RoarDictationController] to the widget tree.
///
/// Provide either:
/// - [model] (plus optional dictation options) so the widget creates, updates,
///   and disposes its own [RoarDictationController], OR
/// - an existing [controller] managed by the caller (never disposed by this
///   widget).
class RoarDictationBuilder extends StatefulWidget {
  /// Creates a [RoarDictationBuilder].
  const RoarDictationBuilder({
    super.key,
    this.model,
    this.hints,
    this.hintsBuilder,
    this.live = false,
    this.onHeard,
    this.postProcess,
    this.errorLines,
    this.requestMicrophone,
    this.platform,
    this.controller,
    required this.builder,
  }) : assert(
         (controller != null) != (model != null),
         'Provide either controller or model, not both.',
       );

  /// Model ID used when this widget owns its own controller.
  final String? model;

  /// Optional static vocabulary hints (owned-controller mode).
  final String? hints;

  /// Optional dynamic vocabulary hints callback (owned-controller mode).
  final String Function()? hintsBuilder;

  /// Enables opt-in live `{committed, partial}` transcript updates (owned-controller mode).
  final bool live;

  /// Callback invoked with metadata after a non-empty transcription (owned-controller mode).
  final void Function(RoarHeard heard)? onHeard;

  /// Optional transcript post-processor (owned-controller mode).
  final String Function(String text, String hints, RoarHeard heard)?
  postProcess;

  /// Optional custom user-facing error lines (owned-controller mode).
  final Map<RoarVoiceErrorCode, String>? errorLines;

  /// Optional custom microphone permission requester (owned-controller mode).
  final Future<RoarMicrophonePermission> Function()? requestMicrophone;

  /// Optional platform override (owned-controller mode).
  final RoarAndroidPlatform? platform;

  /// Caller-managed controller (when provided, this widget will not dispose it).
  final RoarDictationController? controller;

  /// Rebuilds whenever the controller notifies listeners.
  final Widget Function(
    BuildContext context,
    RoarDictationController controller,
  )
  builder;

  @override
  State<RoarDictationBuilder> createState() => _RoarDictationBuilderState();
}

class _RoarDictationBuilderState extends State<RoarDictationBuilder> {
  RoarDictationController? _ownedController;

  RoarDictationController get _activeController =>
      widget.controller ?? _ownedController!;

  @override
  void initState() {
    super.initState();
    if (widget.controller == null) {
      _ownedController = _createOwnedController();
    }
  }

  RoarDictationController _createOwnedController() {
    return RoarDictationController(
      model: widget.model!,
      hints: widget.hints,
      hintsBuilder: widget.hintsBuilder,
      live: widget.live,
      onHeard: widget.onHeard,
      postProcess: widget.postProcess,
      errorLines: widget.errorLines,
      requestMicrophone: widget.requestMicrophone,
      platform: widget.platform,
    );
  }

  @override
  void didUpdateWidget(covariant RoarDictationBuilder oldWidget) {
    super.didUpdateWidget(oldWidget);

    if (widget.controller != null) {
      // Switched from owned to external controller.
      if (_ownedController != null) {
        _ownedController!.dispose();
        _ownedController = null;
      }
      return;
    }

    // Owned controller mode.
    if (_ownedController == null || widget.platform != oldWidget.platform) {
      _ownedController?.dispose();
      _ownedController = _createOwnedController();
      return;
    }

    _ownedController!.updateOptions(
      model: widget.model,
      hints: widget.hints,
      clearHints: widget.hints == null && oldWidget.hints != null,
      hintsBuilder: widget.hintsBuilder,
      clearHintsBuilder:
          widget.hintsBuilder == null && oldWidget.hintsBuilder != null,
      live: widget.live,
      onHeard: widget.onHeard,
      clearOnHeard: widget.onHeard == null && oldWidget.onHeard != null,
      postProcess: widget.postProcess,
      clearPostProcess:
          widget.postProcess == null && oldWidget.postProcess != null,
      errorLines: widget.errorLines,
      clearErrorLines:
          widget.errorLines == null && oldWidget.errorLines != null,
      requestMicrophone: widget.requestMicrophone,
      clearRequestMicrophone:
          widget.requestMicrophone == null &&
          oldWidget.requestMicrophone != null,
    );
  }

  @override
  void dispose() {
    _ownedController?.dispose();
    _ownedController = null;
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    final controller = _activeController;
    return ListenableBuilder(
      listenable: controller,
      builder: (context, _) => widget.builder(context, controller),
    );
  }
}
