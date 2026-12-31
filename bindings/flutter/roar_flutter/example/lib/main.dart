import 'package:flutter/widgets.dart';
import 'package:roar_flutter/roar_flutter.dart';

void main() {
  runApp(const RoarExampleApp());
}

/// Example app demonstrating `RoarDictationBuilder` and `RoarDictationController`.
class RoarExampleApp extends StatelessWidget {
  /// Creates a [RoarExampleApp].
  const RoarExampleApp({super.key, this.platform});

  /// Optional platform override for tests.
  final RoarAndroidPlatform? platform;

  @override
  Widget build(BuildContext context) {
    return WidgetsApp(
      title: 'Roar Flutter Example',
      color: const Color(0xFF0F172A),
      home: RoarDictationScreen(platform: platform),
      pageRouteBuilder: <T>(RouteSettings settings, WidgetBuilder builder) {
        return PageRouteBuilder<T>(
          settings: settings,
          pageBuilder: (context, _, _) => builder(context),
        );
      },
    );
  }
}

/// Dictation screen using [RoarDictationBuilder]: model download, mic button,
/// live level bar, and UI-only transcript display.
class RoarDictationScreen extends StatefulWidget {
  /// Creates a [RoarDictationScreen].
  const RoarDictationScreen({super.key, this.platform});

  /// Optional platform override for tests.
  final RoarAndroidPlatform? platform;

  @override
  State<RoarDictationScreen> createState() => _RoarDictationScreenState();
}

class _RoarDictationScreenState extends State<RoarDictationScreen> {
  String _transcript = '';
  String _lastRouteSummary = '';

  String _modelStateLabel(RoarModelState? state) {
    if (state == null) return 'Checking model...';
    switch (state.status) {
      case RoarModelStatus.ready:
        return 'Model ready';
      case RoarModelStatus.downloading:
        return 'Downloading ${state.percent}%';
      case RoarModelStatus.waiting:
        return 'Waiting for Wi-Fi';
      case RoarModelStatus.paused:
        return 'Paused (${state.percent}%)';
      case RoarModelStatus.failed:
        final why = state.problem?.wireName ?? 'error';
        return 'Download failed ($why)';
      case RoarModelStatus.absent:
        return 'Not downloaded';
    }
  }

  Widget _button({
    required String label,
    required VoidCallback? onTap,
    Color activeColor = const Color(0xFF0284C7),
  }) {
    return GestureDetector(
      onTap: onTap,
      child: Container(
        padding: const EdgeInsets.symmetric(horizontal: 16, vertical: 12),
        decoration: BoxDecoration(
          color: onTap != null ? activeColor : const Color(0xFF475569),
          borderRadius: BorderRadius.circular(8),
        ),
        child: Text(
          label,
          style: const TextStyle(
            color: Color(0xFFFFFFFF),
            fontSize: 15,
            fontWeight: FontWeight.w600,
          ),
        ),
      ),
    );
  }

  Widget _levelMeter(double level, int elapsedMs) {
    final clamped = level.clamp(0.0, 1.0);
    final seconds = (elapsedMs / 1000).toStringAsFixed(1);
    return Column(
      crossAxisAlignment: CrossAxisAlignment.start,
      children: [
        Text(
          'Level: ${(clamped * 100).round()}%  |  ${seconds}s',
          style: const TextStyle(color: Color(0xFFCBD5E1), fontSize: 13),
        ),
        const SizedBox(height: 6),
        Container(
          height: 12,
          width: double.infinity,
          decoration: BoxDecoration(
            color: const Color(0xFF1E293B),
            borderRadius: BorderRadius.circular(6),
            border: Border.all(color: const Color(0xFF334155)),
          ),
          child: FractionallySizedBox(
            alignment: Alignment.centerLeft,
            widthFactor: clamped,
            child: Container(
              decoration: BoxDecoration(
                color: const Color(0xFF38BDF8),
                borderRadius: BorderRadius.circular(5),
              ),
            ),
          ),
        ),
      ],
    );
  }

  @override
  Widget build(BuildContext context) {
    return Container(
      color: const Color(0xFF0F172A),
      child: SafeArea(
        child: RoarDictationBuilder(
          model: 'whisperSmall',
          platform: widget.platform,
          onResult: (result) {
            if (!mounted) return;
            setState(() {
              _lastRouteSummary =
                  'whisperSmall on ${result.routeDetail} (${result.totalMs.round()} ms)';
            });
          },
          builder: (context, controller) {
            final state = controller.modelState;
            final isReady = state?.isReady ?? false;
            final isActive = controller.status != RoarDictationStatus.idle;

            final micLabel = switch (controller.status) {
              RoarDictationStatus.idle => 'Start Dictation',
              RoarDictationStatus.starting => 'Starting... (Tap to Cancel)',
              RoarDictationStatus.recording => 'Stop Dictation',
              RoarDictationStatus.transcribing => 'Transcribing...',
            };

            return ListView(
              padding: const EdgeInsets.all(20),
              children: [
                const Text(
                  'Roar Dictation',
                  style: TextStyle(
                    color: Color(0xFFFFFFFF),
                    fontSize: 22,
                    fontWeight: FontWeight.bold,
                  ),
                ),
                const SizedBox(height: 12),
                if (!controller.isAvailable) ...[
                  Container(
                    padding: const EdgeInsets.all(12),
                    decoration: BoxDecoration(
                      color: const Color(0xFF1E293B),
                      borderRadius: BorderRadius.circular(8),
                      border: Border.all(color: const Color(0xFF475569)),
                    ),
                    child: Text(
                      controller.unavailableReason ??
                          roarAndroidUnavailableMessage,
                      style: const TextStyle(
                        color: Color(0xFFE2E8F0),
                        fontSize: 14,
                      ),
                    ),
                  ),
                  const SizedBox(height: 16),
                ],
                Text(
                  'Model: ${controller.model} — ${_modelStateLabel(state)}',
                  style: const TextStyle(
                    color: Color(0xFFE2E8F0),
                    fontSize: 15,
                  ),
                ),
                const SizedBox(height: 12),
                Wrap(
                  spacing: 10,
                  runSpacing: 10,
                  children: [
                    if (controller.isAvailable && !isReady)
                      _button(
                        label: 'Download Model',
                        onTap: state?.status == RoarModelStatus.downloading
                            ? null
                            : () => controller.download(),
                        activeColor: const Color(0xFF0D9488),
                      ),
                    _button(
                      label: micLabel,
                      onTap:
                          !controller.isAvailable ||
                              controller.status ==
                                  RoarDictationStatus.transcribing
                          ? null
                          : () async {
                              if (controller.status ==
                                  RoarDictationStatus.idle) {
                                await controller.start();
                              } else {
                                final said = await controller.stop();
                                if (said != null && mounted) {
                                  setState(() => _transcript = said);
                                }
                              }
                            },
                    ),
                    if (isActive)
                      _button(
                        label: 'Cancel',
                        onTap: controller.cancel,
                        activeColor: const Color(0xFFDC2626),
                      ),
                  ],
                ),
                const SizedBox(height: 18),
                _levelMeter(controller.level, controller.elapsedMs),
                if (controller.error != null) ...[
                  const SizedBox(height: 14),
                  Text(
                    controller.error!.message,
                    style: const TextStyle(
                      color: Color(0xFFFCA5A5),
                      fontSize: 14,
                    ),
                  ),
                ],
                if (_lastRouteSummary.isNotEmpty) ...[
                  const SizedBox(height: 14),
                  Text(
                    _lastRouteSummary,
                    style: const TextStyle(
                      color: Color(0xFF94A3B8),
                      fontSize: 13,
                    ),
                  ),
                ],
                const SizedBox(height: 18),
                Container(
                  constraints: const BoxConstraints(minHeight: 100),
                  padding: const EdgeInsets.all(14),
                  decoration: BoxDecoration(
                    color: const Color(0xFF1E293B),
                    borderRadius: BorderRadius.circular(8),
                    border: Border.all(color: const Color(0xFF334155)),
                  ),
                  child: Text(
                    _transcript.isEmpty
                        ? 'Your transcript will appear here.'
                        : _transcript,
                    style: const TextStyle(
                      color: Color(0xFFF8FAFC),
                      fontSize: 15,
                    ),
                  ),
                ),
              ],
            );
          },
        ),
      ),
    );
  }
}
