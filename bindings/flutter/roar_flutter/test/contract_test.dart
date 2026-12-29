import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:roar_flutter/roar_flutter.dart';

Set<String> _extractObjectConstants(String source, String objectName) {
  final objectPattern = RegExp(
    'object\\s+$objectName\\s*\\{([\\s\\S]*?)\\n\\s*\\}',
  );
  final match = objectPattern.firstMatch(source);
  expect(
    match,
    isNotNull,
    reason: 'Expected Kotlin object $objectName in RoarContract.kt',
  );
  final body = match!.group(1)!;
  final constPattern = RegExp(r'const\s+val\s+[A-Z0-9_]+\s*=\s*"([^"]+)"');
  return constPattern.allMatches(body).map((m) => m.group(1)!).toSet();
}

Map<String, String> _extractObjectConstMap(String source, String objectName) {
  final objectPattern = RegExp(
    'object\\s+$objectName\\s*\\{([\\s\\S]*?)\\n\\s*\\}',
  );
  final match = objectPattern.firstMatch(source);
  expect(match, isNotNull);
  final body = match!.group(1)!;
  final constPattern = RegExp(r'const\s+val\s+([A-Z0-9_]+)\s*=\s*"([^"]+)"');
  return {
    for (final m in constPattern.allMatches(body)) m.group(1)!: m.group(2)!,
  };
}

void main() {
  test(
    'Kotlin RoarContract.kt matches Dart channel, method, event, permission, and error contract',
    () {
      final contractFile = File(
        'android/src/main/kotlin/dev/azaeldrm/roar/flutter/RoarContract.kt',
      );
      final pluginFile = File(
        'android/src/main/kotlin/dev/azaeldrm/roar/flutter/RoarFlutterPlugin.kt',
      );
      expect(contractFile.existsSync(), isTrue);
      expect(pluginFile.existsSync(), isTrue);

      final contractSrc = contractFile.readAsStringSync();
      final pluginSrc = pluginFile.readAsStringSync();

      // 1. Channel names.
      expect(
        contractSrc,
        contains('METHOD_CHANNEL = "${RoarChannelContract.methodChannelName}"'),
      );
      expect(
        contractSrc,
        contains(
          'LEVEL_EVENT_CHANNEL = "${RoarChannelContract.levelEventChannelName}"',
        ),
      );
      expect(
        contractSrc,
        contains(
          'TRANSCRIPT_EVENT_CHANNEL = "${RoarChannelContract.transcriptEventChannelName}"',
        ),
      );
      expect(
        contractSrc,
        contains(
          'MODEL_STATE_EVENT_CHANNEL = "${RoarChannelContract.modelStateEventChannelName}"',
        ),
      );

      // 2. Method names (1-to-1 parity between Kotlin and Dart).
      final kotlinMethods = _extractObjectConstants(contractSrc, 'Methods');
      const dartMethods = <String>{
        RoarChannelContract.methodPrepareHexagonDsp,
        RoarChannelContract.methodGetVulkanCacheDir,
        RoarChannelContract.methodGetSupportedAbis,
        RoarChannelContract.methodGetEnvironment,
        RoarChannelContract.methodModels,
        RoarChannelContract.methodRegisteredModels,
        RoarChannelContract.methodNpuSupported,
        RoarChannelContract.methodGpuSupported,
        RoarChannelContract.methodVulkanSupported,
        RoarChannelContract.methodModelState,
        RoarChannelContract.methodDownloadModel,
        RoarChannelContract.methodSetMobileDataDownloads,
        RoarChannelContract.methodSetModelMirror,
        RoarChannelContract.methodDeleteModel,
        RoarChannelContract.methodRegisterModel,
        RoarChannelContract.methodUnregisterModel,
        RoarChannelContract.methodCheckMicrophonePermission,
        RoarChannelContract.methodRequestMicrophonePermission,
        RoarChannelContract.methodStart,
        RoarChannelContract.methodStop,
        RoarChannelContract.methodCancel,
        RoarChannelContract.methodTranscribeFile,
        RoarChannelContract.methodLoad,
        RoarChannelContract.methodUnload,
      };
      expect(kotlinMethods, equals(dartMethods));

      // Verify every method constant declared in RoarContract.Methods is dispatched in RoarFlutterPlugin.kt.
      final kotlinMethodConstNames = _extractObjectConstMap(
        contractSrc,
        'Methods',
      ).keys;
      for (final constName in kotlinMethodConstNames) {
        expect(
          pluginSrc,
          contains('RoarContract.Methods.$constName'),
          reason:
              'RoarFlutterPlugin.kt must handle RoarContract.Methods.$constName',
        );
      }

      // 3. Permission statuses.
      final kotlinPermissions = _extractObjectConstants(
        contractSrc,
        'PermissionStatus',
      );
      final dartPermissions = RoarMicrophonePermission.values
          .map((p) => p.wireName)
          .toSet();
      expect(kotlinPermissions, equals(dartPermissions));

      // 4. Error codes and default error copy completeness.
      final kotlinErrors = _extractObjectConstants(contractSrc, 'ErrorCodes');
      final dartErrors = RoarVoiceErrorCode.values
          .map((e) => e.wireName)
          .toSet();
      expect(kotlinErrors, equals(dartErrors));
      expect(
        roarVoiceErrorLines.keys.toSet(),
        equals(RoarVoiceErrorCode.values.toSet()),
      );
    },
  );
}
