import 'dart:io';

import 'package:test/test.dart';

final RegExp _dartFence = RegExp(r'```dart\r?\n([\s\S]*?)```');

void main() {
  test(
    'every Dart code block in README.md compiles cleanly under dart analyze --fatal-infos',
    timeout: const Timeout(Duration(minutes: 2)),
    () async {
      final readme = await File('README.md').readAsString();
      final matches = _dartFence.allMatches(readme).toList();
      expect(matches.length, greaterThanOrEqualTo(8));

      final packageRoot = Directory.current.path;
      final tempDir = await Directory.systemTemp.createTemp(
        'roar_readme_snippets_',
      );
      try {
        // Point snippets at the local roar_dart package so dart analyze resolves imports.
        await File('${tempDir.path}/pubspec.yaml').writeAsString('''
name: readme_snippets_check
environment:
  sdk: ^3.10.0
dependencies:
  roar_dart:
    path: $packageRoot
dev_dependencies:
  lints: ^6.0.0
''');
        await File('${tempDir.path}/analysis_options.yaml').writeAsString('''
include: package:lints/recommended.yaml
analyzer:
  language:
    strict-casts: true
    strict-inference: true
    strict-raw-types: true
''');
        await Directory('${tempDir.path}/lib').create();

        for (var i = 0; i < matches.length; i++) {
          final code = matches[i].group(1)!;
          await File('${tempDir.path}/lib/snippet_$i.dart').writeAsString(code);
        }

        final pubGet = await Process.run(
          Platform.resolvedExecutable,
          ['pub', 'get', '--offline'],
          workingDirectory: tempDir.path,
          environment: Platform.environment,
        );
        expect(
          pubGet.exitCode,
          equals(0),
          reason: 'pub get failed:\n${pubGet.stdout}\n${pubGet.stderr}',
        );

        final analyze = await Process.run(
          Platform.resolvedExecutable,
          ['analyze', '--fatal-infos'],
          workingDirectory: tempDir.path,
          environment: Platform.environment,
        );
        expect(
          analyze.exitCode,
          equals(0),
          reason:
              'README Dart snippets failed analyze:\n'
              '${analyze.stdout}\n${analyze.stderr}',
        );
      } finally {
        if (await tempDir.exists()) {
          await tempDir.delete(recursive: true);
        }
      }
    },
  );
}
