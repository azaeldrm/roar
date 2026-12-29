import 'dart:io';

import 'package:code_assets/code_assets.dart';
import 'package:hooks/hooks.dart';
import 'package:logging/logging.dart';
import 'package:native_toolchain_c/native_toolchain_c.dart';

void main(List<String> args) async {
  await build(args, (input, output) async {
    if (!input.config.buildCodeAssets) {
      return;
    }

    final logger = Logger.detached('roar_dart_hook')
      ..level = Level.WARNING
      ..onRecord.listen((record) {
        stderr.writeln(
          '[roar_dart hook] ${record.level.name}: ${record.message}',
        );
      });

    final targetOS = input.config.code.targetOS;
    final builder = CBuilder.library(
      name: 'roar_dart_log',
      assetName: 'src/log_shim.dart',
      sources: ['src/roar_dart_log.c'],
      includes: ['src'],
      libraries: [if (targetOS == OS.linux) 'pthread'],
    );

    try {
      await builder.run(input: input, output: output, logger: logger);
    } on ProcessException catch (e) {
      // Allow roar_dart to work without a C compiler: everything except
      // setLogCallback works without the native log shim.
      logger.warning(
        'Skipping optional roar_dart_log shim because a C compiler could not '
        'be executed ($e). All APIs except setLogCallback remain available.',
      );
    } catch (e) {
      if (e.runtimeType.toString() == 'ToolError') {
        logger.warning(
          'Skipping optional roar_dart_log shim because no C compiler was '
          'found ($e). All APIs except setLogCallback remain available.',
        );
        return;
      }
      rethrow;
    }
  });
}
