import 'dart:convert';
import 'dart:io';

import 'package:roar_dart/roar_dart.dart';
import 'package:test/test.dart';

void main() {
  late Map<String, Object?> golden;

  setUpAll(() {
    final file = File('test/fixtures/hints-golden.json');
    expect(
      file.existsSync(),
      isTrue,
      reason: 'test/fixtures/hints-golden.json must exist',
    );
    golden = jsonDecode(file.readAsStringSync()) as Map<String, Object?>;
  });

  test('hintBudget matches golden constant', () {
    expect(hintBudget, equals(golden['hintBudget']));
    expect(hintBudget, equals(200));
  });

  test('buildHints keeps exact public signature', () {
    const String Function({
      List<String> priority,
      List<String> machines,
      List<String> names,
      List<String> terms,
      String? folder,
      List<String> recent,
      int budget,
    })
    fn = buildHints;

    final out = fn(
      priority: const ['RoarVoice'],
      machines: const ['homelab'],
      names: const ['immich'],
      terms: const ['OpenCL'],
      folder: '/workspace/code/roar/',
      recent: const ['check npu_encoder.cpp'],
      budget: 200,
    );
    expect(
      out,
      equals('npu_encoder.cpp, OpenCL, immich, roar, homelab, RoarVoice'),
    );
  });

  test('tokensIn matches all golden cases', () {
    final cases = (golden['tokensIn'] as List<Object?>)
        .cast<Map<String, Object?>>();
    expect(cases, isNotEmpty);
    for (var i = 0; i < cases.length; i++) {
      final c = cases[i];
      final input = c['input'] as String;
      final want = c['want'] as int;
      expect(
        tokensIn(input),
        equals(want),
        reason: 'tokensIn case #$i failed for input=$input',
      );
    }
  });

  test('techWords matches all golden cases', () {
    final cases = (golden['techWords'] as List<Object?>)
        .cast<Map<String, Object?>>();
    expect(cases, isNotEmpty);
    for (var i = 0; i < cases.length; i++) {
      final c = cases[i];
      final input = (c['input'] as List<Object?>).cast<String>();
      final want = (c['want'] as List<Object?>).cast<String>();
      expect(
        techWords(input),
        equals(want),
        reason: 'techWords case #$i failed',
      );
    }
  });

  test('buildHints matches all golden cases', () {
    final cases = (golden['buildHints'] as List<Object?>)
        .cast<Map<String, Object?>>();
    expect(cases, isNotEmpty);
    for (var i = 0; i < cases.length; i++) {
      final c = cases[i];
      final input = c['input'] as Map<String, Object?>;
      final want = c['want'] as String;
      final actual = buildHints(
        priority:
            (input['priority'] as List<Object?>?)?.cast<String>() ?? const [],
        machines:
            (input['machines'] as List<Object?>?)?.cast<String>() ?? const [],
        names: (input['names'] as List<Object?>?)?.cast<String>() ?? const [],
        terms: (input['terms'] as List<Object?>?)?.cast<String>() ?? const [],
        folder: input['folder'] as String?,
        recent: (input['recent'] as List<Object?>?)?.cast<String>() ?? const [],
        budget: (input['budget'] as int?) ?? hintBudget,
      );
      expect(
        actual,
        equals(want),
        reason: 'buildHints case #$i failed for input=$input',
      );
    }
  });
}
