/// Default token budget for [buildHints].
///
/// Whisper's prompt holds 223 tokens; hints stay comfortably under that limit
/// using a conservative token estimator.
const int hintBudget = 200;

final RegExp _tokenPattern = RegExp(
  r'[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d|[^\sA-Za-z\d]',
);
final RegExp _startsAsciiLetter = RegExp(r'^[A-Za-z]');
final RegExp _wordPattern = RegExp(r'[~./\w@:+-]*\w[\w./@:+-]*');
final RegExp _trimEdgePunct = RegExp(r'^[./:]+|[.:]+$');
final RegExp _allDigits = RegExp(r'^\d+$');
final RegExp _httpPrefix = RegExp(r'^https?:');
final RegExp _techPunct = RegExp(r'[./_@-]');
final RegExp _camelTransition = RegExp(r'[a-z][A-Z]');
final RegExp _hasDigit = RegExp(r'\d');
final RegExp _hasLetter = RegExp(r'[a-z]', caseSensitive: false);
final RegExp _allCaps = RegExp(r'^[A-Z]{2,}$');
final RegExp _controlTokens = RegExp(r'<\|?|\|?>');
final RegExp _trailingSlashes = RegExp(r'/+$');

const Set<String> _stopWords = {
  'the',
  'and',
  'for',
  'that',
  'this',
  'with',
  'from',
  'have',
  'will',
  'your',
  'you',
  'are',
  'was',
  'were',
  'what',
  'when',
  'where',
  'which',
  'while',
  'would',
  'could',
  'should',
  'there',
  'their',
  'them',
  'then',
  'than',
  'into',
  'about',
  'after',
  'before',
  'because',
  'just',
  'like',
  'only',
  'also',
  'some',
  'more',
  'most',
  'other',
  'been',
  'being',
  'does',
  'done',
  'here',
  'make',
  'made',
  'over',
  'such',
  'very',
  'want',
  'need',
  'sure',
  'okay',
  'yes',
  'not',
  'can',
  'its',
  "it's",
};

/// Conservative token count for Whisper's byte-pair tokenizer.
///
/// Each run of ASCII letters counts as 1 token per 3 letters (splitting on
/// camelCase transitions), and each digit or other non-whitespace symbol counts
/// as 1 token. Operates on UTF-16 code units, matching the TypeScript reference.
int tokensIn(String text) {
  var count = 0;
  for (final match in _tokenPattern.allMatches(text)) {
    final token = match.group(0)!;
    count += _startsAsciiLetter.hasMatch(token) ? (token.length + 2) ~/ 3 : 1;
  }
  return count;
}

/// Extracts domain-specific identifiers (filenames, commands, flags,
/// camelCase/snake_case symbols, acronyms, mixed alphanumeric tokens) from
/// [texts], newest first. Plain English words are omitted.
List<String> techWords(List<String> texts) {
  final seen = <String>{};
  final out = <String>[];
  for (var t = texts.length - 1; t >= 0; t--) {
    final matches = _wordPattern.allMatches(texts[t]).toList();
    for (var i = matches.length - 1; i >= 0; i--) {
      var w = matches[i].group(0)!.replaceAll(_trimEdgePunct, '');
      if (w.length < 3 ||
          w.length > 40 ||
          _allDigits.hasMatch(w) ||
          _httpPrefix.hasMatch(w)) {
        continue;
      }
      final isTech =
          _techPunct.hasMatch(w) ||
          _camelTransition.hasMatch(w) ||
          (_hasDigit.hasMatch(w) && _hasLetter.hasMatch(w)) ||
          _allCaps.hasMatch(w);
      if (!isTech || _stopWords.contains(w.toLowerCase())) {
        continue;
      }
      var leaf = w;
      if (w.contains('/')) {
        final parts = w.split('/').where((s) => s.isNotEmpty).toList();
        if (parts.isNotEmpty) {
          leaf = parts.last;
        }
      }
      final key = leaf.toLowerCase();
      if (leaf.length < 3 || seen.contains(key)) {
        continue;
      }
      seen.add(key);
      out.add(leaf);
    }
  }
  return out;
}

String _cleanHint(String s) => s.replaceAll(_controlTokens, '').trim();

/// Builds a `", "`-separated prompt / vocabulary hint string for one dictation,
/// ordered **most important last** (over its token budget, Whisper keeps the
/// tail of the prompt):
/// `recent` technical words -> `names` / `terms` -> `folder` leaf -> `priority` / `machines`.
///
/// Trims entries to fit within [budget] tokens (least important dropped first)
/// and strips Whisper control-token syntax (`<|...|>`). Returns `""` when there
/// is nothing to hint.
String buildHints({
  List<String> priority = const [],
  List<String> machines = const [],
  List<String> names = const [],
  List<String> terms = const [],
  String? folder,
  List<String> recent = const [],
  int budget = hintBudget,
}) {
  final cleanFolder = folder != null && folder.isNotEmpty
      ? _cleanHint(folder).replaceAll(_trailingSlashes, '')
      : '';
  final folderParts = cleanFolder
      .split('/')
      .where((s) => s.isNotEmpty)
      .toList();
  final leaf = folderParts.isNotEmpty ? folderParts.last : '';

  final ranked = <String>[
    ...priority,
    ...machines,
    leaf,
    ...names,
    ...terms,
    ...techWords(recent),
  ].map(_cleanHint).where((s) => s.isNotEmpty);

  final seen = <String>{};
  final kept = <String>[];
  var used = 0;
  for (final word in ranked) {
    final key = word.toLowerCase();
    if (seen.contains(key)) {
      continue;
    }
    final cost = tokensIn(word) + 1; // +1 for comma separator
    if (used + cost > budget) {
      continue;
    }
    seen.add(key);
    kept.add(word);
    used += cost;
  }
  return kept.reversed.join(', ');
}
