#include "audio/merge.h"

#include "audio/unicode.h"

#include <algorithm>
#include <array>
#include <vector>

namespace roar {

namespace {

using namespace unicode;

constexpr std::array<std::string_view, 10> kAbbrevs = {
    "dr", "etc", "jr", "mr", "mrs", "ms", "prof", "sr", "st", "vs",
};

constexpr std::array<std::string_view, 5> kProtectedFirst = {
    "i", "i'd", "i'll", "i'm", "i've",
};

constexpr std::array<std::string_view, 41> kDanglingEndWords = {
    "a",       "against", "although", "among",   "an",      "and",     "because", "between",
    "but",     "despite", "during",   "every",   "from",    "his",     "if",      "into",
    "its",     "my",      "nor",      "of",      "onto",    "or",      "our",     "per",
    "since",   "the",     "their",    "though",  "toward",  "towards", "unless",  "until",
    "via",     "whereas", "which",    "while",   "whom",    "whose",   "without", "yet",
    "your",
};

constexpr std::array<std::string_view, 43> kContinuationStarters = {
    "about",   "against", "and",     "are",     "between", "can",     "could",   "did",
    "does",    "for",     "from",    "had",     "has",     "have",    "into",    "is",
    "may",     "might",   "must",    "nor",     "of",      "onto",    "or",      "should",
    "so",      "than",    "through", "to",      "toward",  "towards", "unless",  "until",
    "was",     "were",    "whereas", "which",   "whom",    "whose",   "will",    "with",
    "without", "would",   "yet",
};

template <size_t N>
bool in_sorted(const std::array<std::string_view, N> &table, std::string_view word) noexcept {
  return std::binary_search(table.begin(), table.end(), word);
}

inline bool is_edge_punct(char ch) noexcept {
  switch (ch) {
    case '.':
    case ',':
    case ';':
    case ':':
    case '!':
    case '?':
    case '"':
    case '\'':
    case '(':
    case ')':
    case '[':
    case ']':
    case '{':
    case '}':
      return true;
    default:
      return false;
  }
}

inline bool is_case_keep_punct(uint32_t cp) noexcept {
  return cp == '.' || cp == '/' || cp == '_' || cp == '-' || cp == ':' || cp == '@';
}

inline bool is_sentence_end(char ch) noexcept {
  return ch == '.' || ch == '?' || ch == '!';
}

std::string_view strip_edge_punct(std::string_view word) noexcept {
  size_t s = 0;
  size_t e = word.size();
  while (s < e && is_edge_punct(word[s])) ++s;
  while (e > s && is_edge_punct(word[e - 1])) --e;
  return word.substr(s, e - s);
}

struct NormWord {
  std::string text;
  size_t utf16_len = 0;
};

NormWord norm_word(std::string_view word) {
  NormWord out;
  out.text.reserve(word.size());
  size_t i = 0;
  while (i < word.size()) {
    Utf8Char c = decode_utf8(word, i);
    if (c.valid && is_letter_or_digit(c.cp)) {
      append_utf8(out.text, to_lower_char(c.cp));
      ++out.utf16_len;
    }
    i += c.len;
  }
  return out;
}

std::vector<std::string_view> split_words(std::string_view s) {
  std::vector<std::string_view> out;
  out.reserve(s.size() / 5 + 4);
  size_t i = 0;
  while (i < s.size()) {
    // Skip regex spaces
    while (i < s.size()) {
      Utf8Char c = decode_utf8(s, i);
      if (!c.valid || !is_regex_space(c.cp)) break;
      i += c.len;
    }
    if (i >= s.size()) break;
    size_t start = i;
    while (i < s.size()) {
      Utf8Char c = decode_utf8(s, i);
      if (c.valid && is_regex_space(c.cp)) break;
      i += c.len;
    }
    out.push_back(s.substr(start, i - start));
  }
  return out;
}

std::string_view first_word(std::string_view s) noexcept {
  size_t i = 0;
  while (i < s.size()) {
    Utf8Char c = decode_utf8(s, i);
    if (c.valid && is_regex_space(c.cp)) return s.substr(0, i);
    i += c.len;
  }
  return s;
}

std::string_view last_word(std::string_view s) noexcept {
  size_t end = s.size();
  while (end > 0) {
    uint8_t b = static_cast<uint8_t>(s[end - 1]);
    if (b < 0x80) {
      if (is_regex_space(b)) return s.substr(end);
      --end;
      continue;
    }
    size_t p = end - 1;
    size_t steps = 0;
    while (p > 0 && steps < 3 && (static_cast<uint8_t>(s[p]) & 0xC0u) == 0x80u) {
      --p;
      ++steps;
    }
    Utf8Char c = decode_utf8(s, p);
    if (c.valid && p + c.len == end && is_regex_space(c.cp)) {
      return s.substr(end);
    }
    end = (c.valid && p + c.len == end) ? p : (end - 1);
  }
  return s;
}

std::string join_rest_after_first(std::string_view b, std::string_view first) {
  size_t i = first.size();
  std::string rest;
  while (i < b.size()) {
    while (i < b.size()) {
      Utf8Char c = decode_utf8(b, i);
      if (!c.valid || !is_regex_space(c.cp)) break;
      i += c.len;
    }
    if (i >= b.size()) break;
    size_t start = i;
    while (i < b.size()) {
      Utf8Char c = decode_utf8(b, i);
      if (c.valid && is_regex_space(c.cp)) break;
      i += c.len;
    }
    if (!rest.empty()) rest.push_back(' ');
    rest.append(b.data() + start, i - start);
  }
  return rest;
}

bool has_hint_capital(std::string_view hints, std::string_view target_low) {
  if (hints.empty()) return false;
  size_t pos = 0;
  while (pos <= hints.size()) {
    size_t comma = hints.find(',', pos);
    std::string_view raw = (comma == std::string_view::npos) ? hints.substr(pos) : hints.substr(pos, comma - pos);
    std::string_view term = trim(raw);
    if (!term.empty()) {
      size_t i = 0;
      while (i < term.size()) {
        while (i < term.size()) {
          Utf8Char c = decode_utf8(term, i);
          if (!c.valid || !is_regex_space(c.cp)) break;
          i += c.len;
        }
        if (i >= term.size()) break;
        size_t start = i;
        while (i < term.size()) {
          Utf8Char c = decode_utf8(term, i);
          if (c.valid && is_regex_space(c.cp)) break;
          i += c.len;
        }
        std::string_view core = strip_edge_punct(term.substr(start, i - start));
        if (!core.empty()) {
          Utf8Char first = decode_utf8(core, 0);
          if (first.valid && is_upper_case(first.cp) && to_lower_string(core) == target_low) {
            return true;
          }
        }
      }
    }
    if (comma == std::string_view::npos) break;
    pos = comma + 1;
  }
  return false;
}

bool should_keep_case(std::string_view word, std::string_view hints) {
  std::string_view core = strip_edge_punct(word);
  if (core.empty()) return true;

  std::string low = to_lower_string(core);
  if (in_sorted(kProtectedFirst, low)) return true;

  size_t i = 0;
  size_t utf16_units = 0;
  bool has_upper_after_first = false;
  while (i < core.size()) {
    Utf8Char c = decode_utf8(core, i);
    if (c.valid) {
      if (is_case_keep_punct(c.cp) || is_digit(c.cp)) return true;
      if (utf16_units >= 1 && is_upper_case(c.cp)) has_upper_after_first = true;
      utf16_units += (c.cp > 0xFFFFu) ? 2u : 1u;
    } else {
      ++utf16_units;
    }
    i += c.len;
  }
  if (has_upper_after_first) return true;
  if (utf16_units == 1 && low != "a") return true;
  return has_hint_capital(hints, low);
}

std::string lowercase_first(std::string_view text, std::string_view hints) {
  size_t sp = text.find(' ');
  std::string_view first = (sp == std::string_view::npos) ? text : text.substr(0, sp);
  if (should_keep_case(first, hints)) return std::string(text);

  size_t i = 0;
  while (i < first.size()) {
    Utf8Char c = decode_utf8(first, i);
    if (c.valid && is_letter(c.cp)) {
      if (is_upper_case(c.cp)) {
        uint32_t lc = to_lower_char(c.cp);
        std::string out;
        out.reserve(text.size() + 2);
        out.append(text.data(), i);
        append_utf8(out, lc);
        out.append(text.data() + i + c.len, text.size() - (i + c.len));
        return out;
      }
      break;
    }
    i += c.len;
  }
  return std::string(text);
}

std::string concat_space(std::string_view a, std::string_view b) {
  std::string out;
  out.reserve(a.size() + 1 + b.size());
  out.append(a);
  out.push_back(' ');
  out.append(b);
  return out;
}

} // namespace

std::string merge_chunk_texts(std::string_view prev, std::string_view next, bool has_overlap,
                              std::string_view hints) {
  std::string_view a = trim(prev);
  std::string_view b = trim(next);
  if (a.empty()) return std::string(b);
  if (b.empty()) return std::string(a);

  if (has_overlap) {
    auto wa = split_words(a);
    auto wb = split_words(b);
    constexpr size_t kMaxWin = 14;
    size_t a_start = wa.size() > kMaxWin ? wa.size() - kMaxWin : 0;
    size_t a_win = wa.size() - a_start;
    size_t b_lim = std::min(wb.size(), kMaxWin);

    std::vector<NormWord> na(a_win);
    for (size_t i = 0; i < a_win; ++i) na[i] = norm_word(wa[a_start + i]);
    std::vector<NormWord> nb(b_lim);
    for (size_t i = 0; i < b_lim; ++i) nb[i] = norm_word(wb[i]);

    int best_score = 0;
    size_t best_ia = wa.size();
    size_t best_ib = 0;
    size_t best_len = 0;

    for (size_t ia = a_start; ia < wa.size(); ++ia) {
      for (size_t ib = 0; ib < b_lim; ++ib) {
        size_t len = 0;
        while (ia + len < wa.size() && ib + len < b_lim &&
               !na[ia - a_start + len].text.empty() &&
               na[ia - a_start + len].text == nb[ib + len].text) {
          ++len;
        }
        if (len == 0) continue;
        size_t skip_a = wa.size() - (ia + len);
        size_t skip_b = ib;
        if (skip_a > 2 || skip_b > 2) continue;
        if (len == 1 && (skip_a != 0 || skip_b != 0 || na[ia - a_start].utf16_len < 4)) continue;
        int score = static_cast<int>(len) * 10 - static_cast<int>(skip_a + skip_b) * 3;
        if (score > best_score) {
          best_score = score;
          best_ia = ia;
          best_ib = ib;
          best_len = len;
        }
      }
    }

    if (best_len > 0) {
      std::string out;
      out.reserve(a.size() + b.size() + 1);
      bool first_out = true;
      for (size_t i = 0; i < best_ia + best_len; ++i) {
        if (!first_out) out.push_back(' ');
        out.append(wa[i]);
        first_out = false;
      }
      for (size_t i = best_ib + best_len; i < wb.size(); ++i) {
        if (!first_out) out.push_back(' ');
        out.append(wb[i]);
        first_out = false;
      }
      return out;
    }
  }

  std::string_view wa_last = last_word(a);
  std::string_view wb_first = first_word(b);
  char last_char = a.back();

  // Case 1: prev did not end with sentence-ending punctuation (mid-sentence pause).
  if (!is_sentence_end(last_char)) {
    NormWord last_norm = norm_word(wa_last);
    if (!last_norm.text.empty() && last_norm.text == norm_word(wb_first).text) {
      std::string rest = join_rest_after_first(b, wb_first);
      return rest.empty() ? std::string(a) : concat_space(a, rest);
    }
    return concat_space(a, lowercase_first(b, hints));
  }

  // Case 2: prev ends with a single '.' (not '..'/'...') -> strip stray pause period when clearly mid-sentence.
  if (last_char == '.' && !(a.size() >= 2 && a[a.size() - 2] == '.')) {
    std::string_view stem = wa_last.substr(0, wa_last.size() - 1);
    std::string stem_low = to_lower_string(stem);
    if (!in_sorted(kAbbrevs, stem_low)) {
      std::string_view first_core = strip_edge_punct(wb_first);
      std::string first_low = to_lower_string(first_core);

      size_t clause_end = b.size();
      for (size_t i = 0; i < b.size(); ++i) {
        if (is_sentence_end(b[i])) {
          clause_end = i;
          break;
        }
      }
      bool next_is_question = clause_end < b.size() && b[clause_end] == '?';
      bool starts_lower = false;
      if (!first_core.empty()) {
        Utf8Char fc = decode_utf8(first_core, 0);
        starts_lower = fc.valid && is_lower_case(fc.cp);
      }
      bool dangling_prev = in_sorted(kDanglingEndWords, stem_low);
      bool cont_next = in_sorted(kContinuationStarters, first_low) && !next_is_question;
      if (starts_lower || dangling_prev || cont_next) {
        std::string_view stripped = a.substr(0, a.size() - 1);
        NormWord stem_norm = norm_word(stem);
        if (!stem_norm.text.empty() && stem_norm.text == norm_word(wb_first).text) {
          std::string rest = join_rest_after_first(b, wb_first);
          return rest.empty() ? std::string(stripped) : concat_space(stripped, rest);
        }
        return concat_space(stripped, lowercase_first(b, hints));
      }
    }
  }

  return concat_space(a, b);
}

} // namespace roar
