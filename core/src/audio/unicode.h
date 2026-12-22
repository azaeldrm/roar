#ifndef ROAR_AUDIO_UNICODE_H
#define ROAR_AUDIO_UNICODE_H

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace roar::unicode {

struct Utf8Char {
  uint32_t cp; // 0xFFFFFFFF for invalid byte
  size_t len;
  bool valid;
};

inline Utf8Char decode_utf8(std::string_view s, size_t pos) noexcept {
  uint8_t b0 = static_cast<uint8_t>(s[pos]);
  if (b0 < 0x80) return {b0, 1, true};
  size_t rem = s.size() - pos;
  if (b0 >= 0xC2 && b0 <= 0xDF) {
    if (rem >= 2) {
      uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
      if ((b1 & 0xC0) == 0x80) {
        return {static_cast<uint32_t>(((b0 & 0x1Fu) << 6) | (b1 & 0x3Fu)), 2, true};
      }
    }
    return {0xFFFFFFFFu, 1, false};
  }
  if (b0 >= 0xE0 && b0 <= 0xEF) {
    if (rem >= 3) {
      uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
      uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
      if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 &&
          !(b0 == 0xE0 && b1 < 0xA0) && !(b0 == 0xED && b1 >= 0xA0)) {
        uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                      (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                      static_cast<uint32_t>(b2 & 0x3Fu);
        return {cp, 3, true};
      }
    }
    return {0xFFFFFFFFu, 1, false};
  }
  if (b0 >= 0xF0 && b0 <= 0xF4) {
    if (rem >= 4) {
      uint8_t b1 = static_cast<uint8_t>(s[pos + 1]);
      uint8_t b2 = static_cast<uint8_t>(s[pos + 2]);
      uint8_t b3 = static_cast<uint8_t>(s[pos + 3]);
      if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 &&
          !(b0 == 0xF0 && b1 < 0x90) && !(b0 == 0xF4 && b1 >= 0x90)) {
        uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                      (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                      (static_cast<uint32_t>(b2 & 0x3Fu) << 6) |
                      static_cast<uint32_t>(b3 & 0x3Fu);
        return {cp, 4, true};
      }
    }
    return {0xFFFFFFFFu, 1, false};
  }
  return {0xFFFFFFFFu, 1, false};
}

inline void append_utf8(std::string &out, uint32_t cp) {
  if (cp < 0x80) {
    out.push_back(static_cast<char>(cp));
  } else if (cp < 0x800) {
    out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else if (cp <= 0xFFFF) {
    out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  } else {
    out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
    out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
  }
}

/* BMP predicates matching Java/Kotlin UTF-16 Char methods; non-BMP (> 0xFFFF) is always false/unchanged. */
bool is_letter_non_ascii(uint32_t cp) noexcept;
bool is_digit_non_ascii(uint32_t cp) noexcept;
bool is_upper_non_ascii(uint32_t cp) noexcept;
bool is_lower_non_ascii(uint32_t cp) noexcept;
uint32_t to_lower_non_ascii(uint32_t cp) noexcept;

inline bool is_letter(uint32_t cp) noexcept {
  if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
  return cp <= 0xFFFF && is_letter_non_ascii(cp);
}

inline bool is_digit(uint32_t cp) noexcept {
  if (cp < 0x80) return cp >= '0' && cp <= '9';
  return cp <= 0xFFFF && is_digit_non_ascii(cp);
}

inline bool is_letter_or_digit(uint32_t cp) noexcept {
  if (cp < 0x80) {
    return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z') || (cp >= '0' && cp <= '9');
  }
  return cp <= 0xFFFF && (is_letter_non_ascii(cp) || is_digit_non_ascii(cp));
}

inline bool is_upper_case(uint32_t cp) noexcept {
  if (cp < 0x80) return cp >= 'A' && cp <= 'Z';
  return cp <= 0xFFFF && is_upper_non_ascii(cp);
}

inline bool is_lower_case(uint32_t cp) noexcept {
  if (cp < 0x80) return cp >= 'a' && cp <= 'z';
  return cp <= 0xFFFF && is_lower_non_ascii(cp);
}

inline uint32_t to_lower_char(uint32_t cp) noexcept {
  if (cp < 0x80) return (cp >= 'A' && cp <= 'Z') ? (cp + 32u) : cp;
  return cp <= 0xFFFF ? to_lower_non_ascii(cp) : cp;
}

/* Unicode Z* (Space_Separator, Line_Separator, Paragraph_Separator). */
inline bool is_unicode_z(uint32_t cp) noexcept {
  if (cp == 0x20) return true;
  if (cp < 0xA0) return false;
  return cp == 0x00A0 || cp == 0x1680 || (cp >= 0x2000 && cp <= 0x200A) ||
         cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F || cp == 0x3000;
}

/* Kotlin Char.isWhitespace(): Character.isWhitespace(c) || Character.isSpaceChar(c). */
inline bool is_whitespace(uint32_t cp) noexcept {
  if (cp <= 0x20) return cp == 0x20 || (cp >= 0x09 && cp <= 0x0D) || (cp >= 0x1C && cp <= 0x1F);
  return is_unicode_z(cp);
}

/* Android Regex("\s+"): [\t\n\f\r] and Unicode Z*. */
inline bool is_regex_space(uint32_t cp) noexcept {
  if (cp <= 0x20) return cp == 0x20 || cp == '\t' || cp == '\n' || cp == '\f' || cp == '\r';
  return is_unicode_z(cp);
}

std::string_view trim(std::string_view s) noexcept;
std::string to_lower_string(std::string_view s);

} // namespace roar::unicode

#endif
