#include "test.h"

#include "audio/merge.h"
#include "audio/unicode.h"

#include <string>

TEST(overlap_merge_aligns_shared_words_and_drops_clipped_edge_words) {
  CHECK_EQ(
      roar::merge_chunk_texts("replace the inline styles with Tail",
                              "styles with Tailwind classes and keep the dark mode", true),
      "replace the inline styles with Tailwind classes and keep the dark mode");
  CHECK_EQ(roar::merge_chunk_texts("check systemctl status", "status for the service", true),
           "check systemctl status for the service");
  CHECK_EQ(roar::merge_chunk_texts("first sentence.", "Second sentence.", true),
           "first sentence. Second sentence.");
}

TEST(thinking_pause_merge_fixes_stray_periods_wrong_capitals_and_duplicates) {
  CHECK_EQ(roar::merge_chunk_texts("Convert the checkpoint to GGUF.", "And quantize it to Q8.", false),
           "Convert the checkpoint to GGUF and quantize it to Q8.");
  CHECK_EQ(roar::merge_chunk_texts("Check systemctl status.", "For the GPU service.", false),
           "Check systemctl status for the GPU service.");
  CHECK_EQ(roar::merge_chunk_texts("The Expo build runs out of memory.", "So build it locally.", false),
           "The Expo build runs out of memory so build it locally.");
  CHECK_EQ(roar::merge_chunk_texts("Add a note to operations.md.", "about the adb install step.", false),
           "Add a note to operations.md about the adb install step.");
  CHECK_EQ(roar::merge_chunk_texts("If a component is only used once,", "Don't extract it.", false),
           "If a component is only used once, don't extract it.");
  CHECK_EQ(roar::merge_chunk_texts("when the list is long, and if it", "Does move the work", false),
           "when the list is long, and if it does move the work");
  CHECK_EQ(roar::merge_chunk_texts("build it locally and upload the.", "APK with EAS.", false),
           "build it locally and upload the APK with EAS.");
  CHECK_EQ(roar::merge_chunk_texts("adds my user to the Docker group, and enables the",
                                   "The service at boot.", false),
           "adds my user to the Docker group, and enables the service at boot.");
  CHECK_EQ(roar::merge_chunk_texts("he who offends against", "Against one commandment", false),
           "he who offends against one commandment");
}

TEST(thinking_pause_merge_preserves_real_sentences_questions_acronyms_hints_and_pronoun_i) {
  CHECK_EQ(roar::merge_chunk_texts("Move the composer above the keyboard.",
                                   "Convert the checkpoint to GGUF.", false),
           "Move the composer above the keyboard. Convert the checkpoint to GGUF.");
  CHECK_EQ(roar::merge_chunk_texts("Memoize the callback.", "Is Redis caching the session?", false),
           "Memoize the callback. Is Redis caching the session?");
  CHECK_EQ(roar::merge_chunk_texts("Does the OpenCL backend support this?",
                                   "The Expo build runs out of memory.", false),
           "Does the OpenCL backend support this? The Expo build runs out of memory.");
  CHECK_EQ(roar::merge_chunk_texts("if it works,", "I'll push it", false),
           "if it works, I'll push it");
  CHECK_EQ(roar::merge_chunk_texts("update", "ModelPin.kt next", false),
           "update ModelPin.kt next");
  CHECK_EQ(roar::merge_chunk_texts("installs", "Docker and enables it", false, "Docker, Ansible"),
           "installs Docker and enables it");
  CHECK_EQ(roar::merge_chunk_texts("Talk to Dr.", "And see what he says.", false),
           "Talk to Dr. And see what he says.");
}

TEST(unicode_accents_cyrillic_greek_cjk_emoji_and_invalid_utf8) {
  // Accented capitals lowercased across pause
  CHECK_EQ(roar::merge_chunk_texts("habla español,", "Él viene mañana", false),
           "habla español, él viene mañana");
  // Cyrillic lowercasing and overlap (2-char Cyrillic word has utf16 len 2 < 4, must NOT single-word match!)
  CHECK_EQ(roar::merge_chunk_texts("привет да", "да мир", true),
           "привет да мир"); // boundary duplicate via Case 1 (not overlap, same result here)
  CHECK_EQ(roar::merge_chunk_texts("привет,", "Приветствие", false),
           "привет, приветствие");
  CHECK_EQ(roar::merge_chunk_texts("привет да.", "да.", true),
           "привет да"); // Case 2 strips '.' then deduplicates 'да'
  // Greek capital & hint preservation (including final sigma)
  CHECK_EQ(roar::merge_chunk_texts("είπε,", "Όλα καλά", false),
           "είπε, όλα καλά");
  CHECK_EQ(roar::merge_chunk_texts("βλέπω,", "Αθήνα τώρα", false, "Αθήνα"),
           "βλέπω, Αθήνα τώρα");
  // Non-BMP emoji is not a letter: passes through untouched
  CHECK_EQ(roar::merge_chunk_texts("hello,", "😀 World", false),
           "hello, 😀 World");
  // Trim uses Kotlin isWhitespace (including NBSP and ideographic space)
  CHECK_EQ(roar::unicode::trim("\xC2\xA0\xE3\x80\x80 hello \x1C\t\n"), "hello");
  // Invalid UTF-8 bytes pass through without crashing
  std::string bad_a = std::string("hello \xFF\xFE,");
  std::string bad_b = std::string("\x80\xC0World");
  // 'W' is after index 0 so shouldKeepCase treats it like internal uppercase
  CHECK_EQ(roar::merge_chunk_texts(bad_a, bad_b, false), std::string("hello \xFF\xFE, \x80\xC0World"));
  CHECK_EQ(roar::merge_chunk_texts(bad_a, std::string("World\x80\xC0"), false),
           std::string("hello \xFF\xFE, world\x80\xC0"));
  std::string merged_ov = roar::merge_chunk_texts(std::string("\xFF alpha beta"), std::string("alpha beta \xFE"), true);
  CHECK_EQ(merged_ov, std::string("\xFF alpha beta \xFE"));
}

ROAR_TEST_MAIN()
