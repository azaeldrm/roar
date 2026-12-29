use crate::audio::unicode::{
    append_utf8, decode_utf8, is_digit, is_letter, is_lower_case, is_regex_space, is_upper_case,
    to_lower_bytes, to_lower_char, trim_bytes,
};

const ABBREVS: &[&[u8]] = &[
    b"dr", b"etc", b"jr", b"mr", b"mrs", b"ms", b"prof", b"sr", b"st", b"vs",
];

const PROTECTED_FIRST: &[&[u8]] = &[b"i", b"i'd", b"i'll", b"i'm", b"i've"];

const DANGLING_END_WORDS: &[&[u8]] = &[
    b"a", b"against", b"although", b"among", b"an", b"and", b"because", b"between", b"but",
    b"despite", b"during", b"every", b"from", b"his", b"if", b"into", b"its", b"my", b"nor", b"of",
    b"onto", b"or", b"our", b"per", b"since", b"the", b"their", b"though", b"toward", b"towards",
    b"unless", b"until", b"via", b"whereas", b"which", b"while", b"whom", b"whose", b"without",
    b"yet", b"your",
];

const CONTINUATION_STARTERS: &[&[u8]] = &[
    b"about", b"against", b"and", b"are", b"between", b"can", b"could", b"did", b"does", b"for",
    b"from", b"had", b"has", b"have", b"into", b"is", b"may", b"might", b"must", b"nor", b"of",
    b"onto", b"or", b"should", b"so", b"than", b"through", b"to", b"toward", b"towards", b"unless",
    b"until", b"was", b"were", b"whereas", b"which", b"whom", b"whose", b"will", b"with",
    b"without", b"would", b"yet",
];

#[inline]
fn in_sorted(table: &[&[u8]], word: &[u8]) -> bool {
    table.binary_search(&word).is_ok()
}

#[inline]
fn is_edge_punct(ch: u8) -> bool {
    matches!(
        ch,
        b'.' | b',' | b';' | b':' | b'!' | b'?' | b'"' | b'\'' | b'(' | b')' | b'[' | b']' | b'{' | b'}'
    )
}

#[inline]
fn is_case_keep_punct(cp: u32) -> bool {
    matches!(cp, 0x2E | 0x2F | 0x5F | 0x2D | 0x3A | 0x40) // . / _ - : @
}

#[inline]
fn is_sentence_end(ch: u8) -> bool {
    matches!(ch, b'.' | b'?' | b'!')
}

fn strip_edge_punct(word: &[u8]) -> &[u8] {
    let mut s = 0;
    let mut e = word.len();
    while s < e && is_edge_punct(word[s]) {
        s += 1;
    }
    while e > s && is_edge_punct(word[e - 1]) {
        e -= 1;
    }
    &word[s..e]
}

struct NormWord {
    text: Vec<u8>,
    utf16_len: usize,
}

fn norm_word(word: &[u8]) -> NormWord {
    let mut text = Vec::with_capacity(word.len());
    let mut utf16_len = 0;
    let mut i = 0;
    while i < word.len() {
        let c = decode_utf8(word, i);
        if c.valid && crate::audio::unicode::is_letter_or_digit(c.cp) {
            append_utf8(&mut text, to_lower_char(c.cp));
            utf16_len += 1;
        }
        i += c.len;
    }
    NormWord { text, utf16_len }
}

fn split_words(s: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::with_capacity(s.len() / 5 + 4);
    let mut i = 0;
    while i < s.len() {
        while i < s.len() {
            let c = decode_utf8(s, i);
            if !c.valid || !is_regex_space(c.cp) {
                break;
            }
            i += c.len;
        }
        if i >= s.len() {
            break;
        }
        let start = i;
        while i < s.len() {
            let c = decode_utf8(s, i);
            if c.valid && is_regex_space(c.cp) {
                break;
            }
            i += c.len;
        }
        out.push(&s[start..i]);
    }
    out
}

fn first_word(s: &[u8]) -> &[u8] {
    let mut i = 0;
    while i < s.len() {
        let c = decode_utf8(s, i);
        if c.valid && is_regex_space(c.cp) {
            return &s[..i];
        }
        i += c.len;
    }
    s
}

fn last_word(s: &[u8]) -> &[u8] {
    let mut end = s.len();
    while end > 0 {
        let b = s[end - 1];
        if b < 0x80 {
            if is_regex_space(u32::from(b)) {
                return &s[end..];
            }
            end -= 1;
            continue;
        }
        let mut p = end - 1;
        let mut steps = 0;
        while p > 0 && steps < 3 && (s[p] & 0xC0) == 0x80 {
            p -= 1;
            steps += 1;
        }
        let c = decode_utf8(s, p);
        if c.valid && p + c.len == end && is_regex_space(c.cp) {
            return &s[end..];
        }
        end = if c.valid && p + c.len == end {
            p
        } else {
            end - 1
        };
    }
    s
}

fn join_rest_after_first(b: &[u8], first: &[u8]) -> Vec<u8> {
    let mut i = first.len();
    let mut rest = Vec::new();
    while i < b.len() {
        while i < b.len() {
            let c = decode_utf8(b, i);
            if !c.valid || !is_regex_space(c.cp) {
                break;
            }
            i += c.len;
        }
        if i >= b.len() {
            break;
        }
        let start = i;
        while i < b.len() {
            let c = decode_utf8(b, i);
            if c.valid && is_regex_space(c.cp) {
                break;
            }
            i += c.len;
        }
        if !rest.is_empty() {
            rest.push(b' ');
        }
        rest.extend_from_slice(&b[start..i]);
    }
    rest
}

fn has_hint_capital(hints: &[u8], target_low: &[u8]) -> bool {
    if hints.is_empty() {
        return false;
    }
    for raw in hints.split(|&b| b == b',') {
        let term = trim_bytes(raw);
        if term.is_empty() {
            continue;
        }
        let mut i = 0;
        while i < term.len() {
            while i < term.len() {
                let c = decode_utf8(term, i);
                if !c.valid || !is_regex_space(c.cp) {
                    break;
                }
                i += c.len;
            }
            if i >= term.len() {
                break;
            }
            let start = i;
            while i < term.len() {
                let c = decode_utf8(term, i);
                if c.valid && is_regex_space(c.cp) {
                    break;
                }
                i += c.len;
            }
            let core = strip_edge_punct(&term[start..i]);
            if !core.is_empty() {
                let first = decode_utf8(core, 0);
                if first.valid && is_upper_case(first.cp) && to_lower_bytes(core) == target_low {
                    return true;
                }
            }
        }
    }
    false
}

fn should_keep_case(word: &[u8], hints: &[u8]) -> bool {
    let core = strip_edge_punct(word);
    if core.is_empty() {
        return true;
    }
    let low = to_lower_bytes(core);
    if in_sorted(PROTECTED_FIRST, &low) {
        return true;
    }

    let mut i = 0;
    let mut utf16_units = 0usize;
    let mut has_upper_after_first = false;
    while i < core.len() {
        let c = decode_utf8(core, i);
        if c.valid {
            if is_case_keep_punct(c.cp) || is_digit(c.cp) {
                return true;
            }
            if utf16_units >= 1 && is_upper_case(c.cp) {
                has_upper_after_first = true;
            }
            utf16_units += if c.cp > 0xFFFF { 2 } else { 1 };
        } else {
            utf16_units += 1;
        }
        i += c.len;
    }
    if has_upper_after_first {
        return true;
    }
    if utf16_units == 1 && low != b"a" {
        return true;
    }
    has_hint_capital(hints, &low)
}

fn lowercase_first(text: &[u8], hints: &[u8]) -> Vec<u8> {
    let first = match text.iter().position(|&b| b == b' ') {
        Some(sp) => &text[..sp],
        None => text,
    };
    if should_keep_case(first, hints) {
        return text.to_vec();
    }

    let mut i = 0;
    while i < first.len() {
        let c = decode_utf8(first, i);
        if c.valid && is_letter(c.cp) {
            if is_upper_case(c.cp) {
                let lc = to_lower_char(c.cp);
                let mut out = Vec::with_capacity(text.len() + 2);
                out.extend_from_slice(&text[..i]);
                append_utf8(&mut out, lc);
                out.extend_from_slice(&text[i + c.len..]);
                return out;
            }
            break;
        }
        i += c.len;
    }
    text.to_vec()
}

fn concat_space(a: &[u8], b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(a.len() + 1 + b.len());
    out.extend_from_slice(a);
    out.push(b' ');
    out.extend_from_slice(b);
    out
}

pub fn merge_chunk_bytes(prev: &[u8], next: &[u8], has_overlap: bool, hints: &[u8]) -> Vec<u8> {
    let a = trim_bytes(prev);
    let b = trim_bytes(next);
    if a.is_empty() {
        return b.to_vec();
    }
    if b.is_empty() {
        return a.to_vec();
    }

    if has_overlap {
        let wa = split_words(a);
        let wb = split_words(b);
        const MAX_WIN: usize = 14;
        let a_start = wa.len().saturating_sub(MAX_WIN);
        let a_win = wa.len() - a_start;
        let b_lim = wb.len().min(MAX_WIN);

        let na: Vec<NormWord> = (0..a_win).map(|i| norm_word(wa[a_start + i])).collect();
        let nb: Vec<NormWord> = (0..b_lim).map(|i| norm_word(wb[i])).collect();

        let mut best_score = 0i32;
        let mut best_ia = wa.len();
        let mut best_ib = 0usize;
        let mut best_len = 0usize;

        for ia in a_start..wa.len() {
            for ib in 0..b_lim {
                let mut len = 0usize;
                while ia + len < wa.len()
                    && ib + len < b_lim
                    && !na[ia - a_start + len].text.is_empty()
                    && na[ia - a_start + len].text == nb[ib + len].text
                {
                    len += 1;
                }
                if len == 0 {
                    continue;
                }
                let skip_a = wa.len() - (ia + len);
                let skip_b = ib;
                if skip_a > 2 || skip_b > 2 {
                    continue;
                }
                if len == 1
                    && (skip_a != 0 || skip_b != 0 || na[ia - a_start].utf16_len < 4)
                {
                    continue;
                }
                let score = (len as i32) * 10 - ((skip_a + skip_b) as i32) * 3;
                if score > best_score {
                    best_score = score;
                    best_ia = ia;
                    best_ib = ib;
                    best_len = len;
                }
            }
        }

        if best_len > 0 {
            let mut out = Vec::with_capacity(a.len() + b.len() + 1);
            let mut first_out = true;
            for &w in &wa[..best_ia + best_len] {
                if !first_out {
                    out.push(b' ');
                }
                out.extend_from_slice(w);
                first_out = false;
            }
            for &w in &wb[best_ib + best_len..] {
                if !first_out {
                    out.push(b' ');
                }
                out.extend_from_slice(w);
                first_out = false;
            }
            return out;
        }
    }

    let wa_last = last_word(a);
    let wb_first = first_word(b);
    let last_char = *a.last().unwrap();

    // Case 1: prev did not end with sentence-ending punctuation (mid-sentence pause).
    if !is_sentence_end(last_char) {
        let last_norm = norm_word(wa_last);
        if !last_norm.text.is_empty() && last_norm.text == norm_word(wb_first).text {
            let rest = join_rest_after_first(b, wb_first);
            return if rest.is_empty() {
                a.to_vec()
            } else {
                concat_space(a, &rest)
            };
        }
        return concat_space(a, &lowercase_first(b, hints));
    }

    // Case 2: prev ends with a single '.' (not '..'/'...') -> strip stray pause period when clearly mid-sentence.
    if last_char == b'.' && !(a.len() >= 2 && a[a.len() - 2] == b'.') {
        let stem = &wa_last[..wa_last.len() - 1];
        let stem_low = to_lower_bytes(stem);
        if !in_sorted(ABBREVS, &stem_low) {
            let first_core = strip_edge_punct(wb_first);
            let first_low = to_lower_bytes(first_core);

            let clause_end = b.iter().position(|&c| is_sentence_end(c)).unwrap_or(b.len());
            let next_is_question = clause_end < b.len() && b[clause_end] == b'?';
            let starts_lower = if !first_core.is_empty() {
                let fc = decode_utf8(first_core, 0);
                fc.valid && is_lower_case(fc.cp)
            } else {
                false
            };
            let dangling_prev = in_sorted(DANGLING_END_WORDS, &stem_low);
            let cont_next = in_sorted(CONTINUATION_STARTERS, &first_low) && !next_is_question;
            if starts_lower || dangling_prev || cont_next {
                let stripped = &a[..a.len() - 1];
                let stem_norm = norm_word(stem);
                if !stem_norm.text.is_empty() && stem_norm.text == norm_word(wb_first).text {
                    let rest = join_rest_after_first(b, wb_first);
                    return if rest.is_empty() {
                        stripped.to_vec()
                    } else {
                        concat_space(stripped, &rest)
                    };
                }
                return concat_space(stripped, &lowercase_first(b, hints));
            }
        }
    }

    concat_space(a, b)
}

pub fn merge_chunk_texts(prev: &str, next: &str, has_overlap: bool, hints: &str) -> String {
    let bytes = merge_chunk_bytes(prev.as_bytes(), next.as_bytes(), has_overlap, hints.as_bytes());
    // SAFETY: valid UTF-8 inputs + valid UTF-8 edits -> valid UTF-8 output.
    unsafe { String::from_utf8_unchecked(bytes) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio::unicode;

    #[test]
    fn overlap_merge_aligns_shared_words_and_drops_clipped_edge_words() {
        assert_eq!(
            merge_chunk_texts(
                "replace the inline styles with Tail",
                "styles with Tailwind classes and keep the dark mode",
                true,
                ""
            ),
            "replace the inline styles with Tailwind classes and keep the dark mode"
        );
        assert_eq!(
            merge_chunk_texts("check systemctl status", "status for the service", true, ""),
            "check systemctl status for the service"
        );
        assert_eq!(
            merge_chunk_texts("first sentence.", "Second sentence.", true, ""),
            "first sentence. Second sentence."
        );
    }

    #[test]
    fn thinking_pause_merge_fixes_stray_periods_wrong_capitals_and_duplicates() {
        assert_eq!(
            merge_chunk_texts(
                "Convert the checkpoint to GGUF.",
                "And quantize it to Q8.",
                false,
                ""
            ),
            "Convert the checkpoint to GGUF and quantize it to Q8."
        );
        assert_eq!(
            merge_chunk_texts("Check systemctl status.", "For the GPU service.", false, ""),
            "Check systemctl status for the GPU service."
        );
        assert_eq!(
            merge_chunk_texts(
                "The Expo build runs out of memory.",
                "So build it locally.",
                false,
                ""
            ),
            "The Expo build runs out of memory so build it locally."
        );
        assert_eq!(
            merge_chunk_texts(
                "Add a note to operations.md.",
                "about the adb install step.",
                false,
                ""
            ),
            "Add a note to operations.md about the adb install step."
        );
        assert_eq!(
            merge_chunk_texts(
                "If a component is only used once,",
                "Don't extract it.",
                false,
                ""
            ),
            "If a component is only used once, don't extract it."
        );
        assert_eq!(
            merge_chunk_texts(
                "when the list is long, and if it",
                "Does move the work",
                false,
                ""
            ),
            "when the list is long, and if it does move the work"
        );
        assert_eq!(
            merge_chunk_texts(
                "build it locally and upload the.",
                "APK with EAS.",
                false,
                ""
            ),
            "build it locally and upload the APK with EAS."
        );
        assert_eq!(
            merge_chunk_texts(
                "adds my user to the Docker group, and enables the",
                "The service at boot.",
                false,
                ""
            ),
            "adds my user to the Docker group, and enables the service at boot."
        );
        assert_eq!(
            merge_chunk_texts(
                "he who offends against",
                "Against one commandment",
                false,
                ""
            ),
            "he who offends against one commandment"
        );
    }

    #[test]
    fn thinking_pause_merge_preserves_real_sentences_questions_acronyms_hints_and_pronoun_i() {
        assert_eq!(
            merge_chunk_texts(
                "Move the composer above the keyboard.",
                "Convert the checkpoint to GGUF.",
                false,
                ""
            ),
            "Move the composer above the keyboard. Convert the checkpoint to GGUF."
        );
        assert_eq!(
            merge_chunk_texts("Memoize the callback.", "Is Redis caching the session?", false, ""),
            "Memoize the callback. Is Redis caching the session?"
        );
        assert_eq!(
            merge_chunk_texts(
                "Does the OpenCL backend support this?",
                "The Expo build runs out of memory.",
                false,
                ""
            ),
            "Does the OpenCL backend support this? The Expo build runs out of memory."
        );
        assert_eq!(
            merge_chunk_texts("if it works,", "I'll push it", false, ""),
            "if it works, I'll push it"
        );
        assert_eq!(
            merge_chunk_texts("update", "ModelPin.kt next", false, ""),
            "update ModelPin.kt next"
        );
        assert_eq!(
            merge_chunk_texts("installs", "Docker and enables it", false, "Docker, Ansible"),
            "installs Docker and enables it"
        );
        assert_eq!(
            merge_chunk_texts("Talk to Dr.", "And see what he says.", false, ""),
            "Talk to Dr. And see what he says."
        );
    }

    #[test]
    fn unicode_accents_cyrillic_greek_cjk_emoji_and_invalid_utf8() {
        assert_eq!(
            merge_chunk_texts("habla español,", "Él viene mañana", false, ""),
            "habla español, él viene mañana"
        );
        assert_eq!(
            merge_chunk_texts("привет да", "да мир", true, ""),
            "привет да мир"
        );
        assert_eq!(
            merge_chunk_texts("привет,", "Приветствие", false, ""),
            "привет, приветствие"
        );
        assert_eq!(
            merge_chunk_texts("привет да.", "да.", true, ""),
            "привет да"
        );
        assert_eq!(
            merge_chunk_texts("είπε,", "Όλα καλά", false, ""),
            "είπε, όλα καλά"
        );
        assert_eq!(
            merge_chunk_texts("βλέπω,", "Αθήνα τώρα", false, "Αθήνα"),
            "βλέπω, Αθήνα τώρα"
        );
        assert_eq!(
            merge_chunk_texts("hello,", "😀 World", false, ""),
            "hello, 😀 World"
        );
        assert_eq!(
            unicode::trim("\u{00A0}\u{3000} hello \x1C\t\n"),
            "hello"
        );

        let bad_a = b"hello \xFF\xFE,";
        let bad_b = b"\x80\xC0World";
        assert_eq!(
            merge_chunk_bytes(bad_a, bad_b, false, b""),
            b"hello \xFF\xFE, \x80\xC0World"
        );
        assert_eq!(
            merge_chunk_bytes(bad_a, b"World\x80\xC0", false, b""),
            b"hello \xFF\xFE, world\x80\xC0"
        );
        assert_eq!(
            merge_chunk_bytes(b"\xFF alpha beta", b"alpha beta \xFE", true, b""),
            b"\xFF alpha beta \xFE"
        );
    }
}
