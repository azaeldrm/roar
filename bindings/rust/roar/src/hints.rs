#![forbid(unsafe_code)]

//! Vocabulary and prompt hint construction for Roar transcription.
//!
//! Mirrors Roar's `buildHints` / `tokensIn` / `techWords` algorithm so hints stay within
//! Whisper's prompt budget and keep the highest-priority terms at the end of the prompt.

use std::collections::HashSet;

/// Default token budget for [`HintsBuilder`] (Whisper's prompt holds 223 tokens; hints stay under 200).
pub const HINT_BUDGET: usize = 200;

const STOP_WORDS: &[&str] = &[
    "the", "and", "for", "that", "this", "with", "from", "have", "will", "your", "you", "are",
    "was", "were", "what", "when", "where", "which", "while", "would", "could", "should", "there",
    "their", "them", "then", "than", "into", "about", "after", "before", "because", "just", "like",
    "only", "also", "some", "more", "most", "other", "been", "being", "does", "done", "here",
    "make", "made", "over", "such", "very", "want", "need", "sure", "okay", "yes", "not", "can",
    "its", "it's",
];

fn is_js_whitespace_u16(u: u16) -> bool {
    matches!(
        u,
        0x0009..=0x000D
            | 0x0020
            | 0x00A0
            | 0x1680
            | 0x2000..=0x200A
            | 0x2028
            | 0x2029
            | 0x202F
            | 0x205F
            | 0x3000
            | 0xFEFF
    )
}

fn is_js_whitespace_char(c: char) -> bool {
    let code = c as u32;
    code <= 0xFFFF && is_js_whitespace_u16(code as u16)
}

fn is_ascii_upper_u16(u: u16) -> bool {
    (b'A' as u16..=b'Z' as u16).contains(&u)
}

fn is_ascii_lower_u16(u: u16) -> bool {
    (b'a' as u16..=b'z' as u16).contains(&u)
}

fn is_ascii_digit_u16(u: u16) -> bool {
    (b'0' as u16..=b'9' as u16).contains(&u)
}

/// Conservative token count for Whisper's byte-pair tokenizer.
///
/// Counts UTF-16 code units matching Roar's JavaScript `tokensIn`: each run of ASCII letters
/// counts as `ceil(len / 3)` (an uppercase letter starts a new run so camelCase splits), and
/// each ASCII digit or non-whitespace UTF-16 code unit counts as 1.
pub fn tokens_in(text: &str) -> usize {
    let units: Vec<u16> = text.encode_utf16().collect();
    let len = units.len();
    let mut i = 0;
    let mut n = 0;

    while i < len {
        let u = units[i];
        if is_ascii_lower_u16(u)
            || (is_ascii_upper_u16(u) && i + 1 < len && is_ascii_lower_u16(units[i + 1]))
        {
            let start = i;
            if is_ascii_upper_u16(u) {
                i += 1;
            }
            while i < len && is_ascii_lower_u16(units[i]) {
                i += 1;
            }
            n += (i - start).div_ceil(3);
        } else if is_ascii_upper_u16(u) {
            let start = i;
            while i < len && is_ascii_upper_u16(units[i]) {
                i += 1;
            }
            // Match `[A-Z]+(?![a-z])`: backtrack by one uppercase letter when followed by lowercase.
            if i < len && is_ascii_lower_u16(units[i]) {
                i -= 1;
            }
            n += (i - start).div_ceil(3);
        } else if is_ascii_digit_u16(u) || !is_js_whitespace_u16(u) {
            i += 1;
            n += 1;
        } else {
            i += 1;
        }
    }

    n
}

fn is_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn is_prefix_byte(b: u8) -> bool {
    is_word_byte(b) || matches!(b, b'~' | b'.' | b'/' | b'@' | b':' | b'+' | b'-')
}

fn is_suffix_byte(b: u8) -> bool {
    is_word_byte(b) || matches!(b, b'.' | b'/' | b'@' | b':' | b'+' | b'-')
}

/// Extracts matches of `/[~./\w@:+-]*\w[\w./@:+-]*/g` in order.
fn extract_candidate_words(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out = Vec::new();
    let mut i = 0;

    while i < len {
        if !is_prefix_byte(bytes[i]) {
            i += 1;
            continue;
        }
        let run_start = i;
        let mut last_w = None;
        while i < len && is_prefix_byte(bytes[i]) {
            if is_word_byte(bytes[i]) {
                last_w = Some(i);
            }
            i += 1;
        }
        let run_end = i;
        if let Some(lw) = last_w {
            let mut match_end = lw + 1;
            while match_end < run_end && is_suffix_byte(bytes[match_end]) {
                match_end += 1;
            }
            // All bytes in `run_start..match_end` are ASCII (< 0x80), so UTF-8 slicing is exact.
            out.push(&text[run_start..match_end]);
        }
    }

    out
}

/// Extracts domain-specific identifiers (filenames, commands, flags, camelCase/snake_case symbols,
/// acronyms, mixed alphanumeric tokens) from recent text, newest first.
pub fn tech_words<S: AsRef<str>>(texts: &[S]) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();

    for text in texts.iter().rev() {
        let words = extract_candidate_words(text.as_ref());
        for raw in words.into_iter().rev() {
            let w = raw
                .trim_start_matches(['.', '/', ':'])
                .trim_end_matches(['.', ':']);
            if w.len() < 3
                || w.len() > 40
                || w.bytes().all(|b| b.is_ascii_digit())
                || w.starts_with("http:")
                || w.starts_with("https:")
            {
                continue;
            }
            let bytes = w.as_bytes();
            let tech = bytes
                .iter()
                .any(|&b| matches!(b, b'.' | b'/' | b'_' | b'@' | b'-'))
                || bytes
                    .windows(2)
                    .any(|p| p[0].is_ascii_lowercase() && p[1].is_ascii_uppercase())
                || (bytes.iter().any(u8::is_ascii_digit)
                    && bytes.iter().any(u8::is_ascii_alphabetic))
                || (bytes.len() >= 2 && bytes.iter().all(u8::is_ascii_uppercase));
            if !tech {
                continue;
            }
            let lower_w = w.to_ascii_lowercase();
            if STOP_WORDS.contains(&lower_w.as_str()) {
                continue;
            }
            let leaf = if w.contains('/') {
                w.split('/').rfind(|s| !s.is_empty()).unwrap_or(w)
            } else {
                w
            };
            if leaf.len() < 3 {
                continue;
            }
            let key = leaf.to_lowercase();
            if seen.insert(key) {
                out.push(leaf.to_owned());
            }
        }
    }

    out
}

fn clean_hint(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut cleaned = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'<' => {
                i += 1;
                if i < bytes.len() && bytes[i] == b'|' {
                    i += 1;
                }
            }
            b'|' if i + 1 < bytes.len() && bytes[i + 1] == b'>' => {
                i += 2;
            }
            b'>' => {
                i += 1;
            }
            b => {
                cleaned.push(b);
                i += 1;
            }
        }
    }
    // SAFETY invariant: input was valid UTF-8 and we only removed ASCII bytes (`<`, `|`, `>`),
    // which never appear inside multibyte UTF-8 sequences.
    let owned = String::from_utf8(cleaned).unwrap_or_default();
    owned.trim_matches(is_js_whitespace_char).to_owned()
}

/// Builder for a comma-separated prompt / vocabulary hint string, ordered **most important last**.
///
/// Over its token budget, Whisper keeps the tail of the prompt, so terms are ordered:
/// recent technical words → `names` / `terms` → `folder` leaf → `priority` / `machines`.
///
/// Control-token syntax (`<|…|>`) is stripped and terms are trimmed to `budget` tokens
/// (default [`HINT_BUDGET`] = 200), dropping least-important entries first.
#[derive(Debug, Clone)]
pub struct HintsBuilder {
    priority: Vec<String>,
    machines: Vec<String>,
    folder: Option<String>,
    names: Vec<String>,
    terms: Vec<String>,
    recent: Vec<String>,
    budget: usize,
}

impl Default for HintsBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl HintsBuilder {
    /// Creates an empty builder with the default [`HINT_BUDGET`] (200 tokens).
    pub fn new() -> Self {
        Self {
            priority: Vec::new(),
            machines: Vec::new(),
            folder: None,
            names: Vec::new(),
            terms: Vec::new(),
            recent: Vec::new(),
            budget: HINT_BUDGET,
        }
    }

    /// Adds highest-priority terms (placed last in the output prompt).
    pub fn priority<I, S>(mut self, items: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.priority.extend(items.into_iter().map(Into::into));
        self
    }

    /// Adds machine/host names (high priority, right after [`Self::priority`]).
    pub fn machines<I, S>(mut self, items: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.machines.extend(items.into_iter().map(Into::into));
        self
    }

    /// Sets an active folder path; its last path segment is kept near the end of the prompt.
    pub fn folder(mut self, folder: impl Into<String>) -> Self {
        self.folder = Some(folder.into());
        self
    }

    /// Adds secondary named entities (projects, containers, contacts).
    pub fn names<I, S>(mut self, items: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.names.extend(items.into_iter().map(Into::into));
        self
    }

    /// Adds explicit domain terms (same tier as [`Self::names`]).
    pub fn terms<I, S>(mut self, items: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.terms.extend(items.into_iter().map(Into::into));
        self
    }

    /// Adds recent conversation or document texts to scan for technical identifiers via [`tech_words`].
    pub fn recent<I, S>(mut self, texts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.recent.extend(texts.into_iter().map(Into::into));
        self
    }

    /// Overrides the maximum token budget (default [`HINT_BUDGET`] = 200).
    pub fn budget(mut self, budget: usize) -> Self {
        self.budget = budget;
        self
    }

    /// Builds the `", "`-separated hint string, or an empty string when nothing fits.
    pub fn build(&self) -> String {
        let leaf = match self.folder.as_deref() {
            Some(f) => {
                let cleaned = clean_hint(f);
                let trimmed = cleaned.trim_end_matches('/');
                trimmed
                    .split('/')
                    .rfind(|s| !s.is_empty())
                    .unwrap_or("")
                    .to_owned()
            }
            None => String::new(),
        };

        let extracted = tech_words(&self.recent);
        let mut ranked: Vec<String> = Vec::with_capacity(
            self.priority.len()
                + self.machines.len()
                + 1
                + self.names.len()
                + self.terms.len()
                + extracted.len(),
        );
        for item in self
            .priority
            .iter()
            .chain(self.machines.iter())
            .chain(std::iter::once(&leaf))
            .chain(self.names.iter())
            .chain(self.terms.iter())
            .chain(extracted.iter())
        {
            let c = clean_hint(item);
            if !c.is_empty() {
                ranked.push(c);
            }
        }

        let mut seen: HashSet<String> = HashSet::new();
        let mut kept: Vec<String> = Vec::new();
        let mut used: usize = 0;

        for word in ranked {
            let key = word.to_lowercase();
            if seen.contains(&key) {
                continue;
            }
            let cost = tokens_in(&word) + 1; // +1 for comma separator
            if used + cost > self.budget {
                continue;
            }
            seen.insert(key);
            kept.push(word);
            used += cost;
        }

        kept.reverse();
        kept.join(", ")
    }
}
