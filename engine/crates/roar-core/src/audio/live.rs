//! Live text from one model: decides what to transcribe next and turns results into
//! `{committed, partial}` using LocalAgreement-2.
//!
//! It never runs an engine itself; `roar_live_step` in `roar-abi` and host loops do.

use std::collections::VecDeque;
use std::sync::Mutex;

use crate::arch::BackendKind;
use crate::audio::chunker::{
    block_rms_short, pcm16_to_float, piece_samples, Chunker, ChunkerParams, CutReason,
    FinishKind, FinishResult, Piece, SpeechEdges, MAX_PIECE_SAMPLES, SAMPLE_RATE, SPEECH_LEAD_MS,
    VOICE_RMS,
};
use crate::audio::merge::merge_chunk_texts;
use crate::audio::unicode::{self, Utf8Char};
use crate::audio::wav::float_to_pcm16;
use crate::error::RoarStatus;

const K_BLOCK: i32 = SAMPLE_RATE / 20; // the chunker counts pauses in 50 ms blocks
const K_NEW_VOICE: i32 = SAMPLE_RATE / 10; // voice needed since the last guess
const K_SHIFT: i32 = SAMPLE_RATE / 20; // moves the start when a result comes back blank
const K_LEAD: i32 = SAMPLE_RATE * SPEECH_LEAD_MS / 1000;
const K_TOO_SLOW_MS: f64 = 2500.0;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiveParams {
    pub first_ms: i32,
    pub interval_ms: i32,
    pub min_ms: i32,
    pub max_ms: i32,
    pub pause_ms: i32,
    pub strict: bool,
    pub hints: String,
    pub language: String,
}

impl Default for LiveParams {
    fn default() -> Self {
        Live::default_params()
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct LiveFed {
    pub level: f32,
    pub muted: bool,
    pub ready: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiveJob {
    pub final_phrase: bool,
    pub start: i32,
    pub end: i32,
    pub samples: usize,
    pub hints: Option<String>,
    pub language: Option<String>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct LiveUpdate {
    pub committed: String,
    pub partial: String,
    pub language: Option<String>,
    pub changed: bool,
    pub done: bool,
}

#[derive(Debug, Clone, Copy)]
struct Job {
    phrase: bool,
    start: i32,
    end: i32,
}

#[derive(Debug, Clone, Copy)]
struct Pace {
    interval_ms: i32,
    busy_percent: i32, // most of the time guesses may take
}

fn pace_for(backend: BackendKind) -> Pace {
    match backend {
        BackendKind::Hexagon => Pace {
            interval_ms: 600,
            busy_percent: 100,
        },
        BackendKind::Gpu | BackendKind::Vulkan => Pace {
            interval_ms: 800,
            busy_percent: 100,
        },
        _ => Pace {
            interval_ms: 1200,
            busy_percent: 50,
        },
    }
}

fn ms_to_samples(ms: f64) -> i64 {
    (ms.clamp(0.0, 3_600_000.0) * (SAMPLE_RATE as f64) / 1000.0) as i64
}

fn is_word_char(c: Utf8Char) -> bool {
    if !c.valid {
        return false;
    }
    if c.cp < 0x80 {
        return unicode::is_letter_or_digit(c.cp);
    }
    !unicode::is_whitespace(c.cp)
        && c.cp >= 0xA0
        && c.cp != 0xA1
        && c.cp != 0xBF
        && !(0x2000..=0x206F).contains(&c.cp)
        && !(0x3000..=0x303F).contains(&c.cp)
        && !(0xFF00..=0xFF0F).contains(&c.cp)
        && c.cp != 0xFF1A
        && c.cp != 0xFF1B
        && c.cp != 0xFF1F
}

// One space between words and none around them, as joining does, so joining never changes earlier
// text. Empty without words.
fn tidy(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut words = false;
    let mut space = false;
    let mut i = 0;
    while i < bytes.len() {
        let c = unicode::decode_utf8(bytes, i);
        if c.valid && unicode::is_whitespace(c.cp) {
            space = !out.is_empty();
        } else {
            if space {
                out.push(' ');
            }
            space = false;
            out.push_str(&s[i..i + c.len]);
            words = words || is_word_char(c);
        }
        i += c.len;
    }
    if words {
        out
    } else {
        String::new()
    }
}

fn ends_with_period(s: &str) -> bool {
    let b = s.as_bytes();
    b.last() == Some(&b'.') && !(b.len() >= 2 && b[b.len() - 2] == b'.')
}

// What follows the last letter or digit: "." in "went home."
fn marks_after(s: &str) -> &str {
    let bytes = s.as_bytes();
    let mut end = 0;
    let mut i = 0;
    while i < bytes.len() {
        let c = unicode::decode_utf8(bytes, i);
        i += c.len;
        if is_word_char(c) {
            end = i;
        }
    }
    &s[end..]
}

fn ends_with_word(s: &str) -> bool {
    !s.is_empty() && marks_after(s).is_empty()
}

fn without_last_two_words(text: &str) -> usize {
    let mut end = text.len();
    for _ in 0..2 {
        if end == 0 {
            break;
        }
        end = text[..end].rfind(' ').unwrap_or_default();
    }
    end
}

// Joining a later phrase may drop a last period.
fn without_last_period(text: &str) -> usize {
    if ends_with_period(text) {
        text.len() - 1
    } else {
        text.len()
    }
}

#[derive(Debug, Clone, Copy)]
struct Word {
    start: usize,
    end: usize,     // in the text, punctuation included
    letters: usize, // letters of all words up to and including this one
}

// Letters and digits in lower case, and the words they are in. Punctuation alone is no word.
struct Letters {
    all: Vec<u32>,
    words: Vec<Word>,
}

impl Letters {
    fn new(s: &str) -> Self {
        let bytes = s.as_bytes();
        let mut all = Vec::new();
        let mut words = Vec::new();
        let mut i = 0;
        while i < bytes.len() {
            if bytes[i] == b' ' {
                i += 1;
                continue;
            }
            let start = i;
            let before = all.len();
            while i < bytes.len() && bytes[i] != b' ' {
                let c = unicode::decode_utf8(bytes, i);
                if is_word_char(c) {
                    all.push(unicode::to_lower_char(c.cp));
                }
                i += c.len;
            }
            if all.len() > before {
                words.push(Word {
                    start,
                    end: i,
                    letters: all.len(),
                });
            }
        }
        Self { all, words }
    }

    fn before(&self, word: usize) -> usize {
        if word == 0 {
            0
        } else {
            self.words[word - 1].letters
        }
    }
}

// Fewest letters to change to turn all of `a` into the first `k` of `b`, for every `k`.
fn changes(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut row: Vec<u32> = (0..=b.len() as u32).collect();
    for &ac in a {
        let mut diagonal = row[0];
        row[0] += 1;
        for k in 1..row.len() {
            let replaced = diagonal + u32::from(ac != b[k - 1]);
            diagonal = row[k];
            row[k] = replaced.min(diagonal + 1).min(row[k - 1] + 1);
        }
    }
    row
}

// Fewest letters to change to turn all of `a` into some stretch of `b` that starts at `k`, for
// every `k`.
fn changes_from(a: &[u32], b: &[u32]) -> Vec<u32> {
    let mut row = vec![0u32; b.len() + 1];
    for &ac in a.iter().rev() {
        let mut diagonal = row[b.len()];
        row[b.len()] += 1;
        for k in (0..b.len()).rev() {
            let replaced = diagonal + u32::from(ac != b[k]);
            diagonal = row[k];
            row[k] = replaced.min(diagonal + 1).min(row[k + 1] + 1);
        }
    }
    row
}

// How many words of `now` were already said in `locked`, which has other spellings or words.
// `followed_by` is what came after `locked` when it was last heard: it shows where to go on when
// the locked words themselves were heard differently.
fn words_said(locked: &Letters, followed_by: &str, now: &Letters) -> usize {
    let before = changes(&locked.all, &now.all);
    let after = changes_from(&Letters::new(followed_by).all, &now.all);
    let locked_len = locked.words.len();
    let distance = |n: usize| n.abs_diff(locked_len);
    let mut best = 0usize;
    let mut fewest = u32::MAX;
    for n in 0..=now.words.len() {
        let at = now.before(n);
        let cost = before[at] + after[at];
        if cost < fewest || (cost == fewest && distance(n) < distance(best)) {
            fewest = cost;
            best = n;
        }
    }
    best
}

fn chunker_params(p: &LiveParams) -> ChunkerParams {
    let mut c = Chunker::default_params();
    c.min_ms = p.min_ms;
    c.max_ms = p.max_ms;
    c.pause_ms = p.pause_ms;
    c
}

struct LiveState {
    pcm: Vec<i16>,
    taken: i32, // samples given to the chunker, in whole 50 ms blocks until finish()
    chunker: Chunker,
    level: f32, // of the last whole block
    finished: bool,
    last_hints: Option<String>,

    // The phrase being spoken: from the last cut on.
    phrase_start: i32,
    edges: SpeechEdges,
    guessed_voice: i32, // where voice ended at the last guess
    phrases: VecDeque<Piece>, // cut, waiting for the worker

    // Pacing, in samples of audio.
    next_guess_at: i64,
    too_slow: bool,
    guess_failed: bool,

    // The job handed out, and retries of blank results.
    job: Option<Job>,
    job_started_at: i32,
    guess_retry: Option<Job>,
    job_is_retry: bool,
    blanks: i32,     // blank results of the first waiting phrase
    locked_end: i32, // where the last locked phrase ended

    // Text. Locked phrases are `merged`; `committed` also has the words of the phrase being spoken
    // that two guesses agreed on. Both start with the same `base` bytes, which no later phrase
    // can change.
    hints: String,
    language: String,
    merged: String,
    committed: String,
    base: usize,
    rest: String,         // what follows `committed` in the newest text
    partial: String,      // `rest` as shown
    guess: String,        // last words heard of the phrase after `merged`
    next_overlaps: bool,  // that phrase starts inside the last locked one
    changed: bool,
    done: bool,
}

impl LiveState {
    fn take_block(&mut self, count: i32, out: &mut LiveFed) {
        let block = self.chunker.capture(&self.pcm, self.taken, count);
        let at = self.taken;
        self.taken += count;
        self.level = block.level;
        out.muted = block.muted;
        if block.muted {
            return;
        }
        self.edges.block(at, count, block.rms > VOICE_RMS);
        if !block.has_piece {
            return;
        }
        self.phrases.push_back(block.piece);
        self.phrase_start = if block.piece.reason == CutReason::Edge {
            (block.piece.end - SAMPLE_RATE).max(0)
        } else {
            block.piece.end
        };
        self.scan_phrase();
    }

    // Voice already heard after a cut belongs to the next phrase.
    fn scan_phrase(&mut self) {
        self.edges = SpeechEdges::new(SAMPLE_RATE);
        self.guessed_voice = self.phrase_start;
        self.guess_failed = false;
        let mut at = self.phrase_start;
        while at < self.taken {
            let n = K_BLOCK.min(self.taken - at);
            self.edges
                .block(at, n, block_rms_short(&self.pcm, at, n) > VOICE_RMS);
            at += K_BLOCK;
        }
    }

    fn guess_start(&self) -> i32 {
        self.phrase_start.max(self.edges.first() - K_LEAD)
    }

    fn guess_due(&self, params: &LiveParams) -> bool {
        if self.finished
            || !self.phrases.is_empty()
            || self.too_slow
            || self.guess_failed
            || self.edges.first() < 0
        {
            return false;
        }
        i64::from(self.taken) >= self.next_guess_at
            && i64::from(self.taken - self.edges.first()) >= ms_to_samples(f64::from(params.first_ms))
            && self.edges.last() - self.guessed_voice >= K_NEW_VOICE
    }

    fn has_work(&self, params: &LiveParams) -> bool {
        !self.phrases.is_empty()
            || (self.finished && !self.done)
            || self.guess_retry.is_some()
            || self.guess_due(params)
    }

    fn pace(
        &mut self,
        params: &LiveParams,
        mut ms: f64,
        backend: BackendKind,
        started_at: i32,
        guess: bool,
    ) {
        if !ms.is_finite() || ms < 0.0 {
            ms = 0.0;
        }
        let p = pace_for(backend);
        let mut wait = ms * 100.0 / f64::from(p.busy_percent);
        if guess {
            let floor = if params.interval_ms > 0 {
                params.interval_ms
            } else {
                p.interval_ms
            };
            wait = wait.max(f64::from(floor));
        }
        self.next_guess_at = i64::from(started_at) + ms_to_samples(wait);
        self.too_slow = ms > K_TOO_SLOW_MS;
    }

    fn joined(&self, text: &str, has_overlap: bool) -> String {
        if text.is_empty() {
            return self.merged.clone();
        }
        if self.merged.is_empty() {
            return text.to_string();
        }
        let all = merge_chunk_texts(&self.merged, text, has_overlap, &self.hints);
        // Never change what later phrases can't change, whatever the joining rules become.
        if all.starts_with(&self.committed[..self.base]) {
            all
        } else {
            format!("{} {text}", self.merged)
        }
    }

    // What `all` adds to `committed`. The words locked early may be written differently in `all`:
    // they stay as they are, and this goes on after them.
    fn rest_of(&self, all: &str) -> String {
        if let Some(tail) = all.strip_prefix(&self.committed) {
            return tail.to_string();
        }
        let locked = &self.committed[self.base..];
        let now = &all[self.base..];
        let locked_letters = Letters::new(locked);
        let now_letters = Letters::new(now);
        let said = words_said(&locked_letters, &self.rest, &now_letters);
        let mut rest = String::new();
        if said > 0 && ends_with_word(&self.committed) {
            rest.push_str(marks_after(&now[..now_letters.words[said - 1].end]));
        }
        if said == now_letters.words.len() {
            return rest;
        }
        if !self.committed.is_empty() {
            rest.push(' ');
        }
        rest.push_str(&now[now_letters.words[said].start..]);
        rest
    }

    // Locks what the last guess and this one both start with, but not the last two words: those
    // change most.
    fn lock_agreed(&mut self, rest: &mut String) {
        let most = without_last_two_words(rest);
        let rb = rest.as_bytes();
        let pb = self.partial.as_bytes();
        let mut same = 0usize;
        let max_i = most.min(pb.len());
        for i in 0..=max_i {
            if (i == rb.len() || rb[i] == b' ') && (i == pb.len() || pb[i] == b' ') {
                same = i;
            }
            if i == rb.len() || i == pb.len() || rb[i] != pb[i] {
                break;
            }
        }
        let agreed = &rest[..same];
        let end = without_last_period(agreed);
        if tidy(&agreed[..end]).is_empty() {
            return;
        }
        self.committed.push_str(&rest[..end]);
        rest.drain(..end);
        self.changed = true;
    }

    fn lock_phrase(&mut self, text: &str) {
        let Some(piece) = self.phrases.front().copied() else {
            return;
        };
        let all = self.joined(text, piece.has_overlap);
        let overlap_follows = piece.reason == CutReason::Edge;
        let mut rest = self.rest_of(&all);
        self.merged = format!("{}{rest}", self.committed);
        // After an overlap, joining may also drop two words.
        let kept = if overlap_follows {
            without_last_two_words(&self.merged)
        } else {
            self.merged.len()
        };
        self.base = self.base.max(without_last_period(&self.merged[..kept]));
        if self.base > self.committed.len() {
            rest = self.merged[self.base..].to_string();
            self.committed = self.merged[..self.base].to_string();
            self.changed = true;
        }
        self.phrases.pop_front();
        self.locked_end = piece.end;
        self.next_overlaps = overlap_follows;
        self.blanks = 0;
        self.guess.clear();
        self.show(rest);
    }

    fn show(&mut self, rest: String) {
        let mut partial = rest.clone();
        self.rest = rest;
        // A model ends every guess with a period.
        if ends_with_period(&partial) {
            partial.pop();
        }
        if partial == self.partial {
            return;
        }
        self.partial = partial;
        self.changed = true;
    }
}

pub struct Live {
    params: LiveParams,
    mu: Mutex<LiveState>,
}

impl Live {
    pub fn default_params() -> LiveParams {
        LiveParams {
            first_ms: 800,
            interval_ms: 0,
            min_ms: 2000,
            max_ms: 20000,
            pause_ms: 700,
            strict: false,
            hints: String::new(),
            language: String::new(),
        }
    }

    pub fn valid_params(p: &LiveParams) -> bool {
        p.first_ms > 0
            && p.interval_ms >= 0
            && p.max_ms <= MAX_PIECE_SAMPLES / (SAMPLE_RATE / 1000)
            && Chunker::valid_params(&chunker_params(p))
    }

    pub fn new(params: LiveParams) -> Self {
        let chunker = Chunker::new(chunker_params(&params));
        let hints = params.hints.clone();
        let language = params.language.clone();
        Self {
            params,
            mu: Mutex::new(LiveState {
                pcm: Vec::new(),
                taken: 0,
                chunker,
                level: 0.0,
                finished: false,
                last_hints: None,
                phrase_start: 0,
                edges: SpeechEdges::new(SAMPLE_RATE),
                guessed_voice: 0,
                phrases: VecDeque::new(),
                next_guess_at: 0,
                too_slow: false,
                guess_failed: false,
                job: None,
                job_started_at: 0,
                guess_retry: None,
                job_is_retry: false,
                blanks: 0,
                locked_end: 0,
                hints,
                language,
                merged: String::new(),
                committed: String::new(),
                base: 0,
                rest: String::new(),
                partial: String::new(),
                guess: String::new(),
                next_overlaps: false,
                changed: false,
                done: false,
            }),
        }
    }

    fn lock_state(&self) -> std::sync::MutexGuard<'_, LiveState> {
        self.mu.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn feed(&self, pcm: &[i16]) -> Result<LiveFed, RoarStatus> {
        let mut st = self.lock_state();
        if st.finished || pcm.len() > (i32::MAX as usize) - st.pcm.len() {
            return Err(RoarStatus::InvalidUse);
        }
        st.pcm.extend_from_slice(pcm);
        let mut out = LiveFed::default();
        while (st.pcm.len() as i32) - st.taken >= K_BLOCK {
            st.take_block(K_BLOCK, &mut out);
        }
        out.level = st.level;
        out.ready = st.has_work(&self.params);
        Ok(out)
    }

    pub fn feed_float(&self, samples: &[f32]) -> Result<LiveFed, RoarStatus> {
        let mut st = self.lock_state();
        if st.finished || samples.len() > (i32::MAX as usize) - st.pcm.len() {
            return Err(RoarStatus::InvalidUse);
        }
        st.pcm.reserve(samples.len());
        st.pcm.extend(samples.iter().copied().map(float_to_pcm16));
        let mut out = LiveFed::default();
        while (st.pcm.len() as i32) - st.taken >= K_BLOCK {
            st.take_block(K_BLOCK, &mut out);
        }
        out.level = st.level;
        out.ready = st.has_work(&self.params);
        Ok(out)
    }

    pub fn finish(&self, hints: Option<&str>) -> Result<FinishResult, RoarStatus> {
        let mut st = self.lock_state();
        if st.finished {
            return Err(RoarStatus::InvalidUse);
        }
        let new_hints = hints.map(str::to_string);
        let mut ignored = LiveFed::default();
        let rem = (st.pcm.len() as i32) - st.taken;
        if rem > 0 {
            st.take_block(rem, &mut ignored);
        }
        let out = st.chunker.finish(self.params.strict);
        if out.kind == FinishKind::Streamed && out.has_tail {
            st.phrases.push_back(out.tail);
        } else if out.kind == FinishKind::Single {
            // Faint sounds without a stretch of speech never cause a cut, so this can be long.
            let mut start = out.start;
            let mut i = 0;
            loop {
                let end = out.end.min(start + MAX_PIECE_SAMPLES);
                st.phrases.push_back(Piece {
                    index: i,
                    start,
                    end,
                    has_overlap: i > 0,
                    reason: if end < out.end {
                        CutReason::Edge
                    } else {
                        CutReason::Stop
                    },
                });
                if end == out.end {
                    break;
                }
                start = end - SAMPLE_RATE;
                i += 1;
            }
        }
        st.last_hints = new_hints;
        st.finished = true;
        Ok(out)
    }

    pub fn next(&self) -> Option<LiveJob> {
        let mut st = self.lock_state();
        if let Some(h) = st.last_hints.take() {
            st.hints = h;
        }
        st.job = None;
        st.job_is_retry = false;
        let job = if let Some(&p) = st.phrases.front() {
            st.guess_retry = None;
            let start = if st.blanks == 1 {
                (p.start + K_SHIFT).min(p.end - 1)
            } else if st.blanks == 2 {
                p.start - K_SHIFT
            } else {
                p.start
            };
            Job {
                phrase: true,
                start,
                end: p.end,
            }
        } else if st.finished {
            st.guess_retry = None;
            if !st.done {
                st.done = true;
                // Words already locked stay, even if the rest of their phrase turned out too short
                // to transcribe.
                if !st.merged.starts_with(&st.committed) {
                    st.merged = format!("{}{}", st.committed, st.rest);
                }
                st.changed = st.changed || st.committed != st.merged || !st.partial.is_empty();
                st.committed = st.merged.clone();
                st.rest.clear();
                st.partial.clear();
            }
            return None;
        } else if let Some(retry) = st.guess_retry.take() {
            st.job_is_retry = true;
            retry
        } else if st.guess_due(&self.params) {
            let start = st.guess_start();
            let end = st.taken;
            st.guessed_voice = st.edges.last();
            Job {
                phrase: false,
                start,
                end,
            }
        } else {
            return None;
        };

        st.job = Some(job);
        st.job_started_at = st.taken;
        Some(LiveJob {
            final_phrase: job.phrase,
            start: job.start,
            end: job.end,
            samples: piece_samples(job.start, job.end),
            hints: if st.hints.is_empty() {
                None
            } else {
                Some(st.hints.clone())
            },
            language: if st.language.is_empty() {
                None
            } else {
                Some(st.language.clone())
            },
        })
    }

    pub fn audio(&self, out: &mut [f32]) -> bool {
        let st = self.lock_state();
        let Some(job) = st.job else {
            return false;
        };
        if out.len() < piece_samples(job.start, job.end) {
            return false;
        }
        pcm16_to_float(&st.pcm, job.start, job.end, out)
    }

    pub fn accept(
        &self,
        text: Option<&str>,
        language: Option<&str>,
        ms: f64,
        backend: BackendKind,
    ) -> RoarStatus {
        let mut st = self.lock_state();
        let Some(job) = st.job else {
            return RoarStatus::InvalidUse;
        };
        let Some(text) = text else {
            st.job = None;
            if !job.phrase {
                st.guess_failed = true;
            }
            return RoarStatus::Ok;
        };
        let mut words = tidy(text);

        if !job.phrase {
            st.job = None;
            let started_at = st.job_started_at;
            st.pace(&self.params, ms, backend, started_at, true);
            if !words.is_empty() {
                let second = !st.guess.is_empty();
                st.guess = words;
                let all = st.joined(&st.guess, st.next_overlaps);
                let mut rest = st.rest_of(&all);
                if second {
                    st.lock_agreed(&mut rest);
                }
                st.show(rest);
            } else if !st.guess.is_empty() && !st.job_is_retry && st.phrases.is_empty() {
                st.guess_retry = Some(Job {
                    phrase: false,
                    start: (job.start + K_SHIFT).min(job.end - 1),
                    end: job.end,
                });
            }
            return RoarStatus::Ok;
        }

        if words.is_empty() && !st.guess.is_empty() {
            // The model showed words for this phrase and now hears nothing: try from slightly
            // later, then slightly earlier.
            st.blanks += 1;
            if let Some(front) = st.phrases.front() {
                let floor = if front.has_overlap { 0 } else { st.locked_end };
                if st.blanks == 2 && front.start - K_SHIFT < floor {
                    st.blanks += 1;
                }
            }
            if st.blanks <= 2 {
                st.job = None;
                return RoarStatus::Ok;
            }
            words = st.guess.clone();
        }
        if st.language.is_empty()
            && !words.is_empty()
            && let Some(lang) = language
            && !lang.is_empty()
        {
            st.language = lang.to_string();
        }
        st.lock_phrase(&words);
        st.job = None;
        let started_at = st.job_started_at;
        st.pace(&self.params, ms, backend, started_at, false);
        RoarStatus::Ok
    }

    pub fn text(&self) -> LiveUpdate {
        let mut st = self.lock_state();
        let out = LiveUpdate {
            committed: st.committed.clone(),
            partial: st.partial.clone(),
            language: if st.language.is_empty() {
                None
            } else {
                Some(st.language.clone())
            },
            changed: st.changed,
            done: st.done,
        };
        st.changed = false;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::thread;

    const K_MS: usize = (SAMPLE_RATE / 1000) as usize;

    fn tone(ms: usize, amplitude: f64) -> Vec<i16> {
        let mut v = Vec::with_capacity(ms * K_MS);
        for i in 0..(ms * K_MS) {
            let s = 32767.0
                * amplitude
                * (2.0 * std::f64::consts::PI * 440.0 * (i as f64) / 16000.0).sin();
            v.push(s as i16);
        }
        v
    }

    fn tone_default(ms: usize) -> Vec<i16> {
        tone(ms, 0.3)
    }

    fn quiet(ms: usize) -> Vec<i16> {
        // A live microphone is never exactly zero.
        (0..(ms * K_MS)).map(|i| if i % 2 != 0 { 3 } else { -3 }).collect()
    }

    struct Session {
        live: Live,
        committed: String,
        partial: String,
        changed: bool,
        done: bool,
        job: LiveJob,
    }

    impl Session {
        fn new() -> Self {
            Self::with_params(Live::default_params())
        }

        fn with_params(params: LiveParams) -> Self {
            assert!(Live::valid_params(&params));
            Self {
                live: Live::new(params),
                committed: String::new(),
                partial: String::new(),
                changed: false,
                done: false,
                job: LiveJob::default(),
            }
        }

        fn feed(&self, pcm: &[i16]) -> LiveFed {
            self.live.feed(pcm).expect("feed ok")
        }

        fn feed_until_ready(&self, pcm: &[i16], from_ms: usize) -> usize {
            let total = pcm.len() / K_MS;
            let mut at = from_ms;
            while at < total {
                let fed = self.live.feed(&pcm[at * K_MS..(at + 50) * K_MS]).expect("feed ok");
                if fed.ready {
                    return at + 50;
                }
                at += 50;
            }
            total
        }

        fn next(&mut self) -> bool {
            match self.live.next() {
                Some(j) => {
                    self.job = j;
                    true
                }
                None => false,
            }
        }

        fn update(&mut self) {
            let u = self.live.text();
            assert!(
                u.committed.starts_with(&self.committed),
                "committed changed from {:?} to {:?}",
                self.committed,
                u.committed
            );
            self.changed = u.committed != self.committed || self.partial != u.partial;
            assert_eq!(u.changed, self.changed);
            self.committed = u.committed;
            self.partial = u.partial;
            self.done = u.done;
            if self.done {
                assert_eq!(self.partial, "");
            }
        }

        fn accept(&mut self, text: Option<&str>, ms: f64, backend: BackendKind, lang: Option<&str>) {
            assert_eq!(self.live.accept(text, lang, ms, backend), RoarStatus::Ok);
            self.update();
        }

        fn guess(&mut self, text: &str) {
            self.guess_paced(text, 100.0, BackendKind::Hexagon);
        }

        fn guess_paced(&mut self, text: &str, ms: f64, backend: BackendKind) {
            assert!(self.next());
            assert!(!self.job.final_phrase);
            self.accept(Some(text), ms, backend, None);
        }

        fn guess_opt(&mut self, text: Option<&str>) {
            assert!(self.next());
            assert!(!self.job.final_phrase);
            self.accept(text, 100.0, BackendKind::Hexagon, None);
        }

        fn phrase(&mut self, text: &str) {
            self.phrase_lang(Some(text), None);
        }

        fn phrase_lang(&mut self, text: Option<&str>, lang: Option<&str>) {
            assert!(self.next());
            assert!(self.job.final_phrase);
            self.accept(text, 100.0, BackendKind::Hexagon, lang);
        }

        fn finish(&self) -> FinishKind {
            self.live.finish(None).expect("finish ok").kind
        }

        fn finish_hints(&self, hints: &str) -> FinishKind {
            self.live.finish(Some(hints)).expect("finish ok").kind
        }

        fn end(&mut self) {
            assert!(!self.next());
            self.update();
            assert!(self.done);
        }
    }

    fn two(s: &mut Session, first: &str, second: &str) {
        s.feed(&tone_default(1000));
        s.guess(first);
        s.feed(&tone_default(1000));
        s.guess(second);
    }

    // Minimal deterministic PRNG matching the spirit of std::mt19937 for fuzz coverage.
    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            // xorshift64*
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            ((x.wrapping_mul(0x2545_F491_4F6C_DD1D)) >> 32) as u32
        }
        fn pick(&mut self, n: usize) -> usize {
            (self.next_u32() as usize) % n
        }
    }

    #[test]
    fn params_and_bad_arguments() {
        let mut p = Live::default_params();
        assert_eq!(p.first_ms, 800);
        assert_eq!(p.interval_ms, 0);
        assert_eq!(p.min_ms, 2000);
        assert_eq!(p.max_ms, 20000);
        assert_eq!(p.pause_ms, 700);
        p.max_ms = 30001;
        assert!(!Live::valid_params(&p));
        let mut p = Live::default_params();
        p.first_ms = 0;
        assert!(!Live::valid_params(&p));

        let live = Live::new(Live::default_params());
        assert!(!live.feed(&[]).unwrap().ready);
        assert_eq!(
            live.accept(Some("x"), None, 1.0, BackendKind::Cpu),
            RoarStatus::InvalidUse
        );
        let mut f = [0.0f32; 1];
        assert!(!live.audio(&mut f));
        assert!(live.next().is_none());
        assert!(live.finish(None).is_ok());
        assert_eq!(live.finish(None), Err(RoarStatus::InvalidUse));
        assert_eq!(live.feed(&[1i16]), Err(RoarStatus::InvalidUse));
    }

    #[test]
    fn silence_asks_for_nothing() {
        let mut s = Session::new();
        assert!(!s.feed(&quiet(60000)).ready);
        assert!(!s.next());
        assert_eq!(s.finish(), FinishKind::Silent);
        s.end();
        assert_eq!(s.committed, "");
    }

    #[test]
    fn muted_microphone_is_reported() {
        let s = Session::new();
        assert!(!s.feed(&vec![0i16; 900 * K_MS]).muted);
        assert!(s.feed(&vec![0i16; 200 * K_MS]).muted);
    }

    #[test]
    fn first_guess_needs_800_ms_of_speech_then_new_voice() {
        let mut s = Session::new();
        s.feed(&quiet(1000));
        assert_eq!(s.feed_until_ready(&tone_default(2000), 0), 800);
        assert!(s.next());
        assert!(!s.job.final_phrase);
        assert_eq!(s.job.start, (700 * K_MS) as i32); // 300 ms before the speech
        assert_eq!(s.job.end, (1800 * K_MS) as i32);
        let mut audio = vec![0.0f32; s.job.samples];
        let short_len = audio.len() - 1;
        assert!(!s.live.audio(&mut audio[..short_len]));
        assert!(s.live.audio(&mut audio));
        s.accept(Some("Hello."), 100.0, BackendKind::Hexagon, None);
        assert_eq!(s.partial, "Hello");
        assert_eq!(s.committed, "");
        // Only silence follows, under a pause: the interval passes, but there is nothing new.
        assert!(!s.feed(&quiet(650)).ready);
    }

    #[test]
    fn guesses_pace_themselves_by_processor() {
        let cases = [
            (BackendKind::Hexagon, 100.0, 600),
            (BackendKind::Hexagon, 1500.0, 1500),
            (BackendKind::Vulkan, 100.0, 800),
            (BackendKind::Gpu, 100.0, 800),
            (BackendKind::Cpu, 100.0, 1200),
            (BackendKind::Cpu, 900.0, 1800),
        ];
        for (backend, ms, wait) in cases {
            let mut s = Session::new();
            let speech = tone_default(8000);
            let at = s.feed_until_ready(&speech, 0);
            s.guess_paced("One", ms, backend);
            assert_eq!(s.feed_until_ready(&speech, at) - at, wait);
        }
        let mut p = Live::default_params();
        p.interval_ms = 300;
        let mut s = Session::with_params(p);
        let speech = tone_default(8000);
        let at = s.feed_until_ready(&speech, 0);
        s.guess_paced("One", 100.0, BackendKind::Cpu);
        assert_eq!(s.feed_until_ready(&speech, at) - at, 300);
    }

    #[test]
    fn slow_engine_only_locks_phrases_until_it_is_fast_again() {
        let mut s = Session::new();
        s.feed_until_ready(&tone_default(900), 0);
        s.guess_paced("One", 2600.0, BackendKind::Cpu);
        assert!(!s.feed(&tone_default(8000)).ready);
        assert!(s.feed(&quiet(800)).ready);
        s.phrase("One two.");
        assert_eq!(s.committed, "One two");
        assert!(s.feed(&tone_default(1000)).ready);
        s.guess("Three");
        assert_eq!(s.partial, ". Three");
    }

    #[test]
    fn only_one_guess_waits_however_much_audio_came() {
        let mut s = Session::new();
        s.feed(&tone_default(5000));
        s.guess("One");
        s.feed(&tone_default(5000));
        assert!(s.next());
        assert_eq!(s.job.end, (10000 * K_MS) as i32);
        s.accept(Some("One two"), 100.0, BackendKind::Hexagon, None);
        assert!(!s.next());
    }

    #[test]
    fn pause_locks_and_period_waits_for_the_next_phrase() {
        let mut s = Session::new();
        s.feed(&tone_default(2500));
        s.guess("I went.");
        s.feed(&quiet(800));
        s.phrase("I went home.");
        assert_eq!(s.committed, "I went home");
        assert_eq!(s.partial, "");
        s.feed(&tone_default(2500));
        s.guess("and slept."); // carries on: the held period was only a pause for thought
        assert_eq!(s.partial, " and slept");
        s.feed(&quiet(800));
        s.phrase("And slept.");
        assert_eq!(s.committed, "I went home and slept");
        s.feed(&tone_default(2500));
        s.guess("Today I woke up.");
        assert_eq!(s.partial, ". Today I woke up");
        assert_eq!(s.finish(), FinishKind::Streamed);
        s.phrase("Today I woke up.");
        s.end();
        assert_eq!(s.committed, "I went home and slept. Today I woke up.");
    }

    #[test]
    fn words_two_guesses_agree_on_lock_but_for_the_last_two() {
        let mut s = Session::new();
        s.feed(&tone_default(1000));
        s.guess("Open the settings and turn.");
        assert_eq!(s.committed, ""); // one guess locks nothing
        s.feed(&tone_default(1000));
        s.guess("Open the settings and turn on.");
        assert_eq!(s.committed, "Open the settings and");
        assert_eq!(s.partial, " turn on");
        s.feed(&tone_default(1000));
        s.guess("Open the settings and turn on live text.");
        assert_eq!(s.committed, "Open the settings and turn on");
        assert_eq!(s.partial, " live text");
        s.feed(&tone_default(1000));
        s.guess("Open the settings and turn on life tax now please."); // no agreement
        assert_eq!(s.committed, "Open the settings and turn on");
        assert_eq!(s.partial, " life tax now please");
        s.feed(&quiet(800));
        s.phrase("Open the settings and turn on live text now, please.");
        assert_eq!(
            s.committed,
            "Open the settings and turn on live text now, please"
        );
        assert_eq!(s.partial, "");
        s.finish();
        s.end();
        assert_eq!(
            s.committed,
            "Open the settings and turn on live text now, please."
        );
    }

    #[test]
    fn early_locks_hold_a_period_back_and_carry_on_after_a_phrase() {
        let mut s = Session::new();
        two(&mut s, "I went home. Today I", "I went home. Today I");
        assert_eq!(s.committed, "I went home");
        assert_eq!(s.partial, ". Today I");
        s.feed(&quiet(800));
        s.phrase("I went home and today.");
        assert_eq!(s.committed, "I went home and today");
        two(&mut s, "I slept until noon again", "I slept until noon again");
        assert_eq!(s.committed, "I went home and today. I slept until");
        assert_eq!(s.partial, " noon again");
        s.finish();
        s.phrase("And I slept until noon."); // held period would now be dropped, but it is locked
        s.end();
        assert_eq!(s.committed, "I went home and today. I slept until noon.");
    }

    #[test]
    fn short_or_unspaced_guesses_never_lock_early() {
        for text in ["Yes.", "Turn on.", ". . .", "你好你好"] {
            let mut s = Session::new();
            two(&mut s, text, text);
            assert_eq!(s.committed, "", "case {text:?}");
        }
    }

    #[test]
    fn a_phrase_heard_differently_goes_on_after_its_locked_words() {
        let cases = [
            (
                "run npm run check and fix it",
                "Run NPM. Run check, and fix it all.",
                "run npm run check and fix it all.",
            ),
            (
                "update the model pin.kt and then rerun it",
                "Update the modelpin.kt and then rerun it.",
                "update the model pin.kt and then rerun it.",
            ),
            (
                "update the modelpin.kt and then rerun it",
                "Update the model pin.kt and then rerun it.",
                "update the modelpin.kt and then rerun it.",
            ),
            (
                "about fifteen files were changed",
                "About 15 files were changed today.",
                "about fifteen files were changed today.",
            ),
            (
                "fifteen hundred and two files were",
                "1502 files were changed.",
                "fifteen hundred and two files were changed.",
            ),
            (
                "um so I think we should",
                "So I think we should go.",
                "um so I think we should go.",
            ),
            (
                "I think we should",
                "Well, I think we should go.",
                "I think we should go.",
            ),
            (
                "no no no no no",
                "No no no no no no no.",
                "no no no no no no no.",
            ),
            (
                "send it to the home lab now",
                "Send it.",
                "send it to the home.", // locked words are never taken back
            ),
            (
                "the file is in the my-app folder",
                "The file is in the, um, my-app folder.",
                "the file is in the, um, my-app folder.",
            ),
            (
                "open the file and close the",
                "Open the filename and close the door.",
                "open the file and close the door.",
            ),
        ];
        for (guess, phrase, text) in cases {
            let mut s = Session::new();
            two(&mut s, guess, guess);
            assert!(!s.committed.is_empty());
            s.finish();
            s.phrase(phrase);
            s.end();
            assert_eq!(s.committed, text, "guess={guess:?} phrase={phrase:?}");
        }
    }

    #[test]
    fn a_blank_phrase_keeps_locked_words_and_the_last_guess() {
        let mut s = Session::new();
        two(
            &mut s,
            "stop and do not delete anything",
            "stop and do not delete anything",
        );
        assert_eq!(s.committed, "stop and do not");
        s.finish();
        while s.next() {
            s.accept(Some(""), 100.0, BackendKind::Hexagon, None);
        }
        s.end();
        assert_eq!(s.committed, "stop and do not delete anything");
    }

    #[test]
    fn early_locks_across_a_forced_cut() {
        let mut s = Session::new();
        two(
            &mut s,
            "the quick brown fox jumped over",
            "the quick brown fox jumped over",
        );
        assert_eq!(s.committed, "the quick brown fox");
        s.feed(&tone_default(18000));
        // The phrase ends with words already locked: joining the next one still finds the overlap.
        s.phrase("the quick brown fox");
        assert_eq!(s.committed, "the quick brown fox");
        two(
            &mut s,
            "brown fox jumped over the lazy dog",
            "brown fox jumped over the lazy dog",
        );
        assert_eq!(s.committed, "the quick brown fox jumped over the");
        assert_eq!(s.partial, " lazy dog");
        s.finish();
        s.phrase("brown fox jumped over the lazy dog.");
        s.end();
        assert_eq!(
            s.committed,
            "the quick brown fox jumped over the lazy dog."
        );
    }

    #[test]
    fn partial_keeps_ellipsis_and_other_marks() {
        let mut s = Session::new();
        s.feed(&tone_default(1000));
        s.guess("Well...");
        assert_eq!(s.partial, "Well...");
        s.feed(&tone_default(1000));
        s.guess("Well, really?");
        assert_eq!(s.partial, "Well, really?");
        s.feed(&tone_default(1000));
        s.guess("  Well,\n really.. ");
        assert_eq!(s.partial, "Well, really..");
    }

    #[test]
    fn forced_cut_holds_two_words_back() {
        let mut s = Session::new();
        s.feed(&tone_default(20000));
        assert!(s.next());
        assert!(s.job.final_phrase);
        let end = s.job.end;
        s.accept(
            Some("the quick brown fox jumped ovr"),
            100.0,
            BackendKind::Hexagon,
            None,
        );
        assert_eq!(s.committed, "the quick brown fox");
        assert_eq!(s.partial, " jumped ovr");
        s.feed(&tone_default(4000));
        assert_eq!(s.finish(), FinishKind::Streamed);
        assert!(s.next());
        assert_eq!(s.job.start, end - SAMPLE_RATE); // overlap
        s.accept(
            Some("fox jumped over the dog."),
            100.0,
            BackendKind::Hexagon,
            None,
        );
        s.end();
        assert_eq!(s.committed, "the quick brown fox jumped over the dog.");
    }

    #[test]
    fn blank_guess_is_retried_once_and_never_clears_text() {
        let mut s = Session::new();
        s.feed(&tone_default(1000));
        s.guess("Stop");
        s.feed(&tone_default(1000));
        assert!(s.next());
        let start = s.job.start;
        let end = s.job.end;
        s.accept(Some(" . "), 100.0, BackendKind::Hexagon, None);
        assert_eq!(s.partial, "Stop");
        assert!(s.next());
        assert_eq!(s.job.start, start + (50 * K_MS) as i32);
        assert_eq!(s.job.end, end);
        s.accept(Some(""), 100.0, BackendKind::Hexagon, None);
        assert_eq!(s.partial, "Stop");
        assert!(!s.next());
    }

    #[test]
    fn blank_phrase_is_retried_both_ways_then_keeps_what_was_shown() {
        for blanks in 1..=3 {
            let mut s = Session::new();
            s.feed(&tone_default(2500));
            s.feed(&quiet(800));
            s.phrase("Hello.");
            let first_end = s.job.end;
            s.feed(&tone_default(2500));
            s.guess("Stop, don't delete anything.");
            s.feed(&quiet(800));
            assert!(s.next());
            let start = s.job.start;
            assert_eq!(start, first_end);
            s.accept(Some(""), 100.0, BackendKind::Hexagon, None);
            assert_eq!(s.partial, ". Stop, don't delete anything");
            assert!(s.next());
            assert!(s.job.final_phrase);
            assert_eq!(s.job.start, start + (50 * K_MS) as i32);
            s.accept(
                Some(if blanks == 1 { "Stop, do not." } else { "" }),
                100.0,
                BackendKind::Hexagon,
                None,
            );
            assert!(!s.next());
            assert_eq!(
                s.committed,
                if blanks == 1 {
                    "Hello. Stop, do not"
                } else {
                    "Hello. Stop, don't delete anything"
                }
            );
        }
        // Speech after a silence: a finished recording's only phrase starts later than 0.
        let mut s = Session::new();
        s.feed(&quiet(1000));
        s.feed(&tone_default(1500));
        s.guess("Stop.");
        s.finish();
        assert!(s.next());
        let start = s.job.start;
        s.accept(Some(""), 100.0, BackendKind::Hexagon, None);
        assert!(s.next());
        assert_eq!(s.job.start, start + (50 * K_MS) as i32);
        s.accept(Some(""), 100.0, BackendKind::Hexagon, None);
        assert!(s.next());
        assert_eq!(s.job.start, start - (50 * K_MS) as i32);
        s.accept(Some("Stop it."), 100.0, BackendKind::Hexagon, None);
        s.end();
        assert_eq!(s.committed, "Stop it.");
    }

    #[test]
    fn blank_phrase_without_shown_words_is_just_blank() {
        let mut s = Session::new();
        s.feed(&tone_default(2500));
        s.feed(&quiet(800));
        s.phrase("");
        assert!(!s.next());
        s.finish();
        s.end();
        assert_eq!(s.committed, "");
    }

    #[test]
    fn words_in_any_script_count() {
        for text in ["你好。", "Привет", "\u{103A0}", "42"] {
            let mut s = Session::new();
            s.feed(&tone_default(1000));
            s.guess(text);
            assert_eq!(s.partial, text);
        }
        let mut s = Session::new();
        s.feed(&tone_default(1000));
        s.guess("。…"); // punctuation alone
        assert_eq!(s.partial, "");
    }

    #[test]
    fn failures() {
        let mut s = Session::new();
        s.feed(&tone_default(1000));
        s.guess("One");
        s.feed(&tone_default(1000));
        s.guess_opt(None); // skipped: guessing rests until the next phrase
        assert_eq!(s.partial, "One");
        assert!(!s.feed(&tone_default(3000)).ready);
        s.feed(&quiet(800));
        s.phrase_lang(None, None); // stays due
        assert_eq!(s.committed, "");
        assert!(s.next());
        assert!(s.job.final_phrase);
        assert!(s.next()); // also when never answered, as after a cancel
        s.accept(Some("One two."), 100.0, BackendKind::Hexagon, None);
        assert_eq!(s.committed, "One two");
        assert!(s.feed(&tone_default(1000)).ready);
    }

    #[test]
    fn a_cut_during_a_guess() {
        let mut s = Session::new();
        s.feed(&tone_default(2500));
        assert!(s.next());
        assert!(!s.job.final_phrase);
        s.feed(&quiet(800)); // the phrase ends while the guess runs
        s.accept(Some("Hello the"), 100.0, BackendKind::Hexagon, None);
        assert_eq!(s.partial, "Hello the");
        s.phrase("Hello there.");
        assert_eq!(s.committed, "Hello there");
        assert_eq!(s.partial, "");
    }

    #[test]
    fn stopping_during_a_guess() {
        let mut s = Session::new();
        s.feed(&tone_default(1500));
        assert!(s.next());
        assert_eq!(s.finish(), FinishKind::Single);
        s.accept(Some("Yes"), 100.0, BackendKind::Hexagon, None);
        s.phrase("Yes!");
        s.end();
        assert_eq!(s.committed, "Yes!");
    }

    #[test]
    fn language_is_carried_and_hints_can_change_at_the_end() {
        let mut p = Live::default_params();
        let mut hints = String::from("Roar");
        p.hints = hints.clone();
        let mut s = Session::with_params(p);
        hints.replace_range(.., "xxxx"); // copied
        s.feed(&tone_default(2500));
        assert!(s.next());
        assert_eq!(s.job.language, None);
        assert_eq!(s.job.hints.as_deref(), Some("Roar"));
        s.accept(Some("Hola"), 100.0, BackendKind::Cpu, Some("pt")); // guess doesn't settle lang
        s.feed(&quiet(800));
        assert!(s.next());
        assert_eq!(s.job.language, None);
        s.accept(Some("Hola."), 100.0, BackendKind::Cpu, Some("es"));
        s.feed(&tone_default(1500));
        s.finish_hints("Madrid");
        assert!(s.next());
        assert_eq!(s.job.language.as_deref(), Some("es"));
        assert_eq!(s.job.hints.as_deref(), Some("Madrid"));
    }

    #[test]
    fn faint_sounds_never_make_a_piece_over_30_s() {
        let mut s = Session::new();
        let blip = tone_default(100);
        for _ in 0..10 {
            s.feed(&quiet(7000));
            s.feed(&blip);
        }
        assert_eq!(s.finish(), FinishKind::Single);
        let mut pieces = 0;
        while s.next() {
            assert!(s.job.end - s.job.start <= MAX_PIECE_SAMPLES);
            s.accept(Some(""), 100.0, BackendKind::Hexagon, None);
            pieces += 1;
        }
        assert_eq!(pieces, 3);
        s.update();
        assert!(s.done);
    }

    #[test]
    fn float_and_odd_block_sizes_give_the_same_jobs() {
        let mut all = quiet(300);
        all.extend(tone_default(2500));
        all.extend(quiet(900));
        all.extend(tone_default(1200));

        let cuts = |block: usize, as_float: bool| {
            let mut s = Session::new();
            let mut at = 0;
            while at < all.len() {
                let n = block.min(all.len() - at);
                if as_float {
                    let f: Vec<f32> = all[at..at + n]
                        .iter()
                        .map(|&x| (x as f32) / 32768.0)
                        .collect();
                    s.live.feed_float(&f).expect("feed_float ok");
                } else {
                    s.live.feed(&all[at..at + n]).expect("feed ok");
                }
                at += n;
            }
            s.finish();
            let mut out = Vec::new();
            while s.next() {
                out.push(s.job.start);
                out.push(s.job.end);
                s.accept(Some("x"), 100.0, BackendKind::Hexagon, None);
            }
            out
        };

        let expected = cuts(800, false);
        assert_eq!(expected.len(), 4);
        assert_eq!(cuts(777, false), expected);
        assert_eq!(cuts(1, true), expected);
        assert_eq!(cuts(all.len(), true), expected);
    }

    #[test]
    fn committed_only_grows_whatever_the_model_says() {
        let words = [
            "and", "And", "the", "Dr.", "well...", "I", "I'm", "Madrid.", "to", "U.S.", "ok?",
            "the.", ".", "...", "a", "Él",
        ];
        let answer = |s: &mut Session, rng: &mut Rng| {
            while s.next() {
                let mut text = String::new();
                for _ in 0..rng.pick(8) {
                    text.push_str(words[rng.pick(words.len())]);
                    text.push_str(if rng.pick(5) != 0 { " " } else { "  \n" });
                }
                let maybe = if rng.pick(12) != 0 {
                    Some(text.as_str())
                } else {
                    None
                };
                let ms = rng.pick(1500) as f64;
                let backend = if rng.pick(2) != 0 {
                    BackendKind::Cpu
                } else {
                    BackendKind::Vulkan
                };
                s.accept(maybe, ms, backend, None);
                if rng.pick(3) == 0 {
                    break;
                }
            }
            s.update();
        };
        let mut rng = Rng(7);
        for _ in 0..150 {
            let mut s = Session::new();
            for _ in 0..12 {
                let blocks = 2 + rng.pick(6);
                for _ in 0..blocks {
                    let ms = if rng.pick(25) != 0 { 900 } else { 9000 };
                    s.feed(&tone_default(ms));
                    answer(&mut s, &mut rng);
                }
                let qms = 100 + rng.pick(1200);
                s.feed(&quiet(qms));
                answer(&mut s, &mut rng);
            }
            s.finish();
            for _ in 0..1000 {
                if s.done {
                    break;
                }
                answer(&mut s, &mut rng);
            }
            assert!(s.done);
        }
    }

    #[test]
    fn feeding_while_the_worker_works() {
        let live = Arc::new(Live::new(Live::default_params()));
        let fed = Arc::new(AtomicBool::new(false));
        let live_mic = Arc::clone(&live);
        let fed_mic = Arc::clone(&fed);

        let mic = thread::spawn(move || {
            let speech = tone_default(50);
            let pause = quiet(50);
            for i in 0..3000 {
                let buf = if i % 80 < 60 { &speech } else { &pause };
                let _ = live_mic.feed(buf);
            }
            let _ = live_mic.finish(Some("Roar"));
            fed_mic.store(true, Ordering::SeqCst);
        });

        let mut committed = String::new();
        let mut partial = String::new();
        let mut done = false;
        while !done {
            if let Some(job) = live.next() {
                let mut audio = vec![0.0f32; job.samples];
                assert!(live.audio(&mut audio));
                assert_eq!(
                    live.accept(Some("more words."), None, 100.0, BackendKind::Hexagon),
                    RoarStatus::Ok
                );
            }
            let u = live.text();
            assert!(
                u.committed.starts_with(&committed),
                "committed shrunk: {committed:?} -> {:?}",
                u.committed
            );
            let changed = u.committed != committed || partial != u.partial;
            assert_eq!(u.changed, changed);
            committed = u.committed;
            partial = u.partial;
            done = u.done;
            if done {
                assert_eq!(partial, "");
            }
        }
        mic.join().unwrap();
        assert!(fed.load(Ordering::SeqCst));
        assert!(!committed.is_empty());
    }
}
