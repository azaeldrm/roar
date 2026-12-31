#![forbid(unsafe_code)]

//! One-call WAV file transcription built on Roar's [`Engine`] and [`wav`](crate::wav) primitives.

use std::fs;
use std::path::Path;

use crate::catalog::ModelInfo;
use crate::engine::{next_job, Engine, TranscribeOptions, TranscribeResult};
use crate::error::{Error, Result};
use crate::wav;

/// Options for [`transcribe_file`] and [`SharedEngine::transcribe_file`](crate::SharedEngine::transcribe_file).
#[derive(Debug, Clone)]
pub struct FileOptions {
    strict: bool,
    accepts_hints: bool,
    hints: Option<String>,
    language: Option<String>,
    job: i64,
}

impl Default for FileOptions {
    fn default() -> Self {
        Self::new()
    }
}

impl FileOptions {
    /// Creates options for a custom model (`strict = false`, `accepts_hints = true`).
    pub fn new() -> Self {
        Self {
            strict: false,
            accepts_hints: true,
            hints: None,
            language: None,
            job: next_job(),
        }
    }

    /// Creates options populated with `strict` and `accepts_hints` from a built-in [`ModelInfo`].
    pub fn for_model(info: &ModelInfo) -> Self {
        Self {
            strict: info.strict,
            accepts_hints: info.hints,
            ..Self::new()
        }
    }

    /// Overrides whether stricter speech detection is used when splitting audio longer than 30 s.
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Overrides whether vocabulary/prompt hints may be forwarded to the model.
    pub fn accepts_hints(mut self, accepts_hints: bool) -> Self {
        self.accepts_hints = accepts_hints;
        self
    }

    /// Sets `", "`-separated hints (most important last). Ignored if `accepts_hints` is `false`.
    pub fn hints(mut self, hints: impl Into<String>) -> Self {
        self.hints = Some(hints.into());
        self
    }

    /// Sets a short language code (for example `"en"`), bypassing language detection.
    pub fn language(mut self, language: impl Into<String>) -> Self {
        self.language = Some(language.into());
        self
    }

    /// Overrides the job identifier (`0` lets the engine allocate one).
    pub fn job(mut self, job: i64) -> Self {
        self.job = job;
        self
    }

    /// Returns whether strict speech detection is enabled.
    pub fn is_strict(&self) -> bool {
        self.strict
    }

    /// Returns whether hints will be forwarded to the model.
    pub fn model_accepts_hints(&self) -> bool {
        self.accepts_hints
    }

    pub(crate) fn to_transcribe_options(&self) -> TranscribeOptions {
        let mut opts = TranscribeOptions::new()
            .job(self.job)
            .strict(self.strict);
        if self.accepts_hints {
            if let Some(h) = self.hints.as_deref().filter(|s| !s.is_empty()) {
                opts = opts.hints(h);
            }
        }
        if let Some(lang) = normalize_language(self.language.as_deref()) {
            opts = opts.language(lang);
        }
        opts
    }
}

pub(crate) fn normalize_language(lang: Option<&str>) -> Option<String> {
    let raw = lang?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some(trimmed.to_ascii_lowercase())
}

/// Reads a 16 kHz mono WAV file from `path` and transcribes it with `engine`.
pub fn transcribe_file(
    engine: &Engine,
    path: impl AsRef<Path>,
    options: &FileOptions,
) -> Result<TranscribeResult> {
    let bytes =
        fs::read(path.as_ref()).map_err(|e| Error::internal(format!("failed to read WAV file: {e}")))?;
    let samples = wav::read(&bytes)?;
    let opts = options.to_transcribe_options();
    engine.transcribe(&samples, &opts, None)
}
