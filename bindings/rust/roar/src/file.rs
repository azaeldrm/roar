#![forbid(unsafe_code)]

//! One-call WAV file transcription built on Roar's [`Engine`] and [`wav`](crate::wav) primitives.

use std::fs;
use std::path::Path;

use crate::cancel::Canceller;
use crate::catalog::ModelInfo;
use crate::engine::{Engine, RunOptions, Transcript};
use crate::error::{Error, Result};
use crate::{wav, MAX_PIECE_SAMPLES};

/// Options for [`transcribe_file`] and [`SharedEngine::transcribe_file`](crate::SharedEngine::transcribe_file).
///
/// For built-in catalog models, construct with [`FileOptions::for_model`] so `strict` and
/// `accepts_hints` match the catalog entry. For custom models, [`FileOptions::new`] defaults to
/// `strict = false` and `accepts_hints = true`.
#[derive(Debug, Clone)]
pub struct FileOptions {
    strict: bool,
    accepts_hints: bool,
    hints: Option<String>,
    language: Option<String>,
    canceller: Option<Canceller>,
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
            canceller: None,
            job: 0,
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

    /// Attaches a [`Canceller`] and non-zero `job` identifier to cancel this call from another thread.
    pub fn canceller(mut self, canceller: &Canceller, job: i64) -> Self {
        self.canceller = Some(canceller.clone());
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

    pub(crate) fn to_run_options(&self) -> RunOptions {
        let mut opts = RunOptions::new();
        if self.accepts_hints {
            if let Some(h) = self.hints.as_deref().filter(|s| !s.is_empty()) {
                opts = opts.hints(h);
            }
        }
        if let Some(lang) = normalize_language(self.language.as_deref()) {
            opts = opts.language(lang);
        }
        if let Some(c) = &self.canceller {
            opts = opts.canceller(c, self.job);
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
///
/// Recordings up to 30 seconds ([`MAX_PIECE_SAMPLES`]) run through [`Engine::transcribe`];
/// longer recordings run through [`Engine::transcribe_long`] using `options`'s `strict` setting.
/// Hints are forwarded only when the model accepts hints.
pub fn transcribe_file(
    engine: &mut Engine,
    path: impl AsRef<Path>,
    options: &FileOptions,
) -> Result<Transcript> {
    let bytes =
        fs::read(path.as_ref()).map_err(|e| Error::io(format!("failed to read WAV file: {e}")))?;
    let samples = wav::read(&bytes)?;
    let run_opts = options.to_run_options();
    if samples.len() <= MAX_PIECE_SAMPLES {
        engine.transcribe(&samples, &run_opts)
    } else {
        engine.transcribe_long(&samples, options.strict, &run_opts)
    }
}
