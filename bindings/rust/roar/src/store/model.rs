//! Custom model specifications and resolved model metadata.

use std::path::{Path, PathBuf};

use crate::file::FileOptions;
use crate::session::DictationOptions;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum CustomSource {
    Url {
        url: String,
        sha256: String,
        size: Option<u64>,
    },
    LocalPath {
        path: PathBuf,
        sha256: Option<String>,
    },
}

/// Specification for a user-supplied custom model registered with [`ModelStore`].
///
/// Construct with [`CustomModel::from_url`] (requires an HTTPS URL and 64-char hex SHA-256;
/// size is optional) or [`CustomModel::from_path`] (caller-owned local GGUF file; SHA-256 is
/// optional). Defaults: `strict = false`, `hints = true`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CustomModel {
    pub(super) id: String,
    pub(super) name: Option<String>,
    pub(super) strict: bool,
    pub(super) hints: bool,
    pub(super) source: CustomSource,
}

impl CustomModel {
    /// Creates a downloadable custom model backed by an HTTPS URL and expected SHA-256 digest.
    pub fn from_url(
        id: impl Into<String>,
        url: impl Into<String>,
        sha256: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            name: None,
            strict: false,
            hints: true,
            source: CustomSource::Url {
                url: url.into(),
                sha256: sha256.into(),
                size: None,
            },
        }
    }

    /// Creates a custom model backed by a caller-owned local file path.
    ///
    /// [`ModelStore`] never copies, overwrites, or deletes a local-path model.
    pub fn from_path(id: impl Into<String>, path: impl AsRef<Path>) -> Self {
        Self {
            id: id.into(),
            name: None,
            strict: false,
            hints: true,
            source: CustomSource::LocalPath {
                path: path.as_ref().to_path_buf(),
                sha256: None,
            },
        }
    }

    /// Sets a human-readable display name (defaults to `id`).
    pub fn name(mut self, name: impl Into<String>) -> Self {
        self.name = Some(name.into());
        self
    }

    /// Sets expected file size in bytes (for URL models; optional).
    pub fn size(mut self, size: u64) -> Self {
        if let CustomSource::Url {
            size: ref mut s, ..
        } = self.source
        {
            *s = Some(size);
        }
        self
    }

    /// Sets an optional expected 64-character hex SHA-256 digest (for local-path models).
    pub fn sha256(mut self, sha256: impl Into<String>) -> Self {
        match &mut self.source {
            CustomSource::LocalPath { sha256: s, .. } => *s = Some(sha256.into()),
            CustomSource::Url { sha256: s, .. } => *s = sha256.into(),
        }
        self
    }

    /// Sets whether this model requires strict speech gating (default `false`).
    pub fn strict(mut self, strict: bool) -> Self {
        self.strict = strict;
        self
    }

    /// Sets whether this model accepts prompt/vocabulary hints (default `true`).
    pub fn hints(mut self, hints: bool) -> Self {
        self.hints = hints;
        self
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct NormalizedCustom {
    pub(super) id: String,
    pub(super) name: String,
    pub(super) strict: bool,
    pub(super) hints: bool,
    pub(super) source: CustomSource,
}

/// Resolved metadata and target path for a built-in catalog model or registered custom model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    /// Model identifier (for example `"whisper"`, `"nano"`, or a custom ID).
    pub id: String,
    /// Human-readable display name.
    pub name: String,
    /// Target file name in the store directory (or the file name of a local-path model).
    pub file_name: String,
    /// Full local file path where the model lives or will be stored.
    pub path: PathBuf,
    /// Effective HTTPS download URL (mirror URL if configured, otherwise catalog/custom URL),
    /// or `None` for caller-owned local-path models.
    pub url: Option<String>,
    /// Expected exact size in bytes, if pinned.
    pub size: Option<u64>,
    /// Expected lowercase 64-char hex SHA-256 digest, if pinned.
    pub sha256: Option<String>,
    /// Whether this model requires stricter speech detection.
    pub strict: bool,
    /// Whether this model accepts prompt/vocabulary hints.
    pub hints: bool,
    /// `true` if registered as a custom model rather than a built-in catalog model.
    pub is_custom: bool,
    /// `true` if backed by a caller-owned local path (never downloaded or deleted).
    pub is_local_path: bool,
    /// `true` if a mirror URL is currently active for this model.
    pub is_mirror: bool,
}

impl ResolvedModel {
    /// Creates [`FileOptions`] configured with this model's `strict` and `hints` flags.
    pub fn file_options(&self) -> FileOptions {
        FileOptions::new()
            .strict(self.strict)
            .accepts_hints(self.hints)
    }

    /// Creates [`DictationOptions`] configured with this model's `strict` and `hints` flags.
    pub fn dictation_options(&self) -> DictationOptions {
        DictationOptions::new()
            .strict(self.strict)
            .accepts_hints(self.hints)
    }
}
