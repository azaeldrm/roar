#![forbid(unsafe_code)]

//! Model catalog resolution, local SHA-256 verification, custom models, mirrors, and optional
//! resumable HTTPS downloads.
//!
//! Built-in model metadata (file name, URL, size, SHA-256, `strict`, `hints`) is always read at
//! runtime from Roar's C catalog ([`crate::models`] / [`crate::model_find`]).
//!
//! Enable the non-default `download` feature to download and resume models over HTTPS directly
//! from [`ModelStore`]. Without the `download` feature, [`ModelStore::ensure`] verifies locally
//! installed models and reports the exact URL and file name to fetch when a file is missing.

#[cfg(feature = "download")]
mod client;
#[cfg(feature = "download")]
mod download;
mod error;
mod model;
#[cfg(test)]
mod tests;
mod validate;

use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
#[cfg(feature = "download")]
use std::sync::Arc;

use crate::catalog::{model_find, ModelInfo};

#[cfg(feature = "download")]
pub use client::{
    DownloadCancelHandle, DownloadOptions, DownloadProgress, HopClient, HopResponse, UreqHopClient,
};
pub use error::{StoreError, StoreErrorKind, StoreResult};
pub use model::{CustomModel, ResolvedModel};

#[cfg(feature = "download")]
use download::SpaceChecker;
use model::{CustomSource, NormalizedCustom};
use validate::{is_valid_model_id, parse_safe_https_url, sha256_file, validate_sha256};

/// Returns the recommended built-in model ID for the device's hardware capabilities.
///
/// Returns `"whisper"` when an NPU or a desktop GPU is available (`has_accelerator == true`), and
/// `"nano"` otherwise. On a phone, pass `true` only for an NPU: Whisper Large-v3-Turbo takes
/// seconds on a phone's GPU.
pub fn recommended_model(has_accelerator: bool) -> &'static str {
    if has_accelerator {
        "whisper"
    } else {
        "nano"
    }
}

/// Manages local model files, catalog resolution, SHA-256 verification, custom models, mirrors,
/// and (with the `download` feature) resumable HTTPS downloads.
pub struct ModelStore {
    dir: PathBuf,
    mirrors: HashMap<String, String>,
    custom: HashMap<String, NormalizedCustom>,
    #[cfg(feature = "download")]
    client: Arc<dyn HopClient>,
    #[cfg(feature = "download")]
    space_checker: SpaceChecker,
}

impl fmt::Debug for ModelStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelStore")
            .field("dir", &self.dir)
            .field("mirrors", &self.mirrors.len())
            .field("custom", &self.custom.len())
            .finish()
    }
}

impl ModelStore {
    /// Creates a new model store targeting `dir` for built-in and downloadable custom models.
    pub fn new(dir: impl AsRef<Path>) -> Self {
        Self {
            dir: dir.as_ref().to_path_buf(),
            mirrors: HashMap::new(),
            custom: HashMap::new(),
            #[cfg(feature = "download")]
            client: Arc::new(UreqHopClient::new()),
            #[cfg(feature = "download")]
            space_checker: Arc::new(|p: &Path| fs4::available_space(p)),
        }
    }

    /// Replaces the single-hop HTTPS client used for downloads (useful for custom TLS roots,
    /// proxies, or deterministic local-TLS testing).
    #[cfg(feature = "download")]
    pub fn with_hop_client(mut self, client: Arc<dyn HopClient>) -> Self {
        self.client = client;
        self
    }

    #[cfg(all(feature = "download", test))]
    pub(crate) fn with_space_checker(mut self, checker: SpaceChecker) -> Self {
        self.space_checker = checker;
        self
    }

    /// Returns the directory where this store places managed model files.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Registers a custom model (HTTPS URL or local path) in this store.
    ///
    /// Re-registering an identical specification is idempotent. Conflicting IDs (including
    /// built-in catalog IDs) or invalid URLs/hashes return [`StoreErrorKind::InvalidModel`].
    pub fn register_custom(&mut self, model: CustomModel) -> StoreResult<()> {
        if !is_valid_model_id(&model.id) {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("invalid custom model id: '{}'", model.id),
            ));
        }
        if model_find(&model.id).is_ok() {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!(
                    "model id '{}' conflicts with a built-in catalog model",
                    model.id
                ),
            ));
        }

        let name = model
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(&model.id)
            .to_owned();

        let source = match model.source {
            CustomSource::Url { url, sha256, size } => {
                let parsed = parse_safe_https_url(&url)?;
                let hash = validate_sha256(&sha256)?;
                if size == Some(0) {
                    return Err(StoreError::new(
                        StoreErrorKind::InvalidModel,
                        "custom model size must be greater than zero",
                    ));
                }
                CustomSource::Url {
                    url: parsed.as_url_string(),
                    sha256: hash,
                    size,
                }
            }
            CustomSource::LocalPath { path, sha256 } => {
                if path.as_os_str().is_empty() {
                    return Err(StoreError::new(
                        StoreErrorKind::InvalidModel,
                        "local model path must not be empty",
                    ));
                }
                let hash = sha256.as_deref().map(validate_sha256).transpose()?;
                CustomSource::LocalPath { path, sha256: hash }
            }
        };

        let normalized = NormalizedCustom {
            id: model.id.clone(),
            name,
            strict: model.strict,
            hints: model.hints,
            source,
        };

        if let Some(existing) = self.custom.get(&model.id) {
            if existing == &normalized {
                return Ok(());
            }
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!(
                    "custom model '{}' is already registered with different settings",
                    model.id
                ),
            ));
        }

        self.custom.insert(model.id, normalized);
        Ok(())
    }

    /// Removes a previously registered custom model from this store.
    ///
    /// Never deletes caller-owned local files. Refuses built-in catalog model IDs.
    pub fn unregister_custom(&mut self, id: &str) -> StoreResult<()> {
        if model_find(id).is_ok() {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("cannot unregister built-in catalog model '{id}'"),
            ));
        }
        self.custom.remove(id);
        self.mirrors.remove(id);
        Ok(())
    }

    /// Sets or clears (`None`) an HTTPS mirror URL for a built-in or custom URL model.
    ///
    /// A mirror never alters a built-in model's pinned file name, expected size, or SHA-256.
    pub fn set_mirror(&mut self, id: &str, url: Option<&str>) -> StoreResult<()> {
        let resolved = self.resolve(id)?;
        if resolved.is_local_path {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("local-path model '{id}' cannot use a mirror URL"),
            ));
        }
        match url {
            Some(raw) => {
                let parsed = parse_safe_https_url(raw)?;
                self.mirrors.insert(id.to_owned(), parsed.as_url_string());
            }
            None => {
                self.mirrors.remove(id);
            }
        }
        Ok(())
    }

    /// Resolves a built-in catalog model or registered custom model to its metadata and path.
    pub fn resolve(&self, id: &str) -> StoreResult<ResolvedModel> {
        if let Ok(info) = model_find(id) {
            return Ok(self.resolve_builtin(&info));
        }
        if let Some(custom) = self.custom.get(id) {
            return Ok(self.resolve_custom(custom));
        }
        Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            format!("unknown model id '{id}'"),
        ))
    }

    /// Returns the local path where model `id` lives or should be placed.
    pub fn local_path(&self, id: &str) -> StoreResult<PathBuf> {
        Ok(self.resolve(id)?.path)
    }

    /// Verifies that model `id` exists on disk and matches its expected size and SHA-256 digest.
    pub fn verify(&self, id: &str) -> StoreResult<PathBuf> {
        let model = self.resolve(id)?;
        self.verify_resolved(&model)?;
        Ok(model.path)
    }

    /// Ensures model `id` is present and verified on disk, returning its path.
    ///
    /// - If the file is already installed and passes size + SHA-256 verification, returns its
    ///   path immediately without network access.
    /// - For local-path custom models, verifies the caller's file (never downloads).
    /// - When compiled with the `download` feature, downloads (or resumes) the model over HTTPS.
    /// - When compiled without the `download` feature, returns [`StoreErrorKind::DownloadDisabled`]
    ///   with a message naming the exact URL and file name to fetch manually.
    pub fn ensure(&self, id: &str) -> StoreResult<PathBuf> {
        let model = self.resolve(id)?;
        if model.is_local_path {
            self.verify_resolved(&model)?;
            return Ok(model.path);
        }
        if model.path.is_file() && self.verify_resolved(&model).is_ok() {
            return Ok(model.path);
        }

        #[cfg(feature = "download")]
        {
            self.download(id, &DownloadOptions::new())
        }

        #[cfg(not(feature = "download"))]
        {
            let url = model.url.as_deref().unwrap_or("<no url>");
            Err(StoreError::new(
                StoreErrorKind::DownloadDisabled,
                format!(
                    "download feature is not enabled; fetch {url} and save it as {} in {} (or enable the 'download' feature)",
                    model.file_name,
                    self.dir.display()
                ),
            ))
        }
    }

    fn resolve_builtin(&self, info: &ModelInfo) -> ResolvedModel {
        let mirror = self.mirrors.get(info.id).cloned();
        let is_mirror = mirror.is_some();
        let url = mirror.unwrap_or_else(|| info.url.to_owned());
        ResolvedModel {
            id: info.id.to_owned(),
            name: info.name.to_owned(),
            file_name: info.file_name.to_owned(),
            path: self.dir.join(info.file_name),
            url: Some(url),
            size: Some(info.size),
            sha256: Some(info.sha256.to_ascii_lowercase()),
            strict: info.strict,
            hints: info.hints,
            is_custom: false,
            is_local_path: false,
            is_mirror,
        }
    }

    fn resolve_custom(&self, custom: &NormalizedCustom) -> ResolvedModel {
        match &custom.source {
            CustomSource::Url { url, sha256, size } => {
                let file_name = format!("custom-{}-{}.gguf", custom.id, &sha256[..16]);
                let mirror = self.mirrors.get(&custom.id).cloned();
                let is_mirror = mirror.is_some();
                let effective_url = mirror.unwrap_or_else(|| url.clone());
                ResolvedModel {
                    id: custom.id.clone(),
                    name: custom.name.clone(),
                    path: self.dir.join(&file_name),
                    file_name,
                    url: Some(effective_url),
                    size: *size,
                    sha256: Some(sha256.clone()),
                    strict: custom.strict,
                    hints: custom.hints,
                    is_custom: true,
                    is_local_path: false,
                    is_mirror,
                }
            }
            CustomSource::LocalPath { path, sha256 } => {
                let file_name = path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or(&custom.id)
                    .to_owned();
                ResolvedModel {
                    id: custom.id.clone(),
                    name: custom.name.clone(),
                    file_name,
                    path: path.clone(),
                    url: None,
                    size: None,
                    sha256: sha256.clone(),
                    strict: custom.strict,
                    hints: custom.hints,
                    is_custom: true,
                    is_local_path: true,
                    is_mirror: false,
                }
            }
        }
    }

    fn verify_resolved(&self, model: &ResolvedModel) -> StoreResult<()> {
        let meta = match fs::metadata(&model.path) {
            Ok(m) => m,
            Err(e) if e.kind() == io::ErrorKind::NotFound => {
                let hint = match &model.url {
                    Some(u) => format!(
                        "model '{}' not found at {} (fetch {u} and save as {})",
                        model.id,
                        model.path.display(),
                        model.file_name
                    ),
                    None => format!(
                        "local model '{}' not found at {}",
                        model.id,
                        model.path.display()
                    ),
                };
                return Err(StoreError::new(StoreErrorKind::NotFound, hint));
            }
            Err(e) => {
                return Err(StoreError::new(
                    StoreErrorKind::Io,
                    format!("cannot read model metadata: {e}"),
                ));
            }
        };

        if !meta.is_file() {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("model path is not a regular file: {}", model.path.display()),
            ));
        }

        let file_len = meta.len();
        if let Some(expected_size) = model.size {
            if file_len != expected_size {
                return Err(StoreError::new(
                    StoreErrorKind::Checksum,
                    format!(
                        "size mismatch for '{}': found {file_len} bytes, expected {expected_size}",
                        model.id
                    ),
                ));
            }
        } else if file_len == 0 {
            return Err(StoreError::new(
                StoreErrorKind::Checksum,
                format!("model file '{}' is empty", model.id),
            ));
        }

        if let Some(expected_sha) = &model.sha256 {
            let (read_len, actual_sha) = sha256_file(&model.path).map_err(|e| {
                StoreError::new(
                    StoreErrorKind::Io,
                    format!("failed to hash model file: {e}"),
                )
            })?;
            if let Some(expected_size) = model.size {
                if read_len != expected_size {
                    return Err(StoreError::new(
                        StoreErrorKind::Checksum,
                        format!(
                            "size mismatch for '{}': read {read_len} bytes, expected {expected_size}",
                            model.id
                        ),
                    ));
                }
            }
            if actual_sha != *expected_sha {
                return Err(StoreError::new(
                    StoreErrorKind::Checksum,
                    format!("SHA-256 mismatch for model '{}'", model.id),
                ));
            }
        }

        Ok(())
    }
}
