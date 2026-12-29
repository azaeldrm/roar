//! Resumable, verified HTTPS downloads: the transfer half of [`ModelStore`].

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

use sha2::{Digest, Sha256};

use super::client::{DownloadOptions, HopResponse};
use super::error::{StoreError, StoreErrorKind, StoreResult};
use super::model::ResolvedModel;
use super::validate::{
    hex_encode, is_allowed_builtin_host, parse_content_range, parse_safe_https_url,
    resolve_redirect_url, IO_BUF_LEN,
};
use super::ModelStore;

/// Minimum free-space headroom required alongside a model download (8 MB).
pub(super) const SPACE_MARGIN_BYTES: u64 = 8_000_000;
/// Maximum number of HTTP redirects followed for a single download request.
const MAX_REDIRECTS: usize = 6;

pub(super) type SpaceChecker = Arc<dyn Fn(&Path) -> io::Result<u64> + Send + Sync>;

pub(super) fn in_flight_registry() -> &'static (Mutex<HashSet<PathBuf>>, Condvar) {
    static REGISTRY: OnceLock<(Mutex<HashSet<PathBuf>>, Condvar)> = OnceLock::new();
    REGISTRY.get_or_init(|| (Mutex::new(HashSet::new()), Condvar::new()))
}

pub(super) struct InFlightGuard {
    key: PathBuf,
}

impl InFlightGuard {
    pub(super) fn acquire(key: PathBuf, options: &DownloadOptions) -> StoreResult<Self> {
        let (lock, cvar) = in_flight_registry();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        while active.contains(&key) {
            if options.is_cancelled() {
                return Err(StoreError::new(
                    StoreErrorKind::Cancelled,
                    "download cancelled while waiting for another download of the same file",
                ));
            }
            let (guard, _) = cvar
                .wait_timeout(active, Duration::from_millis(50))
                .unwrap_or_else(|e| e.into_inner());
            active = guard;
        }
        if options.is_cancelled() {
            return Err(StoreError::new(
                StoreErrorKind::Cancelled,
                "download cancelled",
            ));
        }
        active.insert(key.clone());
        Ok(Self { key })
    }
}

impl Drop for InFlightGuard {
    fn drop(&mut self) {
        let (lock, cvar) = in_flight_registry();
        let mut active = lock.lock().unwrap_or_else(|e| e.into_inner());
        active.remove(&self.key);
        cvar.notify_all();
    }
}

pub(super) fn is_out_of_space_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::StorageFull {
        return true;
    }
    #[cfg(unix)]
    if matches!(err.raw_os_error(), Some(28) | Some(122)) {
        // ENOSPC (28) / EDQUOT (122) on Linux/Unix.
        return true;
    }
    #[cfg(windows)]
    if matches!(err.raw_os_error(), Some(39) | Some(112)) {
        // ERROR_HANDLE_DISK_FULL (39) / ERROR_DISK_FULL (112) on Windows.
        return true;
    }
    false
}

impl ModelStore {
    /// Downloads (or resumes) model `id` over HTTPS, verifies its exact size and SHA-256 digest,
    /// fsyncs the temporary `.part` file, and atomically renames it into place.
    pub fn download(&self, id: &str, options: &DownloadOptions) -> StoreResult<PathBuf> {
        let model = self.resolve(id)?;
        if model.is_local_path {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("local-path model '{id}' cannot be downloaded"),
            ));
        }
        let target_url = model.url.as_deref().ok_or_else(|| {
            StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("model '{id}' has no download URL"),
            )
        })?;
        let expected_sha = model.sha256.as_deref().ok_or_else(|| {
            StoreError::new(
                StoreErrorKind::InvalidModel,
                format!("model '{id}' has no expected SHA-256"),
            )
        })?;

        fs::create_dir_all(&self.dir).map_err(|e| {
            StoreError::new(
                StoreErrorKind::Io,
                format!("failed to create model directory: {e}"),
            )
        })?;

        // Single-flight per canonical target path so parallel calls never write together.
        let lock_key = fs::canonicalize(&self.dir)
            .unwrap_or_else(|_| self.dir.clone())
            .join(&model.file_name);
        let _guard = InFlightGuard::acquire(lock_key, options)?;

        // Re-check after acquiring the in-flight lock: a parallel caller may have just finished it.
        if model.path.is_file() {
            if self.verify_resolved(&model).is_ok() {
                return Ok(model.path);
            }
            // Corrupt installed target file: remove before re-downloading.
            let _ = fs::remove_file(&model.path);
        }

        let part_path = self.dir.join(format!("{}.part", model.file_name));
        let strict_builtin_hosts = !model.is_custom && !model.is_mirror;

        let had_part_before = part_path
            .metadata()
            .map(|m| m.is_file() && m.len() > 0)
            .unwrap_or(false);

        match self.transfer_once(
            &model,
            target_url,
            expected_sha,
            strict_builtin_hosts,
            &part_path,
            options,
        ) {
            Ok(()) => Ok(model.path),
            Err(err) if err.kind() == StoreErrorKind::Checksum && had_part_before => {
                // Resumed file had a wrong hash: `.part` was already deleted by `transfer_once`;
                // download once more from zero.
                self.transfer_once(
                    &model,
                    target_url,
                    expected_sha,
                    strict_builtin_hosts,
                    &part_path,
                    options,
                )?;
                Ok(model.path)
            }
            Err(err) => Err(err),
        }
    }

    fn check_free_space(&self, remaining: Option<u64>) -> StoreResult<()> {
        let needed = remaining.unwrap_or(0).saturating_add(SPACE_MARGIN_BYTES);
        match (self.space_checker)(&self.dir) {
            Ok(avail) if avail < needed => Err(StoreError::new(
                StoreErrorKind::NotEnoughSpace,
                format!("need at least {needed} bytes free, only {avail} available"),
            )),
            Ok(_) => Ok(()),
            // If the platform cannot report free space, fall back to ENOSPC detection on write.
            Err(_) => Ok(()),
        }
    }

    fn open_with_redirects(
        &self,
        raw_url: &str,
        range_from: Option<u64>,
        strict_builtin_hosts: bool,
        options: &DownloadOptions,
    ) -> StoreResult<HopResponse> {
        let mut current = parse_safe_https_url(raw_url)?;

        for hop in 0..=MAX_REDIRECTS {
            if options.is_cancelled() {
                return Err(StoreError::new(
                    StoreErrorKind::Cancelled,
                    "download cancelled",
                ));
            }
            if strict_builtin_hosts && !is_allowed_builtin_host(&current.host) {
                return Err(StoreError::server_status(
                    None,
                    format!("host '{}' is not allowed for built-in models", current.host),
                ));
            }

            let resp = self.client.get_hop(&current.as_url_string(), range_from)?;
            match resp.status {
                200 | 206 | 416 => return Ok(resp),
                301 | 302 | 303 | 307 | 308 => {
                    if hop == MAX_REDIRECTS {
                        return Err(StoreError::server_status(
                            Some(resp.status),
                            format!("exceeded maximum of {MAX_REDIRECTS} redirects"),
                        ));
                    }
                    let loc = resp.location.as_deref().ok_or_else(|| {
                        StoreError::server_status(
                            Some(resp.status),
                            "redirect response missing Location header",
                        )
                    })?;
                    current = resolve_redirect_url(&current, loc)?;
                }
                code => {
                    return Err(StoreError::server_status(
                        Some(code),
                        format!("unexpected HTTP status {code}"),
                    ));
                }
            }
        }

        Err(StoreError::server_status(
            None,
            format!("exceeded maximum of {MAX_REDIRECTS} redirects"),
        ))
    }

    fn transfer_once(
        &self,
        model: &ResolvedModel,
        target_url: &str,
        expected_sha: &str,
        strict_builtin_hosts: bool,
        part_path: &Path,
        options: &DownloadOptions,
    ) -> StoreResult<()> {
        if options.is_cancelled() {
            return Err(StoreError::new(
                StoreErrorKind::Cancelled,
                "download cancelled",
            ));
        }

        let pinned_size = model.size;
        let mut resume_from: u64 = match fs::metadata(part_path) {
            Ok(meta) if meta.is_file() => meta.len(),
            _ => 0,
        };

        if let Some(sz) = pinned_size {
            if resume_from > sz {
                let _ = fs::remove_file(part_path);
                resume_from = 0;
            }
            self.check_free_space(Some(sz.saturating_sub(resume_from)))?;
        } else {
            self.check_free_space(None)?;
        }

        // Re-hash any existing partial file on disk before resuming.
        let mut hasher = Sha256::new();
        if resume_from > 0 {
            let mut existing = File::open(part_path).map_err(|e| {
                StoreError::new(StoreErrorKind::Io, format!("failed to read part file: {e}"))
            })?;
            let mut buf = vec![0_u8; IO_BUF_LEN];
            let mut hashed: u64 = 0;
            loop {
                if options.is_cancelled() {
                    return Err(StoreError::new(
                        StoreErrorKind::Cancelled,
                        "download cancelled",
                    ));
                }
                let n = existing.read(&mut buf).map_err(|e| {
                    StoreError::new(StoreErrorKind::Io, format!("failed to hash part file: {e}"))
                })?;
                if n == 0 {
                    break;
                }
                hasher.update(&buf[..n]);
                hashed += n as u64;
            }
            resume_from = hashed;
        }

        let mut resp = self.open_with_redirects(
            target_url,
            (resume_from > 0).then_some(resume_from),
            strict_builtin_hosts,
            options,
        )?;

        if resume_from > 0 {
            let bad_resume = match resp.status {
                416 => pinned_size.is_some_and(|sz| resume_from < sz),
                206 => Self::validate_resume_range(
                    resp.content_range.as_deref(),
                    resume_from,
                    pinned_size,
                )
                .is_err(),
                _ => false,
            };
            if bad_resume {
                drop(resp);
                let _ = fs::remove_file(part_path);
                resume_from = 0;
                hasher = Sha256::new();
                resp = self.open_with_redirects(target_url, None, strict_builtin_hosts, options)?;
            }
        }

        let mut done: u64;
        let expected_total: Option<u64>;
        let append_mode: bool;

        match resp.status {
            416 => {
                if resume_from == 0 {
                    return Err(StoreError::server_status(
                        Some(416),
                        "server returned 416 with no local partial file",
                    ));
                }
                // File on disk is already complete; verify SHA-256, fsync, and rename.
                let actual_sha = hex_encode(&hasher.finalize());
                if actual_sha != expected_sha {
                    let _ = fs::remove_file(part_path);
                    return Err(StoreError::new(
                        StoreErrorKind::Checksum,
                        "resumed file SHA-256 mismatch after 416",
                    ));
                }
                {
                    let f = OpenOptions::new()
                        .write(true)
                        .open(part_path)
                        .map_err(|e| {
                            StoreError::new(
                                StoreErrorKind::Io,
                                format!("failed to open part file for fsync: {e}"),
                            )
                        })?;
                    f.sync_all().map_err(|e| {
                        StoreError::new(StoreErrorKind::Io, format!("fsync failed: {e}"))
                    })?;
                }
                fs::rename(part_path, &model.path).map_err(|e| {
                    StoreError::new(
                        StoreErrorKind::Io,
                        format!("atomic rename into place failed: {e}"),
                    )
                })?;
                options.emit_progress(resume_from, Some(resume_from));
                return Ok(());
            }
            200 => {
                // Full response: even if we asked to resume, restart cleanly from zero.
                done = 0;
                hasher = Sha256::new();
                append_mode = false;
                if let Some(sz) = pinned_size {
                    if let Some(cl) = resp.content_length {
                        if cl != sz {
                            return Err(StoreError::server_status(
                                Some(200),
                                format!("Content-Length {cl} does not match pinned size {sz}"),
                            ));
                        }
                    }
                    expected_total = Some(sz);
                } else {
                    expected_total = resp.content_length.filter(|&cl| cl > 0);
                }
            }
            206 => {
                if resume_from == 0 {
                    return Err(StoreError::server_status(
                        Some(206),
                        "received unexpected 206 Partial Content without a Range request",
                    ));
                }
                let total = Self::validate_resume_range(
                    resp.content_range.as_deref(),
                    resume_from,
                    pinned_size,
                )?;
                expected_total = Some(total);
                done = resume_from;
                append_mode = true;
            }
            code => {
                return Err(StoreError::server_status(
                    Some(code),
                    format!("unexpected HTTP status {code}"),
                ));
            }
        }

        if let Some(total) = expected_total {
            self.check_free_space(Some(total.saturating_sub(done)))?;
        }

        let mut out_file = if append_mode {
            OpenOptions::new().append(true).open(part_path)
        } else {
            OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(part_path)
        }
        .map_err(|e| {
            let kind = if is_out_of_space_error(&e) {
                StoreErrorKind::NotEnoughSpace
            } else {
                StoreErrorKind::Io
            };
            StoreError::new(kind, format!("failed to open part file: {e}"))
        })?;

        let mut buf = vec![0_u8; IO_BUF_LEN];
        loop {
            if options.is_cancelled() {
                let _ = out_file.flush();
                return Err(StoreError::new(
                    StoreErrorKind::Cancelled,
                    "download cancelled",
                ));
            }
            let n = match resp.body.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    let _ = out_file.flush();
                    return Err(StoreError::new(
                        StoreErrorKind::Connection,
                        format!("download read failed: {e}"),
                    ));
                }
            };

            let next_done = done.saturating_add(n as u64);
            if let Some(total) = expected_total {
                if next_done > total {
                    return Err(StoreError::server_status(
                        Some(resp.status),
                        format!("response body exceeded expected size of {total} bytes"),
                    ));
                }
            }

            if let Err(e) = out_file.write_all(&buf[..n]) {
                let kind = if is_out_of_space_error(&e) {
                    StoreErrorKind::NotEnoughSpace
                } else {
                    StoreErrorKind::Io
                };
                return Err(StoreError::new(
                    kind,
                    format!("failed to write part file: {e}"),
                ));
            }
            hasher.update(&buf[..n]);
            done = next_done;
            options.emit_progress(done, expected_total);
        }

        if options.is_cancelled() {
            let _ = out_file.flush();
            return Err(StoreError::new(
                StoreErrorKind::Cancelled,
                "download cancelled",
            ));
        }

        if done == 0 || expected_total.is_some_and(|total| done < total) {
            let _ = out_file.flush();
            return Err(StoreError::new(
                StoreErrorKind::Connection,
                format!(
                    "download ended early at {done} bytes (expected {:?})",
                    expected_total
                ),
            ));
        }

        out_file.sync_all().map_err(|e| {
            let kind = if is_out_of_space_error(&e) {
                StoreErrorKind::NotEnoughSpace
            } else {
                StoreErrorKind::Io
            };
            StoreError::new(kind, format!("failed to fsync part file: {e}"))
        })?;
        drop(out_file);

        if let Some(sz) = pinned_size {
            if done != sz {
                let _ = fs::remove_file(part_path);
                return Err(StoreError::new(
                    StoreErrorKind::Checksum,
                    format!("downloaded size {done} does not match expected {sz}"),
                ));
            }
        }
        let actual_sha = hex_encode(&hasher.finalize());
        if actual_sha != expected_sha {
            let _ = fs::remove_file(part_path);
            return Err(StoreError::new(
                StoreErrorKind::Checksum,
                "downloaded file SHA-256 digest mismatch",
            ));
        }

        fs::rename(part_path, &model.path).map_err(|e| {
            StoreError::new(
                StoreErrorKind::Io,
                format!("atomic rename into place failed: {e}"),
            )
        })?;

        Ok(())
    }

    fn validate_resume_range(
        content_range: Option<&str>,
        resume_from: u64,
        pinned_size: Option<u64>,
    ) -> StoreResult<u64> {
        let cr_header = content_range.ok_or_else(|| {
            StoreError::server_status(
                Some(206),
                "206 Partial Content response missing Content-Range header",
            )
        })?;
        let cr = parse_content_range(cr_header).ok_or_else(|| {
            StoreError::server_status(
                Some(206),
                format!("malformed Content-Range header: '{cr_header}'"),
            )
        })?;
        if cr.start != resume_from {
            return Err(StoreError::server_status(
                Some(206),
                format!(
                    "Content-Range start {} does not match requested offset {resume_from}",
                    cr.start
                ),
            ));
        }
        if let Some(sz) = pinned_size {
            if cr.total != sz {
                return Err(StoreError::server_status(
                    Some(206),
                    format!(
                        "Content-Range total {} does not match pinned size {sz}",
                        cr.total
                    ),
                ));
            }
            Ok(sz)
        } else if cr.total <= resume_from {
            Err(StoreError::server_status(
                Some(206),
                format!(
                    "Content-Range total {} is not greater than offset {resume_from}",
                    cr.total
                ),
            ))
        } else {
            Ok(cr.total)
        }
    }
}
