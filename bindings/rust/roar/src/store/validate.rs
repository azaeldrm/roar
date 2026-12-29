//! URL, model ID, and SHA-256 checks (zero external dependencies beyond `sha2`).

use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use sha2::{Digest, Sha256};

use super::error::{StoreError, StoreErrorKind, StoreResult};

/// Buffer size for streaming SHA-256 hashing and downloads (128 KiB).
pub(super) const IO_BUF_LEN: usize = 128 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct ParsedHttpsUrl {
    pub(super) host: String,
    path_and_query: String,
}

impl ParsedHttpsUrl {
    pub(super) fn as_url_string(&self) -> String {
        format!("https://{}{}", self.host, self.path_and_query)
    }
}

fn has_forbidden_url_chars(s: &str) -> bool {
    s.bytes()
        .any(|b| b <= 0x20 || b == 0x7F || b == b'\\' || b == b'#')
}

/// Parses and validates an HTTPS URL on the default port (443 or omitted) without credentials.
pub(super) fn parse_safe_https_url(raw: &str) -> StoreResult<ParsedHttpsUrl> {
    if raw.is_empty() || has_forbidden_url_chars(raw) {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must be a valid HTTPS address without whitespace or fragments",
        ));
    }
    let Some(scheme_end) = raw.find("://") else {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must start with https://",
        ));
    };
    if !raw[..scheme_end].eq_ignore_ascii_case("https") {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must use HTTPS",
        ));
    }
    let rest = &raw[scheme_end + 3..];
    let auth_end = rest.find(['/', '?']).unwrap_or(rest.len());
    let authority = &rest[..auth_end];
    let tail = &rest[auth_end..];

    if authority.is_empty() {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must have a non-empty host",
        ));
    }
    if authority.contains('@') {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must not contain credentials",
        ));
    }

    let (host_raw, port_raw) = if let Some(after_open) = authority.strip_prefix('[') {
        let Some(close_idx) = after_open.find(']') else {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                "invalid IPv6 host in URL",
            ));
        };
        let host_part = &authority[..=close_idx + 1];
        let rem = &after_open[close_idx + 1..];
        if rem.is_empty() {
            (host_part, None)
        } else if let Some(p) = rem.strip_prefix(':') {
            (host_part, Some(p))
        } else {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                "invalid authority in URL",
            ));
        }
    } else if let Some((h, p)) = authority.split_once(':') {
        (h, Some(p))
    } else {
        (authority, None)
    };

    if host_raw.is_empty() {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL must have a non-empty host",
        ));
    }
    if let Some(p) = port_raw {
        if p != "443" {
            return Err(StoreError::new(
                StoreErrorKind::InvalidModel,
                "URL must use the default HTTPS port (443)",
            ));
        }
    }
    // Basic host character check.
    if !host_raw
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'[' | b']' | b':'))
    {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "URL host contains invalid characters",
        ));
    }

    let host = host_raw.to_ascii_lowercase();
    let path_and_query = if tail.is_empty() {
        "/".to_owned()
    } else if tail.starts_with('?') {
        format!("/{tail}")
    } else {
        tail.to_owned()
    };

    Ok(ParsedHttpsUrl {
        host,
        path_and_query,
    })
}

/// Allowed hosts for built-in catalog downloads (matching `ModelPin.allowed`).
#[cfg(feature = "download")]
pub(super) fn is_allowed_builtin_host(host: &str) -> bool {
    host == "huggingface.co"
        || host == "cas-bridge.xethub.hf.co"
        || (host.ends_with(".cdn.hf.co") && host.len() > ".cdn.hf.co".len())
}

#[cfg(feature = "download")]
pub(super) fn resolve_redirect_url(
    base: &ParsedHttpsUrl,
    location: &str,
) -> StoreResult<ParsedHttpsUrl> {
    let loc = location.trim();
    if loc.is_empty() || has_forbidden_url_chars(loc) {
        return Err(StoreError::server_status(
            None,
            "redirect Location header is invalid",
        ));
    }
    if loc.contains("://") {
        return parse_safe_https_url(loc)
            .map_err(|e| StoreError::server_status(None, e.detail().to_owned()));
    }
    if let Some(rest) = loc.strip_prefix("//") {
        return parse_safe_https_url(&format!("https://{rest}"))
            .map_err(|e| StoreError::server_status(None, e.detail().to_owned()));
    }
    if loc.starts_with('/') {
        return Ok(ParsedHttpsUrl {
            host: base.host.clone(),
            path_and_query: loc.to_owned(),
        });
    }
    if loc.starts_with('?') {
        let base_path = base
            .path_and_query
            .split_once('?')
            .map_or(base.path_and_query.as_str(), |(p, _)| p);
        return Ok(ParsedHttpsUrl {
            host: base.host.clone(),
            path_and_query: format!("{base_path}{loc}"),
        });
    }
    // Relative path against base's directory.
    let base_path = base
        .path_and_query
        .split_once('?')
        .map_or(base.path_and_query.as_str(), |(p, _)| p);
    let dir = match base_path.rfind('/') {
        Some(idx) => &base_path[..=idx],
        None => "/",
    };
    Ok(ParsedHttpsUrl {
        host: base.host.clone(),
        path_and_query: format!("{dir}{loc}"),
    })
}

pub(super) fn is_valid_model_id(id: &str) -> bool {
    let bytes = id.as_bytes();
    if bytes.is_empty() || bytes.len() > 64 {
        return false;
    }
    if !bytes[0].is_ascii_alphabetic() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|&b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

pub(super) fn validate_sha256(sha: &str) -> StoreResult<String> {
    if sha.len() != 64 || !sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(StoreError::new(
            StoreErrorKind::InvalidModel,
            "SHA-256 must be 64 hexadecimal characters",
        ));
    }
    Ok(sha.to_ascii_lowercase())
}

pub(super) fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

pub(super) fn sha256_file(path: &Path) -> io::Result<(u64, String)> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0_u8; IO_BUF_LEN];
    let mut total: u64 = 0;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        total += n as u64;
    }
    Ok((total, hex_encode(&hasher.finalize())))
}

#[cfg(feature = "download")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ContentRange {
    pub(super) start: u64,
    pub(super) end: u64,
    pub(super) total: u64,
}

#[cfg(feature = "download")]
pub(super) fn parse_content_range(header: &str) -> Option<ContentRange> {
    let rest = header.trim().strip_prefix("bytes ")?;
    let (range_part, total_part) = rest.split_once('/')?;
    let (start_part, end_part) = range_part.split_once('-')?;
    let start = start_part.parse::<u64>().ok()?;
    let end = end_part.parse::<u64>().ok()?;
    let total = total_part.parse::<u64>().ok()?;
    if end < start || total != end.checked_add(1)? {
        return None;
    }
    Some(ContentRange { start, end, total })
}
