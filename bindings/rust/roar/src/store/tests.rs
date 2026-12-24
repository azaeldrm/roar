#[cfg(feature = "download")]
use super::validate::is_allowed_builtin_host;
use super::*;

#[test]
fn url_validation_enforces_https_default_port_no_creds() {
    assert!(parse_safe_https_url("https://huggingface.co/a/b.gguf").is_ok());
    assert!(parse_safe_https_url("https://huggingface.co:443/a/b.gguf").is_ok());
    assert!(parse_safe_https_url("http://huggingface.co/a/b.gguf").is_err());
    assert!(parse_safe_https_url("https://huggingface.co:8443/a/b.gguf").is_err());
    assert!(parse_safe_https_url("https://user:pass@huggingface.co/a/b.gguf").is_err());
    assert!(parse_safe_https_url("https://user@huggingface.co/a/b.gguf").is_err());
    assert!(parse_safe_https_url("https:///no-host").is_err());
    assert!(parse_safe_https_url("ftp://example.com/a").is_err());
}

#[cfg(feature = "download")]
#[test]
fn space_check_returns_not_enough_space_error() {
    let dir = std::env::temp_dir().join(format!(
        "roar-space-test-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let _ = fs::create_dir_all(&dir);
    let mut store = ModelStore::new(&dir).with_space_checker(Arc::new(|_| Ok(1024)));
    let hash = "a".repeat(64);
    store
        .register_custom(
            CustomModel::from_url("space-model", "https://mirror.example.com/m.gguf", hash)
                .size(4096),
        )
        .unwrap();
    let err = store
        .download("space-model", &DownloadOptions::new())
        .unwrap_err();
    assert_eq!(err.kind(), StoreErrorKind::NotEnoughSpace);
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "download")]
#[test]
fn allowed_builtin_hosts_match_model_pin() {
    assert!(is_allowed_builtin_host("huggingface.co"));
    assert!(is_allowed_builtin_host("cas-bridge.xethub.hf.co"));
    assert!(is_allowed_builtin_host("cdn-lfs.cdn.hf.co"));
    assert!(!is_allowed_builtin_host(".cdn.hf.co"));
    assert!(!is_allowed_builtin_host("evil.example.com"));
    assert!(!is_allowed_builtin_host("huggingface.co.evil.com"));
}
