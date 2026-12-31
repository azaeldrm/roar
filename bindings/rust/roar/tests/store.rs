use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use roar::{model_find, models, recommended_model, CustomModel, ModelStore, StoreErrorKind};
use sha2::{Digest, Sha256};

fn temp_dir(label: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "roar-store-test-{label}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut s = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

#[test]
fn recommended_model_is_nano_on_every_device() {
    assert_eq!(recommended_model(true), "nano");
    assert_eq!(recommended_model(false), "nano");
}

#[test]
fn store_resolves_catalog_entries_mirrors_and_custom_models() {
    let dir = temp_dir("resolve");
    let mut store = ModelStore::new(&dir);

    for info in models().unwrap() {
        let resolved = store.resolve(&info.id).unwrap();
        assert_eq!(resolved.id, info.id);
        assert_eq!(resolved.name, info.name);
        assert_eq!(resolved.file_name, info.file_name);
        assert_eq!(resolved.path, dir.join(&info.file_name));
        assert_eq!(resolved.url.as_deref(), Some(info.url.as_str()));
        assert_eq!(resolved.size, Some(info.size));
        assert_eq!(resolved.sha256.as_deref(), Some(info.sha256.as_str()));
        assert_eq!(resolved.strict, info.strict);
        assert_eq!(resolved.hints, info.hints);
        assert!(!resolved.is_custom);
        assert!(!resolved.is_local_path);
        assert!(!resolved.is_mirror);
        assert_eq!(store.local_path(&info.id).unwrap(), resolved.path);
    }

    // Unknown id fails.
    assert_eq!(
        store.resolve("no-such-model").unwrap_err().kind(),
        StoreErrorKind::InvalidModel
    );

    // Mirror on built-in changes URL only; pinned size and SHA-256 remain identical.
    let ws_info = model_find("whisperSmall").unwrap();
    store
        .set_mirror("whisperSmall", Some("https://mirror.example.com/ws.gguf"))
        .unwrap();
    let mirrored = store.resolve("whisperSmall").unwrap();
    assert_eq!(
        mirrored.url.as_deref(),
        Some("https://mirror.example.com/ws.gguf")
    );
    assert!(mirrored.is_mirror);
    assert_eq!(mirrored.size, Some(ws_info.size));
    assert_eq!(mirrored.sha256.as_deref(), Some(ws_info.sha256.as_str()));
    assert_eq!(mirrored.file_name, ws_info.file_name);

    // Invalid mirrors are rejected.
    assert_eq!(
        store
            .set_mirror("whisperSmall", Some("http://mirror.example.com/ws.gguf"))
            .unwrap_err()
            .kind(),
        StoreErrorKind::InvalidModel
    );
    assert_eq!(
        store
            .set_mirror(
                "whisperSmall",
                Some("https://mirror.example.com:8443/ws.gguf")
            )
            .unwrap_err()
            .kind(),
        StoreErrorKind::InvalidModel
    );
    assert_eq!(
        store
            .set_mirror(
                "whisperSmall",
                Some("https://user:pass@mirror.example.com/ws.gguf")
            )
            .unwrap_err()
            .kind(),
        StoreErrorKind::InvalidModel
    );
    store.set_mirror("whisperSmall", None).unwrap();
    assert!(!store.resolve("whisperSmall").unwrap().is_mirror);

    // Custom local-path model with optional SHA-256 verification.
    let payload = b"GGUF_FAKE_LOCAL_MODEL_PAYLOAD_1234567890";
    let local_file = dir.join("caller-owned.gguf");
    fs::write(&local_file, payload).unwrap();
    let good_hash = sha256_hex(payload);

    let custom_local = CustomModel::from_path("my-local", &local_file)
        .name("My Local")
        .sha256(&good_hash)
        .strict(true)
        .hints(false);
    store.register_custom(custom_local.clone()).unwrap();
    // Identical re-registration is idempotent.
    store.register_custom(custom_local).unwrap();
    // Conflicting re-registration fails.
    assert_eq!(
        store
            .register_custom(CustomModel::from_path("my-local", &local_file).strict(false))
            .unwrap_err()
            .kind(),
        StoreErrorKind::InvalidModel
    );
    // Built-in ID collision fails.
    assert_eq!(
        store
            .register_custom(CustomModel::from_path("whisper", &local_file))
            .unwrap_err()
            .kind(),
        StoreErrorKind::InvalidModel
    );
    // Invalid ID fails.
    assert_eq!(
        store
            .register_custom(CustomModel::from_path("1bad", &local_file))
            .unwrap_err()
            .kind(),
        StoreErrorKind::InvalidModel
    );
    // Local path model cannot have a mirror.
    assert_eq!(
        store
            .set_mirror("my-local", Some("https://mirror.example.com/a.gguf"))
            .unwrap_err()
            .kind(),
        StoreErrorKind::InvalidModel
    );

    let verified = store.verify("my-local").unwrap();
    assert_eq!(verified, local_file);
    assert_eq!(store.ensure("my-local").unwrap(), local_file);

    // Corrupting the file makes verify fail with Checksum.
    fs::write(&local_file, b"GGUF_CORRUPTED_BYTES").unwrap();
    assert_eq!(
        store.verify("my-local").unwrap_err().kind(),
        StoreErrorKind::Checksum
    );

    // Unregistering a local-path model never deletes the caller's file.
    store.unregister_custom("my-local").unwrap();
    assert!(local_file.exists());
    assert_eq!(
        store.unregister_custom("whisper").unwrap_err().kind(),
        StoreErrorKind::InvalidModel
    );

    // Custom URL model verified locally without downloading.
    let url_payload = b"GGUF_CUSTOM_URL_VERIFIED_BYTES_0123456789";
    let url_hash = sha256_hex(url_payload);
    store
        .register_custom(
            CustomModel::from_url(
                "custom-url",
                "https://custom.example.com/model.gguf",
                &url_hash,
            )
            .size(url_payload.len() as u64),
        )
        .unwrap();
    let expected_path = store.local_path("custom-url").unwrap();
    // Missing file fails verify with NotFound naming URL & file name.
    let nf = store.verify("custom-url").unwrap_err();
    assert_eq!(nf.kind(), StoreErrorKind::NotFound);
    assert!(nf
        .detail()
        .contains("https://custom.example.com/model.gguf"));

    // Place valid file on disk -> verify and ensure both succeed without network.
    fs::write(&expected_path, url_payload).unwrap();
    assert_eq!(store.verify("custom-url").unwrap(), expected_path);
    assert_eq!(store.ensure("custom-url").unwrap(), expected_path);

    // Wrong size fails with Checksum.
    fs::write(&expected_path, &url_payload[..10]).unwrap();
    assert_eq!(
        store.verify("custom-url").unwrap_err().kind(),
        StoreErrorKind::Checksum
    );

    let _ = fs::remove_dir_all(&dir);
}

#[cfg(not(feature = "download"))]
#[test]
fn without_download_feature_ensure_tells_url_and_file_name() {
    let dir = temp_dir("no-dl");
    let store = ModelStore::new(&dir);
    let info = model_find("whisperSmall").unwrap();
    let err = store.ensure("whisperSmall").unwrap_err();
    assert_eq!(err.kind(), StoreErrorKind::DownloadDisabled);
    let msg = err.to_string();
    assert!(msg.contains(&info.url), "message missing URL: {msg}");
    assert!(
        msg.contains(&info.file_name),
        "message missing file_name: {msg}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[cfg(feature = "download")]
mod download_tls_tests {
    use super::*;
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Write};
    use std::net::{SocketAddr, TcpListener, ToSocketAddrs};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration;

    use rcgen::{BasicConstraints, CertificateParams, DnType, IsCa, KeyPair};
    use roar::{DownloadCancelHandle, DownloadOptions, DownloadProgress, UreqHopClient};
    use rustls::pki_types::CertificateDer;
    use rustls::{ClientConfig, RootCertStore, ServerConfig, ServerConnection, StreamOwned};

    #[derive(Clone, Debug)]
    struct RecordedRequest {
        host: String,
        path: String,
        range: Option<String>,
        user_agent: Option<String>,
        accept_encoding: Option<String>,
    }

    enum ServerAction {
        Raw {
            status_line: String,
            headers: Vec<(String, String)>,
            body: Vec<u8>,
            /// Optional chunked slow streaming for cancel/truncation tests.
            chunk_delay: Option<(usize, Duration)>,
        },
    }

    type RequestHandler = Arc<dyn Fn(&RecordedRequest, usize) -> ServerAction + Send + Sync>;

    struct LocalTlsServer {
        addr: SocketAddr,
        ca_der: CertificateDer<'static>,
        stop: Arc<AtomicBool>,
        requests: Arc<Mutex<Vec<RecordedRequest>>>,
        thread: Option<JoinHandle<()>>,
    }

    impl LocalTlsServer {
        fn start(handler: RequestHandler) -> Self {
            // Generate ephemeral test CA + leaf certificate covering all test hostnames.
            let ca_key = KeyPair::generate().expect("ca key");
            let mut ca_params = CertificateParams::new(Vec::<String>::new()).unwrap();
            ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
            ca_params
                .distinguished_name
                .push(DnType::CommonName, "Roar Test CA");
            let ca_cert = ca_params.self_signed(&ca_key).expect("self-sign ca");
            let ca_der = ca_cert.der().clone();

            let leaf_key = KeyPair::generate().expect("leaf key");
            let sans = vec![
                "huggingface.co".to_owned(),
                "lfs.cdn.hf.co".to_owned(),
                "cas-bridge.xethub.hf.co".to_owned(),
                "mirror.example.com".to_owned(),
                "custom.example.com".to_owned(),
                "evil.example.com".to_owned(),
            ];
            let leaf_params = CertificateParams::new(sans).unwrap();
            let leaf_cert = leaf_params
                .signed_by(&leaf_key, &ca_cert, &ca_key)
                .expect("sign leaf");

            #[allow(deprecated)]
            let provider = Arc::new(rustls::crypto::ring::default_provider());
            let server_cfg = Arc::new(
                ServerConfig::builder_with_provider(provider)
                    .with_safe_default_protocol_versions()
                    .unwrap()
                    .with_no_client_auth()
                    .with_single_cert(
                        vec![leaf_cert.der().clone(), ca_der.clone()],
                        rustls::pki_types::PrivateKeyDer::Pkcs8(leaf_key.serialize_der().into()),
                    )
                    .expect("server tls config"),
            );

            let listener = TcpListener::bind("127.0.0.1:0").expect("bind 127.0.0.1:0");
            listener
                .set_nonblocking(true)
                .expect("set_nonblocking listener");
            let addr = listener.local_addr().unwrap();
            let stop = Arc::new(AtomicBool::new(false));
            let stop_cl = Arc::clone(&stop);
            let requests = Arc::new(Mutex::new(Vec::new()));
            let requests_cl = Arc::clone(&requests);
            let req_counter = Arc::new(AtomicUsize::new(0));

            let thread = thread::spawn(move || {
                let mut workers = Vec::new();
                while !stop_cl.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            let cfg = Arc::clone(&server_cfg);
                            let h = Arc::clone(&handler);
                            let reqs = Arc::clone(&requests_cl);
                            let counter = Arc::clone(&req_counter);
                            workers.push(thread::spawn(move || {
                                let _ = stream.set_nonblocking(false);
                                let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
                                let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
                                let Ok(conn) = ServerConnection::new(cfg) else {
                                    return;
                                };
                                let mut tls = StreamOwned::new(conn, stream);
                                let Some(req) = read_http_request(&mut tls) else {
                                    return;
                                };
                                let call_num = counter.fetch_add(1, Ordering::SeqCst);
                                reqs.lock().unwrap().push(req.clone());
                                match h(&req, call_num) {
                                    ServerAction::Raw {
                                        status_line,
                                        headers,
                                        body,
                                        chunk_delay,
                                    } => {
                                        let mut head = format!("HTTP/1.1 {status_line}\r\n");
                                        for (k, v) in headers {
                                            head.push_str(&format!("{k}: {v}\r\n"));
                                        }
                                        head.push_str("Connection: close\r\n\r\n");
                                        if tls.write_all(head.as_bytes()).is_err() {
                                            return;
                                        }
                                        if let Some((chunk_sz, delay)) = chunk_delay {
                                            for chunk in body.chunks(chunk_sz.max(1)) {
                                                if tls.write_all(chunk).is_err() {
                                                    return;
                                                }
                                                let _ = tls.flush();
                                                thread::sleep(delay);
                                            }
                                        } else {
                                            let _ = tls.write_all(&body);
                                            let _ = tls.flush();
                                        }
                                    }
                                }
                            }));
                        }
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
                for w in workers {
                    let _ = w.join();
                }
            });

            Self {
                addr,
                ca_der,
                stop,
                requests,
                thread: Some(thread),
            }
        }

        fn hop_client(&self) -> Arc<UreqHopClient> {
            let mut roots = RootCertStore::empty();
            roots.add(self.ca_der.clone()).expect("add test CA");
            #[allow(deprecated)]
            let provider = Arc::new(rustls::crypto::ring::default_provider());
            let tls_cfg = ClientConfig::builder_with_provider(provider)
                .with_safe_default_protocol_versions()
                .unwrap()
                .with_root_certificates(roots)
                .with_no_client_auth();

            let addr = self.addr;
            let agent = ureq::AgentBuilder::new()
                .redirects(0)
                .timeout_connect(Duration::from_secs(15))
                .timeout_read(Duration::from_secs(45))
                .tls_config(Arc::new(tls_cfg))
                .resolver(move |_netloc: &str| Ok(vec![addr]))
                .build();
            Arc::new(UreqHopClient::from_agent(agent))
        }

        fn recorded_requests(&self) -> Vec<RecordedRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl Drop for LocalTlsServer {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            let _ = self.addr.to_socket_addrs();
            if let Some(t) = self.thread.take() {
                let _ = t.join();
            }
        }
    }

    fn read_http_request<R: std::io::Read>(stream: &mut R) -> Option<RecordedRequest> {
        let mut reader = BufReader::new(stream);
        let mut req_line = String::new();
        if reader.read_line(&mut req_line).ok()? == 0 {
            return None;
        }
        let mut parts = req_line.split_whitespace();
        let _method = parts.next()?;
        let path = parts.next()?.to_owned();

        let mut headers = HashMap::new();
        loop {
            let mut line = String::new();
            if reader.read_line(&mut line).ok()? == 0 {
                break;
            }
            let trimmed = line.trim_end_matches(['\r', '\n']);
            if trimmed.is_empty() {
                break;
            }
            if let Some((k, v)) = trimmed.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }

        Some(RecordedRequest {
            host: headers.get("host").cloned().unwrap_or_default(),
            path,
            range: headers.get("range").cloned(),
            user_agent: headers.get("user-agent").cloned(),
            accept_encoding: headers.get("accept-encoding").cloned(),
        })
    }

    fn parse_range_start(range: Option<&str>) -> Option<u64> {
        let r = range?.trim().strip_prefix("bytes=")?;
        let start = r.strip_suffix('-')?;
        start.parse::<u64>().ok()
    }

    fn test_payload(len: usize) -> Vec<u8> {
        (0..len).map(|i| ((i * 31 + 17) % 251) as u8).collect()
    }

    fn ok_full(body: Vec<u8>) -> ServerAction {
        let len = body.len();
        ServerAction::Raw {
            status_line: "200 OK".to_owned(),
            headers: vec![("Content-Length".to_owned(), len.to_string())],
            body,
            chunk_delay: None,
        }
    }

    fn partial_from(full: &[u8], start: u64) -> ServerAction {
        let total = full.len() as u64;
        if start >= total {
            return ServerAction::Raw {
                status_line: "416 Range Not Satisfiable".to_owned(),
                headers: vec![("Content-Length".to_owned(), "0".to_owned())],
                body: Vec::new(),
                chunk_delay: None,
            };
        }
        let slice = full[start as usize..].to_vec();
        let end = total - 1;
        ServerAction::Raw {
            status_line: "206 Partial Content".to_owned(),
            headers: vec![
                ("Content-Length".to_owned(), slice.len().to_string()),
                (
                    "Content-Range".to_owned(),
                    format!("bytes {start}-{end}/{total}"),
                ),
            ],
            body: slice,
            chunk_delay: None,
        }
    }

    #[test]
    fn tls_fresh_download_headers_and_progress() {
        let payload = Arc::new(test_payload(64 * 1024));
        let payload_srv = Arc::clone(&payload);
        let server =
            LocalTlsServer::start(Arc::new(move |_req, _| ok_full((*payload_srv).clone())));

        let dir = temp_dir("tls-fresh");
        let hash = sha256_hex(&payload);
        let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
        store
            .register_custom(
                CustomModel::from_url("fresh", "https://custom.example.com/fresh.gguf", &hash)
                    .size(payload.len() as u64),
            )
            .unwrap();

        let progress_events = Arc::new(Mutex::new(Vec::<DownloadProgress>::new()));
        let pe = Arc::clone(&progress_events);
        let path = store
            .download(
                "fresh",
                &DownloadOptions::new().on_progress(move |p| {
                    pe.lock().unwrap().push(p);
                }),
            )
            .unwrap();

        assert_eq!(fs::read(&path).unwrap(), *payload);
        assert!(!dir
            .join(format!(
                "{}.part",
                path.file_name().unwrap().to_str().unwrap()
            ))
            .exists());

        let reqs = server.recorded_requests();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].user_agent.as_deref(), Some("roar-model-download/1"));
        assert_eq!(reqs[0].accept_encoding.as_deref(), Some("identity"));
        assert_eq!(reqs[0].range, None);

        let prog = progress_events.lock().unwrap();
        assert!(!prog.is_empty());
        assert_eq!(prog.last().unwrap().bytes_done, payload.len() as u64);
        assert_eq!(prog.last().unwrap().total_bytes, Some(payload.len() as u64));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tls_resume_206_and_416_complete_and_200_on_resume() {
        let payload = Arc::new(test_payload(48 * 1024));
        let hash = sha256_hex(&payload);

        // 1. Resume via 206.
        {
            let p_srv = Arc::clone(&payload);
            let server = LocalTlsServer::start(Arc::new(move |req, _| {
                if let Some(start) = parse_range_start(req.range.as_deref()) {
                    partial_from(&p_srv, start)
                } else {
                    ok_full((*p_srv).clone())
                }
            }));
            let dir = temp_dir("tls-resume");
            let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
            store
                .register_custom(
                    CustomModel::from_url("res", "https://custom.example.com/res.gguf", &hash)
                        .size(payload.len() as u64),
                )
                .unwrap();
            let resolved = store.resolve("res").unwrap();
            let part = dir.join(format!("{}.part", resolved.file_name));
            fs::write(&part, &payload[..20_000]).unwrap();

            let path = store.download("res", &DownloadOptions::new()).unwrap();
            assert_eq!(fs::read(&path).unwrap(), *payload);
            let reqs = server.recorded_requests();
            assert_eq!(reqs[0].range.as_deref(), Some("bytes=20000-"));
            let _ = fs::remove_dir_all(&dir);
        }

        // 2. 416 with complete .part file succeeds.
        {
            let p_srv = Arc::clone(&payload);
            let server = LocalTlsServer::start(Arc::new(move |req, _| {
                if let Some(start) = parse_range_start(req.range.as_deref()) {
                    partial_from(&p_srv, start)
                } else {
                    ok_full((*p_srv).clone())
                }
            }));
            let dir = temp_dir("tls-416");
            let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
            store
                .register_custom(
                    CustomModel::from_url("done416", "https://custom.example.com/416.gguf", &hash)
                        .size(payload.len() as u64),
                )
                .unwrap();
            let resolved = store.resolve("done416").unwrap();
            let part = dir.join(format!("{}.part", resolved.file_name));
            fs::write(&part, &*payload).unwrap();

            let path = store.download("done416", &DownloadOptions::new()).unwrap();
            assert_eq!(fs::read(&path).unwrap(), *payload);
            let _ = fs::remove_dir_all(&dir);
        }

        // 3. 200 on resume restarts cleanly from zero.
        {
            let p_srv = Arc::clone(&payload);
            let server = LocalTlsServer::start(Arc::new(move |_req, _| ok_full((*p_srv).clone())));
            let dir = temp_dir("tls-200-resume");
            let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
            store
                .register_custom(
                    CustomModel::from_url("r200", "https://custom.example.com/r200.gguf", &hash)
                        .size(payload.len() as u64),
                )
                .unwrap();
            let resolved = store.resolve("r200").unwrap();
            let part = dir.join(format!("{}.part", resolved.file_name));
            fs::write(&part, &payload[..12_345]).unwrap();

            let path = store.download("r200", &DownloadOptions::new()).unwrap();
            assert_eq!(fs::read(&path).unwrap(), *payload);
            let reqs = server.recorded_requests();
            assert_eq!(reqs.len(), 1);
            assert_eq!(reqs[0].range.as_deref(), Some("bytes=12345-"));
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn tls_wrong_content_range_and_incomplete_416_drop_part_and_restart() {
        let payload = Arc::new(test_payload(32 * 1024));
        let hash = sha256_hex(&payload);

        // 1. Wrong Content-Range on 206 -> drops .part and retries once from 0 (200 OK recovers).
        {
            let p_srv = Arc::clone(&payload);
            let server = LocalTlsServer::start(Arc::new(move |req, _| {
                if req.range.is_some() {
                    ServerAction::Raw {
                        status_line: "206 Partial Content".to_owned(),
                        headers: vec![
                            (
                                "Content-Length".to_owned(),
                                (p_srv.len() - 10_000).to_string(),
                            ),
                            (
                                "Content-Range".to_owned(),
                                // Wrong start offset (9999 instead of 10000).
                                format!("bytes 9999-{}/{}", p_srv.len() - 1, p_srv.len()),
                            ),
                        ],
                        body: p_srv[10_000..].to_vec(),
                        chunk_delay: None,
                    }
                } else {
                    ok_full((*p_srv).clone())
                }
            }));

            let dir = temp_dir("tls-bad-cr-recover");
            let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
            store
                .register_custom(
                    CustomModel::from_url("badcr", "https://custom.example.com/badcr.gguf", &hash)
                        .size(payload.len() as u64),
                )
                .unwrap();
            let resolved = store.resolve("badcr").unwrap();
            let part = dir.join(format!("{}.part", resolved.file_name));
            fs::write(&part, &payload[..10_000]).unwrap();

            let path = store.download("badcr", &DownloadOptions::new()).unwrap();
            assert_eq!(fs::read(&path).unwrap(), *payload);
            assert!(!part.exists());
            let reqs = server.recorded_requests();
            assert_eq!(reqs.len(), 2);
            assert_eq!(reqs[0].range.as_deref(), Some("bytes=10000-"));
            assert_eq!(reqs[1].range, None);
            let _ = fs::remove_dir_all(&dir);
        }

        // 2. Missing Content-Range on 206 even on retry -> fails with ServerStatus AND removes .part.
        {
            let p_srv = Arc::clone(&payload);
            let server = LocalTlsServer::start(Arc::new(move |_req, _| ServerAction::Raw {
                status_line: "206 Partial Content".to_owned(),
                headers: vec![("Content-Length".to_owned(), p_srv.len().to_string())],
                body: (*p_srv).clone(),
                chunk_delay: None,
            }));

            let dir = temp_dir("tls-missing-cr-fail");
            let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
            store
                .register_custom(
                    CustomModel::from_url(
                        "missingcr",
                        "https://custom.example.com/missingcr.gguf",
                        &hash,
                    )
                    .size(payload.len() as u64),
                )
                .unwrap();
            let resolved = store.resolve("missingcr").unwrap();
            let part = dir.join(format!("{}.part", resolved.file_name));
            fs::write(&part, &payload[..10_000]).unwrap();

            let err = store
                .download("missingcr", &DownloadOptions::new())
                .unwrap_err();
            assert_eq!(err.kind(), StoreErrorKind::ServerStatus);
            assert_eq!(err.status_code(), Some(206));
            assert!(!part.exists(), "bad-resume .part must be deleted");
            let reqs = server.recorded_requests();
            assert_eq!(reqs.len(), 2);
            assert_eq!(reqs[0].range.as_deref(), Some("bytes=10000-"));
            assert_eq!(reqs[1].range, None);
            let _ = fs::remove_dir_all(&dir);
        }

        // 3. 416 for an incomplete .part -> drops .part and restarts once from 0 (200 OK recovers).
        {
            let p_srv = Arc::clone(&payload);
            let server = LocalTlsServer::start(Arc::new(move |req, _| {
                if req.range.is_some() {
                    ServerAction::Raw {
                        status_line: "416 Range Not Satisfiable".to_owned(),
                        headers: vec![("Content-Length".to_owned(), "0".to_owned())],
                        body: Vec::new(),
                        chunk_delay: None,
                    }
                } else {
                    ok_full((*p_srv).clone())
                }
            }));

            let dir = temp_dir("tls-incomplete-416");
            let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
            store
                .register_custom(
                    CustomModel::from_url(
                        "inc416",
                        "https://custom.example.com/inc416.gguf",
                        &hash,
                    )
                    .size(payload.len() as u64),
                )
                .unwrap();
            let resolved = store.resolve("inc416").unwrap();
            let part = dir.join(format!("{}.part", resolved.file_name));
            fs::write(&part, &payload[..10_000]).unwrap();

            let path = store.download("inc416", &DownloadOptions::new()).unwrap();
            assert_eq!(fs::read(&path).unwrap(), *payload);
            assert!(!part.exists());
            let reqs = server.recorded_requests();
            assert_eq!(reqs.len(), 2);
            assert_eq!(reqs[0].range.as_deref(), Some("bytes=10000-"));
            assert_eq!(reqs[1].range, None);
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn tls_corrupt_resume_recovers_once_and_corrupt_twice_fails() {
        let payload = Arc::new(test_payload(32 * 1024));
        let hash = sha256_hex(&payload);

        // 1. Corrupt resumed .part -> fails hash -> deletes .part -> retries from 0 -> succeeds.
        {
            let p_srv = Arc::clone(&payload);
            let server = LocalTlsServer::start(Arc::new(move |req, _| {
                if let Some(start) = parse_range_start(req.range.as_deref()) {
                    partial_from(&p_srv, start)
                } else {
                    ok_full((*p_srv).clone())
                }
            }));
            let dir = temp_dir("tls-corrupt-recover");
            let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
            store
                .register_custom(
                    CustomModel::from_url("rec", "https://custom.example.com/rec.gguf", &hash)
                        .size(payload.len() as u64),
                )
                .unwrap();
            let resolved = store.resolve("rec").unwrap();
            let mut bad_prefix = payload[..10_000].to_vec();
            bad_prefix[0] ^= 0xFF;
            fs::write(
                dir.join(format!("{}.part", resolved.file_name)),
                &bad_prefix,
            )
            .unwrap();

            let path = store.download("rec", &DownloadOptions::new()).unwrap();
            assert_eq!(fs::read(&path).unwrap(), *payload);
            let reqs = server.recorded_requests();
            assert_eq!(reqs.len(), 2);
            assert_eq!(reqs[0].range.as_deref(), Some("bytes=10000-"));
            assert_eq!(reqs[1].range, None);
            let _ = fs::remove_dir_all(&dir);
        }

        // 2. Corrupt resumed .part AND server still sends corrupt bytes -> Checksum error & .part removed.
        {
            let mut corrupt = (*payload).clone();
            corrupt[20_000] ^= 0xAA;
            let c_srv = Arc::new(corrupt);
            let server = LocalTlsServer::start(Arc::new(move |req, _| {
                if let Some(start) = parse_range_start(req.range.as_deref()) {
                    partial_from(&c_srv, start)
                } else {
                    ok_full((*c_srv).clone())
                }
            }));
            let dir = temp_dir("tls-corrupt-twice");
            let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
            store
                .register_custom(
                    CustomModel::from_url("bad2", "https://custom.example.com/bad2.gguf", &hash)
                        .size(payload.len() as u64),
                )
                .unwrap();
            let resolved = store.resolve("bad2").unwrap();
            let part = dir.join(format!("{}.part", resolved.file_name));
            let mut bad_prefix = payload[..10_000].to_vec();
            bad_prefix[0] ^= 0xFF;
            fs::write(&part, &bad_prefix).unwrap();

            let err = store.download("bad2", &DownloadOptions::new()).unwrap_err();
            assert_eq!(err.kind(), StoreErrorKind::Checksum);
            assert!(!part.exists(), "corrupt .part must be removed");
            assert_eq!(server.recorded_requests().len(), 2);
            let _ = fs::remove_dir_all(&dir);
        }

        // 3. Corrupt fresh download fails immediately without retrying and removes .part.
        {
            let mut corrupt = (*payload).clone();
            corrupt[0] ^= 0x55;
            let c_srv = Arc::new(corrupt);
            let server = LocalTlsServer::start(Arc::new(move |_req, _| ok_full((*c_srv).clone())));
            let dir = temp_dir("tls-corrupt-fresh");
            let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
            store
                .register_custom(
                    CustomModel::from_url("badfresh", "https://custom.example.com/bf.gguf", &hash)
                        .size(payload.len() as u64),
                )
                .unwrap();
            let resolved = store.resolve("badfresh").unwrap();
            let part = dir.join(format!("{}.part", resolved.file_name));
            let err = store
                .download("badfresh", &DownloadOptions::new())
                .unwrap_err();
            assert_eq!(err.kind(), StoreErrorKind::Checksum);
            assert!(!part.exists(), "corrupt fresh .part must be removed");
            assert_eq!(server.recorded_requests().len(), 1);
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn tls_truncated_body_returns_connection_error() {
        let payload = Arc::new(test_payload(32 * 1024));
        let hash = sha256_hex(&payload);
        let p_srv = Arc::clone(&payload);
        let server = LocalTlsServer::start(Arc::new(move |_req, _| ServerAction::Raw {
            status_line: "200 OK".to_owned(),
            headers: vec![("Content-Length".to_owned(), p_srv.len().to_string())],
            // Close stream after only half the advertised bytes.
            body: p_srv[..10_000].to_vec(),
            chunk_delay: None,
        }));

        let dir = temp_dir("tls-trunc");
        let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
        store
            .register_custom(
                CustomModel::from_url("trunc", "https://custom.example.com/trunc.gguf", &hash)
                    .size(payload.len() as u64),
            )
            .unwrap();
        let err = store
            .download("trunc", &DownloadOptions::new())
            .unwrap_err();
        assert_eq!(err.kind(), StoreErrorKind::Connection);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tls_redirects_http_refused_and_foreign_refused_for_builtins() {
        // 1. Redirect to http:// is refused.
        {
            let server = LocalTlsServer::start(Arc::new(|_req, _| ServerAction::Raw {
                status_line: "302 Found".to_owned(),
                headers: vec![(
                    "Location".to_owned(),
                    "http://custom.example.com/insecure.gguf".to_owned(),
                )],
                body: Vec::new(),
                chunk_delay: None,
            }));
            let dir = temp_dir("tls-redir-http");
            let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
            store
                .register_custom(CustomModel::from_url(
                    "rhttp",
                    "https://custom.example.com/start.gguf",
                    "a".repeat(64),
                ))
                .unwrap();
            let err = store
                .download("rhttp", &DownloadOptions::new())
                .unwrap_err();
            assert_eq!(err.kind(), StoreErrorKind::ServerStatus);
            assert_eq!(server.recorded_requests().len(), 1);
            let _ = fs::remove_dir_all(&dir);
        }

        // 2. Built-in allows huggingface.co -> lfs.cdn.hf.co, then REFUSES redirect to evil.example.com.
        {
            let server = LocalTlsServer::start(Arc::new(|req, _| {
                if req.host == "huggingface.co" {
                    ServerAction::Raw {
                        status_line: "302 Found".to_owned(),
                        headers: vec![(
                            "Location".to_owned(),
                            "https://lfs.cdn.hf.co/blob".to_owned(),
                        )],
                        body: Vec::new(),
                        chunk_delay: None,
                    }
                } else {
                    ServerAction::Raw {
                        status_line: "302 Found".to_owned(),
                        headers: vec![(
                            "Location".to_owned(),
                            "https://evil.example.com/spoofed.gguf".to_owned(),
                        )],
                        body: Vec::new(),
                        chunk_delay: None,
                    }
                }
            }));
            let dir = temp_dir("tls-builtin-foreign");
            let store = ModelStore::new(&dir).with_hop_client(server.hop_client());
            let err = store
                .download("whisperSmall", &DownloadOptions::new())
                .unwrap_err();
            assert_eq!(err.kind(), StoreErrorKind::ServerStatus);
            let reqs = server.recorded_requests();
            assert_eq!(
                reqs.len(),
                2,
                "must follow hf -> cdn.hf.co then stop before evil"
            );
            assert_eq!(reqs[0].host, "huggingface.co");
            assert_eq!(reqs[1].host, "lfs.cdn.hf.co");
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn tls_cancel_keeps_part_then_resume_completes() {
        let payload = Arc::new(test_payload(64 * 1024));
        let hash = sha256_hex(&payload);
        let p_srv = Arc::clone(&payload);
        let server = LocalTlsServer::start(Arc::new(move |req, _| {
            if let Some(start) = parse_range_start(req.range.as_deref()) {
                partial_from(&p_srv, start)
            } else {
                ServerAction::Raw {
                    status_line: "200 OK".to_owned(),
                    headers: vec![("Content-Length".to_owned(), p_srv.len().to_string())],
                    body: (*p_srv).clone(),
                    chunk_delay: Some((4096, Duration::from_millis(10))),
                }
            }
        }));

        let dir = temp_dir("tls-cancel-resume");
        let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
        store
            .register_custom(
                CustomModel::from_url("can", "https://custom.example.com/can.gguf", &hash)
                    .size(payload.len() as u64),
            )
            .unwrap();
        let resolved = store.resolve("can").unwrap();
        let part = dir.join(format!("{}.part", resolved.file_name));

        let cancel = DownloadCancelHandle::new();
        let cancel_cl = cancel.clone();
        let err = store
            .download(
                "can",
                &DownloadOptions::new()
                    .cancel_handle(&cancel)
                    .on_progress(move |p| {
                        if p.bytes_done >= 8192 {
                            cancel_cl.cancel();
                        }
                    }),
            )
            .unwrap_err();
        assert_eq!(err.kind(), StoreErrorKind::Cancelled);
        assert!(part.is_file(), "cancel must preserve .part for resume");
        let partial_len = fs::metadata(&part).unwrap().len();
        assert!(partial_len > 0 && partial_len < payload.len() as u64);

        // Resume and complete.
        let path = store.download("can", &DownloadOptions::new()).unwrap();
        assert_eq!(fs::read(&path).unwrap(), *payload);
        assert!(!part.exists());
        let reqs = server.recorded_requests();
        assert_eq!(reqs.len(), 2);
        assert_eq!(
            reqs[1].range.as_deref(),
            Some(format!("bytes={partial_len}-").as_str())
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn tls_mirror_and_custom_without_size_and_parallel_calls() {
        let payload = Arc::new(test_payload(40 * 1024));
        let hash = sha256_hex(&payload);
        let p_srv = Arc::clone(&payload);
        let server = LocalTlsServer::start(Arc::new(move |req, _| {
            if req.path == "/mirror-redir" {
                return ServerAction::Raw {
                    status_line: "302 Found".to_owned(),
                    headers: vec![(
                        "Location".to_owned(),
                        "https://mirror.example.com/final.gguf".to_owned(),
                    )],
                    body: Vec::new(),
                    chunk_delay: None,
                };
            }
            ServerAction::Raw {
                status_line: "200 OK".to_owned(),
                headers: vec![("Content-Length".to_owned(), p_srv.len().to_string())],
                body: (*p_srv).clone(),
                chunk_delay: Some((8192, Duration::from_millis(5))),
            }
        }));

        let dir = temp_dir("tls-mirror-parallel");
        let mut store = ModelStore::new(&dir).with_hop_client(server.hop_client());
        // Custom URL model WITHOUT explicit size (learns size from Content-Length).
        store
            .register_custom(CustomModel::from_url(
                "cust-nosize",
                "https://custom.example.com/orig.gguf",
                &hash,
            ))
            .unwrap();
        // Set mirror to mirror.example.com (redirecting to final.gguf on same safe HTTPS host).
        store
            .set_mirror(
                "cust-nosize",
                Some("https://mirror.example.com/mirror-redir"),
            )
            .unwrap();

        let store = Arc::new(store);
        let mut threads = Vec::new();
        for _ in 0..4 {
            let st = Arc::clone(&store);
            threads.push(thread::spawn(move || {
                st.download("cust-nosize", &DownloadOptions::new())
            }));
        }
        let mut paths = Vec::new();
        for t in threads {
            paths.push(t.join().unwrap().unwrap());
        }
        for p in &paths {
            assert_eq!(p, &paths[0]);
            assert_eq!(fs::read(p).unwrap(), *payload);
        }

        // Single-flight: only 1 download (2 hops: /mirror-redir -> /final.gguf) ran across all 4 threads!
        let reqs = server.recorded_requests();
        assert_eq!(
            reqs.len(),
            2,
            "parallel callers must share/wait instead of downloading 4 times: got {reqs:?}"
        );
        assert_eq!(reqs[0].host, "mirror.example.com");
        assert_eq!(reqs[0].path, "/mirror-redir");
        assert_eq!(reqs[1].host, "mirror.example.com");
        assert_eq!(reqs[1].path, "/final.gguf");

        let _ = fs::remove_dir_all(&dir);
    }
}
