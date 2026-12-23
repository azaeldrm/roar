package roar

import (
	"bytes"
	"context"
	"crypto/ecdsa"
	"crypto/elliptic"
	"crypto/rand"
	"crypto/sha256"
	"crypto/tls"
	"crypto/x509"
	"crypto/x509/pkix"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"log"
	"math/big"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type testTLSFixture struct {
	server *httptest.Server
	client *http.Client
}

func newTestTLSFixture(t *testing.T, handler http.Handler) *testTLSFixture {
	t.Helper()

	key, err := ecdsa.GenerateKey(elliptic.P256(), rand.Reader)
	if err != nil {
		t.Fatalf("generate key: %v", err)
	}
	serial, err := rand.Int(rand.Reader, new(big.Int).Lsh(big.NewInt(1), 62))
	if err != nil {
		t.Fatalf("serial: %v", err)
	}
	tmpl := &x509.Certificate{
		SerialNumber: serial,
		Subject:      pkix.Name{CommonName: "roar-test-tls"},
		NotBefore:    time.Now().Add(-time.Hour),
		NotAfter:     time.Now().Add(24 * time.Hour),
		KeyUsage:     x509.KeyUsageDigitalSignature | x509.KeyUsageKeyEncipherment | x509.KeyUsageCertSign,
		ExtKeyUsage:  []x509.ExtKeyUsage{x509.ExtKeyUsageServerAuth},
		DNSNames: []string{
			"huggingface.co",
			"cdn.cdn.hf.co",
			"cas-bridge.xethub.hf.co",
			"mirror.example.com",
			"evil.example.com",
			"custom.example.com",
		},
		IPAddresses:           []net.IP{net.ParseIP("127.0.0.1")},
		BasicConstraintsValid: true,
		IsCA:                  true,
	}
	der, err := x509.CreateCertificate(rand.Reader, tmpl, tmpl, &key.PublicKey, key)
	if err != nil {
		t.Fatalf("create cert: %v", err)
	}
	cert, err := x509.ParseCertificate(der)
	if err != nil {
		t.Fatalf("parse cert: %v", err)
	}
	pool := x509.NewCertPool()
	pool.AddCert(cert)

	srv := httptest.NewUnstartedServer(handler)
	srv.Config.ErrorLog = log.New(io.Discard, "", 0)
	srv.TLS = &tls.Config{
		Certificates: []tls.Certificate{{
			Certificate: [][]byte{der},
			PrivateKey:  key,
		}},
	}
	srv.StartTLS()
	t.Cleanup(srv.Close)

	srvAddr := srv.Listener.Addr().String()
	dialer := &net.Dialer{Timeout: 5 * time.Second}
	tr := &http.Transport{
		DialContext: func(ctx context.Context, network, _ string) (net.Conn, error) {
			return dialer.DialContext(ctx, network, srvAddr)
		},
		TLSClientConfig:    &tls.Config{RootCAs: pool},
		DisableCompression: true,
	}
	t.Cleanup(tr.CloseIdleConnections)

	return &testTLSFixture{
		server: srv,
		client: &http.Client{Transport: tr},
	}
}

func makeTestGGUFPayload(size int) ([]byte, string) {
	if size < 64 {
		size = 64
	}
	buf := make([]byte, size)
	copy(buf, []byte("GGUF"))
	for i := 4; i < len(buf); i++ {
		buf[i] = byte((i*31 + 17) & 0xFF)
	}
	sum := sha256.Sum256(buf)
	return buf, hex.EncodeToString(sum[:])
}

func newSyntheticStore(t *testing.T, client *http.Client, builtins map[string]ModelInfo) *ModelStore {
	t.Helper()
	store := NewModelStore(t.TempDir())
	store.client = client
	store.usableSpaceFn = func(string) (int64, error) { return 1 << 34, nil }
	store.lookupBuiltin = func(id string) (ModelInfo, error) {
		if m, ok := builtins[id]; ok {
			return m, nil
		}
		return ModelInfo{}, &Error{Status: StatusInvalidArg, Op: "find_model", Detail: "unknown model id"}
	}
	return store
}

func serveRangePayload(w http.ResponseWriter, r *http.Request, payload []byte) {
	rng := r.Header.Get("Range")
	if rng == "" {
		w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
		w.WriteHeader(http.StatusOK)
		_, _ = w.Write(payload)
		return
	}
	const prefix = "bytes="
	if !strings.HasPrefix(rng, prefix) || !strings.HasSuffix(rng, "-") {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	off, err := strconv.Atoi(strings.TrimSuffix(strings.TrimPrefix(rng, prefix), "-"))
	if err != nil || off < 0 {
		w.WriteHeader(http.StatusBadRequest)
		return
	}
	if off >= len(payload) {
		w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
		return
	}
	w.Header().Set("Content-Range", fmt.Sprintf("bytes %d-%d/%d", off, len(payload)-1, len(payload)))
	w.Header().Set("Content-Length", strconv.Itoa(len(payload)-off))
	w.WriteHeader(http.StatusPartialContent)
	_, _ = w.Write(payload[off:])
}

func TestRecommendedModel(t *testing.T) {
	if got := RecommendedModel(false, false); got != "nano" {
		t.Fatalf("RecommendedModel(false, false) = %q, want nano", got)
	}
	if got := RecommendedModel(true, false); got != "whisper" {
		t.Fatalf("RecommendedModel(true, false) = %q, want whisper", got)
	}
	if got := RecommendedModel(false, true); got != "whisper" {
		t.Fatalf("RecommendedModel(false, true) = %q, want whisper", got)
	}
	if got := RecommendedModel(true, true); got != "whisper" {
		t.Fatalf("RecommendedModel(true, true) = %q, want whisper", got)
	}
}

func TestModelStoreRealCatalogIntegration(t *testing.T) {
	store := NewModelStore(t.TempDir())
	if store.Dir() == "" {
		t.Fatal("Dir() is empty")
	}
	// Real C catalog lookup through SetMirror validation (no network traffic).
	if err := store.SetMirror("nano", "https://mirror.example.com/nano.gguf"); err != nil {
		t.Fatalf("SetMirror(nano) error: %v", err)
	}
	if err := store.SetMirror("nano", ""); err != nil {
		t.Fatalf("SetMirror(nano, clear) error: %v", err)
	}
	if err := store.SetMirror("nano", "http://mirror.example.com/nano.gguf"); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("SetMirror(http) error = %v, want ErrInvalidArg", err)
	}
	if err := store.SetMirror("nano", "https://user:@mirror.example.com/nano.gguf"); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("SetMirror(userinfo) error = %v, want ErrInvalidArg", err)
	}
	if err := store.SetMirror("nano", "https://mirror.example.com:8443/nano.gguf"); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("SetMirror(non-default port) error = %v, want ErrInvalidArg", err)
	}
	if err := store.SetMirror("does-not-exist", "https://mirror.example.com/x.gguf"); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("SetMirror(unknown) error = %v, want ErrInvalidArg", err)
	}
	if _, err := store.Verify("nano"); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("Verify(absent nano) error = %v, want os.ErrNotExist", err)
	}
}

func TestModelStoreFreshResumeAndRedirects(t *testing.T) {
	baseGoroutines := runtime.NumGoroutine()
	t.Cleanup(func() {
		waitForGoroutines(t, baseGoroutines+4)
	})

	payload, digest := makeTestGGUFPayload(64 * 1024)
	builtin := ModelInfo{
		ID:       "test-builtin",
		Name:     "Test Builtin",
		FileName: "test-builtin-" + digest[:16] + ".gguf",
		Size:     uint64(len(payload)),
		SHA256:   digest,
		URL:      "https://huggingface.co/org/repo/resolve/main/model.gguf",
		Strict:   true,
		Hints:    false,
	}

	t.Run("fresh_with_allowed_hf_redirect", func(t *testing.T) {
		var sawUA, sawAE string
		var hops atomic.Int32
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			hops.Add(1)
			sawUA = r.Header.Get("User-Agent")
			sawAE = r.Header.Get("Accept-Encoding")
			switch r.Host {
			case "huggingface.co":
				http.Redirect(w, r, "https://cdn.cdn.hf.co/blob/1", http.StatusFound)
			case "cdn.cdn.hf.co":
				http.Redirect(w, r, "https://cas-bridge.xethub.hf.co/blob/1", http.StatusTemporaryRedirect)
			case "cas-bridge.xethub.hf.co":
				serveRangePayload(w, r, payload)
			default:
				w.WriteHeader(http.StatusBadGateway)
			}
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		var lastDone, lastTotal int64
		var progressCalls int
		m, err := store.Ensure(context.Background(), builtin.ID, func(done, total int64) {
			progressCalls++
			if done < lastDone {
				t.Errorf("progress went backwards: %d < %d", done, lastDone)
			}
			lastDone, lastTotal = done, total
		})
		if err != nil {
			t.Fatalf("Ensure fresh error: %v", err)
		}
		if sawUA != storeDownloadAgent {
			t.Fatalf("User-Agent = %q, want %q", sawUA, storeDownloadAgent)
		}
		if sawAE != "identity" {
			t.Fatalf("Accept-Encoding = %q, want identity", sawAE)
		}
		if hops.Load() != 3 {
			t.Fatalf("hops = %d, want 3", hops.Load())
		}
		if progressCalls == 0 || lastDone != int64(len(payload)) || lastTotal != int64(len(payload)) {
			t.Fatalf("progress = (%d, %d) calls=%d, want (%d, %d)", lastDone, lastTotal, progressCalls, len(payload), len(payload))
		}
		if m.Strict != true || m.Hints != false || m.Size != int64(len(payload)) || m.SHA256 != digest {
			t.Fatalf("unexpected StoredModel metadata: %+v", m)
		}
		if filepath.Base(m.Path) != builtin.FileName {
			t.Fatalf("file name = %q, want %q", filepath.Base(m.Path), builtin.FileName)
		}
		if _, err := os.Stat(m.Path + ".part"); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected .part removed after install, stat err = %v", err)
		}
		gotBytes, err := os.ReadFile(m.Path)
		if err != nil || !bytes.Equal(gotBytes, payload) {
			t.Fatalf("installed bytes mismatch (err=%v)", err)
		}

		// Second Ensure hits verified file without network calls.
		hopsBefore := hops.Load()
		m2, err := store.Ensure(context.Background(), builtin.ID, nil)
		if err != nil {
			t.Fatalf("second Ensure error: %v", err)
		}
		if hops.Load() != hopsBefore || m2.Path != m.Path {
			t.Fatalf("second Ensure unexpectedly hit network: hops %d -> %d", hopsBefore, hops.Load())
		}

		// Verify and Delete.
		if _, err := store.Verify(builtin.ID); err != nil {
			t.Fatalf("Verify error: %v", err)
		}
		if err := store.Delete(builtin.ID); err != nil {
			t.Fatalf("Delete error: %v", err)
		}
		if err := store.Delete(builtin.ID); err != nil {
			t.Fatalf("idempotent Delete error: %v", err)
		}
		if _, err := store.Verify(builtin.ID); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("Verify after Delete = %v, want os.ErrNotExist", err)
		}
	})

	t.Run("resume_range_206", func(t *testing.T) {
		var sawRange string
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			sawRange = r.Header.Get("Range")
			serveRangePayload(w, r, payload)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		prefixLen := 20000
		partPath := filepath.Join(store.Dir(), builtin.FileName+".part")
		if err := os.WriteFile(partPath, payload[:prefixLen], 0o644); err != nil {
			t.Fatalf("write partial: %v", err)
		}
		m, err := store.Ensure(context.Background(), builtin.ID, nil)
		if err != nil {
			t.Fatalf("Ensure resume error: %v", err)
		}
		if sawRange != fmt.Sprintf("bytes=%d-", prefixLen) {
			t.Fatalf("Range header = %q, want bytes=%d-", sawRange, prefixLen)
		}
		got, _ := os.ReadFile(m.Path)
		if !bytes.Equal(got, payload) {
			t.Fatal("resumed file content mismatch")
		}
	})

	t.Run("200_on_resume_restarts", func(t *testing.T) {
		var reqs atomic.Int32
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			reqs.Add(1)
			// Ignore Range header and send 200 full body.
			w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(payload)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		partPath := filepath.Join(store.Dir(), builtin.FileName+".part")
		if err := os.WriteFile(partPath, bytes.Repeat([]byte{0xAA}, 12345), 0o644); err != nil {
			t.Fatalf("write partial: %v", err)
		}
		m, err := store.Ensure(context.Background(), builtin.ID, nil)
		if err != nil {
			t.Fatalf("Ensure 200-on-resume error: %v", err)
		}
		if reqs.Load() != 1 {
			t.Fatalf("requests = %d, want 1", reqs.Load())
		}
		got, _ := os.ReadFile(m.Path)
		if !bytes.Equal(got, payload) {
			t.Fatal("200-on-resume content mismatch")
		}
	})

	t.Run("wrong_content_range_restarts", func(t *testing.T) {
		var reqs atomic.Int32
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := reqs.Add(1)
			if n == 1 {
				// Bad start offset in Content-Range.
				w.Header().Set("Content-Range", fmt.Sprintf("bytes 0-%d/%d", len(payload)-1, len(payload)))
				w.WriteHeader(http.StatusPartialContent)
				_, _ = w.Write(payload)
				return
			}
			if r.Header.Get("Range") != "" {
				t.Errorf("retry after bad Content-Range sent Range=%q, want empty", r.Header.Get("Range"))
			}
			serveRangePayload(w, r, payload)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		partPath := filepath.Join(store.Dir(), builtin.FileName+".part")
		if err := os.WriteFile(partPath, payload[:10000], 0o644); err != nil {
			t.Fatalf("write partial: %v", err)
		}
		m, err := store.Ensure(context.Background(), builtin.ID, nil)
		if err != nil {
			t.Fatalf("Ensure wrong Content-Range error: %v", err)
		}
		if reqs.Load() != 2 {
			t.Fatalf("requests = %d, want 2", reqs.Load())
		}
		got, _ := os.ReadFile(m.Path)
		if !bytes.Equal(got, payload) {
			t.Fatal("restarted file mismatch")
		}
	})

	t.Run("416_complete_file", func(t *testing.T) {
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			serveRangePayload(w, r, payload)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		partPath := filepath.Join(store.Dir(), builtin.FileName+".part")
		if err := os.WriteFile(partPath, payload, 0o644); err != nil {
			t.Fatalf("write complete partial: %v", err)
		}
		m, err := store.Ensure(context.Background(), builtin.ID, nil)
		if err != nil {
			t.Fatalf("Ensure 416 complete error: %v", err)
		}
		got, _ := os.ReadFile(m.Path)
		if !bytes.Equal(got, payload) {
			t.Fatal("416 complete file mismatch")
		}
	})

	t.Run("416_incomplete_restarts", func(t *testing.T) {
		var reqs atomic.Int32
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := reqs.Add(1)
			if n == 1 {
				w.WriteHeader(http.StatusRequestedRangeNotSatisfiable)
				return
			}
			serveRangePayload(w, r, payload)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		partPath := filepath.Join(store.Dir(), builtin.FileName+".part")
		if err := os.WriteFile(partPath, payload[:10000], 0o644); err != nil {
			t.Fatalf("write partial: %v", err)
		}
		m, err := store.Ensure(context.Background(), builtin.ID, nil)
		if err != nil {
			t.Fatalf("Ensure 416 incomplete error: %v", err)
		}
		if reqs.Load() != 2 {
			t.Fatalf("requests = %d, want 2", reqs.Load())
		}
		got, _ := os.ReadFile(m.Path)
		if !bytes.Equal(got, payload) {
			t.Fatal("416 incomplete restarted file mismatch")
		}
	})

	t.Run("corrupt_resumed_recovered", func(t *testing.T) {
		var reqs atomic.Int32
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			reqs.Add(1)
			serveRangePayload(w, r, payload)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		badPrefix := append([]byte(nil), payload[:15000]...)
		badPrefix[100] ^= 0xFF
		partPath := filepath.Join(store.Dir(), builtin.FileName+".part")
		if err := os.WriteFile(partPath, badPrefix, 0o644); err != nil {
			t.Fatalf("write corrupt partial: %v", err)
		}
		m, err := store.Ensure(context.Background(), builtin.ID, nil)
		if err != nil {
			t.Fatalf("Ensure corrupt resumed recovery error: %v", err)
		}
		if reqs.Load() != 2 {
			t.Fatalf("requests = %d, want 2 (resumed attempt + fresh retry)", reqs.Load())
		}
		got, _ := os.ReadFile(m.Path)
		if !bytes.Equal(got, payload) {
			t.Fatal("recovered file mismatch")
		}
	})

	t.Run("corrupt_twice_and_corrupt_fresh", func(t *testing.T) {
		corrupt := append([]byte(nil), payload...)
		corrupt[200] ^= 0xFF
		var reqs atomic.Int32
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			reqs.Add(1)
			serveRangePayload(w, r, corrupt)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		// Corrupt resumed + corrupt fresh retry -> ErrChecksum, .part removed.
		partPath := filepath.Join(store.Dir(), builtin.FileName+".part")
		if err := os.WriteFile(partPath, corrupt[:10000], 0o644); err != nil {
			t.Fatalf("write corrupt partial: %v", err)
		}
		_, err := store.Ensure(context.Background(), builtin.ID, nil)
		if !errors.Is(err, ErrChecksum) {
			t.Fatalf("Ensure corrupt twice error = %v, want ErrChecksum", err)
		}
		if reqs.Load() != 2 {
			t.Fatalf("requests for corrupt twice = %d, want 2", reqs.Load())
		}
		if _, statErr := os.Stat(partPath); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("expected .part removed after checksum failure, err = %v", statErr)
		}

		// Fresh corrupt download fails immediately without retry and removes .part.
		reqs.Store(0)
		_, err = store.Ensure(context.Background(), builtin.ID, nil)
		if !errors.Is(err, ErrChecksum) {
			t.Fatalf("Ensure fresh corrupt error = %v, want ErrChecksum", err)
		}
		if reqs.Load() != 1 {
			t.Fatalf("requests for fresh corrupt = %d, want 1", reqs.Load())
		}
		if _, statErr := os.Stat(partPath); !errors.Is(statErr, os.ErrNotExist) {
			t.Fatalf("expected .part removed after fresh checksum failure, err = %v", statErr)
		}
	})

	t.Run("truncated_body", func(t *testing.T) {
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(payload[:12000])
			// Close connection early via hijack or just returning short body.
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		_, err := store.Ensure(context.Background(), builtin.ID, nil)
		if !errors.Is(err, ErrConnection) {
			t.Fatalf("Ensure truncated error = %v, want ErrConnection", err)
		}
		partPath := filepath.Join(store.Dir(), builtin.FileName+".part")
		if fi, statErr := os.Stat(partPath); statErr != nil || fi.Size() != 12000 {
			t.Fatalf("expected .part retained with 12000 bytes, stat=(%v, %v)", fi, statErr)
		}
	})

	t.Run("redirect_to_http_refused", func(t *testing.T) {
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			http.Redirect(w, r, "http://huggingface.co/insecure", http.StatusFound)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		_, err := store.Ensure(context.Background(), builtin.ID, nil)
		if !errors.Is(err, ErrServer) {
			t.Fatalf("redirect to http error = %v, want ErrServer", err)
		}
	})

	t.Run("foreign_redirect_refused_for_builtin", func(t *testing.T) {
		var sawEvil atomic.Bool
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Host == "evil.example.com" {
				sawEvil.Store(true)
			}
			http.Redirect(w, r, "https://evil.example.com/model.gguf", http.StatusFound)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		_, err := store.Ensure(context.Background(), builtin.ID, nil)
		if !errors.Is(err, ErrServer) {
			t.Fatalf("foreign redirect error = %v, want ErrServer", err)
		}
		if sawEvil.Load() {
			t.Fatal("client contacted disallowed foreign host")
		}
	})

	t.Run("too_many_redirects_and_http_500", func(t *testing.T) {
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if strings.HasPrefix(r.URL.Path, "/loop/") {
				n, _ := strconv.Atoi(strings.TrimPrefix(r.URL.Path, "/loop/"))
				http.Redirect(w, r, fmt.Sprintf("https://huggingface.co/loop/%d", n+1), http.StatusFound)
				return
			}
			w.WriteHeader(http.StatusInternalServerError)
		}))
		loopModel := builtin
		loopModel.URL = "https://huggingface.co/loop/0"
		errModel := builtin
		errModel.ID = "err-500"
		errModel.URL = "https://huggingface.co/fail"
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{
			loopModel.ID: loopModel,
			errModel.ID:  errModel,
		})

		if _, err := store.Ensure(context.Background(), loopModel.ID, nil); !errors.Is(err, ErrServer) {
			t.Fatalf("too many redirects error = %v, want ErrServer", err)
		}
		_, err := store.Ensure(context.Background(), errModel.ID, nil)
		var de *DownloadError
		if !errors.Is(err, ErrServer) || !errors.As(err, &de) || de.StatusCode != http.StatusInternalServerError {
			t.Fatalf("HTTP 500 error = %v, want ErrServer with StatusCode=500", err)
		}
	})

	t.Run("cancel_keeps_part_then_resumes", func(t *testing.T) {
		var reqs atomic.Int32
		firstSent := make(chan struct{})
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			n := reqs.Add(1)
			if n == 1 {
				w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
				w.WriteHeader(http.StatusOK)
				_, _ = w.Write(payload[:16384])
				if fl, ok := w.(http.Flusher); ok {
					fl.Flush()
				}
				close(firstSent)
				<-r.Context().Done()
				return
			}
			serveRangePayload(w, r, payload)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		ctx, cancel := context.WithCancel(context.Background())
		go func() {
			<-firstSent
			time.Sleep(25 * time.Millisecond)
			cancel()
		}()

		_, err := store.Ensure(ctx, builtin.ID, nil)
		if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.Canceled) {
			t.Fatalf("cancelled Ensure error = %v, want ErrCancelled + context.Canceled", err)
		}
		partPath := filepath.Join(store.Dir(), builtin.FileName+".part")
		fi, statErr := os.Stat(partPath)
		if statErr != nil || fi.Size() == 0 {
			t.Fatalf("expected non-empty .part preserved on cancel, stat=(%v, %v)", fi, statErr)
		}

		// Now resume and complete.
		m, err := store.Ensure(context.Background(), builtin.ID, nil)
		if err != nil {
			t.Fatalf("resume after cancel error: %v", err)
		}
		if reqs.Load() != 2 {
			t.Fatalf("requests = %d, want 2", reqs.Load())
		}
		got, _ := os.ReadFile(m.Path)
		if !bytes.Equal(got, payload) {
			t.Fatal("resumed-after-cancel content mismatch")
		}
	})

	t.Run("mirror_allows_safe_host_and_keeps_pin", func(t *testing.T) {
		var sawHost string
		serveBad := atomic.Bool{}
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			sawHost = r.Host
			if serveBad.Load() {
				bad := append([]byte(nil), payload...)
				bad[10] ^= 0xFF
				serveRangePayload(w, r, bad)
				return
			}
			serveRangePayload(w, r, payload)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		if err := store.SetMirror(builtin.ID, "https://mirror.example.com/mirror.gguf"); err != nil {
			t.Fatalf("SetMirror error: %v", err)
		}
		// Wrong bytes from mirror must still fail built-in's pinned SHA-256.
		serveBad.Store(true)
		if _, err := store.Ensure(context.Background(), builtin.ID, nil); !errors.Is(err, ErrChecksum) {
			t.Fatalf("corrupt mirror error = %v, want ErrChecksum", err)
		}
		if sawHost != "mirror.example.com" {
			t.Fatalf("sawHost = %q, want mirror.example.com", sawHost)
		}

		// Valid bytes from mirror succeed.
		serveBad.Store(false)
		m, err := store.Ensure(context.Background(), builtin.ID, nil)
		if err != nil {
			t.Fatalf("valid mirror Ensure error: %v", err)
		}
		if m.SHA256 != digest || m.Size != int64(len(payload)) {
			t.Fatalf("mirror model metadata mismatch: %+v", m)
		}
	})

	t.Run("custom_url_and_local_path", func(t *testing.T) {
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			serveRangePayload(w, r, payload)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		// Validation errors.
		if err := store.Register(CustomModel{ID: "1bad", URL: "https://custom.example.com/m.gguf", SHA256: digest}); !errors.Is(err, ErrInvalidArg) {
			t.Fatalf("invalid id error = %v, want ErrInvalidArg", err)
		}
		if err := store.Register(CustomModel{ID: builtin.ID, URL: "https://custom.example.com/m.gguf", SHA256: digest}); !errors.Is(err, ErrInvalidArg) {
			t.Fatalf("colliding id error = %v, want ErrInvalidArg", err)
		}
		if err := store.Register(CustomModel{ID: "both", Path: "/a", URL: "https://custom.example.com/m.gguf", SHA256: digest}); !errors.Is(err, ErrInvalidArg) {
			t.Fatalf("both path and url error = %v, want ErrInvalidArg", err)
		}
		if err := store.Register(CustomModel{ID: "nohash", URL: "https://custom.example.com/m.gguf"}); !errors.Is(err, ErrInvalidArg) {
			t.Fatalf("missing sha256 error = %v, want ErrInvalidArg", err)
		}

		// Custom URL without explicit Size (learns size from HTTP Content-Length).
		if err := store.Register(CustomModel{
			ID:     "my-url-model",
			URL:    "https://custom.example.com/model.gguf",
			SHA256: strings.ToUpper(digest),
		}); err != nil {
			t.Fatalf("Register(custom URL) error: %v", err)
		}
		// Duplicate custom ID rejected.
		if err := store.Register(CustomModel{
			ID:     "my-url-model",
			URL:    "https://custom.example.com/model.gguf",
			SHA256: digest,
		}); !errors.Is(err, ErrInvalidArg) {
			t.Fatalf("duplicate Register error = %v, want ErrInvalidArg", err)
		}

		m, err := store.Ensure(context.Background(), "my-url-model", nil)
		if err != nil {
			t.Fatalf("Ensure(custom URL) error: %v", err)
		}
		if m.Strict != false || m.Hints != true || m.Size != int64(len(payload)) {
			t.Fatalf("custom URL defaults wrong: %+v", m)
		}

		// Custom local path model (caller-owned).
		localPath := filepath.Join(t.TempDir(), "local.gguf")
		if err := os.WriteFile(localPath, payload, 0o644); err != nil {
			t.Fatalf("write local gguf: %v", err)
		}
		noHints := false
		if err := store.Register(CustomModel{
			ID:     "my-local",
			Path:   localPath,
			SHA256: digest,
			Strict: true,
			Hints:  &noHints,
		}); err != nil {
			t.Fatalf("Register(local) error: %v", err)
		}
		lm, err := store.Ensure(context.Background(), "my-local", nil)
		if err != nil {
			t.Fatalf("Ensure(local) error: %v", err)
		}
		if lm.Path != localPath || lm.Strict != true || lm.Hints != false {
			t.Fatalf("local StoredModel mismatch: %+v", lm)
		}
		// Delete refuses caller-owned local file and leaves it intact.
		if err := store.Delete("my-local"); !errors.Is(err, ErrInvalidArg) {
			t.Fatalf("Delete(local) error = %v, want ErrInvalidArg", err)
		}
		if _, err := os.Stat(localPath); err != nil {
			t.Fatalf("local file was unexpectedly deleted: %v", err)
		}
		if err := store.SetMirror("my-local", "https://mirror.example.com/m.gguf"); !errors.Is(err, ErrInvalidArg) {
			t.Fatalf("SetMirror(local) error = %v, want ErrInvalidArg", err)
		}
	})

	t.Run("parallel_ensure_single_writer", func(t *testing.T) {
		var inFlight atomic.Int32
		var maxInFlight atomic.Int32
		var totalReqs atomic.Int32

		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			cur := inFlight.Add(1)
			defer inFlight.Add(-1)
			for {
				prev := maxInFlight.Load()
				if cur <= prev || maxInFlight.CompareAndSwap(prev, cur) {
					break
				}
			}
			totalReqs.Add(1)
			w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
			w.WriteHeader(http.StatusOK)
			// Drip payload slowly enough that all goroutines contend on the same model.
			chunk := 8192
			for off := 0; off < len(payload); off += chunk {
				end := off + chunk
				if end > len(payload) {
					end = len(payload)
				}
				_, _ = w.Write(payload[off:end])
				if fl, ok := w.(http.Flusher); ok {
					fl.Flush()
				}
				time.Sleep(5 * time.Millisecond)
			}
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})

		const n = 8
		var wg sync.WaitGroup
		results := make([]*StoredModel, n)
		errs := make([]error, n)
		for i := 0; i < n; i++ {
			i := i
			wg.Add(1)
			go func() {
				defer wg.Done()
				results[i], errs[i] = store.Ensure(context.Background(), builtin.ID, nil)
			}()
		}
		wg.Wait()

		for i := 0; i < n; i++ {
			if errs[i] != nil {
				t.Fatalf("parallel Ensure[%d] error: %v", i, errs[i])
			}
			if results[i] == nil || results[i].SHA256 != digest {
				t.Fatalf("parallel Ensure[%d] bad result: %+v", i, results[i])
			}
		}
		if maxInFlight.Load() != 1 {
			t.Fatalf("maxInFlight = %d, want 1 (parallel calls wrote simultaneously)", maxInFlight.Load())
		}
		if totalReqs.Load() != 1 {
			t.Fatalf("totalReqs = %d, want 1", totalReqs.Load())
		}
	})

	t.Run("not_enough_space_and_stall_timeout", func(t *testing.T) {
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
			w.WriteHeader(http.StatusOK)
			_, _ = w.Write(payload[:1024])
			if fl, ok := w.(http.Flusher); ok {
				fl.Flush()
			}
			// Stall until client disconnects.
			<-r.Context().Done()
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})
		store.usableSpaceFn = func(string) (int64, error) { return 1024, nil }

		if _, err := store.Ensure(context.Background(), builtin.ID, nil); !errors.Is(err, ErrSpace) {
			t.Fatalf("low space error = %v, want ErrSpace", err)
		}

		// Restore space and test stall timeout.
		store.usableSpaceFn = func(string) (int64, error) { return 1 << 34, nil }
		store.stallTimeout = 120 * time.Millisecond
		t0 := time.Now()
		_, err := store.Ensure(context.Background(), builtin.ID, nil)
		elapsed := time.Since(t0)
		if !errors.Is(err, ErrConnection) {
			t.Fatalf("stall timeout error = %v, want ErrConnection", err)
		}
		if elapsed > 2*time.Second {
			t.Fatalf("stall timeout took %v, expected ~120ms", elapsed)
		}
	})

	t.Run("verify_removes_corrupt_managed_file", func(t *testing.T) {
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			serveRangePayload(w, r, payload)
		}))
		store := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})
		m, err := store.Ensure(context.Background(), builtin.ID, nil)
		if err != nil {
			t.Fatalf("Ensure error: %v", err)
		}
		// Corrupt installed file on disk (change content and mtime).
		corrupt := append([]byte(nil), payload...)
		corrupt[50] ^= 0xFF
		if err := os.WriteFile(m.Path, corrupt, 0o644); err != nil {
			t.Fatalf("overwrite file: %v", err)
		}
		future := time.Now().Add(2 * time.Second)
		_ = os.Chtimes(m.Path, future, future)

		if _, err := store.Verify(builtin.ID); !errors.Is(err, ErrChecksum) {
			t.Fatalf("Verify(corrupt) error = %v, want ErrChecksum", err)
		}
		if _, err := os.Stat(m.Path); !errors.Is(err, os.ErrNotExist) {
			t.Fatalf("expected Verify to delete corrupt managed file, stat err = %v", err)
		}
	})

	t.Run("parallel_two_stores_same_dir", func(t *testing.T) {
		var inFlight atomic.Int32
		var maxInFlight atomic.Int32
		var totalReqs atomic.Int32

		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			cur := inFlight.Add(1)
			defer inFlight.Add(-1)
			for {
				prev := maxInFlight.Load()
				if cur <= prev || maxInFlight.CompareAndSwap(prev, cur) {
					break
				}
			}
			totalReqs.Add(1)
			w.Header().Set("Content-Length", strconv.Itoa(len(payload)))
			w.WriteHeader(http.StatusOK)
			chunk := 8192
			for off := 0; off < len(payload); off += chunk {
				end := off + chunk
				if end > len(payload) {
					end = len(payload)
				}
				_, _ = w.Write(payload[off:end])
				if fl, ok := w.(http.Flusher); ok {
					fl.Flush()
				}
				time.Sleep(5 * time.Millisecond)
			}
		}))

		sharedDir := t.TempDir()
		uncleanedDir := filepath.Join(sharedDir, ".", "sub", "..")
		mkStore := func(dir string) *ModelStore {
			s := NewModelStore(dir)
			s.client = fx.client
			s.usableSpaceFn = func(string) (int64, error) { return 1 << 34, nil }
			s.lookupBuiltin = func(id string) (ModelInfo, error) {
				if id == builtin.ID {
					return builtin, nil
				}
				return ModelInfo{}, &Error{Status: StatusInvalidArg, Op: "find_model", Detail: "unknown model id"}
			}
			return s
		}
		store1 := mkStore(sharedDir)
		store2 := mkStore(uncleanedDir)

		const n = 8
		var wg sync.WaitGroup
		results := make([]*StoredModel, n)
		errs := make([]error, n)
		for i := 0; i < n; i++ {
			i := i
			st := store1
			if i%2 == 1 {
				st = store2
			}
			wg.Add(1)
			go func() {
				defer wg.Done()
				results[i], errs[i] = st.Ensure(context.Background(), builtin.ID, nil)
			}()
		}
		wg.Wait()

		for i := 0; i < n; i++ {
			if errs[i] != nil {
				t.Fatalf("two-store Ensure[%d] error: %v", i, errs[i])
			}
			if results[i] == nil || results[i].SHA256 != digest {
				t.Fatalf("two-store Ensure[%d] bad result: %+v", i, results[i])
			}
		}
		if maxInFlight.Load() != 1 {
			t.Fatalf("maxInFlight across two stores = %d, want 1", maxInFlight.Load())
		}
		if totalReqs.Load() != 1 {
			t.Fatalf("totalReqs across two stores = %d, want 1", totalReqs.Load())
		}
		got, err := os.ReadFile(filepath.Join(sharedDir, builtin.FileName))
		if err != nil || !bytes.Equal(got, payload) {
			t.Fatalf("final file invalid after two-store parallel Ensure (err=%v)", err)
		}
	})

	t.Run("disk_error_not_err_connection", func(t *testing.T) {
		if os.Geteuid() == 0 {
			t.Skip("skipping permission-denied disk error test when running as root")
		}
		fx := newTestTLSFixture(t, http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			serveRangePayload(w, r, payload)
		}))

		// 1. Read-only folder cannot create .part -> plain file error, NOT ErrConnection or ErrSpace.
		roDir := t.TempDir()
		if err := os.Chmod(roDir, 0o555); err != nil {
			t.Fatalf("chmod read-only dir: %v", err)
		}
		t.Cleanup(func() { _ = os.Chmod(roDir, 0o755) })

		storeRO := NewModelStore(roDir)
		storeRO.client = fx.client
		storeRO.usableSpaceFn = func(string) (int64, error) { return 1 << 34, nil }
		storeRO.lookupBuiltin = func(id string) (ModelInfo, error) {
			if id == builtin.ID {
				return builtin, nil
			}
			return ModelInfo{}, &Error{Status: StatusInvalidArg, Op: "find_model", Detail: "unknown model id"}
		}

		_, err := storeRO.Ensure(context.Background(), builtin.ID, nil)
		if err == nil {
			t.Fatal("expected error writing to read-only directory")
		}
		if errors.Is(err, ErrConnection) || errors.Is(err, ErrSpace) {
			t.Fatalf("read-only dir error = %v, must not be ErrConnection or ErrSpace", err)
		}
		if !errors.Is(err, os.ErrPermission) {
			t.Fatalf("read-only dir error = %v, want os.ErrPermission", err)
		}

		// 2. Unreadable .part file fails during resume hash -> plain file error, NOT ErrConnection.
		storeUnreadable := newSyntheticStore(t, fx.client, map[string]ModelInfo{builtin.ID: builtin})
		partPath := filepath.Join(storeUnreadable.Dir(), builtin.FileName+".part")
		if err := os.WriteFile(partPath, payload[:4096], 0o644); err != nil {
			t.Fatalf("write partial: %v", err)
		}
		if err := os.Chmod(partPath, 0o000); err != nil {
			t.Fatalf("chmod 0000 partial: %v", err)
		}
		t.Cleanup(func() { _ = os.Chmod(partPath, 0o644) })

		_, err = storeUnreadable.Ensure(context.Background(), builtin.ID, nil)
		if err == nil {
			t.Fatal("expected error reading unreadable .part file")
		}
		if errors.Is(err, ErrConnection) || errors.Is(err, ErrSpace) {
			t.Fatalf("unreadable .part error = %v, must not be ErrConnection or ErrSpace", err)
		}
		if !errors.Is(err, os.ErrPermission) {
			t.Fatalf("unreadable .part error = %v, want os.ErrPermission", err)
		}
	})
}

func waitForGoroutines(t *testing.T, maxAllowed int) {
	t.Helper()
	deadline := time.Now().Add(2 * time.Second)
	for {
		runtime.GC()
		n := runtime.NumGoroutine()
		if n <= maxAllowed {
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("goroutine leak detected: %d goroutines running (baseline allowed <= %d)", n, maxAllowed)
		}
		time.Sleep(15 * time.Millisecond)
	}
}
