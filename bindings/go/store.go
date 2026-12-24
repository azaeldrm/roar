package roar

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"
)

const (
	storeConnectTimeout  = 15 * time.Second
	storeStallTimeout    = 45 * time.Second
	storeMaxRedirects    = 6
	storeMinFreeMargin   = int64(8_000_000)
	storeDownloadAgent   = "roar-model-download/1"
	storeReadBufferBytes = 128 * 1024
)

var (
	modelIDRe      = regexp.MustCompile(`^[A-Za-z][A-Za-z0-9._-]{0,63}$`)
	modelSHA256Re  = regexp.MustCompile(`^[0-9a-fA-F]{64}$`)
	contentRangeRe = regexp.MustCompile(`^bytes ([0-9]+)-([0-9]+)/([0-9]+)$`)
)

// ProgressFunc receives download progress updates in bytes.
// total is 0 until the server reports a size (for custom URL models without a pinned Size).
type ProgressFunc func(done, total int64)

// StoredModel represents a verified local model ready to open with OpenModel or Open.
type StoredModel struct {
	ID     string
	Name   string
	Path   string
	Size   int64
	SHA256 string
	// Strict reports whether this model requires stricter speech detection
	// (a continuous voiced stretch to avoid hallucinated words on silence).
	Strict bool
	// Hints reports whether this model accepts prompt or phrase-boost hints.
	Hints bool
}

// CustomModel describes a user-registered GGUF model in ModelStore.
//
// Supply exactly one of Path (caller-owned local GGUF file) or URL (HTTPS download
// URL on the default port without credentials, which also requires SHA256).
type CustomModel struct {
	// ID must match ^[A-Za-z][A-Za-z0-9._-]{0,63}$ and not collide with a built-in model ID.
	ID string
	// Name is an optional display name (defaults to ID).
	Name string
	// Path is a caller-owned local GGUF file path (mutually exclusive with URL).
	Path string
	// URL is an HTTPS download URL on the default port without credentials (mutually exclusive with Path).
	URL string
	// SHA256 is a 64-character hex SHA-256 digest; required with URL, optional with Path.
	SHA256 string
	// Size is an optional expected file size in bytes for URL models (0 learns from HTTP headers).
	Size int64
	// Strict enables stricter speech detection requiring a continuous voiced stretch
	// to avoid hallucinated words on silence. Defaults to false.
	Strict bool
	// Hints controls whether prompt or phrase-boost hints are forwarded to the engine.
	// Nil defaults to true.
	Hints *bool
}

// RecommendedModel returns the recommended built-in model ID for the device's
// hardware capabilities ("whisper" when an NPU or a desktop GPU is available, otherwise "nano").
// On a phone, pass gpu as false: Roar's Android SDKs recommend "whisper" only
// with an NPU, because it takes seconds on a phone's GPU.
func RecommendedModel(npu, gpu bool) string {
	if npu || gpu {
		return "whisper"
	}
	return "nano"
}

type modelSpec struct {
	id        string
	name      string
	fileName  string
	size      int64
	sha256    string
	url       string
	strict    bool
	hints     bool
	isCustom  bool
	localPath string
}

func (m modelSpec) partName() string {
	return m.fileName + ".part"
}

type verifiedStamp struct {
	path        string
	size        int64
	modTimeNano int64
}

var (
	storeFileLocksMu sync.Mutex
	storeFileLocks   = make(map[string]chan struct{})
)

func processFileLock(key string) chan struct{} {
	storeFileLocksMu.Lock()
	defer storeFileLocksMu.Unlock()
	ch, ok := storeFileLocks[key]
	if !ok {
		ch = make(chan struct{}, 1)
		storeFileLocks[key] = ch
	}
	return ch
}

func canonicalLockPath(p string) string {
	if abs, err := filepath.Abs(p); err == nil {
		return filepath.Clean(abs)
	}
	return filepath.Clean(p)
}

// ModelStore manages downloading, resuming, verifying, and deleting Roar models
// in a caller-chosen directory using only the Go standard library.
type ModelStore struct {
	dir string

	mu       sync.Mutex
	mirrors  map[string]string
	customs  map[string]modelSpec
	verified map[string]verifiedStamp

	// Injectable test hooks (production defaults are never relaxed).
	client        *http.Client
	stallTimeout  time.Duration
	usableSpaceFn func(dir string) (int64, error)
	lookupBuiltin func(id string) (ModelInfo, error)
}

func defaultStoreHTTPClient() *http.Client {
	dialer := &net.Dialer{
		Timeout:   storeConnectTimeout,
		KeepAlive: 30 * time.Second,
	}
	transport := &http.Transport{
		Proxy:                 http.ProxyFromEnvironment,
		DialContext:           dialer.DialContext,
		TLSHandshakeTimeout:   storeConnectTimeout,
		ResponseHeaderTimeout: storeStallTimeout,
		ExpectContinueTimeout: 1 * time.Second,
		DisableCompression:    true,
	}
	return &http.Client{
		Transport: transport,
		CheckRedirect: func(*http.Request, []*http.Request) error {
			return http.ErrUseLastResponse
		},
	}
}

// NewModelStore creates a ModelStore storing downloaded models in dir.
func NewModelStore(dir string) *ModelStore {
	return &ModelStore{
		dir:           dir,
		mirrors:       make(map[string]string),
		customs:       make(map[string]modelSpec),
		verified:      make(map[string]verifiedStamp),
		client:        defaultStoreHTTPClient(),
		stallTimeout:  storeStallTimeout,
		usableSpaceFn: defaultUsableSpace,
		lookupBuiltin: FindModel,
	}
}

// Dir returns the directory where downloaded models are stored.
func (s *ModelStore) Dir() string {
	if s == nil {
		return ""
	}
	return s.dir
}

func isSafeHTTPSURL(u *url.URL) bool {
	if u == nil {
		return false
	}
	if !strings.EqualFold(u.Scheme, "https") {
		return false
	}
	if u.Hostname() == "" || u.User != nil {
		return false
	}
	port := u.Port()
	return port == "" || port == "443"
}

func isAllowedBuiltinURL(u *url.URL) bool {
	if !isSafeHTTPSURL(u) {
		return false
	}
	host := strings.ToLower(u.Hostname())
	return host == "huggingface.co" ||
		host == "cas-bridge.xethub.hf.co" ||
		(strings.HasSuffix(host, ".cdn.hf.co") && len(host) > len(".cdn.hf.co"))
}

func parseSafeHTTPSURL(op, raw string) (*url.URL, error) {
	if err := validateNoNUL(op, "url", raw); err != nil {
		return nil, err
	}
	u, err := url.Parse(raw)
	if err != nil || !isSafeHTTPSURL(u) {
		return nil, &Error{
			Status: StatusInvalidArg,
			Op:     op,
			Detail: "URL must use HTTPS on the default port without credentials",
		}
	}
	return u, nil
}

type parsedContentRange struct {
	start int64
	end   int64
	total int64
}

func parseContentRange(header string) (parsedContentRange, bool) {
	m := contentRangeRe.FindStringSubmatch(strings.TrimSpace(header))
	if m == nil {
		return parsedContentRange{}, false
	}
	start, err1 := strconv.ParseInt(m[1], 10, 64)
	end, err2 := strconv.ParseInt(m[2], 10, 64)
	total, err3 := strconv.ParseInt(m[3], 10, 64)
	if err1 != nil || err2 != nil || err3 != nil {
		return parsedContentRange{}, false
	}
	if start < 0 || end < start || total != end+1 {
		return parsedContentRange{}, false
	}
	return parsedContentRange{start: start, end: end, total: total}, true
}

func (s *ModelStore) lockForSpec(spec modelSpec) chan struct{} {
	if spec.localPath != "" {
		return processFileLock(canonicalLockPath(spec.localPath))
	}
	return processFileLock(canonicalLockPath(filepath.Join(s.dir, spec.fileName)))
}

func lockModelContext(ctx context.Context, sem chan struct{}) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	select {
	case sem <- struct{}{}:
		if err := ctx.Err(); err != nil {
			<-sem
			return err
		}
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (s *ModelStore) resolveSpec(id string) (modelSpec, string, error) {
	if id == "" {
		return modelSpec{}, "", &Error{Status: StatusInvalidArg, Op: "model_store", Detail: "model id is required"}
	}
	if err := validateNoNUL("model_store", "id", id); err != nil {
		return modelSpec{}, "", err
	}

	s.mu.Lock()
	custom, isCustom := s.customs[id]
	mirror := s.mirrors[id]
	s.mu.Unlock()

	if isCustom {
		return custom, mirror, nil
	}

	info, err := s.lookupBuiltin(id)
	if err != nil {
		return modelSpec{}, "", err
	}
	spec := modelSpec{
		id:       info.ID,
		name:     info.Name,
		fileName: info.FileName,
		size:     int64(info.Size),
		sha256:   strings.ToLower(info.SHA256),
		url:      info.URL,
		strict:   info.Strict,
		hints:    info.Hints,
		isCustom: false,
	}
	return spec, mirror, nil
}

// Register adds a custom GGUF model (either local Path or HTTPS URL + SHA256)
// to this ModelStore.
func (s *ModelStore) Register(model CustomModel) error {
	if s == nil {
		return ErrClosed
	}
	if !modelIDRe.MatchString(model.ID) {
		return &Error{Status: StatusInvalidArg, Op: "register", Detail: "invalid model id"}
	}
	if err := validateNoNUL("register", "name", model.Name); err != nil {
		return err
	}
	if _, err := s.lookupBuiltin(model.ID); err == nil {
		return &Error{Status: StatusInvalidArg, Op: "register", Detail: "model id conflicts with built-in catalog model"}
	}

	hasPath := model.Path != ""
	hasURL := model.URL != ""
	if hasPath == hasURL {
		return &Error{Status: StatusInvalidArg, Op: "register", Detail: "custom model must set exactly one of Path or URL"}
	}
	if model.Size < 0 {
		return &Error{Status: StatusInvalidArg, Op: "register", Detail: "model size must not be negative"}
	}

	name := strings.TrimSpace(model.Name)
	if name == "" {
		name = model.ID
	}
	hints := true
	if model.Hints != nil {
		hints = *model.Hints
	}

	var spec modelSpec
	if hasPath {
		if strings.TrimSpace(model.Path) == "" {
			return &Error{Status: StatusInvalidArg, Op: "register", Detail: "model path must not be blank"}
		}
		if err := validateNoNUL("register", "path", model.Path); err != nil {
			return err
		}
		var hash string
		if model.SHA256 != "" {
			if !modelSHA256Re.MatchString(model.SHA256) {
				return &Error{Status: StatusInvalidArg, Op: "register", Detail: "sha256 must be 64 hexadecimal characters"}
			}
			hash = strings.ToLower(model.SHA256)
		}
		spec = modelSpec{
			id:        model.ID,
			name:      name,
			size:      model.Size,
			sha256:    hash,
			strict:    model.Strict,
			hints:     hints,
			isCustom:  true,
			localPath: model.Path,
		}
	} else {
		if _, err := parseSafeHTTPSURL("register", model.URL); err != nil {
			return err
		}
		if !modelSHA256Re.MatchString(model.SHA256) {
			return &Error{Status: StatusInvalidArg, Op: "register", Detail: "URL model requires 64-character hex sha256"}
		}
		hash := strings.ToLower(model.SHA256)
		spec = modelSpec{
			id:       model.ID,
			name:     name,
			fileName: fmt.Sprintf("custom-%s-%s.gguf", model.ID, hash[:16]),
			size:     model.Size,
			sha256:   hash,
			url:      model.URL,
			strict:   model.Strict,
			hints:    hints,
			isCustom: true,
		}
	}

	s.mu.Lock()
	defer s.mu.Unlock()
	if _, exists := s.customs[model.ID]; exists {
		return &Error{Status: StatusInvalidArg, Op: "register", Detail: "model id already registered"}
	}
	s.customs[model.ID] = spec
	return nil
}

// SetMirror sets or clears (empty mirrorURL) an HTTPS mirror URL for a built-in
// or custom URL model. A mirror never changes a built-in model's pinned size or SHA-256.
func (s *ModelStore) SetMirror(id, mirrorURL string) error {
	if s == nil {
		return ErrClosed
	}
	spec, _, err := s.resolveSpec(id)
	if err != nil {
		return err
	}
	if spec.localPath != "" {
		return &Error{Status: StatusInvalidArg, Op: "set_mirror", Detail: "local path model cannot use a mirror"}
	}
	if mirrorURL != "" {
		if _, err := parseSafeHTTPSURL("set_mirror", mirrorURL); err != nil {
			return err
		}
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if mirrorURL == "" {
		delete(s.mirrors, id)
	} else {
		s.mirrors[id] = mirrorURL
	}
	return nil
}

// Delete removes the installed model file and any partial download for id.
// Deleting a caller-owned custom local-path model is refused with ErrInvalidArg.
func (s *ModelStore) Delete(id string) error {
	if s == nil {
		return ErrClosed
	}
	spec, _, err := s.resolveSpec(id)
	if err != nil {
		return err
	}
	if spec.localPath != "" {
		return &Error{Status: StatusInvalidArg, Op: "delete", Detail: "cannot delete caller-owned local path model"}
	}
	if s.dir == "" {
		s.clearVerified(id)
		return nil
	}
	sem := s.lockForSpec(spec)
	sem <- struct{}{}
	defer func() { <-sem }()

	s.clearVerified(id)
	for _, p := range []string{
		filepath.Join(s.dir, spec.fileName),
		filepath.Join(s.dir, spec.partName()),
	} {
		if err := os.Remove(p); err != nil && !errors.Is(err, os.ErrNotExist) {
			return err
		}
	}
	return nil
}

func (s *ModelStore) isCachedVerified(id, path string, fi os.FileInfo) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	st, ok := s.verified[id]
	return ok && st.path == path && st.size == fi.Size() && st.modTimeNano == fi.ModTime().UnixNano()
}

func (s *ModelStore) markVerified(id, path string, fi os.FileInfo) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.verified[id] = verifiedStamp{
		path:        path,
		size:        fi.Size(),
		modTimeNano: fi.ModTime().UnixNano(),
	}
}

func (s *ModelStore) clearVerified(id string) {
	s.mu.Lock()
	defer s.mu.Unlock()
	delete(s.verified, id)
}

func validateGGUFHeader(path string) (os.FileInfo, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		return nil, &Error{Status: StatusLoad, Op: "verify", Detail: "model path is not a regular file"}
	}
	if fi.Size() <= 24 {
		return nil, &Error{Status: StatusLoad, Op: "verify", Detail: "model file is too small to be a GGUF"}
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	var magic [4]byte
	if _, err := io.ReadFull(f, magic[:]); err != nil {
		return nil, err
	}
	if string(magic[:]) != "GGUF" {
		return nil, &Error{Status: StatusLoad, Op: "verify", Detail: "model file is not a valid GGUF"}
	}
	return fi, nil
}

func hashFileContext(ctx context.Context, path string) (string, int64, error) {
	f, err := os.Open(path)
	if err != nil {
		return "", 0, err
	}
	defer f.Close()

	h := sha256.New()
	buf := make([]byte, storeReadBufferBytes)
	var total int64
	for {
		if ctx != nil {
			if cerr := ctx.Err(); cerr != nil {
				return "", total, cerr
			}
		}
		n, rerr := f.Read(buf)
		if n > 0 {
			h.Write(buf[:n])
			total += int64(n)
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return "", total, rerr
		}
	}
	return hex.EncodeToString(h.Sum(nil)), total, nil
}

// Verify checks that model id is present on disk and matches its expected size
// and SHA-256 (when configured). For store-managed models, a corrupt file on
// disk is removed and ErrChecksum is returned. Caller-owned local-path files are
// never deleted.
func (s *ModelStore) Verify(id string) (*StoredModel, error) {
	if s == nil {
		return nil, ErrClosed
	}
	spec, _, err := s.resolveSpec(id)
	if err != nil {
		return nil, err
	}
	if spec.localPath == "" && s.dir == "" {
		return nil, &Error{Status: StatusInvalidArg, Op: "verify", Detail: "store directory is required"}
	}
	sem := s.lockForSpec(spec)
	sem <- struct{}{}
	defer func() { <-sem }()

	return s.verifyLocked(context.Background(), spec, true)
}

func (s *ModelStore) verifyLocked(ctx context.Context, spec modelSpec, removeCorrupt bool) (*StoredModel, error) {
	if spec.localPath != "" {
		fi, err := validateGGUFHeader(spec.localPath)
		if err != nil {
			return nil, err
		}
		if spec.size > 0 && fi.Size() != spec.size {
			return nil, &DownloadError{
				ModelID: spec.id,
				Op:      "verify",
				Kind:    ErrChecksum,
				Detail:  fmt.Sprintf("size mismatch: got %d, want %d", fi.Size(), spec.size),
			}
		}
		if spec.sha256 != "" && !s.isCachedVerified(spec.id, spec.localPath, fi) {
			sum, _, err := hashFileContext(ctx, spec.localPath)
			if err != nil {
				if ctx != nil && ctx.Err() != nil {
					return nil, &DownloadError{ModelID: spec.id, Op: "verify", Kind: ErrCancelled, Cause: ctx.Err()}
				}
				return nil, err
			}
			if sum != spec.sha256 {
				return nil, &DownloadError{
					ModelID: spec.id,
					Op:      "verify",
					Kind:    ErrChecksum,
					Detail:  "SHA-256 mismatch",
				}
			}
			s.markVerified(spec.id, spec.localPath, fi)
		}
		return &StoredModel{
			ID:     spec.id,
			Name:   spec.name,
			Path:   spec.localPath,
			Size:   fi.Size(),
			SHA256: spec.sha256,
			Strict: spec.strict,
			Hints:  spec.hints,
		}, nil
	}

	if s.dir == "" {
		return nil, &Error{Status: StatusInvalidArg, Op: "verify", Detail: "store directory is required"}
	}
	finalPath := filepath.Join(s.dir, spec.fileName)
	fi, err := os.Stat(finalPath)
	if err != nil {
		return nil, err
	}
	if !fi.Mode().IsRegular() {
		return nil, &DownloadError{ModelID: spec.id, Op: "verify", Kind: ErrChecksum, Detail: "installed model is not a regular file"}
	}
	sizeBad := (spec.size > 0 && fi.Size() != spec.size) || fi.Size() <= 0
	if sizeBad {
		s.clearVerified(spec.id)
		if removeCorrupt {
			_ = os.Remove(finalPath)
		}
		return nil, &DownloadError{
			ModelID: spec.id,
			Op:      "verify",
			Kind:    ErrChecksum,
			Detail:  fmt.Sprintf("size mismatch: got %d, want %d", fi.Size(), spec.size),
		}
	}
	if !s.isCachedVerified(spec.id, finalPath, fi) {
		sum, _, err := hashFileContext(ctx, finalPath)
		if err != nil {
			if ctx != nil && ctx.Err() != nil {
				return nil, &DownloadError{ModelID: spec.id, Op: "verify", Kind: ErrCancelled, Cause: ctx.Err()}
			}
			return nil, err
		}
		if sum != spec.sha256 {
			s.clearVerified(spec.id)
			if removeCorrupt {
				_ = os.Remove(finalPath)
			}
			return nil, &DownloadError{
				ModelID: spec.id,
				Op:      "verify",
				Kind:    ErrChecksum,
				Detail:  "SHA-256 mismatch",
			}
		}
		s.markVerified(spec.id, finalPath, fi)
	}
	return &StoredModel{
		ID:     spec.id,
		Name:   spec.name,
		Path:   finalPath,
		Size:   fi.Size(),
		SHA256: spec.sha256,
		Strict: spec.strict,
		Hints:  spec.hints,
	}, nil
}

// Ensure guarantees model id is present and verified in the store, downloading
// or resuming into <fileName>.part over HTTPS if needed.
//
// Concurrent calls for the same model ID in one store serialize safely and never
// write to the same .part file simultaneously. Cancelling ctx leaves any .part
// file on disk so a later Ensure call can resume.
func (s *ModelStore) Ensure(ctx context.Context, id string, progress ProgressFunc) (*StoredModel, error) {
	if s == nil {
		return nil, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, &DownloadError{ModelID: id, Op: "ensure", Kind: ErrCancelled, Cause: err}
	}

	spec, mirror, err := s.resolveSpec(id)
	if err != nil {
		return nil, err
	}
	if spec.localPath == "" && s.dir == "" {
		return nil, &Error{Status: StatusInvalidArg, Op: "ensure", Detail: "store directory is required"}
	}

	sem := s.lockForSpec(spec)
	if err := lockModelContext(ctx, sem); err != nil {
		return nil, &DownloadError{ModelID: id, Op: "ensure", Kind: ErrCancelled, Cause: err}
	}
	defer func() { <-sem }()

	// Re-read mirror under lock in case SetMirror ran while waiting.
	s.mu.Lock()
	mirror = s.mirrors[id]
	s.mu.Unlock()

	if spec.localPath != "" {
		m, err := s.verifyLocked(ctx, spec, false)
		if err != nil {
			return nil, err
		}
		if progress != nil {
			progress(m.Size, m.Size)
		}
		return m, nil
	}

	if err := os.MkdirAll(s.dir, 0o755); err != nil {
		return nil, err
	}

	// Already installed and verified?
	if m, err := s.verifyLocked(ctx, spec, true); err == nil {
		if progress != nil {
			progress(m.Size, m.Size)
		}
		return m, nil
	} else if errors.Is(err, ErrCancelled) {
		return nil, err
	}

	partPath := filepath.Join(s.dir, spec.partName())
	finalPath := filepath.Join(s.dir, spec.fileName)

	var partSize int64
	if fi, err := os.Stat(partPath); err == nil && fi.Mode().IsRegular() {
		partSize = fi.Size()
	}
	resumed := partSize > 0

	ok, err := s.transferOnce(ctx, spec, mirror, partPath, finalPath, progress)
	if err != nil {
		return nil, err
	}
	if !ok {
		if !resumed {
			return nil, &DownloadError{
				ModelID: spec.id,
				Op:      "ensure",
				Kind:    ErrChecksum,
				Detail:  "downloaded file failed SHA-256 verification",
			}
		}
		// Resumed file failed checksum: part was removed; retry once from zero.
		ok2, err2 := s.transferOnce(ctx, spec, mirror, partPath, finalPath, progress)
		if err2 != nil {
			return nil, err2
		}
		if !ok2 {
			return nil, &DownloadError{
				ModelID: spec.id,
				Op:      "ensure",
				Kind:    ErrChecksum,
				Detail:  "downloaded file failed SHA-256 verification after retry",
			}
		}
	}

	fi, err := os.Stat(finalPath)
	if err != nil {
		return nil, err
	}
	s.markVerified(spec.id, finalPath, fi)
	return &StoredModel{
		ID:     spec.id,
		Name:   spec.name,
		Path:   finalPath,
		Size:   fi.Size(),
		SHA256: spec.sha256,
		Strict: spec.strict,
		Hints:  spec.hints,
	}, nil
}

func (s *ModelStore) checkFreeSpace(spec modelSpec, needed int64) error {
	free, err := s.usableSpaceFn(s.dir)
	if err != nil {
		return nil
	}
	if free <= needed+storeMinFreeMargin {
		return &DownloadError{
			ModelID: spec.id,
			Op:      "ensure",
			Kind:    ErrSpace,
			Detail:  fmt.Sprintf("need %d bytes free, have %d", needed+storeMinFreeMargin, free),
		}
	}
	return nil
}

// transferOnce attempts one download/resume into partPath, verifying size + SHA-256,
// fsyncing, and atomically renaming to finalPath. Returns (false, nil) after
// removing partPath when the finished file fails size/checksum verification.
func (s *ModelStore) transferOnce(
	ctx context.Context,
	spec modelSpec,
	mirror string,
	partPath string,
	finalPath string,
	progress ProgressFunc,
) (bool, error) {
	pinnedSize := spec.size

	var total int64
	if fi, err := os.Stat(partPath); err == nil && fi.Mode().IsRegular() {
		total = fi.Size()
		if pinnedSize > 0 && total > pinnedSize {
			_ = os.Remove(partPath)
			total = 0
		}
	} else if err == nil {
		_ = os.Remove(partPath)
	}

	if pinnedSize > 0 {
		if err := s.checkFreeSpace(spec, pinnedSize-total); err != nil {
			return false, err
		}
	} else {
		if err := s.checkFreeSpace(spec, 0); err != nil {
			return false, err
		}
	}

	hasher := sha256.New()
	if total > 0 {
		f, err := os.Open(partPath)
		if err != nil {
			return false, fmt.Errorf("roar ensure (%s): open partial file: %w", spec.id, err)
		}
		buf := make([]byte, storeReadBufferBytes)
		var hashed int64
		for {
			if err := ctx.Err(); err != nil {
				_ = f.Close()
				return false, &DownloadError{ModelID: spec.id, Op: "ensure", Kind: ErrCancelled, Cause: err}
			}
			n, rerr := f.Read(buf)
			if n > 0 {
				hasher.Write(buf[:n])
				hashed += int64(n)
			}
			if rerr == io.EOF {
				break
			}
			if rerr != nil {
				_ = f.Close()
				return false, fmt.Errorf("roar ensure (%s): read partial file: %w", spec.id, rerr)
			}
		}
		_ = f.Close()
		total = hashed
	}

	resp, err := s.openHopChain(ctx, spec, mirror, total)
	if err != nil {
		return false, err
	}

	if total > 0 {
		badResume := false
		if resp == nil {
			// HTTP 416: fine only when file is already complete.
			badResume = pinnedSize > 0 && total < pinnedSize
		} else if resp.StatusCode == http.StatusPartialContent {
			cr, ok := parseContentRange(resp.Header.Get("Content-Range"))
			if !ok || cr.start != total || (pinnedSize > 0 && cr.total != pinnedSize) || (pinnedSize == 0 && cr.total <= total) {
				badResume = true
			}
		}
		if badResume {
			if resp != nil {
				_ = resp.Body.Close()
			}
			_ = os.Remove(partPath)
			total = 0
			hasher.Reset()
			resp, err = s.openHopChain(ctx, spec, mirror, 0)
			if err != nil {
				return false, err
			}
			if resp == nil {
				return false, &DownloadError{
					ModelID:    spec.id,
					Op:         "download",
					Kind:       ErrServer,
					StatusCode: http.StatusRequestedRangeNotSatisfiable,
					Detail:     "server returned 416 for fresh download",
				}
			}
		}
	}

	expectedTotal := pinnedSize
	lastReported := int64(-1)

	if resp != nil {
		defer resp.Body.Close()

		if resp.StatusCode == http.StatusOK {
			total = 0
			hasher.Reset()
			if pinnedSize == 0 && resp.ContentLength > 0 {
				expectedTotal = resp.ContentLength
			}
		} else if resp.StatusCode == http.StatusPartialContent && pinnedSize == 0 {
			cr, ok := parseContentRange(resp.Header.Get("Content-Range"))
			if !ok {
				return false, &DownloadError{
					ModelID:    spec.id,
					Op:         "download",
					Kind:       ErrServer,
					StatusCode: resp.StatusCode,
					Detail:     "missing or invalid Content-Range header",
				}
			}
			expectedTotal = cr.total
		}

		if expectedTotal > 0 {
			remaining := expectedTotal - total
			if remaining < 0 {
				remaining = 0
			}
			if err := s.checkFreeSpace(spec, remaining); err != nil {
				return false, err
			}
		}

		flags := os.O_WRONLY | os.O_CREATE
		if total > 0 {
			flags |= os.O_APPEND
		} else {
			flags |= os.O_TRUNC
		}
		outFile, err := os.OpenFile(partPath, flags, 0o644)
		if err != nil {
			if errors.Is(err, syscall.ENOSPC) {
				return false, &DownloadError{ModelID: spec.id, Op: "ensure", Kind: ErrSpace, Cause: err}
			}
			return false, fmt.Errorf("roar ensure (%s): open partial file: %w", spec.id, err)
		}

		if progress != nil && total > 0 {
			progress(total, expectedTotal)
			lastReported = total
		}

		stallDur := s.stallTimeout
		if stallDur <= 0 {
			stallDur = storeStallTimeout
		}
		var stalled atomic.Bool
		timer := time.AfterFunc(stallDur, func() {
			stalled.Store(true)
			_ = resp.Body.Close()
		})

		buf := make([]byte, storeReadBufferBytes)
		var transferErr error
		for {
			if cerr := ctx.Err(); cerr != nil {
				transferErr = &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrCancelled, Cause: cerr}
				break
			}
			n, rerr := resp.Body.Read(buf)
			if n > 0 {
				timer.Reset(stallDur)
				total += int64(n)
				if expectedTotal > 0 && total > expectedTotal {
					transferErr = &DownloadError{
						ModelID: spec.id,
						Op:      "download",
						Kind:    ErrServer,
						Detail:  fmt.Sprintf("response exceeded expected size (%d > %d)", total, expectedTotal),
					}
					break
				}
				hasher.Write(buf[:n])
				if _, werr := outFile.Write(buf[:n]); werr != nil {
					if errors.Is(werr, syscall.ENOSPC) {
						transferErr = &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrSpace, Cause: werr}
					} else if free, ferr := s.usableSpaceFn(s.dir); ferr == nil && free < storeMinFreeMargin {
						transferErr = &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrSpace, Cause: werr}
					} else {
						transferErr = fmt.Errorf("roar download (%s): write partial file: %w", spec.id, werr)
					}
					break
				}
				if progress != nil {
					progress(total, expectedTotal)
					lastReported = total
				}
			}
			if rerr == io.EOF {
				break
			}
			if rerr != nil {
				if cerr := ctx.Err(); cerr != nil {
					transferErr = &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrCancelled, Cause: cerr}
				} else if stalled.Load() {
					transferErr = &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrConnection, Detail: "download stalled", Cause: rerr}
				} else {
					transferErr = &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrConnection, Cause: rerr}
				}
				break
			}
		}
		timer.Stop()

		if transferErr != nil {
			_ = outFile.Close()
			return false, transferErr
		}
		if cerr := ctx.Err(); cerr != nil {
			_ = outFile.Close()
			return false, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrCancelled, Cause: cerr}
		}
		if err := outFile.Sync(); err != nil {
			_ = outFile.Close()
			if errors.Is(err, syscall.ENOSPC) {
				return false, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrSpace, Cause: err}
			}
			return false, err
		}
		if err := outFile.Close(); err != nil {
			return false, err
		}
	} else {
		// 416 on already-complete partial file: fsync before rename.
		f, err := os.OpenFile(partPath, os.O_RDWR, 0o644)
		if err != nil {
			return false, err
		}
		syncErr := f.Sync()
		closeErr := f.Close()
		if syncErr != nil {
			return false, syncErr
		}
		if closeErr != nil {
			return false, closeErr
		}
	}

	if cerr := ctx.Err(); cerr != nil {
		return false, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrCancelled, Cause: cerr}
	}

	if total <= 0 || (expectedTotal > 0 && total < expectedTotal) {
		return false, &DownloadError{
			ModelID: spec.id,
			Op:      "download",
			Kind:    ErrConnection,
			Detail:  fmt.Sprintf("model download ended early (%d of %d bytes)", total, expectedTotal),
		}
	}

	sizeOK := (pinnedSize == 0 && total > 0) || (pinnedSize > 0 && total == pinnedSize)
	digestHex := hex.EncodeToString(hasher.Sum(nil))
	if !sizeOK || digestHex != spec.sha256 {
		_ = os.Remove(partPath)
		return false, nil
	}

	if err := os.Rename(partPath, finalPath); err != nil {
		return false, err
	}
	if progress != nil && lastReported != total {
		progress(total, total)
	}
	return true, nil
}

// openHopChain opens the model URL at byte offset from, manually following up to
// storeMaxRedirects redirects while enforcing HTTPS, default port, no credentials,
// and Hugging Face allowlisting for built-in URLs on every hop.
// Returns (nil, nil) on HTTP 416.
func (s *ModelStore) openHopChain(ctx context.Context, spec modelSpec, mirror string, from int64) (*http.Response, error) {
	rawURL := spec.url
	if mirror != "" {
		rawURL = mirror
	}
	strictBuiltin := !spec.isCustom && mirror == ""

	curURL, err := url.Parse(rawURL)
	if err != nil {
		return nil, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrServer, Detail: "invalid download URL", Cause: err}
	}

	client := *s.client
	client.CheckRedirect = func(*http.Request, []*http.Request) error {
		return http.ErrUseLastResponse
	}

	for hop := 0; hop <= storeMaxRedirects; hop++ {
		if cerr := ctx.Err(); cerr != nil {
			return nil, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrCancelled, Cause: cerr}
		}
		allowed := isSafeHTTPSURL(curURL)
		if strictBuiltin {
			allowed = isAllowedBuiltinURL(curURL)
		}
		if !allowed {
			return nil, &DownloadError{
				ModelID: spec.id,
				Op:      "download",
				Kind:    ErrServer,
				Detail:  "refused unsafe or disallowed download URL",
			}
		}

		req, err := http.NewRequestWithContext(ctx, http.MethodGet, curURL.String(), nil)
		if err != nil {
			return nil, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrServer, Cause: err}
		}
		req.Header.Set("User-Agent", storeDownloadAgent)
		req.Header.Set("Accept-Encoding", "identity")
		if from > 0 {
			req.Header.Set("Range", fmt.Sprintf("bytes=%d-", from))
		}

		resp, err := client.Do(req)
		if err != nil {
			if cerr := ctx.Err(); cerr != nil {
				return nil, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrCancelled, Cause: cerr}
			}
			return nil, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrConnection, Cause: err}
		}

		switch resp.StatusCode {
		case http.StatusOK, http.StatusPartialContent:
			return resp, nil
		case http.StatusRequestedRangeNotSatisfiable:
			_ = resp.Body.Close()
			return nil, nil
		case http.StatusMovedPermanently, http.StatusFound, http.StatusSeeOther, http.StatusTemporaryRedirect, http.StatusPermanentRedirect:
			loc := resp.Header.Get("Location")
			_ = resp.Body.Close()
			if hop == storeMaxRedirects {
				return nil, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrServer, Detail: "too many redirects"}
			}
			if loc == "" {
				return nil, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrServer, Detail: "redirect missing Location header"}
			}
			nextURL, err := curURL.Parse(loc)
			if err != nil {
				return nil, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrServer, Detail: "invalid redirect URL", Cause: err}
			}
			curURL = nextURL
		default:
			status := resp.Status
			code := resp.StatusCode
			_ = resp.Body.Close()
			return nil, &DownloadError{
				ModelID:    spec.id,
				Op:         "download",
				Kind:       ErrServer,
				StatusCode: code,
				Detail:     status,
			}
		}
	}
	return nil, &DownloadError{ModelID: spec.id, Op: "download", Kind: ErrServer, Detail: "too many redirects"}
}
