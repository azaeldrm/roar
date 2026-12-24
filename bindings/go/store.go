package roar

import (
	"context"
	"errors"
	"fmt"
	"net"
	"net/http"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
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
