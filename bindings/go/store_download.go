package roar

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"sync/atomic"
	"syscall"
	"time"
)

// This file holds the resumable HTTPS download for ModelStore.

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
