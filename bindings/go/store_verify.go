package roar

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"os"
	"path/filepath"
)

// This file holds local verification for ModelStore: GGUF header, size, and SHA-256.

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
		return nil, &Error{Kind: ErrorModelInvalid, Op: "verify", Detail: "model path is not a regular file"}
	}
	if fi.Size() <= 24 {
		return nil, &Error{Kind: ErrorModelInvalid, Op: "verify", Detail: "model file is too small to be a GGUF"}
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
		return nil, &Error{Kind: ErrorModelInvalid, Op: "verify", Detail: "model file is not a valid GGUF"}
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
		return nil, &Error{Kind: ErrorInvalidUse, Op: "verify", Detail: "store directory is required"}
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
		return nil, &Error{Kind: ErrorInvalidUse, Op: "verify", Detail: "store directory is required"}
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
