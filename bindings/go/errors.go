package roar

/*
#include "roar.h"
#include <stdlib.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"strings"
	"sync"
)

const (
	// Version is the Go connector release version.
	Version = "0.2.0"

	// ExpectedABIVersion is the C ABI revision this connector targets.
	ExpectedABIVersion = C.ROAR_ABI_VERSION

	// SampleRate is the required audio sample rate in Hz (16 kHz mono).
	SampleRate = C.ROAR_SAMPLE_RATE

	// MinPieceSamples is the shortest buffer passed to a model (1.1 s).
	MinPieceSamples = C.ROAR_MIN_PIECE_SAMPLES

	// MaxPieceSamples is the longest single piece passed to a model (30 s).
	MaxPieceSamples = C.ROAR_MAX_PIECE_SAMPLES
)

// Status mirrors C roar_status values.
type Status int32

const (
	StatusOK         Status = C.ROAR_OK
	StatusInvalidArg Status = C.ROAR_ERR_INVALID_ARG
	StatusOOM        Status = C.ROAR_ERR_OOM
	StatusLoad       Status = C.ROAR_ERR_LOAD
	StatusBackend    Status = C.ROAR_ERR_BACKEND
	StatusCancelled  Status = C.ROAR_ERR_CANCELLED
	StatusFailed     Status = C.ROAR_ERR_FAILED
	StatusFormat     Status = C.ROAR_ERR_FORMAT
)

// String returns the C library's canonical name for the status code.
func (s Status) String() string {
	p := C.roar_status_name(C.roar_status(s))
	if p == nil {
		return "unknown"
	}
	return C.GoString(p)
}

// Sentinel errors returned by this package. Use errors.Is to test for them.
var (
	ErrInvalidArg  = errors.New("roar: invalid argument")
	ErrOOM         = errors.New("roar: out of memory")
	ErrLoad        = errors.New("roar: model load failed")
	ErrBackend     = errors.New("roar: backend unavailable")
	ErrCancelled   = errors.New("roar: cancelled")
	ErrFailed      = errors.New("roar: transcription failed")
	ErrFormat      = errors.New("roar: invalid audio format")
	ErrClosed      = errors.New("roar: handle closed")
	ErrABIMismatch = errors.New("roar: ABI version mismatch")
	ErrMuted       = errors.New("roar: microphone muted")
	ErrNoSpeech    = errors.New("roar: no speech detected")
	ErrConnection  = errors.New("roar: download connection failed")
	ErrServer      = errors.New("roar: download server error")
	ErrSpace       = errors.New("roar: not enough disk space")
	ErrChecksum    = errors.New("roar: model checksum mismatch")
)

// DownloadError describes a model download or verification failure in ModelStore.
// Use errors.Is with ErrConnection, ErrServer, ErrSpace, ErrChecksum, ErrCancelled,
// or context errors to classify the failure.
type DownloadError struct {
	ModelID    string
	Op         string
	Kind       error
	StatusCode int
	Detail     string
	Cause      error
}

func (e *DownloadError) Error() string {
	if e == nil {
		return "<nil>"
	}
	var b strings.Builder
	b.WriteString("roar")
	if e.Op != "" {
		b.WriteString(" ")
		b.WriteString(e.Op)
	}
	if e.ModelID != "" {
		b.WriteString(" (")
		b.WriteString(e.ModelID)
		b.WriteString(")")
	}
	if e.Kind != nil {
		b.WriteString(": ")
		b.WriteString(e.Kind.Error())
	}
	if e.StatusCode != 0 {
		b.WriteString(fmt.Sprintf(" [HTTP %d]", e.StatusCode))
	}
	if e.Detail != "" {
		b.WriteString(": ")
		b.WriteString(e.Detail)
	}
	if e.Cause != nil {
		b.WriteString(": ")
		b.WriteString(e.Cause.Error())
	}
	return b.String()
}

// Unwrap exposes Kind (such as ErrConnection, ErrServer, ErrSpace, ErrChecksum,
// or ErrCancelled) and any underlying Cause (such as ctx.Err()).
func (e *DownloadError) Unwrap() []error {
	if e == nil {
		return nil
	}
	var errs []error
	if e.Kind != nil {
		errs = append(errs, e.Kind)
	}
	if e.Cause != nil {
		errs = append(errs, e.Cause)
	}
	return errs
}

func sentinelForStatus(s Status) error {
	switch s {
	case StatusInvalidArg:
		return ErrInvalidArg
	case StatusOOM:
		return ErrOOM
	case StatusLoad:
		return ErrLoad
	case StatusBackend:
		return ErrBackend
	case StatusCancelled:
		return ErrCancelled
	case StatusFailed:
		return ErrFailed
	case StatusFormat:
		return ErrFormat
	default:
		return nil
	}
}

// Error describes a failure returned by the Roar native library or connector.
// It never contains spoken transcript text.
type Error struct {
	Status Status
	Op     string
	Detail string
	Cause  error
}

func (e *Error) Error() string {
	if e == nil {
		return "<nil>"
	}
	var b strings.Builder
	b.WriteString("roar")
	if e.Op != "" {
		b.WriteString(" ")
		b.WriteString(e.Op)
	}
	b.WriteString(": ")
	b.WriteString(e.Status.String())
	if e.Detail != "" {
		b.WriteString(" (")
		b.WriteString(e.Detail)
		b.WriteString(")")
	}
	if e.Cause != nil {
		b.WriteString(": ")
		b.WriteString(e.Cause.Error())
	}
	return b.String()
}

// Unwrap exposes the matching sentinel error and any underlying cause (such as ctx.Err()).
func (e *Error) Unwrap() []error {
	if e == nil {
		return nil
	}
	var errs []error
	if s := sentinelForStatus(e.Status); s != nil {
		errs = append(errs, s)
	}
	if e.Cause != nil {
		errs = append(errs, e.Cause)
	}
	return errs
}

func statusError(op string, st C.roar_status, detail string) error {
	if st == C.ROAR_OK {
		return nil
	}
	return &Error{
		Status: Status(st),
		Op:     op,
		Detail: detail,
	}
}

// ABIVersion returns the ABI revision reported by the loaded native library.
func ABIVersion() int {
	return int(C.roar_abi_version())
}

var (
	abiCheckOnce sync.Once
	abiCheckErr  error
)

func checkABI() error {
	abiCheckOnce.Do(func() {
		got := ABIVersion()
		if got != ExpectedABIVersion {
			abiCheckErr = &Error{
				Status: StatusInvalidArg,
				Op:     "abi",
				Detail: fmt.Sprintf("expected ABI version %d, library reported %d", ExpectedABIVersion, got),
				Cause:  ErrABIMismatch,
			}
		}
	})
	return abiCheckErr
}

func validateNoNUL(op, field, s string) error {
	if strings.IndexByte(s, 0) >= 0 {
		return &Error{
			Status: StatusInvalidArg,
			Op:     op,
			Detail: field + " contains interior NUL byte",
		}
	}
	return nil
}

func cStringChecked(op, field, s string) (*C.char, error) {
	if err := validateNoNUL(op, field, s); err != nil {
		return nil, err
	}
	return C.CString(s), nil
}

func cStringOptionalChecked(op, field, s string) (*C.char, error) {
	if s == "" {
		return nil, nil
	}
	return cStringChecked(op, field, s)
}

func goStringAndFree(p *C.char) string {
	if p == nil {
		return ""
	}
	defer C.roar_string_free(p)
	return C.GoString(p)
}
