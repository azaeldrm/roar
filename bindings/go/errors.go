package roar

/*
#include "roar.h"
#include <stdlib.h>
*/
import "C"

import (
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
)

const (
	// Version is the Go connector release version.
	Version = "0.1.3"

	// ExpectedABIVersion is the C ABI revision this connector targets.
	ExpectedABIVersion = C.ROAR_ABI_VERSION

	// SampleRate is the required audio sample rate in Hz (16 kHz mono).
	SampleRate = C.ROAR_SAMPLE_RATE

	// MinPieceSamples is the shortest buffer passed to a model (1.1 s).
	MinPieceSamples = C.ROAR_MIN_PIECE_SAMPLES

	// MaxPieceSamples is the longest single piece passed to a model (30 s).
	MaxPieceSamples = C.ROAR_MAX_PIECE_SAMPLES
)

// ErrorKind mirrors C roar_status values (Draft 7 shared engine contract, Section 3).
type ErrorKind int32

const (
	ErrorInvalidUse     ErrorKind = C.ROAR_ERR_INVALID_USE
	ErrorOutOfMemory    ErrorKind = C.ROAR_ERR_OUT_OF_MEMORY
	ErrorModelInvalid   ErrorKind = C.ROAR_ERR_MODEL_INVALID
	ErrorHardwareFailed ErrorKind = C.ROAR_ERR_HARDWARE_FAILED
	ErrorNPUBusy        ErrorKind = C.ROAR_ERR_NPU_BUSY
	ErrorEngineBusy     ErrorKind = C.ROAR_ERR_ENGINE_BUSY
	ErrorCancelled      ErrorKind = C.ROAR_ERR_CANCELLED
	ErrorTimeout        ErrorKind = C.ROAR_ERR_TIMEOUT
	ErrorInput          ErrorKind = C.ROAR_ERR_INPUT
	ErrorInputTooLong   ErrorKind = C.ROAR_ERR_INPUT_TOO_LONG
	ErrorPermission     ErrorKind = C.ROAR_ERR_PERMISSION
	ErrorInternal       ErrorKind = C.ROAR_ERR_INTERNAL
)

// Retryable reports whether the same call can succeed later without changes by the app.
func (k ErrorKind) Retryable() bool {
	return k == ErrorNPUBusy || k == ErrorEngineBusy
}

// String returns the C library's canonical name for the error kind.
func (k ErrorKind) String() string {
	p := C.roar_status_name(C.roar_status(k))
	if p == nil {
		return "UNKNOWN"
	}
	return C.GoString(p)
}

// Sentinel errors returned by this package. Use errors.Is to test for them.
var (
	ErrInvalidUse     = errors.New("roar: invalid use")
	ErrOutOfMemory    = errors.New("roar: out of memory")
	ErrModelInvalid   = errors.New("roar: model invalid")
	ErrHardwareFailed = errors.New("roar: hardware failed")
	ErrNPUBusy        = errors.New("roar: NPU busy")
	ErrEngineBusy     = errors.New("roar: engine busy")
	ErrCancelled      = errors.New("roar: cancelled")
	ErrTimeout        = errors.New("roar: timeout")
	ErrInput          = errors.New("roar: invalid input")
	ErrInputTooLong   = errors.New("roar: input too long")
	ErrPermission     = errors.New("roar: permission denied")
	ErrInternal       = errors.New("roar: internal error")

	// Session/store convenience sentinels.
	ErrClosed      = &Error{Kind: ErrorInvalidUse, Op: "handle", Detail: "handle closed"}
	ErrABIMismatch = errors.New("roar: ABI version mismatch")
	ErrMuted       = &Error{Kind: ErrorInput, Op: "audio", Detail: "microphone muted"}
	ErrNoSpeech    = &Error{Kind: ErrorInput, Op: "audio", Detail: "no speech detected"}
	ErrConnection  = errors.New("roar: download connection failed")
	ErrServer      = errors.New("roar: download server error")
	ErrSpace       = errors.New("roar: not enough disk space")
	ErrChecksum    = errors.New("roar: model checksum mismatch")
)

// DownloadError describes a model download or verification failure in ModelStore.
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

func sentinelForKind(k ErrorKind) error {
	switch k {
	case ErrorInvalidUse:
		return ErrInvalidUse
	case ErrorOutOfMemory:
		return ErrOutOfMemory
	case ErrorModelInvalid:
		return ErrModelInvalid
	case ErrorHardwareFailed:
		return ErrHardwareFailed
	case ErrorNPUBusy:
		return ErrNPUBusy
	case ErrorEngineBusy:
		return ErrEngineBusy
	case ErrorCancelled:
		return ErrCancelled
	case ErrorTimeout:
		return ErrTimeout
	case ErrorInput:
		return ErrInput
	case ErrorInputTooLong:
		return ErrInputTooLong
	case ErrorPermission:
		return ErrPermission
	case ErrorInternal:
		return ErrInternal
	default:
		return ErrInternal
	}
}

// Error describes a failure returned by the Roar native library or connector.
// It never contains spoken transcript text.
type Error struct {
	Kind      ErrorKind
	Retryable bool
	Op        string
	Detail    string
	Cause     error
}

func newError(kind ErrorKind, op, detail string, cause error) *Error {
	return &Error{
		Kind:      kind,
		Retryable: kind.Retryable(),
		Op:        op,
		Detail:    detail,
		Cause:     cause,
	}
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
	b.WriteString(e.Kind.String())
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
	if s := sentinelForKind(e.Kind); s != nil {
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
	return newError(ErrorKind(st), op, detail, nil)
}

// callWithLastError runs fn and, on failure, reads roar_last_error() on the EXACT
// same locked OS thread as required by Draft 7 Section 5.
func callWithLastError(op string, fn func() C.roar_status) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	st := fn()
	if st == C.ROAR_OK {
		return nil
	}
	var detail string
	if p := C.roar_last_error(); p != nil {
		detail = C.GoString(p)
	}
	return newError(ErrorKind(st), op, detail, nil)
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
			abiCheckErr = newError(
				ErrorInternal,
				"abi",
				fmt.Sprintf("expected ABI version %d, library reported %d", ExpectedABIVersion, got),
				ErrABIMismatch,
			)
		}
	})
	return abiCheckErr
}

func validateNoNUL(op, field, s string) error {
	if strings.IndexByte(s, 0) >= 0 {
		return newError(ErrorInvalidUse, op, field+" contains interior NUL byte", nil)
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
