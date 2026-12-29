package roar

/*
#include "roar.h"
*/
import "C"

import (
	"runtime"
	"sync"
)

type cancellerHandle struct {
	ptr *C.roar_canceller
}

func cleanupCanceller(h *cancellerHandle) {
	if h.ptr != nil {
		C.roar_canceller_free(h.ptr)
		h.ptr = nil
	}
}

// Canceller is a low-level thread-safe cancellation handle for numbered jobs.
//
// Only the most recently cancelled job number is remembered, so callers should
// use distinct non-zero job numbers (or rely on context.Context cancellation in
// Engine.Transcribe / Engine.TranscribeLong, which manages a private canceller
// per call automatically).
//
// Close marks the Canceller closed (preventing new runs from starting with it)
// and waits for any active run to finish before freeing the native handle.
// While Close is waiting on an active run, Cancel still succeeds immediately so
// the in-flight run can be cancelled; once no active run remains and the handle
// is freed, Cancel returns ErrClosed.
type Canceller struct {
	mu      sync.Mutex
	cond    *sync.Cond
	h       *cancellerHandle
	refs    int
	closed  bool
	freed   bool
	cleanup runtime.Cleanup
}

// NewCanceller creates a new low-level Canceller.
func NewCanceller() (*Canceller, error) {
	if err := checkABI(); err != nil {
		return nil, err
	}
	raw := C.roar_canceller_create()
	if raw == nil {
		return nil, &Error{Status: StatusOOM, Op: "canceller_create"}
	}
	h := &cancellerHandle{ptr: raw}
	c := &Canceller{h: h}
	c.cond = sync.NewCond(&c.mu)
	c.cleanup = runtime.AddCleanup(c, cleanupCanceller, h)
	return c, nil
}

// Cancel requests cancellation of the given non-zero job number.
// Only the last cancelled job number is remembered by the native canceller, so
// callers must use distinct non-zero job numbers across jobs.
// It is safe to call from any goroutine, including before a run, during a run,
// or while Close is waiting for an active run to finish. Once Close has freed
// the native handle (no active run remains), Cancel returns ErrClosed.
func (c *Canceller) Cancel(job int64) error {
	if c == nil {
		return ErrClosed
	}
	if job == 0 {
		return &Error{Status: StatusInvalidArg, Op: "cancel", Detail: "job must be non-zero"}
	}
	c.mu.Lock()
	if c.freed || c.h.ptr == nil || (c.closed && c.refs == 0) {
		c.mu.Unlock()
		return ErrClosed
	}
	c.refs++
	ptr := c.h.ptr
	c.mu.Unlock()

	C.roar_cancel(ptr, C.int64_t(job))

	c.mu.Lock()
	c.refs--
	if c.refs == 0 && c.closed {
		c.cond.Broadcast()
	}
	c.mu.Unlock()
	runtime.KeepAlive(c)
	return nil
}

// acquire pins the underlying C canceller for the duration of a transcription
// run, preventing Close from freeing it while the run or watcher is active.
// Unlike Cancel, acquire rejects new runs as soon as Close has been called.
func (c *Canceller) acquire() (*C.roar_canceller, func(), error) {
	if c == nil {
		return nil, nil, ErrClosed
	}
	c.mu.Lock()
	if c.closed || c.freed || c.h.ptr == nil {
		c.mu.Unlock()
		return nil, nil, ErrClosed
	}
	c.refs++
	ptr := c.h.ptr
	c.mu.Unlock()

	release := func() {
		c.mu.Lock()
		c.refs--
		if c.refs == 0 && c.closed {
			c.cond.Broadcast()
		}
		c.mu.Unlock()
		runtime.KeepAlive(c)
	}
	return ptr, release, nil
}

// Close marks the Canceller closed, waits for any in-flight run to finish, and
// frees the native handle. While Close is waiting on an active run, Cancel
// remains non-blocking so the run can still be cancelled. Close is idempotent.
func (c *Canceller) Close() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	c.closed = true
	for c.refs > 0 {
		c.cond.Wait()
	}
	if !c.freed {
		c.freed = true
		c.cleanup.Stop()
		cleanupCanceller(c.h)
	}
	c.mu.Unlock()
	runtime.KeepAlive(c)
	return nil
}
