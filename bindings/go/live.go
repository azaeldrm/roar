package roar

/*
#include "roar.h"
#include <stdlib.h>
*/
import "C"

import (
	"fmt"
	"runtime"
	"sync"
	"unsafe"
)

// LiveOptions configures incremental live transcription. Use DefaultLiveOptions
// to obtain the library defaults before overriding individual fields.
type LiveOptions struct {
	// FirstMs is the speech needed before a phrase's first guess (default 800).
	FirstMs int
	// IntervalMs sets the minimum ms between guesses. Zero lets the core pace
	// guesses by the processor that ran last (NPU 600, GPU 800, CPU 1200).
	IntervalMs int
	// MinMs is the shortest phrase locked at a pause (default 2000).
	MinMs int
	// MaxMs is the longest phrase (default 20000, at most 30000).
	MaxMs int
	// PauseMs is the pause length that locks a phrase (default 700).
	PauseMs int
	// Strict enables stricter speech detection matching ModelInfo.Strict.
	Strict bool
	// Hints is a ", "-separated list of prompt or phrase-boost terms (most
	// important last). Copied by NewLive.
	Hints string
	// Language is an optional short language code (empty detects from the first
	// phrase). Copied by NewLive.
	Language string
}

// LiveFed describes what Live.Feed or Live.FeedFloat accepted.
type LiveFed struct {
	// Level is the normalized waveform level from 0 (-60 dBFS) to 1.
	Level float32
	// Muted is true when a full second of exact zeros was seen from the start.
	Muted bool
	// Ready is true when there is work for the worker to run.
	Ready bool
}

// LiveTranscript holds the text known so far during live dictation.
//
// Committed + Partial, joined directly with no separator, is the text so far.
// Partial brings its own leading space when one belongs there (it may also
// start with ". "). Committed only ever grows; Partial is a guess that may
// change, shrink, or become empty. At the end, Partial is empty and Committed
// equals the final transcript.
//
// Its String and GoString methods redact Committed and Partial so formatting
// never leaks spoken words into logs.
type LiveTranscript struct {
	Committed string
	Partial   string
}

// String formats metadata only and never includes spoken words.
func (t LiveTranscript) String() string {
	return fmt.Sprintf("LiveTranscript{committedBytes:%d, partialBytes:%d}",
		len(t.Committed), len(t.Partial))
}

// GoString formats metadata only so %#v never includes spoken words.
func (t LiveTranscript) GoString() string {
	return fmt.Sprintf("roar.LiveTranscript{Committed:<redacted %d bytes>, Partial:<redacted %d bytes>}",
		len(t.Committed), len(t.Partial))
}

// LiveUpdate is the state returned by Live.Step or Live.Text.
//
// Committed + Partial, joined directly with no separator, is the text so far.
// Committed only ever grows; Partial is a guess that may change, shrink, or
// become empty.
//
// Its String and GoString methods redact Committed and Partial so formatting
// never leaks spoken words into logs.
type LiveUpdate struct {
	Committed string
	Partial   string
	Language  string
	Changed   bool
	Ran       bool
	Done      bool
}

// String formats metadata only and never includes spoken words.
func (u LiveUpdate) String() string {
	return fmt.Sprintf("LiveUpdate{committedBytes:%d, partialBytes:%d, language:%q, changed:%t, ran:%t, done:%t}",
		len(u.Committed), len(u.Partial), u.Language, u.Changed, u.Ran, u.Done)
}

// GoString formats metadata only so %#v never includes spoken words.
func (u LiveUpdate) GoString() string {
	return fmt.Sprintf("roar.LiveUpdate{Committed:<redacted %d bytes>, Partial:<redacted %d bytes>, Language:%q, Changed:%t, Ran:%t, Done:%t}",
		len(u.Committed), len(u.Partial), u.Language, u.Changed, u.Ran, u.Done)
}

// LiveJob describes a pending transcription job returned by Live.Next.
//
// Its String and GoString methods redact Hints so formatting never leaks hint
// words into logs.
type LiveJob struct {
	FinalPhrase bool
	Start       int
	End         int
	Samples     int
	Hints       string
	Language    string
}

// String formats metadata only and never includes hint words.
func (j LiveJob) String() string {
	return fmt.Sprintf("LiveJob{finalPhrase:%t, start:%d, end:%d, samples:%d, hintsBytes:%d, language:%q}",
		j.FinalPhrase, j.Start, j.End, j.Samples, len(j.Hints), j.Language)
}

// GoString formats metadata only so %#v never includes hint words.
func (j LiveJob) GoString() string {
	return fmt.Sprintf("roar.LiveJob{FinalPhrase:%t, Start:%d, End:%d, Samples:%d, Hints:<redacted %d bytes>, Language:%q}",
		j.FinalPhrase, j.Start, j.End, j.Samples, len(j.Hints), j.Language)
}

// DefaultLiveOptions returns the native library's default live parameters.
func DefaultLiveOptions() LiveOptions {
	var p C.roar_live_params
	C.roar_live_params_init(&p, C.sizeof_roar_live_params)
	return LiveOptions{
		FirstMs:    int(p.first_ms),
		IntervalMs: int(p.interval_ms),
		MinMs:      int(p.min_ms),
		MaxMs:      int(p.max_ms),
		PauseMs:    int(p.pause_ms),
		Strict:     p.strict != 0,
	}
}

type liveHandle struct {
	ptr *C.roar_live
}

func cleanupLive(h *liveHandle) {
	if h.ptr != nil {
		C.roar_live_free(h.ptr)
		h.ptr = nil
	}
}

// Live wraps roar_live for incremental speech-to-text while speaking.
//
// One goroutine may call Feed, FeedFloat, and Finish while another calls Step,
// Next, Audio, Accept, and Text. Two separate mutexes enforce this rule so
// feeding never waits for a transcription. Close acquires both mutexes before
// freeing the native handle.
//
// Close releases the native handle; a runtime.AddCleanup safety net also frees
// it if GC collects an unclosed Live.
type Live struct {
	feedMu   sync.Mutex
	workerMu sync.Mutex
	h        *liveHandle
	closed   bool
	cleanup  runtime.Cleanup
}

// NewLive creates a live transcription state. Pass nil for default options.
func NewLive(opts *LiveOptions) (*Live, error) {
	if err := checkABI(); err != nil {
		return nil, err
	}
	var raw *C.roar_live
	var lastErr string
	if opts == nil {
		runtime.LockOSThread()
		raw = C.roar_live_create(nil)
		if raw == nil {
			if p := C.roar_last_error(); p != nil {
				lastErr = C.GoString(p)
			}
		}
		runtime.UnlockOSThread()
	} else {
		cHints, err := cStringOptionalChecked("live_create", "hints", opts.Hints)
		if err != nil {
			return nil, err
		}
		if cHints != nil {
			defer C.free(unsafe.Pointer(cHints))
		}
		cLang, err := cStringOptionalChecked("live_create", "language", opts.Language)
		if err != nil {
			return nil, err
		}
		if cLang != nil {
			defer C.free(unsafe.Pointer(cLang))
		}

		// roar_live_params holds C pointers, so it lives in C memory.
		p := (*C.roar_live_params)(C.calloc(1, C.sizeof_roar_live_params))
		if p == nil {
			return nil, newError(ErrorOutOfMemory, "live_create", "calloc failed", nil)
		}
		defer C.free(unsafe.Pointer(p))
		C.roar_live_params_init(p, C.sizeof_roar_live_params)
		p.first_ms = C.int32_t(opts.FirstMs)
		p.interval_ms = C.int32_t(opts.IntervalMs)
		p.min_ms = C.int32_t(opts.MinMs)
		p.max_ms = C.int32_t(opts.MaxMs)
		p.pause_ms = C.int32_t(opts.PauseMs)
		if opts.Strict {
			p.strict = 1
		}
		p.hints = cHints
		p.language = cLang
		runtime.LockOSThread()
		raw = C.roar_live_create(p)
		if raw == nil {
			if ep := C.roar_last_error(); ep != nil {
				lastErr = C.GoString(ep)
			}
		}
		runtime.UnlockOSThread()
	}
	if raw == nil {
		if lastErr == "" {
			lastErr = "invalid live options or out of memory"
		}
		return nil, newError(ErrorInvalidUse, "live_create", lastErr, nil)
	}
	h := &liveHandle{ptr: raw}
	l := &Live{h: h}
	l.cleanup = runtime.AddCleanup(l, cleanupLive, h)
	return l, nil
}

// Feed appends 16 kHz mono int16 PCM samples of any length. Never waits for a
// transcription.
func (l *Live) Feed(pcm []int16) (LiveFed, error) {
	if l == nil {
		return LiveFed{}, ErrClosed
	}
	l.feedMu.Lock()
	defer l.feedMu.Unlock()
	if l.closed || l.h.ptr == nil {
		return LiveFed{}, ErrClosed
	}
	var ptr *C.int16_t
	if len(pcm) > 0 {
		ptr = (*C.int16_t)(unsafe.Pointer(&pcm[0]))
	}
	var rawFed C.roar_live_fed
	C.roar_live_fed_init(&rawFed, C.sizeof_roar_live_fed)
	err := callWithLastError("live_feed", func() C.roar_status {
		return C.roar_live_feed(l.h.ptr, ptr, C.size_t(len(pcm)), &rawFed)
	})
	runtime.KeepAlive(l)
	runtime.KeepAlive(pcm)
	if err != nil {
		return LiveFed{}, err
	}
	return liveFedFromC(rawFed), nil
}

// FeedFloat appends 16 kHz mono float32 PCM samples of any length. Never waits
// for a transcription.
func (l *Live) FeedFloat(samples []float32) (LiveFed, error) {
	if l == nil {
		return LiveFed{}, ErrClosed
	}
	l.feedMu.Lock()
	defer l.feedMu.Unlock()
	if l.closed || l.h.ptr == nil {
		return LiveFed{}, ErrClosed
	}
	var ptr *C.float
	if len(samples) > 0 {
		ptr = (*C.float)(unsafe.Pointer(&samples[0]))
	}
	var rawFed C.roar_live_fed
	C.roar_live_fed_init(&rawFed, C.sizeof_roar_live_fed)
	err := callWithLastError("live_feed_float", func() C.roar_status {
		return C.roar_live_feed_float(l.h.ptr, ptr, C.size_t(len(samples)), &rawFed)
	})
	runtime.KeepAlive(l)
	runtime.KeepAlive(samples)
	if err != nil {
		return LiveFed{}, err
	}
	return liveFedFromC(rawFed), nil
}

// Finish marks the end of input audio. If hints is non-nil it replaces earlier
// hints for what remains; nil keeps them. Keep stepping until update.Done is
// true, even when Kind is FinishSilent. Start, End, and Tail in Finish are not
// used for Live.
func (l *Live) Finish(hints *string) (Finish, error) {
	if l == nil {
		return Finish{}, ErrClosed
	}
	l.feedMu.Lock()
	defer l.feedMu.Unlock()
	if l.closed || l.h.ptr == nil {
		return Finish{}, ErrClosed
	}
	var cHints *C.char
	if hints != nil {
		var err error
		cHints, err = cStringChecked("live_finish", "hints", *hints)
		if err != nil {
			return Finish{}, err
		}
		defer C.free(unsafe.Pointer(cHints))
	}
	var rawFinish C.roar_finish
	C.roar_finish_init(&rawFinish, C.sizeof_roar_finish)
	err := callWithLastError("live_finish", func() C.roar_status {
		return C.roar_live_finish(l.h.ptr, cHints, &rawFinish)
	})
	runtime.KeepAlive(l)
	if err != nil {
		return Finish{}, err
	}
	return Finish{
		Kind:    FinishKind(rawFinish.kind),
		Start:   int(rawFinish.start),
		End:     int(rawFinish.end),
		HasTail: rawFinish.has_tail != 0,
		Tail:    pieceFromC(rawFinish.tail),
		AudioMs: int64(rawFinish.audio_ms),
	}, nil
}

// Step transcribes the next pending job on eng, if any, and returns the latest
// update. Pass job from NextJob() to allow Engine.Cancel(job), or 0 to let the
// engine allocate one.
func (l *Live) Step(eng *Engine, job int64) (LiveUpdate, error) {
	if l == nil || eng == nil || eng.closed.Load() {
		return LiveUpdate{}, ErrClosed
	}
	l.workerMu.Lock()
	defer l.workerMu.Unlock()
	if l.closed || l.h.ptr == nil {
		return LiveUpdate{}, ErrClosed
	}

	eng.mu.RLock()
	defer eng.mu.RUnlock()
	if eng.closed.Load() || eng.h.ptr == nil {
		return LiveUpdate{}, ErrClosed
	}

	var rawUpdate C.roar_live_update
	C.roar_live_update_init(&rawUpdate, C.sizeof_roar_live_update)
	err := callWithLastError("live_step", func() C.roar_status {
		return C.roar_live_step(l.h.ptr, eng.h.ptr, C.int64_t(job), &rawUpdate)
	})
	update := liveUpdateFromC(rawUpdate)
	runtime.KeepAlive(l)
	runtime.KeepAlive(eng)
	if err != nil {
		return update, err
	}
	return update, nil
}

// Next returns the next due job, if any. A job not answered via Accept is
// dropped if it was a guess, and offered again if it was a final phrase.
func (l *Live) Next() (LiveJob, bool, error) {
	if l == nil {
		return LiveJob{}, false, ErrClosed
	}
	l.workerMu.Lock()
	defer l.workerMu.Unlock()
	if l.closed || l.h.ptr == nil {
		return LiveJob{}, false, ErrClosed
	}
	var rawJob C.roar_live_job
	C.roar_live_job_init(&rawJob, C.sizeof_roar_live_job)
	hasJob := C.roar_live_next(l.h.ptr, &rawJob)
	if hasJob == 0 {
		runtime.KeepAlive(l)
		return LiveJob{}, false, nil
	}
	var hints, lang string
	if rawJob.hints != nil {
		hints = C.GoString(rawJob.hints)
	}
	if rawJob.language != nil {
		lang = C.GoString(rawJob.language)
	}
	runtime.KeepAlive(l)
	return LiveJob{
		FinalPhrase: rawJob.final_phrase != 0,
		Start:       int(rawJob.start),
		End:         int(rawJob.end),
		Samples:     int(rawJob.samples),
		Hints:       hints,
		Language:    lang,
	}, true, nil
}

// Audio writes the current job's float32 audio (padded as PieceSamples says)
// into dst, which must hold at least job.Samples elements.
func (l *Live) Audio(dst []float32) error {
	if l == nil {
		return ErrClosed
	}
	l.workerMu.Lock()
	defer l.workerMu.Unlock()
	if l.closed || l.h.ptr == nil {
		return ErrClosed
	}
	if len(dst) == 0 {
		return newError(ErrorInvalidUse, "live_audio", "output buffer must not be empty", nil)
	}
	err := callWithLastError("live_audio", func() C.roar_status {
		return C.roar_live_audio(l.h.ptr, (*C.float)(unsafe.Pointer(&dst[0])), C.size_t(len(dst)))
	})
	runtime.KeepAlive(l)
	runtime.KeepAlive(dst)
	return err
}

// Accept records the outcome of the current job returned by Next. Pass text ==
// nil when transcription failed. ms is the elapsed duration in milliseconds and
// route is the route that ran the job.
func (l *Live) Accept(text *string, language string, ms float64, route Route) error {
	if l == nil {
		return ErrClosed
	}
	l.workerMu.Lock()
	defer l.workerMu.Unlock()
	if l.closed || l.h.ptr == nil {
		return ErrClosed
	}
	var cText *C.char
	if text != nil {
		var err error
		cText, err = cStringChecked("live_accept", "text", *text)
		if err != nil {
			return err
		}
		defer C.free(unsafe.Pointer(cText))
	}
	cLang, err := cStringOptionalChecked("live_accept", "language", language)
	if err != nil {
		return err
	}
	if cLang != nil {
		defer C.free(unsafe.Pointer(cLang))
	}
	err = callWithLastError("live_accept", func() C.roar_status {
		return C.roar_live_accept(l.h.ptr, cText, cLang, C.double(ms), C.roar_route(route))
	})
	runtime.KeepAlive(l)
	return err
}

// Text returns the latest text state with owned copies of Committed, Partial,
// and Language.
func (l *Live) Text() (LiveUpdate, error) {
	if l == nil {
		return LiveUpdate{}, ErrClosed
	}
	l.workerMu.Lock()
	defer l.workerMu.Unlock()
	if l.closed || l.h.ptr == nil {
		return LiveUpdate{}, ErrClosed
	}
	var rawUpdate C.roar_live_update
	C.roar_live_update_init(&rawUpdate, C.sizeof_roar_live_update)
	err := callWithLastError("live_text", func() C.roar_status {
		return C.roar_live_text(l.h.ptr, &rawUpdate)
	})
	update := liveUpdateFromC(rawUpdate)
	runtime.KeepAlive(l)
	if err != nil {
		return LiveUpdate{}, err
	}
	return update, nil
}

// Close releases the native handle after waiting for any active Feed/Finish or
// Step/Next/Audio/Accept/Text call. Close is idempotent.
func (l *Live) Close() error {
	if l == nil {
		return nil
	}
	l.feedMu.Lock()
	l.workerMu.Lock()
	if !l.closed {
		l.closed = true
		l.cleanup.Stop()
		cleanupLive(l.h)
	}
	l.workerMu.Unlock()
	l.feedMu.Unlock()
	runtime.KeepAlive(l)
	return nil
}

func liveFedFromC(f C.roar_live_fed) LiveFed {
	return LiveFed{
		Level: float32(f.level),
		Muted: f.muted != 0,
		Ready: f.ready != 0,
	}
}

func liveUpdateFromC(u C.roar_live_update) LiveUpdate {
	var committed, partial, lang string
	if u.committed != nil {
		committed = C.GoString(u.committed)
	}
	if u.partial != nil {
		partial = C.GoString(u.partial)
	}
	if u.language != nil {
		lang = C.GoString(u.language)
	}
	return LiveUpdate{
		Committed: committed,
		Partial:   partial,
		Language:  lang,
		Changed:   u.changed != 0,
		Ran:       u.ran != 0,
		Done:      u.done != 0,
	}
}
