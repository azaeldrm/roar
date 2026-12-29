package roar

/*
#include "roar.h"
#include <stdlib.h>
*/
import "C"

import (
	"context"
	"math"
	"os"
	"runtime"
	"sync/atomic"
	"unsafe"
)

type engineHandle struct {
	ptr *C.roar_engine
}

func cleanupEngine(h *engineHandle) {
	if h.ptr != nil {
		C.roar_engine_free(h.ptr)
		h.ptr = nil
	}
}

// Engine wraps a loaded Roar transcription model.
//
// Calls to Transcribe, TranscribeLong, and TranscribeFile are serialized by an
// internal context-aware mutex so multiple goroutines may safely share one Engine.
// Close waits for any in-flight transcription to finish, frees the native
// engine, and is idempotent. Calls after Close return ErrClosed.
type Engine struct {
	sem            chan struct{}
	closed         atomic.Bool
	h              *engineHandle
	backend        Backend
	decoderBackend Backend
	strict         bool
	acceptsHints   bool
	cleanup        runtime.Cleanup
}

var nextCallJob atomic.Int64

// OpenModel loads a model returned by ModelStore.Ensure or ModelStore.Verify,
// carrying its Strict and Hints flags onto the Engine automatically.
//
// With no opts argument, OpenModel uses BackendAuto and ThreadsFor(nil, runtime.NumCPU()).
// With one EngineOptions argument, ModelPath defaults to model.Path and zero Threads
// defaults to ThreadsFor(nil, runtime.NumCPU()).
func OpenModel(model *StoredModel, opts ...EngineOptions) (*Engine, error) {
	if model == nil || model.Path == "" {
		return nil, &Error{Status: StatusInvalidArg, Op: "open_model", Detail: "model and model path are required"}
	}
	if len(opts) > 1 {
		return nil, &Error{Status: StatusInvalidArg, Op: "open_model", Detail: "at most one EngineOptions value may be passed"}
	}
	var o EngineOptions
	if len(opts) == 0 {
		o = EngineOptions{
			Model:     model,
			ModelPath: model.Path,
			Backend:   BackendAuto,
			Threads:   ThreadsFor(nil, runtime.NumCPU()),
		}
	} else {
		o = opts[0]
		o.Model = model
		if o.ModelPath == "" {
			o.ModelPath = model.Path
		}
		if o.Threads == 0 {
			o.Threads = ThreadsFor(nil, runtime.NumCPU())
		}
	}
	return Open(o)
}

// Open loads a Roar GGUF model according to opts.
// If opts.Model is set, its Path is used when opts.ModelPath is empty, and its
// Strict and Hints metadata are carried onto the Engine for TranscribeFile and Session.
// Otherwise Strict defaults to false and AcceptsHints defaults to true.
func Open(opts EngineOptions) (*Engine, error) {
	if err := checkABI(); err != nil {
		return nil, err
	}
	modelPath := opts.ModelPath
	strict := false
	acceptsHints := true
	if opts.Model != nil {
		if modelPath == "" {
			modelPath = opts.Model.Path
		}
		strict = opts.Model.Strict
		acceptsHints = opts.Model.Hints
	}
	if modelPath == "" {
		return nil, &Error{Status: StatusInvalidArg, Op: "open", Detail: "model_path is required"}
	}
	cModelPath, err := cStringChecked("open", "model_path", modelPath)
	if err != nil {
		return nil, err
	}
	defer C.free(unsafe.Pointer(cModelPath))

	cDSPDir, err := cStringOptionalChecked("open", "dsp_lib_dir", opts.DSPLibDir)
	if err != nil {
		return nil, err
	}
	if cDSPDir != nil {
		defer C.free(unsafe.Pointer(cDSPDir))
	}

	cCacheDir, err := cStringOptionalChecked("open", "pipeline_cache_dir", opts.PipelineCacheDir)
	if err != nil {
		return nil, err
	}
	if cCacheDir != nil {
		defer C.free(unsafe.Pointer(cCacheDir))
	}

	// roar_engine_params holds C pointers, so it lives in C memory.
	params := (*C.roar_engine_params)(C.calloc(1, C.sizeof_roar_engine_params))
	if params == nil {
		return nil, &Error{Status: StatusOOM, Op: "open"}
	}
	defer C.free(unsafe.Pointer(params))

	C.roar_engine_params_init_sized(params, C.sizeof_roar_engine_params)
	params.model_path = cModelPath
	params.backend = C.int32_t(opts.Backend)
	if opts.Threads != 0 {
		params.threads = C.int32_t(opts.Threads)
	}
	params.decoder_backend = C.int32_t(opts.DecoderBackend)
	params.dsp_lib_dir = cDSPDir
	params.pipeline_cache_dir = cCacheDir
	if opts.LowPriority {
		params.low_priority = 1
	}

	var rawEng *C.roar_engine
	var detail *C.char
	st := C.roar_engine_load(params, &rawEng, &detail)
	if st != C.ROAR_OK {
		detailStr := ""
		if detail != nil {
			detailStr = C.GoString(detail)
		}
		return nil, statusError("open", st, detailStr)
	}

	h := &engineHandle{ptr: rawEng}
	e := &Engine{
		sem:            make(chan struct{}, 1),
		h:              h,
		backend:        Backend(C.roar_engine_backend(rawEng)),
		decoderBackend: Backend(C.roar_engine_decoder_backend(rawEng)),
		strict:         strict,
		acceptsHints:   acceptsHints,
	}
	e.cleanup = runtime.AddCleanup(e, cleanupEngine, h)
	return e, nil
}

// Backend returns the encoder backend actually loaded for this engine.
func (e *Engine) Backend() Backend {
	if e == nil {
		return BackendCPU
	}
	return e.backend
}

// DecoderBackend returns the decoder backend actually loaded for this engine.
func (e *Engine) DecoderBackend() Backend {
	if e == nil {
		return BackendCPU
	}
	return e.decoderBackend
}

// Strict reports whether this engine's model requires stricter speech detection
// (a continuous voiced stretch to avoid hallucinated words on silence).
// Carried automatically from ModelStore models; defaults to false when opened by path.
func (e *Engine) Strict() bool {
	if e == nil {
		return false
	}
	return e.strict
}

// AcceptsHints reports whether this engine's model accepts prompt or phrase-boost hints.
// Carried automatically from ModelStore models; defaults to true when opened by path.
func (e *Engine) AcceptsHints() bool {
	if e == nil {
		return false
	}
	return e.acceptsHints
}

func (e *Engine) lock() {
	e.sem <- struct{}{}
}

func (e *Engine) unlock() {
	<-e.sem
}

func (e *Engine) lockContext(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	select {
	case e.sem <- struct{}{}:
		if err := ctx.Err(); err != nil {
			<-e.sem
			return err
		}
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

// Close waits for any running transcription to complete and frees the native
// engine. Close is idempotent.
func (e *Engine) Close() error {
	if e == nil {
		return nil
	}
	e.lock()
	defer e.unlock()
	if e.closed.Load() {
		return nil
	}
	e.closed.Store(true)
	e.cleanup.Stop()
	cleanupEngine(e.h)
	runtime.KeepAlive(e)
	return nil
}

// Transcribe transcribes a single piece of 16 kHz mono float32 audio (at most
// MaxPieceSamples = 30 s). Audio longer than 30 s is accepted with status ok
// but silently loses speech past the single-piece window; use TranscribeLong or
// TranscribeFile for recordings over 30 s.
func (e *Engine) Transcribe(ctx context.Context, samples []float32, opts *RunOptions) (*Transcript, error) {
	return e.run(ctx, "transcribe", samples, false, false, opts)
}

// TranscribeLong splits and transcribes a 16 kHz mono float32 recording of any
// length, carrying detected language across pieces and merging their texts.
//
// strict enables stricter speech detection requiring a continuous voiced stretch
// so models that hallucinate words on silence (such as Cohere models) stay quiet;
// match the model's catalog ModelInfo.Strict flag (false for Whisper and Parakeet, true for Cohere).
func (e *Engine) TranscribeLong(ctx context.Context, samples []float32, strict bool, opts *RunOptions) (*Transcript, error) {
	return e.run(ctx, "transcribe_long", samples, true, strict, opts)
}

// TranscribeFile reads a 16 kHz mono WAV file and transcribes it using the
// engine's model metadata (Strict and AcceptsHints). Recordings up to 30 s run
// as a single piece; longer recordings automatically use TranscribeLong with
// e.Strict(). Hints in opts are dropped when !e.AcceptsHints().
func (e *Engine) TranscribeFile(ctx context.Context, wavPath string, opts *RunOptions) (*Transcript, error) {
	if e == nil || e.closed.Load() {
		return nil, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, &Error{
			Status: StatusCancelled,
			Op:     "transcribe_file",
			Detail: "cancelled before start",
			Cause:  err,
		}
	}
	if wavPath == "" {
		return nil, &Error{Status: StatusInvalidArg, Op: "transcribe_file", Detail: "wav path is required"}
	}
	if err := validateNoNUL("transcribe_file", "wav_path", wavPath); err != nil {
		return nil, err
	}
	wavBytes, err := os.ReadFile(wavPath)
	if err != nil {
		return nil, err
	}
	samples, err := DecodeWAV(wavBytes)
	if err != nil {
		return nil, err
	}
	var runOpts *RunOptions
	if opts != nil {
		cp := *opts
		if err := validateNoNUL("transcribe_file", "hints", cp.Hints); err != nil {
			return nil, err
		}
		if !e.acceptsHints {
			cp.Hints = ""
		}
		runOpts = &cp
	}
	if len(samples) <= MaxPieceSamples {
		return e.Transcribe(ctx, samples, runOpts)
	}
	return e.TranscribeLong(ctx, samples, e.strict, runOpts)
}

func (e *Engine) run(ctx context.Context, op string, samples []float32, long bool, strict bool, opts *RunOptions) (*Transcript, error) {
	if e == nil || e.closed.Load() {
		return nil, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}

	var hints, language string
	var userCanceller *Canceller
	var userJob int64
	if opts != nil {
		if err := validateNoNUL(op, "hints", opts.Hints); err != nil {
			return nil, err
		}
		if err := validateNoNUL(op, "language", opts.Language); err != nil {
			return nil, err
		}
		if opts.Canceller != nil && opts.Job == 0 {
			return nil, &Error{Status: StatusInvalidArg, Op: op, Detail: "job must be non-zero when Canceller is set"}
		}
		hints = opts.Hints
		language = opts.Language
		userCanceller = opts.Canceller
		userJob = opts.Job
	}

	if len(samples) == 0 || len(samples) > math.MaxInt32 {
		return nil, &Error{Status: StatusInvalidArg, Op: op, Detail: "samples must be non-empty and within int32 length"}
	}

	// A context already done never enters C.
	if err := ctx.Err(); err != nil {
		return nil, &Error{
			Status: StatusCancelled,
			Op:     op,
			Detail: "cancelled before start",
			Cause:  err,
		}
	}

	// Waiting for the engine mutex respects ctx.
	if err := e.lockContext(ctx); err != nil {
		return nil, &Error{
			Status: StatusCancelled,
			Op:     op,
			Detail: "cancelled while waiting for engine",
			Cause:  err,
		}
	}
	defer e.unlock()

	if e.closed.Load() || e.h.ptr == nil {
		return nil, ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, &Error{
			Status: StatusCancelled,
			Op:     op,
			Detail: "cancelled before start",
			Cause:  err,
		}
	}

	// roar_run_params holds C pointers, so it lives in C memory.
	rp := (*C.roar_run_params)(C.calloc(1, C.sizeof_roar_run_params))
	if rp == nil {
		return nil, &Error{Status: StatusOOM, Op: op}
	}
	defer C.free(unsafe.Pointer(rp))
	C.roar_run_params_init(rp)

	if hints != "" {
		cHints := C.CString(hints)
		defer C.free(unsafe.Pointer(cHints))
		rp.hints = cHints
	}
	if language != "" {
		cLang := C.CString(language)
		defer C.free(unsafe.Pointer(cLang))
		rp.language = cLang
	}

	var rawCanc *C.roar_canceller
	var callJob C.int64_t
	var ownCanc bool
	var releaseUserCanc func()

	if userCanceller != nil {
		var err error
		rawCanc, releaseUserCanc, err = userCanceller.acquire()
		if err != nil {
			return nil, err
		}
		callJob = C.int64_t(userJob)
		rp.canceller = rawCanc
		rp.job = callJob
	} else if ctx.Done() != nil {
		rawCanc = C.roar_canceller_create()
		if rawCanc == nil {
			return nil, &Error{Status: StatusOOM, Op: op}
		}
		ownCanc = true
		j := nextCallJob.Add(1)
		if j == 0 {
			j = nextCallJob.Add(1)
		}
		callJob = C.int64_t(j)
		rp.canceller = rawCanc
		rp.job = callJob
	}

	var stopWatch chan struct{}
	var watchDone chan struct{}
	if ctx.Done() != nil && rawCanc != nil {
		stopWatch = make(chan struct{})
		watchDone = make(chan struct{})
		canc := rawCanc
		job := callJob
		go func() {
			defer close(watchDone)
			select {
			case <-ctx.Done():
				C.roar_cancel(canc, job)
			case <-stopWatch:
			}
		}()
	}

	samplePtr := (*C.float)(unsafe.Pointer(&samples[0]))
	var rawRes *C.roar_result
	var st C.roar_status
	if long {
		strictFlag := C.int32_t(0)
		if strict {
			strictFlag = 1
		}
		st = C.roar_transcribe_long(e.h.ptr, samplePtr, C.size_t(len(samples)), strictFlag, rp, &rawRes)
	} else {
		st = C.roar_transcribe(e.h.ptr, samplePtr, C.size_t(len(samples)), rp, &rawRes)
	}

	// Always stop and join the watcher BEFORE freeing or releasing the canceller.
	if stopWatch != nil {
		close(stopWatch)
		<-watchDone
	}
	if ownCanc && rawCanc != nil {
		C.roar_canceller_free(rawCanc)
	}
	if releaseUserCanc != nil {
		releaseUserCanc()
	}

	runtime.KeepAlive(e)
	runtime.KeepAlive(samples)

	if rawRes != nil {
		defer C.roar_result_free(rawRes)
	}

	var detail string
	var languageOut string
	var timings Timings
	if rawRes != nil {
		if p := C.roar_result_detail(rawRes); p != nil {
			detail = C.GoString(p)
		}
		if p := C.roar_result_language(rawRes); p != nil {
			languageOut = C.GoString(p)
		}
		tm := C.roar_result_timings(rawRes)
		timings = Timings{
			MelMs:    float64(tm.mel_ms),
			EncodeMs: float64(tm.encode_ms),
			DecodeMs: float64(tm.decode_ms),
			TotalMs:  float64(tm.total_ms),
		}
	}

	// If the run finished before cancel took effect, return the transcript.
	if st == C.ROAR_OK {
		var text string
		if rawRes != nil {
			if p := C.roar_result_text(rawRes); p != nil {
				text = C.GoString(p)
			}
		}
		return &Transcript{
			Text:     text,
			Language: languageOut,
			Detail:   detail,
			Timings:  timings,
		}, nil
	}

	if st == C.ROAR_ERR_CANCELLED {
		return nil, &Error{
			Status: StatusCancelled,
			Op:     op,
			Detail: detail,
			Cause:  ctx.Err(),
		}
	}

	return nil, statusError(op, st, detail)
}
