package roar

/*
#include "roar.h"
#include <stdlib.h>

extern int32_t roarGoTranscribeTrampoline(char *committed, char *partial, void *user);
extern void roarGoHardwareTrampoline(roar_hardware_event *event, void *user);

static int32_t roar_go_transcribe_cb(const char *committed, const char *partial, void *user) {
    return roarGoTranscribeTrampoline((char *)committed, (char *)partial, user);
}

static void roar_go_hardware_cb(const roar_hardware_event *event, void *user) {
    roarGoHardwareTrampoline((roar_hardware_event *)event, user);
}

static void roar_go_set_transcribe_listener(roar_transcribe_params *p, void *user) {
    p->listener = roar_go_transcribe_cb;
    p->listener_user = user;
}

static void roar_go_set_hw_listener(roar_engine *e, void *user) {
    roar_hardware_listener_set(e, roar_go_hardware_cb, user);
}

static void roar_go_clear_hw_listener(roar_engine *e) {
    roar_hardware_listener_set(e, NULL, NULL);
}
*/
import "C"

import (
	"context"
	"math"
	"os"
	"runtime"
	"sync"
	"sync/atomic"
	"unsafe"
)

// Integer-keyed callback tables so we never pass Go pointers into C memory.
var (
	transcribeCbMu   sync.Mutex
	transcribeCbNext uintptr = 1
	transcribeCbMap          = map[uintptr]TranscribeListener{}

	hwCbMu   sync.Mutex
	hwCbNext uintptr = 1
	hwCbMap          = map[uintptr]HardwareListener{}
)

func registerTranscribeListener(fn TranscribeListener) uintptr {
	transcribeCbMu.Lock()
	defer transcribeCbMu.Unlock()
	id := transcribeCbNext
	transcribeCbNext++
	transcribeCbMap[id] = fn
	return id
}

func unregisterTranscribeListener(id uintptr) {
	transcribeCbMu.Lock()
	delete(transcribeCbMap, id)
	transcribeCbMu.Unlock()
}

func registerHardwareListener(fn HardwareListener) uintptr {
	hwCbMu.Lock()
	defer hwCbMu.Unlock()
	id := hwCbNext
	hwCbNext++
	hwCbMap[id] = fn
	return id
}

func unregisterHardwareListener(id uintptr) {
	hwCbMu.Lock()
	delete(hwCbMap, id)
	hwCbMu.Unlock()
}

//export roarGoTranscribeTrampoline
func roarGoTranscribeTrampoline(committed, partial *C.char, user unsafe.Pointer) C.int32_t {
	defer func() {
		_ = recover()
	}()
	id := uintptr(user)
	transcribeCbMu.Lock()
	fn := transcribeCbMap[id]
	transcribeCbMu.Unlock()
	if fn == nil {
		return 1
	}
	var cStr, pStr string
	if committed != nil {
		cStr = C.GoString(committed)
	}
	if partial != nil {
		pStr = C.GoString(partial)
	}
	if fn(cStr, pStr) {
		return 1
	}
	return 0
}

//export roarGoHardwareTrampoline
func roarGoHardwareTrampoline(ev *C.roar_hardware_event, user unsafe.Pointer) {
	defer func() {
		_ = recover()
	}()
	if ev == nil {
		return
	}
	id := uintptr(user)
	hwCbMu.Lock()
	fn := hwCbMap[id]
	hwCbMu.Unlock()
	if fn == nil {
		return
	}
	fn(HardwareEvent{
		Type:     HardwareEventType(ev._type),
		Route:    Route(ev.route),
		Reason:   HardwareReason(ev.reason),
		Job:      int64(ev.job),
		WaitedMs: float64(ev.waited_ms),
	})
}

type engineHandle struct {
	ptr *C.roar_engine
}

func cleanupEngine(h *engineHandle) {
	if h.ptr != nil {
		C.roar_go_clear_hw_listener(h.ptr)
		C.roar_unload(h.ptr)
		h.ptr = nil
	}
}

// Engine wraps a loaded Roar speech model (Draft 7 shared engine contract).
//
// Cancel, YieldHardware, ResumeHardware, IsHardwareYielded, Route, and
// SetHardwareListener are safe from any goroutine. Close cancels any running
// job, waits for in-flight calls, clears the hardware listener, and frees the
// native engine.
type Engine struct {
	mu           sync.RWMutex
	closed       atomic.Bool
	h            *engineHandle
	hwID         uintptr
	hwMu         sync.Mutex
	strict       bool
	acceptsHints bool
	cleanup      runtime.Cleanup
}

// OpenModel loads a model returned by ModelStore.Ensure or ModelStore.Verify,
// carrying its Strict and Hints flags onto the Engine automatically.
func OpenModel(model *StoredModel, opts ...Options) (*Engine, error) {
	if model == nil || model.Path == "" {
		return nil, newError(ErrorInvalidUse, "open_model", "model and model path are required", nil)
	}
	if len(opts) > 1 {
		return nil, newError(ErrorInvalidUse, "open_model", "at most one Options value may be passed", nil)
	}
	var o Options
	if len(opts) == 0 {
		o = Options{
			Model:     model,
			ModelPath: model.Path,
			Route:     RouteAuto,
			Threads:   0,
		}
	} else {
		o = opts[0]
		o.Model = model
		if o.ModelPath == "" {
			o.ModelPath = model.Path
		}
	}
	return Load(o)
}

// Load loads a Roar GGUF model according to opts.
func Load(opts Options) (*Engine, error) {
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
		return nil, newError(ErrorInvalidUse, "load", "model_path is required", nil)
	}
	cModelPath, err := cStringChecked("load", "model_path", modelPath)
	if err != nil {
		return nil, err
	}
	defer C.free(unsafe.Pointer(cModelPath))

	cDSPDir, err := cStringOptionalChecked("load", "dsp_lib_dir", opts.DSPLibDir)
	if err != nil {
		return nil, err
	}
	if cDSPDir != nil {
		defer C.free(unsafe.Pointer(cDSPDir))
	}

	cCacheDir, err := cStringOptionalChecked("load", "pipeline_cache_dir", opts.PipelineCacheDir)
	if err != nil {
		return nil, err
	}
	if cCacheDir != nil {
		defer C.free(unsafe.Pointer(cCacheDir))
	}

	params := (*C.roar_options)(C.calloc(1, C.sizeof_roar_options))
	if params == nil {
		return nil, newError(ErrorOutOfMemory, "load", "calloc failed", nil)
	}
	defer C.free(unsafe.Pointer(params))

	C.roar_options_init(params, C.sizeof_roar_options)
	params.model_path = cModelPath
	params.route = C.int32_t(opts.Route)
	params.threads = C.int32_t(opts.Threads)
	if opts.LowPriority != nil {
		if *opts.LowPriority {
			params.low_priority = 1
		} else {
			params.low_priority = 0
		}
	}
	if opts.NoNPUWait {
		params.npu_wait_ms = 0
	} else if opts.NPUWaitMs > 0 {
		params.npu_wait_ms = C.int32_t(opts.NPUWaitMs)
	}
	params.dsp_lib_dir = cDSPDir
	params.pipeline_cache_dir = cCacheDir
	if opts.Strict != nil {
		if *opts.Strict {
			params.strict = 1
			strict = true
		} else {
			params.strict = 0
			strict = false
		}
	}
	if opts.DisableVulkan {
		params.disable_vulkan = 1
	}
	var skipRoutesMask int32
	for _, r := range opts.SkipRoutes {
		switch r {
		case RouteNPU, RouteGPU, RouteCPU:
			skipRoutesMask |= 1 << int32(r)
		case RouteAuto:
			return nil, newError(ErrorInvalidUse, "load", "skip_routes must not contain RouteAuto", nil)
		default:
			return nil, newError(ErrorInvalidUse, "load", "unknown route in skip_routes", nil)
		}
	}
	if opts.Route != RouteAuto {
		skipRoutesMask = 0
	} else if skipRoutesMask == ((1 << int32(RouteNPU)) | (1 << int32(RouteGPU)) | (1 << int32(RouteCPU))) {
		return nil, newError(ErrorInvalidUse, "load", "skip_routes cannot skip all routes under RouteAuto", nil)
	}
	params.skip_routes = C.int32_t(skipRoutesMask)

	var rawEng *C.roar_engine
	if err := callWithLastError("load", func() C.roar_status {
		return C.roar_load(params, &rawEng)
	}); err != nil {
		return nil, err
	}

	h := &engineHandle{ptr: rawEng}
	e := &Engine{
		h:            h,
		strict:       strict,
		acceptsHints: acceptsHints,
	}
	e.cleanup = runtime.AddCleanup(e, cleanupEngine, h)
	return e, nil
}

// VerifyModel checks that modelPath exists and is a valid GGUF model.
func VerifyModel(modelPath string) error {
	if err := checkABI(); err != nil {
		return err
	}
	if modelPath == "" {
		return newError(ErrorInvalidUse, "verify_model", "model path is required", nil)
	}
	cPath, err := cStringChecked("verify_model", "model", modelPath)
	if err != nil {
		return err
	}
	defer C.free(unsafe.Pointer(cPath))
	return callWithLastError("verify_model", func() C.roar_status {
		return C.roar_verify_model(cPath)
	})
}

// IsSupported reports whether route is supported on this machine.
func IsSupported(route Route, dspLibDir string) bool {
	var cDSP *C.char
	if dspLibDir != "" {
		var err error
		cDSP, err = cStringChecked("is_supported", "dsp_lib_dir", dspLibDir)
		if err != nil {
			return false
		}
		defer C.free(unsafe.Pointer(cDSP))
	}
	return C.roar_is_supported(C.roar_route(route), cDSP) != 0
}

// ModelInfo returns metadata describing the loaded model.
func (e *Engine) ModelInfo() (ModelInfo, error) {
	if e == nil {
		return ModelInfo{}, ErrClosed
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() || e.h.ptr == nil {
		return ModelInfo{}, ErrClosed
	}
	info := (*C.roar_model_info)(C.calloc(1, C.sizeof_roar_model_info))
	if info == nil {
		return ModelInfo{}, newError(ErrorOutOfMemory, "model_info", "calloc failed", nil)
	}
	defer C.free(unsafe.Pointer(info))
	C.roar_model_info_init(info, C.sizeof_roar_model_info)
	if err := callWithLastError("model_info", func() C.roar_status {
		return C.roar_get_model_info(e.h.ptr, info)
	}); err != nil {
		return ModelInfo{}, err
	}
	runtime.KeepAlive(e)
	return modelInfoFromC(info), nil
}

// Route returns the compute route the next job will try first.
func (e *Engine) Route() Route {
	if e == nil {
		return RouteCPU
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() || e.h.ptr == nil {
		return RouteCPU
	}
	r := Route(C.roar_active_route(e.h.ptr))
	runtime.KeepAlive(e)
	return r
}

// Strict reports whether this engine's model requires stricter speech detection.
func (e *Engine) Strict() bool {
	if e == nil {
		return false
	}
	return e.strict
}

// AcceptsHints reports whether this engine's model accepts prompt or phrase-boost hints.
func (e *Engine) AcceptsHints() bool {
	if e == nil {
		return false
	}
	return e.acceptsHints
}

// Cancel cancels job (or the currently running job when job == CurrentJob).
// Safe from any goroutine and safe when idle.
func (e *Engine) Cancel(job int64) {
	if e == nil {
		return
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() || e.h.ptr == nil {
		return
	}
	C.roar_cancel(e.h.ptr, C.int64_t(job))
	runtime.KeepAlive(e)
}

// YieldHardware requests that the engine pause at the next safe point and release
// NPU/GPU. Returns (true, nil) when free, or (false, nil) if timeoutMs elapsed
// (the request stays in force).
func (e *Engine) YieldHardware(timeoutMs int) (bool, error) {
	if e == nil {
		return false, ErrClosed
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() || e.h.ptr == nil {
		return false, ErrClosed
	}
	err := callWithLastError("yield", func() C.roar_status {
		return C.roar_yield(e.h.ptr, C.int32_t(timeoutMs))
	})
	runtime.KeepAlive(e)
	if err == nil {
		return true, nil
	}
	var re *Error
	if errorsAsError(err, &re) && re.Kind == ErrorTimeout {
		return false, nil
	}
	return false, err
}

func errorsAsError(err error, target **Error) bool {
	re, ok := err.(*Error)
	if ok {
		*target = re
	}
	return ok
}

// ResumeHardware resumes hardware use after YieldHardware. Never blocks.
func (e *Engine) ResumeHardware() error {
	if e == nil {
		return ErrClosed
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() || e.h.ptr == nil {
		return ErrClosed
	}
	err := callWithLastError("resume", func() C.roar_status {
		return C.roar_resume(e.h.ptr)
	})
	runtime.KeepAlive(e)
	return err
}

// IsHardwareYielded reports whether hardware is currently yielded.
func (e *Engine) IsHardwareYielded() bool {
	if e == nil {
		return false
	}
	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() || e.h.ptr == nil {
		return false
	}
	y := C.roar_is_hardware_yielded(e.h.ptr) != 0
	runtime.KeepAlive(e)
	return y
}

// SetHardwareListener installs or clears the hardware lifecycle listener.
// Safe from any goroutine, including from inside the listener callback.
func (e *Engine) SetHardwareListener(fn HardwareListener) {
	if e == nil {
		return
	}
	var newID uintptr
	if fn != nil {
		newID = registerHardwareListener(fn)
	}
	// Never hold e.hwMu across the native call so a callback invoking
	// SetHardwareListener or Close cannot deadlock.
	e.mu.RLock()
	if e.closed.Load() || e.h.ptr == nil {
		e.mu.RUnlock()
		if newID != 0 {
			unregisterHardwareListener(newID)
		}
		return
	}
	if newID == 0 {
		C.roar_go_clear_hw_listener(e.h.ptr)
	} else {
		C.roar_go_set_hw_listener(e.h.ptr, unsafe.Pointer(newID))
	}
	e.mu.RUnlock()

	e.hwMu.Lock()
	if e.closed.Load() {
		e.hwMu.Unlock()
		if newID != 0 {
			unregisterHardwareListener(newID)
		}
		return
	}
	oldID := e.hwID
	e.hwID = newID
	e.hwMu.Unlock()
	if oldID != 0 {
		unregisterHardwareListener(oldID)
	}
	runtime.KeepAlive(e)
}

// Close cancels any active job, waits for in-flight calls to finish, clears
// the hardware listener, and unloads the native engine. Idempotent.
// Must not be called from inside a TranscribeListener callback on the same
// goroutine (Transcribe holds e.mu.RLock).
func (e *Engine) Close() error {
	if e == nil {
		return nil
	}
	if e.closed.Swap(true) {
		return nil
	}
	// Cancel any running job before acquiring write lock.
	e.mu.RLock()
	if e.h.ptr != nil {
		C.roar_cancel(e.h.ptr, C.int64_t(CurrentJob))
	}
	e.mu.RUnlock()

	e.mu.Lock()
	e.cleanup.Stop()
	cleanupEngine(e.h)
	e.mu.Unlock()

	e.hwMu.Lock()
	if e.hwID != 0 {
		unregisterHardwareListener(e.hwID)
		e.hwID = 0
	}
	e.hwMu.Unlock()

	runtime.KeepAlive(e)
	return nil
}

// TranscribeFile reads a 16 kHz mono WAV file and transcribes it.
func (e *Engine) TranscribeFile(ctx context.Context, wavPath string, opts *TranscribeOptions) (*TranscribeResult, error) {
	if e == nil || e.closed.Load() {
		return nil, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, newError(ErrorCancelled, "transcribe_file", "cancelled before start", err)
	}
	if wavPath == "" {
		return nil, newError(ErrorInvalidUse, "transcribe_file", "wav path is required", nil)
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
	var callOpts *TranscribeOptions
	if opts != nil {
		cp := *opts
		if !e.acceptsHints {
			cp.Hints = ""
		}
		if cp.Strict == nil {
			s := e.strict
			cp.Strict = &s
		}
		callOpts = &cp
	} else {
		s := e.strict
		callOpts = &TranscribeOptions{Strict: &s}
	}
	return e.Transcribe(ctx, samples, callOpts)
}

// Transcribe transcribes 16 kHz mono float32 audio of any length.
//
// If ctx has a Done channel, cancellation calls Engine.Cancel(job).
// Passing a nil opts allocates a fresh job ID and uses engine defaults.
func (e *Engine) Transcribe(ctx context.Context, samples []float32, opts *TranscribeOptions) (*TranscribeResult, error) {
	if e == nil || e.closed.Load() {
		return nil, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, newError(ErrorCancelled, "transcribe", "cancelled before start", err)
	}
	if len(samples) == 0 || len(samples) > math.MaxInt32 {
		return nil, newError(ErrorInvalidUse, "transcribe", "samples must be non-empty and within int32 length", nil)
	}

	var hints, language string
	var strict *bool
	var job int64
	var listener TranscribeListener
	if opts != nil {
		if err := validateNoNUL("transcribe", "hints", opts.Hints); err != nil {
			return nil, err
		}
		if err := validateNoNUL("transcribe", "language", opts.Language); err != nil {
			return nil, err
		}
		hints = opts.Hints
		language = opts.Language
		strict = opts.Strict
		job = opts.Job
		listener = opts.Listener
	}
	if job == 0 {
		job = NextJob()
	}

	e.mu.RLock()
	defer e.mu.RUnlock()
	if e.closed.Load() || e.h.ptr == nil {
		return nil, ErrClosed
	}

	tp := (*C.roar_transcribe_params)(C.calloc(1, C.sizeof_roar_transcribe_params))
	if tp == nil {
		return nil, newError(ErrorOutOfMemory, "transcribe", "calloc failed", nil)
	}
	defer C.free(unsafe.Pointer(tp))
	C.roar_transcribe_params_init(tp, C.sizeof_roar_transcribe_params)

	tp.samples = (*C.float)(unsafe.Pointer(&samples[0]))
	tp.sample_count = C.size_t(len(samples))
	tp.job = C.int64_t(job)
	if strict != nil {
		if *strict {
			tp.strict = 1
		} else {
			tp.strict = 0
		}
	}
	if hints != "" {
		cHints := C.CString(hints)
		defer C.free(unsafe.Pointer(cHints))
		tp.hints = cHints
	}
	if language != "" {
		cLang := C.CString(language)
		defer C.free(unsafe.Pointer(cLang))
		tp.language = cLang
	}

	var cbID uintptr
	if listener != nil {
		cbID = registerTranscribeListener(listener)
		defer unregisterTranscribeListener(cbID)
		C.roar_go_set_transcribe_listener(tp, unsafe.Pointer(cbID))
	}

	var stopWatch chan struct{}
	var watchDone chan struct{}
	if ctx.Done() != nil {
		stopWatch = make(chan struct{})
		watchDone = make(chan struct{})
		engPtr := e.h.ptr
		go func() {
			defer close(watchDone)
			select {
			case <-ctx.Done():
				C.roar_cancel(engPtr, C.int64_t(job))
			case <-stopWatch:
			}
		}()
	}

	var rawRes C.roar_result
	C.roar_result_init(&rawRes, C.sizeof_roar_result)
	defer C.roar_result_free(&rawRes)

	err := callWithLastError("transcribe", func() C.roar_status {
		return C.roar_transcribe(e.h.ptr, tp, &rawRes)
	})

	if stopWatch != nil {
		close(stopWatch)
		<-watchDone
	}

	runtime.KeepAlive(e)
	runtime.KeepAlive(samples)

	if err != nil {
		var re *Error
		if errorsAsError(err, &re) && re.Kind == ErrorCancelled && ctx.Err() != nil {
			return nil, newError(ErrorCancelled, "transcribe", re.Detail, ctx.Err())
		}
		return nil, err
	}

	res := &TranscribeResult{
		Job:            int64(rawRes.job),
		Route:          Route(rawRes.route),
		FellBack:       rawRes.fell_back != 0,
		FallbackReason: HardwareReason(rawRes.fallback_reason),
		HardwareWaitMs: float64(rawRes.hardware_wait_ms),
		FirstOutputMs:  float64(rawRes.first_output_ms),
		TotalMs:        float64(rawRes.total_ms),
		Stopped:        rawRes.stopped != 0,
		AudioMs:        int64(rawRes.audio_ms),
		MelMs:          float64(rawRes.mel_ms),
		EncodeMs:       float64(rawRes.encode_ms),
		DecodeMs:       float64(rawRes.decode_ms),
		SwapMs:         float64(rawRes.swap_ms),
	}
	if rawRes.text != nil {
		res.Text = C.GoString(rawRes.text)
	}
	if rawRes.language != nil {
		res.Language = C.GoString(rawRes.language)
	}
	if rawRes.route_detail != nil {
		res.RouteDetail = C.GoString(rawRes.route_detail)
	}
	return res, nil
}
