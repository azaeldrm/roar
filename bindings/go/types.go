package roar

/*
#include "roar.h"
*/
import "C"

import "fmt"

// CurrentJob targets the currently running job when passed to Engine.Cancel.
const CurrentJob int64 = 0

// NextJob returns a monotonic job counter starting at 1, staying below 2^53. Thread-safe.
func NextJob() int64 {
	return int64(C.roar_next_job())
}

// Route selects the compute route for an engine (Draft 7 shared engine contract).
type Route int32

const (
	RouteAuto Route = C.ROAR_ROUTE_AUTO
	RouteNPU  Route = C.ROAR_ROUTE_NPU
	RouteGPU  Route = C.ROAR_ROUTE_GPU
	RouteCPU  Route = C.ROAR_ROUTE_CPU
)

func (r Route) String() string {
	switch r {
	case RouteAuto:
		return "auto"
	case RouteNPU:
		return "npu"
	case RouteGPU:
		return "gpu"
	case RouteCPU:
		return "cpu"
	default:
		return fmt.Sprintf("route(%d)", int32(r))
	}
}

// HardwareEventType mirrors C roar_hardware_event_type.
type HardwareEventType int32

const (
	EventYielded    HardwareEventType = C.ROAR_EVENT_YIELDED
	EventResumed    HardwareEventType = C.ROAR_EVENT_RESUMED
	EventWaiting    HardwareEventType = C.ROAR_EVENT_WAITING
	EventFellBack   HardwareEventType = C.ROAR_EVENT_FELL_BACK
	EventReturned   HardwareEventType = C.ROAR_EVENT_RETURNED
	EventNPUDropped HardwareEventType = C.ROAR_EVENT_NPU_DROPPED
)

func (t HardwareEventType) String() string {
	switch t {
	case EventYielded:
		return "YIELDED"
	case EventResumed:
		return "RESUMED"
	case EventWaiting:
		return "WAITING"
	case EventFellBack:
		return "FELL_BACK"
	case EventReturned:
		return "RETURNED"
	case EventNPUDropped:
		return "NPU_DROPPED"
	default:
		return fmt.Sprintf("event(%d)", int32(t))
	}
}

// HardwareReason mirrors C roar_hardware_reason.
type HardwareReason int32

const (
	ReasonNone         HardwareReason = C.ROAR_REASON_NONE
	ReasonNPUBusy      HardwareReason = C.ROAR_REASON_NPU_BUSY
	ReasonNPUFailed    HardwareReason = C.ROAR_REASON_NPU_FAILED
	ReasonNotSupported HardwareReason = C.ROAR_REASON_NOT_SUPPORTED
	ReasonAppRequest   HardwareReason = C.ROAR_REASON_APP_REQUEST
)

func (r HardwareReason) String() string {
	switch r {
	case ReasonNone:
		return "NONE"
	case ReasonNPUBusy:
		return "NPU_BUSY"
	case ReasonNPUFailed:
		return "NPU_FAILED"
	case ReasonNotSupported:
		return "NOT_SUPPORTED"
	case ReasonAppRequest:
		return "APP_REQUEST"
	default:
		return fmt.Sprintf("reason(%d)", int32(r))
	}
}

// HardwareEvent reports a hardware lifecycle transition from Engine.SetHardwareListener.
type HardwareEvent struct {
	Type     HardwareEventType
	Route    Route
	Reason   HardwareReason
	Job      int64
	WaitedMs float64
}

// HardwareListener receives hardware lifecycle events. Never called with spoken text.
type HardwareListener func(event HardwareEvent)

// TranscribeListener receives (committed, partial) updates during Engine.Transcribe.
// Return true to continue, or false to stop normally (result.Stopped == true).
type TranscribeListener func(committed, partial string) bool

// CutReason describes why the chunker or splitter ended a piece.
type CutReason int32

const (
	CutPause CutReason = C.ROAR_CUT_PAUSE
	CutEdge  CutReason = C.ROAR_CUT_EDGE
	CutStop  CutReason = C.ROAR_CUT_STOP
)

func (r CutReason) String() string {
	switch r {
	case CutPause:
		return "pause"
	case CutEdge:
		return "edge"
	case CutStop:
		return "stop"
	default:
		return fmt.Sprintf("cut_reason(%d)", int32(r))
	}
}

// FinishKind describes how a live chunker recording ended.
type FinishKind int32

const (
	FinishSilent   FinishKind = C.ROAR_FINISH_SILENT
	FinishSingle   FinishKind = C.ROAR_FINISH_SINGLE
	FinishStreamed FinishKind = C.ROAR_FINISH_STREAMED
)

func (k FinishKind) String() string {
	switch k {
	case FinishSilent:
		return "silent"
	case FinishSingle:
		return "single"
	case FinishStreamed:
		return "streamed"
	default:
		return fmt.Sprintf("finish_kind(%d)", int32(k))
	}
}

// ModelInfo describes a catalog entry or loaded model.
type ModelInfo struct {
	ID          string
	Name        string
	Family      string
	License     string
	MemoryBytes int64
	FileName    string
	Size        uint64
	SHA256      string
	URL         string
	GPU         bool
	Hints       bool
	Strict      bool
	NPU         bool
}

// Piece identifies one audio slice [Start, End) to transcribe.
type Piece struct {
	Index      int
	Start      int
	End        int
	HasOverlap bool
	Reason     CutReason
}

// SplitPiece pairs a Piece descriptor with its float32 PCM audio slice.
type SplitPiece struct {
	Piece Piece
	Audio []float32
}

// ChunkerOptions configures live audio chunking. Use DefaultChunkerOptions to
// obtain the library defaults before overriding individual fields.
type ChunkerOptions struct {
	Rate              int
	MinMs             int
	MaxMs             int
	PauseMs           int
	FallbackWindowMs  int
	FallbackOverlapMs int
	VoiceRMS          float64
}

// Block describes one live microphone block processed by Chunker.Capture.
type Block struct {
	RMS      float64
	Level    float32
	Muted    bool
	HasPiece bool
	Piece    Piece
}

// Finish summarizes the end of a live recording processed by Chunker.Finish.
type Finish struct {
	Kind    FinishKind
	Start   int
	End     int
	HasTail bool
	Tail    Piece
	AudioMs int64
}

// Timings holds per-stage execution durations in milliseconds.
type Timings struct {
	MelMs    float64
	EncodeMs float64
	DecodeMs float64
	TotalMs  float64
}

// TranscribeResult is the output of Engine.Transcribe or Engine.TranscribeFile.
//
// String and GoString redact Text so formatting never leaks spoken words into logs.
type TranscribeResult struct {
	Job            int64
	Route          Route
	FellBack       bool
	FallbackReason HardwareReason
	HardwareWaitMs float64
	FirstOutputMs  float64
	TotalMs        float64
	Stopped        bool
	Text           string
	Language       string
	RouteDetail    string
	AudioMs        int64
	MelMs          float64
	EncodeMs       float64
	DecodeMs       float64
	SwapMs         float64
}

// Timings returns the per-stage timing breakdown for this result.
func (r TranscribeResult) Timings() Timings {
	return Timings{
		MelMs:    r.MelMs,
		EncodeMs: r.EncodeMs,
		DecodeMs: r.DecodeMs,
		TotalMs:  r.TotalMs,
	}
}

// String formats metadata only and never includes spoken words.
func (r TranscribeResult) String() string {
	return fmt.Sprintf("TranscribeResult{job:%d, route:%s, detail:%q, fellBack:%t, stopped:%t, textBytes:%d, language:%q, totalMs:%.1f}",
		r.Job, r.Route, r.RouteDetail, r.FellBack, r.Stopped, len(r.Text), r.Language, r.TotalMs)
}

// GoString formats metadata only so %#v never includes spoken words.
func (r TranscribeResult) GoString() string {
	return fmt.Sprintf("roar.TranscribeResult{Job:%d, Route:%s, RouteDetail:%q, FellBack:%t, Stopped:%t, Text:<redacted %d bytes>, Language:%q, TotalMs:%.1f}",
		r.Job, r.Route, r.RouteDetail, r.FellBack, r.Stopped, len(r.Text), r.Language, r.TotalMs)
}

// Options configures Engine loading in Load and OpenModel.
type Options struct {
	// Model is an optional model returned by ModelStore.Ensure or ModelStore.Verify.
	Model *StoredModel
	// ModelPath is the path to the GGUF model file (optional when Model is set).
	ModelPath string
	// Route selects the compute route (default RouteAuto).
	Route Route
	// Threads is the CPU thread count (0: engine picks).
	Threads int
	// LowPriority requests low GPU priority (default true when nil).
	LowPriority *bool
	// NPUWaitMs is how long a job waits for a busy NPU (0 uses default 250 ms unless NoNPUWait is true).
	NPUWaitMs int
	// NoNPUWait disables waiting for a busy NPU by passing npu_wait_ms = 0 explicitly.
	NoNPUWait bool
	// DSPLibDir is an optional path to libroar_dsp_skel_v*.so.
	DSPLibDir string
	// PipelineCacheDir is an optional directory for the Vulkan pipeline cache.
	PipelineCacheDir string
	// Strict overrides the engine default strict speech gating (nil: auto from model/catalog).
	Strict *bool
	// DisableVulkan disables Vulkan GPU acceleration (crash guard).
	DisableVulkan bool
	// SkipRoutes lists concrete routes to skip when Route is RouteAuto (ignored for fixed routes).
	SkipRoutes []Route
}

// TranscribeOptions configures a single transcription call.
type TranscribeOptions struct {
	// Job is the job identifier (0 allocates one via NextJob()).
	Job int64
	// Hints is a ", "-separated list of prompt or phrase-boost terms (most important last).
	Hints string
	// Language is an optional short language code (empty auto-detects).
	Language string
	// Strict overrides strict speech detection for this call (nil: engine default).
	Strict *bool
	// Listener optionally receives progress updates; returning false stops early.
	Listener TranscribeListener
}

// String formats metadata only and never includes hint words.
func (o TranscribeOptions) String() string {
	return fmt.Sprintf("TranscribeOptions{job:%d, hasHints:%t, hintsBytes:%d, language:%q, hasStrict:%t}",
		o.Job, o.Hints != "", len(o.Hints), o.Language, o.Strict != nil)
}

// GoString formats metadata only so %#v never includes hint words.
func (o TranscribeOptions) GoString() string {
	return fmt.Sprintf("roar.TranscribeOptions{Job:%d, Hints:<redacted %d bytes>, Language:%q, HasStrict:%t}",
		o.Job, len(o.Hints), o.Language, o.Strict != nil)
}

func pieceFromC(p C.roar_piece) Piece {
	return Piece{
		Index:      int(p.index),
		Start:      int(p.start),
		End:        int(p.end),
		HasOverlap: p.has_overlap != 0,
		Reason:     CutReason(p.reason),
	}
}
