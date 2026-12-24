package roar

/*
#include "roar.h"
*/
import "C"

import "fmt"

// Backend selects the execution processor for an engine or decoder.
type Backend int32

const (
	BackendCPU     Backend = C.ROAR_BACKEND_CPU
	BackendGPU     Backend = C.ROAR_BACKEND_GPU
	BackendHexagon Backend = C.ROAR_BACKEND_HEXAGON
	// BackendOpenCL (deprecated) is retained for C ABI compatibility (enum value 3).
	// OpenCL was removed from Roar; loading an engine with BackendOpenCL fails
	// with ErrBackend. Use BackendVulkan instead.
	BackendOpenCL Backend = C.ROAR_BACKEND_OPENCL
	BackendVulkan Backend = C.ROAR_BACKEND_VULKAN
	BackendAuto   Backend = C.ROAR_BACKEND_AUTO
)

func (b Backend) String() string {
	switch b {
	case BackendCPU:
		return "cpu"
	case BackendGPU:
		return "gpu"
	case BackendHexagon:
		return "hexagon"
	case BackendOpenCL:
		return "opencl"
	case BackendVulkan:
		return "vulkan"
	case BackendAuto:
		return "auto"
	default:
		return fmt.Sprintf("backend(%d)", int32(b))
	}
}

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

// ModelInfo describes one entry from Roar's built-in model catalog.
type ModelInfo struct {
	ID       string
	Name     string
	FileName string
	Size     uint64
	SHA256   string
	URL      string
	// GPU reports whether the model can run on a GPU backend.
	GPU bool
	// Hints reports whether the model accepts prompt or phrase-boost hints.
	Hints bool
	// Strict reports whether the model requires stricter speech detection
	// (a continuous voiced stretch) to avoid hallucinated words on silence.
	// Pass this value as the strict argument to TranscribeLong, Split,
	// Chunker.Finish, and Chunker.SpeechSpan.
	Strict     bool
	NPU        bool
	NPUDecoder Backend
	GPUBackend Backend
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

// Transcript is the output of Engine.Transcribe, Engine.TranscribeLong, or
// Engine.TranscribeFile.
//
// Its String and GoString methods intentionally redact Text so formatting a
// Transcript with %s, %v, %+v, or %#v never leaks spoken words into logs.
type Transcript struct {
	Text string
	// Language is the detected short language code (e.g. "en"), or the
	// RunOptions.Language passed by the caller when the model used it;
	// empty when neither.
	Language string
	Detail   string
	Timings  Timings
}

// String formats metadata only and never includes spoken words.
func (t Transcript) String() string {
	return fmt.Sprintf("Transcript{textBytes:%d, language:%q, detail:%q, totalMs:%.1f}",
		len(t.Text), t.Language, t.Detail, t.Timings.TotalMs)
}

// GoString formats metadata only so %#v never includes spoken words.
func (t Transcript) GoString() string {
	return fmt.Sprintf("roar.Transcript{Text:<redacted %d bytes>, Language:%q, Detail:%q, Timings:%#v}",
		len(t.Text), t.Language, t.Detail, t.Timings)
}

// EngineOptions configures Engine creation in Open and OpenModel.
type EngineOptions struct {
	// Model is an optional model returned by ModelStore.Ensure or ModelStore.Verify.
	// When set, Open uses Model.Path (unless ModelPath is also set) and carries
	// Model.Strict and Model.Hints onto the Engine for TranscribeFile and Session.
	Model *StoredModel
	// ModelPath is the path to the GGUF model file (optional when Model is set).
	ModelPath string
	// Backend selects the execution backend. Zero value is BackendCPU; pass
	// BackendAuto to try Hexagon, GPU, and then CPU.
	Backend Backend
	// Threads is the CPU thread count (1 to 8). Zero is raised to 1 by the native library.
	Threads          int
	DecoderBackend   Backend
	DSPLibDir        string
	PipelineCacheDir string
	LowPriority      bool
}

// RunOptions configures a single transcription call.
type RunOptions struct {
	// Hints is a ", "-separated list of prompt or phrase-boost terms (most important last).
	// Use BuildHints to construct it cleanly.
	Hints string
	// Language is an optional short language code (empty auto-detects).
	// Transcript.Language reports the detected language, or this value when the
	// model used it (empty when neither).
	Language string
	// Canceller is an optional low-level canceller. When set, Job must be non-zero.
	Canceller *Canceller
	// Job is the non-zero job identifier used with Canceller.
	Job int64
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
