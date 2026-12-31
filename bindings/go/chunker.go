package roar

/*
#include "roar.h"
#include <stdlib.h>
*/
import "C"

import (
	"math"
	"runtime"
	"sync"
	"unsafe"
)

// DefaultChunkerOptions returns the native library's default chunker parameters.
func DefaultChunkerOptions() ChunkerOptions {
	var p C.roar_chunker_params
	C.roar_chunker_params_init(&p, C.sizeof_roar_chunker_params)
	return ChunkerOptions{
		Rate:              int(p.rate),
		MinMs:             int(p.min_ms),
		MaxMs:             int(p.max_ms),
		PauseMs:           int(p.pause_ms),
		FallbackWindowMs:  int(p.fallback_window_ms),
		FallbackOverlapMs: int(p.fallback_overlap_ms),
		VoiceRMS:          float64(p.voice_rms),
	}
}

type chunkerHandle struct {
	ptr *C.roar_chunker
	pcm *C.int16_t
	len int
	cap int
}

func cleanupChunker(h *chunkerHandle) {
	if h.ptr != nil {
		C.roar_chunker_free(h.ptr)
		h.ptr = nil
	}
	if h.pcm != nil {
		C.free(unsafe.Pointer(h.pcm))
		h.pcm = nil
	}
}

// Chunker splits live 16 kHz mono int16 PCM audio into transcription pieces.
//
// Chunker owns its contiguous recording buffer in C memory, so callers pass
// only each newly captured block to Feed or Capture and extract float32 audio
// for emitted pieces with ReadPiece. Close releases the native handle and C
// buffer; a runtime.AddCleanup safety net also frees them if GC collects an
// unclosed Chunker.
type Chunker struct {
	mu      sync.Mutex
	h       *chunkerHandle
	closed  bool
	cleanup runtime.Cleanup
}

// NewChunker creates a live audio chunker. Pass nil for default options.
func NewChunker(opts *ChunkerOptions) (*Chunker, error) {
	if err := checkABI(); err != nil {
		return nil, err
	}
	var raw *C.roar_chunker
	var lastErr string
	if opts == nil {
		runtime.LockOSThread()
		raw = C.roar_chunker_create(nil)
		if raw == nil {
			if ep := C.roar_last_error(); ep != nil {
				lastErr = C.GoString(ep)
			}
		}
		runtime.UnlockOSThread()
	} else {
		var p C.roar_chunker_params
		C.roar_chunker_params_init(&p, C.sizeof_roar_chunker_params)
		p.rate = C.int32_t(opts.Rate)
		p.min_ms = C.int32_t(opts.MinMs)
		p.max_ms = C.int32_t(opts.MaxMs)
		p.pause_ms = C.int32_t(opts.PauseMs)
		p.fallback_window_ms = C.int32_t(opts.FallbackWindowMs)
		p.fallback_overlap_ms = C.int32_t(opts.FallbackOverlapMs)
		p.voice_rms = C.double(opts.VoiceRMS)
		runtime.LockOSThread()
		raw = C.roar_chunker_create(&p)
		if raw == nil {
			if ep := C.roar_last_error(); ep != nil {
				lastErr = C.GoString(ep)
			}
		}
		runtime.UnlockOSThread()
	}
	if raw == nil {
		if lastErr == "" {
			lastErr = "invalid chunker options or out of memory"
		}
		return nil, newError(ErrorInvalidUse, "chunker_create", lastErr, nil)
	}
	h := &chunkerHandle{ptr: raw}
	c := &Chunker{h: h}
	c.cleanup = runtime.AddCleanup(c, cleanupChunker, h)
	return c, nil
}

func (c *Chunker) appendPCMLocked(block []int16) (int, error) {
	n := len(block)
	if n == 0 {
		return c.h.len, nil
	}
	if c.h.len > math.MaxInt32-n {
		return 0, newError(ErrorInvalidUse, "chunker", "PCM buffer exceeds int32 sample limit", nil)
	}
	need := c.h.len + n
	if need > c.h.cap {
		newCap := c.h.cap * 2
		if newCap < SampleRate {
			newCap = SampleRate
		}
		if newCap < need {
			newCap = need
		}
		if newCap > math.MaxInt32 {
			newCap = math.MaxInt32
		}
		newPtr := C.realloc(unsafe.Pointer(c.h.pcm), C.size_t(newCap)*C.sizeof_int16_t)
		if newPtr == nil {
			return 0, newError(ErrorOutOfMemory, "chunker", "realloc failed", nil)
		}
		c.h.pcm = (*C.int16_t)(newPtr)
		c.h.cap = newCap
	}
	offset := c.h.len
	dst := unsafe.Slice((*int16)(unsafe.Pointer(c.h.pcm)), c.h.cap)
	copy(dst[offset:offset+n], block)
	c.h.len = offset + n
	return offset, nil
}

// Feed appends block to the chunker's C PCM buffer and feeds it with a known
// RMS energy (0..1). When a cut fires, ok is true and Piece describes the cut.
func (c *Chunker) Feed(block []int16, rms float64) (Piece, bool, error) {
	if c == nil {
		return Piece{}, false, ErrClosed
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.h.ptr == nil {
		return Piece{}, false, ErrClosed
	}
	if len(block) == 0 {
		return Piece{}, false, nil
	}
	offset, err := c.appendPCMLocked(block)
	if err != nil {
		return Piece{}, false, err
	}
	var rawPiece C.roar_piece
	cut := C.roar_chunker_feed(c.h.ptr, c.h.pcm, C.int32_t(offset), C.int32_t(len(block)), C.double(rms), &rawPiece)
	runtime.KeepAlive(c)
	if cut != 0 {
		return pieceFromC(rawPiece), true, nil
	}
	return Piece{}, false, nil
}

// Capture measures block's RMS and waveform level, detects a muted microphone,
// and feeds non-muted audio to the chunker.
func (c *Chunker) Capture(block []int16) (Block, error) {
	if c == nil {
		return Block{}, ErrClosed
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.h.ptr == nil {
		return Block{}, ErrClosed
	}
	offset, err := c.appendPCMLocked(block)
	if err != nil {
		return Block{}, err
	}
	var rawBlock C.roar_block
	C.roar_block_init(&rawBlock, C.sizeof_roar_block)
	err = callWithLastError("chunker_capture", func() C.roar_status {
		return C.roar_chunker_capture(c.h.ptr, c.h.pcm, C.int32_t(offset), C.int32_t(len(block)), &rawBlock)
	})
	runtime.KeepAlive(c)
	if err != nil {
		c.h.len = offset
		return Block{}, err
	}
	if rawBlock.muted != 0 {
		// Muted blocks are not fed into C's total_samples; roll back the buffer tail.
		c.h.len = offset
	}
	return Block{
		RMS:      float64(rawBlock.rms),
		Level:    float32(rawBlock.level),
		Muted:    rawBlock.muted != 0,
		HasPiece: rawBlock.has_piece != 0,
		Piece:    pieceFromC(rawBlock.piece),
	}, nil
}

// Finish finalizes the recording and reports whether it was silent, a single
// unchunked span, or streamed pieces with an optional tail piece.
//
// strict enables stricter speech detection requiring a continuous voiced stretch
// so models that hallucinate words on silence stay quiet; match ModelInfo.Strict.
func (c *Chunker) Finish(strict bool) (Finish, error) {
	if c == nil {
		return Finish{}, ErrClosed
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.h.ptr == nil {
		return Finish{}, ErrClosed
	}
	strictFlag := C.int32_t(0)
	if strict {
		strictFlag = 1
	}
	var rawFinish C.roar_finish
	C.roar_finish_init(&rawFinish, C.sizeof_roar_finish)
	err := callWithLastError("chunker_finish", func() C.roar_status {
		return C.roar_chunker_finish(c.h.ptr, c.h.pcm, strictFlag, &rawFinish)
	})
	runtime.KeepAlive(c)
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

// SpeechSpan returns the speech range [start, end) across the recording, or
// the full recording if no speech was found. ok is false if nothing was recorded.
//
// strict enables stricter speech detection requiring a continuous voiced stretch;
// match the model's ModelInfo.Strict flag.
func (c *Chunker) SpeechSpan(strict bool) (start, end int, ok bool, err error) {
	if c == nil {
		return 0, 0, false, ErrClosed
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.h.ptr == nil {
		return 0, 0, false, ErrClosed
	}
	strictFlag := C.int32_t(0)
	if strict {
		strictFlag = 1
	}
	var cStart, cEnd C.int32_t
	found := C.roar_chunker_speech_span(c.h.ptr, strictFlag, &cStart, &cEnd)
	runtime.KeepAlive(c)
	return int(cStart), int(cEnd), found != 0, nil
}

// Describe returns a single-line diagnostic summary of the chunker's cuts and
// energy thresholds (never spoken words).
func (c *Chunker) Describe() (string, error) {
	if c == nil {
		return "", ErrClosed
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.h.ptr == nil {
		return "", ErrClosed
	}
	p := C.roar_chunker_describe(c.h.ptr)
	runtime.KeepAlive(c)
	if p == nil {
		return "", newError(ErrorOutOfMemory, "chunker_describe", "allocation failed", nil)
	}
	return goStringAndFree(p), nil
}

// ReadPiece converts samples [start, end) from the chunker's internal C PCM
// buffer into float32 (/32768), zero-padded to at least MinPieceSamples.
func (c *Chunker) ReadPiece(start, end int) ([]float32, error) {
	if c == nil {
		return nil, ErrClosed
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed || c.h.ptr == nil {
		return nil, ErrClosed
	}
	if start < 0 || end < start || end > c.h.len {
		return nil, newError(ErrorInvalidUse, "chunker_read_piece", "invalid sample range", nil)
	}
	outLen := int(C.roar_piece_samples(C.int32_t(start), C.int32_t(end)))
	out := make([]float32, outLen)
	err := callWithLastError("chunker_read_piece", func() C.roar_status {
		return C.roar_pcm16_to_float(
			c.h.pcm,
			C.int32_t(start),
			C.int32_t(end),
			(*C.float)(unsafe.Pointer(&out[0])),
			C.size_t(outLen),
		)
	})
	runtime.KeepAlive(c)
	runtime.KeepAlive(out)
	if err != nil {
		return nil, err
	}
	return out, nil
}

// BufferedSamples returns the number of int16 samples currently buffered by the chunker.
func (c *Chunker) BufferedSamples() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return 0
	}
	return c.h.len
}

// Close releases the native chunker and its C PCM buffer. Close is idempotent.
func (c *Chunker) Close() error {
	if c == nil {
		return nil
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return nil
	}
	c.closed = true
	c.cleanup.Stop()
	cleanupChunker(c.h)
	c.h.len = 0
	c.h.cap = 0
	runtime.KeepAlive(c)
	return nil
}
