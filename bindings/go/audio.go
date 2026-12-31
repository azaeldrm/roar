package roar

/*
#include "roar.h"
#include <stdlib.h>
*/
import "C"

import (
	"math"
	"runtime"
	"unsafe"
)

// PieceSamples returns the float32 buffer length needed for samples [start, end),
// padded up to at least MinPieceSamples (1.1 s). Returns 0 for invalid bounds.
func PieceSamples(start, end int) int {
	if start < 0 || end < start || end > math.MaxInt32 {
		return 0
	}
	return int(C.roar_piece_samples(C.int32_t(start), C.int32_t(end)))
}

// PCM16ToFloat converts pcm[start:end] to float32 (/32768) and zero-pads the
// returned slice to at least MinPieceSamples.
func PCM16ToFloat(pcm []int16, start, end int) ([]float32, error) {
	if err := checkABI(); err != nil {
		return nil, err
	}
	if start < 0 || end < start || end > len(pcm) || end > math.MaxInt32 {
		return nil, newError(ErrorInvalidUse, "pcm16_to_float", "invalid sample range", nil)
	}
	outLen := int(C.roar_piece_samples(C.int32_t(start), C.int32_t(end)))
	out := make([]float32, outLen)
	if err := PCM16ToFloatInto(pcm, start, end, out); err != nil {
		return nil, err
	}
	return out, nil
}

// PCM16ToFloatInto converts pcm[start:end] into dst (/32768) and zero-pads the
// remainder of dst up to len(dst).
func PCM16ToFloatInto(pcm []int16, start, end int, dst []float32) error {
	if err := checkABI(); err != nil {
		return err
	}
	if start < 0 || end < start || end > len(pcm) || end > math.MaxInt32 {
		return newError(ErrorInvalidUse, "pcm16_to_float", "invalid sample range", nil)
	}
	if len(dst) == 0 || len(dst) < end-start {
		return newError(ErrorInvalidUse, "pcm16_to_float", "destination buffer too small", nil)
	}
	var srcPtr *C.int16_t
	if len(pcm) > 0 {
		srcPtr = (*C.int16_t)(unsafe.Pointer(&pcm[0]))
	}
	err := callWithLastError("pcm16_to_float", func() C.roar_status {
		return C.roar_pcm16_to_float(
			srcPtr,
			C.int32_t(start),
			C.int32_t(end),
			(*C.float)(unsafe.Pointer(&dst[0])),
			C.size_t(len(dst)),
		)
	})
	runtime.KeepAlive(pcm)
	runtime.KeepAlive(dst)
	return err
}

// Split divides a finished 16 kHz mono recording into pieces of at most 30 s.
// Each returned SplitPiece owns its own Go float32 audio slice.
//
// strict enables stricter speech detection requiring a continuous voiced stretch
// to avoid hallucinated words on silence; match the model's ModelInfo.Strict flag.
//
// Split returns 0 pieces for empty audio, and pads any piece shorter than
// MinPieceSamples (1.1 s) with trailing zeros so len(SplitPiece.Audio) can be
// longer than SplitPiece.Piece.End - SplitPiece.Piece.Start.
func Split(samples []float32, strict bool) ([]SplitPiece, error) {
	if err := checkABI(); err != nil {
		return nil, err
	}
	if len(samples) > math.MaxInt32 {
		return nil, newError(ErrorInvalidUse, "split", "recording exceeds maximum sample count", nil)
	}

	// Copy samples into C memory so roar_pieces never holds pointers into Go memory
	// across C calls (strictly obeying cgo pointer rules).
	var cSamples unsafe.Pointer
	if len(samples) > 0 {
		cSamples = C.malloc(C.size_t(len(samples)) * C.sizeof_float)
		if cSamples == nil {
			return nil, newError(ErrorOutOfMemory, "split", "malloc failed", nil)
		}
		defer C.free(cSamples)
		copy(unsafe.Slice((*float32)(cSamples), len(samples)), samples)
	}

	strictFlag := C.int32_t(0)
	if strict {
		strictFlag = 1
	}

	var rawPieces *C.roar_pieces
	if err := callWithLastError("split", func() C.roar_status {
		return C.roar_split((*C.float)(cSamples), C.size_t(len(samples)), strictFlag, &rawPieces)
	}); err != nil {
		return nil, err
	}
	defer C.roar_pieces_free(rawPieces)

	n := int(C.roar_pieces_count(rawPieces))
	out := make([]SplitPiece, 0, n)
	for i := 0; i < n; i++ {
		var rawPiece C.roar_piece
		var pcmPtr *C.float
		var pcmCount C.size_t
		if err := callWithLastError("split", func() C.roar_status {
			return C.roar_pieces_get(rawPieces, C.int32_t(i), &rawPiece, &pcmPtr, &pcmCount)
		}); err != nil {
			return nil, err
		}
		var audio []float32
		if pcmCount > 0 && pcmPtr != nil {
			audio = make([]float32, int(pcmCount))
			copy(audio, unsafe.Slice((*float32)(unsafe.Pointer(pcmPtr)), int(pcmCount)))
		}
		out = append(out, SplitPiece{
			Piece: pieceFromC(rawPiece),
			Audio: audio,
		})
	}
	return out, nil
}

// MergeTexts joins transcripts from two consecutive pieces, aligning words
// across an overlap when hasOverlap is true and preserving capitalization of
// any ", "-separated hints.
func MergeTexts(prev, next string, hasOverlap bool, hints string) (string, error) {
	if err := checkABI(); err != nil {
		return "", err
	}
	cPrev, err := cStringChecked("merge_texts", "prev", prev)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(cPrev))

	cNext, err := cStringChecked("merge_texts", "next", next)
	if err != nil {
		return "", err
	}
	defer C.free(unsafe.Pointer(cNext))

	cHints, err := cStringOptionalChecked("merge_texts", "hints", hints)
	if err != nil {
		return "", err
	}
	if cHints != nil {
		defer C.free(unsafe.Pointer(cHints))
	}

	overlapFlag := C.int32_t(0)
	if hasOverlap {
		overlapFlag = 1
	}

	merged := C.roar_merge_texts(cPrev, cNext, overlapFlag, cHints)
	if merged == nil {
		return "", newError(ErrorOutOfMemory, "merge_texts", "allocation failed", nil)
	}
	return goStringAndFree(merged), nil
}

// ThreadsFor recommends a thread count (2 to 6) from per-core maximum
// frequencies (0 when unknown) and total core count.
func ThreadsFor(maxFreqs []int64, cores int) int {
	var freqPtr *C.int64_t
	count := len(maxFreqs)
	if count > math.MaxInt32 {
		count = math.MaxInt32
	}
	if count > 0 {
		freqPtr = (*C.int64_t)(unsafe.Pointer(&maxFreqs[0]))
	}
	n := int(C.roar_threads_for(freqPtr, C.int32_t(count), C.int32_t(cores)))
	runtime.KeepAlive(maxFreqs)
	return n
}
