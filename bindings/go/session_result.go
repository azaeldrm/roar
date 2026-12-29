package roar

import (
	"fmt"
)

// This file holds what a Session reports: level events and the finished Dictation.

// LevelEvent reports live audio metering during a streaming dictation Session.
type LevelEvent struct {
	// Level is the normalized waveform level from 0 (-60 dBFS) to 1.
	Level float32
	// ElapsedMs is the total captured audio duration in milliseconds.
	ElapsedMs int64
}

// Dictation is the completed output of a streaming dictation Session.
//
// Its String and GoString methods intentionally redact Text so formatting a
// Dictation with %s, %v, %+v, or %#v never leaks spoken words into logs.
type Dictation struct {
	Text string
	// Language is the language used for transcription (the explicit Language
	// passed in SessionOptions, or the language detected from the first piece).
	Language string
	// AudioMs is the speech span duration (with margins) in milliseconds.
	AudioMs int64
	// Pieces is the number of transcribed pieces.
	Pieces int
	// Timings holds the summed per-stage transcription timings across all pieces
	// (including intermediate guesses in Live mode).
	Timings Timings
	// WaitAfterStopMs is the wall-clock time waited after Finish was called.
	WaitAfterStopMs float64
}

// String formats metadata only and never includes spoken words.
func (d Dictation) String() string {
	return fmt.Sprintf("Dictation{textBytes:%d, language:%q, audioMs:%d, pieces:%d, totalMs:%.1f, waitAfterStopMs:%.1f}",
		len(d.Text), d.Language, d.AudioMs, d.Pieces, d.Timings.TotalMs, d.WaitAfterStopMs)
}

// GoString formats metadata only so %#v never includes spoken words.
func (d Dictation) GoString() string {
	return fmt.Sprintf("roar.Dictation{Text:<redacted %d bytes>, Language:%q, AudioMs:%d, Pieces:%d, Timings:%#v, WaitAfterStopMs:%.1f}",
		len(d.Text), d.Language, d.AudioMs, d.Pieces, d.Timings, d.WaitAfterStopMs)
}
