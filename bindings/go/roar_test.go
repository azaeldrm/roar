package roar

import (
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
)

func synthSineInt16(n int, freqHz float64, amp float64) []int16 {
	out := make([]int16, n)
	for i := 0; i < n; i++ {
		v := math.Sin(2*math.Pi*freqHz*float64(i)/float64(SampleRate)) * amp * 32767.0
		out[i] = int16(v)
	}
	return out
}

func synthSineFloat32(n int, freqHz float64, amp float32) []float32 {
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = float32(math.Sin(2*math.Pi*freqHz*float64(i)/float64(SampleRate))) * amp
	}
	return out
}

func TestABIVersionAndStatusNames(t *testing.T) {
	if got := ABIVersion(); got != ExpectedABIVersion {
		t.Fatalf("ABIVersion() = %d, want %d", got, ExpectedABIVersion)
	}
	cases := []struct {
		status Status
		want   string
	}{
		{StatusOK, "ok"},
		{StatusInvalidArg, "invalid_arg"},
		{StatusOOM, "oom"},
		{StatusLoad, "load"},
		{StatusBackend, "backend"},
		{StatusCancelled, "cancelled"},
		{StatusFailed, "failed"},
		{StatusFormat, "format"},
		{Status(99), "unknown"},
	}
	for _, tc := range cases {
		if got := tc.status.String(); got != tc.want {
			t.Errorf("Status(%d).String() = %q, want %q", tc.status, got, tc.want)
		}
	}
}

func TestCatalog(t *testing.T) {
	models, err := Models()
	if err != nil {
		t.Fatalf("Models() error: %v", err)
	}
	if len(models) != 6 {
		t.Fatalf("len(Models()) = %d, want 6", len(models))
	}
	for i, m := range models {
		if m.ID == "" || m.Name == "" || m.FileName == "" || m.SHA256 == "" || m.URL == "" || m.Size == 0 {
			t.Errorf("model[%d] has empty required fields: id=%q name=%q size=%d", i, m.ID, m.Name, m.Size)
		}
		found, err := FindModel(m.ID)
		if err != nil {
			t.Errorf("FindModel(%q) error: %v", m.ID, err)
			continue
		}
		if found != m {
			t.Errorf("FindModel(%q) != Models()[%d]", m.ID, i)
		}
	}

	if _, err := FindModel("nonexistent-model-id"); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("FindModel(unknown) error = %v, want ErrInvalidArg", err)
	}
	if _, err := FindModel("whisper\x00extra"); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("FindModel(interior NUL) error = %v, want ErrInvalidArg", err)
	}
}

func TestWAVRoundTripAndErrors(t *testing.T) {
	in := synthSineFloat32(SampleRate/2, 440.0, 0.5)
	wavBytes, err := EncodeWAV(in)
	if err != nil {
		t.Fatalf("EncodeWAV error: %v", err)
	}
	if len(wavBytes) != 44+len(in)*2 {
		t.Fatalf("WAV length = %d, want %d", len(wavBytes), 44+len(in)*2)
	}

	out, err := DecodeWAV(wavBytes)
	if err != nil {
		t.Fatalf("DecodeWAV error: %v", err)
	}
	if len(out) != len(in) {
		t.Fatalf("decoded length = %d, want %d", len(out), len(in))
	}
	for i := range in {
		diff := math.Abs(float64(in[i] - out[i]))
		if diff > 1e-3 {
			t.Fatalf("sample[%d] mismatch: in=%f out=%f diff=%f", i, in[i], out[i], diff)
		}
	}

	// Empty audio encodes to a valid 44-byte WAV header and decodes to 0 samples.
	emptyWAV, err := EncodeWAV(nil)
	if err != nil {
		t.Fatalf("EncodeWAV(nil) error: %v", err)
	}
	emptyOut, err := DecodeWAV(emptyWAV)
	if err != nil {
		t.Fatalf("DecodeWAV(empty) error: %v", err)
	}
	if len(emptyOut) != 0 {
		t.Fatalf("len(emptyOut) = %d, want 0", len(emptyOut))
	}

	// Bad WAV inputs must return ErrFormat with a diagnostic detail.
	for name, bad := range map[string][]byte{
		"empty":   nil,
		"short":   []byte("RIFF"),
		"garbage": []byte("this is definitely not a valid wav file header at all 0123456789"),
	} {
		_, err := DecodeWAV(bad)
		if !errors.Is(err, ErrFormat) {
			t.Errorf("DecodeWAV(%s) error = %v, want ErrFormat", name, err)
			continue
		}
		var re *Error
		if !errors.As(err, &re) || re.Detail == "" {
			t.Errorf("DecodeWAV(%s) missing detail message: %v", name, err)
		}
	}
}

func TestPCM16ToFloatPadding(t *testing.T) {
	if got := PieceSamples(0, 100); got != MinPieceSamples {
		t.Fatalf("PieceSamples(0, 100) = %d, want %d", got, MinPieceSamples)
	}
	if got := PieceSamples(0, 32000); got != 32000 {
		t.Fatalf("PieceSamples(0, 32000) = %d, want 32000", got)
	}
	if got := PieceSamples(10, 5); got != 0 {
		t.Fatalf("PieceSamples(10, 5) = %d, want 0", got)
	}

	pcm := []int16{0, 16384, -16384, -32768}
	floats, err := PCM16ToFloat(pcm, 0, len(pcm))
	if err != nil {
		t.Fatalf("PCM16ToFloat error: %v", err)
	}
	if len(floats) != MinPieceSamples {
		t.Fatalf("len(floats) = %d, want %d", len(floats), MinPieceSamples)
	}
	wantHead := []float32{0.0, 0.5, -0.5, -1.0}
	for i, w := range wantHead {
		if floats[i] != w {
			t.Errorf("floats[%d] = %f, want %f", i, floats[i], w)
		}
	}
	for i := len(wantHead); i < len(floats); i++ {
		if floats[i] != 0 {
			t.Fatalf("padding sample[%d] = %f, want 0", i, floats[i])
		}
	}

	// Invalid range rejected.
	if _, err := PCM16ToFloat(pcm, 2, 1); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("PCM16ToFloat(2, 1) error = %v, want ErrInvalidArg", err)
	}
	if _, err := PCM16ToFloat(pcm, 0, len(pcm)+1); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("PCM16ToFloat(out of bounds) error = %v, want ErrInvalidArg", err)
	}
}

func TestChunkerBadParamsAndLifecycle(t *testing.T) {
	def := DefaultChunkerOptions()
	if def.Rate != SampleRate || def.MaxMs <= 0 || def.MinMs <= 0 {
		t.Fatalf("unexpected DefaultChunkerOptions: %+v", def)
	}

	bad := def
	bad.Rate = 0
	if _, err := NewChunker(&bad); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("NewChunker(rate=0) error = %v, want ErrInvalidArg", err)
	}
	bad = def
	bad.MinMs = bad.MaxMs + 1000
	if _, err := NewChunker(&bad); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("NewChunker(min>max) error = %v, want ErrInvalidArg", err)
	}

	c, err := NewChunker(nil)
	if err != nil {
		t.Fatalf("NewChunker(nil) error: %v", err)
	}
	if err := c.Close(); err != nil {
		t.Fatalf("Close error: %v", err)
	}
	// Double close is safe.
	if err := c.Close(); err != nil {
		t.Fatalf("second Close error: %v", err)
	}
	// Use after close returns ErrClosed.
	if _, err := c.Capture([]int16{1, 2, 3}); !errors.Is(err, ErrClosed) {
		t.Fatalf("Capture after Close error = %v, want ErrClosed", err)
	}
	if _, _, err := c.Feed([]int16{1, 2, 3}, 0.1); !errors.Is(err, ErrClosed) {
		t.Fatalf("Feed after Close error = %v, want ErrClosed", err)
	}
	if _, err := c.Finish(false); !errors.Is(err, ErrClosed) {
		t.Fatalf("Finish after Close error = %v, want ErrClosed", err)
	}
	if _, _, _, err := c.SpeechSpan(false); !errors.Is(err, ErrClosed) {
		t.Fatalf("SpeechSpan after Close error = %v, want ErrClosed", err)
	}
	if _, err := c.Describe(); !errors.Is(err, ErrClosed) {
		t.Fatalf("Describe after Close error = %v, want ErrClosed", err)
	}
}

func TestChunkerSilentMutedSingleAndStreamed(t *testing.T) {
	blockSize := SampleRate / 20 // 50 ms = 800 samples
	zeros := make([]int16, blockSize)
	quiet := synthSineInt16(blockSize, 440.0, 0.0005)
	loud := synthSineInt16(blockSize, 440.0, 0.25)

	// 1. Silent + muted microphone detection.
	t.Run("silent_and_muted", func(t *testing.T) {
		c, err := NewChunker(nil)
		if err != nil {
			t.Fatalf("NewChunker error: %v", err)
		}
		defer c.Close()

		sawMuted := false
		for i := 0; i < 25; i++ { // 1.25 s of exact zeros
			blk, err := c.Capture(zeros)
			if err != nil {
				t.Fatalf("Capture error: %v", err)
			}
			if blk.Muted {
				sawMuted = true
			}
		}
		if !sawMuted {
			t.Fatal("expected muted=true after >1 s of exact zeros")
		}
		fin, err := c.Finish(true)
		if err != nil {
			t.Fatalf("Finish error: %v", err)
		}
		if fin.Kind != FinishSilent {
			t.Fatalf("Finish.Kind = %v, want FinishSilent", fin.Kind)
		}
		desc, err := c.Describe()
		if err != nil || desc == "" {
			t.Fatalf("Describe() = (%q, %v), want non-empty", desc, err)
		}
	})

	// 2. Short speech -> FinishSingle + SpeechSpan + ReadPiece.
	t.Run("single", func(t *testing.T) {
		c, err := NewChunker(nil)
		if err != nil {
			t.Fatalf("NewChunker error: %v", err)
		}
		defer c.Close()

		for i := 0; i < 40; i++ { // 2 s loud
			blk, err := c.Capture(loud)
			if err != nil {
				t.Fatalf("Capture error: %v", err)
			}
			if blk.Muted {
				t.Fatal("loud audio reported muted")
			}
			if blk.RMS <= 0 || blk.Level <= 0 {
				t.Fatalf("expected positive RMS/Level, got rms=%f level=%f", blk.RMS, blk.Level)
			}
			if blk.HasPiece {
				t.Fatalf("unexpected cut at 2 s: %+v", blk.Piece)
			}
		}
		start, end, ok, err := c.SpeechSpan(true)
		if err != nil || !ok || end <= start {
			t.Fatalf("SpeechSpan = (%d, %d, %v, %v), want valid span", start, end, ok, err)
		}
		fin, err := c.Finish(true)
		if err != nil {
			t.Fatalf("Finish error: %v", err)
		}
		if fin.Kind != FinishSingle || fin.End <= fin.Start || fin.AudioMs <= 0 {
			t.Fatalf("unexpected FinishSingle: %+v", fin)
		}
		pcm, err := c.ReadPiece(fin.Start, fin.End)
		if err != nil {
			t.Fatalf("ReadPiece error: %v", err)
		}
		if len(pcm) < MinPieceSamples {
			t.Fatalf("len(pcm) = %d, want >= %d", len(pcm), MinPieceSamples)
		}
	})

	// 3. Long speech with pause -> CutPause + FinishStreamed with tail.
	t.Run("streamed_pause_and_tail", func(t *testing.T) {
		c, err := NewChunker(nil)
		if err != nil {
			t.Fatalf("NewChunker error: %v", err)
		}
		defer c.Close()

		var cuts []Piece
		// 13 s loud (260 blocks of 50 ms)
		for i := 0; i < 260; i++ {
			blk, err := c.Capture(loud)
			if err != nil {
				t.Fatalf("Capture loud error: %v", err)
			}
			if blk.HasPiece {
				cuts = append(cuts, blk.Piece)
			}
		}
		// 1 s quiet (20 blocks of 50 ms) -> triggers pause cut
		for i := 0; i < 20; i++ {
			blk, err := c.Capture(quiet)
			if err != nil {
				t.Fatalf("Capture quiet error: %v", err)
			}
			if blk.HasPiece {
				cuts = append(cuts, blk.Piece)
			}
		}
		// 2 s more loud -> produces a tail at Finish
		for i := 0; i < 40; i++ {
			if _, err := c.Capture(loud); err != nil {
				t.Fatalf("Capture tail loud error: %v", err)
			}
		}
		if len(cuts) == 0 {
			t.Fatal("expected at least one pause cut")
		}
		if cuts[0].Reason != CutPause {
			t.Fatalf("first cut reason = %v, want CutPause", cuts[0].Reason)
		}
		pieceAudio, err := c.ReadPiece(cuts[0].Start, cuts[0].End)
		if err != nil || len(pieceAudio) == 0 {
			t.Fatalf("ReadPiece(cut) = (len=%d, err=%v)", len(pieceAudio), err)
		}

		fin, err := c.Finish(true)
		if err != nil {
			t.Fatalf("Finish error: %v", err)
		}
		if fin.Kind != FinishStreamed || !fin.HasTail || fin.Tail.Reason != CutStop {
			t.Fatalf("unexpected FinishStreamed: %+v", fin)
		}
		desc, err := c.Describe()
		if err != nil || !strings.Contains(desc, "cuts=1") {
			t.Fatalf("Describe() = (%q, %v), want cuts=1", desc, err)
		}
	})

	// 4. Feed API with continuous >30 s loud audio -> CutEdge.
	t.Run("feed_edge_cut", func(t *testing.T) {
		c, err := NewChunker(nil)
		if err != nil {
			t.Fatalf("NewChunker error: %v", err)
		}
		defer c.Close()

		var edgeCut *Piece
		for i := 0; i < 650; i++ { // 32.5 s loud
			p, ok, err := c.Feed(loud, 0.25)
			if err != nil {
				t.Fatalf("Feed error: %v", err)
			}
			if ok {
				cp := p
				edgeCut = &cp
				break
			}
		}
		if edgeCut == nil || edgeCut.Reason != CutEdge {
			t.Fatalf("expected CutEdge, got %+v", edgeCut)
		}
	})
}

func TestSplitLongRecording(t *testing.T) {
	// 40 s audio: 15 s loud, 1 s silence, 24 s loud.
	samples := make([]float32, 0, SampleRate*40)
	samples = append(samples, synthSineFloat32(SampleRate*15, 440.0, 0.25)...)
	samples = append(samples, make([]float32, SampleRate)...)
	samples = append(samples, synthSineFloat32(SampleRate*24, 440.0, 0.25)...)

	pieces, err := Split(samples, false)
	if err != nil {
		t.Fatalf("Split error: %v", err)
	}
	if len(pieces) < 2 {
		t.Fatalf("len(Split(40s)) = %d, want >= 2", len(pieces))
	}
	for i, sp := range pieces {
		if sp.Piece.Index != i {
			t.Errorf("piece[%d].Index = %d", i, sp.Piece.Index)
		}
		if sp.Piece.End <= sp.Piece.Start {
			t.Errorf("piece[%d] invalid bounds [%d, %d)", i, sp.Piece.Start, sp.Piece.End)
		}
		if len(sp.Audio) < MinPieceSamples || len(sp.Audio) > MaxPieceSamples {
			t.Errorf("piece[%d] len(Audio) = %d, out of [%d, %d]", i, len(sp.Audio), MinPieceSamples, MaxPieceSamples)
		}
	}

	// Short recording (<= 30 s, >= 1.1 s) returns a single unpadded piece.
	short := synthSineFloat32(SampleRate*2, 440.0, 0.2)
	shortPieces, err := Split(short, false)
	if err != nil {
		t.Fatalf("Split(short) error: %v", err)
	}
	if len(shortPieces) != 1 || len(shortPieces[0].Audio) != len(short) {
		t.Fatalf("unexpected short split: count=%d len=%d", len(shortPieces), len(shortPieces[0].Audio))
	}

	// Empty recording returns 0 pieces.
	emptyPieces, err := Split(nil, false)
	if err != nil {
		t.Fatalf("Split(nil) error: %v", err)
	}
	if len(emptyPieces) != 0 {
		t.Fatalf("len(Split(nil)) = %d, want 0", len(emptyPieces))
	}
	emptyPieces2, err := Split([]float32{}, true)
	if err != nil {
		t.Fatalf("Split(empty) error: %v", err)
	}
	if len(emptyPieces2) != 0 {
		t.Fatalf("len(Split(empty)) = %d, want 0", len(emptyPieces2))
	}

	// Recording shorter than 1.1 s (MinPieceSamples) is padded with trailing zeros.
	veryShort := synthSineFloat32(SampleRate/2, 440.0, 0.2) // 0.5 s = 8000 samples
	paddedPieces, err := Split(veryShort, false)
	if err != nil {
		t.Fatalf("Split(0.5s) error: %v", err)
	}
	if len(paddedPieces) != 1 {
		t.Fatalf("len(Split(0.5s)) = %d, want 1", len(paddedPieces))
	}
	sp := paddedPieces[0]
	if sp.Piece.Start != 0 || sp.Piece.End != len(veryShort) {
		t.Fatalf("Split(0.5s) piece bounds = [%d, %d), want [0, %d)", sp.Piece.Start, sp.Piece.End, len(veryShort))
	}
	if len(sp.Audio) != MinPieceSamples {
		t.Fatalf("len(Split(0.5s).Audio) = %d, want %d", len(sp.Audio), MinPieceSamples)
	}
	for i := range veryShort {
		if sp.Audio[i] != veryShort[i] {
			t.Fatalf("Split(0.5s) audio[%d] = %f, want %f", i, sp.Audio[i], veryShort[i])
		}
	}
	for i := len(veryShort); i < len(sp.Audio); i++ {
		if sp.Audio[i] != 0 {
			t.Fatalf("Split(0.5s) padding[%d] = %f, want 0", i, sp.Audio[i])
		}
	}
}

func TestMergeTexts(t *testing.T) {
	joined, err := MergeTexts("Hello world.", "Next sentence.", false, "")
	if err != nil {
		t.Fatalf("MergeTexts(no overlap) error: %v", err)
	}
	if joined != "Hello world. Next sentence." {
		t.Fatalf("MergeTexts(no overlap) = %q, want %q", joined, "Hello world. Next sentence.")
	}

	overlapped, err := MergeTexts("the quick brown fox", "brown fox jumps over", true, "")
	if err != nil {
		t.Fatalf("MergeTexts(overlap) error: %v", err)
	}
	if overlapped != "the quick brown fox jumps over" {
		t.Fatalf("MergeTexts(overlap) = %q, want %q", overlapped, "the quick brown fox jumps over")
	}

	withHints, err := MergeTexts("Using roar on", "Android today", false, "Android")
	if err != nil {
		t.Fatalf("MergeTexts(hints) error: %v", err)
	}
	if !strings.Contains(withHints, "Android") {
		t.Fatalf("MergeTexts(hints) = %q, expected preserved hint capitalization", withHints)
	}

	if _, err := MergeTexts("a\x00b", "c", false, ""); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("MergeTexts(interior NUL prev) error = %v, want ErrInvalidArg", err)
	}
	if _, err := MergeTexts("a", "b\x00c", false, ""); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("MergeTexts(interior NUL next) error = %v, want ErrInvalidArg", err)
	}
	if _, err := MergeTexts("a", "b", false, "x\x00y"); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("MergeTexts(interior NUL hints) error = %v, want ErrInvalidArg", err)
	}
}

func TestThreadsFor(t *testing.T) {
	// 4 little cores + 4 big cores -> 4 threads.
	freqs := []int64{1800000, 1800000, 1800000, 1800000, 2800000, 2800000, 2800000, 2800000}
	if got := ThreadsFor(freqs, 8); got != 4 {
		t.Fatalf("ThreadsFor(4+4) = %d, want 4", got)
	}
	// Unknown frequencies fallback: clamped to [2, 6].
	if got := ThreadsFor(nil, 2); got != 2 {
		t.Fatalf("ThreadsFor(nil, 2) = %d, want 2", got)
	}
	if got := ThreadsFor(nil, 16); got != 6 {
		t.Fatalf("ThreadsFor(nil, 16) = %d, want 6", got)
	}
}

func TestLogCallbackAndPanicRecovery(t *testing.T) {
	defer SetLogger(nil)

	var mu sync.Mutex
	var lines []string
	SetLogger(func(level LogLevel, line string) {
		mu.Lock()
		lines = append(lines, level.String()+": "+line)
		mu.Unlock()
	})

	// Loading a missing model file triggers a native warn log line.
	_, err := Open(EngineOptions{ModelPath: "definitely-does-not-exist.gguf"})
	if !errors.Is(err, ErrLoad) {
		t.Fatalf("Open(missing) error = %v, want ErrLoad", err)
	}
	var re *Error
	if !errors.As(err, &re) || re.Detail == "" {
		t.Fatalf("Open(missing) expected non-empty detail, got %v", err)
	}

	mu.Lock()
	gotCount := len(lines)
	mu.Unlock()
	if gotCount == 0 {
		t.Fatal("expected native log callback to receive at least one line")
	}

	// A panicking log callback must be recovered before returning to C.
	var panicked atomic.Bool
	SetLogger(func(level LogLevel, line string) {
		panicked.Store(true)
		panic("deliberate logger panic")
	})
	_, err = Open(EngineOptions{ModelPath: "also-missing.gguf"})
	if !errors.Is(err, ErrLoad) {
		t.Fatalf("Open(missing with panicking logger) error = %v, want ErrLoad", err)
	}
	if !panicked.Load() {
		t.Fatal("expected panicking logger to be invoked")
	}

	// Concurrent SetLogger(fn) / SetLogger(nil) calls must keep Go state and
	// native roar_log_set consistent, and calling SetLogger from inside the
	// callback itself must not deadlock.
	var wg sync.WaitGroup
	for g := 0; g < 4; g++ {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				if (i+id)%2 == 0 {
					SetLogger(func(level LogLevel, line string) {
						if i%10 == 0 {
							SetLogger(nil)
						}
					})
				} else {
					SetLogger(nil)
				}
				if i%10 == 0 {
					_, _ = Open(EngineOptions{ModelPath: "missing-for-log-race.gguf"})
				}
			}
		}(g)
	}
	wg.Wait()

	var finalHits atomic.Int32
	SetLogger(func(level LogLevel, line string) {
		finalHits.Add(1)
	})
	_, _ = Open(EngineOptions{ModelPath: "missing-after-race.gguf"})
	if finalHits.Load() == 0 {
		t.Fatal("expected final SetLogger callback to receive native log line after concurrent toggles")
	}

	// Disabling logger stops further callbacks.
	SetLogger(nil)
}

func TestOpenValidationAndInteriorNUL(t *testing.T) {
	if _, err := Open(EngineOptions{}); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("Open(empty path) error = %v, want ErrInvalidArg", err)
	}
	if _, err := Open(EngineOptions{ModelPath: "model\x00.gguf"}); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("Open(NUL model_path) error = %v, want ErrInvalidArg", err)
	}
	if _, err := Open(EngineOptions{ModelPath: "m.gguf", DSPLibDir: "dsp\x00dir"}); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("Open(NUL dsp_lib_dir) error = %v, want ErrInvalidArg", err)
	}
	if _, err := Open(EngineOptions{ModelPath: "m.gguf", PipelineCacheDir: "cache\x00dir"}); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("Open(NUL pipeline_cache_dir) error = %v, want ErrInvalidArg", err)
	}
	if _, err := Open(EngineOptions{ModelPath: "m.gguf", Backend: BackendOpenCL}); !errors.Is(err, ErrBackend) {
		t.Fatalf("Open(BackendOpenCL) error = %v, want ErrBackend", err)
	}
}

func TestTranscriptPrivacyFormatting(t *testing.T) {
	const secret = "PRIVATE_SPOKEN_CANARY_94721"
	tr := Transcript{
		Text:     secret,
		Language: "en",
		Detail:   "ok",
		Timings:  Timings{MelMs: 1.5, EncodeMs: 2.5, DecodeMs: 3.5, TotalMs: 7.5},
	}

	formatted := []string{
		tr.String(),
		(&tr).String(),
		fmt.Sprintf("%s", tr),
		fmt.Sprintf("%s", &tr),
		fmt.Sprintf("%v", tr),
		fmt.Sprintf("%v", &tr),
		fmt.Sprintf("%+v", tr),
		fmt.Sprintf("%+v", &tr),
		fmt.Sprintf("%#v", tr),
		fmt.Sprintf("%#v", &tr),
	}
	for i, s := range formatted {
		if strings.Contains(s, secret) {
			t.Errorf("format variant #%d leaked transcript text: %q", i, s)
		}
	}
}

func TestCancellerLifecycle(t *testing.T) {
	c, err := NewCanceller()
	if err != nil {
		t.Fatalf("NewCanceller error: %v", err)
	}
	if err := c.Cancel(0); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("Cancel(0) error = %v, want ErrInvalidArg", err)
	}
	if err := c.Cancel(42); err != nil {
		t.Fatalf("Cancel(42) error: %v", err)
	}
	if err := c.Close(); err != nil {
		t.Fatalf("Close error: %v", err)
	}
	if err := c.Close(); err != nil {
		t.Fatalf("second Close error: %v", err)
	}
	if err := c.Cancel(43); !errors.Is(err, ErrClosed) {
		t.Fatalf("Cancel after Close error = %v, want ErrClosed", err)
	}
}
