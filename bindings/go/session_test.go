package roar

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type fakeTranscribeCall struct {
	samplesLen int
	hints      string
	language   string
}

type fakeTranscriber struct {
	be           Backend
	strict       bool
	acceptsHints bool
	closed       atomic.Bool

	delay     time.Duration
	failAt    int // 1-based piece index to fail, 0 = never
	failErr   error
	detectLng string

	mu    sync.Mutex
	calls []fakeTranscribeCall
}

func (f *fakeTranscriber) transcribe(ctx context.Context, samples []float32, opts *RunOptions) (*Transcript, error) {
	if f.closed.Load() {
		return nil, ErrClosed
	}
	if err := ctx.Err(); err != nil {
		return nil, &Error{Status: StatusCancelled, Op: "fake_transcribe", Cause: err}
	}
	if f.delay > 0 {
		select {
		case <-time.After(f.delay):
		case <-ctx.Done():
			return nil, &Error{Status: StatusCancelled, Op: "fake_transcribe", Cause: ctx.Err()}
		}
	}

	var hints, lang string
	if opts != nil {
		hints = opts.Hints
		lang = opts.Language
	}
	f.mu.Lock()
	f.calls = append(f.calls, fakeTranscribeCall{
		samplesLen: len(samples),
		hints:      hints,
		language:   lang,
	})
	callNum := len(f.calls)
	f.mu.Unlock()

	if f.failAt > 0 && callNum == f.failAt {
		if f.failErr != nil {
			return nil, f.failErr
		}
		return nil, &Error{Status: StatusFailed, Op: "fake_transcribe", Detail: "injected failure"}
	}

	// Mirror refreshed C library: returns explicit language when used, or detected language.
	outLang := lang
	if outLang == "" {
		outLang = f.detectLng
		if outLang == "" {
			outLang = "en"
		}
	}
	return &Transcript{
		Text:     fmt.Sprintf("chunk%d", callNum),
		Language: outLang,
		Detail:   "ok",
		Timings:  Timings{MelMs: 1, EncodeMs: 2, DecodeMs: 3, TotalMs: 6},
	}, nil
}

func (f *fakeTranscriber) backend() Backend          { return f.be }
func (f *fakeTranscriber) strictDefault() bool       { return f.strict }
func (f *fakeTranscriber) acceptsHintsDefault() bool { return f.acceptsHints }
func (f *fakeTranscriber) isClosed() bool            { return f.closed.Load() }

func (f *fakeTranscriber) recordedCalls() []fakeTranscribeCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]fakeTranscribeCall, len(f.calls))
	copy(out, f.calls)
	return out
}

func float32ToPCM16(samples []float32) []int16 {
	out := make([]int16, len(samples))
	for i, v := range samples {
		clamped := float64(v)
		if clamped > 1.0 {
			clamped = 1.0
		} else if clamped < -1.0 {
			clamped = -1.0
		}
		out[i] = int16(math.Round(clamped * 32767.0))
	}
	return out
}

func TestDictationPrivacyFormatting(t *testing.T) {
	const secret = "PRIVATE_DICTATION_CANARY_88412"
	d := Dictation{
		Text:            secret,
		Language:        "en",
		AudioMs:         3500,
		Pieces:          2,
		Timings:         Timings{MelMs: 1, EncodeMs: 2, DecodeMs: 3, TotalMs: 6},
		WaitAfterStopMs: 12.5,
	}
	variants := []string{
		d.String(),
		(&d).String(),
		fmt.Sprintf("%s", d),
		fmt.Sprintf("%s", &d),
		fmt.Sprintf("%v", d),
		fmt.Sprintf("%v", &d),
		fmt.Sprintf("%+v", d),
		fmt.Sprintf("%+v", &d),
		fmt.Sprintf("%#v", d),
		fmt.Sprintf("%#v", &d),
	}
	for i, s := range variants {
		if strings.Contains(s, secret) {
			t.Errorf("Dictation format #%d leaked text: %q", i, s)
		}
	}
}

func TestSessionFakeEngineBehaviors(t *testing.T) {
	baseGoroutines := runtime.NumGoroutine()
	t.Cleanup(func() {
		waitForGoroutines(t, baseGoroutines+2)
	})

	loud := synthSineInt16(sessionBlockSamples, 440, 0.25)
	quiet := synthSineInt16(sessionBlockSamples, 440, 0.0005)
	zeros := make([]int16, sessionBlockSamples)

	t.Run("arbitrary_block_sizes_levels_and_drop_oldest", func(t *testing.T) {
		ft := &fakeTranscriber{be: BackendCPU, acceptsHints: true, detectLng: "es"}
		var cbCount atomic.Int32
		var lastElapsed atomic.Int64
		s, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{
			Hints:       "RoarVoice",
			LevelBuffer: 2, // tiny channel: Feed must drop oldest and never block
			OnLevel: func(ev LevelEvent) {
				cbCount.Add(1)
				lastElapsed.Store(ev.ElapsedMs)
			},
		})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}

		// Build 2.025 s of speech (32400 samples = 40 full 800-sample blocks + 400 partial tail).
		full := synthSineInt16(SampleRate*2+400, 440, 0.25)
		chunkSizes := []int{1, 17, 333, 800, 2500, 777}
		pos := 0
		for ci := 0; pos < len(full); ci++ {
			sz := chunkSizes[ci%len(chunkSizes)]
			if pos+sz > len(full) {
				sz = len(full) - pos
			}
			if err := s.Feed(full[pos : pos+sz]); err != nil {
				t.Fatalf("Feed error: %v", err)
			}
			pos += sz
		}

		// Channel should hold the latest 2 events (oldest dropped without blocking Feed).
		if got := cbCount.Load(); got != 40 {
			t.Fatalf("OnLevel calls before Finish = %d, want 40", got)
		}

		d, err := s.Finish(context.Background())
		if err != nil {
			t.Fatalf("Finish error: %v", err)
		}
		// Partial last 400-sample block processed at Finish -> 41st level event.
		if got := cbCount.Load(); got != 41 {
			t.Fatalf("OnLevel calls after Finish = %d, want 41", got)
		}
		if lastElapsed.Load() < 2000 {
			t.Fatalf("lastElapsed = %d ms, want >= 2000", lastElapsed.Load())
		}
		if d.Pieces != 1 || d.Language != "es" || d.AudioMs <= 0 || d.Timings.TotalMs != 6 {
			t.Fatalf("unexpected Dictation metadata: %s", d)
		}
		calls := ft.recordedCalls()
		if len(calls) != 1 || calls[0].hints != "RoarVoice" || calls[0].language != "" {
			t.Fatalf("unexpected transcribe calls: %+v", calls)
		}

		// Channel must be closed after Finish.
		drained := 0
		for range s.Levels() {
			drained++
		}
		if drained > 2 {
			t.Fatalf("drained %d events from capacity-2 channel", drained)
		}

		// Finish twice returns ErrClosed, never hangs.
		if _, err := s.Finish(context.Background()); !errors.Is(err, ErrClosed) {
			t.Fatalf("second Finish error = %v, want ErrClosed", err)
		}
		// Feed after Finish returns ErrClosed.
		if err := s.Feed(loud); !errors.Is(err, ErrClosed) {
			t.Fatalf("Feed after Finish error = %v, want ErrClosed", err)
		}
		// Close after Finish is idempotent.
		if err := s.Close(); err != nil {
			t.Fatalf("Close after Finish error: %v", err)
		}
	})

	t.Run("muted_immediate_and_on_finish", func(t *testing.T) {
		ft := &fakeTranscriber{be: BackendCPU}
		s, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		defer s.Close()

		var feedErr error
		for i := 0; i < 30; i++ {
			if err := s.Feed(zeros); err != nil {
				feedErr = err
				break
			}
		}
		if !errors.Is(feedErr, ErrMuted) {
			t.Fatalf("Feed(zeros) error = %v, want ErrMuted", feedErr)
		}
		// Subsequent Feed and Finish also report ErrMuted.
		if err := s.Feed(loud); !errors.Is(err, ErrMuted) {
			t.Fatalf("Feed after muted error = %v, want ErrMuted", err)
		}
		if _, err := s.Finish(context.Background()); !errors.Is(err, ErrMuted) {
			t.Fatalf("Finish after muted error = %v, want ErrMuted", err)
		}
	})

	t.Run("silent_returns_err_no_speech", func(t *testing.T) {
		ft := &fakeTranscriber{be: BackendCPU, strict: true}
		s, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		for i := 0; i < 30; i++ {
			if err := s.Feed(quiet); err != nil {
				t.Fatalf("Feed(quiet) error: %v", err)
			}
		}
		if _, err := s.Finish(context.Background()); !errors.Is(err, ErrNoSpeech) {
			t.Fatalf("Finish(silent) error = %v, want ErrNoSpeech", err)
		}
	})

	t.Run("min_ms_defaults_and_language_carryover_and_no_hints", func(t *testing.T) {
		// Non-CPU backend defaults min_ms to 12000 -> 13 s loud + 1 s quiet cuts live!
		ftAccel := &fakeTranscriber{be: BackendVulkan, acceptsHints: false, detectLng: "fr"}
		s, err := startSessionWithTranscriber(context.Background(), ftAccel, SessionOptions{
			Hints: "ShouldNotBePassedToEngine",
		})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		// 13 s loud, 1 s quiet, 2 s loud -> 1 live cut + 1 tail piece = 2 pieces.
		for i := 0; i < 260; i++ {
			if err := s.Feed(loud); err != nil {
				t.Fatalf("Feed loud error: %v", err)
			}
		}
		for i := 0; i < 20; i++ {
			if err := s.Feed(quiet); err != nil {
				t.Fatalf("Feed quiet error: %v", err)
			}
		}
		for i := 0; i < 40; i++ {
			if err := s.Feed(loud); err != nil {
				t.Fatalf("Feed tail loud error: %v", err)
			}
		}
		d, err := s.Finish(context.Background())
		if err != nil {
			t.Fatalf("Finish error: %v", err)
		}
		if d.Pieces != 2 {
			t.Fatalf("accel Pieces = %d, want 2", d.Pieces)
		}
		if d.Language != "fr" {
			t.Fatalf("accel Language = %q, want fr", d.Language)
		}
		if d.Timings.TotalMs != 12 {
			t.Fatalf("summed TotalMs = %f, want 12", d.Timings.TotalMs)
		}
		calls := ftAccel.recordedCalls()
		if len(calls) != 2 {
			t.Fatalf("calls = %d, want 2", len(calls))
		}
		// Piece 0 auto-detected "fr", piece 1 received "fr"; neither received hints because acceptsHints=false.
		if calls[0].language != "" || calls[1].language != "fr" {
			t.Fatalf("language carry-over mismatch: %+v", calls)
		}
		if calls[0].hints != "" || calls[1].hints != "" {
			t.Fatalf("hints leaked to non-hints model: %+v", calls)
		}

		// CPU backend defaults min_ms to 30000 -> same 16 s clip stays 1 single piece!
		ftCPU := &fakeTranscriber{be: BackendCPU, acceptsHints: true}
		sCPU, err := startSessionWithTranscriber(context.Background(), ftCPU, SessionOptions{
			Language: "DE",
			Hints:    "MyHint",
		})
		if err != nil {
			t.Fatalf("startSession CPU error: %v", err)
		}
		for i := 0; i < 260; i++ {
			_ = sCPU.Feed(loud)
		}
		for i := 0; i < 20; i++ {
			_ = sCPU.Feed(quiet)
		}
		for i := 0; i < 40; i++ {
			_ = sCPU.Feed(loud)
		}
		dCPU, err := sCPU.Finish(context.Background())
		if err != nil {
			t.Fatalf("Finish CPU error: %v", err)
		}
		if dCPU.Pieces != 1 || dCPU.Language != "de" {
			t.Fatalf("CPU single piece mismatch: %s", dCPU)
		}
		cpuCalls := ftCPU.recordedCalls()
		if len(cpuCalls) != 1 || cpuCalls[0].language != "de" || cpuCalls[0].hints != "MyHint" {
			t.Fatalf("CPU call mismatch: %+v", cpuCalls)
		}
	})

	t.Run("failed_piece_stops_later_pieces", func(t *testing.T) {
		injected := &Error{Status: StatusFailed, Op: "transcribe", Detail: "boom"}
		ft := &fakeTranscriber{be: BackendVulkan, failAt: 1, failErr: injected}
		s, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{MinMs: 12000})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		// Trigger 2 live cuts + 1 tail.
		for round := 0; round < 2; round++ {
			for i := 0; i < 260; i++ {
				_ = s.Feed(loud)
			}
			for i := 0; i < 20; i++ {
				_ = s.Feed(quiet)
			}
		}
		for i := 0; i < 40; i++ {
			_ = s.Feed(loud)
		}
		_, err = s.Finish(context.Background())
		if !errors.Is(err, ErrFailed) {
			t.Fatalf("Finish after piece failure = %v, want ErrFailed", err)
		}
		if got := len(ft.recordedCalls()); got != 1 {
			t.Fatalf("transcribe calls after piece 1 failed = %d, want 1", got)
		}
	})

	t.Run("callback_panic_and_callback_cancel_no_deadlock", func(t *testing.T) {
		// 1. Panicking callback doesn't break session.
		ft := &fakeTranscriber{be: BackendCPU}
		s, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{
			OnLevel: func(LevelEvent) { panic("callback boom") },
		})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		for i := 0; i < 30; i++ {
			if err := s.Feed(loud); err != nil {
				t.Fatalf("Feed with panicking OnLevel error: %v", err)
			}
		}
		if _, err := s.Finish(context.Background()); err != nil {
			t.Fatalf("Finish with panicking OnLevel error: %v", err)
		}

		// 2. Callback calling Cancel() does not deadlock.
		var sess *Session
		ft2 := &fakeTranscriber{be: BackendCPU}
		sess, err = startSessionWithTranscriber(context.Background(), ft2, SessionOptions{
			OnLevel: func(LevelEvent) { sess.Cancel() },
		})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		if err := sess.Feed(loud); err != nil {
			t.Fatalf("first Feed error: %v", err)
		}
		if err := sess.Feed(loud); !errors.Is(err, ErrCancelled) {
			t.Fatalf("Feed after Cancel in OnLevel = %v, want ErrCancelled", err)
		}
		if _, err := sess.Finish(context.Background()); !errors.Is(err, ErrCancelled) {
			t.Fatalf("Finish after Cancel in OnLevel = %v, want ErrCancelled", err)
		}
	})

	t.Run("pre_cancelled_ctx_and_ctx_cancel_and_close_unfinished", func(t *testing.T) {
		ft := &fakeTranscriber{be: BackendCPU}
		canceledCtx, cancel := context.WithCancel(context.Background())
		cancel()
		if _, err := startSessionWithTranscriber(canceledCtx, ft, SessionOptions{}); !errors.Is(err, ErrCancelled) || !errors.Is(err, context.Canceled) {
			t.Fatalf("pre-cancelled StartSession error = %v, want ErrCancelled + context.Canceled", err)
		}

		// Cancel via startCtx while session is open.
		liveCtx, cancelLive := context.WithCancel(context.Background())
		s, err := startSessionWithTranscriber(liveCtx, ft, SessionOptions{})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		_ = s.Feed(loud)
		cancelLive()
		// Wait briefly for AfterFunc to propagate.
		deadline := time.Now().Add(time.Second)
		for time.Now().Before(deadline) {
			if err := s.Feed(loud); errors.Is(err, ErrCancelled) && errors.Is(err, context.Canceled) {
				break
			}
			time.Sleep(5 * time.Millisecond)
		}
		_, err = s.Finish(context.Background())
		if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.Canceled) {
			t.Fatalf("Finish after startCtx cancel = %v, want ErrCancelled + context.Canceled", err)
		}

		// Close on unfinished session cancels and cleans up.
		ftSlow := &fakeTranscriber{be: BackendVulkan, delay: 500 * time.Millisecond}
		s2, err := startSessionWithTranscriber(context.Background(), ftSlow, SessionOptions{MinMs: 12000})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		for i := 0; i < 260; i++ {
			_ = s2.Feed(loud)
		}
		for i := 0; i < 20; i++ {
			_ = s2.Feed(quiet)
		}
		t0 := time.Now()
		if err := s2.Close(); err != nil {
			t.Fatalf("Close unfinished error: %v", err)
		}
		if time.Since(t0) > 300*time.Millisecond {
			t.Fatalf("Close unfinished took %v, expected immediate cancel", time.Since(t0))
		}
		if err := s2.Close(); err != nil {
			t.Fatalf("second Close error: %v", err)
		}
		if _, err := s2.Finish(context.Background()); !errors.Is(err, ErrClosed) {
			t.Fatalf("Finish after Close = %v, want ErrClosed", err)
		}
	})

	t.Run("continuous_over_30s_edge_cut_and_overlap_merge", func(t *testing.T) {
		ft := &fakeTranscriber{be: BackendCPU, acceptsHints: true, detectLng: "en"}
		s, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		// 33 s of continuous loud audio triggers a 30 s edge cut with overlap on piece 2.
		for i := 0; i < 660; i++ {
			if err := s.Feed(loud); err != nil {
				t.Fatalf("Feed error: %v", err)
			}
		}
		d, err := s.Finish(context.Background())
		if err != nil {
			t.Fatalf("Finish error: %v", err)
		}
		if d.Pieces < 2 || d.Language != "en" || strings.TrimSpace(d.Text) == "" {
			t.Fatalf("edge cut result mismatch: %s", d)
		}
	})
}

func TestSessionConcurrency24RoundsFakeEngine(t *testing.T) {
	baseGoroutines := runtime.NumGoroutine()
	t.Cleanup(func() {
		waitForGoroutines(t, baseGoroutines+2)
	})

	loud := synthSineInt16(sessionBlockSamples, 440, 0.25)
	quiet := synthSineInt16(sessionBlockSamples, 440, 0.0005)

	for round := 0; round < 24; round++ {
		ft := &fakeTranscriber{
			be:           BackendVulkan,
			acceptsHints: round%2 == 0,
			delay:        15 * time.Millisecond,
		}
		ctx, cancelStart := context.WithCancel(context.Background())
		s, err := startSessionWithTranscriber(ctx, ft, SessionOptions{
			MinMs:       12000,
			LevelBuffer: 4,
			OnLevel: func(ev LevelEvent) {
				if round%6 == 0 {
					panic("round panic")
				}
			},
		})
		if err != nil {
			cancelStart()
			t.Fatalf("round %d startSession error: %v", round, err)
		}

		// Concurrent level consumer.
		var readerWG sync.WaitGroup
		readerWG.Add(1)
		go func() {
			defer readerWG.Done()
			for range s.Levels() {
			}
		}()

		switch round % 4 {
		case 0:
			// Normal streamed finish (>12 s + pause + tail).
			for i := 0; i < 260; i++ {
				_ = s.Feed(loud)
			}
			for i := 0; i < 20; i++ {
				_ = s.Feed(quiet)
			}
			for i := 0; i < 25; i++ {
				_ = s.Feed(loud)
			}
			d, err := s.Finish(context.Background())
			if err != nil || d.Pieces < 2 {
				cancelStart()
				readerWG.Wait()
				t.Fatalf("round %d normal finish: d=%v err=%v", round, d, err)
			}
		case 1:
			// Concurrent Cancel during Finish.
			for i := 0; i < 260; i++ {
				_ = s.Feed(loud)
			}
			for i := 0; i < 20; i++ {
				_ = s.Feed(quiet)
			}
			go func() {
				time.Sleep(5 * time.Millisecond)
				s.Cancel()
			}()
			_, err := s.Finish(context.Background())
			if err != nil && !errors.Is(err, ErrCancelled) {
				cancelStart()
				readerWG.Wait()
				t.Fatalf("round %d cancel-during-finish unexpected err: %v", round, err)
			}
		case 2:
			// Finish timeout via finishCtx.
			ft.delay = 200 * time.Millisecond
			for i := 0; i < 40; i++ {
				_ = s.Feed(loud)
			}
			fctx, fcancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
			_, err := s.Finish(fctx)
			fcancel()
			if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.DeadlineExceeded) {
				cancelStart()
				readerWG.Wait()
				t.Fatalf("round %d finish timeout err = %v, want ErrCancelled + DeadlineExceeded", round, err)
			}
		case 3:
			// Concurrent startCtx cancel + Close.
			for i := 0; i < 40; i++ {
				_ = s.Feed(loud)
			}
			var wg sync.WaitGroup
			wg.Add(2)
			go func() {
				defer wg.Done()
				cancelStart()
			}()
			go func() {
				defer wg.Done()
				_ = s.Close()
			}()
			wg.Wait()
		}

		cancelStart()
		_ = s.Close()
		readerWG.Wait()
	}
}

func TestOpenModelTranscribeFileAndRealModelSession(t *testing.T) {
	modelPath, samples := requireModelAndAudio(t)

	// Register local model in ModelStore to verify OpenModel carries Strict and Hints.
	store := NewModelStore(t.TempDir())
	if err := store.Register(CustomModel{
		ID:     "local-test-whisper",
		Path:   modelPath,
		Strict: false,
	}); err != nil {
		t.Fatalf("Register(local test model) error: %v", err)
	}
	stored, err := store.Ensure(context.Background(), "local-test-whisper", nil)
	if err != nil {
		t.Fatalf("Ensure(local test model) error: %v", err)
	}

	eng, err := OpenModel(stored, EngineOptions{
		Backend: BackendCPU,
		Threads: 4,
	})
	if err != nil {
		t.Fatalf("OpenModel error: %v", err)
	}
	defer eng.Close()

	if eng.Strict() != false || eng.AcceptsHints() != true {
		t.Fatalf("OpenModel metadata = (strict=%v, hints=%v), want (false, true)", eng.Strict(), eng.AcceptsHints())
	}

	// 1. TranscribeFile on short (<30 s) and long (>30 s) WAV files.
	tmpDir := t.TempDir()
	shortWAVPath := filepath.Join(tmpDir, "short.wav")
	shortWAVBytes, err := EncodeWAV(samples)
	if err != nil {
		t.Fatalf("EncodeWAV(short) error: %v", err)
	}
	if err := os.WriteFile(shortWAVPath, shortWAVBytes, 0o644); err != nil {
		t.Fatalf("write short.wav: %v", err)
	}

	shortTr, err := eng.TranscribeFile(context.Background(), shortWAVPath, nil)
	if err != nil {
		t.Fatalf("TranscribeFile(short) error: %v", err)
	}
	if strings.TrimSpace(shortTr.Text) == "" {
		t.Fatal("TranscribeFile(short) returned empty text")
	}

	// Build a >30 s clip with 1.5 s silences between 3 repetitions of the test WAV (~36 s).
	silenceFloat := make([]float32, SampleRate*3/2)
	longAudio := make([]float32, 0, len(samples)*3+len(silenceFloat)*2)
	longAudio = append(longAudio, samples...)
	longAudio = append(longAudio, silenceFloat...)
	longAudio = append(longAudio, samples...)
	longAudio = append(longAudio, silenceFloat...)
	longAudio = append(longAudio, samples...)
	if len(longAudio) <= MaxPieceSamples {
		t.Fatalf("expected longAudio > 30 s, got %d samples", len(longAudio))
	}

	longWAVPath := filepath.Join(tmpDir, "long.wav")
	longWAVBytes, err := EncodeWAV(longAudio)
	if err != nil {
		t.Fatalf("EncodeWAV(long) error: %v", err)
	}
	if err := os.WriteFile(longWAVPath, longWAVBytes, 0o644); err != nil {
		t.Fatalf("write long.wav: %v", err)
	}

	longFileTr, err := eng.TranscribeFile(context.Background(), longWAVPath, nil)
	if err != nil {
		t.Fatalf("TranscribeFile(long) error: %v", err)
	}
	longWords := len(strings.Fields(longFileTr.Text))
	if longWords == 0 {
		t.Fatal("TranscribeFile(long) returned 0 words")
	}

	// 2. Real-model streaming Session feeding the >30 s clip in real-size 50 ms blocks
	// faster than real time, comparing word count with long form without printing text.
	pcm16 := float32ToPCM16(longAudio)
	var levelEvents atomic.Int32
	sess, err := eng.NewSession(SessionOptions{
		MinMs: 12000, // force live cuts on CPU too so streaming path executes end-to-end
		OnLevel: func(ev LevelEvent) {
			levelEvents.Add(1)
		},
	})
	if err != nil {
		t.Fatalf("NewSession error: %v", err)
	}
	for off := 0; off < len(pcm16); off += sessionBlockSamples {
		end := off + sessionBlockSamples
		if end > len(pcm16) {
			end = len(pcm16)
		}
		if err := sess.Feed(pcm16[off:end]); err != nil {
			t.Fatalf("Session.Feed error: %v", err)
		}
	}
	dict, err := sess.Finish(context.Background())
	if err != nil {
		t.Fatalf("Session.Finish error: %v", err)
	}
	streamWords := len(strings.Fields(dict.Text))
	if streamWords == 0 {
		t.Fatal("streaming Session returned 0 words")
	}
	if dict.Pieces < 2 {
		t.Fatalf("streaming Session pieces = %d, want >= 2", dict.Pieces)
	}
	if dict.Language == "" {
		t.Fatal("streaming Session returned empty language")
	}
	if dict.AudioMs <= 0 || dict.Timings.TotalMs <= 0 {
		t.Fatalf("unexpected streaming timings/audioMs: %s", dict)
	}
	if levelEvents.Load() < 500 {
		t.Fatalf("expected >= 500 level events for >30 s audio, got %d", levelEvents.Load())
	}
	// Compare word counts without ever printing either transcript.
	minWords := longWords / 2
	if minWords < 5 {
		minWords = 5
	}
	if streamWords < minWords {
		t.Fatalf("streaming word count (%d) much lower than long-form (%d)", streamWords, longWords)
	}

	// 3. Real-model session mid-run cancel (3 rounds) + engine stays usable afterwards.
	for round := 0; round < 3; round++ {
		baseG := runtime.NumGoroutine()
		ctx, cancel := context.WithCancel(context.Background())
		cs, err := StartSession(ctx, eng, SessionOptions{MinMs: 12000})
		if err != nil {
			cancel()
			t.Fatalf("cancel round %d StartSession error: %v", round, err)
		}
		for off := 0; off < len(pcm16); off += sessionBlockSamples {
			end := off + sessionBlockSamples
			if end > len(pcm16) {
				end = len(pcm16)
			}
			if err := cs.Feed(pcm16[off:end]); err != nil {
				break
			}
		}
		go func() {
			time.Sleep(80 * time.Millisecond)
			cancel()
		}()
		_, err = cs.Finish(context.Background())
		cancel()
		if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.Canceled) {
			t.Fatalf("cancel round %d Finish error = %v, want ErrCancelled + context.Canceled", round, err)
		}
		waitForGoroutines(t, baseG+2)
	}

	// Engine remains usable after cancelled sessions.
	afterTr, err := eng.Transcribe(context.Background(), samples, nil)
	if err != nil {
		t.Fatalf("Transcribe after cancelled sessions failed: %v", err)
	}
	if strings.TrimSpace(afterTr.Text) == "" {
		t.Fatal("Transcribe after cancelled sessions returned empty text")
	}
}
