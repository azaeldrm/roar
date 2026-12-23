package roar

import (
	"context"
	"errors"
	"os"
	"strings"
	"sync"
	"testing"
	"time"
)

func requireModelAndAudio(t *testing.T) (string, []float32) {
	t.Helper()
	modelPath := os.Getenv("ROAR_TEST_MODEL")
	wavPath := os.Getenv("ROAR_TEST_WAV")
	if modelPath == "" || wavPath == "" {
		t.Skip("skipping real-model test: set ROAR_TEST_MODEL and ROAR_TEST_WAV")
	}
	wavBytes, err := os.ReadFile(wavPath)
	if err != nil {
		t.Fatalf("read ROAR_TEST_WAV: %v", err)
	}
	samples, err := DecodeWAV(wavBytes)
	if err != nil {
		t.Fatalf("DecodeWAV(ROAR_TEST_WAV): %v", err)
	}
	if len(samples) == 0 {
		t.Fatal("ROAR_TEST_WAV decoded to 0 samples")
	}
	return modelPath, samples
}

func openTestEngine(t *testing.T, modelPath string) *Engine {
	t.Helper()
	eng, err := Open(EngineOptions{
		ModelPath: modelPath,
		Backend:   BackendCPU,
		Threads:   4, // <= 8 threads on shared machine
	})
	if err != nil {
		t.Fatalf("Open(test model): %v", err)
	}
	return eng
}

func repeatSamples(src []float32, copies int) []float32 {
	out := make([]float32, 0, len(src)*copies)
	for i := 0; i < copies; i++ {
		out = append(out, src...)
	}
	return out
}

func TestEngineRealModelCore(t *testing.T) {
	modelPath, samples := requireModelAndAudio(t)
	eng := openTestEngine(t, modelPath)
	defer eng.Close()

	if eng.Backend() != BackendCPU {
		t.Fatalf("Backend() = %v, want BackendCPU", eng.Backend())
	}
	if eng.DecoderBackend() != BackendCPU {
		t.Fatalf("DecoderBackend() = %v, want BackendCPU", eng.DecoderBackend())
	}

	// Single piece transcription with explicit language: native result reports it when used.
	tr, err := eng.Transcribe(context.Background(), samples, &RunOptions{Language: "en"})
	if err != nil {
		t.Fatalf("Transcribe error: %v", err)
	}
	if strings.TrimSpace(tr.Text) == "" {
		t.Fatal("Transcribe returned empty text")
	}
	if tr.Language != "en" {
		t.Fatalf("Transcribe(explicit en) Language = %q, want %q", tr.Language, "en")
	}
	if tr.Timings.MelMs <= 0 || tr.Timings.EncodeMs <= 0 || tr.Timings.DecodeMs <= 0 || tr.Timings.TotalMs <= 0 {
		t.Fatalf("expected all timings > 0, got %+v", tr.Timings)
	}

	// Interior NUL in RunOptions rejected without entering C.
	if _, err := eng.Transcribe(context.Background(), samples, &RunOptions{Hints: "bad\x00hint"}); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("Transcribe(NUL hints) error = %v, want ErrInvalidArg", err)
	}
	if _, err := eng.Transcribe(context.Background(), samples, &RunOptions{Language: "e\x00n"}); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("Transcribe(NUL language) error = %v, want ErrInvalidArg", err)
	}

	// Long recording (> 30 s) through TranscribeLong.
	longSamples := repeatSamples(samples, 4) // ~44 s
	if len(longSamples) <= MaxPieceSamples {
		t.Fatalf("expected longSamples > %d, got %d", MaxPieceSamples, len(longSamples))
	}
	longStart := time.Now()
	longTr, err := eng.TranscribeLong(context.Background(), longSamples, false, nil)
	fullLongDur := time.Since(longStart)
	if err != nil {
		t.Fatalf("TranscribeLong error: %v", err)
	}
	if strings.TrimSpace(longTr.Text) == "" {
		t.Fatal("TranscribeLong returned empty text")
	}
	if longTr.Timings.TotalMs <= 0 {
		t.Fatalf("TranscribeLong timings.TotalMs = %f, want > 0", longTr.Timings.TotalMs)
	}

	// Pre-cancelled contexts must never enter C and must match both ErrCancelled and ctx.Err().
	t.Run("cancel_before_start", func(t *testing.T) {
		ctxCanceled, cancel := context.WithCancel(context.Background())
		cancel()
		t0 := time.Now()
		_, err := eng.Transcribe(ctxCanceled, samples, nil)
		elapsed := time.Since(t0)
		if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.Canceled) {
			t.Fatalf("pre-canceled ctx error = %v, want ErrCancelled + context.Canceled", err)
		}
		if elapsed > 50*time.Millisecond {
			t.Fatalf("pre-canceled ctx took %v, expected immediate return without entering C", elapsed)
		}

		ctxDeadline, cancel2 := context.WithDeadline(context.Background(), time.Now().Add(-time.Second))
		defer cancel2()
		_, err = eng.TranscribeLong(ctxDeadline, longSamples, false, nil)
		if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.DeadlineExceeded) {
			t.Fatalf("expired deadline ctx error = %v, want ErrCancelled + context.DeadlineExceeded", err)
		}
	})

	// Low-level Canceller pre-cancel.
	t.Run("low_level_canceller", func(t *testing.T) {
		canc, err := NewCanceller()
		if err != nil {
			t.Fatalf("NewCanceller error: %v", err)
		}
		defer canc.Close()
		if err := canc.Cancel(7); err != nil {
			t.Fatalf("Cancel error: %v", err)
		}
		_, err = eng.Transcribe(context.Background(), samples, &RunOptions{Canceller: canc, Job: 7})
		if !errors.Is(err, ErrCancelled) {
			t.Fatalf("pre-cancelled low-level Canceller error = %v, want ErrCancelled", err)
		}
	})

	// Mid-run cancel from another goroutine on long audio; must return well before a full run,
	// and engine must remain usable afterwards.
	t.Run("cancel_mid_run_and_reuse", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		cancelAfter := 80 * time.Millisecond
		go func() {
			time.Sleep(cancelAfter)
			cancel()
		}()
		t0 := time.Now()
		_, err := eng.TranscribeLong(ctx, longSamples, false, nil)
		elapsed := time.Since(t0)
		if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.Canceled) {
			t.Fatalf("mid-run cancel error = %v, want ErrCancelled + context.Canceled", err)
		}
		// Must return significantly faster than a full TranscribeLong run.
		if fullLongDur > 300*time.Millisecond && elapsed >= fullLongDur*3/4 {
			t.Fatalf("mid-run cancel took %v vs full run %v; did not abort promptly", elapsed, fullLongDur)
		}

		// Engine remains usable after cancel.
		after, err := eng.Transcribe(context.Background(), samples, nil)
		if err != nil {
			t.Fatalf("Transcribe after cancel failed: %v", err)
		}
		if strings.TrimSpace(after.Text) == "" {
			t.Fatal("Transcribe after cancel returned empty text")
		}
	})

	// Run that finishes before cancel takes effect returns the transcript.
	t.Run("finish_before_cancel_returns_transcript", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		defer cancel()
		res, err := eng.Transcribe(ctx, samples, nil)
		if err != nil {
			t.Fatalf("Transcribe error: %v", err)
		}
		cancel()
		if strings.TrimSpace(res.Text) == "" {
			t.Fatal("expected non-empty transcript")
		}
	})
}

func TestEngineConcurrentMixedCancels(t *testing.T) {
	modelPath, samples := requireModelAndAudio(t)
	eng := openTestEngine(t, modelPath)
	defer eng.Close()

	// Use 2 s slice so multiple full runs finish quickly while still exercising contention.
	short := samples
	if len(short) > SampleRate*2 {
		short = samples[:SampleRate*2]
	}

	const workers = 12
	var wg sync.WaitGroup
	errCh := make(chan error, workers)
	successCount := 0
	cancelCount := 0
	var countMu sync.Mutex

	for i := 0; i < workers; i++ {
		i := i
		wg.Add(1)
		go func() {
			defer wg.Done()
			_ = eng.Backend()
			_ = eng.DecoderBackend()

			switch i % 4 {
			case 0:
				// Already cancelled before entering C.
				ctx, cancel := context.WithCancel(context.Background())
				cancel()
				_, err := eng.Transcribe(ctx, short, nil)
				if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.Canceled) {
					errCh <- err
					return
				}
				countMu.Lock()
				cancelCount++
				countMu.Unlock()
			case 1:
				// Short timeout: may cancel while waiting for mutex, mid-run, or finish first.
				ctx, cancel := context.WithTimeout(context.Background(), 20*time.Millisecond)
				defer cancel()
				tr, err := eng.Transcribe(ctx, short, nil)
				if err != nil {
					if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.DeadlineExceeded) {
						errCh <- err
						return
					}
					countMu.Lock()
					cancelCount++
					countMu.Unlock()
				} else if tr == nil {
					errCh <- errors.New("nil transcript with nil error")
					return
				} else {
					countMu.Lock()
					successCount++
					countMu.Unlock()
				}
			case 2:
				// Manual cancel from another goroutine after a brief delay.
				ctx, cancel := context.WithCancel(context.Background())
				go func() {
					time.Sleep(15 * time.Millisecond)
					cancel()
				}()
				tr, err := eng.Transcribe(ctx, short, nil)
				if err != nil {
					if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.Canceled) {
						errCh <- err
						return
					}
					countMu.Lock()
					cancelCount++
					countMu.Unlock()
				} else if tr == nil {
					errCh <- errors.New("nil transcript with nil error")
					return
				} else {
					countMu.Lock()
					successCount++
					countMu.Unlock()
				}
			default:
				// Full run that should succeed.
				tr, err := eng.Transcribe(context.Background(), samples, nil)
				if err != nil {
					errCh <- err
					return
				}
				if strings.TrimSpace(tr.Text) == "" {
					errCh <- errors.New("empty transcript from normal concurrent run")
					return
				}
				countMu.Lock()
				successCount++
				countMu.Unlock()
			}
		}()
	}

	wg.Wait()
	close(errCh)
	for err := range errCh {
		t.Fatalf("concurrent worker error: %v", err)
	}
	if successCount < 3 || cancelCount < 3 {
		t.Fatalf("expected both successes and cancels, got success=%d cancel=%d", successCount, cancelCount)
	}
}

func TestEngineCloseWaitsAndPreventsUseAfterClose(t *testing.T) {
	modelPath, samples := requireModelAndAudio(t)
	eng := openTestEngine(t, modelPath)

	runDone := make(chan error, 1)
	go func() {
		tr, err := eng.Transcribe(context.Background(), samples, nil)
		if err != nil {
			runDone <- err
			return
		}
		if strings.TrimSpace(tr.Text) == "" {
			runDone <- errors.New("empty transcript")
			return
		}
		runDone <- nil
	}()

	// Let the transcription enter the engine lock, then call Close concurrently.
	time.Sleep(25 * time.Millisecond)
	closeDone := make(chan error, 1)
	go func() {
		closeDone <- eng.Close()
	}()

	if err := <-runDone; err != nil {
		t.Fatalf("in-flight Transcribe failed while Close waited: %v", err)
	}
	if err := <-closeDone; err != nil {
		t.Fatalf("Close error: %v", err)
	}
	// Double close is idempotent.
	if err := eng.Close(); err != nil {
		t.Fatalf("second Close error: %v", err)
	}
	// Use after close returns ErrClosed (never crashes).
	if _, err := eng.Transcribe(context.Background(), samples, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("Transcribe after Close error = %v, want ErrClosed", err)
	}
	if _, err := eng.TranscribeLong(context.Background(), samples, false, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("TranscribeLong after Close error = %v, want ErrClosed", err)
	}
}

func TestCancellerClosePendingDoesNotBlockCancel(t *testing.T) {
	modelPath, samples := requireModelAndAudio(t)
	eng := openTestEngine(t, modelPath)
	defer eng.Close()

	longSamples := repeatSamples(samples, 4) // ~44 s
	canc, err := NewCanceller()
	if err != nil {
		t.Fatalf("NewCanceller error: %v", err)
	}

	const jobID int64 = 99
	runDone := make(chan error, 1)
	go func() {
		_, err := eng.TranscribeLong(context.Background(), longSamples, false, &RunOptions{
			Canceller: canc,
			Job:       jobID,
		})
		runDone <- err
	}()

	// Wait for TranscribeLong to enter C holding the canceller.
	time.Sleep(80 * time.Millisecond)

	// Start Close in another goroutine while the run is active.
	closeDone := make(chan error, 1)
	go func() {
		closeDone <- canc.Close()
	}()

	// Wait so Close is pending on the active run.
	time.Sleep(50 * time.Millisecond)

	// Cancel from a third goroutine while Close is pending must return quickly
	// and cancel the active run.
	type cancelResult struct {
		err     error
		elapsed time.Duration
	}
	cancelDone := make(chan cancelResult, 1)
	go func() {
		t0 := time.Now()
		err := canc.Cancel(jobID)
		cancelDone <- cancelResult{err: err, elapsed: time.Since(t0)}
	}()

	select {
	case res := <-cancelDone:
		if res.err != nil {
			t.Fatalf("Cancel while Close pending returned error: %v", res.err)
		}
		if res.elapsed > 500*time.Millisecond {
			t.Fatalf("Cancel while Close pending took %v, expected immediate return", res.elapsed)
		}
	case <-time.After(1 * time.Second):
		// Drain goroutines before failing so engine isn't leaked while running.
		<-runDone
		<-closeDone
		<-cancelDone
		t.Fatal("Cancel hung while Close was pending on an active run")
	}

	runErr := <-runDone
	if !errors.Is(runErr, ErrCancelled) {
		t.Fatalf("TranscribeLong error = %v, want ErrCancelled", runErr)
	}
	if err := <-closeDone; err != nil {
		t.Fatalf("Canceller.Close error: %v", err)
	}
	if err := canc.Cancel(jobID + 1); !errors.Is(err, ErrClosed) {
		t.Fatalf("Cancel after Close completed error = %v, want ErrClosed", err)
	}
	if _, err := eng.Transcribe(context.Background(), samples, &RunOptions{Canceller: canc, Job: jobID + 2}); !errors.Is(err, ErrClosed) {
		t.Fatalf("Transcribe with closed Canceller error = %v, want ErrClosed", err)
	}
}
