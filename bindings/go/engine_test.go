package roar

import (
	"context"
	"errors"
	"os"
	"strings"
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
	eng, err := Load(Options{
		ModelPath: modelPath,
		Route:     RouteCPU,
		Threads:   4,
	})
	if err != nil {
		t.Fatalf("Load(test model): %v", err)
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

	if eng.Route() != RouteCPU {
		t.Fatalf("Route() = %v, want RouteCPU", eng.Route())
	}
	info, err := eng.ModelInfo()
	if err != nil || info.ID == "" {
		t.Fatalf("ModelInfo() = (%+v, %v), want non-empty ID", info, err)
	}

	res, err := eng.Transcribe(context.Background(), samples, &TranscribeOptions{Language: "en"})
	if err != nil {
		t.Fatalf("Transcribe error: %v", err)
	}
	if strings.TrimSpace(res.Text) == "" {
		t.Fatal("Transcribe returned empty text")
	}
	if res.Language != "en" {
		t.Fatalf("Transcribe(explicit en) Language = %q, want %q", res.Language, "en")
	}
	if res.MelMs <= 0 || res.EncodeMs <= 0 || res.DecodeMs <= 0 || res.TotalMs <= 0 {
		t.Fatalf("expected all timings > 0, got %+v", res.Timings())
	}

	if _, err := eng.Transcribe(context.Background(), samples, &TranscribeOptions{Hints: "bad\x00hint"}); !errors.Is(err, ErrInvalidUse) {
		t.Fatalf("Transcribe(NUL hints) error = %v, want ErrInvalidUse", err)
	}
	if _, err := eng.Transcribe(context.Background(), samples, &TranscribeOptions{Language: "e\x00n"}); !errors.Is(err, ErrInvalidUse) {
		t.Fatalf("Transcribe(NUL language) error = %v, want ErrInvalidUse", err)
	}

	longSamples := repeatSamples(samples, 4)
	longRes, err := eng.Transcribe(context.Background(), longSamples, nil)
	if err != nil {
		t.Fatalf("Transcribe(long) error: %v", err)
	}
	if strings.TrimSpace(longRes.Text) == "" {
		t.Fatal("Transcribe(long) returned empty text")
	}

	ctxCanceled, cancel := context.WithCancel(context.Background())
	cancel()
	_, err = eng.Transcribe(ctxCanceled, samples, nil)
	if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.Canceled) {
		t.Fatalf("pre-canceled ctx error = %v, want ErrCancelled + context.Canceled", err)
	}

	ctx, cancel2 := context.WithCancel(context.Background())
	go func() {
		time.Sleep(80 * time.Millisecond)
		cancel2()
	}()
	_, err = eng.Transcribe(ctx, longSamples, nil)
	if !errors.Is(err, ErrCancelled) || !errors.Is(err, context.Canceled) {
		t.Fatalf("mid-run cancel error = %v, want ErrCancelled + context.Canceled", err)
	}

	after, err := eng.Transcribe(context.Background(), samples, nil)
	if err != nil || strings.TrimSpace(after.Text) == "" {
		t.Fatalf("Transcribe after cancel = (%v, %v), want success", after, err)
	}
}

func TestEngineCloseWaitsAndPreventsUseAfterClose(t *testing.T) {
	modelPath, samples := requireModelAndAudio(t)
	eng := openTestEngine(t, modelPath)

	if err := eng.Close(); err != nil {
		t.Fatalf("Close error: %v", err)
	}
	if err := eng.Close(); err != nil {
		t.Fatalf("second Close error: %v", err)
	}
	if _, err := eng.Transcribe(context.Background(), samples, nil); !errors.Is(err, ErrClosed) {
		t.Fatalf("Transcribe after Close error = %v, want ErrClosed", err)
	}
}
