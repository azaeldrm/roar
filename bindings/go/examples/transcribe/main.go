package main

import (
	"context"
	"flag"
	"fmt"
	"os"
	"os/signal"
	"syscall"

	roar "github.com/azaeldrm/roar/bindings/go"
)

func main() {
	modelFlag := flag.String("model", os.Getenv("ROAR_TEST_MODEL"), "path to Roar GGUF model (default $ROAR_TEST_MODEL)")
	wavFlag := flag.String("wav", os.Getenv("ROAR_TEST_WAV"), "path to 16 kHz mono WAV file (default $ROAR_TEST_WAV)")
	outFlag := flag.String("out", "", "path to write the transcript file (required; transcript is never printed to logs)")
	threadsFlag := flag.Int("threads", 4, "CPU thread count (1..8)")
	langFlag := flag.String("lang", "", "optional language code (empty auto-detects)")
	hintsFlag := flag.String("hints", "", "optional \", \"-separated hints")
	flag.Parse()

	if *modelFlag == "" || *wavFlag == "" || *outFlag == "" {
		fmt.Fprintln(os.Stderr, "usage: transcribe -model <path.gguf> -wav <audio.wav> -out <transcript.txt>")
		os.Exit(2)
	}

	eng, err := roar.Open(roar.EngineOptions{
		ModelPath: *modelFlag,
		Backend:   roar.BackendAuto,
		Threads:   *threadsFlag,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "open engine: %v\n", err)
		os.Exit(1)
	}
	defer eng.Close()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	tr, err := eng.TranscribeFile(ctx, *wavFlag, &roar.RunOptions{
		Language: *langFlag,
		Hints:    *hintsFlag,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "transcribe: %v\n", err)
		os.Exit(1)
	}

	if err := os.WriteFile(*outFlag, []byte(tr.Text+"\n"), 0o600); err != nil {
		fmt.Fprintf(os.Stderr, "write output: %v\n", err)
		os.Exit(1)
	}

	fmt.Fprintf(os.Stderr, "backend=%s decoder=%s lang=%q total_ms=%.1f bytes=%d\n",
		eng.Backend(), eng.DecoderBackend(), tr.Language, tr.Timings.TotalMs, len(tr.Text))
}
