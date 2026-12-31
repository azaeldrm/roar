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
	threadsFlag := flag.Int("threads", 0, "CPU thread count (0: engine picks)")
	langFlag := flag.String("lang", "", "optional language code (empty auto-detects)")
	hintsFlag := flag.String("hints", "", "optional \", \"-separated hints")
	flag.Parse()

	if *modelFlag == "" || *wavFlag == "" || *outFlag == "" {
		fmt.Fprintln(os.Stderr, "usage: transcribe -model <path.gguf> -wav <audio.wav> -out <transcript.txt>")
		os.Exit(2)
	}

	eng, err := roar.Load(roar.Options{
		ModelPath: *modelFlag,
		Route:     roar.RouteAuto,
		Threads:   *threadsFlag,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "load engine: %v\n", err)
		os.Exit(1)
	}
	defer eng.Close()

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	res, err := eng.TranscribeFile(ctx, *wavFlag, &roar.TranscribeOptions{
		Language: *langFlag,
		Hints:    *hintsFlag,
	})
	if err != nil {
		fmt.Fprintf(os.Stderr, "transcribe: %v\n", err)
		os.Exit(1)
	}

	if err := os.WriteFile(*outFlag, []byte(res.Text+"\n"), 0o600); err != nil {
		fmt.Fprintf(os.Stderr, "write output: %v\n", err)
		os.Exit(1)
	}

	fmt.Fprintf(os.Stderr, "route=%s detail=%q lang=%q total_ms=%.1f bytes=%d\n",
		res.Route, res.RouteDetail, res.Language, res.TotalMs, len(res.Text))
}
