package roar

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

type failHookTranscriber struct {
	be     Backend
	onCall func() (*Transcript, error)
}

func (f *failHookTranscriber) transcribe(_ context.Context, _ []float32, _ *RunOptions) (*Transcript, error) {
	return f.onCall()
}
func (f *failHookTranscriber) backend() Backend          { return f.be }
func (f *failHookTranscriber) strictDefault() bool       { return false }
func (f *failHookTranscriber) acceptsHintsDefault() bool { return true }
func (f *failHookTranscriber) isClosed() bool            { return false }

func TestLivePrivacyFormatting(t *testing.T) {
	const secret = "PRIVATE_LIVE_CANARY_42"
	lt := LiveTranscript{Committed: secret, Partial: " " + secret}
	lu := LiveUpdate{Committed: secret, Partial: " " + secret, Language: "en", Changed: true, Done: false}
	lj := LiveJob{FinalPhrase: true, Start: 0, End: 16000, Samples: 17600, Hints: secret, Language: "en"}

	for i, s := range []string{
		lt.String(), lt.GoString(), fmt.Sprintf("%v", lt), fmt.Sprintf("%#v", lt),
		lu.String(), lu.GoString(), fmt.Sprintf("%v", lu), fmt.Sprintf("%#v", lu),
		lj.String(), lj.GoString(), fmt.Sprintf("%v", lj), fmt.Sprintf("%#v", lj),
	} {
		if strings.Contains(s, secret) {
			t.Errorf("live format #%d leaked secret text: %q", i, s)
		}
	}
}

func TestLiveLowLevelLifecycleAndNextAccept(t *testing.T) {
	opts := DefaultLiveOptions()
	if opts.FirstMs != 800 || opts.IntervalMs != 0 || opts.MinMs != 2000 || opts.MaxMs != 20000 || opts.PauseMs != 700 {
		t.Fatalf("unexpected default LiveOptions: %+v", opts)
	}

	// Bad options rejected.
	bad := opts
	bad.MaxMs = 30001
	if _, err := NewLive(&bad); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("NewLive(bad MaxMs) err = %v, want ErrInvalidArg", err)
	}
	bad = opts
	bad.Hints = "a\x00b"
	if _, err := NewLive(&bad); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("NewLive(NUL hints) err = %v, want ErrInvalidArg", err)
	}

	live, err := NewLive(nil)
	if err != nil {
		t.Fatalf("NewLive(nil) error: %v", err)
	}
	defer live.Close()

	// Feed int16 speech to trigger a guess.
	loud := synthSineInt16(SampleRate, 440, 0.3)
	fed, err := live.Feed(loud)
	if err != nil {
		t.Fatalf("Feed error: %v", err)
	}
	if !fed.Ready || fed.Muted {
		t.Fatalf("unexpected fed after 1 s loud: %+v", fed)
	}

	job, ok, err := live.Next()
	if err != nil || !ok {
		t.Fatalf("Next() = (%+v, %v, %v), want job", job, ok, err)
	}
	if job.FinalPhrase {
		t.Fatalf("expected guess job first, got final phrase")
	}
	buf := make([]float32, job.Samples)
	if err := live.Audio(buf); err != nil {
		t.Fatalf("Audio error: %v", err)
	}
	guess := "Hello."
	if err := live.Accept(&guess, "en", 100, BackendCPU); err != nil {
		t.Fatalf("Accept guess error: %v", err)
	}
	upd, err := live.Text()
	if err != nil {
		t.Fatalf("Text error: %v", err)
	}
	if upd.Committed != "" || upd.Partial != "Hello" || !upd.Changed || upd.Done {
		t.Fatalf("unexpected update after guess: %s", upd)
	}

	// Feed float32 speech + pause to lock phrase.
	loudF := make([]float32, SampleRate*2)
	for i := range loudF {
		loudF[i] = float32(loud[i%len(loud)]) / 32768.0
	}
	if _, err := live.FeedFloat(loudF); err != nil {
		t.Fatalf("FeedFloat error: %v", err)
	}
	quiet := synthSineInt16(SampleRate, 440, 0.0005)
	if _, err := live.Feed(quiet); err != nil {
		t.Fatalf("Feed quiet error: %v", err)
	}
	job, ok, err = live.Next()
	if err != nil || !ok || !job.FinalPhrase {
		t.Fatalf("expected final phrase job, got (%+v, %v, %v)", job, ok, err)
	}
	phrase := "Hello world."
	if err := live.Accept(&phrase, "en", 120, BackendCPU); err != nil {
		t.Fatalf("Accept phrase error: %v", err)
	}
	if _, err := live.Finish(nil); err != nil {
		t.Fatalf("Finish error: %v", err)
	}
	if _, err := live.Feed(loud); !errors.Is(err, ErrInvalidArg) {
		t.Fatalf("Feed after Finish err = %v, want ErrInvalidArg", err)
	}
	if _, ok, err := live.Next(); err != nil || ok {
		t.Fatalf("Next at end = (%v, %v), want (false, nil)", ok, err)
	}
	upd, err = live.Text()
	if err != nil {
		t.Fatalf("Text at end error: %v", err)
	}
	if !upd.Done || upd.Partial != "" || upd.Committed != "Hello world." {
		t.Fatalf("unexpected final update: committedLen=%d partialLen=%d done=%v", len(upd.Committed), len(upd.Partial), upd.Done)
	}

	// Close idempotent and returns ErrClosed afterwards.
	if err := live.Close(); err != nil {
		t.Fatalf("Close error: %v", err)
	}
	if err := live.Close(); err != nil {
		t.Fatalf("second Close error: %v", err)
	}
	if _, err := live.Feed(loud); !errors.Is(err, ErrClosed) {
		t.Fatalf("Feed after Close err = %v, want ErrClosed", err)
	}
	if _, err := live.Text(); !errors.Is(err, ErrClosed) {
		t.Fatalf("Text after Close err = %v, want ErrClosed", err)
	}
}

func TestLiveSessionFakeTranscriber(t *testing.T) {
	loud := synthSineInt16(sessionBlockSamples, 440, 0.3)
	quiet := synthSineInt16(sessionBlockSamples, 440, 0.0005)
	zeros := make([]int16, sessionBlockSamples)

	t.Run("committed_grows_and_equals_final", func(t *testing.T) {
		ft := &fakeTranscriber{be: BackendVulkan, acceptsHints: true, detectLng: "en"}
		var mu sync.Mutex
		var updates []LiveTranscript
		var prevCommitted string

		s, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{
			Live:  true,
			Hints: "Roar",
			OnTranscript: func(tr LiveTranscript) {
				mu.Lock()
				defer mu.Unlock()
				if !strings.HasPrefix(tr.Committed, prevCommitted) {
					t.Errorf("committed shrank/changed: %q -> %q", prevCommitted, tr.Committed)
				}
				prevCommitted = tr.Committed
				updates = append(updates, tr)
			},
		})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}

		// 2.5 s loud + 1 s quiet + 2.5 s loud triggers guesses and phrases.
		for i := 0; i < 50; i++ {
			if err := s.Feed(loud); err != nil {
				t.Fatalf("Feed loud error: %v", err)
			}
			time.Sleep(2 * time.Millisecond)
		}
		for i := 0; i < 20; i++ {
			if err := s.Feed(quiet); err != nil {
				t.Fatalf("Feed quiet error: %v", err)
			}
		}
		for i := 0; i < 50; i++ {
			if err := s.Feed(loud); err != nil {
				t.Fatalf("Feed tail loud error: %v", err)
			}
			time.Sleep(2 * time.Millisecond)
		}

		d, err := s.Finish(context.Background())
		if err != nil {
			t.Fatalf("Finish error: %v", err)
		}
		if d.Text == "" || d.Pieces < 2 || d.Language != "en" || d.AudioMs <= 0 || d.Timings.TotalMs <= 0 {
			t.Fatalf("unexpected live Dictation: %s", d)
		}

		mu.Lock()
		defer mu.Unlock()
		if len(updates) == 0 {
			t.Fatal("expected at least one OnTranscript update")
		}
		last := updates[len(updates)-1]
		if last.Partial != "" {
			t.Fatalf("final partial not empty: len=%d", len(last.Partial))
		}
		if last.Committed != d.Text {
			t.Fatalf("final committed (%d bytes) != Dictation.Text (%d bytes)", len(last.Committed), len(d.Text))
		}
	})

	t.Run("silence_and_muted", func(t *testing.T) {
		ft := &fakeTranscriber{be: BackendCPU, strict: true}
		s, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{Live: true})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		for i := 0; i < 30; i++ {
			if err := s.Feed(quiet); err != nil {
				t.Fatalf("Feed quiet error: %v", err)
			}
		}
		if _, err := s.Finish(context.Background()); !errors.Is(err, ErrNoSpeech) {
			t.Fatalf("Finish(silent) err = %v, want ErrNoSpeech", err)
		}

		s2, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{Live: true})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		defer s2.Close()
		var feedErr error
		for i := 0; i < 30; i++ {
			if err := s2.Feed(zeros); err != nil {
				feedErr = err
				break
			}
		}
		if !errors.Is(feedErr, ErrMuted) {
			t.Fatalf("Feed(zeros) err = %v, want ErrMuted", feedErr)
		}
		if _, err := s2.Finish(context.Background()); !errors.Is(err, ErrMuted) {
			t.Fatalf("Finish(muted) err = %v, want ErrMuted", err)
		}
	})

	t.Run("failed_phrase_fails_session", func(t *testing.T) {
		var failAll atomic.Bool
		failAll.Store(true)
		ft := &failHookTranscriber{
			be: BackendCPU,
			onCall: func() (*Transcript, error) {
				if failAll.Load() {
					return nil, &Error{Status: StatusFailed, Op: "fake_transcribe", Detail: "injected failure"}
				}
				return &Transcript{Text: "ok", Language: "en"}, nil
			},
		}
		s, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{Live: true})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		for i := 0; i < 50; i++ {
			_ = s.Feed(loud)
		}
		for i := 0; i < 20; i++ {
			_ = s.Feed(quiet)
		}
		if _, err := s.Finish(context.Background()); !errors.Is(err, ErrFailed) {
			t.Fatalf("Finish after phrase failure err = %v, want ErrFailed", err)
		}
	})

	t.Run("cancel_during_step_stops_updates", func(t *testing.T) {
		ft := &fakeTranscriber{be: BackendVulkan, delay: 120 * time.Millisecond}
		var updates atomic.Int32
		s, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{
			Live: true,
			OnTranscript: func(LiveTranscript) {
				updates.Add(1)
			},
		})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		for i := 0; i < 50; i++ {
			_ = s.Feed(loud)
		}
		time.Sleep(15 * time.Millisecond)
		s.Cancel()
		after := updates.Load()
		time.Sleep(80 * time.Millisecond)
		if updates.Load() != after {
			t.Fatalf("received updates after Cancel: before=%d after=%d", after, updates.Load())
		}
		if _, err := s.Finish(context.Background()); !errors.Is(err, ErrCancelled) {
			t.Fatalf("Finish after Cancel err = %v, want ErrCancelled", err)
		}
	})

	t.Run("close_from_callback_no_deadlock_and_panic_recovered", func(t *testing.T) {
		ft := &fakeTranscriber{be: BackendVulkan}
		var sess *Session
		var err error
		done := make(chan struct{})
		var once sync.Once
		sess, err = startSessionWithTranscriber(context.Background(), ft, SessionOptions{
			Live: true,
			OnTranscript: func(LiveTranscript) {
				once.Do(func() {
					_ = sess.Close()
					close(done)
				})
				panic("callback boom")
			},
		})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		for i := 0; i < 50; i++ {
			if err := sess.Feed(loud); err != nil {
				break
			}
		}
		for i := 0; i < 20; i++ {
			if err := sess.Feed(quiet); err != nil {
				break
			}
		}
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for Close from OnTranscript")
		}
		if _, err := sess.Finish(context.Background()); !errors.Is(err, ErrClosed) {
			t.Fatalf("Finish after Close in callback err = %v, want ErrClosed", err)
		}
	})

	t.Run("live_off_ignores_on_transcript", func(t *testing.T) {
		ft := &fakeTranscriber{be: BackendCPU}
		var called atomic.Int32
		s, err := startSessionWithTranscriber(context.Background(), ft, SessionOptions{
			Live: false,
			OnTranscript: func(LiveTranscript) {
				called.Add(1)
			},
		})
		if err != nil {
			t.Fatalf("startSession error: %v", err)
		}
		for i := 0; i < 40; i++ {
			_ = s.Feed(loud)
		}
		if _, err := s.Finish(context.Background()); err != nil {
			t.Fatalf("Finish error: %v", err)
		}
		if called.Load() != 0 {
			t.Fatalf("OnTranscript called %d times when Live=false", called.Load())
		}
	})
}

func TestLiveRealModelAndSession(t *testing.T) {
	modelPath, samples := requireModelAndAudio(t)
	if envModel := os.Getenv("ROAR_LIVE_TEST_MODEL"); envModel != "" {
		modelPath = envModel
	}
	eng, err := Open(EngineOptions{
		ModelPath: modelPath,
		Backend:   BackendCPU,
		Threads:   4,
	})
	if err != nil {
		t.Fatalf("Open error: %v", err)
	}
	defer eng.Close()

	// 1. Low-level Live.Step with Canceller.
	live, err := NewLive(nil)
	if err != nil {
		t.Fatalf("NewLive error: %v", err)
	}
	defer live.Close()
	canc, err := NewCanceller()
	if err != nil {
		t.Fatalf("NewCanceller error: %v", err)
	}
	defer canc.Close()

	pcm16 := float32ToPCM16(samples)
	if _, err := live.Feed(pcm16); err != nil {
		t.Fatalf("Live.Feed error: %v", err)
	}
	if _, err := live.Finish(nil); err != nil {
		t.Fatalf("Live.Finish error: %v", err)
	}
	var lastUpd LiveUpdate
	for job := int64(1); !lastUpd.Done; job++ {
		lastUpd, err = live.Step(eng, canc, job)
		if err != nil {
			t.Fatalf("Live.Step error: %v", err)
		}
	}
	if strings.TrimSpace(lastUpd.Committed) == "" || lastUpd.Partial != "" {
		t.Fatalf("unexpected real Live.Step result: committedBytes=%d partialBytes=%d", len(lastUpd.Committed), len(lastUpd.Partial))
	}

	// 2. Real live Session.
	var mu sync.Mutex
	var prevCommitted string
	var updateCount int
	var last LiveTranscript
	sess, err := eng.NewSession(SessionOptions{
		Live: true,
		OnTranscript: func(tr LiveTranscript) {
			mu.Lock()
			defer mu.Unlock()
			if !strings.HasPrefix(tr.Committed, prevCommitted) {
				t.Errorf("real live committed shrank: %d -> %d bytes", len(prevCommitted), len(tr.Committed))
			}
			prevCommitted = tr.Committed
			last = tr
			updateCount++
		},
	})
	if err != nil {
		t.Fatalf("NewSession(live) error: %v", err)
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
	if strings.TrimSpace(dict.Text) == "" || dict.Pieces < 1 || dict.Timings.TotalMs <= 0 {
		t.Fatalf("unexpected real live Dictation: %s", dict)
	}
	mu.Lock()
	defer mu.Unlock()
	if updateCount == 0 || last.Partial != "" || last.Committed != dict.Text {
		t.Fatalf("real live updates mismatch: count=%d partialBytes=%d committedBytes=%d textBytes=%d",
			updateCount, len(last.Partial), len(last.Committed), len(dict.Text))
	}
	t.Logf("real live session ok: updates=%d pieces=%d textBytes=%d totalMs=%.1f waitMs=%.1f lang=%q",
		updateCount, dict.Pieces, len(dict.Text), dict.Timings.TotalMs, dict.WaitAfterStopMs, dict.Language)
}
