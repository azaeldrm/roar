package roar

import (
	"context"
	"runtime"
	"strings"
	"sync"
	"time"
)

const (
	sessionBlockSamples   = SampleRate / 20 // 800 samples = 50 ms at 16 kHz
	sessionDefaultLevelCh = 32
	sessionMinMsCPU       = 30000
	sessionMinMsAccel     = 12000
)

// SessionOptions configures a streaming dictation Session.
type SessionOptions struct {
	// Hints is a ", "-separated list of prompt or phrase-boost terms (most important last).
	// Use BuildHints to construct it. Ignored during transcription when the model
	// does not accept hints.
	Hints string
	// Language is an optional BCP-47 short language code (e.g. "en").
	// When empty, the language detected on the first piece is carried to later pieces.
	Language string
	// MinMs overrides the minimum duration (in milliseconds) before live pause cuts.
	// Zero defaults to 30000 when the engine encodes on CPU, otherwise 12000.
	MinMs int
	// Strict overrides stricter speech detection (requiring a continuous voiced
	// stretch to avoid hallucinated words on silence). Nil uses the engine's
	// model catalog setting (false when opened by raw path).
	Strict *bool
	// AcceptsHints overrides whether Hints are passed to the model. Nil uses
	// the engine's model catalog setting (true when opened by raw path).
	AcceptsHints *bool
	// OnLevel is invoked about 20 times per second of captured audio on the
	// calling Feed goroutine, outside every internal lock. Panics are recovered
	// and calling Cancel from OnLevel does not deadlock.
	OnLevel func(LevelEvent)
	// LevelBuffer sets the capacity of the non-blocking Levels() channel
	// (drop-oldest when full). Zero uses a default capacity of 32.
	LevelBuffer int
	// Live enables incremental {Committed, Partial} updates via OnTranscript
	// using roar_live instead of the chunker. False by default.
	Live bool
	// OnTranscript is invoked whenever Committed or Partial changes during a Live
	// session, outside every internal lock. Panics are recovered and calling
	// Cancel or Close from OnTranscript does not deadlock.
	//
	// Committed + Partial, joined directly with no separator, is the text so far.
	// Partial brings its own leading space when one belongs there (it may also
	// start with ". "). Committed only ever grows; Partial is a guess that may
	// change, shrink, or become empty.
	OnTranscript func(LiveTranscript)
}

// Session manages a streaming dictation pipeline over an Engine:
// Feed accepts 16 kHz mono int16 PCM in blocks of any size, regroups into 50 ms
// blocks, reports levels ~20 Hz, cuts pieces live, and transcribes them in order
// on a single background goroutine while capture continues.
//
// Because live chunker offsets reference the full recording, Session keeps the
// recording's int16 PCM in memory until Finish or Close (~115 MB per hour).
type Session struct {
	core    *sessionCore
	cleanup runtime.Cleanup
}

func cleanupSessionCore(c *sessionCore) {
	c.closeInternal()
}

// NewSession starts a streaming dictation Session on this Engine with a
// background context. Use StartSession to bind session lifetime to a context.
func (e *Engine) NewSession(opts SessionOptions) (*Session, error) {
	return StartSession(context.Background(), e, opts)
}

// StartSession starts a streaming dictation Session on eng bound to ctx.
// If ctx is already cancelled, StartSession returns an error matching
// ErrCancelled and ctx.Err() without starting a session. Cancelling ctx later
// cancels the running session.
func StartSession(ctx context.Context, eng *Engine, opts SessionOptions) (*Session, error) {
	if eng == nil || eng.closed.Load() {
		return nil, ErrClosed
	}
	return startSessionWithTranscriber(ctx, engineTranscriber{eng: eng}, opts)
}

func startSessionWithTranscriber(ctx context.Context, tr sessionTranscriber, opts SessionOptions) (*Session, error) {
	if tr == nil || tr.isClosed() {
		return nil, ErrClosed
	}
	if ctx == nil {
		ctx = context.Background()
	}
	if err := ctx.Err(); err != nil {
		return nil, sessionCancelErr("session_start", err)
	}
	if err := validateNoNUL("session_start", "hints", opts.Hints); err != nil {
		return nil, err
	}
	if err := validateNoNUL("session_start", "language", opts.Language); err != nil {
		return nil, err
	}
	if opts.MinMs < 0 {
		return nil, &Error{Status: StatusInvalidArg, Op: "session_start", Detail: "MinMs must not be negative"}
	}
	if opts.LevelBuffer < 0 {
		return nil, &Error{Status: StatusInvalidArg, Op: "session_start", Detail: "LevelBuffer must not be negative"}
	}

	strict := tr.strictDefault()
	if opts.Strict != nil {
		strict = *opts.Strict
	}
	acceptsHints := tr.acceptsHintsDefault()
	if opts.AcceptsHints != nil {
		acceptsHints = *opts.AcceptsHints
	}
	initialLang := strings.ToLower(strings.TrimSpace(opts.Language))

	var chunker *Chunker
	var live *Live
	var err error
	if opts.Live {
		lOpts := DefaultLiveOptions()
		if opts.MinMs > 0 {
			lOpts.MinMs = opts.MinMs
		}
		lOpts.Strict = strict
		if acceptsHints {
			lOpts.Hints = opts.Hints
		}
		lOpts.Language = initialLang
		live, err = NewLive(&lOpts)
		if err != nil {
			return nil, err
		}
	} else {
		minMs := opts.MinMs
		if minMs == 0 {
			if tr.backend() == BackendCPU {
				minMs = sessionMinMsCPU
			} else {
				minMs = sessionMinMsAccel
			}
		}
		cOpts := DefaultChunkerOptions()
		cOpts.MinMs = minMs
		chunker, err = NewChunker(&cOpts)
		if err != nil {
			return nil, err
		}
	}

	levelCap := opts.LevelBuffer
	if levelCap == 0 {
		levelCap = sessionDefaultLevelCh
	}

	workerCtx, workerCancel := context.WithCancel(context.Background())
	core := &sessionCore{
		transcriber:  tr,
		hints:        opts.Hints,
		initialLang:  initialLang,
		strict:       strict,
		acceptsHints: acceptsHints,
		onLevel:      opts.OnLevel,
		onTranscript: opts.OnTranscript,
		chunker:      chunker,
		live:         live,
		pending:      make([]int16, 0, sessionBlockSamples),
		workerCtx:    workerCtx,
		workerCancel: workerCancel,
		workerDone:   make(chan struct{}),
		levelCh:      make(chan LevelEvent, levelCap),
	}
	core.qCond = sync.NewCond(&core.qMu)
	if opts.Live && opts.OnTranscript != nil {
		core.cbCond = sync.NewCond(&core.cbMu)
		core.cbDone = make(chan struct{})
	}

	if ctx.Done() != nil {
		doneCh := make(chan struct{})
		core.startWatchDone = doneCh
		core.startWatchStop = context.AfterFunc(ctx, func() {
			defer close(doneCh)
			core.cancelWithCause(ctx.Err())
		})
	}

	if core.cbDone != nil {
		go core.runTranscriptCallbacks()
	}
	if opts.Live {
		go core.runLiveWorker()
	} else {
		go core.runWorker()
	}

	s := &Session{core: core}
	s.cleanup = runtime.AddCleanup(s, cleanupSessionCore, core)
	return s, nil
}

func sessionCancelErr(op string, cause error) error {
	return &Error{
		Status: StatusCancelled,
		Op:     op,
		Detail: "session cancelled",
		Cause:  cause,
	}
}

// Levels returns a read-only channel delivering LevelEvents (~20 Hz of audio).
// The channel never blocks Feed: when full, the oldest event is dropped.
// It is closed when the session ends or is cancelled.
func (s *Session) Levels() <-chan LevelEvent {
	if s == nil || s.core == nil {
		ch := make(chan LevelEvent)
		close(ch)
		return ch
	}
	return s.core.levelCh
}

// Feed appends 16 kHz mono int16 PCM samples of any length to the session.
// Samples are regrouped into 50 ms blocks (800 samples) and fed to the chunker;
// cut pieces are transcribed asynchronously on the background worker so Feed
// never waits for transcription.
//
// Returns ErrMuted immediately if a dead/muted microphone (1 s of exact zeros
// from the start) is detected, ErrCancelled if the session was cancelled, or
// ErrClosed if Finish or Close has been called.
func (s *Session) Feed(samples []int16) error {
	if s == nil || s.core == nil {
		return ErrClosed
	}
	defer runtime.KeepAlive(s)
	c := s.core

	if len(samples) == 0 {
		c.mu.Lock()
		defer c.mu.Unlock()
		if c.muted {
			return ErrMuted
		}
		if c.cancelled {
			return c.cancelErrLocked("session_feed")
		}
		if c.finished || c.closed {
			return ErrClosed
		}
		return nil
	}

	pos := 0
	for pos < len(samples) {
		var ev LevelEvent
		var hasEv bool

		c.mu.Lock()
		if c.muted {
			c.mu.Unlock()
			return ErrMuted
		}
		if c.cancelled {
			err := c.cancelErrLocked("session_feed")
			c.mu.Unlock()
			return err
		}
		if c.finished || c.closed || (c.chunker == nil && c.live == nil) {
			c.mu.Unlock()
			return ErrClosed
		}

		need := sessionBlockSamples - len(c.pending)
		take := len(samples) - pos
		if take > need {
			take = need
		}
		c.pending = append(c.pending, samples[pos:pos+take]...)
		pos += take

		if len(c.pending) == sessionBlockSamples {
			if c.live != nil {
				fed, err := c.live.Feed(c.pending)
				blockLen := int64(len(c.pending))
				c.pending = c.pending[:0]
				if err != nil {
					c.mu.Unlock()
					return err
				}
				if fed.Muted {
					c.muted = true
					c.mu.Unlock()
					c.stopWorkerQueue(true)
					c.closeLevelCh()
					return ErrMuted
				}
				c.fedSamples += blockLen
				if fed.Ready {
					c.signalLiveReady()
				}
				ev = LevelEvent{
					Level:     fed.Level,
					ElapsedMs: c.fedSamples * 1000 / SampleRate,
				}
				hasEv = true
			} else {
				blk, err := c.chunker.Capture(c.pending)
				c.pending = c.pending[:0]
				if err != nil {
					c.mu.Unlock()
					return err
				}
				if blk.Muted {
					c.muted = true
					c.mu.Unlock()
					c.stopWorkerQueue(true)
					c.closeLevelCh()
					return ErrMuted
				}
				if blk.HasPiece {
					pcm, rerr := c.chunker.ReadPiece(blk.Piece.Start, blk.Piece.End)
					if rerr != nil {
						c.mu.Unlock()
						return rerr
					}
					c.enqueue(sessionJob{piece: blk.Piece, audio: pcm})
				}
				ev = LevelEvent{
					Level:     blk.Level,
					ElapsedMs: int64(c.chunker.BufferedSamples()) * 1000 / SampleRate,
				}
				hasEv = true
			}
		}
		c.mu.Unlock()

		if hasEv {
			invokeLevelCallback(c.onLevel, ev)
			c.pushLevel(ev)
		}
	}
	return nil
}

// Finish flushes any partial trailing block, waits for queued and trailing
// pieces to transcribe and merge, and releases session resources.
//
// Calling Finish more than once returns ErrClosed. Returns ErrMuted if a muted
// microphone was detected, ErrNoSpeech if no speech was heard, or ErrCancelled
// (wrapping ctx.Err() when cancelled via a context) if cancelled.
func (s *Session) Finish(ctx context.Context) (*Dictation, error) {
	stopTime := time.Now()
	if s == nil || s.core == nil {
		return nil, ErrClosed
	}
	defer runtime.KeepAlive(s)
	if ctx == nil {
		ctx = context.Background()
	}
	c := s.core

	var partialEv *LevelEvent
	var fin Finish

	c.mu.Lock()
	if c.finishCalled {
		c.mu.Unlock()
		return nil, ErrClosed
	}
	c.finishCalled = true

	if c.muted {
		c.finished = true
		c.mu.Unlock()
		c.stopWorkerQueue(true)
		s.cleanup.Stop()
		c.teardown()
		return nil, ErrMuted
	}
	if c.cancelled {
		err := c.cancelErrLocked("session_finish")
		c.finished = true
		c.mu.Unlock()
		c.stopWorkerQueue(true)
		s.cleanup.Stop()
		c.teardown()
		return nil, err
	}
	if c.closed || (c.chunker == nil && c.live == nil) {
		c.finished = true
		c.mu.Unlock()
		c.stopWorkerQueue(true)
		s.cleanup.Stop()
		c.teardown()
		return nil, ErrClosed
	}
	if cerr := ctx.Err(); cerr != nil {
		c.cancelled = true
		if c.cancelCause == nil {
			c.cancelCause = cerr
		}
		err := c.cancelErrLocked("session_finish")
		c.finished = true
		c.mu.Unlock()
		c.stopWorkerQueue(true)
		s.cleanup.Stop()
		c.teardown()
		return nil, err
	}

	c.finished = true
	isLive := c.live != nil

	// Process any partial final block (< 50 ms).
	if len(c.pending) > 0 {
		partial := make([]int16, len(c.pending))
		copy(partial, c.pending)
		c.pending = c.pending[:0]

		if isLive {
			fed, err := c.live.Feed(partial)
			if err != nil {
				c.mu.Unlock()
				c.stopWorkerQueue(true)
				s.cleanup.Stop()
				c.teardown()
				return nil, err
			}
			if fed.Muted {
				c.muted = true
				c.mu.Unlock()
				c.stopWorkerQueue(true)
				s.cleanup.Stop()
				c.teardown()
				return nil, ErrMuted
			}
			c.fedSamples += int64(len(partial))
			ev := LevelEvent{
				Level:     fed.Level,
				ElapsedMs: c.fedSamples * 1000 / SampleRate,
			}
			partialEv = &ev
		} else {
			blk, err := c.chunker.Capture(partial)
			if err != nil {
				c.mu.Unlock()
				c.stopWorkerQueue(true)
				s.cleanup.Stop()
				c.teardown()
				return nil, err
			}
			if blk.Muted {
				c.muted = true
				c.mu.Unlock()
				c.stopWorkerQueue(true)
				s.cleanup.Stop()
				c.teardown()
				return nil, ErrMuted
			}
			if blk.HasPiece {
				pcm, rerr := c.chunker.ReadPiece(blk.Piece.Start, blk.Piece.End)
				if rerr != nil {
					c.mu.Unlock()
					c.stopWorkerQueue(true)
					s.cleanup.Stop()
					c.teardown()
					return nil, rerr
				}
				c.enqueue(sessionJob{piece: blk.Piece, audio: pcm})
			}
			ev := LevelEvent{
				Level:     blk.Level,
				ElapsedMs: int64(c.chunker.BufferedSamples()) * 1000 / SampleRate,
			}
			partialEv = &ev
		}
	}

	var err error
	if isLive {
		fin, err = c.live.Finish(nil)
		if err != nil {
			c.mu.Unlock()
			c.stopWorkerQueue(true)
			s.cleanup.Stop()
			c.teardown()
			return nil, err
		}
		c.signalLiveFinished()
	} else {
		fin, err = c.chunker.Finish(c.strict)
		if err != nil {
			c.mu.Unlock()
			c.stopWorkerQueue(true)
			s.cleanup.Stop()
			c.teardown()
			return nil, err
		}

		switch fin.Kind {
		case FinishSilent:
			c.stopWorkerQueue(false)
		case FinishSingle:
			pcm, rerr := c.chunker.ReadPiece(fin.Start, fin.End)
			if rerr != nil {
				c.mu.Unlock()
				c.stopWorkerQueue(true)
				s.cleanup.Stop()
				c.teardown()
				return nil, rerr
			}
			if len(pcm) <= MaxPieceSamples {
				c.enqueue(sessionJob{
					piece: Piece{Index: 0, Start: fin.Start, End: fin.End, Reason: CutStop},
					audio: pcm,
				})
			} else {
				splitPieces, serr := Split(pcm, c.strict)
				if serr != nil {
					c.mu.Unlock()
					c.stopWorkerQueue(true)
					s.cleanup.Stop()
					c.teardown()
					return nil, serr
				}
				for _, sp := range splitPieces {
					if len(sp.Audio) > 0 {
						c.enqueue(sessionJob{piece: sp.Piece, audio: sp.Audio})
					}
				}
			}
			c.stopWorkerQueue(false)
		case FinishStreamed:
			if fin.HasTail {
				tailPCM, rerr := c.chunker.ReadPiece(fin.Tail.Start, fin.Tail.End)
				if rerr != nil {
					c.mu.Unlock()
					c.stopWorkerQueue(true)
					s.cleanup.Stop()
					c.teardown()
					return nil, rerr
				}
				c.enqueue(sessionJob{piece: fin.Tail, audio: tailPCM})
			}
			c.stopWorkerQueue(false)
		default:
			c.mu.Unlock()
			c.stopWorkerQueue(true)
			s.cleanup.Stop()
			c.teardown()
			return nil, &Error{Status: StatusFailed, Op: "session_finish", Detail: "unexpected finish kind"}
		}
	}
	c.mu.Unlock()

	if partialEv != nil {
		invokeLevelCallback(c.onLevel, *partialEv)
		c.pushLevel(*partialEv)
	}

	var stopFinishWatch func() bool
	var finishWatchDone chan struct{}
	if ctx.Done() != nil {
		finishWatchDone = make(chan struct{})
		stopFinishWatch = context.AfterFunc(ctx, func() {
			defer close(finishWatchDone)
			c.cancelWithCause(ctx.Err())
		})
	}

	<-c.workerDone
	c.finishTranscriptCallbacks()

	if stopFinishWatch != nil {
		if !stopFinishWatch() {
			<-finishWatchDone
		}
	}

	s.cleanup.Stop()
	c.teardown()

	c.mu.Lock()
	cancelled := c.cancelled
	cancelErr := c.cancelErrLocked("session_finish")
	closed := c.closed
	workerErr := c.workerErr
	assembled := c.assembled
	if !isLive {
		assembled = strings.TrimSpace(assembled)
	}
	lang := c.lockedLang
	pieces := c.pieces
	timings := c.timings
	c.mu.Unlock()

	if cancelled {
		return nil, cancelErr
	}
	if closed {
		return nil, ErrClosed
	}
	if workerErr != nil {
		return nil, workerErr
	}
	if fin.Kind == FinishSilent || assembled == "" {
		return nil, ErrNoSpeech
	}

	waitMs := float64(time.Since(stopTime)) / float64(time.Millisecond)
	return &Dictation{
		Text:            assembled,
		Language:        lang,
		AudioMs:         fin.AudioMs,
		Pieces:          pieces,
		Timings:         timings,
		WaitAfterStopMs: waitMs,
	}, nil
}

// Cancel stops the session immediately from any goroutine (including during
// Finish or from inside OnLevel). Later Feed and Finish calls return ErrCancelled.
func (s *Session) Cancel() {
	if s == nil || s.core == nil {
		return
	}
	defer runtime.KeepAlive(s)
	s.core.cancelWithCause(nil)
}

// Close cancels an unfinished session, waits for the background transcription
// worker to exit, and frees native chunker resources. Close is idempotent.
func (s *Session) Close() error {
	if s == nil || s.core == nil {
		return nil
	}
	defer runtime.KeepAlive(s)
	s.cleanup.Stop()
	s.core.closeInternal()
	return nil
}
