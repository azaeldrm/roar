package roar

import (
	"context"
	"errors"
	"strings"
	"sync"
	"sync/atomic"
)

// This file holds the state a Session shares with its worker goroutine, and that worker.

type sessionTranscriber interface {
	transcribe(ctx context.Context, samples []float32, opts *RunOptions) (*Transcript, error)
	backend() Backend
	strictDefault() bool
	acceptsHintsDefault() bool
	isClosed() bool
}

type engineTranscriber struct {
	eng *Engine
}

func (e engineTranscriber) transcribe(ctx context.Context, samples []float32, opts *RunOptions) (*Transcript, error) {
	return e.eng.Transcribe(ctx, samples, opts)
}

func (e engineTranscriber) backend() Backend          { return e.eng.Backend() }
func (e engineTranscriber) strictDefault() bool       { return e.eng.Strict() }
func (e engineTranscriber) acceptsHintsDefault() bool { return e.eng.AcceptsHints() }
func (e engineTranscriber) isClosed() bool            { return e.eng == nil || e.eng.closed.Load() }

type sessionJob struct {
	piece Piece
	audio []float32
}

type sessionCore struct {
	transcriber  sessionTranscriber
	hints        string
	initialLang  string
	strict       bool
	acceptsHints bool
	onLevel      func(LevelEvent)

	// Protects chunker, pending, and session lifecycle state.
	// Never held while calling onLevel or waiting on workerDone.
	mu           sync.Mutex
	chunker      *Chunker
	pending      []int16
	muted        bool
	cancelled    bool
	cancelCause  error
	finished     bool
	finishCalled bool
	closed       bool

	// Worker output written before workerDone closes.
	assembled  string
	lockedLang string
	pieces     int
	timings    Timings
	workerErr  error

	// Unbounded piece queue for the single background transcription worker.
	qMu          sync.Mutex
	qCond        *sync.Cond
	queue        []sessionJob
	qClosed      bool
	workerFailed atomic.Bool

	workerCtx    context.Context
	workerCancel context.CancelFunc
	workerDone   chan struct{}

	// Optional watcher for the context passed to StartSession.
	startWatchStop func() bool
	startWatchDone chan struct{}

	// Separate lock for the non-blocking drop-oldest level channel.
	levelMu     sync.Mutex
	levelCh     chan LevelEvent
	levelClosed bool

	teardownOnce sync.Once
}

func invokeLevelCallback(fn func(LevelEvent), ev LevelEvent) {
	if fn == nil {
		return
	}
	defer func() {
		_ = recover()
	}()
	fn(ev)
}

func (c *sessionCore) pushLevel(ev LevelEvent) {
	c.levelMu.Lock()
	defer c.levelMu.Unlock()
	if c.levelClosed {
		return
	}
	select {
	case c.levelCh <- ev:
	default:
		select {
		case <-c.levelCh:
		default:
		}
		select {
		case c.levelCh <- ev:
		default:
		}
	}
}

func (c *sessionCore) closeLevelCh() {
	c.levelMu.Lock()
	if !c.levelClosed {
		c.levelClosed = true
		close(c.levelCh)
	}
	c.levelMu.Unlock()
}

func (c *sessionCore) enqueue(job sessionJob) {
	if c.workerFailed.Load() {
		return
	}
	c.qMu.Lock()
	if !c.qClosed {
		c.queue = append(c.queue, job)
		c.qCond.Signal()
	}
	c.qMu.Unlock()
}

func (c *sessionCore) stopWorkerQueue(cancelActive bool) {
	if cancelActive {
		c.workerCancel()
	}
	c.qMu.Lock()
	c.qClosed = true
	if cancelActive {
		c.queue = nil
	}
	c.qCond.Broadcast()
	c.qMu.Unlock()
}

func (c *sessionCore) cancelErrLocked(op string) error {
	return sessionCancelErr(op, c.cancelCause)
}

func (c *sessionCore) cancelWithCause(cause error) {
	c.mu.Lock()
	if !c.muted && !c.cancelled {
		c.cancelled = true
		c.cancelCause = cause
	} else if c.cancelled && c.cancelCause == nil && cause != nil {
		c.cancelCause = cause
	}
	c.mu.Unlock()

	c.stopWorkerQueue(true)
	c.closeLevelCh()
}

func (c *sessionCore) teardown() {
	c.teardownOnce.Do(func() {
		if c.startWatchStop != nil {
			if !c.startWatchStop() {
				<-c.startWatchDone
			}
		}
		<-c.workerDone
		c.closeLevelCh()
		c.mu.Lock()
		ch := c.chunker
		c.chunker = nil
		c.pending = nil
		c.mu.Unlock()
		if ch != nil {
			_ = ch.Close()
		}
	})
}

func (c *sessionCore) closeInternal() {
	c.mu.Lock()
	c.closed = true
	c.mu.Unlock()

	c.stopWorkerQueue(true)
	c.teardown()
}

func (c *sessionCore) runWorker() {
	defer close(c.workerDone)
	defer c.workerCancel()

	var assembled string
	lockedLang := c.initialLang
	var pieces int
	var timings Timings
	var failed error

	for {
		c.qMu.Lock()
		for len(c.queue) == 0 && !c.qClosed {
			c.qCond.Wait()
		}
		if len(c.queue) == 0 && c.qClosed {
			c.qMu.Unlock()
			break
		}
		job := c.queue[0]
		c.queue[0] = sessionJob{}
		c.queue = c.queue[1:]
		c.qMu.Unlock()

		if failed != nil || c.workerCtx.Err() != nil {
			break
		}

		runHints := ""
		if c.acceptsHints {
			runHints = c.hints
		}
		tr, err := c.transcriber.transcribe(c.workerCtx, job.audio, &RunOptions{
			Hints:    runHints,
			Language: lockedLang,
		})
		if err != nil {
			if c.workerCtx.Err() != nil || errors.Is(err, ErrCancelled) {
				break
			}
			failed = err
			c.workerFailed.Store(true)
			break
		}

		if lockedLang == "" && tr.Language != "" {
			lockedLang = tr.Language
		}
		pieceText := strings.TrimSpace(tr.Text)
		if assembled == "" {
			assembled = pieceText
		} else if pieceText != "" {
			merged, merr := MergeTexts(assembled, pieceText, job.piece.HasOverlap, c.hints)
			if merr != nil {
				failed = merr
				c.workerFailed.Store(true)
				break
			}
			assembled = merged
		}
		pieces++
		timings.MelMs += tr.Timings.MelMs
		timings.EncodeMs += tr.Timings.EncodeMs
		timings.DecodeMs += tr.Timings.DecodeMs
		timings.TotalMs += tr.Timings.TotalMs
	}

	c.mu.Lock()
	c.assembled = assembled
	c.lockedLang = lockedLang
	c.pieces = pieces
	c.timings = timings
	c.workerErr = failed
	c.mu.Unlock()
}
