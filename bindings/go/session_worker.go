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
	onTranscript func(LiveTranscript)

	// Protects chunker, live, pending, and session lifecycle state.
	// Never held while calling onLevel, onTranscript, or waiting on workerDone.
	mu           sync.Mutex
	chunker      *Chunker
	live         *Live
	fedSamples   int64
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

	// Unbounded piece queue (chunker mode) or wakeup flags (live mode) for the single worker.
	qMu          sync.Mutex
	qCond        *sync.Cond
	queue        []sessionJob
	liveReady    bool
	liveFinished bool
	qClosed      bool
	workerFailed atomic.Bool

	// FIFO callback dispatcher for OnTranscript so Close called from inside
	// OnTranscript never deadlocks waiting on workerDone.
	cbMu     sync.Mutex
	cbCond   *sync.Cond
	cbQueue  []LiveTranscript
	cbDrain  bool
	cbClosed bool
	cbDone   chan struct{}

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

func invokeTranscriptCallback(fn func(LiveTranscript), ev LiveTranscript) {
	if fn == nil {
		return
	}
	defer func() {
		_ = recover()
	}()
	fn(ev)
}

func (c *sessionCore) isStopped() bool {
	c.mu.Lock()
	stopped := c.cancelled || c.closed || c.muted
	c.mu.Unlock()
	return stopped
}

func (c *sessionCore) enqueueTranscript(ev LiveTranscript) {
	if c.cbDone == nil {
		return
	}
	c.cbMu.Lock()
	if !c.cbClosed && !c.cbDrain {
		c.cbQueue = append(c.cbQueue, ev)
		c.cbCond.Signal()
	}
	c.cbMu.Unlock()
}

func (c *sessionCore) stopTranscriptCallbacks() {
	if c.cbDone == nil {
		return
	}
	c.cbMu.Lock()
	c.cbClosed = true
	c.cbQueue = nil
	c.cbCond.Broadcast()
	c.cbMu.Unlock()
}

func (c *sessionCore) finishTranscriptCallbacks() {
	if c.cbDone == nil {
		return
	}
	c.cbMu.Lock()
	c.cbDrain = true
	c.cbCond.Broadcast()
	c.cbMu.Unlock()
	<-c.cbDone
}

func (c *sessionCore) runTranscriptCallbacks() {
	defer close(c.cbDone)
	for {
		c.cbMu.Lock()
		for len(c.cbQueue) == 0 && !c.cbClosed && !c.cbDrain {
			c.cbCond.Wait()
		}
		if c.cbClosed || (len(c.cbQueue) == 0 && c.cbDrain) {
			c.cbMu.Unlock()
			return
		}
		ev := c.cbQueue[0]
		c.cbQueue[0] = LiveTranscript{}
		c.cbQueue = c.cbQueue[1:]
		c.cbMu.Unlock()

		if c.isStopped() {
			return
		}
		invokeTranscriptCallback(c.onTranscript, ev)
	}
}

func (c *sessionCore) signalLiveReady() {
	c.qMu.Lock()
	if !c.qClosed {
		c.liveReady = true
		c.qCond.Signal()
	}
	c.qMu.Unlock()
}

func (c *sessionCore) signalLiveFinished() {
	c.qMu.Lock()
	c.liveFinished = true
	c.qCond.Signal()
	c.qMu.Unlock()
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
		c.stopTranscriptCallbacks()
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
		lv := c.live
		c.chunker = nil
		c.live = nil
		c.pending = nil
		c.mu.Unlock()
		if ch != nil {
			_ = ch.Close()
		}
		if lv != nil {
			_ = lv.Close()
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

type liveStepState struct {
	committed  string
	lockedLang string
	pieces     int
	timings    Timings
	audioBuf   []float32
}

func (c *sessionCore) drainLive(st *liveStepState) (bool, error) {
	for {
		if c.workerCtx.Err() != nil {
			return true, nil
		}
		upd, err := c.live.Text()
		if err != nil {
			return true, err
		}
		st.committed = upd.Committed
		if upd.Language != "" {
			st.lockedLang = upd.Language
		}
		if upd.Changed && !c.isStopped() {
			c.enqueueTranscript(LiveTranscript{Committed: upd.Committed, Partial: upd.Partial})
		}
		if upd.Done {
			return true, nil
		}

		job, hasJob, err := c.live.Next()
		if err != nil {
			return true, err
		}
		if !hasJob {
			return false, nil
		}

		if cap(st.audioBuf) < job.Samples {
			st.audioBuf = make([]float32, job.Samples)
		} else {
			st.audioBuf = st.audioBuf[:job.Samples]
		}
		if err := c.live.Audio(st.audioBuf); err != nil {
			return true, err
		}

		runHints := ""
		if c.acceptsHints {
			runHints = job.Hints
		}
		tr, err := c.transcriber.transcribe(c.workerCtx, st.audioBuf, &RunOptions{
			Hints:    runHints,
			Language: job.Language,
		})
		if err != nil {
			if c.workerCtx.Err() != nil || errors.Is(err, ErrCancelled) {
				return true, nil
			}
			if !job.FinalPhrase {
				_ = c.live.Accept(nil, "", 0, c.transcriber.backend())
				continue
			}
			return true, err
		}

		text := tr.Text
		if err := c.live.Accept(&text, tr.Language, tr.Timings.TotalMs, c.transcriber.backend()); err != nil {
			return true, err
		}
		st.timings.MelMs += tr.Timings.MelMs
		st.timings.EncodeMs += tr.Timings.EncodeMs
		st.timings.DecodeMs += tr.Timings.DecodeMs
		st.timings.TotalMs += tr.Timings.TotalMs
		if job.FinalPhrase {
			st.pieces++
		}
	}
}

func (c *sessionCore) runLiveWorker() {
	defer close(c.workerDone)
	defer c.workerCancel()

	st := liveStepState{lockedLang: c.initialLang}
	var failed error

	for done := false; !done; {
		c.qMu.Lock()
		for !c.liveReady && !c.liveFinished && !c.qClosed {
			c.qCond.Wait()
		}
		closed := c.qClosed
		c.liveReady = false
		c.qMu.Unlock()

		if closed || c.workerCtx.Err() != nil {
			break
		}
		var err error
		done, err = c.drainLive(&st)
		if err != nil {
			failed = err
			c.workerFailed.Store(true)
		}
	}

	c.mu.Lock()
	c.assembled = st.committed
	c.lockedLang = st.lockedLang
	c.pieces = st.pieces
	c.timings = st.timings
	c.workerErr = failed
	c.mu.Unlock()
}
