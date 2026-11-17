package server

import (
	"context"
	"errors"
	"runtime"
	"sync"
	"time"

	"github.com/njogubless/creditscore-gpu/internal/scorecard"
)

// Errors returned to callers.
var (
	ErrOverloaded = errors.New("server overloaded: queue full")
	ErrClosed     = errors.New("server shutting down")
)

type item struct {
	ctx  context.Context
	x    []float32
	resp chan reply // buffered(1): the owner never blocks on a slow caller
}

type reply struct {
	r   scorecard.Result
	err error
}

// Batcher owns the scorer on a single goroutine locked to its OS thread (a
// CUDA context is per thread), collects queued applications into batches, and
// scores each batch with one call. With maxWait == 0 it batches greedily
// (whatever is queued now); with maxWait > 0 it waits up to maxWait to fill
// maxBatch. See docs/lessons/04-batching-tradeoffs.md.
//
//   - Back-pressure: the queue is bounded; when it's full, Submit fails fast
//     with ErrOverloaded (HTTP 429) instead of letting latency grow without limit.
//   - Deadlines: items whose request context has expired are skipped, not scored.
//   - Shutdown: Close stops intake, answers everything still queued, and waits.
type Batcher struct {
	scorer   scorecard.Scorer
	F        int
	maxBatch int
	maxWait  time.Duration
	in       chan *item
	quit     chan struct{}
	done     chan struct{}
	once     sync.Once
	m        *Metrics
}

// NewBatcher starts the owner goroutine. newScorer runs ON that goroutine, so a
// GPU scorer's context is created on the locked thread.
func NewBatcher(newScorer func() (scorecard.Scorer, error), F, maxBatch int, maxWait time.Duration,
	queue int, m *Metrics) (*Batcher, error) {
	b := &Batcher{F: F, maxBatch: maxBatch, maxWait: maxWait, in: make(chan *item, queue),
		quit: make(chan struct{}), done: make(chan struct{}), m: m}
	ready := make(chan error, 1)
	go b.loop(newScorer, ready)
	if err := <-ready; err != nil {
		return nil, err
	}
	return b, nil
}

// Backend names the scorer in use.
func (b *Batcher) Backend() string { return b.scorer.Name() }

// Submit scores one application, honouring ctx's deadline.
func (b *Batcher) Submit(ctx context.Context, x []float32) (scorecard.Result, error) {
	it := &item{ctx: ctx, x: x, resp: make(chan reply, 1)}
	select {
	case <-b.quit:
		return scorecard.Result{}, ErrClosed
	default:
	}
	select {
	case b.in <- it:
		b.m.QueueDepth.Set(int64(len(b.in)))
	default:
		b.m.Rejected.Add("queue_full", 1)
		return scorecard.Result{}, ErrOverloaded
	}
	select {
	case r := <-it.resp:
		return r.r, r.err
	case <-ctx.Done():
		b.m.Rejected.Add("deadline", 1)
		return scorecard.Result{}, ctx.Err()
	}
}

func (b *Batcher) loop(newScorer func() (scorecard.Scorer, error), ready chan<- error) {
	runtime.LockOSThread()
	defer close(b.done)
	s, err := newScorer()
	if err != nil {
		ready <- err
		return
	}
	b.scorer = s
	defer s.Close()
	ready <- nil

	batch := make([]*item, 0, b.maxBatch)
	for {
		batch = batch[:0]
		select {
		case it := <-b.in:
			batch = append(batch, it)
		case <-b.quit:
			b.drain()
			return
		}
		if b.maxWait <= 0 {
			// greedy: take whatever is already queued, never wait. Under load the
			// queue refills while the previous batch runs, so batches grow by
			// themselves; at low load there is zero added latency.
		greedy:
			for len(batch) < b.maxBatch {
				select {
				case it := <-b.in:
					batch = append(batch, it)
				default:
					break greedy
				}
			}
		} else {
			// timed: wait up to maxWait to fill the batch. Only worth it when
			// arrivals are frequent enough to fill batches before the timer fires.
			timer := time.NewTimer(b.maxWait)
		collect:
			for len(batch) < b.maxBatch {
				select {
				case it := <-b.in:
					batch = append(batch, it)
				case <-timer.C:
					break collect
				case <-b.quit:
					break collect
				}
			}
			timer.Stop()
		}
		b.m.QueueDepth.Set(int64(len(b.in)))
		b.run(batch)
	}
}

func (b *Batcher) run(batch []*item) {
	live := batch[:0:0]
	for _, it := range batch {
		if it.ctx.Err() != nil { // caller already gave up: don't spend GPU time on it
			b.m.Skipped.Add("expired", 1)
			continue
		}
		live = append(live, it)
	}
	if len(live) == 0 {
		return
	}
	rows := make([][]float32, len(live))
	for i, it := range live {
		rows[i] = it.x
	}
	t0 := time.Now()
	res, err := b.scorer.Score(scorecard.FeatureMajor(rows, b.F), len(live))
	b.m.BatchSeconds.Observe(time.Since(t0).Seconds())
	b.m.BatchSize.Observe(float64(len(live)))
	for i, it := range live {
		if err != nil {
			it.resp <- reply{err: err}
		} else {
			it.resp <- reply{r: res[i]}
		}
	}
	if err == nil {
		b.m.Scored.Add(b.scorer.Name(), uint64(len(live)))
	}
}

func (b *Batcher) drain() {
	for {
		select {
		case it := <-b.in:
			it.resp <- reply{err: ErrClosed}
		default:
			return
		}
	}
}

// Close stops the batcher after answering queued work. Safe to call twice.
func (b *Batcher) Close() {
	b.once.Do(func() { close(b.quit) })
	<-b.done
}
