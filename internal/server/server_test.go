package server

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/njogubless/creditscore-gpu/internal/data"
	"github.com/njogubless/creditscore-gpu/internal/scorecard"
)

var (
	once  sync.Once
	model *scorecard.Model
)

func trainedModel(t *testing.T) *scorecard.Model {
	once.Do(func() {
		d := data.Generate(20_000, 2)
		m, err := scorecard.Train(data.Features, d.X, d.Y, scorecard.Options{})
		if err != nil {
			t.Fatal(err)
		}
		model = m
	})
	return model
}

// slowScorer counts calls and can block, to test batching and back-pressure.
type slowScorer struct {
	scorecard.CPUScorer
	calls atomic.Int64
	delay time.Duration
	fail  bool
}

func (s *slowScorer) Score(x []float32, n int) ([]scorecard.Result, error) {
	s.calls.Add(1)
	time.Sleep(s.delay)
	if s.fail {
		return nil, errors.New("device lost")
	}
	return s.CPUScorer.Score(x, n)
}

func newBatcher(t *testing.T, sc scorecard.Scorer, maxBatch int, wait time.Duration, queue int) (*Batcher, *Metrics) {
	m := NewMetrics()
	b, err := NewBatcher(func() (scorecard.Scorer, error) { return sc, nil }, len(data.Features), maxBatch, wait, queue, m)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(b.Close)
	return b, m
}

func TestBatchingMergesConcurrentRequests(t *testing.T) {
	for _, wait := range []time.Duration{0, 5 * time.Millisecond} {
		sc := &slowScorer{CPUScorer: scorecard.CPUScorer{M: trainedModel(t)}, delay: 2 * time.Millisecond}
		b, m := newBatcher(t, sc, 64, wait, 1024)
		apps := data.Generate(200, 3).X
		var wg sync.WaitGroup
		for _, x := range apps {
			wg.Add(1)
			go func(x []float32) {
				defer wg.Done()
				r, err := b.Submit(context.Background(), x)
				if err != nil || r.Score != trainedModel(t).ScoreCPU(x).Score {
					t.Errorf("wrong result %v %v", r, err)
				}
			}(x)
		}
		wg.Wait()
		if calls := sc.calls.Load(); calls >= 200 || m.BatchSize.Mean() <= 1 {
			t.Errorf("wait=%v: %d calls for 200 apps, mean batch %.1f: nothing was batched", wait, calls, m.BatchSize.Mean())
		}
	}
}

func TestBackPressureRejectsWhenQueueFull(t *testing.T) {
	sc := &slowScorer{CPUScorer: scorecard.CPUScorer{M: trainedModel(t)}, delay: 50 * time.Millisecond}
	b, m := newBatcher(t, sc, 1, 0, 2)
	x := data.Generate(1, 4).X[0]
	var over atomic.Int64
	var wg sync.WaitGroup
	for i := 0; i < 20; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if _, err := b.Submit(context.Background(), x); errors.Is(err, ErrOverloaded) {
				over.Add(1)
			}
		}()
	}
	wg.Wait()
	if over.Load() == 0 || m.Rejected.Get("queue_full") == 0 {
		t.Error("a full queue must reject instead of growing latency")
	}
}

func TestDeadlinesAndSkippingExpiredWork(t *testing.T) {
	sc := &slowScorer{CPUScorer: scorecard.CPUScorer{M: trainedModel(t)}, delay: 30 * time.Millisecond}
	b, m := newBatcher(t, sc, 1, 0, 100)
	x := data.Generate(1, 5).X[0]
	go b.Submit(context.Background(), x) // occupies the scorer
	time.Sleep(5 * time.Millisecond)
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Millisecond)
	defer cancel()
	if _, err := b.Submit(ctx, x); !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("want deadline exceeded, got %v", err)
	}
	time.Sleep(80 * time.Millisecond)
	if m.Skipped.Get("expired") != 1 {
		t.Errorf("expired item should be skipped, not scored (skipped=%d)", m.Skipped.Get("expired"))
	}
}

func TestScorerErrorsReachCallers(t *testing.T) {
	sc := &slowScorer{CPUScorer: scorecard.CPUScorer{M: trainedModel(t)}, fail: true}
	b, _ := newBatcher(t, sc, 8, 0, 10)
	if _, err := b.Submit(context.Background(), data.Generate(1, 6).X[0]); err == nil || !strings.Contains(err.Error(), "device lost") {
		t.Errorf("got %v", err)
	}
}

func TestCloseAnswersQueuedWork(t *testing.T) {
	sc := &slowScorer{CPUScorer: scorecard.CPUScorer{M: trainedModel(t)}, delay: 20 * time.Millisecond}
	m := NewMetrics()
	b, _ := NewBatcher(func() (scorecard.Scorer, error) { return sc, nil }, len(data.Features), 1, 0, 100, m)
	x := data.Generate(1, 7).X[0]
	errs := make(chan error, 10)
	for i := 0; i < 10; i++ {
		go func() { _, err := b.Submit(context.Background(), x); errs <- err }()
	}
	time.Sleep(5 * time.Millisecond)
	b.Close()
	b.Close() // idempotent
	for i := 0; i < 10; i++ {
		select {
		case <-errs: // every caller gets an answer: a result or ErrClosed
		case <-time.After(2 * time.Second):
			t.Fatal("a caller was left hanging after Close")
		}
	}
	if _, err := b.Submit(context.Background(), x); !errors.Is(err, ErrClosed) {
		t.Errorf("submit after close: %v", err)
	}
}

func newServer(t *testing.T) *Server {
	b, m := newBatcher(t, scorecard.CPUScorer{M: trainedModel(t)}, 64, 0, 1024)
	return &Server{Model: trainedModel(t), Batcher: b, M: m, Timeout: time.Second, MaxApps: 100}
}

func do(h http.Handler, method, path, body string) *httptest.ResponseRecorder {
	rec := httptest.NewRecorder()
	h.ServeHTTP(rec, httptest.NewRequest(method, path, strings.NewReader(body)))
	return rec
}

func TestHTTPScore(t *testing.T) {
	h := newServer(t).Handler()
	rec := do(h, "POST", "/v1/score", `{"applications": [
	  {"age": 35, "monthly_income": 60000, "loan_amount": 20000, "tenure_months": 3, "mm_turnover_90d": 250000,
	   "months_on_network": 96, "prior_defaults": 0, "debt_to_income": 0.15, "inquiries_6m": 0, "chama_savings_12m": 40000},
	  {"age": 22, "loan_amount": 90000, "prior_defaults": 3, "inquiries_6m": 9, "debt_to_income": 1.4}]}`)
	if rec.Code != 200 {
		t.Fatalf("%d %s", rec.Code, rec.Body)
	}
	body := rec.Body.String()
	for _, want := range []string{`"band":"A"`, `"reasons":["prior_defaults"`, `"backend":"cpu"`} {
		if !strings.Contains(body, want) {
			t.Errorf("missing %s in %s", want, body)
		}
	}
}

func TestHTTPValidation(t *testing.T) {
	h := newServer(t).Handler()
	cases := map[string]int{
		`not json`:                          400,
		`{"applications": []}`:              422,
		`{"applications": [{"salary": 1}]}`: 422,
		`{"applications": [{"age": null}]}`: 200, // explicit null = missing
	}
	for body, want := range cases {
		if rec := do(h, "POST", "/v1/score", body); rec.Code != want {
			t.Errorf("%s -> %d, want %d (%s)", body, rec.Code, want, rec.Body)
		}
	}
	if rec := do(h, "GET", "/v1/score", ""); rec.Code != 405 {
		t.Errorf("GET /v1/score -> %d, want 405", rec.Code)
	}
}

func TestOpsEndpoints(t *testing.T) {
	s := newServer(t)
	h := s.Handler()
	do(h, "POST", "/v1/score", `{"applications": [{"age": 40}]}`)
	met := do(h, "GET", "/metrics", "").Body.String()
	for _, want := range []string{`creditscore_http_requests_total{code="200"}`, "creditscore_batch_size_bucket",
		`creditscore_applications_scored_total{backend="cpu"} 1`} {
		if !strings.Contains(met, want) {
			t.Errorf("metrics missing %q:\n%s", want, met)
		}
	}
	if rec := do(h, "GET", "/readyz", ""); rec.Code != 200 {
		t.Errorf("readyz %d", rec.Code)
	}
	s.Drain()
	if rec := do(h, "GET", "/readyz", ""); rec.Code != 503 {
		t.Errorf("readyz while draining %d", rec.Code)
	}
	if rec := do(h, "GET", "/v1/model", ""); rec.Code != 200 || !strings.Contains(rec.Body.String(), "prior_defaults") {
		t.Errorf("model endpoint %d", rec.Code)
	}
}
