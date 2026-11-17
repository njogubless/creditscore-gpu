// Package server is the HTTP API around the batcher.
//
//	POST /v1/score     {"applications": [{"age": 31, "monthly_income": 42000, ...}, ...]}
//	GET  /v1/model     features, information values, score scaling
//	GET  /healthz      liveness
//	GET  /readyz       readiness (fails while shutting down)
//	GET  /metrics      Prometheus text format
package server

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strconv"
	"sync/atomic"
	"time"

	"github.com/njogubless/creditscore-gpu/internal/metrics"
	"github.com/njogubless/creditscore-gpu/internal/scorecard"
)

// Metrics exported by the service.
type Metrics struct {
	Reg          *metrics.Registry
	Requests     *metrics.CounterVec
	Scored       *metrics.CounterVec
	Rejected     *metrics.CounterVec
	Skipped      *metrics.CounterVec
	QueueDepth   *metrics.Gauge
	BatchSize    *metrics.Histogram
	BatchSeconds *metrics.Histogram
	Latency      *metrics.Histogram
}

// NewMetrics registers the service metrics.
func NewMetrics() *Metrics {
	r := &metrics.Registry{}
	return &Metrics{
		Reg:          r,
		Requests:     r.NewCounterVec("creditscore_http_requests_total", "HTTP requests by status code", "code"),
		Scored:       r.NewCounterVec("creditscore_applications_scored_total", "Applications scored, by backend", "backend"),
		Rejected:     r.NewCounterVec("creditscore_rejected_total", "Applications rejected", "reason"),
		Skipped:      r.NewCounterVec("creditscore_skipped_total", "Queued applications skipped", "reason"),
		QueueDepth:   r.NewGauge("creditscore_queue_depth", "Applications waiting for a batch"),
		BatchSize:    r.NewHistogram("creditscore_batch_size", "Applications per scoring call", []float64{1, 2, 4, 8, 16, 32, 64, 128, 256, 512}),
		BatchSeconds: r.NewHistogram("creditscore_batch_seconds", "Time per scoring call", []float64{1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 0.01, 0.05}),
		Latency:      r.NewHistogram("creditscore_request_seconds", "End-to-end request latency", []float64{5e-4, 1e-3, 2.5e-3, 5e-3, 0.01, 0.025, 0.05, 0.1, 0.25}),
	}
}

// Server is the HTTP handler.
type Server struct {
	Model    *scorecard.Model
	Batcher  *Batcher
	M        *Metrics
	Timeout  time.Duration
	MaxApps  int
	draining atomic.Bool
}

// Handler returns the routes (Go 1.22 method patterns).
func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()
	mux.HandleFunc("POST /v1/score", s.score)
	mux.HandleFunc("GET /v1/model", s.model)
	mux.HandleFunc("GET /healthz", func(w http.ResponseWriter, _ *http.Request) { w.Write([]byte("ok\n")) })
	mux.HandleFunc("GET /readyz", func(w http.ResponseWriter, _ *http.Request) {
		if s.draining.Load() {
			http.Error(w, "draining", http.StatusServiceUnavailable)
			return
		}
		w.Write([]byte("ready\n"))
	})
	mux.HandleFunc("GET /metrics", func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/plain; version=0.0.4")
		s.M.Reg.WriteText(w)
	})
	return s.instrument(mux)
}

// Drain marks the server not-ready (load balancers stop sending traffic).
func (s *Server) Drain() { s.draining.Store(true) }

type statusWriter struct {
	http.ResponseWriter
	code int
}

func (s *statusWriter) WriteHeader(c int) { s.code = c; s.ResponseWriter.WriteHeader(c) }

func (s *Server) instrument(h http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		t0 := time.Now()
		sw := &statusWriter{ResponseWriter: w, code: 200}
		h.ServeHTTP(sw, r)
		s.M.Requests.Add(strconv.Itoa(sw.code), 1)
		if r.URL.Path == "/v1/score" {
			s.M.Latency.Observe(time.Since(t0).Seconds())
		}
	})
}

type scoreRequest struct {
	Applications []map[string]*float64 `json:"applications"`
}

type scoredApp struct {
	Score   float32  `json:"score"`
	PD      float32  `json:"pd"`
	Band    string   `json:"band"`
	Reasons []string `json:"reasons"`
}

func writeJSON(w http.ResponseWriter, code int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(code)
	json.NewEncoder(w).Encode(v)
}

func fail(w http.ResponseWriter, code int, msg string) {
	writeJSON(w, code, map[string]string{"error": msg})
}

// Band maps a score to a decision band (tune per lender).
func Band(score float32) string {
	switch {
	case score >= 620:
		return "A"
	case score >= 580:
		return "B"
	case score >= 540:
		return "C"
	case score >= 500:
		return "D"
	}
	return "E"
}

func (s *Server) parse(req scoreRequest) ([][]float32, error) {
	if len(req.Applications) == 0 {
		return nil, errors.New("applications must be a non-empty array")
	}
	if len(req.Applications) > s.MaxApps {
		return nil, fmt.Errorf("at most %d applications per request", s.MaxApps)
	}
	known := map[string]int{}
	for i, f := range s.Model.Features {
		known[f] = i
	}
	rows := make([][]float32, len(req.Applications))
	for i, app := range req.Applications {
		row := make([]float32, len(s.Model.Features))
		for f := range row {
			row[f] = float32(math.NaN()) // absent fields are "missing", which the scorecard handles
		}
		for k, v := range app {
			f, ok := known[k]
			if !ok {
				return nil, fmt.Errorf("application %d: unknown field %q", i, k)
			}
			if v != nil {
				if math.IsInf(*v, 0) || math.IsNaN(*v) {
					return nil, fmt.Errorf("application %d: %s is not finite", i, k)
				}
				row[f] = float32(*v)
			}
		}
		rows[i] = row
	}
	return rows, nil
}

func (s *Server) score(w http.ResponseWriter, r *http.Request) {
	var req scoreRequest
	dec := json.NewDecoder(http.MaxBytesReader(w, r.Body, 4<<20))
	if err := dec.Decode(&req); err != nil {
		fail(w, http.StatusBadRequest, "invalid JSON: "+err.Error())
		return
	}
	rows, err := s.parse(req)
	if err != nil {
		fail(w, http.StatusUnprocessableEntity, err.Error())
		return
	}
	ctx, cancel := context.WithTimeout(r.Context(), s.Timeout)
	defer cancel()

	type res struct {
		i   int
		r   scorecard.Result
		err error
	}
	ch := make(chan res, len(rows))
	for i, row := range rows { // applications of one request join batches concurrently
		go func(i int, row []float32) {
			out, err := s.Batcher.Submit(ctx, row)
			ch <- res{i, out, err}
		}(i, row)
	}
	out := make([]scoredApp, len(rows))
	var firstErr error
	for range rows {
		x := <-ch
		if x.err != nil && firstErr == nil {
			firstErr = x.err
		}
		names := make([]string, len(x.r.Reasons))
		for k, f := range x.r.Reasons {
			names[k] = s.Model.Features[f]
		}
		out[x.i] = scoredApp{Score: x.r.Score, PD: x.r.PD, Band: Band(x.r.Score), Reasons: names}
	}
	switch {
	case errors.Is(firstErr, ErrOverloaded):
		w.Header().Set("Retry-After", "1")
		fail(w, http.StatusTooManyRequests, firstErr.Error())
	case errors.Is(firstErr, context.DeadlineExceeded):
		fail(w, http.StatusGatewayTimeout, "scoring deadline exceeded")
	case errors.Is(firstErr, ErrClosed):
		fail(w, http.StatusServiceUnavailable, firstErr.Error())
	case firstErr != nil:
		fail(w, http.StatusInternalServerError, firstErr.Error())
	default:
		writeJSON(w, http.StatusOK, map[string]any{"results": out, "backend": s.Batcher.Backend()})
	}
}

func (s *Server) model(w http.ResponseWriter, _ *http.Request) {
	m := s.Model
	feats := make([]map[string]any, len(m.Features))
	for i, f := range m.Features {
		feats[i] = map[string]any{"name": f, "iv": m.IV[i], "bins": len(m.Cuts[i]) + 1, "cuts": m.Cuts[i]}
	}
	writeJSON(w, http.StatusOK, map[string]any{"features": feats, "base_score": m.BaseScore,
		"base_odds": m.BaseOdds, "pdo": m.PDO, "backend": s.Batcher.Backend()})
}
