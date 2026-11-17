# Lesson 5: Operating a scoring service: back-pressure, deadlines, shutdown, metrics

- **Back-pressure.** The queue is a bounded channel. When it's full, `Submit` returns
  `ErrOverloaded` immediately and the API answers **429 with `Retry-After`**. An unbounded
  queue would turn overload into ever-growing latency and memory, then a crash.
- **Deadlines.** Each request gets `context.WithTimeout` (default 250 ms). A caller whose
  deadline passes gets **504**, and the owner **skips** expired items instead of spending GPU
  time on answers nobody will read (counted in `creditscore_skipped_total`).
- **Graceful shutdown.** On SIGTERM: `/readyz` starts returning 503 (load balancers stop routing),
  `http.Server.Shutdown` finishes in-flight requests, then `Batcher.Close` answers anything
  still queued and frees GPU memory. Nothing hangs (tested).
- **Metrics** (Prometheus text, hand-rolled to avoid dependencies): requests by code,
  applications scored by backend, rejections and skips by reason, queue depth, batch-size
  and batch-time histograms, request latency. Batch size is the one to watch: if it stays at
  1 on a GPU, you're paying launch overhead per application.
- **Input validation.** Unknown fields are rejected (typos shouldn't silently become
  "missing"), non-finite values too; absent fields and explicit nulls are treated as missing,
  which the scorecard handles.
