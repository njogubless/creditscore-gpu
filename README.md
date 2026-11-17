# creditscore-gpu

**Explainable credit scoring as a Go service, with GPU batch inference.**
creditscore-gpu trains a **WoE scorecard** (the standard, regulator-friendly model in retail
lending) and serves it over HTTP. Applications are queued, batched and scored on the GPU in
one kernel launch per batch: a credit score in points, a probability of default, a decision
band, and the top 3 **reason codes** for every applicant.

It's built like a production service: bounded queues with back-pressure (429), per-request
deadlines (504), graceful shutdown that drains in-flight work, readiness probes, and
Prometheus metrics. **Zero third-party dependencies.**

```
creditscore train      # 200k synthetic applications -> model.json + held-out evaluation
creditscore serve      # :8080, GPU if available, CPU fallback
creditscore loadtest   # throughput and p50/p95/p99 under three batching strategies
```

```bash
curl -s localhost:8080/v1/score -d '{"applications": [
  {"age": 22, "loan_amount": 90000, "prior_defaults": 3, "inquiries_6m": 9, "debt_to_income": 1.4}]}'
# {"results":[{"score":..., "pd":..., "band":"E", "reasons":["prior_defaults", ...]}], "backend":"gpu:Tesla T4"}
```

## Why
Digital lenders score thousands of applications a minute, from USSD and app sign-ups to bulk
re-scoring of a whole book overnight. Two things matter as much as accuracy:
- **Explainability:** every decline needs reasons (regulators and customers ask). A scorecard
  gives a fixed number of points per attribute, so reasons fall out of the arithmetic.
- **Cost and latency at volume:** batching many applications into one GPU launch amortises
  the fixed per-call overhead.

## Architecture

```mermaid
flowchart LR
    C[HTTP clients] -->|POST /v1/score| H[handlers<br/>validate, deadline]
    H -->|one item per application| Q[(bounded queue<br/>full -> 429)]
    Q --> O["owner goroutine<br/>runtime.LockOSThread<br/>(CUDA context lives here)"]
    O -->|greedy or timed batch| K[score_batch kernel<br/>1 thread / application<br/>feature-major input]
    K --> O
    O -->|reply channels| H
    O -.-> M[/metrics<br/>batch size, latency,<br/>queue depth, rejections/]
```

## Results

### Model (synthetic Kenyan digital-lending data, 60k held-out)

| metric | value |
|---|---:|
| AUC | **0.766** (the true default probabilities reach 0.805: the ceiling) |
| Gini | 0.532 |
| KS | 0.397 |
| calibration | mean predicted PD 6.38% vs observed 6.33% |
| training time (140k rows, pure Go) | 0.19 s |

The strongest attributes by information value: prior defaults (0.43), chama savings (0.12),
age (0.11), debt-to-income (0.08), credit inquiries (0.08), months on network (0.06).
Alternative data (mobile money, network tenure, chama savings) carries real signal.

### Serving: three batching strategies (in-process, 64 concurrent clients, CPU scorer)

| strategy | apps/s | p50 | p99 | mean batch |
|---|---:|---:|---:|---:|
| no batching | 328k | 155 µs | 0.98 ms | 1.0 |
| **greedy ≤ 256** (default) | 304k | 167 µs | 1.09 ms | 3.4 |
| wait 1 ms to fill ≤ 256 | **47k** | 1.30 ms | 2.15 ms | 63.5 |

The last row is a classic trap: with only 64 clients, a batch can never reach 256, so
**every batch waits out the full timer** and throughput collapses 7×. Greedy batching (take
whatever is queued right now) never waits, yet batches grow on their own under load. On the
CPU, batching gives nothing, because there's no per-call overhead to amortise. On the GPU,
every call costs three copies plus a launch, which is where greedy batching should pay off:
`notebooks/colab_creditscore.ipynb` measures it on a T4. → [Lesson 4](docs/lessons/04-batching-tradeoffs.md)

## What's tested (`go test -race ./...`)
- AUC and KS equal scipy's on a known example. Model quality and calibration on held-out data.
- Scorecard maths: +20 points doubles the odds, 600 points = 50:1, and PD is consistent with score.
- Binning edges, missing values, and **neutral WoE for bins never seen in training** (a bug
  the tests caught: see Lesson 6).
- Reason codes: a risky applicant's top reason is `prior_defaults`.
- Batcher: batching actually merges requests (greedy and timed); a full queue rejects; expired
  requests are skipped, not scored; scorer errors reach every caller; `Close` answers all
  queued work, and is idempotent.
- HTTP: validation (400/405/422), explicit nulls = missing, `/metrics`, `/readyz` flips while
  draining, `/v1/model`.
- CUDA kernel compiles with NVRTC. **GPU vs CPU parity** (score, PD, reason codes on 5,000
  applications) runs on a GPU machine.

## Run it
```bash
make build && ./bin/creditscore train && ./bin/creditscore serve --backend auto
docker build -t creditscore . && docker run --gpus all -p 8080:8080 creditscore
```
Serve flags: `--max-batch 256 --max-wait 0 (greedy) --queue 4096 --timeout 250ms`.

## Lessons
1. [Scorecards: WoE, IV, points and reason codes](docs/lessons/01-scorecards.md)
2. [One goroutine owns the GPU: the actor pattern in Go](docs/lessons/02-gpu-owner-goroutine.md)
3. [Why the model tables aren't in constant memory](docs/lessons/03-why-not-constant-memory.md)
4. [Batching trade-offs: the timer that cut throughput 7×](docs/lessons/04-batching-tradeoffs.md)
5. [Operating a scoring service: back-pressure, deadlines, shutdown, metrics](docs/lessons/05-operating-the-service.md)
6. [The empty-bin bug: when "unknown" looks like "very risky"](docs/lessons/06-empty-bin-bug.md)

More: [`docs/RESOURCES.md`](docs/RESOURCES.md) · [`ARTICLES.md`](ARTICLES.md)

## Talking about this project in an interview
- **Domain:** scorecards, WoE/IV, PDO scaling, reason codes, KS/Gini, calibration.
- **Go:** the actor pattern for a thread-affine resource, bounded channels for back-pressure,
  `context` deadlines end to end, graceful shutdown, `-race` clean.
- **GPU:** feature-major layout for coalescing, a deliberate choice against constant memory,
  buffers that grow geometrically, one launch per batch.
- **Measured, not assumed:** the batching collapse, and a model bug found by a test.
- **Limits:** synthetic data; additive model (no interactions, which is the price of
  explainability); no monotonic binning constraints yet; single GPU.

## License
MIT
