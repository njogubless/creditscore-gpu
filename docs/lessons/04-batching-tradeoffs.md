# Lesson 4: Batching trade-offs: the timer that cut throughput 7×

## The setup
"Wait up to `max_wait` to fill a batch of `max_batch`" is the textbook dynamic batcher. I
load-tested it with 64 concurrent clients:

| strategy | apps/s | p50 | mean batch |
|---|---:|---:|---:|
| no batching | 328k | 155 µs | 1.0 |
| greedy ≤ 256 | 304k | 167 µs | 3.4 |
| wait 1 ms to fill ≤ 256 | **47k** | **1.30 ms** | 63.5 |

## What went wrong
With 64 clients, each waiting for its answer, **at most 64 applications can ever be queued**.
A batch of 256 never fills, so every batch waits the full 1 ms. Throughput becomes
roughly 64 apps per 1.3 ms, latency gets a 1 ms floor, and the "optimisation" cost 7×.

## Greedy batching
The default is now `--max-wait 0`: after the first item arrives, take whatever else is
**already queued**, without waiting, and run it. Under light load that's a batch of one
with zero added latency. Under heavy load the queue refills while the previous batch runs,
so batches grow by themselves.

## When to wait anyway
Waiting helps only when arrivals are fast enough to fill a batch within `max_wait`, *and* the
per-call cost is high enough that bigger batches are worth the extra latency. On a GPU, each
call costs copies plus a launch (tens of microseconds), so batching matters there in a way
it doesn't on CPU. Choose `max_batch` relative to realistic concurrency, and measure.

## Takeaways
- Batch size can't exceed what's in flight. Size it from concurrency, not from hopes.
- Prefer greedy batching unless measurements say waiting helps.
- Always load-test the batcher itself. It's easy to optimise yourself into a latency floor.
