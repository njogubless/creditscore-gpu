# Lesson 2: One goroutine owns the GPU: the actor pattern in Go

A CUDA context is current **per OS thread**, while Go schedules goroutines across threads.
Instead of fighting that, creditscore gives the GPU exactly one owner:

```go
func (b *Batcher) loop(...) {
    runtime.LockOSThread()       // this goroutine never changes thread
    s, err := newScorer()        // the context is created on that thread
    for { batch := collect(); results := s.Score(batch); reply(results) }
}
```

HTTP handlers never touch CUDA. They send an `item{ctx, x, resp}` on a bounded channel and
wait on `resp` or their deadline. That gives:
- **Correctness:** no context or thread confusion, and no locks around the device.
- **Batching for free:** the owner drains the queue, and one launch serves many requests.
- **Clean failure:** a scorer error is delivered to every caller in the batch.
- **Clean shutdown:** close `quit`, the owner answers what's queued with `ErrClosed`, then exits.

Reply channels are buffered (size 1), so the owner never blocks on a caller that already
gave up.
