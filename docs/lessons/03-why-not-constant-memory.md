# Lesson 3: Why the model tables aren't in constant memory

The scorecard tables (cut points and points per bin) are small and read-only, which sounds
like a textbook case for `__constant__` memory. It isn't, and the reason is the access pattern.

Constant memory is fast when **all threads in a warp read the same address**: one fetch,
broadcast to 32 threads. When threads read *different* addresses, the accesses are
**serialised**. Each thread here scores a different applicant, so for feature f they look up
different bins, i.e. different addresses.

So the tables live in ordinary global memory, marked `const __restrict__`, so loads go
through the read-only data cache. The whole model is a few kilobytes, which stays cache-
resident, and divergent addresses are served in parallel.

The inputs, by contrast, are laid out **feature-major** (`X[f*n + i]`): for each feature, a
warp reads 32 consecutive floats, which is coalesced. The batcher transposes rows into this
layout before upload.

**Rule of thumb:** constant memory for values that are uniform across a warp (filter weights,
scalars); the read-only cache for small tables indexed per thread.
