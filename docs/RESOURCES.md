# Resources

| Resource | Explains | Used in |
|---|---|---|
| ★ N. Siddiqi, *Intelligent Credit Scoring* (2nd ed.), Wiley 2017 | WoE, IV, scaling, reason codes, validation | `scorecard` |
| L. Thomas, D. Edelman, J. Crook, *Credit Scoring and Its Applications*, SIAM 2002 | the statistics of scoring | `scorecard`, metrics |
| ★ Go blog, *Go Concurrency Patterns: Pipelines and cancellation*, https://go.dev/blog/pipelines | channels, cancellation | batcher |
| Go blog, *Go Concurrency Patterns: Context*, https://go.dev/blog/context | deadlines | server |
| `net/http` `Server.Shutdown`, https://pkg.go.dev/net/http#Server.Shutdown | graceful shutdown | `cmd/creditscore` |
| Prometheus, *Exposition formats*, https://prometheus.io/docs/instrumenting/exposition_formats/ | metrics text format | `metrics` |
| NVIDIA *CUDA C++ Programming Guide*, constant memory and read-only cache | Lesson 3 | kernel |
| NVIDIA Triton, dynamic batching, https://docs.nvidia.com/deeplearning/triton-inference-server/ | batching in production | Lesson 4 |
