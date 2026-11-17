package scorecard

import (
	"errors"
	"fmt"
	"unsafe"

	"github.com/njogubless/creditscore-gpu/internal/cuda"
)

// KernelSource scores a batch: one thread per application.
//
// Inputs are feature-major (X[f*n + i]) so that, for each feature, a warp
// reads 32 consecutive floats (coalesced). The model tables are small and
// read through the read-only cache. They are deliberately NOT in __constant__
// memory: threads in a warp look up *different* bins, and constant memory
// serialises divergent addresses. See docs/lessons/03-why-not-constant-memory.md.
const KernelSource = `
extern "C" __global__
void score_batch(const float* __restrict__ X, int n, int F, int B,
                 const float* __restrict__ cuts,    // F x (B-2), padded
                 const int*   __restrict__ ncuts,   // F
                 const float* __restrict__ points,  // F x B, padded; bin ncuts+1 = missing
                 const float* __restrict__ maxpts,  // F
                 float offset, float factor,
                 float* __restrict__ score, float* __restrict__ pd, int* __restrict__ reasons)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        float total = 0.f;
        int rf[3] = {-1, -1, -1};
        float rv[3] = {0.f, 0.f, 0.f};
        for (int f = 0; f < F; ++f) {
            float x = X[(long long)f * n + i];
            int nc = ncuts[f], b = 0;
            if (x != x) b = nc + 1;                                   // NaN -> missing bin
            else while (b < nc && x > cuts[f * (B - 2) + b]) ++b;
            float p = points[f * B + b];
            total += p;
            float l = maxpts[f] - p;                                  // points lost vs best bin
            if (l > 0.f) {
                for (int k = 0; k < 3; ++k) {
                    if (rf[k] < 0 || l > rv[k]) {
                        for (int s = 2; s > k; --s) { rf[s] = rf[s - 1]; rv[s] = rv[s - 1]; }
                        rf[k] = f; rv[k] = l;
                        break;
                    }
                }
            }
        }
        float s = offset + total;
        score[i] = s;
        pd[i] = 1.f / (1.f + expf((s - offset) / factor));
        reasons[3 * i] = rf[0]; reasons[3 * i + 1] = rf[1]; reasons[3 * i + 2] = rf[2];
    }
}
`

// Scorer scores feature-major batches.
type Scorer interface {
	// Score takes X in feature-major order (len = F*n) and returns n results.
	Score(xfm []float32, n int) ([]Result, error)
	Name() string
	Close()
}

// CPUScorer is the pure-Go implementation.
type CPUScorer struct{ M *Model }

// Name of the backend.
func (CPUScorer) Name() string { return "cpu" }

// Close is a no-op.
func (CPUScorer) Close() {}

// Score implements Scorer.
func (c CPUScorer) Score(xfm []float32, n int) ([]Result, error) {
	F := len(c.M.Features)
	if len(xfm) != F*n {
		return nil, fmt.Errorf("scorer: got %d values for %d x %d", len(xfm), F, n)
	}
	out := make([]Result, n)
	row := make([]float32, F)
	for i := 0; i < n; i++ {
		for f := 0; f < F; f++ {
			row[f] = xfm[f*n+i]
		}
		out[i] = c.M.ScoreCPU(row)
	}
	return out, nil
}

// GPUScorer runs score_batch. It must be used from a single goroutine that
// has called runtime.LockOSThread (the batcher's owner goroutine does).
type GPUScorer struct {
	m      *Model
	dev    *cuda.Device
	mod    *cuda.Module
	fn     *cuda.Function
	B      int
	model  []*cuda.Buffer // cuts, ncuts, points, maxpts
	cap    int            // batch capacity of the buffers below
	x      *cuda.Buffer
	score  *cuda.Buffer
	pd     *cuda.Buffer
	reason *cuda.Buffer
}

// ErrNoGPU means the GPU backend can't be used here.
var ErrNoGPU = errors.New("scorecard: no usable GPU")

// NewGPUScorer compiles the kernel and uploads the model tables once.
func NewGPUScorer(m *Model) (*GPUScorer, error) {
	drv, err := cuda.LoadDriver()
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrNoGPU, err)
	}
	dev, err := drv.Open(0)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrNoGPU, err)
	}
	nv, err := cuda.LoadNVRTC()
	if err != nil {
		return nil, err
	}
	ptx, _, err := nv.Compile(KernelSource, "score.cu", "--gpu-architecture="+dev.Arch())
	if err != nil {
		return nil, err
	}
	mod, err := dev.LoadPTX(ptx)
	if err != nil {
		return nil, err
	}
	fn, err := mod.Function("score_batch")
	if err != nil {
		return nil, err
	}
	g := &GPUScorer{m: m, dev: dev, mod: mod, fn: fn}
	cuts, ncuts, points, maxpts, B := m.Tables()
	g.B = B
	for _, host := range [][]byte{f32bytes(cuts), i32bytes(ncuts), f32bytes(points), f32bytes(maxpts)} {
		b, err := dev.Alloc(len(host))
		if err != nil {
			g.Close()
			return nil, err
		}
		if err := b.Upload(host); err != nil {
			g.Close()
			return nil, err
		}
		g.model = append(g.model, b)
	}
	return g, nil
}

// Tables flattens the model into padded arrays for the kernel.
// B = (max cuts per feature) + 2: the bins, plus the missing bin.
func (m *Model) Tables() (cuts []float32, ncuts []int32, points, maxpts []float32, B int) {
	F := len(m.Features)
	maxc := 0
	for _, c := range m.Cuts {
		if len(c) > maxc {
			maxc = len(c)
		}
	}
	B = maxc + 2
	cuts = make([]float32, F*(B-2)+1) // +1: never zero-length
	points = make([]float32, F*B)
	ncuts = make([]int32, F)
	maxpts = make([]float32, F)
	for f := 0; f < F; f++ {
		ncuts[f] = int32(len(m.Cuts[f]))
		copy(cuts[f*(B-2):], m.Cuts[f])
		nc := len(m.Cuts[f])
		for k := 0; k <= nc; k++ {
			points[f*B+k] = m.Points[f][k]
		}
		points[f*B+nc+1] = m.Points[f][nc+1] // missing bin
		maxpts[f] = m.maxPoints(f)
	}
	return
}

func f32bytes(v []float32) []byte {
	if len(v) == 0 {
		return []byte{0, 0, 0, 0}
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), 4*len(v))
}

func i32bytes(v []int32) []byte {
	if len(v) == 0 {
		return []byte{0, 0, 0, 0}
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), 4*len(v))
}

func (g *GPUScorer) ensure(n int) error {
	if n <= g.cap {
		return nil
	}
	for _, b := range []*cuda.Buffer{g.x, g.score, g.pd, g.reason} {
		b.Free()
	}
	c := 1
	for c < n {
		c *= 2 // grow geometrically: no reallocation on every slightly bigger batch
	}
	F := len(g.m.Features)
	var err error
	if g.x, err = g.dev.Alloc(4 * F * c); err != nil {
		return err
	}
	if g.score, err = g.dev.Alloc(4 * c); err != nil {
		return err
	}
	if g.pd, err = g.dev.Alloc(4 * c); err != nil {
		return err
	}
	if g.reason, err = g.dev.Alloc(4 * 3 * c); err != nil {
		return err
	}
	g.cap = c
	return nil
}

// Name of the backend.
func (g *GPUScorer) Name() string { return "gpu:" + g.dev.Name }

// Score implements Scorer: upload, one launch, download.
func (g *GPUScorer) Score(xfm []float32, n int) ([]Result, error) {
	F := len(g.m.Features)
	if len(xfm) != F*n {
		return nil, fmt.Errorf("scorer: got %d values for %d x %d", len(xfm), F, n)
	}
	if n == 0 {
		return nil, nil
	}
	if err := g.ensure(n); err != nil {
		return nil, err
	}
	if err := g.x.Upload(f32bytes(xfm)); err != nil {
		return nil, err
	}
	grid := uint32((n + 255) / 256)
	err := g.fn.Launch(cuda.Dim3{grid, 1, 1}, cuda.Dim3{256, 1, 1}, 0,
		cuda.Ptr(g.x), cuda.I32(int32(n)), cuda.I32(int32(F)), cuda.I32(int32(g.B)),
		cuda.Ptr(g.model[0]), cuda.Ptr(g.model[1]), cuda.Ptr(g.model[2]), cuda.Ptr(g.model[3]),
		cuda.F32(float32(g.m.Offset)), cuda.F32(float32(g.m.Factor)),
		cuda.Ptr(g.score), cuda.Ptr(g.pd), cuda.Ptr(g.reason))
	if err != nil {
		return nil, err
	}
	score, pd := make([]float32, n), make([]float32, n)
	reasons := make([]int32, 3*n)
	if err := g.score.Download(f32bytes(score)); err != nil { // synchronous: waits for the kernel
		return nil, err
	}
	if err := g.pd.Download(f32bytes(pd)); err != nil {
		return nil, err
	}
	if err := g.reason.Download(i32bytes(reasons)); err != nil {
		return nil, err
	}
	out := make([]Result, n)
	for i := range out {
		out[i] = Result{Score: score[i], PD: pd[i]}
		for k := 0; k < 3; k++ {
			if r := reasons[3*i+k]; r >= 0 {
				out[i].Reasons = append(out[i].Reasons, int(r))
			}
		}
	}
	return out, nil
}

// Close frees device memory.
func (g *GPUScorer) Close() {
	for _, b := range append(g.model, g.x, g.score, g.pd, g.reason) {
		b.Free()
	}
	if g.mod != nil {
		g.mod.Unload()
	}
}

// FeatureMajor converts rows to the kernel's layout.
func FeatureMajor(rows [][]float32, F int) []float32 {
	n := len(rows)
	out := make([]float32, F*n)
	for i, r := range rows {
		for f := 0; f < F; f++ {
			out[f*n+i] = r[f]
		}
	}
	return out
}
