// Package scorecard trains and applies a WoE-binned logistic scorecard: the
// standard model in retail credit because every decision can be explained.
//
// Training:
//  1. Bin each feature at quantiles; missing values get their own bin.
//  2. Weight of evidence per bin: WoE = ln( (goods_i / G) / (bads_i / B) ).
//     Information value IV = sum (good% - bad%) * WoE ranks features.
//  3. Logistic regression of default on the WoE values (Newton / IRLS).
//  4. Scale to points: score = offset + factor * ln(odds of good), with
//     factor = PDO / ln 2. Each bin of each feature gets a fixed number of
//     points, so a score is a sum of table lookups.
//
// Scoring is lookups + a sum + a logistic, which maps directly onto a GPU
// kernel (gpu.go). Reason codes are the features that lost the most points
// relative to their best bin. See docs/lessons/01-scorecards.md.
package scorecard

import (
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"sort"
)

// Model is a trained scorecard.
type Model struct {
	Features  []string    `json:"features"`
	Cuts      [][]float32 `json:"cuts"`   // per feature, ascending cut points; bin = #cuts < x
	Points    [][]float32 `json:"points"` // per feature: len(cuts)+1 bins, then 1 missing bin
	WoE       [][]float64 `json:"woe"`
	IV        []float64   `json:"iv"`
	Coef      []float64   `json:"coef"` // logistic coefficients on WoE
	Intercept float64     `json:"intercept"`
	Offset    float64     `json:"offset"`
	Factor    float64     `json:"factor"`
	BaseScore float64     `json:"base_score"`
	BaseOdds  float64     `json:"base_odds"`
	PDO       float64     `json:"pdo"`
}

// Options for training.
type Options struct {
	MaxBins   int     // per feature, excluding missing (default 8)
	BaseScore float64 // default 600
	BaseOdds  float64 // good:bad odds at BaseScore (default 50)
	PDO       float64 // points to double the odds (default 20)
	L2        float64 // ridge penalty for stability (default 1e-3)
}

func (o Options) withDefaults() Options {
	if o.MaxBins == 0 {
		o.MaxBins = 8
	}
	if o.BaseScore == 0 {
		o.BaseScore = 600
	}
	if o.BaseOdds == 0 {
		o.BaseOdds = 50
	}
	if o.PDO == 0 {
		o.PDO = 20
	}
	if o.L2 == 0 {
		o.L2 = 1e-3
	}
	return o
}

func isNaN32(v float32) bool { return v != v }

// Bin returns the bin of x for a feature's cuts; missing values go to len(cuts)+1.
func Bin(cuts []float32, x float32) int {
	if isNaN32(x) {
		return len(cuts) + 1
	}
	b := 0
	for b < len(cuts) && x > cuts[b] {
		b++
	}
	return b
}

func quantileCuts(vals []float32, maxBins int) []float32 {
	v := make([]float64, 0, len(vals))
	for _, x := range vals {
		if !isNaN32(x) {
			v = append(v, float64(x))
		}
	}
	if len(v) == 0 {
		return nil
	}
	sort.Float64s(v)
	var cuts []float32
	for k := 1; k < maxBins; k++ {
		c := float32(v[(len(v)-1)*k/maxBins])
		if (len(cuts) == 0 || c > cuts[len(cuts)-1]) && c < float32(v[len(v)-1]) {
			cuts = append(cuts, c) // distinct cuts only (discrete features get fewer bins)
		}
	}
	return cuts
}

// Train fits a scorecard on row-major X (n x F) and labels y (1 = default).
func Train(features []string, X [][]float32, y []int, opt Options) (*Model, error) {
	opt = opt.withDefaults()
	n, F := len(X), len(features)
	if n == 0 || n != len(y) {
		return nil, errors.New("scorecard: X and y must be non-empty and the same length")
	}
	var goods, bads float64
	for _, v := range y {
		if v == 1 {
			bads++
		} else {
			goods++
		}
	}
	if goods == 0 || bads == 0 {
		return nil, errors.New("scorecard: training data needs both defaults and non-defaults")
	}
	m := &Model{Features: features, Cuts: make([][]float32, F), WoE: make([][]float64, F), IV: make([]float64, F)}
	W := make([][]float64, n) // WoE-encoded design matrix
	for i := range W {
		W[i] = make([]float64, F)
	}
	for f := 0; f < F; f++ {
		col := make([]float32, n)
		for i := range X {
			if len(X[i]) != F {
				return nil, fmt.Errorf("scorecard: row %d has %d values, want %d", i, len(X[i]), F)
			}
			col[i] = X[i][f]
		}
		cuts := quantileCuts(col, opt.MaxBins)
		nb := len(cuts) + 2
		g, b := make([]float64, nb), make([]float64, nb)
		bins := make([]int, n)
		for i, x := range col {
			k := Bin(cuts, x)
			bins[i] = k
			if y[i] == 1 {
				b[k]++
			} else {
				g[k]++
			}
		}
		woe := make([]float64, nb)
		for k := 0; k < nb; k++ {
			if g[k]+b[k] == 0 {
				// No training data in this bin (typically "missing" for a field
				// that was always filled in). Smoothing alone would give it
				// WoE ~ ln(bads/goods), i.e. treat "unknown" as very risky.
				// Neutral (0) means the bin neither helps nor hurts.
				woe[k] = 0
				continue
			}
			// +0.5 smoothing keeps sparse bins finite
			gp, bp := (g[k]+0.5)/(goods+0.5*float64(nb)), (b[k]+0.5)/(bads+0.5*float64(nb))
			woe[k] = math.Log(gp / bp)
			m.IV[f] += (gp - bp) * woe[k]
		}
		m.Cuts[f], m.WoE[f] = cuts, woe
		for i := range W {
			W[i][f] = woe[bins[i]]
		}
	}
	coef, icpt, err := logisticIRLS(W, y, opt.L2)
	if err != nil {
		return nil, err
	}
	m.Coef, m.Intercept = coef, icpt
	m.PDO, m.BaseScore, m.BaseOdds = opt.PDO, opt.BaseScore, opt.BaseOdds
	m.Factor = opt.PDO / math.Ln2
	m.Offset = opt.BaseScore - m.Factor*math.Log(opt.BaseOdds)
	// logit_bad = icpt + sum_f c_f * woe_f;  score = offset - factor * logit_bad
	// -> points_f(bin) = -factor * (c_f * woe_f(bin) + icpt / F)
	m.Points = make([][]float32, F)
	for f := 0; f < F; f++ {
		m.Points[f] = make([]float32, len(m.WoE[f]))
		for k, w := range m.WoE[f] {
			m.Points[f][k] = float32(-m.Factor * (coef[f]*w + icpt/float64(F)))
		}
	}
	return m, nil
}

// logisticIRLS fits P(y=1) = sigmoid(b0 + X b) by Newton's method.
func logisticIRLS(X [][]float64, y []int, l2 float64) ([]float64, float64, error) {
	n, F := len(X), len(X[0])
	p := F + 1
	beta := make([]float64, p) // [b0, b1..bF]
	for iter := 0; iter < 50; iter++ {
		H := make([][]float64, p)
		for i := range H {
			H[i] = make([]float64, p)
		}
		g := make([]float64, p)
		row := make([]float64, p)
		for i := 0; i < n; i++ {
			row[0] = 1
			copy(row[1:], X[i])
			z := 0.0
			for j := 0; j < p; j++ {
				z += beta[j] * row[j]
			}
			mu := 1 / (1 + math.Exp(-z))
			w := mu * (1 - mu)
			for a := 0; a < p; a++ {
				g[a] += (float64(y[i]) - mu) * row[a]
				for b := a; b < p; b++ {
					H[a][b] += w * row[a] * row[b]
				}
			}
		}
		for a := 0; a < p; a++ {
			for b := 0; b < a; b++ {
				H[a][b] = H[b][a]
			}
			if a > 0 { // don't penalise the intercept
				H[a][a] += l2 * float64(n)
				g[a] -= l2 * float64(n) * beta[a]
			}
		}
		step, err := solve(H, g)
		if err != nil {
			return nil, 0, err
		}
		maxStep := 0.0
		for j := range beta {
			beta[j] += step[j]
			maxStep = math.Max(maxStep, math.Abs(step[j]))
		}
		if maxStep < 1e-8 {
			break
		}
	}
	return beta[1:], beta[0], nil
}

// solve A x = b by Gaussian elimination with partial pivoting.
func solve(A [][]float64, b []float64) ([]float64, error) {
	n := len(b)
	M := make([][]float64, n)
	for i := range A {
		M[i] = append(append([]float64(nil), A[i]...), b[i])
	}
	for c := 0; c < n; c++ {
		piv := c
		for r := c + 1; r < n; r++ {
			if math.Abs(M[r][c]) > math.Abs(M[piv][c]) {
				piv = r
			}
		}
		if math.Abs(M[piv][c]) < 1e-12 {
			return nil, errors.New("scorecard: singular system (a feature has no variation?)")
		}
		M[c], M[piv] = M[piv], M[c]
		for r := c + 1; r < n; r++ {
			f := M[r][c] / M[c][c]
			for k := c; k <= n; k++ {
				M[r][k] -= f * M[c][k]
			}
		}
	}
	x := make([]float64, n)
	for r := n - 1; r >= 0; r-- {
		s := M[r][n]
		for k := r + 1; k < n; k++ {
			s -= M[r][k] * x[k]
		}
		x[r] = s / M[r][r]
	}
	return x, nil
}

// Result of scoring one application.
type Result struct {
	Score   float32 `json:"score"`   // higher = safer
	PD      float32 `json:"pd"`      // probability of default
	Reasons []int   `json:"reasons"` // up to 3 feature indices, most adverse first
}

// MaxReasons is the number of reason codes returned.
const MaxReasons = 3

// ScoreCPU scores one application (the reference the GPU kernel must match).
func (m *Model) ScoreCPU(x []float32) Result {
	var total float32
	type loss struct {
		f int
		v float32
	}
	var top [MaxReasons]loss
	for i := range top {
		top[i].f = -1
	}
	for f := range m.Points {
		pts := m.Points[f][Bin(m.Cuts[f], x[f])]
		total += pts
		l := m.maxPoints(f) - pts
		if l <= 0 {
			continue
		}
		for k := 0; k < MaxReasons; k++ { // keep the 3 largest losses, sorted
			if top[k].f < 0 || l > top[k].v {
				copy(top[k+1:], top[k:MaxReasons-1])
				top[k] = loss{f, l}
				break
			}
		}
	}
	score := float32(m.Offset) + total
	pd := float32(1 / (1 + math.Exp((float64(score)-m.Offset)/m.Factor)))
	r := Result{Score: score, PD: pd}
	for _, t := range top {
		if t.f >= 0 {
			r.Reasons = append(r.Reasons, t.f)
		}
	}
	return r
}

func (m *Model) maxPoints(f int) float32 {
	mx := m.Points[f][0]
	for _, p := range m.Points[f] {
		if p > mx {
			mx = p
		}
	}
	return mx
}

// Save writes the model as JSON.
func (m *Model) Save(path string) error {
	b, err := json.MarshalIndent(m, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}

// Load reads a model.
func Load(path string) (*Model, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var m Model
	if err := json.Unmarshal(b, &m); err != nil {
		return nil, err
	}
	if len(m.Points) != len(m.Features) || len(m.Cuts) != len(m.Features) {
		return nil, errors.New("scorecard: malformed model file")
	}
	return &m, nil
}
