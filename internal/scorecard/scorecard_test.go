package scorecard

import (
	"math"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/njogubless/creditscore-gpu/internal/cuda"
	"github.com/njogubless/creditscore-gpu/internal/data"
)

var (
	once  sync.Once
	model *Model
	test  data.Dataset
)

func trained(t *testing.T) (*Model, data.Dataset) {
	once.Do(func() {
		tr, te := data.Generate(60_000, 1).Split(0.7)
		m, err := Train(data.Features, tr.X, tr.Y, Options{})
		if err != nil {
			t.Fatal(err)
		}
		model, test = m, te
	})
	return model, test
}

func TestAUCAndKSMatchSciPy(t *testing.T) {
	risk := []float64{0.1, 0.4, 0.35, 0.8, 0.65, 0.2, 0.9, 0.5, 0.5, 0.05}
	y := []int{0, 0, 1, 1, 0, 0, 1, 1, 0, 0}
	if a := AUC(risk, y); math.Abs(a-0.8125) > 1e-12 {
		t.Errorf("AUC %v want 0.8125", a)
	}
	if k := KS(risk, y); math.Abs(k-0.5) > 1e-12 {
		t.Errorf("KS %v want 0.5", k)
	}
}

func TestModelQualityAndCalibration(t *testing.T) {
	m, te := trained(t)
	risk := make([]float64, len(te.Y))
	var sum float64
	for i, x := range te.X {
		r := m.ScoreCPU(x)
		risk[i], sum = float64(r.PD), sum+float64(r.PD)
	}
	auc, ceiling := AUC(risk, te.Y), AUC(te.TruePD, te.Y)
	if auc < 0.74 || auc > ceiling {
		t.Errorf("AUC %.4f (ceiling %.4f)", auc, ceiling)
	}
	if mean, rate := sum/float64(len(te.Y)), te.DefaultRate(); math.Abs(mean-rate) > 0.01 {
		t.Errorf("poorly calibrated: mean PD %.4f vs rate %.4f", mean, rate)
	}
	if m.IV[6] < 0.3 {
		t.Errorf("prior_defaults should be the strongest feature, IV %.3f", m.IV[6])
	}
}

func TestPointsScaling(t *testing.T) {
	m, _ := trained(t)
	// by construction: PDO more points = double the odds of good
	odds := func(score float64) float64 { return math.Exp((score - m.Offset) / m.Factor) }
	if r := odds(620) / odds(600); math.Abs(r-2) > 1e-9 {
		t.Errorf("+20 points multiplies odds by %v, want 2", r)
	}
	if o := odds(600); math.Abs(o-50) > 1e-9 {
		t.Errorf("odds at 600 = %v, want 50", o)
	}
	// score and PD agree: PD = 1 / (1 + odds_good)
	x := []float32{30, 40000, 20000, 6, 150000, 36, 0, 0.3, 1, 5000}
	r := m.ScoreCPU(x)
	if want := 1 / (1 + odds(float64(r.Score))); math.Abs(float64(r.PD)-want) > 1e-5 {
		t.Errorf("PD %v inconsistent with score (want %v)", r.PD, want)
	}
}

func TestBinsAndMissing(t *testing.T) {
	cuts := []float32{10, 20, 30}
	for x, want := range map[float32]int{5: 0, 10: 0, 10.5: 1, 30: 2, 31: 3} {
		if b := Bin(cuts, x); b != want {
			t.Errorf("Bin(%v) = %d want %d", x, b, want)
		}
	}
	if b := Bin(cuts, float32(math.NaN())); b != 4 {
		t.Errorf("missing -> %d, want 4", b)
	}
	m, _ := trained(t)
	x := []float32{30, float32(math.NaN()), 20000, 6, 150000, 36, 0, 0.3, 1, float32(math.NaN())}
	if r := m.ScoreCPU(x); math.IsNaN(float64(r.Score)) || r.PD <= 0 || r.PD >= 1 {
		t.Errorf("missing values broke scoring: %+v", r)
	}
}

func TestUnseenMissingBinIsNeutral(t *testing.T) {
	m, _ := trained(t)
	f := 5 // months_on_network: never missing in the training data
	missing := m.WoE[f][len(m.Cuts[f])+1]
	if missing != 0 {
		t.Fatalf("empty missing bin WoE = %v, want neutral 0", missing)
	}
}

func TestReasonCodesPointToRiskyFeatures(t *testing.T) {
	m, _ := trained(t)
	good := []float32{38, 80000, 20000, 3, 400000, 120, 0, 0.1, 0, 60000}
	bad := append([]float32(nil), good...)
	bad[6] = 3 // prior defaults
	bad[8] = 9 // many recent inquiries
	rg, rb := m.ScoreCPU(good), m.ScoreCPU(bad)
	if rb.Score >= rg.Score || rb.PD <= rg.PD {
		t.Fatalf("risky applicant should score lower: good %+v bad %+v", rg, rb)
	}
	if len(rb.Reasons) == 0 || rb.Reasons[0] != 6 {
		t.Errorf("top reason should be prior_defaults (6): %v", rb.Reasons)
	}
	if len(rb.Reasons) > MaxReasons {
		t.Errorf("too many reasons %v", rb.Reasons)
	}
}

func TestSaveLoadAndCPUScorer(t *testing.T) {
	m, te := trained(t)
	p := filepath.Join(t.TempDir(), "m.json")
	if err := m.Save(p); err != nil {
		t.Fatal(err)
	}
	m2, err := Load(p)
	if err != nil {
		t.Fatal(err)
	}
	rows := te.X[:100]
	out, err := CPUScorer{M: m2}.Score(FeatureMajor(rows, len(m.Features)), len(rows))
	if err != nil {
		t.Fatal(err)
	}
	for i, x := range rows {
		if want := m.ScoreCPU(x); out[i].Score != want.Score {
			t.Fatalf("row %d: %v vs %v", i, out[i], want)
		}
	}
	if _, err := (CPUScorer{M: m}).Score(make([]float32, 3), 2); err == nil {
		t.Error("wrong-sized input should fail")
	}
}

func TestTrainRejectsBadInput(t *testing.T) {
	if _, err := Train([]string{"a"}, [][]float32{{1}, {2}}, []int{0, 0}, Options{}); err == nil ||
		!strings.Contains(err.Error(), "both") {
		t.Errorf("single-class data: %v", err)
	}
	if _, err := Train([]string{"a"}, nil, nil, Options{}); err == nil {
		t.Error("empty data accepted")
	}
}

func TestKernelCompiles(t *testing.T) {
	nv, err := cuda.LoadNVRTC()
	if err != nil {
		t.Skip(err)
	}
	ptx, log, err := nv.Compile(KernelSource, "score.cu", "--gpu-architecture=compute_75")
	if err != nil || !strings.Contains(ptx, ".entry score_batch") {
		t.Fatalf("%v\n%s", err, log)
	}
}

func TestGPUMatchesCPU(t *testing.T) {
	m, te := trained(t)
	g, err := NewGPUScorer(m)
	if err != nil {
		t.Skip(err)
	}
	defer g.Close()
	rows := te.X[:5000]
	out, err := g.Score(FeatureMajor(rows, len(m.Features)), len(rows))
	if err != nil {
		t.Fatal(err)
	}
	for i, x := range rows {
		want := m.ScoreCPU(x)
		if math.Abs(float64(out[i].Score-want.Score)) > 1e-3 || math.Abs(float64(out[i].PD-want.PD)) > 1e-5 {
			t.Fatalf("row %d: gpu %+v cpu %+v", i, out[i], want)
		}
		if len(out[i].Reasons) != len(want.Reasons) || (len(want.Reasons) > 0 && out[i].Reasons[0] != want.Reasons[0]) {
			t.Fatalf("row %d reasons: gpu %v cpu %v", i, out[i].Reasons, want.Reasons)
		}
	}
}
