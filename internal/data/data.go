// Package data defines the loan-application schema and a synthetic generator.
//
// The applicant population mimics digital lending in Kenya: incomes and loan
// sizes in KES, mobile-money turnover, months on the mobile network, and chama
// (savings group) contributions as alternative credit data. Defaults are drawn
// from a hidden, non-linear risk function, so a model has to learn real
// structure and its accuracy can be checked against the true probabilities.
package data

import (
	"math"
	"math/rand"
)

// Feature names, in column order.
var Features = []string{
	"age",               // years
	"monthly_income",    // KES (may be missing)
	"loan_amount",       // KES
	"tenure_months",     // loan term
	"mm_turnover_90d",   // mobile-money turnover, KES, last 90 days
	"months_on_network", // SIM age
	"prior_defaults",    // count
	"debt_to_income",    // ratio
	"inquiries_6m",      // credit applications in 6 months
	"chama_savings_12m", // savings-group contributions, KES (may be missing)
}

// F is the number of features.
var F = len(Features)

// Dataset is row-major applications plus labels and true default probabilities.
type Dataset struct {
	X      [][]float32 // n x F; NaN = missing
	Y      []int       // 1 = defaulted
	TruePD []float64
}

func clamp(v, lo, hi float64) float64 { return math.Max(lo, math.Min(hi, v)) }

// Generate draws n applications.
func Generate(n int, seed int64) Dataset {
	r := rand.New(rand.NewSource(seed))
	d := Dataset{X: make([][]float32, n), Y: make([]int, n), TruePD: make([]float64, n)}
	for i := 0; i < n; i++ {
		age := clamp(18+r.ExpFloat64()*14, 18, 70)
		income := math.Exp(10.3 + 0.7*r.NormFloat64()) // median ~30k KES
		loan := income * math.Exp(-0.2+0.6*r.NormFloat64())
		tenure := float64([]int{1, 3, 6, 12, 24}[r.Intn(5)])
		turnover := income * 3 * math.Exp(0.5*r.NormFloat64())
		network := clamp(r.ExpFloat64()*40, 1, 240)
		prior := 0.0
		if p := r.Float64(); p < 0.12 {
			prior = 1
			if p < 0.04 {
				prior = 2 + float64(r.Intn(2))
			}
		}
		dti := clamp(0.05+r.ExpFloat64()*0.3, 0, 3)
		inq := float64(r.Intn(3))
		if r.Float64() < 0.15 {
			inq += float64(r.Intn(8))
		}
		chama := 0.0
		if r.Float64() < 0.45 {
			chama = income * 12 * r.Float64() * 0.15
		}

		// hidden risk: non-linear in age, ratios, alternative data
		logit := -3.3 +
			0.9*math.Pow((age-38)/20, 2) - 0.25*(age-38)/20 + // U-shaped in age
			0.55*math.Log(loan/income) +
			0.012*tenure +
			-0.35*math.Log1p(turnover/income) +
			-0.45*math.Log1p(network/12) +
			1.1*prior +
			1.2*clamp(dti, 0, 1.5) +
			0.18*inq +
			-0.6*math.Log1p(chama/(income+1)*4) +
			0.35*r.NormFloat64() // unobserved factors
		pd := 1 / (1 + math.Exp(-logit))
		y := 0
		if r.Float64() < pd {
			y = 1
		}
		row := []float32{float32(age), float32(income), float32(loan), float32(tenure), float32(turnover),
			float32(network), float32(prior), float32(dti), float32(inq), float32(chama)}
		if r.Float64() < 0.05 { // missing income: applicant skipped the field
			row[1] = float32(math.NaN())
		}
		if r.Float64() < 0.10 { // missing chama data: no group membership on file
			row[9] = float32(math.NaN())
		}
		d.X[i], d.Y[i], d.TruePD[i] = row, y, pd
	}
	return d
}

// Split returns the first frac as train and the rest as test.
func (d Dataset) Split(frac float64) (Dataset, Dataset) {
	k := int(float64(len(d.Y)) * frac)
	return Dataset{d.X[:k], d.Y[:k], d.TruePD[:k]}, Dataset{d.X[k:], d.Y[k:], d.TruePD[k:]}
}

// DefaultRate is the fraction of y == 1.
func (d Dataset) DefaultRate() float64 {
	s := 0
	for _, y := range d.Y {
		s += y
	}
	return float64(s) / float64(len(d.Y))
}
