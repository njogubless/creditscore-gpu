package scorecard

import "sort"

// AUC of risk scores (higher = riskier) against labels (1 = default), with ties averaged.
func AUC(risk []float64, y []int) float64 {
	idx := make([]int, len(risk))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return risk[idx[a]] < risk[idx[b]] })
	var rankSum, pos float64
	for i := 0; i < len(idx); {
		j := i
		for j+1 < len(idx) && risk[idx[j+1]] == risk[idx[i]] {
			j++
		}
		r := float64(i+j)/2 + 1
		for k := i; k <= j; k++ {
			if y[idx[k]] == 1 {
				rankSum += r
				pos++
			}
		}
		i = j + 1
	}
	neg := float64(len(y)) - pos
	if pos == 0 || neg == 0 {
		return 0.5
	}
	return (rankSum - pos*(pos+1)/2) / (pos * neg)
}

// KS is the Kolmogorov-Smirnov statistic: the maximum gap between the
// cumulative distributions of risk for defaulters and non-defaulters.
// A standard credit-model metric (higher = better separation).
func KS(risk []float64, y []int) float64 {
	idx := make([]int, len(risk))
	for i := range idx {
		idx[i] = i
	}
	sort.Slice(idx, func(a, b int) bool { return risk[idx[a]] > risk[idx[b]] })
	var pos, neg float64
	for _, v := range y {
		if v == 1 {
			pos++
		} else {
			neg++
		}
	}
	var cp, cn, best float64
	for i := 0; i < len(idx); {
		j := i
		for j+1 < len(idx) && risk[idx[j+1]] == risk[idx[i]] {
			j++
		}
		for k := i; k <= j; k++ {
			if y[idx[k]] == 1 {
				cp++
			} else {
				cn++
			}
		}
		if d := cp/pos - cn/neg; d > best {
			best = d
		}
		i = j + 1
	}
	return best
}
