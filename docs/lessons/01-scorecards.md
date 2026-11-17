# Lesson 1: Credit scorecards: WoE, IV, points and reason codes

1. **Bin** each attribute (quantiles here; missing gets its own bin).
2. **Weight of evidence** per bin: `WoE = ln( share of goods in bin / share of bads in bin )`.
   Positive means safer than average. WoE turns any attribute, however non-linear (age is
   U-shaped here), into a monotone, comparable scale.
3. **Information value** `IV = Σ (good% − bad%) × WoE` ranks attributes. A rough guide:
   < 0.02 useless, 0.1–0.3 medium, > 0.3 strong. Prior defaults scored 0.43.
4. **Logistic regression on WoE values**, fitted by Newton's method (IRLS) in pure Go.
5. **Scale to points:** `score = offset + factor × ln(odds of good)`, with `factor = PDO / ln 2`
   and `offset = base_score − factor × ln(base_odds)`. Here 600 points = 50:1 odds, and every
   +20 points doubles the odds. Each bin of each attribute becomes a fixed number of points.

The score is a sum of lookups, so it's explainable: the **reason codes** are the attributes
where the applicant lost the most points relative to that attribute's best bin. The same
loop runs in Go (`ScoreCPU`) and in CUDA (`score_batch`).

**Evaluation** uses the metrics credit teams use: AUC/Gini, KS (the maximum gap between
cumulative score distributions of goods and bads), and calibration (mean PD vs observed rate).

## Further reading
- N. Siddiqi, *Credit Risk Scorecards*, Wiley (2006; 2nd ed. *Intelligent Credit Scoring*, 2017)
- L. Thomas, D. Edelman, J. Crook, *Credit Scoring and Its Applications*, SIAM (2002)
