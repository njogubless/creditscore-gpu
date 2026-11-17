# Lesson 6: The empty-bin bug: when "unknown" looks like "very risky"

## The symptom
A test applicant with three prior defaults, who left several fields blank, came back with
top reason `months_on_network`, not `prior_defaults`.

## The cause
Every attribute gets a "missing" bin. For `months_on_network`, nobody in the training data
had it missing, so that bin was **empty**. WoE uses +0.5 smoothing to stay finite:

```
WoE = ln( (0 + 0.5) / G'  ÷  (0 + 0.5) / B' ) = ln(B' / G')
```

With 16× more goods than bads, that's about ln(1/16) ≈ −2.8: the scorecard treated "unknown"
as one of the riskiest possible values, worse than three prior defaults.

## The fix
A bin with **no training observations** gets WoE = 0, which is neutral: it neither helps nor
hurts. Smoothing still applies to sparse but non-empty bins. A regression test pins it down
(`TestUnseenMissingBinIsNeutral`).

## Takeaways
- Smoothing that keeps maths finite can still encode a strong, wrong belief.
- Production data has missing patterns the training data didn't. Decide deliberately what an
  unseen category means.
- Test explanations (reason codes), not just scores. That's where this bug showed up.
