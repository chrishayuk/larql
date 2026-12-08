# GW-SG-CONSTRUCT-1 — prospective precision of the planned design

**Status:** simulation, 2026-11-14. No model run and no outcome from the
confirmation cohort was used. **No margin is selected here.**
**Design:** [gw-sg-construct-1.md](gw-sg-construct-1.md), a draft.

## Question

With 15 subjects per split, how often would a candidate pass a
non-inferiority gate against the single-foreign-donor oracle, for each
candidate margin and each true shortfall?

## Frozen assumptions

Taken from GW-SG-BRIDGE-1B's published adjudication:

| Assumption | Value | Source |
|---|---|---|
| Oracle rate `rel`(O-X) | 0.76 | 1B: 0.750 and 0.778 |
| Intra-subject correlation | 0 and 0.3 | 1B's bootstrap SE for that contrast was 0.062 to 0.082 on about 45 rows, against a binomial 0.063 |
| Eligible fraction | 0.80 | 1B: 43 to 46 of 54 to 55 rows |
| Design | 15 subjects × 4 rows, two splits, both must pass | the draft |
| Bound | one-sided 95% subject-clustered bootstrap | the draft |

The unknown that matters most is how the candidate's outcome relates to the
oracle's on the same row. Two bracketing cases are simulated:

- **independent given subject:** the two share only the subject's difficulty;
- **nested:** the candidate succeeds only on rows where the oracle does.

2,000 simulated experiments per cell, 1,000 bootstrap draws each.

## Probability of passing on both splits

Independent given subject, correlation 0:

| True shortfall | m = 0.05 | 0.10 | 0.15 | 0.20 | 0.25 |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.03 | 0.12 | 0.31 | 0.55 | 0.77 |
| 0.05 | 0.00 | 0.02 | 0.10 | 0.28 | 0.51 |
| 0.10 | 0.00 | 0.01 | 0.03 | 0.10 | 0.28 |
| 0.20 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 |

Independent given subject, correlation 0.3:

| True shortfall | m = 0.05 | 0.10 | 0.15 | 0.20 | 0.25 |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.05 | 0.18 | 0.48 | 0.74 | 0.90 |
| 0.05 | 0.01 | 0.04 | 0.19 | 0.45 | 0.71 |
| 0.10 | 0.00 | 0.01 | 0.04 | 0.15 | 0.41 |
| 0.20 | 0.00 | 0.00 | 0.00 | 0.01 | 0.04 |

Nested (the two correlations agree to within 0.01):

| True shortfall | m = 0.05 | 0.10 | 0.15 | 0.20 | 0.25 |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 0.05 | 0.10 | 0.38 | 0.78 | 0.97 | 1.00 |
| 0.10 | 0.00 | 0.02 | 0.17 | 0.54 | 0.85 |
| 0.20 | 0.00 | 0.00 | 0.00 | 0.01 | 0.09 |

The control contrast (`rel`(candidate) against the permuted arm, bar 0.20)
passes in at least 0.96 of experiments for every shortfall up to 0.20.

## Reading

- The typical distance from point estimate to bound is 0.11 to 0.15 when the
  outcomes are independent given subject. A margin of 0.10 is inside that
  distance: a candidate exactly as good as the oracle would pass about one
  time in eight to one in five.
- Under independence, no margin up to 0.25 gives a truly equal candidate a 95%
  chance of passing; 0.25 gives 0.77 to 0.90, and it would also pass a
  candidate that is 0.10 worse about a third of the time.
- Everything turns on the coupling. If candidate and oracle fail on the same
  rows, small margins become usable. That coupling is not known in advance
  and cannot be estimated without candidate outcomes.
- So a non-inferiority margin against the oracle is not well powered at this
  size. A superiority-style gate with a fixed absolute bar, which is what 1B
  used, would be.

## Simplifications, all of which make these numbers optimistic

- One contrast per split, unadjusted. The registered simultaneous family
  would widen every bound.
- Target-subject bootstrap only. The donor-subject bound can only be lower.
- Eligibility independent across rows. The census shows it is not: one wrong
  subject removes several rows.
- Eligibility at 1B's 0.80. The confirmation cohort's test split is lower.

## Files

`scripts/gwsgconstruct1_precision.py` (assumptions, seed and grid are
constants in the file); `bench/gw-sg-construct-1/precision.json`.
