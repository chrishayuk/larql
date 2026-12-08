# GQ3 — corrections after the second independent implementation review (2026-11-22)

**For the owner's review. Nothing is frozen.** Model-free: no model was run, no capture was made, and no
captured activation or model continuation was read. The reviewer (a language model in a fresh context,
read-only) found the decoding analysis sound and free of held-out leakage, and the package not fit to
freeze. Each finding is listed with the change made and the evidence. No decoding definition, threshold,
criterion or the 0.01 rule was changed. Expectations for everything measured here were written in
`SYNTH-expectations.md` ("Round 2 additions") before the code was changed or run.

## Findings, changes, evidence

| # | Finding | Change | Evidence |
|---|---|---|---|
| 1a | **Blocking.** Bare "UTC" counted as offset 0 even when an offset followed: " UTC plus one hour", " UTC (+1)", " UTC+" all matched for Ivory Coast | Offsets are parsed, including a bracketed one. Bare UTC or GMT is offset 0 only when nothing offset-like follows. Something offset-like that cannot be parsed is unresolved | Unit tests `test_second_review_probes`: unresolved, no match, unresolved. " UTC" and " GMT." still match; " UTC (+1)" matches for Benin |
| 1b | **Blocking.** A shared currency word matched: " Swiss franc" for Benin, " Qatari riyal" for Saudi Arabia. Ambiguity was judged among the 24 pilot countries only | A suffix variant matches only if no different value of **any of the 197 countries** in the snapshot has the same words. Otherwise it is an ambiguous variant: unresolved on its own, and no match when it sits inside another value's full label. "Another value beside a valid one" is also judged against all 197 | Probes now no match. " riyal" and " the CFA franc" are unresolved; " Saudi riyal" and " ouguiya" match. 20 currency variants are ambiguous, 7 match |
| 1c | **Blocking.** " 229 million people" matched Benin's calling code | A code must stand alone: optional "+" or "00"; not followed by a quantity word, a decimal part, a percent sign or another digit group; a code of four or more digits needs its prefix (a bare "1869" may be a year) | Probe now no match; " +229", " 00229.", " 229", " +1 869" still match |
| 1d | `ANSWER-rules.md` called the accuracy a lower bound, which the false matches made untrue | Replaced by a statement of what a match and a no match do and do not mean; the rule is described as neither bound | `ANSWER-rules.md`, "What the rule guarantees and what it does not" |
| 1e | (found while fixing 1b) With all 197 countries as the ground, a named zone beside a correct offset ("UTC+01:00 (West Africa Time)") became unresolved, because another country's annotation has that name | For time zones another zone is judged by its offset only | Unit test `test_time_zones` unchanged and passing |
| 2 | The per-relation interpretation was filled even when no pair effect was noted; secondary tests and the residual rows reused the wording of a finding | Without a pair effect every interpretation is "not applicable: no pair effect noted" (the numbers are kept). Readings of the all-held-out test and of both tests on residual rows begin "secondary, not a finding:" | Synthetic cases A, E and N1 (required expectations); unit test `test_no_pair_effect_makes_every_interpretation_not_applicable` |
| 3a | The reader accepted a synthetic manifest in a real run, and extra index ids | A synthetic capture is read only with `--synthetic`, and a real one never with it. The index must hold the bank's ids exactly once each | Unit test `test_reader_refuses_synthetic_without_flag_and_bad_indexes` (seven cases) and `test_reader_refuses_changed_rows` |
| 3b | The report recorded no hashes | It records the sha256 of the bank, the analysis script, the capture manifest and the answers file | Suite gate "report holds bank, script and manifest hashes" |
| 3c | Tie tolerance applied to the enumerated null only | The same 1e-12 tolerance in the sampled null | Unit test `test_perm_p_tie_tolerance` |
| 3d | Timings and absolute paths made reports differ between runs | Moved to a side log; the main report is byte-reproducible | Suite gate: a second run of case A is byte-identical |
| 4a | No false-positive rate over many seeds | Measured, 200 seeds in each of five null cases | Table below; gate passed |
| 4b | No power or weak-effect case | Amplitude sweeps for a pair and an object component, 100 seeds each | Table below |
| 4c | No case where one null passes alone | Case N1 | Entity p 0.0005, relation p 0.033, no pair effect |
| 4d | No expectations on several parts of the report | Added for the residual rows, sentence-initial class, causal-order diagnostic, half-split control, tagged ablation, bootstrap coverage, answer split and an admission baseline below ceiling | All pass (table below) |
| 5a | Case F's admission baseline of 0.35 was a generator artefact: a prompt ending with its subject got a final-token vector, which is the subject's own token | The generator now treats that row as a subject row | Case F admission baseline now 0.05 (carriers 0.016); case F still passes |
| 5b | The sign of the entity-by-frame leak in the secondary test was not understood | Recorded: frame ids are shared across relations, so the leak partly falls into the entity main effect and can change sign. Not a code fault; the secondary test stays labelled as open to it | Secondary statistics: C2+ −0.039, C2− +0.018 |

## Many-seed results (primary interaction test, fast path)

The fast path runs the analysis's own `interaction_test` on final-position rows produced by the same
planting function as the full generator (checked: the two agree up to their independent noise). Layer
selection is skipped.

**False-positive rate of the decision rule (both p-values below 0.01). Required: at most 6 of 200.**

| Case | Flags | Rate | Exact 95% interval | Gate |
|---|---:|---:|---|---|
| A nothing | 2 / 200 | 0.010 | 0.001 – 0.036 | pass |
| B additive | 1 / 200 | 0.005 | 0.000 – 0.028 | pass |
| C+ entity × question | 1 / 200 | 0.005 | 0.000 – 0.028 | pass |
| C− | 1 / 200 | 0.005 | 0.000 – 0.028 | pass |
| S entity × subject position (new) | 0 / 200 | 0.000 | 0.000 – 0.018 | pass |

The single C+ run at p 0.030 / 0.017 that worried the reviewer was an ordinary draw.

**Power (no criterion).** Share of 100 runs that flag a pair effect, by amplitude of the planted component
relative to the unit entity and relation components (96 dimensions, noise 0.15 per dimension, 80 pairs):

| Amplitude | 0.05 | 0.1 | 0.15 | 0.2 | 0.3 | 0.5 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pair component | 0.04 | 0.01 | 0.17 | 0.70 | 1.00 | 1.00 | 1.00 |
| Object component (real annotations) | 0.00 | 0.05 | 0.17 | 0.52 | 1.00 | 1.00 | 1.00 |

Smallest amplitude flagged in at least 80% of runs: **0.3** for both. At 0.15 and below the test rarely
fires. This describes the test's design under synthetic noise; it is not a bound for the real capture.

## Single-run suite (all required cases pass; `synth_report.json`)

The eleven r4 cases pass again with unchanged expectations. New required items:

| Item | Result |
|---|---|
| N1, one null only | no pair effect; every interpretation "not applicable" |
| Residual rows | pair-effect flag false in A, true in E; readings prefixed |
| Sentence-initial class (B) | references for calling code, capital, internet domain only; entity 1.00 at layer 1 |
| Causal-order diagnostic (B) | one neutral-prefix held-out sentence; decoder 0.08 on it |
| Half-split relation control | B: 0.99–1.00 in all four cells; A: 0.09–0.14 |
| Tagged ablation (B) | four tagged sentences removed; relation 1.00 |
| Bootstrap coverage (unit test) | interval over sentences covers the true 0.7 in 93% of 400 matrices (required 88%); over entities 87%, as expected for eight entities |
| Answer split (EA) | 40 answered and 40 unanswered pairs; mean cosine 0.52 against −0.01; outcome table sums to 256 |
| Admission baseline below ceiling (B-adm) | 0.10 (chance 0.042); evaluated-context accuracy 0.86; difference reported |
| Reader and reproducibility | pass |

Case S, single run, for information: no pair effect (primary p 0.62 / 0.63).

## What remains unpinned or weak

- **The detectable size is synthetic.** A sensitivity check on the real rows (planting a component of known
  size into the captured rows and re-running the test) would calibrate it. It is not in the rules and is
  not implemented; it would be an addition for the owner to decide.
- **The causal-order expectation rests on one sentence.** Only one held-out non-initial sentence has a
  neutral prefix.
- **The answer split's synthetic case has no "unresolved" prompts and no answered held-out entities**; the
  table's arithmetic is tested, not its use on mixed outcomes.
- **Calling codes of two or three digits** still match as bare numbers ("57").
- **Single-token currency variants that are unique in the snapshot** ("ouguiya", "denar", "lek") count as a
  match. The review asked that shared words never match alone; unique ones are my reading.
- **"Another value beside a valid one" is now judged against all 197 countries** for every relation, not
  only currency. That is wider than the review asked and makes the rule more conservative.
- **The false-positive gate is one-sided:** it would pass a true rate of 0.05 about one time in eight.
- **Expectations-first cannot be proved** from an uncommitted directory; file times are the only record.
- Not built: the continuation runner for the answer run, the timing pilot, the 5% repeat.
