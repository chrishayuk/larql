# GQ3 preparation — implementation notes for rules r5 (2026-11-22)

Model-free. No model was run, no timing pilot, no capture; no captured activation and no model continuation
was read (the GQ1 outputs and the GQ2 rows included). Nothing is frozen. The r3 notes are kept as
`IMPLEMENTATION-NOTES-r3.md` and the r3 synthetic results as `synth_report_r3.json`.

## Round 2 (rules r5): after the second independent implementation review

The r4 notes are kept unchanged as `IMPLEMENTATION-NOTES-r4.md`, the r4 synthetic results as
`synth_report_r4.json` and `synth_reports_r4/`. The full record of this round is
`GQ3-corrections-round2.md`.

**Order.** (1) Round-2 expectations and gates appended to `SYNTH-expectations.md`. (2) Answer rule, tables
and their tests changed. (3) Analysis, generator and runners changed; unit tests (30) pass. (4) The
single-run suite was run once: all required cases passed. (5) The many-seed run was run once: the
false-positive gate passed in all five cases. (6) Rules edited to r5 (wording only, as listed in its
header). No code changed after step 4: the reports' recorded script hash equals `gq3_analysis.py`. No
threshold, criterion or expectation was changed after any run. The bank was not regenerated (hash
unchanged).

**Reviewer's two explanations, recorded.**

- *Case F's admission baseline of 0.35 (carriers 0.625) was a generator artefact.* Five of the 15
  non-initial admission sentences end with the subject, and the generator put the final-token vector,
  which is the subject's own token, at that row. Fixed in `synth_capture.planted`/`build`: a prompt that
  ends with its subject has one row and gets the subject-row vector only. The baseline in F is now 0.05
  (carriers 0.016), at chance, and F passes as before.
- *The sign of the secondary test in C2+ and C2− (−0.039 and +0.018).* Frame ids are shared across
  relations (one frame is a build frame for eight relations and a held-out frame for three), so an
  entity-by-frame effect partly falls into the entity main effect, and what is left can have either sign.
  It is not a code fault. The secondary test stays labelled as open to this effect, and its readings now
  carry "secondary, not a finding".

**Fast path.** `run_synth_rates.py` computes only the primary interaction test, with
`gq3_analysis.interaction_test` itself, on rows from `synth_capture.final_rows`, which uses the same
`planted()` function as the full generator. Checked against a full synthetic directory: identical signal,
independent noise. Layer selection is skipped, which is harmless only because the planted layers are
identical; on real data the layer is selected by the rules.

**Further readings made in this round (for decision).**

12. A single-token currency variant that is unique among all 197 countries counts as a match ("ouguiya").
    The review said shared words must never match alone; it did not say unique ones may.
13. "Another value beside a valid one" is judged against all 197 countries for every relation, not only
    currency; for time zones by offset only.
14. A code of four or more digits needs "+" or "00"; shorter bare numbers still count as codes unless a
    quantity word, a decimal part, a percent sign or another digit group follows.
15. Case S uses the templates' own early/late subject label for "structure". Other structures (sentence
    length, the "I looked up" frame) were not tried.
16. The detectable-size sentence quotes the synthetic sweep. A sensitivity check on the real rows would be
    more informative and is not in the rules.

**Runtime.** Single-run suite: 2 minutes 12 seconds for 15 cases. Many-seed run: 3 minutes 37 seconds for
2,400 runs. Analysis at full size is still not timed.

---

# r4 notes (kept for the record; superseded where round 2 says otherwise)

## Order in which things were done

1. `GQ3-rules-draft.md` edited to r4.
2. `SYNTH-expectations.md` rewritten for every case, with thresholds, **before** the analysis code was
   changed and before any r4 synthetic run.
3. Code changed; unit tests (23) pass.
4. `answer_tables.json`, `ANSWER-rules.md`, `score_answers.py` written from the snapshot alone.
5. The full synthetic suite was run **once**. Every required expectation passed on that run. No code,
   threshold or expectation was changed after it.

The bank was **not** regenerated: no r4 change touches it (`gq3_bank.json` sha256 `4e3f03f2…`, unchanged).

## What changed in the code

| Correction | Change |
|---|---|
| A1 | Entity layer chosen separately at the subject (non-initial) and final positions; layer 0 not eligible; layer 0 kept in all curves. Quoted entity result has absolute accuracy, the difference from layer 0 on the same prompts, and the difference from the admission-reference baseline (`admission_baseline`) |
| A2 | `pair_decoders` returns `informative` (composite below 0.95) and a status; never a verdict |
| B1 | `entity_references`: each version centred by the build entities' mean over the prompts it uses |
| B3 | Text baselines scored only on relations that have a build sentence in the class |
| B4 | Alphabetical tie-break in the pair decoders; entities taken in alphabetical order |
| B5 | `check_capture`: status, layout string, contiguous index, row count, file size, sha256, every bank cell present; token ids checked per cell. Tampering test in `capture_check_tamper_test.json`: wrong status, wrong layout, one flipped byte, a truncated file and a short index are each refused |
| B6 | Two interaction tests: primary on frame-novel held-out sentences, secondary on all held-out sentences |
| B7, B8 | Joint, neutral prefix and the pair-level answer split as defined in the rules |
| — | Relation null enumerated when it has at most 10,000 arrangements (the primary test has 120) |
| — | Object-sharing diagnostic per relation with the 10-pair minimum and the interpretation fields |

## Consequences of the r4 rules that the owner should see

1. **The primary interaction test covers five relations** (official language, time zone, lowest point,
   capital, highest point; 80 pairs). Currency, form of government, calling code and internet domain have
   no frame-novel non-initial held-out question and are unavailable. Not relaxed.
2. **Its relation null has 120 arrangements.** The smallest possible p is 1/120 = 0.0083. A pair effect at
   0.01 therefore needs the observed pairing to beat every other arrangement. In the synthetic cases with a
   planted component it did (p = 0.0083 each time). With a weaker real effect this null may be unable to
   reach 0.01 even when the entity null does. The rules state this limit; they do not change the threshold.
3. **The object-sharing diagnostic can speak for one relation in the primary test** (time zone, 12 sharing
   pairs) and for two in the secondary test (time zone; form of government, 28). Everything else is
   `unavailable`, and every pair with a unique object is `unresolved`.

## Remaining ambiguities and literal readings

1. **Interpretation without a pair effect.** The per-relation interpretation is produced whether or not a
   pair effect was noted. In the null cases time zone reads `unresolved`, which is literally correct but
   could be misread as "something was found". The rules do not say whether to blank it when there is no
   pair effect. Not changed.
2. **Admission-reference baseline, test-row centring.** The rules pin it (the same mean as the rebuilt
   references). A left-out admission sentence therefore keeps its own sentence offset, which can lower the
   baseline when sentences differ a lot. In the text-only synthetic case the baseline reads 0.35 at the
   selected layer although no entity vector is planted above layer 0; I have not traced why it is above
   1/24 there. It is reported as observed and is not used by any required check.
3. **Sentence-initial class.** Three relations only; entity references from 4 admission sentences (3
   carriers and 1 anthem). The admission-reference baseline there rests on 4 (or 3) sentences.
4. **Shuffled-label band for relation** is wide (upper end 0.15 to 0.33) because 29 build sentences are
   permuted. It is the stated chance band; the text bar is the stricter comparison.
5. **Relation under a change of entity** uses the draw order for "1–8" and "9–16", and centres by the same
   eight reference entities.
6. **Bootstrap** resamples sentences and entities of the correctness matrix of the quoted cells; references
   fixed; 2,000 resamples.
7. **DA** (additive composite from the pair references' main effects) is supplementary and labelled so.
8. **Tagged-sentence ablation**: four tagged sentences are in the pilot set, all build sentences.
9. **Answer split of the interaction test** needs an answers file; without one it is reported unavailable.
10. **Answer rule**: negation and hedge words make a valid answer unresolved wherever they stand in the
    continuation, not only before the match. That is the conservative reading; the rules (§7) and
    `ANSWER-rules.md` both state it. For the owner to accept or change before the freeze.
11. **Collision and "another entity's value"** are judged among the 24 pilot countries only.

## Not built (needs the model, and its own GO)

- The continuation runner for the answer run (8 greedy tokens per evaluated prompt, decoded to text).
- The timing and memory pilot (`gq3_timing_pilot.json`, 40 prompts) and the 5% repeat.

## Synthetic results (r4), FFN-input rows, one run

All eleven required cases pass (`synth_report.json`; per-case reports in `synth_reports/`).

| Case | Relation | Entity, subject (layer; minus layer 0) | Primary interaction: statistic, p entity / p relation | Pair effect | Notes |
|---|---:|---|---|---|---|
| A nothing | 0.10 | 0.04 (L2; +0.01) | −0.006, 0.66 / 0.63 | no | all at chance |
| B additive | 1.00 | 1.00 (L1; 0.00) | −0.015, 0.88 / 0.88 | no | admission baseline 1.00; pair decoders uninformative |
| C+ entity × question | 0.96 | 1.00 (L3) | 0.025, 0.030 / 0.017 | no | nearest to the threshold of the null cases |
| C− | 0.95 | 0.99 (L3) | −0.007, 0.71 / 0.73 | no | |
| C2+ entity × frame | 0.99 | 1.00 (L3) | −0.012, 0.80 / 0.76 | no | secondary −0.039 |
| C2− | 1.00 | 1.00 (L1) | 0.003, 0.40 / 0.40 | no | secondary 0.018, p 0.021 / 0.215 |
| D object | 1.00 | 1.00 (L1) | 0.506, 0.0005 / 0.0083 | yes | time zone `object-like` (difference 0.235, p 0.0005); four relations `unavailable` |
| E pair | 0.99 | 1.00 (L2) | 0.534, 0.0005 / 0.0083 | yes | time zone `unresolved` (difference 0.007, p 0.36); pair decoders uninformative |
| E-low | 0.34 | 0.26 (L2; −0.74) | 0.533, 0.0005 / 0.0083 | yes | DP 0.99 against composite 0.16; flagged informative |
| G shared and unique objects | 0.99 | 1.00 (L3) | 0.481, 0.0005 / 0.0083 | yes | all five relations: shared pairs `object-like` (p 0.0005), unique pairs `unresolved` with mean cosine 0.50 to 0.62 |
| F text only | 0.63 | 0.03 (L2; −0.97) | −0.019, 0.93 / 0.87 | no | final bar 0.625, prefix bar 0.52, relation at subject 0.475; layer 0 gives 1.00 |

- **Predictions for the information-only items were partly wrong.** I predicted the secondary test might be
  positive for C2+ and negative for C2−. It was −0.039 for C2+ and +0.018 (entity p 0.021) for C2−. Neither
  is flagged, and neither is required. The sign of the entity-by-frame leak is not understood; the
  secondary test stays labelled as open to it.
- **C+ is the closest null case** (p 0.030 and 0.017 against a threshold of 0.01). One seed; the
  false-positive rate of the primary test under frame effects has not been estimated over many seeds.
- **Word check:** "address" does not occur in any report or summary.

## Runtime

Analysis on a synthetic case (4 layers, hidden 96, fast resample counts): about 10 seconds for both row
files; the whole suite 1 minute 54 seconds. **Not timed at full size** (34 layers, hidden 2,560, full
resample counts, plus hashing two 7.6 GB files). Estimate, unverified: 15 to 40 minutes.

## Files

See `FILES.sha256`.
