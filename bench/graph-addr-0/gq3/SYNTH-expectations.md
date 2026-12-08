# GQ3 synthetic planted tests — expectations for rules r4

**Written 2026-11-22 before the r4 analysis code was changed and before any r4 synthetic run.** This file
replaces the r3 expectations (whose results are kept in `synth_report_r3.json`). Nothing here may be
changed to obtain a pass: if a required expectation fails, work stops and the failure is reported.

## Common set-up

Each case is a synthetic capture directory in the `graphaddr_capture` layout for the real `gq3_bank.json`
(same cells, tokens and positions), hidden 96, 4 layers. Rows at positions that are not analysed are
noise. Noise is Gaussian, sd 0.15 per dimension, independent in the two row files. Every planted vector is
a random unit vector times the stated amplitude. **Layer 0 is the token layer**: the row at a position is a
vector fixed by the token id there (every case except A). Layers 1 to 3 carry the planted structure.
Seeds are fixed in `synth_capture.py`.

Checks are read on the FFN-input rows with the fast resample counts (200 shuffles, 400 bootstrap, 2,000
sampled permutations; the 120 relation arrangements of the primary test are always enumerated).

Terms, fixed here:

- **Pair effect**: the analysis's own flag, both permutation p-values below 0.01. "Primary" is the
  frame-novel test (five relations), "secondary" the all-held-out test (nine relations).
- **At chance**: not above the upper end of the shuffled-label band by more than 0.03.
- **Relation**: 9 candidates, final position, held-out entities × held-out sentences, at the selected
  relation layer.
- **Entity (subject)** and **entity (final)**: all-admission references, held-out entities × held-out
  sentences, at the layer selected for that position (never layer 0).
- **DT**: the same entity number at layer 0.
- **Interpretation**: the per-relation field of the object-sharing diagnostic.

Two cases use a copy of the bank with changed annotation fields, written by the runner into its work
directory; tokens and positions are unchanged:

- **Bank F**: for each relation, every second build sentence and every second held-out sentence (in sorted
  sentence order) gets a relation-specific final token and prefix; every other sentence gets a final token
  and prefix unique to that sentence.
- **Bank G**: objects are reassigned. For each relation, with the 16 build entities in draw order rotated
  by the relation's index, entities 1–4 share one object, entities 5–8 share another, and entities 9–16
  each have a unique object (12 pairs of build entities share an object in every relation). Held-out
  entities have unique objects.

## Required cases

| Case | Planted in layers 1–3 | Required |
|---|---|---|
| **A** nothing | noise only, in every layer including 0 | relation at chance; entity (subject) at chance; entity (final) at chance; no pair effect, primary and secondary; no relation `object-like` |
| **B** additive | entity vector (amplitude 1) at subject and final positions of every prompt; relation vector (1) at the final position, and at the subject position only where the prefix occurs with one relation only; an admission-sentence vector (0.5) on admission prompts | relation ≥ 0.90; selected entity layers are ≥ 1 at both positions; entity (subject) ≥ 0.90 with all admission prompts and with carriers only; entity (final) ≥ 0.90; DT (subject) ≥ 0.90; admission-reference baseline (subject, all) ≥ 0.90; no pair effect, primary and secondary; no relation `object-like`; the pair-decoder comparison is flagged uninformative |
| **C+** frame, entity × question | B plus a frame vector per frame id (1), a sentence vector (0.5), and `+z_e` on questions, `−z_e` on statements (1), under the real sentence mix | no pair effect in the primary test; no relation `object-like` in the primary test |
| **C−** | as C+ with the sign of `z_e` reversed | the same |
| **C2+** frame, entity × frame | B plus one vector per (entity, frame id) (1) | no pair effect in the primary test; no relation `object-like` in the primary test |
| **C2−** | as C2+, with the vector negated on held-out sentences | the same |
| **D** object, real annotations | B plus, at the final position, the mean of one vector per annotated object (1) | pair effect in the primary test; time zone is `object-like` in the primary test; every primary-test relation with fewer than 10 sharing pairs is `unavailable` |
| **E** pair | B plus, at the final position, one vector per (entity, relation) pair (1) | pair effect in the primary test; no relation `object-like`, primary or secondary; time zone is `unresolved (object vs pair cannot be separated)` in the primary test; the pair-decoder comparison is flagged uninformative |
| **E-low** pair, weak main effects | as E with the entity and relation vectors at amplitude 0.3 | pair effect in the primary test; composite (same candidates as DP) below 0.95, so the comparison is flagged informative; DP minus that composite ≥ 0.10 |
| **G** shared against unique objects (bank G) | B plus, at the final position, one vector per (relation, object) (1) | pair effect in the primary test; every primary-test relation is available and its shared-object pairs are `object-like`; in every primary-test relation the unique-object pairs are `unresolved (object vs pair cannot be separated)`; the mean build-to-held-out cosine of unique-object pairs is ≥ 0.15, so a stable interaction is present and still not attributed |
| **F** text only (bank F) | final-position row = vector of the (bank F) final token; subject row = vector of the (bank F) prefix; no entity or relation vector | final-token bar ≥ 0.35 and prefix bar ≥ 0.35, so the bars are well above chance (0.11); relation at the final position ≤ final bar + 0.10; relation at the subject position (non-initial) ≤ prefix bar + 0.10; entity (subject) at chance; DT (subject) ≥ 0.90; no pair effect, primary and secondary |

In every case, required: **the word "address" does not occur anywhere in the report or its text summary.**

The tolerance of 0.10 in case F is three sentences out of the 32 held-out ones (25 non-initial). On a
sentence with an unseen feature the lookup table falls back to one majority relation and the decoder to
whichever reference its noise favours; each is right by luck on about one sentence in nine, and the two
can differ by a sentence or two in either direction.

## Reported for information, no pass or fail

- The **secondary** (all-held-out) interaction test in C+, C−, C2+ and C2−. Prediction: C+ and C− stay
  null (the statement/question balance cancels them); C2+ may show a positive statistic and C2− a negative
  one, because three held-out sentences share a frame with a build sentence. That is the reason the
  primary test uses frame-novel sentences.
- The secondary test's interpretations in D. Prediction: form of government and time zone `object-like`.
- DP minus the supplementary additive composite DA, in every case.
- The admission-reference baseline and the three entity numbers in every case.

A failure caused by a bug in the code is fixed, noted, and the whole suite is re-run with both results
kept. A failure of the method as specified is not fixed here.

---

# Round 2 additions (r5) — written 2026-11-22 before any round-2 code change or run

The second independent review asked for the gaps below to be measured. **Nothing above is changed.** The
required single-run cases A to F keep their expectations; they are re-run once at the end. If any required
gate below fails, work stops and the failure is reported. No threshold, criterion, the 0.01 rule or the
method is changed to obtain a pass.

Two wording changes of the analysis affect how existing checks are read, not what they require: when no
pair effect is noted the per-relation interpretation is "not applicable: no pair effect noted" (so "no
relation `object-like`" still holds); readings of the secondary test and of the residual rows carry the
prefix "secondary, not a finding".

One generator correction is made before the final run (reviewer's finding): in case F, a prompt that ends
with its subject gets the prefix vector at that row, not a final-token vector, because that row is a
subject row. Case F's expectations are unchanged.

## R1. False-positive rate of the primary decision rule (required gate)

- **Decision rule under test:** the primary (frame-novel) interaction test flags a pair effect, that is
  both permutation p-values below 0.01.
- **Fast path:** only the primary test is computed, by the analysis's own `interaction_test`, on the
  final-position rows of one planted layer, generated by the same planting function as the full
  generator. 2,000 sampled entity permutations; the 120 relation arrangements enumerated. Layer selection
  is skipped: in these cases layers 1 to 3 are statistically identical.
- **Cases, 200 seeds each** (seed changes every planted vector and the noise): **A** nothing; **B**
  additive; **C+**; **C−**; and a new case **S**: B plus an entity-by-structure vector, `+y_e` when the
  subject is early in the sentence and `−y_e` when it is late (amplitude 1), at subject and final
  positions. Subject position is a structure that a relation's build and held-out sentences share, and it
  is not balanced by the statement/question averaging.
- **Required: in each case at most 6 of 200 runs flag a pair effect (rate ≤ 0.03).**
- **Reasoning.** Under exchangeability the relation null alone can be below 0.01 only when the observed
  pairing is the strict maximum of 120 arrangements, probability 1/120 = 0.0083, so the nominal rate is at
  most 0.0083. With a true rate of 0.01 the chance of 7 or more flags in 200 is about 0.004; a failure
  therefore means the rate is above nominal. The gate is not sharp the other way: a true rate of 0.05
  would still pass about one time in eight. Rates are reported with exact (Clopper–Pearson) 95% intervals.

## R2. Power (reported, no pass criterion)

- A genuine pair component (case E form) and, separately, an object component (case D form, real
  annotations), added to case B at amplitudes **0.05, 0.1, 0.15, 0.2, 0.3, 0.5 and 1.0** relative to the
  unit entity and relation vectors; 100 seeds each; same fast path.
- Reported: the share of runs that flag a pair effect at each amplitude, and the smallest amplitude with a
  share of at least 0.80. Noise is 0.15 per dimension in 96 dimensions, so the figure describes the test's
  design. It is not a calibrated bound for the real capture, whose noise is unknown.

## R3. Only one null passes (required, single run)

- **Case N1:** B plus, at the final position, `s_r · w_e` (amplitude 1), where `w_e` is one vector per
  entity and `s_r` is +1 or −1, alternating over the nine relations in alphabetical order. After the main
  effects are removed this leaves a component that distinguishes entities but, within an entity, is the
  same up to sign for every relation.
- **Required:** entity-permutation p below 0.01; relation-permutation p at or above 0.01; **no pair
  effect**; interpretation "not applicable: no pair effect noted" for every relation.

## R4. Parts of the report that had no expectation (required, single run)

| Item | Case | Required |
|---|---|---|
| Residual rows | A, E | pair-effect flag of the primary test on the residual rows is false in A and true in E; every reading under the residual rows starts "secondary, not a finding" |
| Secondary test wording | E | the secondary test's reading starts "secondary, not a finding" |
| No-effect interpretation | A | every per-relation interpretation of the primary test is "not applicable: no pair effect noted" |
| Sentence-initial class | B | exactly three relations have a reference (calling code, capital, internet domain); entity accuracy in that class, held-out entities × held-out sentences, all admission prompts, is ≥ 0.90 at layer 1 |
| Causal-order diagnostic | B | non-initial class: at least one held-out sentence has a neutral prefix, and the decoder's mean relation accuracy on those sentences is ≤ 0.35 (no relation vector is planted at a subject row with a neutral prefix) |
| Half-split relation control | A, B | B: relation accuracy (9 candidates) ≥ 0.90 on the other half and on held-out entities, for both halves; A: ≤ 0.30 in all four cells |
| Tagged ablation | B | at least one tagged sentence is removed; relation accuracy for held-out entities stays ≥ 0.90 |
| Bootstrap | unit test | 400 independent 8 × 32 correctness matrices with true accuracy 0.7: the 95% interval over sentences covers 0.7 in at least 88% of them. Coverage of the interval over entities is reported without a criterion |
| Answer split | **EA** | case E with the pair vector planted only for build entities at even draw index (0, 2, …), and an answers file marking those entities' evaluated prompts "match" and all others "no match": answered pairs + unanswered pairs = all pairs; mean build-to-held-out cosine ≥ 0.30 for answered pairs and ≤ 0.15 for unanswered pairs; the per-outcome table has a count for each of match, no match and unresolved that sums to the scored prompts |
| Admission baseline below ceiling | **B-adm** | B with the entity vector at amplitude 0.3 on admission prompts and the admission-sentence vector at amplitude 3: admission-reference baseline (subject, all admission prompts, held-out entities) is above 1/24 and below 0.90, and the difference of the evaluated-context accuracy from it is reported (not null) |
| Reader | unit test | a synthetic manifest is refused without `--synthetic`; an index with an extra id, a missing id or a repeated id is refused; the report holds the bank, script and manifest hashes; two runs of one case give byte-identical main reports |

Case S is also run once in the single-run suite, for information only (its gate is R1).

## Answer rule probes (required, unit tests; invented continuations)

| Relation, country | Continuation | Required |
|---|---|---|
| time zone, Ivory Coast | " UTC plus one hour" | unresolved |
| time zone, Ivory Coast | " UTC (+1)" | no match |
| time zone, Ivory Coast | " UTC+" | unresolved |
| time zone, Ivory Coast | " UTC" and " GMT." | match |
| currency, Benin | " Swiss franc" | no match (r5); **unresolved under the r7 rule**: an ambiguous form of the pair is present |
| currency, Saudi Arabia | " Qatari riyal" | no match (r5); **unresolved under the r7 rule** |
| currency, Saudi Arabia | " riyal" | unresolved |
| currency, Saudi Arabia | " Saudi riyal" | match |
| calling code, Benin | " 229 million people" | no match (r5); **unresolved under the r7 rule**: the digits are present as a number |
| calling code, Benin | " +229", " 00229.", " 229" | match |


## r7 additions (2026-11-22, third-review corrections)

The checks below were coded in `run_synth.py` and the unit tests before the r7 run. This prose was written
while that run was in progress, after its single-run part had finished; it restates the coded checks.

Changes to the checks, none of which alters a threshold:

- **Prefix-aware comparison.** Secondary and residual interpretations now begin "secondary, not a
  finding: ". "No relation `object-like`" is therefore tested as "no interpretation ends with
  `object-like`", which is the same condition as before on the unprefixed primary strings and keeps it
  meaningful on the prefixed ones.
- **Synthetic manifests are complete.** They carry the schema, the bank hash (of the bank file the case
  reads), the tokenizer hash and the index hash, so the reader's identity checks run in every case.

Required in **every** case (single run):

| Item | Expectation |
|---|---|
| Power caveat | all four interaction results (primary and exploratory, FFN-input and residual rows) carry the synthetic-power caveat |
| Absence caveat | a result carries it exactly when it notes no pair effect |
| Relation-null limit | the primary result states "120 arrangements" and "1/120" |
| Secondary caveat | on the exploratory result and both residual results; not on the primary |
| Prefixes | every interpretation of the exploratory and residual results starts "secondary, not a finding"; no primary one does |
| Text report | every caveat of the primary result is printed in the text report |

Required in case **EA**: no pair is undetermined (the synthetic answers hold no unresolved prompt); the
answer outcomes are reported for nine relations and overall, each with an unresolved rate.

Required unit tests (`test_gq3_analysis.py`, `test_score_answers.py`): reader corruption cases all refused
and a well-formed capture accepted; layer-selection scores exactly unchanged when every held-out entity's
rows are replaced by noise; adversarial answer bank never match; clean answers match.

The many-seed gates R1 and R2 are unchanged and are re-run under the new analysis hash.
