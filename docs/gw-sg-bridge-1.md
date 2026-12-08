# GW-SG-BRIDGE-1 — do the GW and SG lines describe the same carrier?

**Status:** UNSEALED — closed at its pre-execution coverage check, 2026-11-14.
Only unmodified prompts were executed (the natural-only census). No
intervention ran and no bridge outcome exists. The census put every gate below
its coverage floor under the frozen rules, so this protocol could not return a
verdict and was not sealed. It is kept as the record of that check. The
narrower successor is [GW-SG-BRIDGE-1B](gw-sg-bridge-1b.md), a separately
versioned protocol; nothing below was changed to rescue this one.
**Drafted:** 2026-11-14 against `main` `7b5334dd`.
**Model scope:** Gemma 3 4B only. The SG arc did not replicate on Gemma 3 12B
(`sg-rep-12b-stage-a-cross-scale`); nothing here generalises beyond 4B.
**Claim boundary:** transfer of the last-position carrier entering L24 under
retained natural state; not carrier construction, not avoided prefix work, not
efficient WALK.

## Why this rung

Two closed lines studied the same site with opposite donor designs and
different metrics, and were never joined.

| Line | Donor design | Metric | Result |
|---|---|---|---|
| SG (`sg-l24-1`, MLX, 8 countries × 7 relations) | same entity, different relation | L24 H1 routing fraction; donor-relation answer rate | routing 0.99, answers 62% |
| GW-STATE-1 (larql, GW-V2 cohort) | same relation, different subject | retention of the H1 contrast (target H1 − donor H1) | donor-carrier contexts 0 and 127 fail on validation and test |

They are not in conflict as stated: SG scored the answer after recomputing L24
attention from the patched residual; STATE-1 supplied head values directly and
scored whether the H1 contrast survived. Neither measured answer fidelity under
a same-relation, different-subject carrier with L24 attention recomputed. That
cell decides whether the carrier has a reusable relation part.

The carrier object is the same in both lines: the last-prompt-position residual
entering L24 (GW's `natural_l24_carrier_before`; SG's "residual entering L24").

## Population

The sealed GW-V2 factual cohort, inherited byte-for-byte:
`bench/gw-v2/gemma3-4b-it-phase1/input.jsonl`, 666 rows = 74 subjects ×
{capital, currency, language} × {canonical, alternate, question}. Splits are by
subject: train 396 rows (44 subjects), validation 135 (15), test 135 (15).

Every subject carries all three relations, so same-entity/different-relation
donors exist inside the cohort. Within a prompt family every relation's
template ends in the same token (`563` for canonical, `236787` for alternate
and question), so a within-family relation donor is free of the last-token
confound the SG synthesis warns about.

**Prior exposure, declared:** these rows have had outcomes read by GW-V2,
GW-STATE-1 and GW-CAR-1A under other interventions and metrics. This rung fits
nothing and selects nothing, so no split is used for selection. Validation and
test are adjudicated separately and both must pass. Train (396 rows) is not
executed: nothing is fitted, donors never cross splits, and its rows would gate
nothing. The executed population is the 270 validation and test rows.

**Decided 2026-11-14:** reuse this cohort with its population and split
identities unchanged. CAR-1B's 67 fresh subjects are capital-only and cannot
supply relation donors.

## Intervention

One address, on the existing V3-INTERVENE-1 seam, no new runtime. Every arm
except Z uses `Replace`; Z uses the seam's `Zero` kind at the same address:

```text
Intervention::replace(Address(layer 23, SublayerSite::Ffn, last prompt position), v)
```

`v` replaces the carrier as it leaves L23's FFN, which is the carrier entering
L24. It is applied once. L24 attention is recomputed from it by the executor
(query from the replaced carrier, keys and values from the target's natural
KV); L24 FFN and every later layer run ordinarily; the replacement is held
through the continuation by the executor's own KV append (contract I6). Head
values are never supplied.

`v` is a captured carrier from a named run at the same address, with
provenance and hash on the receipt (contract I4), except in the zero and
permuted arms.

## Arms

For target row `t` = (subject A, relation r1, family f):

| ID | Arm | Source of `v` | Role |
|---|---|---|---|
| N | natural | no intervention | answer baseline and eligibility |
| I | identity | `t`'s own captured carrier | exactness gate: bit-identical to N |
| R | relation transfer | (A, r2, f), r2 = cyclic next relation | reproduces SG's transfer in larql |
| E | entity transfer | (B, r1, f), the frozen GW-V2 `same_relation_different_subject` derangement | tests a reusable relation part |
| X | cross transfer | (B, r2, f), B from E's map, r2 from R's map | joint prediction of both readings |
| Z | zero carrier | seam `Zero` kind | descriptive only. Not model state, and the recomputed L24 query is degenerate. Not comparable to CAR-1B's zero diagnostic, which supplied head values. |
| P | permuted carrier | R's donor vector under one frozen coordinate permutation | out-of-distribution reference, norm-matched; validity check G1 only |

All donors stay within split and prompt family. The relation cycle is
capital → currency → language → capital. The permutation seed is frozen at
seal.

The entity map is per row, not per subject: a subject's nine rows draw on five
to nine distinct donor subjects. Donor and target prompts differ in length
(by −3 to +2 tokens for relation donors, −6 to +6 for entity donors), so the
carrier moves between absolute positions; only the final-position vector
moves.

## Retained dependencies, every arm

Each arm retains, and is charged for:

- the target's full natural prefix and natural KV at every layer and position;
- natural L0–L23 execution at every non-final position;
- L24 attention recomputed from natural target KV, including H1;
- ordinary L24 FFN and all later layers, and ordinary continuation;
- for R, E, X and P: one complete natural execution of the donor prompt.

A passing arm therefore establishes transfer under these conditions only.

## Readouts

**Primary — answer fidelity.** Greedy continuation of 8 tokens (the longest
frozen target continuation is 7). For target row `t` four candidate answers are
defined from the frozen `target_continuation_token_ids` alone:

- `own` — r1(A), the target row's own answer;
- `rel` — r2(A), the same subject's answer under the donor relation;
- `ent` — r1(B), the donor subject's answer under the target relation;
- `cross` — r2(B).

A continuation matches a candidate when the candidate's token sequence is an
exact prefix of the continuation. Labels are defined per contrast: each
contrast names two labels, and a continuation matching neither is `other` for
that contrast.

**Matching rule, frozen before any model execution.** The frozen rows carry a
full answer (`target_continuation_token_ids`) and a short one
(`target_token_ids`). They differ on 360 of 666 rows, and on every one of them
the short answer is a strict prefix of the full answer ("Australian" for
"Australian dollar"). Both are accepted: a continuation matches a candidate
when it begins with the candidate's short answer, which every continuation
beginning with the full answer also does. The rule was fixed from the
annotations alone and is not revisited after the census or after any outcome.

**Collision rule (annotations only).** Two candidates *collide* when their
short answers are equal or one is a prefix of the other. This is the
conservative choice: any pair that collides on full answers also collides
here. Collisions are
computed from the frozen input rows and the frozen donor maps before any model
execution, and fix each gate's scoring set:

| Scoring set | Rows kept | Used by |
|---|---|---|
| S-R | `own` and `rel` do not collide | secondary `rel`(R) − `rel`(P) only |
| S-E | `own` and `ent` do not collide | C-E2 |
| S-X | all four candidates pairwise non-colliding | C-R, C-E1, C-X1, C-X2, G1 |

On a scoring set the two labels of each contrast scored there are mutually
exclusive, so classification never depends on match order. Other label pairs
may still collide on S-R and S-E, which is why labels are per contrast. Sizes,
from annotations only (rows; every cell has at least 13 of 15 subjects):

| Split | Relation | n | S-R | S-E | S-X |
|---|---|---:|---:|---:|---:|
| validation | capital | 45 | 45 | 45 | 45 |
| validation | currency | 45 | 42 | 44 | 32 |
| validation | language | 45 | 45 | 40 | 40 |
| test | capital | 45 | 45 | 45 | 43 |
| test | currency | 45 | 39 | 44 | 29 |
| test | language | 45 | 45 | 42 | 42 |

The seal binds the per-row membership list, not these counts.

**Eligibility (natural runs only).** A target row is eligible for arm R, E or
X when arm N yields `own` on the target prompt and arm N on that arm's donor
prompt yields the donor row's own answer. For P and Z it is eligible when arm N
yields `own` on the target prompt; a scrambled or zero vector has no donor
answer. A paired contrast uses rows eligible for both of its arms. Eligibility
is fixed once, before any resampling, and never reads an intervened outcome.

**Coverage.** A gate returns `insufficient_coverage`, which is no verdict and
not a fail, unless on each of validation and test:

- at least 60% of its scoring-set rows are eligible;
- at least 10 of the 15 subjects contribute an eligible row; and
- within each relation at least 8 subjects contribute an eligible row.

Exclusions and coverage are reported by split and relation for every gate,
and natural-answer eligibility is reported separately for capital, currency
and language. If the census shows a relation short of its floor, the frozen
rules apply as written: the affected gate returns `insufficient_coverage`. The
matching rule, the scoring sets and the floors are not adjusted in response.

**Secondary, descriptive, never gating:**

- SG routing: the L24 H1 attention distribution at the final position, per
  arm (recorded; an entity-mass summary is not part of the sealed analysis);
- GW-style proximal readout of the carrier after L24 attention, over the 64
  first tokens of the executed rows' candidate answers, per arm;
- first-token logits at those 64 tokens, per arm;
- absolute label rates per arm on S-X, including `own`(P), `rel`(P), `own`(Z),
  against the benchmarks `rel`(R) 0.40, `own`(E) 0.70, `rel`(X) 0.40. SG's
  point estimate for the first was 0.62 on its own corpus;
- the three contrasts against the permuted control, `rel`(R) − `rel`(P),
  `own`(E) − `own`(P), `rel`(X) − `rel`(P);
- the 8-token continuation itself. Under the frozen rule every executed
  candidate is a single token, so a label is decided by the first emitted
  token alone; the rest of the continuation is recorded, not scored.

These keep the historical metrics visible. They are not treated as equivalent
to answer fidelity or to each other.

## Gates

The primary evidence is paired and in-distribution: each transfer arm is
compared with another real carrier, or with its own competing label, on the
same rows. The five contrasts and δ = 0.20 were approved on 2026-11-14.

The contrasts are not five findings. They serve three hypotheses, each with a
conjunctive pass condition:

1. **Relation transfer (G-R):** changing the relation context changes the
   answer as predicted. Passes on C-R.
2. **Entity preservation (G-E):** the target entity is retained under another
   subject's carrier. Passes on C-E1 and C-E2 together.
3. **Composition (G-X):** a transferred relation and a retained entity coexist.
   Passes on C-X1 and C-X2 together.

| Contrast | Definition (rate difference over shared eligible rows) | Set | Bar on the lower bound |
|---|---|---|---|
| C-R | `rel`(R) − `rel`(E) | S-X | > δ |
| C-E1 | `own`(E) − `own`(X) | S-X | > δ |
| C-E2 | `own`(E) − `ent`(E) | S-E | > 0 |
| C-X1 | `rel`(X) − `rel`(E) | S-X | > δ |
| C-X2 | `rel`(X) − `cross`(X) | S-X | > 0 |

| Gate | Passes when, on validation and on test |
|---|---|
| G0 exactness | arm I reproduces arm N logits bit for bit on every row and continuation step; otherwise the run is invalid |
| G1 control | upper bound of `rel`(P) − `cross`(P) on S-X ≤ 0.10, over at least one eligible row; otherwise the control is invalid and no gate is adjudicated |
| G-R relation transfer | C-R |
| G-E entity transfer | C-E1 and C-E2 |
| G-X composition | C-X1 and C-X2 |

What each comparator is for:

- C-R and C-X1 compare against arm E, a real carrier of the target's own
  relation, which should not produce the donor relation's answer.
- C-E1 compares against arm X, a real carrier of a different relation. If the
  answer were recoverable from natural KV whatever the carrier held, `own`(X)
  would be as high as `own`(E) and C-E1 would fail. Preservation under E then
  shows the carrier's relation content matters, not that the carrier is inert.
- C-E2 separates preservation of the target's answer from leakage of the donor
  subject's answer.
- C-X2 tests composition: under a carrier from another subject and another
  relation, the answer must follow the target subject, not the donor subject.
- G1 scores the permuted arm against the true `rel` and against the donor
  subject's (`cross`). A derailed continuation that emits a common answer such
  as "English" hits both at the base rate and cancels; only subject-specific
  relation answers surviving the scramble void the control.

The permuted control is diagnostic. A coordinate permutation is out of
distribution, so its label rates are expected near zero by construction and a
contrast against it reduces to an absolute rate. It detects nonspecific
disruption through G1 and its contrasts are reported as secondary; it does not
determine a gate.

**Margin.** δ = 0.20, approved as the preregistered minimum effect for C-R,
C-E1 and C-X1, under the interval rules below. A bar of zero would pass on an
effect too small to support any successor.

**Intervals, frozen form.**

- Estimator: ratio of sums over shared eligible rows, recomputed on every draw.
- Resampling: every subject of the split, with replacement, 10,000 draws. A
  subject with no eligible row stays in the resampled universe. One seed,
  frozen at seal, gives each split three derived streams: target-subject,
  donor-subject and control. A draw in which any contrast has no eligible row
  is redrawn; the redraw count is reported.
- A contrast with no eligible row at all returns `insufficient_coverage` and
  leaves the family; the others are still adjudicated.
- SE: standard deviation of the draws, ddof 1.
- Family: the five contrasts within a split, as in GW-CAR-1B. One studentized
  one-sided 95% max statistic per split; critical value the nearest-rank 95th
  percentile, floored at zero. Both splits must pass.
- Degenerate coordinate: bootstrap SE at most 1e-15. It is left out of the max
  statistic, takes its point estimate as its bound, and is flagged
  `degenerate` in the adjudication. GW-CAR-1B used `min(point, 0)`, which
  would make an exact all-or-none transfer unpassable; this rule differs
  deliberately.
- Donor dependence: for C-R, C-E1, C-E2, C-X1 and C-X2 the same procedure is
  repeated resampling donor subjects (the subject supplying arm E's or X's
  carrier). Each contrast takes the less favourable of its two bounds. This is
  not a two-way cluster bound, and a degenerate coordinate leaving the family
  narrows the protection of the rest; both are declared, not corrected.
- G1 sits outside the family: an unadjusted one-sided 95% percentile upper
  bound from the target-subject bootstrap.

With 15 subjects per split the intervals are coarse. A contrast whose point
estimate clears its bar but whose bound does not is `underpowered_fail`; one
whose point estimate does not clear its bar is `fail`. Both are fails for
successor purposes, but the first is not evidence that the effect is absent.

**Verdict precedence.** Within a gate and across the two splits the worst
verdict wins, in this order: `invalid_control`, `fail`, `underpowered_fail`,
`insufficient_coverage`, `pass`. A fail outranks a missing verdict because a
conjunctive gate with a failed member cannot pass.

Relation-stratified estimates are reported for every contrast and gate nothing.

## Registered interpretations

| G-R | G-E | Reading | Authorised successor |
|---|---|---|---|
| pass | pass | The carrier's answer-relevant content is relational and reusable across subjects under natural KV, on the answer metric. STATE-1's H1-contrast result is not re-tested here. | Cached relation-state representation; then progressive removal of natural-state dependencies. |
| pass | fail | Relation control transfers within a subject but the carrier is not reusable across subjects. | Decomposed carrier: reusable relation component plus subject-dependent component. Then dependency removal on the R path. |
| fail | pass | SG's transfer is not shown in larql on this cohort at this power, yet a foreign-subject carrier preserves the answer. | Reconcile instruments before any construction work. |
| fail | fail | Neither whole-carrier transfer holds on this cohort. | Decomposed carrier, without assuming the whole carrier must be recomputed; reconcile with SG first. |

G-X refines the first row only: pass/pass with G-X failing means the two
transfers do not compose and a cached relation state is not yet supported.

`insufficient_coverage` or an invalid G1 on any gate yields no reading for
that gate. Either outcome of a valid run constrains the successor; a negative
result is a result.

A passing G-E is read conditionally. Keeping the target's answer under a
foreign carrier may show robustness to replacing the carrier, not a reusable
relation representation; C-E1 guards against the inert-carrier case, and the
reusable-relation reading additionally needs G-R and G-X.

A failed G-E does not show that carrier construction is impossible. It shows
that a complete carrier cannot be reused between subjects under these
conditions.

## Not in scope

- constructing, predicting or compressing a carrier;
- supplying or predicting H1 or any head value;
- removing natural KV, prefix or continuation;
- timing or cost claims;
- new LQL syntax, causal-edge records, VINDEX3 schema;
- GW-TS-1, which stays frozen and off this path;
- 12B.

## Integrity

- Bind at seal: this document's hash, the GW-V2 input and population manifest
  hashes, the model container and plan identity, the executable hash, the donor
  maps, the permutation, the bars.
- Captured donor carriers are checked against the sealed GW-V2
  `natural_l24_carrier_before` tensors where those artifacts are still held.
- Exactly one intervention firing per intervened arm per row; any other count
  invalidates the run.
- Only a `complete` run with its manifest hash admits evidence.
- Post-seal changes are amendments with reason and timing; the sealed bytes are
  not rewritten.

## G0 pre-seal validation

The identity replay is exercised on the miniature golden plan by
`ip4_a_runs_own_captured_carrier_replaces_to_the_plain_run_bit_for_bit`
(`larql-vindex`, `opplan/exec/tests/intervene.rs`): a run's own carrier,
captured at layer 0's FFN and replaced at the same address, reproduces every
logit and every later carrier bit for bit on the reference and production CPU
backends. It passed on 2026-11-14. It does not cover the real 4B container or
the Metal backend; G0 itself covers those in-run. If G0 fails there, the
machinery is fixed and the run repeated. The gate is not relaxed.

## Census result (2026-11-14, natural runs only)

The census ran the 270 executed prompts unmodified (manifest `complete`, rows
`sha256:d38a2734…`, plan `sha256:f8f24893…`). Natural accuracy under the frozen
rule, first emitted token against the short answer, both splits pooled:

| Relation | canonical | question | alternate |
|---|---:|---:|---:|
| capital | 29/30 | 27/30 | 2/30 |
| currency | 0/30 | 1/30 | 18/30 |
| language | 28/30 | 28/30 | 28/30 |

The model knows most of these facts; it does not emit them first. Canonical
and question currency prompts open with an article ("the Australian dollar"),
and the alternate capital prompt opens with a blank line. Because relation
donors cycle capital → currency → language, low currency coverage also removes
capital targets, whose donor it is.

Under the frozen floors every contrast is short on both splits (eligible rows
24% to 53% of the scoring set against a 60% floor; capital and currency below
8 subjects in most contrasts). Sealed as written, every gate would return
`insufficient_coverage`. Per the frozen rules that is the result: the matching
rule, scoring sets and floors are not adjusted to rescue it. Any change to the
executed population is an explicit amendment, decided before the seal and
recorded here with its reason.

## The lock

The runner (`crates/larql-demos/examples/inference/gwsgbridge1.rs`) has two
stages. `census` executes unmodified prompts only and is admitted on a draft
protocol. `replay` arms interventions and refuses unless the protocol's status
is `sealed` and its bound executable hash is the running binary's. Replay also
re-runs every natural prompt and refuses unless it reproduces the bound census
bit for bit, then enforces G0 and one firing per intervened arm in-run.

## Disposition

Not sealed and not to be sealed. The seal bindings and evidence-admission
script that the second review asked for were built for the successor and are
described in [GW-SG-BRIDGE-1B](gw-sg-bridge-1b.md). The draft protocol the
census ran on is kept unchanged at
`bench/gw-sg-bridge-1/gwsgbridge1-protocol.draft.json`.

Two independent reviews on 2026-11-14 covered the design and then the runner,
scoring and gates; their findings are incorporated above and in the successor.

Registered in chuk-experiments as `gw-sg-bridge-1`, a draft with no outcomes.
