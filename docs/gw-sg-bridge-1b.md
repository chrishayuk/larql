# GW-SG-BRIDGE-1B — can relation control and entity identity be separated at L24?

**Status:** protocol text for GW-SG-BRIDGE-1B. This file is hash-bound by the
seal and is not edited afterwards; whether and when the protocol was sealed,
and any result, are recorded in the sealed protocol file, the experiment
registry and a separate results document. As written here, only unmodified
prompts have been executed and no bridge outcome exists.
**Drafted:** 2026-11-14 against `main` `7b5334dd`.
**Supersedes:** [GW-SG-BRIDGE-1](gw-sg-bridge-1.md), left unsealed after its
natural-only census. This is a separately versioned, prospectively narrowed
protocol, not a repair of that one.
**Scope:** Gemma 3 4B; relations capital and language; the canonical and
question templates. Nothing here generalises beyond that surface. The SG arc
did not replicate on Gemma 3 12B.
**Claim boundary:** transfer of the last-position carrier entering L24 under
retained natural state; not carrier construction, not avoided prefix work, not
efficient WALK, and not general semantic transfer.

## Why 1B exists

GW-SG-BRIDGE-1 registered three relations and three templates. Its census of
unmodified prompts, scored by the rule fixed beforehand (first emitted token
against the short answer), gave, both held-out splits pooled:

| Relation | canonical | question | alternate |
|---|---:|---:|---:|
| capital | 29/30 | 27/30 | 2/30 |
| currency | 0/30 | 1/30 | 18/30 |
| language | 28/30 | 28/30 | 28/30 |

The model mostly knows the facts but does not emit them first: canonical and
question currency prompts open with an article, and the alternate capital
prompt opens with a blank line. Every gate of protocol 1 fell below its
coverage floor, so it could not return a verdict and was not sealed.

1B does not change the scoring rule to recover those cells. It declares them
out of the population. The executed cells are the four with natural accuracy
of 27/30 or better that also leave every row a relation donor in its own
template: {capital, language} × {canonical, question}. The alternate template
is excluded entirely, because with capital out it has no relation donor. That
census is the provenance of this population decision and of nothing else.

The three-relation hypothesis of protocol 1 is not carried over. A result here
is a result about two relations.

## The question

SG (`sg-l24-1`) found that replacing the last-position residual entering L24
with the same entity's state under another relation transfers routing (0.99)
and the answer (62%). GW-STATE-1 found that a same-relation, different-subject
carrier does not retain the L24 H1 contrast when head values are supplied
directly. Neither measured answer fidelity under both donor designs with L24
attention recomputed. 1B does, on one metric:

> Can the target's natural KV preserve entity identity while a substituted
> carrier changes the selected relation, and do the two effects compose?

## Population

The registered draft protocol is
`bench/gw-sg-bridge-1/gwsgbridge1b-protocol.draft.json`,
`sha256:0e20927a6517df6e738c47f426279144c6bbed67617d3f32af32ea868d97bd8b`. The seal and the adjudication accept no other draft. It is derived
from the frozen input `bench/gw-v2/gemma3-4b-it-phase1/input.jsonl`,
`sha256:6645a45f926e356230dee71be4fc406176030eccfa4fe0c7036a23ddb26b6c19`, and fixes the executed rows, their prompts, the donor maps, the
splits, the container path, the address and the permutation.

Rows of the sealed GW-V2 cohort, restricted to the four cells
above and to the validation and test splits: 15 subjects × 2 relations × 2
templates = 60 rows per split, 120 executed. Split and subject identities are
unchanged. Train is not executed: nothing is fitted, donors never cross
splits, and its rows would gate nothing.

**Prior exposure, declared.** These rows had outcomes read by GW-V2,
GW-STATE-1 and GW-CAR-1A under other interventions and metrics, and their
natural continuations were read by the protocol 1 census. 1B fits nothing and
selects nothing on intervened outcomes.

## Intervention

One address on the V3-INTERVENE-1 seam, no new runtime. Every arm except Z
uses `Replace`; Z uses the seam's `Zero` kind at the same address:

```text
Address(layer 23, SublayerSite::Ffn, last prompt position)
```

The vector replaces the carrier as it leaves L23's FFN, which is the carrier
entering L24. It is applied once. L24 attention is recomputed from it by the
executor (query from the replaced carrier, keys and values from the target's
natural KV); L24's FFN and every later layer run ordinarily; the replacement
is held through the continuation by the executor's own KV append. Head values
are never supplied.

## Arms

For target row `t` = (subject A, relation r1, template f), with r2 the other
relation:

| ID | Arm | Vector | Role |
|---|---|---|---|
| N | natural | none | answer baseline and eligibility |
| I | identity | `t`'s own captured carrier | exactness gate G0 |
| R | relation transfer | carrier of (A, r2, f) | does the relation follow the carrier? |
| E | entity transfer | carrier of (B, r1, f), B from the frozen GW-V2 `same_relation_different_subject` map | does the entity stay with the target? |
| X | cross transfer | carrier of (B, r2, f) | do the two compose? |
| P | permuted carrier | R's donor vector under one frozen coordinate permutation | out-of-distribution diagnostic; G1 only |
| Z | zero carrier | seam `Zero` kind | descriptive only; not model state |

The relation donor is the swap capital ↔ language within subject and
template. Every donor stays within split and template, and within a template
both relations' prompts end in the same token. The entity map is per row: a
subject's rows may draw on different donor subjects. Donor and target prompts
differ in length, so the carrier moves between absolute positions; only the
final-position vector moves.

## Retained dependencies, every arm

- the target's full natural prefix and natural KV at every layer and position;
- natural L0–L23 execution at every non-final position;
- L24 attention recomputed from natural target KV, including H1;
- ordinary L24 FFN, later layers and continuation;
- for R, E, X and P, one complete natural execution of the donor prompt.

A passing arm establishes transfer under these conditions only.

## Readouts

**Primary — answer fidelity.** Four candidate answers per target row, from the
frozen annotations:

- `own` — r1(A);
- `rel` — r2(A);
- `ent` — r1(B);
- `cross` — r2(B).

**Matching rule.** The frozen rows carry a full answer and a short one; where
they differ the short answer is a strict prefix of the full one. A
continuation matches a candidate when it begins with the candidate's short
answer. On the executed rows every short answer is one token, so a label is
decided by the first emitted token. The 8-token greedy continuation is
recorded, not scored. This rule was fixed from annotations before any model
execution and is the rule protocol 1 used; it is unchanged.

Labels are per contrast: each contrast names two labels and a continuation
matching neither is `other` for that contrast.

**Collision rule (annotations only).** Two candidates collide when their short
answers are equal or one is a prefix of the other. Collisions fix each
contrast's scoring set before execution:

| Set | Rows kept | Used by |
|---|---|---|
| S-E | `own` and `ent` do not collide | C-E2 |
| S-X | all four candidates pairwise non-colliding | C-R, C-E1, C-X1, C-X2, G1 |
| S-R | `own` and `rel` do not collide | secondary `rel`(R) − `rel`(P) only |

The three secondary contrasts against the permuted carrier use S-R, S-E and
S-X respectively.

Sizes, from annotations only:

| Split | Relation | n | S-R | S-E | S-X |
|---|---|---:|---:|---:|---:|
| validation | capital | 30 | 30 | 30 | 26 |
| validation | language | 30 | 30 | 28 | 28 |
| test | capital | 30 | 30 | 30 | 27 |
| test | language | 30 | 30 | 28 | 28 |

The seal binds the per-row membership, not these counts.

**Eligibility (natural runs only).** A row is eligible for arm R, E or X when
arm N gives `own` on the target prompt and arm N on that arm's donor prompt
gives the donor row's own answer. For P and Z it is eligible when arm N gives
`own` on the target prompt. A contrast uses rows eligible for both its arms.
Eligibility is fixed before resampling and never reads an intervened outcome.

**Coverage.** A contrast returns `insufficient_coverage`, which is no verdict,
unless on that split at least 60% of its scoring-set rows are eligible, at
least 10 of the 15 subjects contribute an eligible row, and each relation has
at least 8 contributing subjects.

**Coverage under the amended donor map, from natural runs.** Recomputed for
this population from the protocol 1 census; the 1B census must reproduce it:

| Split | Contrast | Eligible / set rows | Subjects | capital / language subjects |
|---|---|---:|---:|---:|
| validation | C-R | 46 / 54 | 14 | 12 / 14 |
| validation | C-E1 | 46 / 54 | 15 | 12 / 15 |
| validation | C-E2 | 52 / 58 | 15 | 13 / 15 |
| validation | C-X1 | 46 / 54 | 15 | 12 / 15 |
| validation | C-X2 | 48 / 54 | 15 | 13 / 15 |
| test | C-R | 43 / 55 | 13 | 12 / 13 |
| test | C-E1 | 43 / 55 | 15 | 13 / 13 |
| test | C-E2 | 49 / 58 | 15 | 15 / 13 |
| test | C-X1 | 43 / 55 | 15 | 13 / 13 |
| test | C-X2 | 45 / 55 | 15 | 13 / 13 |

Every contrast clears every floor on both splits.

**Secondary, descriptive, never gating:** label rates per arm on S-X,
including `own`(P), `rel`(P) and `own`(Z); the three contrasts against the
permuted carrier; relation-stratified estimates of every contrast. The runner
also records, per arm, the L24 H1 attention distribution at the final
position, a proximal readout of the carrier after L24 attention over the
executed rows' candidate first tokens, and first-token logits at those tokens.
These are recorded for description and are not summarised by the sealed
analysis.

## Gates

The evidence is paired and in-distribution: each transfer arm is compared with
another real carrier, or with its own competing label, on the same rows.

| Contrast | Rate difference over shared eligible rows | Set | Bar on the lower bound |
|---|---|---|---|
| C-R | `rel`(R) − `rel`(E) | S-X | > 0.20 |
| C-E1 | `own`(E) − `own`(X) | S-X | > 0.20 |
| C-E2 | `own`(E) − `ent`(E) | S-E | > 0 |
| C-X1 | `rel`(X) − `rel`(E) | S-X | > 0.20 |
| C-X2 | `rel`(X) − `cross`(X) | S-X | > 0 |

The five contrasts serve three hypotheses, each conjunctive:

| Gate | Hypothesis | Passes when, on validation and on test |
|---|---|---|
| G-R | Relation transfer: changing the carrier's relation changes the answer as predicted | C-R |
| G-E | Entity preservation: the target entity is kept under another subject's carrier | C-E1 and C-E2 |
| G-X | Composition: a transferred relation and a kept entity coexist | C-X1 and C-X2 |

Two validity conditions sit outside the family:

| Check | Condition | If it fails |
|---|---|---|
| G0 exactness | arm I reproduces arm N bit for bit at every emitted token, with the injected vector on the carrier and one registered firing | the run stops before any transfer arm executes |
| G1 control | upper bound of `rel`(P) − `cross`(P) on S-X ≤ 0.10, over at least one eligible row | every gate is `invalid_control` |

What each comparator is for:

- C-R and C-X1 compare against arm E, a real carrier of the target's own
  relation, which should not produce the other relation's answer.
- C-E1 compares against arm X, a real carrier of the other relation. If the
  answer were recoverable from natural KV whatever the carrier held, `own`(X)
  would match `own`(E) and C-E1 would fail.
- C-E2 separates keeping the target's answer from leaking the donor
  subject's.
- C-X2 requires the answer under a doubly foreign carrier to follow the
  target subject, not the donor subject.
- G1 scores the permuted arm against the true `rel` and against the donor
  subject's. A derailed continuation emitting a common answer hits both at the
  base rate and cancels.

The margin δ = 0.20 is the preregistered minimum effect for C-R, C-E1 and
C-X1.

**Intervals, frozen form.**

- Estimator: ratio of sums over shared eligible rows, recomputed on every draw.
- Resampling: every subject of the split, with replacement, 10,000 draws. A
  subject with no eligible row stays in the resampled universe. One frozen
  seed gives each split three derived streams: target-subject, donor-subject
  and control. A draw in which any contrast has no eligible row is redrawn;
  the redraw count is reported.
- SE: standard deviation of the draws, ddof 1.
- Family: the five contrasts within a split. One studentized one-sided 95% max
  statistic per split; critical value the nearest-rank 95th percentile,
  floored at zero. Both splits must pass.
- A contrast with no eligible row returns `insufficient_coverage` and leaves
  the family.
- Degenerate coordinate: bootstrap SE at most 1e-15. It leaves the max
  statistic, takes its point estimate as its bound and is flagged.
- Donor dependence: the procedure is repeated resampling donor subjects (the
  subject supplying arm E's and X's carrier), and each contrast takes the less
  favourable of its two bounds. This is not a two-way cluster bound, and a
  degenerate coordinate leaving the family narrows the protection of the rest.
  Both are declared, not corrected.
- G1: an unadjusted one-sided 95% percentile upper bound from the
  target-subject universe.

With 15 subjects per split the intervals are coarse, and 1B has fewer rows per
subject than protocol 1 planned.

**Contrast verdicts.** `insufficient_coverage` if short of a floor; otherwise
`pass` if the bound clears the bar; otherwise `underpowered_fail` if the point
estimate clears the bar; otherwise `fail`.

**Precedence.** Within a gate and across the two splits the worst verdict
wins, in the order `invalid_control`, `fail`, `underpowered_fail`,
`insufficient_coverage`, `pass`. A fail outranks a missing verdict because a
conjunctive gate with a failed member cannot pass.

## Registered interpretations

Each gate returns one of five verdicts. Only `pass` and `fail` are read:

| Gate verdict | What it licenses for that gate |
|---|---|
| `pass` | the effect is shown above its bar on this surface |
| `fail` | the effect is not shown: on at least one split a member contrast's point estimate does not clear its bar |
| `underpowered_fail` | no reading; the estimate clears the bar and the bound does not |
| `insufficient_coverage` | no reading |
| `invalid_control` | no reading for any gate |

A `fail` means "not shown above δ on this surface at this power". It is not a
demonstration that the effect is absent.

When G-R and G-E are both read:

| G-R | G-E | Reading | Authorised successor |
|---|---|---|---|
| pass | pass | Consistent with the carrier holding the relation choice while natural KV keeps the entity, on this surface. | Only if G-X also passes: an operator-derived or cached relation-state construction experiment, then progressive removal of natural-state dependencies. Otherwise none. |
| pass | fail | Relation control transfers within a subject; keeping the answer under a foreign subject's carrier is not shown. | A decomposed carrier: a reusable relation component plus a subject-dependent one. |
| fail | pass | SG's transfer is not shown in larql on this surface, yet the answer survives a foreign carrier selectively. | Reconcile the instruments before any construction work. |
| fail | fail | Neither whole-carrier transfer is shown on this surface. | A decomposed carrier, without assuming the whole carrier must be recomputed. |

If either G-R or G-E has no reading, this table does not apply and no
successor is authorised by it; the result is reported as is.

Conditions on these readings:

- A passing G-E alone does not show a reusable relation representation. It may
  show robustness to replacing the carrier. The reusable-relation reading
  needs G-R and G-X as well.
- With G-R and G-E passing, G-X `fail` means composition is not shown and a
  cached relation state is not supported. G-X with no reading leaves
  composition open.
- A gate pools both relations. By-relation estimates are descriptive, so a
  pass may be carried by one direction (capital → language or the reverse);
  the report states both.
- With two relations, `rel` is the only alternative answer. Transfer is
  distinguished from a nonspecific flip to the other attribute only by G1 and
  by arm E as comparator.
- A positive result does not establish a cheap graph walk: natural KV, prefix
  processing and downstream execution all remain.
- A negative result constrains the decomposition on this surface. It does not
  refute the SG mechanism, which was measured with other templates and
  entities.

## The lock and the evidence chain

1. **Draft protocol** (`scripts/gwsgbridge1_preregister.py draft 1b`): the
   executed rows, donor maps, permutation and address. Admits the census only.
2. **Census** (`gwsgbridge1 census`): unmodified prompts only.
3. **Seal** (`gwsgbridge1_preregister.py seal`): refuses unless the draft is
   byte-for-byte its registered derivation from the frozen input, the variant
   is 1B, and the census is complete, self-consistent, was run on this draft,
   covers its rows in order and clears every coverage floor. Binds this
   document, the frozen input, the analysis parameters, the population,
   analysis, preregistration and report scripts, the numpy version, the
   per-row candidates and scoring sets, the donor maps, the container's index
   and system graph, the plan, the runner executable and the census. The
   sealed file's hash is recorded in the experiment registry before replay.
4. **Replay** (`gwsgbridge1 replay`): refuses unless the protocol is sealed to
   the running binary and the plan, the container's bound index files and this
   document are unchanged. It re-runs every natural
   prompt and refuses unless continuation, logits and carrier reproduce the
   census; runs G0 for every row before any transfer arm; checks every arm's
   firing and that the injected vector is on the carrier; writes rows under a
   partial name; and writes its manifest last.
5. **Adjudication** (`scripts/gwsgbridge1_report.py`): the only path from a
   replay output to a verdict. It refuses unless the seal still describes the
   code, parameters, input, document and scoring sets present, and the replay
   is complete, was produced under that sealed protocol by the sealed
   executable and plan, carries exactly the registered arms for the sealed
   rows in order, reproduces the census in continuation, logits and carrier,
   and shows identity replay and firing counts as registered. It re-derives
   every registered field of the sealed protocol from the frozen input and
   refuses on any difference.

What the chain does not bind: the weight segments are bound by the plan and,
functionally, by bit-exact reproduction of the census, not by a hash of their
bytes. The registered fields are pinned by the registered draft hash above.
The document path, the executable hash and the census manifest named inside
the sealed file are protected by the sealed file's externally recorded hash,
not by re-derivation. The census need not have been produced by the sealed
binary; the replay must reproduce it bit for bit or it stops before any
intervention.
A replay that stops early leaves a readable `outcomes.jsonl.partial` and no
manifest; it is not admissible, and any such attempt is reported with the
result.

No intervened outcome is produced before step 3 or read before step 5.

## Not in scope

Carrier construction or prediction; supplying head values; removing natural
KV, prefix or continuation; timing or cost claims; LQL syntax; causal-edge
records or VINDEX3 schema; GW-TS-1; currency; the alternate template; 12B.

## Pre-seal record

- 1B census on the registered draft, 2026-11-14: complete, 120 rows, every
  coverage count as tabulated above, and bit-identical to the protocol 1
  census on continuation, logits and carrier.
- Two independent pre-execution audits, 2026-11-14. They reproduced the size
  and coverage tables from scratch and found the runner sound. Their blocking
  findings are fixed above and in the code: a seal that did not verify its own
  derivation or pin its input, an interpretation table that was not total, and
  admission tests that let outcome-relevant mutations through.

Post-seal changes are amendments recorded outside this file with reason and
timing; sealed bytes are not rewritten.
