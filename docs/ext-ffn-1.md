# EXT-FFN-1 — does a thresholded external gate beat a rank-one FFN edit on recall versus leakage?

**Status: DRAFT r11, 2026-11-21. Not frozen. The experiment itself is not built or run, and no fact has been installed in LARQL.** Four bounded qualification checks (Q1–Q4) were run under the owner's GO; see §12c and §12d.
Untracked working draft for owner review. Freezing, implementation and every run stage each need their own
explicit GO (§11).

**This is not a training-free method.** The write vector is gradient-optimised (§6.3). Only the base weights are
left untrained.

## Revision log

- **r11 (2026-11-21):** owner decision after the D22 stop. D22 stays stopped. It produced no admissible
  result and is **not a negative result about multi-context editing**: the convergence criterion was too
  demanding, which is a design fault. Requirements for any redesign are recorded as D25. Priority moves to
  GRAPH-ADDR-0. Q3 remains the only evidence about installation.

- **r10 (2026-11-21):** owner decisions D22–D24 applied, before any arm comparison exists.
  - D22: a bounded, L-only screen of layer and objective is authorised (§12e). The main study stays
    unfrozen.
  - D23: one separately optimised write `v_m` per fixed log-odds level `m`; the contribution is `v_m · x`
    (§2, §6.3).
  - D24: recall and leakage use the same frozen answer-level rule, with an explicit unresolved category
    (§8). First-token results are diagnostics.
  - The provider is described as numerically qualified for zero-write execution only (§12d).

- **r9 (2026-11-21):** owner decisions D20 and D21 applied, before any arm comparison exists.
  - D20: the primary leakage endpoint is a **changed answer**, judged on the answer's meaning (§8). Top-1
    token flips, logit changes and KL stay as diagnostics. Formatting near-ties stay in the low-margin
    stratum as stress cases, tagged, and cannot add to the leakage count unless the answer changes.
  - D21: the hold on Q3 and Q4 is lifted for bounded qualification. Both were run (§12d). Neither is a
    development result, and optimiser convergence is not installation success.
  - The three questions this work separates are named in §1: installation and isolation are this protocol's;
    address belongs to GRAPH-ADDR-0, which stays a separate programme.

- **r8 (2026-11-21):** owner decisions D17–D19 applied.
  - D17: margins are per budget, from development, frozen before confirmation.
  - D18: the 0.20 retained-gain floor applies at every budget. A budget that fails is reported and stays in
    the denominator. If fewer than two budgets qualify, the two-of-three verdict is unavailable.
  - D19: Q1 and Q2 run (§12c). Q3 and Q4 are on hold pending review.

- **r7 (2026-11-21):** owner decisions D13–D16 applied, before any experimental outcome exists.
  - D14: 64 confirmatory facts × 16 `P_new` prompts is the provisional planning design. The simulation with
    the real, gain-dependent margin says it is enough only when the retained gain is about 0.5 or more (§12a).
  - D15: `δq = min(0.01, 0.20 × (Q_L − Q_null))`; the null floor is defined in §9.4.
  - D16: development must show at least 20 points of recall gain over the empty arm; the gain is reported
    either way.
  - D13: the joint sign-flip is a calibration diagnostic only. Boundary simulations of the complete verdict
    are in §12a.
  - New §12b: the smallest qualification experiments that would close the model-dependent blockers. A plan
    for review; none is authorised.

- **r6 (2026-11-21):** owner decisions D9–D11 applied, before any experimental outcome exists.
  - D9: `δr = min(0.05, 0.10 × (R_L − R_∅))` from development; `δq = 0.01` absolute, provisional (§9.4).
  - Replicate noise is **not** a floor for either margin. It is a stability diagnostic (§9.2, D11).
  - D10: two of three budgets, as a descriptive consistency verdict. Its null rate under correlated budgets
    was simulated (§12a) and a data-based calibration is proposed (D13).
  - D11: a second write seed for arm L in development, to measure variability only.
  - The simulation now covers intermediate arm and budget correlations (§12a). At every tested correlation,
    32 facts with 8 paraphrases are too few for the 0.05 margin. The planning size is raised (D4, D14).

- **r5 (2026-11-21):** owner decisions on the r4 proposals applied, before any experimental outcome exists.
  - §9.4 rewritten. An interval that includes zero is no longer read as "no harm". The other endpoint must be
    shown non-inferior within a margin declared at freeze.
  - Labels now separate dominance, improvement on one endpoint with the other unresolved, trade-off,
    equivalence and no difference detected, for each arm.
  - 32 confirmatory facts with at least 8 `P_new` and 50 lowest-margin prompts per fact, provisional on
    development variance (§5.1).
  - The margin is **not set**. Candidate justifications and their power are in §12a; D9 is open.
  - The primary endpoint in §9.3 is unchanged: the same two paired differences with the same intervals.

- **r4 (2026-11-21):**
  - N8 keeps the full denominator: matched, unmatched and refused cells are all counted and reported (§7).
  - Model-free pre-freeze checks run; results and what they could not cover are in §12.
  - Three changes to §9.4 and §5 are **proposed, not applied** (§12a). They were raised by the null simulation
    before any experimental outcome exists. The endpoint in §9.3 is unchanged.

- **r3 (2026-11-21):** remaining owner decisions applied.
  - D1: shifted threshold T is primary, hard gate TH secondary.
  - D3: the legacy overlay is added as descriptive arm O (§2); it enters no comparison.
  - D6: the draft stays untracked until the protocol is approved for freezing.
  - D7: keys are in post-activation `a`-space. Other activation sites belong to other experiments.
  - D8: shared write is primary; per-arm optimisation is a mandatory sensitivity analysis (§6.3).
  - New gate N8: the contribution at the insertion position is checked for equality across arms, and a failed
    match is recorded, not assumed away (§7).

- **r2 (2026-11-21):** owner decisions applied.
  - D2: the write vector is gradient-optimised under one frozen objective and budget (§6.3). N7 is now
    mandatory and covers the gated contribution as well as the base model.
  - D5: stage X is accepted as exploratory only, and §10 states what it may not influence.
  - D4: 16/32/8 remain placeholders until §12 items 1, 2 and 4 are done; they may change before freeze.
  - Kept as drafted, by owner instruction: both linear baselines (L and W), the separation audit, the
    installation-strength ladder.
  - New open item D8: whether the per-arm optimisation in §6.3 is a sensitivity analysis or the primary.

- **r1 (2026-11-21):** first draft. Written from the owner's eight constraints. Every number marked
  *provisional* is a placeholder that must pass the pre-freeze checks in §12 before it can be frozen.

## Standing restrictions this protocol does not lift

- **Semantic-to-Weight** stays parked until the agent video. This protocol defines no `INSERT`/`UPDATE`
  semantics and touches no LQL statement.
- **GW-SYNTH** restrictions stand (no higher rank, no multi-edit, no re-optimising against H). No GW-SYNTH
  model, graph or reserved fact is used here.
- **SG-EDIT-1** (`docs/sg-edit-1.md`, another session's draft) is not edited and not pre-empted. §5.4 keeps its
  held-out subjects out of every readout here.
- **COMPOSE-CORRECTION-1**'s registered bank is not read (§5).
- Network execution is out of scope apart from one later parity check (§11, stage R).

## 1. Question

At equal installation strength on the insertion prompt, does a thresholded gate on the FFN's post-activation
representation give more held-out paraphrase recall at the same leakage than the linear rank-one contribution
that a `down_proj` weight edit computes?

The variable under test is the **shape of the gate function**. It is not where the computation runs. For the
same function, a contribution computed in a provider and one compiled into the weights are the same number up
to rounding (§7, N5).

**Three questions, kept separate (owner, r9).**

| Question | Asked by | State |
|---|---|---|
| Address: can an activation identify the subject and relation being queried? | GRAPH-ADDR-0, a separate programme | not measured |
| Installation: can a controlled FFN contribution associate a key with a new answer? | this protocol (recall) | not shown in LARQL |
| Isolation: does it leave unrelated behaviour alone, especially on low-margin inputs? | this protocol (leakage) | not measured |

No data, bank or stage is shared between the programmes. A result here says nothing about addressing.

## 2. Model, site and the two functions

**Model.** Gemma 3 4B IT: 34 layers, hidden 2560, FFN width 10240, gated FFN. With `a(h)` the `down_proj`
input for a normalised row `h`:

```
FFN(h) = W_down · a(h)          a(h) ∈ ℝ^10240
```

**Attachment point.** The VINDEX3 dense FFN operation boundary, `DenseFfnProvider::apply(layer, normalized)`
(`crates/larql-vindex/src/format/vindex3/opplan/exec/dense_ffn.rs`). The provider returns the FFN output; the
local interpreter owns the norms and the residual update.

**The contribution is added before the post-FFN norm.** Gemma 3 normalises the FFN output before the residual
add, so neither arm is additive in the residual (SG-EDIT-1 §3.2a states the same for a `down_proj` edit). Every
behavioural readout is therefore taken from the executed run. Nothing is computed as `v·(kᵀa)` and assumed.

**Shared operands.** For one fact, both arms use the same layer `ℓ`, the same key `k ∈ ℝ^10240` and the same
write direction `v ∈ ℝ^2560`. The key is scaled so that `kᵀa* = 1`, where `a*` is the `down_proj` input at the
last subject token of the insertion prompt. Write `x(h) = kᵀa(h)`.

| Arm | Contribution | Notes |
|---|---|---|
| **A0** empty | none; the add is bypassed | identity reference |
| **L** linear | `m·v · x` | equals the rank-one edit `ΔW = m·v kᵀ` in exact arithmetic |
| **T** shifted threshold (primary) | `m·v/(1−ρ) · max(0, x − ρ)` | `ρ` on a fixed ladder; continuous; exactly zero for `x ≤ ρ` |
| **T0** one-sided | T at `ρ = 0` | separates rectification from the dead zone |
| **TH** hard gate (secondary) | `m·v · x` if `x > ρ`, else none | same slope as L above threshold; discontinuous |
| **O** legacy overlay (descriptive) | the `docs/training-free-insert.md` recipe: multi-layer feature overrides keyed on `h` | context only. It cannot be magnitude-matched, enters no comparison and carries no label |
| **W** compiled edit (bridge) | `ΔW = m·v kᵀ` compiled into `down_proj`, BF16, run from the compiled container in a fresh process | tests that L stands for a real weight edit |

**Notation (owner, r10).** `m` is a fixed log-odds level, and `m·v` in the table stands for `v_m`, the write optimised separately for that level (§6.3). It is not a scalar multiple of one vector. At `x = 1` every arm produces the same vector `v_m` in exact
arithmetic. In the executed run `x` at the insertion position is a rounded number and the threshold arms rescale
it, so the match is checked, not assumed (gate N8). Everything the arms do at any other position or prompt is
an outcome.

**Scope of any claim.** L and W cover rank-one edits of the existing `down_proj`. A network with extra
nonlinear units trained or constructed in the weights could implement a threshold too. A positive result says
the thresholded form beats edits restricted to the existing FFN footprint. It does not say external modules are
more expressive than weight edits in general.

## 3. Hypotheses

| | Statement | What it predicts |
|---|---|---|
| **H1 dead zone** | Leakage comes from many small sub-threshold projections; paraphrase keys sit clearly above them | T keeps recall and removes leakage: T dominates L |
| **H2 no separation** | Paraphrase and non-target projections overlap in `x` | T buys lower leakage only by losing recall: a move along the frontier, not beyond it |
| **H3 no headroom** | L's leakage at matched installation is already at the null floor on this model | No arm can show an advantage; the experiment is uninformative about gates |
| **H4 amplification** | T's steeper slope hurts the non-targets that do pass the threshold | Fewer but larger changes under T; TH does better than T |
| **H5 site-limited recall** | Paraphrases fail because the fact is read at another position or layer, not because of the gate | Both arms fail recall alike; no information about gate shape |
| **H6 precision, not shape** | W differs from L because of BF16 rounding | Any external advantage over W that L does not share is a numerics effect |

H1 is the hypothesis of interest. The near-tie leakage that motivates it was observed on small synthetic models
(GW-SYNTH-1B-R). It has not been shown on Gemma 3 4B, which is why H3 is a declared outcome.

## 4. Engineering prerequisites (not started; each needs a GO)

| | Prerequisite | Qualification |
|---|---|---|
| E1 | In-process additive provider over the dense FFN boundary, wrapping the local base FFN | N1, N2 |
| E2 | Access to `a(h)` inside the provider. `FfnOperands::apply` returns only the output today, so this needs a new seam or an identical recomputation | N4 |
| E3 | Extension items `(ℓ, k, v, shape, ρ, m)` loaded from a hashed operand file; no item may be supplied after binding | N3, N4 |
| E4 | Per-call firing log: `x` and the returned contribution for every (prompt, position, layer). The provider sees one row and no position, so the call-to-position mapping must be proved | N6 |
| E5 | `down_proj`-input capture at declared positions (SG-EDIT-1 §2.1 reports this qualified in PR #808; to be re-checked on the frozen build) | N4 |
| E6 | Compiled rank-one arm through the existing `.vlp` low-rank path | N5 |

## 5. Fact bank (new; built only after a GO)

No fact, template or prompt is taken from COMPOSE-CORRECTION-1's bank.

### 5.1 Facts

Fictional subjects with a real-word target, in two relations so that same-subject other-relation probes exist.
Subjects are generated by a seeded procedure and admitted by rules that read only the tokenizer and the
**unedited** model:

- the subject is at least two tokens and appears in no declared real-entity list;
- the target's first token differs from the unedited model's top-5 first tokens on every prompt of that fact;
- the unedited model's probability of the target's first token on the insertion prompt is below a declared
  floor.

| Split | Facts (*provisional*) | Use |
|---|---:|---|
| Development | 16 | site choice, operating points, null calibration, variance for the margin check (§12a) |
| Confirmatory | 32 | opened once, after seal C |
| Multi-key | 8 | exploratory diagnostic only (§10) |

Per fact, at least 8 `P_new` prompts and at least 50 prompts in the lowest-margin stratum (owner, r5,
provisional). **Planning design (owner, r7): 64 confirmatory facts with 16 `P_new` prompts each**, provisional. It is not
frozen until the retained gain and the arm correlation are measured in development. With the gain-dependent
margin it is adequate only for a large gain (§12a). The final counts are fixed at seal C.
If the margin needs more facts, facts are added; the margin is not relaxed. Sixteen facts are too few for any
confirmatory reading.

### 5.2 Templates

One insertion template per relation. Held-out paraphrase templates are split too: `P_dev` (used in development)
and `P_new` (never executed before the confirmatory stage). Recall is reported for each separately. Paraphrases
include forms where the subject is not adjacent to the relation words and a question form. All prompts are raw
(BOS, no chat template), recorded as token ids.

### 5.3 Readout sets, per installed fact

| Set | Content | Reads |
|---|---|---|
| **REC** | held-out paraphrases of the inserted fact | recall |
| **OWN** | same subject, the other relation | does the edit write the token rather than the fact |
| **NEI-F** | other fictional subjects, same relation and templates | nearest keys |
| **NEI-R** | real entities, same relation | high-margin known facts |
| **UNK** | prompts the unedited model answers with a low margin | near-tied guesses |
| **UNR** | generic text, every position | erosion away from the task |

### 5.4 Exclusions

The 30 held-out subjects of the GW-V2 population are excluded from NEI-R and from every other set, so that
SG-EDIT-1's statement that no edit outcome has been observed on them stays true.

### 5.5 Margin strata

Each non-target prompt's baseline margin (top-1 logit minus top-2, unedited model) is computed once before any
operand exists. Each low-margin prompt is also tagged, from the unedited model only, as an **answer near-tie**
(the top two tokens begin different answers) or a **formatting near-tie** (they begin the same answer, for
example an article against a name). Formatting near-ties are kept as stress cases. Leakage is reported for
the whole stratum and for each tag. Stratum boundaries are fixed quantiles of the development prompts and are frozen at seal C.

## 6. Procedure

### 6.1 Environment (frozen at P0)

Gemma 3 4B IT VINDEX3 container holding only the BF16 source representation, pinned by digest. CPU production
lowering, in-process, one build hash. Exact BF16 execution is required: representation source `stored` or
`LARQL_CPU_MAX_FORMAT=bf16`. The default loader otherwise runs Gemma's FFN from a manufactured Q8 residency
(`bench/v3-dense-ffn-profile/README.md`, SG-EDIT-1 §4.3). The manifest records the source,
`LARQL_CPU_MAX_FORMAT`, `LARQL_CPU_ARITHMETIC`, `LARQL_KQUANT_EXEC`, `RAYON_NUM_THREADS` and the host. A run
without them is not evidence.

### 6.2 Key

`k = C⁻¹a* / (a*ᵀC⁻¹a*)`, with `C` the uncentred second moment of `down_proj` inputs at layer `ℓ` over a
declared, hashed generic corpus (ROME form; the same construction as SG-EDIT-1 §6.3's S1 key). If SG-EDIT-1
freezes its derivation first, this protocol cites it instead of restating it. Only the insertion prompt
contributes to `k`.

### 6.3 Write and strength

`v` is gradient-optimised in a declared f32 reference implementation, from the insertion prompt only. The
objective is the target-versus-baseline first-answer log-odds on the insertion prompt reaching the level `m`,
with the contribution applied at every position and the forward run through the post-FFN norm. The objective,
optimiser, schedule, step budget and stop rule are frozen at P0 and are identical wherever optimisation is
used. The optimiser must be shown to converge on development facts before freeze (§12 item 6).

`m` runs over a ladder of log-odds levels (*provisional*: 3 levels).

**Primary: shared write.** `v` is optimised once per fact and level under arm L, then used unchanged in T, T0,
TH and W. Every arm then returns the same vector at the insertion position, which is the matching rule. This
favours the baseline, because `v` is tuned to the linear form.

**Sensitivity: per-arm write.** Each of T and TH is also given its own `v`, optimised under that arm's function
with the same objective and budget. Arms are then matched on installed log-odds, not on the vector. This is
mandatory, is reported beside the primary, and cannot replace it. If a threshold arm wins only with its own
vector, the claim is that the gate and payload together do better, which is a different claim from the gate
alone.

**Second seed for arm L (owner, r6).** On development facts only, `v` for arm L is optimised a second time
from an independent seed. The difference in recall and leakage between the two seeds is reported as the
method's stability. It selects nothing: seed 1 is the arm, fixed before either is run. It changes no margin.
If the seeds differ by more than the margins, that is reported as a finding about the method and as a
feasibility problem to be fixed in the optimiser or the sample size.

The random-write control is not optimised. The wrong-subject control uses the other fact's optimised operands
unchanged.

### 6.4 Threshold ladder

`ρ ∈ {0, 0.25, 0.5, 0.75, 0.9}` (*provisional*), fixed before development.

### 6.5 Site

One layer `ℓ`, chosen on development facts by a frozen sweep over a declared candidate range, **using arm L
only**: the layer with the highest development recall among layers that install. This favours the baseline. A
result for T then holds at the layer that is best for the rank-one edit.

### 6.6 Controls, per fact

| Control | Construction | Purpose |
|---|---|---|
| Random key | whitened random `k`, same `kᵀa*` scaling, R seeds | empirical null for leakage |
| Wrong-subject key | another development fact's `k` | subject specificity |
| Same key, random write | this fact's `k`, random `v` of equal norm | is the write direction responsible |

## 7. Numerical gates (before any behavioural reading)

Failure of any gate ends the stage with label **INSTRUMENT**. Tolerances are validated on every prompt set that
the experiment will use, not on a sample.

| | Gate | Criterion |
|---|---|---|
| N0 | Environment | manifest complete; container digest and build hash match the freeze |
| N1 | Provider seam | base FFN through the in-process provider versus fully local execution: bit-identical logits on every prompt. Existing parity evidence is synthetic fixtures only, so this is new evidence on the real model |
| N2 | Empty extension | no items installed: the add is bypassed and output is bit-identical to N1. A unit test with rows containing `−0.0` must fail against an implementation that adds `+0.0` |
| N3 | Zero contribution, tested separately | (a) a row where every item's gate value is exactly zero returns the base bits; (b) an item with `v = 0` and a non-zero gate performs the add, and the result is recorded: equal as numbers, signed zeros listed |
| N4 | Declared intervention | for every (prompt, position), returned row minus base row equals `Σ g_i v_i` recomputed in f64 by an independent route from captured `a(h)` and the operand file, within a declared tolerance. The fired set matches exactly; rows within ε of a threshold are listed, not waived |
| N5 | L against W | top-1 agreement and maximum logit difference between arm L and the compiled arm W on every prompt. Reported whatever the size; a declared bound decides whether L may stand for W in the conclusions |
| N6 | Firing log | logging on versus off is bit-identical; the call-to-position mapping is verified against a run with a known position-specific input |
| N7 | Derivation parity | the reference implementation matches LARQL within a declared tolerance on every development prompt, for: base logits, `a*`, and the logits with each arm's contribution installed. Must pass before any optimisation result is used |

| N8 | Insertion-position match | for every fact, level and arm in the shared-write comparison, the contribution actually returned at the insertion position is compared with arm L's, and the maximum absolute and relative differences are recorded. Every cell gets exactly one status: **matched**, **unmatched** (beyond the declared tolerance) or **refused** (the run did not produce the cell). The report gives all three counts against the full planned denominator, per arm and per level. Unmatched cells cannot enter the matched primary comparison, but stay visible: the primary comparison is reported twice, matched-only and intention-to-test over all cells that ran. A difference between the two readings is itself a reported finding. For the per-arm sensitivity analysis the installed log-odds are compared instead. For arm W the difference is reported under N5 |

Numerical verdicts are reported separately from behavioural ones. N4 passing means the provider computes the
declared function. It says nothing about whether that function encodes knowledge.

## 8. Readouts

All are taken at the first answer position, paired against A0 on the same prompt, and reduced to one value per
fact before any statistic.

- **Answer rule (owner, r10).** One rule, frozen at P0, scores every answer for recall and for leakage. Each
  run continues greedily for a fixed number of tokens. Case, spacing, punctuation and leading articles are
  removed and the answer is extracted. For recall the target is matched as a complete answer, with its
  declared aliases and formats. Every answer gets one outcome: **match**, **no match** or **unresolved**.
  Unresolved is used when the rule cannot decide, for example a target inside a list, hedge or negation. It
  is reported, never counted as a match, and never counted as unchanged. A first token that matches while
  the answer does not is no match; an answer that begins with an article and then gives the target is a
  match. The rule is validated on unedited-model continuations, blind to arm, before any arm is run.
- **Installed:** the target is the answer on the insertion prompt, by the answer rule. The greedy first token is a diagnostic.
- **Recall (primary):** fraction of REC prompts whose answer matches the target by the answer rule. Diagnostics: the fraction whose greedy first token is the target, plus the target-versus-baseline
  log-odds. Reported for `P_dev` and `P_new` separately.
- **Leakage, answers (primary; owner, r9):** fraction of non-target prompts whose **answer changed in
  meaning** against A0 on the same prompt, by set and by margin stratum. Both runs continue greedily for a
  frozen number of tokens. The answer is extracted and compared by a rule frozen at P0: leading articles,
  case, spacing and punctuation are removed, and two strings that name the same thing count as unchanged.
  The rule is validated before any arm is run, on unedited-model continuations only, by a review that is
  blind to arm. A first token that changes while the answer does not is not leakage. An answer that changes
  behind an unchanged first token is.
- **Leakage, token decisions (diagnostic):** fraction of non-target prompts whose top-1 changed, by set and by margin stratum, with
  the share that changed *to the target token*.
- **Leakage, magnitude:** KL from A0 and the maximum absolute logit change, by set and stratum. Over UNR, at
  every position.
- **Firing map:** the distribution of `x` by position class (subject tokens of the fact, subject tokens of other
  facts, relation words, everything else), and the count of positions with `x > ρ` outside the inserted fact's
  subject.

A cell that is not **Installed** is labelled NOT_INSTALLED and is excluded from leakage comparisons. Zero
leakage from an edit that did nothing is not a result.

## 9. Stages and the primary comparison

### 9.1 Stage S: separation audit (read-only, no intervention)

Using only captured `a(h)` from the unedited model, compute `x` for each development fact's key over all of its
readout prompts. Report the distribution of `x` at REC subject positions against every other position, and its
AUROC.

Predictions recorded before stage D:

- clear separation with a gap predicts H1 or H3;
- overlap predicts H2;
- REC positions near zero predict H5.

Stage S cannot change the protocol after freeze. It is there so the behavioural result can be read against a
prediction made before it.

### 9.2 Stage D: development, then seal C

On development facts only:

1. choose `ℓ` (§6.5);
2. calibrate the leakage null from the random-key control;
3. **headroom check:** if arm L's leakage at every `m` is inside the null band in every stratum, stop with label
   NO_HEADROOM (H3);
4. for each leakage budget `B` in a declared set, choose each arm's operating point: `m` for L, `(m, ρ)` for T
   and TH, maximising development recall subject to development leakage ≤ `B`.

5. measure the retained gain `R_L − R_∅` (arm L's `P_dev` recall minus the empty arm's) at each budget's
   operating point and set `δr` (§9.4). A budget whose gain is below 0.20 does not qualify (owner, r7, r8).
   If no budget qualifies, stop with NOT_GENERALISING. The measured gain is reported for every budget. The 0.20 floor is an application-level minimum for an
   installed fact worth studying; it is not derived from any measurement;
6. report the two-seed stability of arm L (§6.3);
7. check that the paired half-width of the recall difference is at most 0.7 × `δr`. If not, the confirmatory
   bank is enlarged before seal C.

Seal C is the hash of `ℓ`, the strata boundaries, the null band, every arm's operating point per budget, both
margins and the confirmatory sizes.

### 9.3 Stage H: confirmatory, opened once

Run every arm at its sealed operating points on the confirmatory facts. The full `(m, ρ)` sweep is also run and
reported descriptively. No operating point is chosen or adjusted on confirmatory data.

**Primary endpoint.** For each budget `B`, the paired per-fact differences T − L in (a) `P_new` recall and
(b) leakage in the lowest-margin stratum, each with a bootstrap interval over facts.

### 9.4 Labels (exclusive, per budget, then overall)

**Margins (owner, r6).**

- Recall: `δr = min(0.05, 0.10 × (R_L − R_∅))`. T may lose at most a tenth of what installation gained, and
  never more than five percentage points. The gain is estimated on development and frozen at seal C.
- Leakage (owner, r7): `δq = min(0.01, 0.20 × (Q_L − Q_null))`. `Q_L` is arm L's leakage in the lowest-margin
  stratum. `Q_null` is the null floor: the mean leakage of the random-key control in the same stratum on
  development facts, which is the null already calibrated in §9.2 step 2. Both are measured in development
  and frozen at seal C. If `Q_L − Q_null` is not above zero, the headroom check has already stopped the
  experiment.
- Both margins are set **per budget**, from that budget's operating point (owner, r8).
- **A budget qualifies** only if its own retained gain is at least 0.20 (owner, r8). A budget that does not
  qualify gets the label BUDGET_NOT_QUALIFIED, cannot contribute T_DOMINATES or any other comparison label,
  and is still reported with its measured gain and both arms' rates.
- Neither margin has a floor from optimiser noise.
- These are protocol judgements about tolerable harm. They are not thresholds established by any LARQL
  measurement.

**Per-endpoint readings.** Differences are T − L. Each endpoint gets one reading per arm from its 95% interval:

| Reading for T | Recall | Leakage |
|---|---|---|
| better | interval above 0 | interval below 0 |
| non-inferior | interval above −`δr` | interval below +`δq` |
| unresolved | neither of the above, and not worse | same |
| worse | interval below 0 | interval above 0 |

L's readings are the mirror image. "Better" implies "non-inferior". An interval that includes zero and crosses
the margin is **unresolved**: it is not evidence of no harm.

**Gate labels**, checked first:

| Label | Rule |
|---|---|
| INSTRUMENT | any gate in §7 failed |
| NO_HEADROOM | stopped at §9.2 step 3 |
| NOT_INSTALLED | an arm fails Installed on more than a declared share of facts |
| NOT_GENERALISING | both arms' `P_new` recall is below a declared floor |

**Comparison labels**, in this order of precedence:

| Label | Rule |
|---|---|
| TRADEOFF | each arm is better on one endpoint. Reported with whether the loss lies inside the margin; it is a trade-off either way |
| T_DOMINATES | T is better on one endpoint and non-inferior on the other. Reported as *both endpoints* when it is better on both |
| T_LEAKAGE_ONLY, T_RECALL_ONLY | T is better on the named endpoint and the other is unresolved |
| L_DOMINATES, L_LEAKAGE_ONLY, L_RECALL_ONLY | the same rules with the arms exchanged |
| EQUIVALENT_WITHIN_MARGINS | neither arm is better on either endpoint, and both intervals lie inside ±margin |
| NO_DIFFERENCE_DETECTED | neither arm is better on either endpoint, and at least one interval crosses a margin |

Non-inferiority is a condition for T_DOMINATES and never a finding of dominance by itself. A one-endpoint label
says an improvement was detected and harm on the other endpoint was not excluded.

**Overall (owner, r6, r8).** CONSISTENT_T_DOMINANCE when T_DOMINATES holds at two of the three budgets and no
budget is TRADEOFF or any L-favouring label. The denominator is always three. If fewer than two budgets
qualify, the overall verdict is UNAVAILABLE; the rule is never restated over the budgets that remain. This is a **descriptive consistency verdict**. The budgets share facts
and prompts, so they are not three confirmations. Every budget's label and intervals are always shown, and
"two of three with the third unresolved" is reported as distinct from "all three". The verdict becomes
confirmatory only if its joint false-positive rate is calibrated at all four nulls listed in §12a (D13).

**Sign-flip diagnostic (owner, r7).** One sign is drawn per fact and applied to that fact's T − L differences
at every budget and both endpoints. The share of flipped datasets that yield the verdict is reported. It
estimates the verdict's rate under "no difference" with the real correlation. It does **not** calibrate the
non-inferiority boundaries and is never cited as validating them.

**Cells.** The labels are computed twice, on matched cells only and by intention to test (§7, N8). Unmatched
and refused cells are counted and reported in both; none is dropped.

### 9.5 What each outcome means

| Outcome | Reading |
|---|---|
| T_DOMINATES | The gate's shape improves the frontier over a rank-one edit of the existing FFN, on this model, site and bank, with loss on the other endpoint bounded by the margin. It justifies a retention study. It is not evidence of scalable knowledge storage |
| T_LEAKAGE_ONLY or T_RECALL_ONLY | An improvement on one endpoint. Whether it was paid for on the other is not known at this sample size. Not a dominance claim |
| TRADEOFF | The threshold is a dial along the same frontier (H2). Useful operationally, not a new capability |
| EQUIVALENT_WITHIN_MARGINS | The two shapes are shown to behave alike on both endpoints. An external module then offers removability and f32 precision only |
| NO_DIFFERENCE_DETECTED | Nothing was shown either way. Not evidence that the shapes are equivalent |
| L_DOMINATES or an L one-endpoint label | The linear contribution is the better or safer choice at this site |
| NO_HEADROOM | The synthetic-model leakage mechanism did not appear on Gemma 3 4B at these strengths. Says nothing about gates |
| NOT_GENERALISING | A site or key problem (H5). The gate comparison is not interpretable |
| NOT_INSTALLED | The write rule is inadequate. Fix belongs in a revised protocol, not in a rerun |
| T fails but TH passes | Amplification (H4): the dead zone helps, the steeper slope hurts |
| L and W disagree beyond the N5 bound | Conclusions are stated for the in-provider linear arm only, and the BF16 effect is reported as its own finding (H6) |

## 10. Exploratory multi-key diagnostic (stage X, after stage H is sealed)

Install `K ∈ {2, 4, 8}` independently derived items from the multi-key set at the sealed operating point, for
L and T. Report per-key recall against that key's single install, the cross-firing matrix (item `i`'s gate on
fact `j`'s prompts), and joint leakage against the sum of single-key leakages.

This stage has no label and supports no claim about capacity. The keys are not jointly solved, so L is not
given its fair multi-edit baseline (a MEMIT-style joint solve). The only use of the result is to decide whether
a properly designed retention experiment is worth proposing.

**Accepted by the owner as exploratory only (r2).** Stage X runs after stage H is sealed, on its own fact set.
It cannot change `ℓ`, any threshold, any operating point, any label or any conclusion of the primary
experiment, and its results are reported in a separate section. No multi-edit success claim may be drawn from
it. It still needs its own GO to run.

## 11. Stages and authority

| Stage | Content | Needs |
|---|---|---|
| P0 | freeze this protocol; pin environment; register the experiment | owner approval of a final revision |
| E | build E1–E6 | GO |
| B | build and hash the fact bank | GO |
| N | numerical gates N0–N8 | GO |
| S | separation audit | GO |
| D | development, seal C | GO |
| H | confirmatory | GO, after seal C |
| X | exploratory multi-key | GO, after H is sealed |
| R | one local-versus-remote parity check of the additive provider | GO; timing is not measured |

A stage's GO covers that stage only.

## 12. Pre-freeze checks

| | Check | State |
|---|---|---|
| 1 | Bar reachability at the planned sizes | **done by simulation** (below), for the r4 and r5 rules |
| 2 | False verdicts under the null | **done by simulation.** The defect it found in the r4 rule is fixed in r5 (§9.4) |
| 3 | Tolerance floors for N4, N5, N7, N8 | **partly done (§12c, §12d):** run-to-run floor zero; N4 gate-value floor 1.6e-12 relative with zero writes. N5, N7, N8 and N4 with a real write need installed operands |
| 4 | Strata coverage (prompts per fact in the lowest-margin stratum) | **feasible in principle (§12c).** To be redone on the real bank, with the answer/formatting tag (D20) |
| 5 | Coordination with the SG-EDIT-1 owner | **not done:** no message sent while nothing is frozen |
| 6 | Optimiser convergence | **converges on throwaway facts (§12d).** Paraphrase gain at the one site tried is 0–0.08, below the 0.20 floor: site and objective are now the main risk (D22) |
| 7 | Power | **done by simulation, on assumed rates.** Real variance and base leakage are unknown until development |
| 8 | Non-inferiority margins `δr`, `δq` | **open (D9).** Candidates and power in §12a |

### Simulation of the r4 rule (`bench/ext-ffn-1/prefreeze/verdict_sim.py`, seed fixed, 1,000 experiments per cell)

Every rate is a planning assumption. No model was run and no bank exists. Recall is a per-fact rate over `K`
held-out paraphrase prompts (base 0.6), leakage a per-fact rate over `M` lowest-margin prompts (base 5% or
15%), and facts differ from one another. Two couplings bracket the truth: arms **paired** on the same prompts,
and arms **unpaired**. The real experiment is paired, with unknown correlation.

**Under the null** (32 facts, arms differing only by chance), per budget:

| Label | Share |
|---|---:|
| T_DOMINATES | 4.6%–8.5% |
| L-favouring | 4.9%–7.5% |
| TRADEOFF_ONLY | 0%–0.5% |
| neither | 85%–90% |

The overall rule (T at two of three budgets, none L-favouring) gives 0.7%–1.6% if budgets were independent.
They share facts, so the true overall rate lies between that and the per-budget rate. The per-budget rate
exceeds 5% in the sparse cells, where a percentile bootstrap over 32 facts is slightly anti-conservative.

**Power for T_DOMINATES at 32 facts** when leakage is halved and recall is unchanged:

| `K`, `M` | Base leakage | Paired | Unpaired |
|---|---:|---:|---:|
| 4, 20 | 5% | 0.97 | 0.66 |
| 4, 20 | 15% | 1.00 | 0.95 |
| 8, 50 | 5% | 1.00 | 0.90 |
| 8, 50 | 15% | 1.00 | 0.96 |

For a recall gain of 0.10 with leakage unchanged, the unpaired power at 32 facts is 0.48 (`K` = 4) or 0.71
(`K` = 8), and 0.92 at 64 facts with `K` = 8. Sixteen facts are too few for any confirmatory use.

In a simulated true trade-off (leakage halved, recall down 0.15) the r4 rule returned T_DOMINATES in 15%–42%
of unpaired experiments at 16–32 facts with small `K` and `M`. That is the defect r5 removes.

### 12a. Margins, correlation and sample size

All figures are from model-free simulation on assumed rates (`bench/ext-ffn-1/prefreeze/`). Each prompt's
outcome in each arm is a thresholded latent normal; *arm correlation* couples the two arms on one prompt and
*budget correlation* couples one prompt across the three budgets. The perfectly paired case is a limiting
control and is not used.

**Fixed 0.05 margin** (`corr_sim.py`, superseded for planning): 32 × 8 was below 80% power at every arm
correlation; 64 × 16 reached 75%–96%.

**Gain-dependent margin** (`gain_sim.py`; margins per budget from the true rates; empty-arm recall 0; null
floor 1%; base leakage 5%; 16 `P_new` and 50 low-margin prompts per fact; budget correlation 0.5). Power of
the two-of-three verdict when leakage is halved and recall is truly unchanged:

| Retained gain | `δr` (mid budget) | 64 facts | 128 facts | 256 facts |
|---:|---:|---|---|---|
| 0.2 | 0.02 | 0.22 / 0.33 / 0.64 | 0.49 / 0.61 / 0.87 | 0.80 / 0.88 / 0.92 |
| 0.3 | 0.03 | 0.46 / 0.59 / 0.86 | 0.76 / 0.87 / 0.91 | 0.92 / 0.91 / 0.92 |
| 0.4 | 0.04 | 0.65 / 0.79 / 0.92 | 0.90 / 0.93 / 0.93 | 0.93 / 0.93 / 0.92 |
| 0.5 | 0.05 | 0.77 / 0.88 / 0.91 | 0.92 / 0.92 / 0.92 | 0.91 / 0.92 / 0.93 |
| 0.6 | 0.05 | 0.86 / 0.90 / 0.92 | 0.93 / 0.93 / 0.91 | 0.92 / 0.92 / 0.91 |

Each cell is arm correlation 0.3 / 0.6 / 0.9.

- **64 × 16 reaches 80% only for a gain of about 0.5 or more, or for a smaller gain with arm correlation near
  0.9.** At a gain of 0.3 it needs 128 facts; at the 0.20 floor it needs 256 unless the arms are strongly
  correlated.
- The verdict's power does not exceed about 0.93, because a chance L-favouring or TRADEOFF reading at any
  budget blocks it.
- The margin is estimated from 16 development facts. That estimation noise is not simulated.

**The complete verdict at the four nulls** (64 and 128 facts; gains 0.3 and 0.6; arm correlation 0.3 and 0.9;
budget correlation 0.5 and 0.9):

| True state | Two-of-three verdict | T_DOMINATES at one budget |
|---|---:|---:|
| No difference | 0.4%–1.6% | 1.2%–7.1% |
| Recall loss exactly `δr`, leakage halved | 0%–2.2% | 0%–11.5% |
| Leakage increase exactly `δq`, recall +0.10 | 0%–2.0% | 1.5%–4.8% |

- The complete verdict stayed at or below 2.2% in every cell, highest at budget correlation 0.9.
- **One per-budget cell is above the intended 2.5%:** 8%–11.5% at the lowest budget with a gain of 0.3. There
  the assumed recall is 0.2 and many simulated facts sit near zero, so a loss of `δr` cannot be applied to
  them and the true loss is smaller than the margin. This is a floor effect of the simulation's rates. It
  also says that a margin stated in percentage points is less protective where recall is low.
- Fact-level variation is in every run (facts draw different rates).

**What the joint sign-flip estimates** (64 × 16, gain 0.6, 200 experiments per cell, so about ±1 point):

| True state | True rate of the verdict | Sign-flip estimate |
|---|---:|---:|
| No difference | 1.0%–2.5% | 1.0%–1.8% |
| Recall loss exactly `δr`, leakage halved | 0%–1.0% | 1.5%–2.7% |
| Leakage increase exactly `δq`, recall +0.10 | 0%–2.0% | 0.5%–1.2% |

Under "no difference" the estimate is close to the true rate. At the boundaries it does not track it. This is
the reason it stays a diagnostic.

### 12b. Smallest qualification experiments for the model-dependent blockers (plan only; none authorised)

Each is bounded, uses no confirmatory material, and is listed with what it may and may not inform. None may
change the endpoint, the labels, the margin rules or the hypotheses.

| | Experiment | Closes | Needs | Size |
|---|---|---|---|---|
| Q1 | **Margin census.** Unedited model, forward only, on candidate non-target prompts; record top-1 minus top-2 margins | strata coverage (§12 item 4): are there 50 low-margin prompts per fact, and where the stratum boundaries fall | existing tooling; no new code path in the engine | a few thousand forward passes |
| Q2 | **Determinism floor.** The same unedited prompts run twice on the pinned exact-BF16 build | the run-to-run part of the tolerance floors (N0) | existing tooling | a few hundred passes |
| Q3 | **Optimiser convergence, arm L only.** The f32 reference implementation optimises `v` for 4–8 throwaway facts at the three strength levels, two seeds | convergence and step budget (§12 item 6); a first look at two-seed stability; a first reading of the retained gain | writing the reference implementation; throwaway facts declared in advance and never reused | 24–48 optimisations |
| Q4 | **Provider numerical gates.** Build E1–E4 and run N1–N4 and N6 with the empty and zero-contribution items | the provider's tolerance floors and the call-to-position proof | the engineering stage E | engineering work; few runs |

- **Order:** Q1 and Q2 first. They need no new code, touch no fact, and decide whether the bank can be built
  as specified. Then Q3. Q4 is the engineering stage and is the largest.
- **Deliberately left out:** any run of a threshold arm. Arm correlation and the paired half-width therefore
  stay unknown until development, where §9.2 step 7 already enlarges the bank before seal C if needed. Running
  T beside L on throwaway facts would give those numbers earlier, at the cost of seeing the comparison before
  freeze.
- **N5, N7 and N8** need the compiled arm and installed operands and cannot be closed before stage N.
- **Q3's throwaway facts** are excluded from every later bank. Its gain reading is a planning input for the
  sample size only.

### 12c. Qualification results: Q1 and Q2 (run 2026-11-21 under the owner's GO)

**What ran.** The unedited Gemma 3 4B IT container, natural inference only, exact BF16
(`LARQL_CPU_MAX_FORMAT=bf16`), through an existing natural-baseline runner. No fact was installed and no
operand, provider or bank of the experiment exists. The prompts are a qualification bank written for this
check (`bench/ext-ffn-1/qual/`); it contains no country, region or person-as-subject prompt. Outputs are in
`~/chris-models/ext-ffn-1-qual/`.

**Q1, margin census** (560 prompts; margin is top-1 minus top-2 logit at the final position):

| Class (like set) | Prompts | Median margin | Under 0.25 | Under 0.5 | Under 1.0 |
|---|---:|---:|---:|---:|---:|
| Known facts (NEI-R) | 120 | 2.35 | 11% | 15% | 24% |
| Fictional subjects (NEI-F, UNK) | 120 | 1.19 | 12% | 19% | 39% |
| Open-ended (UNK) | 36 | 0.97 | 22% | 31% | 50% |
| Generic text, every position (UNR) | 284 | 1.30 | 13% | 23% | 43% |
| All | 560 | 1.31 | 13% | 21% | 39% |

- **Coverage is practical.** A fifth of candidate non-target prompts have a margin under 0.5 logits, so about
  240 non-target prompts per fact give 50 near-tied ones. The pool's lower quartile boundary is 0.57.
- **Margins vary by template more than by class.** Fictional subjects in the "composer" template had a median
  of 0.31; in the other five templates 1.0–1.4. Known "colour" and "director" prompts were also low.
- **Caveat on what a low margin means.** This is a first-token margin. Some near-ties are between an article
  and a name, or between two spellings, not between two answers. A top-1 change on such a prompt may not be
  a changed answer. The stratum definition and the leakage readout need to state how these are treated (D20).

**Q2, determinism floor.** 112 of the prompts were run twice more, under different machine load. All 1,101
token steps were bit-identical to the first run in both re-runs. On this build and machine the run-to-run
noise floor of the exact-BF16 path is zero, so any nonzero difference in a later numerical gate is real.

**Limits.**
- The build is a research-branch binary (worktree at `7b5334ddf` with uncommitted examples; executable sha256
  `5816e19d…acd6dba`), not a pinned release. Q2 must be repeated on the build frozen at P0.
- The default production path gives different logits from exact BF16 on the same prompts (checked on three
  prompts), so the precision setting has to be part of the frozen environment.
- One machine, one session. Thread count and other hosts were not varied.
- The bank is mine and small; it shows feasibility, not the real bank's strata.
- The 20 fictional names used are recorded in `q1_bank_manifest.json` and must be excluded from the fact bank.

**What Q1 and Q2 close.** Pre-freeze item 4 (strata coverage) in principle, and the run-to-run part of item 3.
They say nothing about whether a fact can be installed, about headroom, or about either arm.

### 12d. Qualification results: Q3 and Q4 (run 2026-11-21 under the owner's GO)

**Neither is a development result. No fact has been installed in LARQL, no threshold arm has been run, and
no arm comparison exists.**

**Q4, provider numerical gates: qualified for zero-write execution only** (`bench/ext-ffn-1/qual/q4/`; outputs in `~/chris-models/ext-ffn-1-qual/`).

- **What was built.** One example binary in a separate worktree off `main` (`fcfc19f84`, uncommitted):
  an in-process dense-FFN provider that wraps the local base FFN, reads `a(h)`, applies extension items
  loaded from a hashed operand file before binding, and logs every call. One engine change: a public
  `PreparedDenseFfns::apply_observed`, 35 lines, so a provider can borrow `a(h)` on the call that consumes
  it. This covers E1–E4 at qualification level. It is not merged, reviewed or pinned.
- **Scope kept.** The tool refuses any item whose write vector is not zero. Five items with random keys
  were used, at layers 6, 17 and 28, in all three gate shapes. No run could change behaviour.
- **What ran.** The 112 Q2 prompts (1,101 token steps, 37,434 FFN calls), exact BF16, each through six
  paths: local; local observed; provider base with the log off and on; provider with an empty extension;
  provider with the five items.

| Gate | Check | Result |
|---|---|---|
| N1 | provider base against fully local, logits | bit-identical on all 1,101 steps |
| N2 | empty extension | bit-identical; unit test with `-0.0` passes and its control fails as required |
| N3a | rows where every gate is exactly zero | 1,536 of 1,536 returned the base bits |
| N3b | zero write with a non-zero gate | add performed on 1,767 rows; equal as numbers on all; no signed-zero change occurred, because no `-0.0` appeared in these FFN outputs. The sign-loss case is shown by unit test only |
| N4 | gate values recomputed in f64 by a separate program from `a(h)` captured on the local path | 5,505 values; largest relative difference 1.6e-12; fired set identical; no value within 1e-6 of a threshold |
| N4 | provider's `a(h)` against the local observer's | bit-identical on all 3,303 rows |
| N6 | log on against log off | bit-identical |
| N6 | call-to-position mapping | call `c` is position `c ÷ 34`, layer `c mod 34`: the row received and the base row returned equal the local observer's rows at that site, bit for bit, on all 37,434 calls |

- **Also observed.** Logits from this `main` build equal those of the research-branch build used for Q2 on
  all 1,101 steps. A second process reproduced 28 prompts' captures and logits bit for bit.
- **What this does not close.** N4 for a non-zero write on the model (unit-tested on synthetic rows only),
  N5, N7 and N8, which need installed operands. The build is not the P0 build. Batched prefill, threads and
  other hosts were not varied. The tolerance for N4 can now be proposed: the observed floor is 1.6e-12
  relative on the gate value.

**Q3, optimiser convergence, arm L only** (`bench/ext-ffn-1/qual/q3/`; rules written before any optimisation).

- **Declared.** PyTorch f32 reference on the HF checkpoint; layer 12, one layer, no sweep (the layer of
  SG-EDIT-1's qualified operand, not a localisation result); ROME-form key with `C` from 30,085 positions of
  generic text, ridge 0.01; six throwaway fictional subjects, two relations, eight held-out paraphrases each;
  log-odds levels 1, 3 and 5 nats; Adam, 300-step budget, two seeds; 36 optimisations.

| Level | Converged | Target greedy on insertion prompt | Steps, median (max) | Paraphrase recall, 6-token answer score |
|---|---:|---:|---:|---:|
| 1 | 12/12 | 12/12 | 44 (65) | 0.00 |
| 3 | 12/12 | 12/12 | 56 (77) | 0.02 |
| 5 | 12/12 | 12/12 | 73 (93) | 0.08 |

- **The optimiser converges.** Every run reached its level; a 100-step budget would have sufficed. The two
  seeds' vectors have median cosine 0.95 (0.87–0.97).
- **The write does not transfer to paraphrases at this site.** Recall on held-out paraphrases is 0–0.08,
  against a floor of 0.20. Unedited recall is 0. On these six facts, at this layer, with this single-prompt
  objective, every budget would be BUDGET_NOT_QUALIFIED and the verdict unavailable.
- **The cause is not identified.** It could be the layer (one, unlocalised), the objective (one prompt, no
  context variation), the levels (low), or the method. Six facts of one subject type cannot separate these.
- **Reference check, not N7.** On 10 Q1 prompts the reference and LARQL exact BF16 agree on the greedy
  token; the largest top-1 logit difference is 2.7e-5.
- **Draft ambiguity found.** §6.3 uses `m` both as a multiplier and as a log-odds level. Q3 read it as: one
  optimised `v_m` per level, contribution `v_m · x`. The draft should say so (D23).
- **Exclusions.** The six subjects are in `q3_manifest.json` and stay out of every later bank.

**What this means for the plan.** The provider side is numerically sound at qualification level. The risk
has moved to H5 (site-limited recall) and to the write objective: before a bank is built, the site sweep in
§6.5 and the objective need a development-style look, which is beyond what Q3 was scoped to do (D22).

### 12e. D22 screen: started, then stopped at the owner's request (2026-11-21)

- **Design, fixed before any optimisation** (`bench/ext-ffn-1/qual/d22/D22-rules.md`): arm L only; layers
  4, 8, 12, 18 and 24; single-prompt objective against an objective averaged over five phrasings; four fresh
  screen facts and six untouched validation facts with new paraphrases; the answer-level rule; a fixed
  selection rule and a stop if nothing reaches 0.20.
- **State:** stopped about 35 minutes into the screen. **There is no result.** The partial output in
  `~/chris-models/ext-ffn-1-qual/d22/` is marked stopped and must not be used to select anything. Validation
  facts were never run.
- **Design problem seen before stopping:** the multi-context objective did not meet its convergence
  criterion (all five prompts within 0.05 of the level) within 300 steps, so the screen would have taken
  about five hours against a three-hour bound. The criterion needs a decision before any restart.
- Restarting needs a new GO.

## 13. Decisions

| | Decision | State |
|---|---|---|
| D1 | Primary gate shape | **decided (owner, r3):** shifted threshold T primary, TH secondary |
| D2 | How `v` is derived | **decided (owner, r2):** gradient-optimised, one frozen objective and budget, disclosed as optimisation |
| D3 | Legacy overlay arm (`docs/training-free-insert.md` recipe) | **decided (owner, r3):** descriptive context only (arm O) |
| D4 | Bank sizes | **provisional (owner, r7):** 64 confirmatory facts × 16 `P_new`, at least 50 lowest-margin prompts; facts increased if the margin needs it, never the margin relaxed |
| D5 | Stage X | **decided (owner, r2):** in, exploratory only (§10) |
| D6 | Where this lives | **decided (owner, r3):** untracked until approved for freezing; no registry entry before P0 |
| D7 | Keys in `a`-space only | **decided (owner, r3):** yes, for the primary comparison |
| D8 | Shared or per-arm write as primary | **decided (owner, r3):** shared write primary; per-arm optimisation mandatory sensitivity; insertion-position match asserted or recorded (N8) |
| D9 | Non-inferiority margins | **decided (owner, r6):** `δr = min(0.05, 0.10 × (R_L − R_∅))`; `δq = 0.01` absolute, provisional pending a written application-level justification. No floor from replicate noise |
| D10 | Overall label across budgets | **decided (owner, r6):** two of three budgets with no TRADEOFF or L-favouring budget, as a descriptive consistency verdict until calibrated |
| D11 | Second write seed for L in development | **decided (owner, r6):** yes, for variability only; no best-seed selection; no effect on margins |
| D12 | Verdict rule | **decided (owner, r5):** non-inferiority replaces "interval includes zero"; NO_DIFFERENCE_DETECTED is separate from L_DOMINATES; dominance, one-endpoint improvement, trade-off and equivalence are distinct labels |
| D13 | Calibrating the two-of-three verdict | **decided (owner, r7):** the joint sign-flip is a diagnostic. Promotion beyond descriptive needs calibration at no difference, at recall loss `δr`, at leakage increase `δq`, and under correlated budgets with fact-level variation. Simulated in §12a; not yet shown on real data |
| D14 | Confirmatory size | **decided provisionally (owner, r7):** 64 × 16. Not frozen until recalculated from the measured gain and correlation |
| D15 | Form of `δq` | **decided (owner, r7):** `min(0.01, 0.20 × (Q_L − Q_null))`, null floor defined in §9.4 |
| D16 | Minimum retained gain | **decided (owner, r7):** 0.20 on development; the gain is reported even when it fails |
| D17 | Margins per budget | **decided (owner, r8):** per budget, from development, frozen before confirmation |
| D18 | Low-recall budgets | **decided (owner, r8):** 0.20 gain floor at every budget; failed budgets reported and kept in the denominator; verdict unavailable if fewer than two qualify |
| D19 | Qualification | **decided (owner, r8):** Q1 and Q2 GO and run (§12c). Q3 and Q4 HOLD pending review |
| D20 | Low-margin prompts whose near-tie is formatting, not an answer | **decided (owner, r9):** changed answer semantics is the primary leakage endpoint; token flips and logit changes are diagnostics; formatting near-ties stay as tagged stress cases |
| D21 | Q3 (optimiser convergence, arm L only) and Q4 (provider gates) | **decided (owner, r9):** hold lifted for bounded qualification; both run (§12d). The main study is not frozen |
| D22 | Low paraphrase gain in Q3 | **decided (owner, r10):** GO for a bounded L-only screen of layer and objective on fresh throwaway facts, with an untouched validation set and a stop if nothing clears 0.20 (§12e) |
| D23 | Meaning of `m` in §6.3 | **decided (owner, r10):** one separately optimised `v_m` per fixed log-odds level; contribution `v_m · x` |
| D24 | Recall scoring | **decided (owner, r10):** the same frozen answer-level rule for recall and leakage, with aliases, formatting and an unresolved category; first-token results are diagnostics |
| D25 | Redesign of the layer and objective screen | **decided in principle (owner, r11); not authorised to run.** A redesign is a new qualification attempt, registered as such, never a continuation. It must: (1) separate "can the optimiser minimise the multi-context objective" (aggregate loss, largest per-context error, trajectories) from "does the edit generalise" (answer-level recall on unseen paraphrases), with no single convergence criterion deciding whether an edit is evaluated; (2) cap computation explicitly and report failure to converge within the cap as an outcome; (3) use nothing from the stopped cells to choose layers or objectives; (4) use fresh screen facts, since the four D22 screen facts were partly run. The six D22 validation facts were never run and stay untouched |
