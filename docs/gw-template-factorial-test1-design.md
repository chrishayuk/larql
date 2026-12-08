# GW-TEMPLATE-FACTORIAL test 1: design draft (d2)

Status: **d1 decisions recorded (owner, 2026-11-16).** Stage 3 runner
engineering and qualification are authorised. Not authorised yet:

- the 3×3 causal interventions;
- the shifted-prefix natural baseline;
- operator fitting.

The final intervention plan and the stage 3 evidence go to the owner before
any execution request.

## d2 decision record (owner, 2026-11-16)

**Approved:**

- **Test 3 holdout:** the proposed 28 joint-cohort countries are reserved as
  the entity-disjoint holdout (salted hash, as stated). They are never used
  in tests 1 or 2.
- **Subject-echo:** the 7 subject-echo countries are excluded from test 1
  donors and targets, with the exclusions ledgered.
- **Span mapping:** length-matched subject-span transplantation, position by
  position.
- **Donors:** 2 deterministic donors per target, with disjoint accepted
  first-answer token sets.
- **Position control: option (c).** The existing geometry, plus shifted
  variants **analysed separately**, as a supplementary analysis never mixed
  into the primary 3×3 matrix.

**Interpretation:**

- **P2↔P3 is the primary exploratory cross-template contrast.**
- The full directional 3×3 matrix is reported.
- P1-related asymmetry is treated as confounded by relation-before-subject
  causal ordering and by absolute position.
- **Shifted-prefix variants get their own natural eligibility check.** A
  prefix is not called neutral merely because it carries no factual
  information. If it changes which answer the model produces, the control
  no longer isolates position.
- Separate norm-matched, same-entity and self-transplant controls are
  preserved.

**Stage 3 (GO, engineering and qualification only, new files only):**

- the generic cross-position runner;
- verification of:
  - residual-carrier landing;
  - layer indexing;
  - source/target position mapping;
  - target-position RoPE projection;
  - K/V provenance;
  - locality;
  - natural replay;
- bit-exact self-transplants;
- same-position equivalence against existing machinery where applicable;
- adversarial refusals: wrong source or target positions, span mismatch,
  corrupted provenance;
- the seal, independent admission and spot-check machinery.

The qualified natural baseline, BREADCRUMB-2 confirmation and every
previously bound file stay unchanged. The r4 design note
(`docs/gw-template-factorial-design.md`) is a bound file and is not edited;
this note extends it.

Inputs: the admitted natural baseline `baseline-01` (plan `a531c1f4…`, report
`f4df7a08…`, run RUN-20261116-032236-01204). Population facts come from
`scripts/gwtemplate_test1_population.py` (`14b9f2f2…`) →
`output/gw-template-factorial/test1-population-01.json` (`80e78b2b…`).

## Question

Do subject-span states of entity X, taken from phrasing Pi, carry X's answer
when placed into entity Y's prompt in phrasing Pj (same relation, at L16)?
Is that transfer equal across the full 3×3 donor→target phrasing matrix, or
directional?

Test 1 shows subject-representation compatibility across templates. It does
**not** show a reusable relation operator (r4 acceptance criteria).

## Model-free facts that shape the design

### 1. Populations

| | Countries |
|---|---|
| Capital, eligible in all three phrasings | 197 |
| ISO 4217 cohort | 102 (85 classes) |
| **Joint (both relations)** | **88** (76 ISO classes) |
| ISO cohort countries not capital-eligible | 14 (AT BO CI CO DJ ES HU MA MD MX PL PT RO TG) |

In the joint population, the ISO 4217 classes with more than one country are
USD (6), XOF (5) and EUR (4). Capital first-token collisions in the joint
population: ` Port` (MU, PG, VU) and ` San` (CR, PR).

### 2. Template geometry: the phrasings are not symmetric

| | Subject starts at | Relation word | Relation before or after subject |
|---|---|---|---|
| capital P1 "The capital of {X} is" | 4 | 2 | **before** |
| capital P2 "For {X}, the capital is" | 2 | after the subject | after |
| capital P3 "In {X}, the capital city is" | 2 | after the subject | after |
| ISO P1 "The ISO currency code of {X} is" | 6 | 4 | **before** |
| ISO P2/P3 | 2 | after the subject | after |

Subject token IDs are identical across phrasings in 197/197 and 102/102.

**Consequence.** Under causal attention, a P1 subject state at L16 has
already attended to the relation word; a P2 or P3 subject state has not.
The transfer matrix therefore has a **built-in, predicted asymmetry** that
needs no learned-template account:

- P2↔P3: cross-template, **same absolute position, same order**;
- P1→P2/P3: the donor state is relation-conditioned, the target expects a
  relation-free state, and the position shifts by 2 (capital) or 4 (ISO);
- P2/P3→P1: the donor state is relation-free, but the target's relation
  word has already been read before the subject.

Any P1-versus-{P2, P3} asymmetry must be read against this before it is read
as template familiarity. The design reports P2↔P3 separately, as the cleanest
cross-template cell.

### 3. Subject-echo answers

For 7 capital-eligible countries, the capital's first token is the country's
own name token (AD Andorra la Vella, GT, KW, PA, PM, SG, ST). A transplant
that "redirects" to such a donor could be copying the subject token, not
retrieving. **Proposal:** exclude them from test 1 donors and targets and
ledger them. The ISO relation has none.

### 4. Subject span lengths

| Subject tokens | 1 | 2 | 3 | 4+ |
|---|---|---|---|---|
| Capital (197) | 132 | 38 | 16 | 11 |
| ISO (102) | 80 | 17 | 4 | 1 |

**Proposal:** a transplant maps the subject span position by position, so
donor and target have the same subject token count. This keeps the subject
start position identical within each phrasing.

## Proposed populations and split (owner decision)

- **Entity-disjoint holdout for test 3, reserved first.** Taken from the
  joint population, excluding subject-echo countries, by salted SHA-256
  order (`gw-template-factorial/test3-entity-holdout/v1|`). Proposed size
  28 (about one third of 88). These countries are never used in tests 1
  and 2.
- **Test 1 development:** everything else eligible.
  - Capital: 162 targets.
  - ISO 4217: 74 targets. That is still above 60, but test 1 has no
    cohort-size gate.
- **Donors:** 2 per target, chosen by salted hash among development
  countries. Each donor has the same subject length and an accepted
  first-token set disjoint from the target's. For ISO, the donor is from a
  different class.
  - Three capital targets (CD, SJ, VC) have no length-matched donor and are
    ledgered.
  - Pairs: 318 capital, 148 ISO.

## Arms (each (X, Y) pair, L16, as step C's W-subject arm)

1. **Full 3×3 matrix, X→Y:** donor X in Pi, target Y in Pj, all nine (i, j).
   The diagonal is the same-template control.
2. **Same-entity cross-template (X = Y, i ≠ j):** Y's own subject state from
   Pi into Y's Pj prompt. The answer should not move. Any change measures
   the template mismatch alone, with no entity change.
3. **Self-transplant (X = Y, i = j):** must be bit-identical to the natural
   run (integrity, not evidence).
4. **Magnitude control:** cross-template cells repeated with each donor
   position vector rescaled to the receiver's L2 norm at that position and
   layer.
5. **Position control (owner decision, see below).**

## The position control

Within one phrasing the subject start is fixed, so "same template, different
absolute position" cannot be built from the current prompts. Options:

- **(a) Use the geometry already present.** P2↔P3 is cross-template at the
  same position. P1↔{P2, P3} is cross-template at a different position. No
  pure same-template cross-position cell exists, so position and template
  remain partly confounded for P1.
- **(b) A position-shifted variant of each template** with a fixed neutral
  prefix (for example two newline tokens before the sentence). That gives
  same-template, different-position pairs. It needs a natural baseline of
  the variants (new inference: 3 phrasings × the development countries)
  and its own eligibility. The variant is itself a slightly different
  context.
- **(c) Both:** report (a) as the primary reading and (b) as the control.

**Recommendation:** (c), with (b) limited to capital P1 and P2. This is the
smallest set that separates "position moved" from "template changed".

## Measures (per transplant, as r4)

- **redirection:** the greedy first token is in the donor's accepted set;
- **target retention:** the greedy first token is in the target's set;
- donor gain and target loss (nats); exact answer;
- **KL divergence** of the readout distribution to the donor's own natural
  run **in the target phrasing Pj** (the intended output state).

## Reporting (exploratory: no pass threshold, r4)

- The 3×3 redirection matrix per relation, with paired bootstrap 95%
  intervals over targets.
- **Asymmetry:** R(i→j) − R(j→i), paired by (X, Y) pair, for each i < j.
- The cross-minus-diagonal difference, paired.
- The same-entity cross-template movement (arm 2) beside each cell.
- Magnitude-matched minus unmatched, per cross cell.
- Per-country breakdowns and the ledger.

A directional result is reported as an observation for mechanistic
follow-up, not as proof of separate templates (owner, 2026-11-16).

## Cost estimate

About 2,862 capital and 1,332 ISO matrix cells. Add arm 2 (~1,400), arm 3
(~700) and arm 4 (~2,800), giving about 9,100 runs.

At the baseline's rate of about 1.5 s per run, that is roughly 4 h of CPU.
The runs are pausable, and the CPU is shared with larql-50, which has
priority.

## Prerequisites (stage 3, each needs a go-ahead)

1. **The cross-position runner** (r4 integrity section).
   - Subject-span residual replacement at L16 between prompts whose subject
     sits at different absolute positions.
   - K/V rows are recomputed at the target position under its own rotary
     encoding.
   - Qualification against an independent reference projection.
   - The self-transplant must be bit-identical to natural.
   - P2↔P3 transplants need no position change, so they also check the
     runner against the existing same-position path.
2. A seal and admission for test 1, on the BREADCRUMB-2 pattern.
3. If (b) is chosen, the shifted-variant natural baseline.

## Open owner decisions

1. Holdout size (proposed 28 joint countries) and whether it is drawn from
   the joint population only.
2. Whether subject-echo countries are excluded.
3. Length-matched span mapping.
4. Position control: (a), (b) or (c).
5. Donors per target (proposed 2).
6. Go-ahead for stage 3 (runner build and qualification).

## Stage 3 qualification (2026-11-16): QUALIFIED

Record: `output/gw-template-factorial/xpos-qual-02/qualification.json`
(`0f19e56a…`). Run RUN-20261116-093328-01206, result 6265, artifacts
2522–2525.

**Binaries:**

- runner `gwtemplate_xpos_runner` (`e0d1e64c…`);
- spot check `gwtemplate_xpos_spotcheck` (`1df4fa5d…`), a separately
  written reproduction;
- seal: the qualified BREADCRUMB-2 seal binary (`0c99ef50…`).

**What passed:**

- **Template qualification:** 18 target cells and 144 arms, on 3 pairs per
  relation.
  - Natural runs reproduce the admitted baseline hashes.
  - Identity arms are bit-exact.
  - Admission against the seal: 0 failures.
- **Same position:** 1,440 K rows (L ≥ 16) are bit-equal to the donor's;
  V rows are always bit-equal.
- **Cross position:**
  - 1,152 K rows; 0 are equal to the donor's raw rows, as expected.
  - Under an independent numpy RoPE (local θ 1e4; global θ 1e6, linear
    ×8; rotate-half), every un-rotated row equals the donor's: maximum
    relative error 2.2e-7, against a tolerance of 1e-4.
  - The wrong-position power control fails everywhere: minimum error
    3.6e-3.
- **Step C equivalence:** 160 arms (W-subject-L1 and L16, both donors, 40
  targets) reproduce the step C runner bit for bit: readout hashes,
  candidate logits, injected carriers and K/V hashes.
- **Refusals:** 21/21. **Admission attacks:** 10/10. **Spot check:** 4
  targets reproduced, 0 differences.
- **Ledgered attempt:** xpos-qual-01 stopped at a runner format check (it
  required a `sha256:` prefix on declared carriers, which the seal does not
  write). The check was fixed before xpos-qual-02.

## Final intervention plan (built, checked, NOT executed)

`output/gw-template-factorial/test1-plan-01/`:

- `plan.json` `4ec46561…`;
- `seal-plan.json` `6237f4ec…`;
- `ledger.json` `36c8a198…`.

Builder: `scripts/gwtemplate_test1_plan.py`. Runner `--check`: 699 targets,
9,087 arms.

| Relation | Countries | Target cells | Arms |
|---|---|---|---|
| Capital | 159 | 477 | 6,201 |
| ISO 4217 | 74 | 222 | 2,886 |

**Arms per target cell (L16), 13 in all:**

- `identity`;
- `x{1,2}-{P1,P2,P3}`: the 3×3 matrix;
- `self-{Pi≠Pj}`;
- `nm{1,2}-{Pi≠Pj}`.

**Ledgered:** the holdout (28), subject-echo (7), and capital targets short
of donors (CD, SJ, VC).

**Execution (on approval):** `scripts/gwtemplate_test1_run.py bind`, then
`execute`. The steps are: seal → sealed plan → runner → admission →
declared spot check → analysis.

- **Spot-check targets, declared by salted hash:** capital P1 KE, capital P2
  SL, capital P3 AX, ISO P1 IR.
- **Analysis** (`scripts/gwtemplate_test1_analyze.py`, 4 tests):
  - the 3×3 redirect matrix, with a cluster bootstrap over countries;
  - paired asymmetry and cross−diagonal differences;
  - the P2↔P3 primary contrast;
  - the same-entity and magnitude controls;
  - donor gain, target loss, and KL to the intended entity's natural
    readout in the target phrasing.
- **Estimated cost:** about 4 h of CPU, pausable.
