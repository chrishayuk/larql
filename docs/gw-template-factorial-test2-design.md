# GW-TEMPLATE-FACTORIAL test 2: relation switching (design d2)

**Status:** design decided (d2). Engineering and qualification are
authorised. **Test 2 inference is not authorised** and waits for the owner's
execution approval. The 28-country test 3 holdout is used only as an ID list
to exclude, and nothing else about it is read. This file is new; the bound
test 1 design document is not edited.

## d2 decision record (owner, 2026-11-16)

- **Option B:** start layers L1 and L16.
- **Both maps:** the one-token relation word and the equal-length relation
  window.
- **Arms:** S, D1/D2 and E1/E2, plus identity.
- **Donors:** the deterministic two-donor rule (same subject length, the
  four accepted first-token sets pairwise disjoint under both relations).
- **Population:** 59 development countries, 236 target cells, 4,956 arms.
  P1 excluded. The holdout is untouched.
- **Authorised:** engineering and qualification only.
  - The plan builder and analysis go in new files.
  - The qualified runner, seal, spot check and admission are reused
    unchanged.
  - Bind the plan, donors, layers, arm inventory and analysis before
    inference.
  - Adversarial checks: wrong donor relation, wrong source and target
    positions, missing relation-bearing tokens, accidental readout
    replacement.
  - Qualify the L1 and L16 semantics, including carrier and K/V provenance,
    and the exact arm accounting.
- **Outcome classes** r(Y), r′(Y), r(X′), r′(X′) and other are kept
  distinct.
  - **The decisive comparison:** whether D produces r′(Y) rather than
    r′(X′).
  - S and E are reported beside D.
- **Interpretation limits:**
  - a word-only failure is not evidence against relation separability;
  - an L16 failure is not evidence that the relation is not represented;
  - failures are reported as *failure to switch under the specified
    intervention*;
  - D r′(Y) would establish a causal factorisation at that coordinate, not
    an abstract `currency_of` operator.
- **Semantic coverage (owner caveat):**
  - the word map leaves the rest of the target's relation phrase intact;
  - the window map does not remove the relation from earlier residual
    states. At L16, the readout and the other non-window positions have
    already read the target's relation at layers 0–15.
- **Not authorised:** test 3, the shifted-prefix baseline, any held-out
  evaluation and BREADCRUMB-2 confirmation.

**Model-free inputs:**

- `scripts/gwtemplate_test2_feasibility.py` (`e2b7b392…`) →
  `output/gw-template-factorial/test2-feasibility-01.json` (`768a3e47…`);
- the post-hoc test 1 continuous analysis,
  `scripts/gwtemplate_test1_continuous.py` (`08fccfbf…`) →
  `output/gw-template-factorial/test1-continuous-01.json` (`9a1a9ab0…`).

## Background: what test 1 leaves open

Test 1 (run …01208) showed that, at L16, a subject state from P2 or P3
redirects the answer in the other phrasing as well as a same-phrasing donor
does.

**Post-hoc continuous comparisons (owner request, no inference).** Each is a
cross arm minus its same-phrasing diagonal, paired on the same target and
donor, in nats.

| P2↔P3 | Capital P2→P3 | Capital P3→P2 | ISO P2→P3 | ISO P3→P2 |
|---|---|---|---|---|
| donor gain | −0.05 [−0.09, −0.02] | +0.04 [+0.02, +0.08] | −0.01 [−0.01, −0.00] | +0.04 [+0.01, +0.07] |
| KL to intended | +0.04 [+0.01, +0.07] | −0.03 [−0.06, −0.01] | +0.00 [−0.00, +0.00] | −0.02 [−0.04, +0.00] |
| target loss | −0.35 [−0.42, −0.29] | +0.39 [+0.32, +0.46] | −0.15 [−0.25, −0.07] | +0.10 [−0.04, +0.26] |

- The diagonal donor gains are about 18 nats. The medians of the
  donor-gain and KL differences are about 0.
- So the ceiling hides no material compatibility deficit on the donor side.
- There is a small but consistent **donor-phrasing effect**: P3 donors are
  slightly stronger than P2 donors whichever phrasing is the target.
- **Target loss** has the largest structured effect: a row ordering of
  P1 > P3 > P2 in every column.
  - It measures the target's residual answer probability, deep in the
    tail: the target's answer sits about 17 nats below its natural
    log-probability.
  - So it says how completely a donor erases the target, not which answer
    wins.
- P1 cells keep the d2 caveat.

Test 1 tested whether the **input** (the subject state) is compatible. It did
not test whether the **downstream operation** is shared. Test 2 asks whether
the relation can be changed independently while the entity stays fixed.

## Model-free facts that shape the design

### 1. A naive relation transplant is degenerate or impossible

For one country, the capital and ISO prompts in P2 (or P3) share the prefix
"For {X}, the" ("In {X}, the"). They differ only after it.

- **The whole differing suffix, same entity, from layer a:** the prefix
  states are identical under causal attention, so the result would *be* the
  donor's natural run. It switches by construction and shows nothing.
- **Different lengths:** the suffixes differ in length (capital P2 has 4
  tokens after the subject, ISO P2 has 6), so the whole suffix cannot be
  mapped position by position anyway.

### 2. The qualified runner cannot touch the readout

`gwtemplate_xpos_runner` refuses a target span that reaches the readout
position. The readout ("is", the same token in every prompt) keeps the
target's own states at every layer. This is a constraint, but also a useful
one:
- the readout can only learn the new relation by attending to the replaced
  positions;
- the readout state never carries a donor's partially computed answer.

### 3. An equal-length window covers every relation-bearing position

Right-aligned windows ending one position before the readout:

| Phrasing | Capital window | ISO 4217 window | Length |
|---|---|---|---|
| P2 | ", the capital" | "ISO currency code" | 3 |
| P3 | ", the capital city" | "ISO currency code used" | 4 |

For every one of the 59 development countries:
- the window token IDs are identical;
- the window ends just before the readout;
- the relation word is inside the window;
- there are 0 geometry faults.

**Coverage:**
- **ISO → capital target:** the window replaces every post-subject,
  pre-readout position of the capital prompt.
- **Capital → ISO target:** the window replaces the whole ISO relation
  phrase. Only ", the" stays natural, and it comes before the relation.

The **word map** is the single position " capital" ↔ " code". It
distinguishes changing one token's state from changing the relation phrase.

Positions differ by 2 between relations (the readout is at 6 or 8 for a
one-token subject in P2). The runner's cross-position mode, qualified in
stage 3, re-rotates K under the target position's rotary encoding.

### 4. P1 is excluded

In P1 the relation comes **before** the subject. The subject and every later
state have already read it, so a relation-span transplant cannot remove the
target's relation. P1 is ledgered as out of scope for test 2.

## Population (model-free)

| | Countries |
|---|---|
| Joint capital × ISO 4217 | 88 |
| Test 3 holdout removed (never read beyond the ID list) | −28 |
| Capital subject echo removed (SG) | −1 |
| **Development (targets and donors)** | **59** |

- **Donors:** for each target Y, two different-entity donors X′, chosen by
  salted hash (`gw-template-factorial/test2-donors/v1|`). Each has the same
  subject token count as Y. In both phrasings, the four answer sets r(Y),
  r′(Y), r(X′) and r′(X′) are pairwise disjoint first-token sets.
- Every target has at least 3 eligible donors, and no target is ledgered.
- No country has overlapping capital and ISO first tokens.

**Cells:** 59 countries × 2 relations (target r, donor relation r′ = the
other one) × 2 phrasings = **236 target cells**.

## Arms (per target cell: Y, relation r, phrasing p)

Each arm has a map m (window or word) and a start layer a. Within one
phrasing, donor and target spans are mapped position by position.

| Arm | Donor run | Question |
|---|---|---|
| identity | Y, r, p (self, declared identity) | integrity: must be bit-identical |
| **S** | Y, r′, p | does the answer switch relation for a fixed entity? |
| **D1, D2** | X′, r′, p | **the decisive arm**: does the relation switch with the entity kept from the target's subject? |
| E1, E2 | X′, r, p | entity leakage: do the relation positions carry the donor's entity? |

**Why D is decisive.** S alone cannot tell "the window selected relation r′"
from "the window carried the whole answer r′(Y)": the S donor computed
r′(Y), so either reading gives the same token. D separates the two:

| D outcome (greedy first token) | Reading |
|---|---|
| **r′(Y)** | Relation switched, entity read from the target's own subject: **two separately manipulable factors** at this coordinate |
| r′(X′) | The window carried the donor's whole answer (entity and relation): not separable here |
| r(Y) | The window is not causal at this layer. The readout may already have read the relation before layer a |
| r(X′) | Entity leaks, relation does not |
| other | Neither: report the share |

E gives the entity-leakage rate within a relation. It is the baseline for
reading D's r′(X′) share.

## Layers (owner decision)

L16 (r4) was chosen as the subject-state coordinate, and r4 says it is not
where the relation is assumed to live. The readout's states at layers below
a are natural and have already attended to the target's relation. So a
failure at L16 alone cannot tell "the relation is not separable" from "the
relation was read earlier".

| Option | Layers a | Arms | Estimated time at test 1's rate |
|---|---|---|---|
| A | 16 | 2,596 | ~1.0 h |
| **B (recommended)** | 1 (positive control) and 16 | 4,956 | ~1.8 h |
| C | 1, 8, 12, 16, 20 (descriptive profile) | 12,036 | ~4.4 h |

- **The a = 1 positive control:** the window takes the donor's states from
  layer 0 on. The target's layer-0 key/value rows stay natural, so it is
  close to, but not exactly, a prompt substitution. If S fails at a = 1,
  the window misses relation-bearing positions and the design is wrong.
  Read nothing else until that is fixed.
- **Option C** is reported as a curve. No layer is selected from it.

## Measures (per arm)

- **Outcome class:** r(Y), r′(Y), r(X′), r′(X′) or other, by greedy first
  token in the accepted sets of the admitted baseline in phrasing p.
- **For each of the four answers:** the best accepted log-probability minus
  its value in the target's natural run, in nats.
- **KL to two references,** both over a union candidate set (capital ∪ ISO):
  - the natural readout of (Y, r′, p), the separable prediction;
  - the natural readout of (X′, r′, p), whole-answer carriage.

## Reporting (exploratory, no pass threshold)

Per relation direction (ISO → capital target, capital → ISO target), per
phrasing, map and layer:
- outcome-class shares for S, D and E, with a 95% cluster bootstrap over
  target countries (10,000 resamples, a seed fixed before execution);
- D r′(Y) minus D r′(X′), paired;
- S r′(Y) minus D r′(Y), paired: the part of S that needs the target's
  entity;
- window minus word, paired: one token versus the phrase.

## Execution path (each step needs a go-ahead)

1. **Plan builder and analysis, in new files.** The plan is data only:
   - token runs;
   - spans;
   - a union candidate set;
   - the existing runner, spot check, seal and admission, all unchanged.

   The analysis gets synthetic tests, written before execution.
2. A binding step like test 1's: the qualified-runner hashes, the plan
   rebuilt byte-identical, `--check`, and the tests.
3. Execution: sealed, admitted, spot-checked and archived as test 1 was.

**Unchanged and not authorised:** the shifted-prefix position control,
test 3 and operator fitting, BREADCRUMB-2 confirmation, and any use of the
holdout.

## d1 open decisions (resolved in d2 above)

Layer option B; both maps; E arms kept; two donors as proposed; P1 out of
scope.

## Engineering (d2, new files only)

| File | Role |
|---|---|
| `scripts/gwtemplate_test2_feasibility.py` | Development population, windows and the donor rule (model-free) |
| `scripts/gwtemplate_test2_plan.py` | The plan builder: 21 arms per cell, union candidate set, seal plan, ledger |
| `scripts/gwtemplate_test2_audit.py` | An independent semantic audit that shares no code with the builder. It checks donor relation and entity per arm class, window coverage of every relation-bearing position, the exact relation word, readout exclusion, layers, holdout, P1, donors and accounting |
| `scripts/test_gwtemplate_test2_audit.py` | 19 adversarial tests: each attack must be detected |
| `scripts/gwtemplate_test2_analyze.py` + tests | Outcome classes, lp_rel, KL to the separable and carried references, the decisive, S−D and window−word contrasts |
| `scripts/gwtemplate_test2_qualify.py` | Qualification on non-population countries with the unchanged stage 3 executables |
| `scripts/gwtemplate_test2_run.py` + tests | Bind (fail-closed gates) and, after approval, execute |

**Reviewed plan:** `output/gw-template-factorial/test2-plan-01/`:
- `plan.json` `bdb64303…`;
- `seal-plan.json` `08e63564…`;
- `ledger.json` `442205bc…`.

It has 236 cells and 4,956 arms (21 per cell), with 236 runs, all sealed.
The runner's `--check` accepts it.

## Qualification (2026-11-16): QUALIFIED

Record: `output/gw-template-factorial/test2-qual-02/qualification.json`
(`3be9dfbc…`), harness `38c8ef90…`.

**No test 2 inference.** The model ran only on 8 qualification cells for
countries outside both the development population and the holdout:

- HU (donors PL, RO);
- AT (donors MX, CO).

There were 168 arms: every arm type at L1 and L16, built by the plan
builder's own `cell_arms`. Their readouts are integrity evidence and are not
analysed.

| Phase | Result |
|---|---|
| Executables | Runner, spot check, seal, admission and sources equal stage 3 xpos-qual-02's |
| Seal, then runner | 24 runs sealed before the runner; `--check` passed; 8 targets and 168 arms ran |
| Admission (independent) | 168/168 arms admitted. This covers carrier provenance against the seal, natural K/V below the start layer (layer 0 for L1), donor K/V, the replacement counts and identity bit-exactness |
| Intervention semantics | The readout is never injected. L1 arms inject at layers 0–33 and L16 arms at 15–33. Same-position (E, identity) K rows equal the donor's: 4,176/4,176. Cross-position (S, D, shifted by 2) K rows equal it: 0/5,508 |
| RoPE (independent numpy) | 9,684 K rows, maximum relative error 1.8e-7; power control minimum 4.0e-3 on 5,508 rows |
| Plan audit | The full plan passes |
| Audit attacks | 19/19 detected, including wrong donor relation and entity, wrong source and target positions, missing relation-bearing tokens in the target and in the source, readout replacement, wrong layer, mode, extra or dropped arm, holdout or P1 run, donors and union candidates |
| Runner refusals | 10/10: wrong source and target positions, readout replacement, a shortened span, wrong donor relation with stale IDs, misdeclared identity, an out-of-range layer, a corrupted declared carrier, a wrong baseline hash and an existing output |
| Admission attacks | 10/10 rejected, including an altered layer-0 K/V row of an L1 arm and a wrong donor recorded |
| Spot check | 3 targets reproduced, 0 differences |
| Accounting | 236 cells and 4,956 arms. Families: identity 236, S 944, D 1,888, E 1,888. Layers: L1 2,360, L16 2,596 (including identity). Maps: window 2,360, word 2,360 |

**Failed attempt, ledgered:** `test2-qual-01` stopped after the seal, runner
and admission phases because of a harness bug: `cwd` was passed twice when
launching the audit tests. No record was written. That directory is kept.
The fix changed only how the audit tests are launched. `test2-qual-02` is a
complete rerun.
