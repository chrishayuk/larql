# Test 3 amendment C2AB-1: C2A/C2B membership-sensitivity controls for C2 (frozen before execution)

**Status:** owner GO 2026-11-19 (Stage 2 review), "L1 only (944 arms)". This document supersedes the draft `gw-template-factorial-test3-c2ab-amendment-draft.md` (registry artifact 2651), which is kept unchanged. It is hashed into its own binding before any amendment arm executes.

**Not blind.** This document was frozen after the Stage 2 results had been read. The estimand, gate, bootstrap and classes are Stage 2's, unchanged, and were fixed before Stage 2 ran. Nothing below was chosen from Stage 2 outcomes.

**Preserved unchanged:** the Stage 2 binding `8d53292a…`, run `RUN-20261119-002125-01222`, results 6282–6286 and write-up v9.

## 1. Scope

The amendment may only complete the missing B2 verdict for C2. It does not alter:
- any Stage 2 outcome, switching result or B3 score;
- any threshold;
- any C1 verdict.

Population: the 39-country fit set and the 20 development-validation countries (Stage 2's split). There is:
- no access to the 28-country final holdout;
- no C3;
- no layer other than L1;
- no new candidate family;
- no neuron work.

## 2. Arms (L1 only, window map, 236 development cells, 944 arms)

| Arm | Vectors (layers 0..33, every window slot) | Role |
|---|---|---|
| `ID-window-L1` | Y's own r window | identity integrity (bit-identical) |
| `C2-window-L1` | v1 C2, built by v1 code | replication anchor: `next_logit_sha256` must equal Stage 2's C2-window-L1 in all 236 cells |
| `C2A-window-L1` | h(Y,r,p) + mean_{F_A∖Y} h(e,r',p) − mean_{F_A∖Y} h(e,r,p) | B2 pair |
| `C2B-window-L1` | the same with F_B | B2 pair |

**Halves:** F_A and F_B are Stage 2's salted fit halves (salt `gw-template-factorial/test3-fit-halves/v1|`, sizes 19 and 20). The plus and minus terms use the same half. The numerics are v1 C2's.

## 3. Code (qualified separately; the v1 files are unchanged)

**Builder:** `gwtemplate_test3_candidates_c2ab.py`, a subclass of the v1 builder.
- It adds C2A and C2B, with the formula tag `test3-candidates-c2ab/v1`.
- Every other kind delegates to v1.

**Admission:** `gwtemplate_test3_derived_admit_c2ab.py`, which wraps v1 admission.
- C2A/C2B get v1's C2 checks.
- They also get the matched-half rule and the kind and formula-tag checks.
- The halves are re-derived independently.

**Qualification:** `test3-c2ab-qual-01/qualification.json`, status qualified, with these gates:
- **QA:** the v1 builder tests, the Stage 2 analysis tests and the new synthetic tests (12) all pass.
- **QB:** all 378,308 Stage 2 vector references are rebuilt bit-exactly by the extended builder, every kind, including C2, C1A and C1B (43,778 each).
- **QC:** the extended admission matches v1's exactly on the Stage 2 outputs (0 failures).
- **QD:** real-data C2A/C2B admit and recompute cleanly.
- **QE:** six planted defects are all rejected.

**Runner:** the qualified derived runner, unchanged (binary e240c6a5).

## 4. Analysis (the frozen Stage 2 §5 estimand, applied to C2A/C2B)

Per target cell (Y, r, p) at L1, from that cell's C2A and C2B arms:
- **A-classes:** the distinct r'-tokens of F_A∖Y, minus the r'-tokens of F_B∖Y, minus {r(Y), r'(Y)}. B-classes are defined symmetrically. The classes come from the Stage 2 `Classes` (59 development countries, the baseline plan's accepted first tokens).
- d_A = mean over A-classes of [lp_C2A(c) − lp_C2B(c)].
- d_B = mean over B-classes of [lp_C2B(c) − lp_C2A(c)].
- **M_C2 = (d_A + d_B) / 2.** A cell missing either class set is excluded and counted.
- **Interval:** a cluster bootstrap over target countries using Stage 2's `boot_mean` (10,000 resamples, percentile 95%).
  - The generator is `numpy.random.default_rng(20261118)`.
  - Its draws are consumed in this fixed order: for relation in (capital, currency_code_iso4217), for phrasing in (P2+P3, P2, P3), for population in (validation, fit), M, then d_A, then d_B.
- **Gate:** the whole 95% interval of M_C2 for validation targets, L1, pooled P2+P3, inside [−0.5, +0.5] nats.

**Estimand cross-check (pre-registered integrity gate):** the amendment's M function, applied to Stage 2's own C1A/C1B arms, must reproduce every Stage 2 `b2_cells` M (layer 1) exactly. That is 236 cells, the missing cells included. This shows the reimplementation is the frozen estimand.

## 5. Verdict rule (fixed here)

| Stage 2 verdict | Amendment result | Final C2 verdict |
|---|---|---|
| C2 capital→currency: `incomplete: B2 not measured` | B2 interval inside ±0.5 | `pass` |
| C2 capital→currency: `incomplete: B2 not measured` | otherwise | `axis B fail: b2_pass` |
| C2 currency→capital: `axis B fail: b3_mean_pass, b3_max_pass` | any | unchanged (B3 fail); M_C2 reported descriptively |

This rule applies only if the amendment is admitted, meaning every integrity gate in §6 passes. Otherwise C2 capital→currency stays `incomplete`, and the failure is recorded.

## 6. Integrity (fail closed)

Before binding:
- the qualified identities: the runner, the v1 builder and admission (Stage 2 qualified), the c2ab builder and admission (C2AB qualification), and the capture manifest;
- the tests.

After building:
- `--check`;
- the independent amendment audit (inventory, recipes, matched halves, no validation or holdout aggregate member, no candidate reads h(Y, r', p));
- an independent recompute of every vector;
- the estimand cross-check (§4).

After execution:
- the audit with outputs;
- identity 236/236;
- natural readouts equal Test 2's, 236/236;
- C2 replication equals Stage 2's, 236/236.

## 7. Recorded observations (not gates; from the owner's Stage 2 review)

- **The natural donor shares the bias.** C0 shows much of the currency→capital B3 excess (0.97 / 1.40 nats). This is a mechanistic observation, not grounds for changing the gate.
- **C2's mean B3 excess** in currency→capital is about two-thirds of C0's (0.63 vs 0.97), not half.
- **B2 cancels uniform shifts.** The B2 estimand cancels a uniform shift between the two means: C1's halves differ by about 0.65 nats overall. B2 measures a membership preference, not overall representational equivalence.
- **B3 is signed and one-sided.** It limits positive excess only. Suppressing other entities' answers, which shows up as a negative excess, and other distributional distortions are not measured by it.

Neither point reopens the current gates.
