# Test 3 amendment draft: C2A/C2B membership-sensitivity controls for C2

**Status:** DRAFT. This is a model-free design, written under the owner's authorisation of 2026-11-19 ("authorise a model-free design draft for C2A/C2B; do not execute that amendment or modify the already bound Stage 2 plan"). Nothing here has been built, bound, registered or run. It changes nothing in the Stage 2 binding `8d53292a…` (run `RUN-20261119-002125-01222`).

**Timing:** this draft was written while Stage 2 was executing and before any Stage 2 output was read. The draft is therefore blind to Stage 2's C2 results. If the owner amends it after seeing those results, the record must say so.

## 1. Purpose

Under the Stage 2 analysis (§5, §8), C2 can never pass Axis B: B2 (membership sensitivity) needs the C1A/C1B-style half-population arms, and C2 has none. Its verdict is therefore at best `incomplete: B2 not measured`. This amendment would add the two arms that let C2's B2 be measured, using the B2 estimand and gate that are already frozen. It defines no new estimand and no new threshold.

## 2. Candidates

The halves F_A and F_B are the existing salted fit halves (salt `gw-template-factorial/test3-fit-halves/v1|`, sizes 19 and 20). They are already bound in Stage 2 and must be re-derived and checked, not re-chosen.

- **C2A** = h(Y, r, p) + mean_{F_A∖Y} h(e, r', p) − mean_{F_A∖Y} h(e, r, p)
- **C2B** = the same with F_B.

**Matched halves:** the plus and minus terms always use the **same** half. A displacement built with plus over A and minus over B would mix membership with a cross-half bias, so it is not allowed.

**Numerics:** the same as C2. The own term is in float64, then plus (mean_plus − mean_minus), with members sorted and a single cast to f32. This keeps C2A and C2B on the same arithmetic path as the C2 arm they control.

## 3. Estimand and gate (unchanged from Stage 2 §5)

Per target cell and layer, from the C2A and C2B arms of that cell:
- **A-classes and B-classes:** defined exactly as in §5 (the distinct r'-tokens of F_A∖Y and F_B∖Y, excluding r(Y), r'(Y) and shared tokens).
- **d_A** = mean over A-classes of [lp_C2A(c) − lp_C2B(c)].
- **d_B** = mean over B-classes of [lp_C2B(c) − lp_C2A(c)].
- **M_C2** = (d_A + d_B) / 2.
- **Missing rule:** the same; the cell is excluded and counted.
- **Interval:** the same cluster bootstrap over target countries (seed 20261118, 10,000 resamples).
- **Gate:** the whole 95% interval within [−0.5, +0.5] nats, on the 20 development-validation countries at L1.

These classes are identical to C1's B2 classes, since both depend only on the halves. That allows a descriptive side-by-side of M_C1 and M_C2, which is not a gate.

**Combination with Stage 2 (to be frozen with the amendment):** C2's final Stage 2 Axis-B verdict is updated **only** in one case:
- Stage 2 reported `incomplete: B2 not measured`, meaning every measured C2 gate passed;
- and this amendment admits cleanly.

The verdict then becomes:
- `pass` if B2 passes;
- `axis B fail (B2)` if it does not.

In every other case, the Stage 2 verdict stands unchanged and this amendment is reported descriptively.

## 4. Inventory (proposal; owner to choose)

Per cell, 236 development cells, window map:

| Arm | Purpose |
|---|---|
| `ID-window-L1` | identity integrity (must be bit-identical) |
| `C2-window-L1` | **replication anchor:** must equal Stage 2's C2-window-L1 `next_logit_sha256` bit-exactly |
| `C2A-window-L1`, `C2B-window-L1` | the B2 pair (primary) |
| *(option)* `C2A-window-L16`, `C2B-window-L16` | descriptive, for parity with C1A/C1B at L16 |

The options, with time estimated at Stage 2's per-arm rate of about 1.68 s/arm, before contention:
- **L1 only:** 944 arms, about 26 min.
- **With L16:** 1,416 arms, about 40 min.

The L16 pair is optional, because Stage 2 treats L16 as descriptive.

The vector count is driven by C2A/C2B at L1: 34 layers × (3 or 4) slots per arm.

## 5. What changes in qualified code (requires requalification)

Both qualified Python files are kind-gated, so the new kinds cannot be expressed without editing them:

1. **Builder** `gwtemplate_test3_candidates.py` (qualified 705a2198): add `C2A`/`C2B` to `candidate()`, taking members from `halves(fit)` minus Y. The recipe roles stay own/plus/minus.
2. **Admission checker** `gwtemplate_test3_derived_admit.py` (qualified 5ea19521):
   - add `C2A`/`C2B` to `ROLES` with the C2 pattern;
   - add them to the membership rule, which requires plus and minus to be the same half minus Y, re-derived independently from the salt;
   - add them to `recompute()` on the C2 path.
3. **Runner:** expected to be unchanged, because it executes vectors from the hashed store by arm. A grep of the runner source on 2026-11-19 found no reference to recipe kinds. This must be confirmed by `--check` on the amendment plan before binding.

Disguising C2A as kind `C2` with half membership would need no code change, but it is **rejected**. It would make the recipe kind ambiguous and bypass the information-rule checks.

**Requalification, in a fresh directory:**
- the existing builder and admission tests still pass;
- new synthetic tests for C2A/C2B;
- independent recompute agreement on a sample;
- proof that the edited builder reproduces every existing Stage 2 C2/C1A/C1B vector hash bit-exactly, so the edit does not drift.

The new builder and admission hashes would be recorded as a new qualification and would not replace the Stage 2 one.

## 6. Procedure (if approved later)

1. Freeze this document with a hash.
2. Requalify (§5).
3. Build a fresh plan and binding in a new directory.
4. Run the independent audit, including the half re-derivation and the matched-half rule.
5. Register as a new run under `gw-template-factorial` before execution.
6. Execute on mains power.
7. Run the integrity checks: identity 236, natural 236 against Test 2, and C2 replication 236 against Stage 2.
8. Run the bound analysis, then archive and register.

**Information boundary:**
- no holdout capture, label or evaluation;
- no C3;
- no new layers beyond L1 (and optionally L16);
- validation targets used only for the gate, as in Stage 2.

## 7. Open decisions for the owner

- L1 only, or L1 plus L16 (§4).
- Whether the combination rule in §3 is acceptable as written.
- Whether to run before or after the Stage 2 report is reviewed. The estimand is fixed either way, but running after the review should be recorded as not blind to C2's Stage 2 outcome.
