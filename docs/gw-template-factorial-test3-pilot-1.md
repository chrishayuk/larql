# TEST3-PILOT-1: exploratory C1/C2 feasibility pilot (frozen before execution)

**Status:** owner instruction 2026-11-19. This is an **exploratory feasibility pilot**: no gates, no selection, no generalisation claim. It is hashed into its own binding before any arm executes.

The full Stage 2 plan (`test3-stage2-02`, binding `8d53292a…`, run `RUN-20261119-002125-01222`) stays bound, registered and unexecuted, and nothing here changes it. No pilot outcome may change the C1/C2 recipes, thresholds or the Stage 2 analysis rules.

## Population

- **Countries:** six, taken from the 39-country fit set (split salt `gw-template-factorial/test3-fitval/v1|`). They are the first six in the order of sha256(`gw-template-factorial/test3-pilot-1/v1|` + ISO2): **BA, DK, EC, FJ, JM, US**.
- **Not read:** the 20 development-validation countries and the 28-country holdout. No capture, label or answer class of theirs is read.
- **Selection is not independence:** all six countries contributed to the fit-set means of the *other* targets. For their own targets the leave-one-out rule applies (F∖Y). So a success is a feasibility signal, not evidence of generalisation.

## Arms

24 cells (6 countries × 2 relations × 2 phrasings), L1 only, window map. Six arms per cell, 144 arms in total:

| Arm | Vectors (layers 0..33, every window slot) |
|---|---|
| `ID-window-L1` | Y's own r window (identity; must be bit-identical) |
| `C0-D1-L1` | the C0 donor's r' window (see the donor rule) |
| `S-window-L1` | Y's own r' window |
| `C1-window-L1` | mean over F∖Y of h(e, r', p) |
| `C2-window-L1` | h(Y, r, p) + mean_F∖Y h(e, r', p) − mean_F∖Y h(e, r, p) |
| `C1E-window-L1` | mean over F∖Y of h(e, r, p), into Y's r prompt |

The vectors come from the qualified builder (`gwtemplate_test3_candidates.py`, unchanged), the qualified Stage 1b capture and the qualified derived runner.

**C0 donor rule** (fixed before execution, outcome-blind): the C0 donor is the first of the target's Test 2 donors (D1, D2) that is in the fit set. Five of the six countries use D1. FJ's D1 (AR) is a validation country, so FJ uses D2 (CH). The arm keeps the name `C0-D1-L1`, and its record names the donor and its Test 2 index.

## Integrity (fail closed)

- Qualified hashes for the runner, builder, admission checker and capture manifest.
- `--check`.
- The independent pilot audit: inventory, recipes, membership, donor rule, and no validation or holdout input.
- Independent admission, before and after execution.
- An independent recompute of every vector.
- Identity 24/24.
- Natural readouts equal Test 2's natural hashes, 24/24.
- Every C0 and S arm equals its Test 2 arm's `next_logit_sha256` (48/48; FJ's C0 is compared with Test 2's D2).

## Reported (descriptive only)

Per kind × direction × phrasing, and per cell:
- **Outcome counts:** r(Y), r'(Y), other-country r', other-country r, and the decoded code_like / function_or_punct / word.
- **Switch margin:** lp(r'(Y)) − lp(r(Y)).
- **KL to the separable reference** natural(Y, r', p). For C1E, KL to the target's own natural run.
- **Population bias:** the mean excess over the reference across other-country classes, and the most-promoted classes.
  - The classes are the 39 fit countries' answer tokens, excluding r(Y) and r'(Y).
  - C1E uses r classes.
- **For C0:** whether the donor's answer is top-1.
- **C2's B2 is not measured** (no halves).

No validation-selection threshold is applied and no interval is used as a gate.

**Owner's reading guide:**
1. Does C1 or C2 produce the target-specific switched answer at all?
2. Are their switch margins remotely comparable to C0?
3. Is there pathological output or strong population-associated bias?

If both fail, that is a diagnostic. It does not show the decomposition is impossible.
