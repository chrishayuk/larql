# GW-COMPRESS-1: how small is the relation-switching intervention? (model-free design draft)

**Status:** DESIGN DRAFT r2, written under the owner's GO of 2026-11-20 for a model-free design.

**Owner decisions (r2):**
- Confirmation uses a **new relation pair**.
- Mean-bias tolerance: +0.1 nats.
- Prefix, band and single-layer clamps are prioritised over suffix sweeps. Their engineering and qualification may start **after Stage 4 execution**.
- **No compression inference is authorised.**
- No model has been run for it.
- Nothing is frozen or registered.
- Every execution stage needs its own GO.

**Separation:**
- This programme never reads, captures or evaluates the Test 3 Stage 4 holdout.
- Its development and selection evidence stay entirely separate from the Test 3 holdout and do not influence it.
- Test 3 records are not modified.

## 1. Guiding question

> **How much of the original transformer computation can we remove while still performing the relation correctly?**

Test 3 showed *reusable relational behaviour*: a constructed state (C1 or C2) switches capital→currency on entities that did not contribute to its construction. It did not show a *reusable relational computation*. The current intervention is:

| | Current (Test 3 C1/C2) |
|---|---|
| Layers | 34 (every post-FFN carrier, layers 0..33) |
| Positions | 3 (P2) or 4 (P3) window slots |
| Dimensions | 2,560 per vector |
| Size per relation and phrasing | 34 × 4 × 2,560 × 4 B ≈ 1.39 MB (P3) |
| Compute saved | none measured (the runner still computes the replaced positions) |

**The target:** the smallest (layers × positions × rank) intervention that keeps the switch and does not worsen population bias. Then measure whether the computation it stands in for can actually be skipped.

## 2. Populations and information rule

- **Construction:** the 39-country Test 3 fit set, which uses only the qualified Stage 1b capture.
- **Selection:** the 20 development-validation countries.
- **Confirmation:** a **new relation pair** (owner decision), with its own natural baseline, capture and entity split. It never uses the Test 3 holdout.
- **Reference point:** every compressed arm is compared with full C1/C2 (Stage 2 outputs) on the same cells. The full-intervention numbers are re-used bit-exactly, never re-run.

## 3. Axes (each is one-dimensional first; combine only what survives)

**A. Layers (where is the switch established?)**
- **Correction (owner review, 2026-11-20):** L1 succeeds and L16 largely fails. That locates an *intervention-effectiveness boundary* for full-window replacement, and nothing more. Before L16, the readout and non-window positions have already been shaped by the original relation, so the contrast does not show where the relation switch is written or stored.
- *A1, suffix clamps* (runner-supported now): start layer a ∈ {1, 2, 3, 4, 6, 8, 12}, with replacement from a−1 to 33. These are lower priority: a suffix clamp supplies a whole successful trajectory, and does not test whether a single internal state is sufficient.
- *A2, prefix and band clamps* (**priority**; needs a runner extension and requalification, which is separate from the Test 3 runners and bindings): replace only layers [0, k] or a band [i, j], and let the model compute the rest. A2 is the decisive test of "a boundary state suffices". With A1 alone, every layer after a is still clamped.
- *A3, single layer* (**priority**, same extension): one layer l, every window slot. This is the closest test of whether one internal representation carries enough for the rest of the model to perform the relation.

**B. Positions (which tokens carry the relation?)**
- Contiguous window subsets: the last slot only; the relation-word slot (" capital" / " code") only; the last two slots; the full window. Runner-supported, since a span may be any contiguous subset of the window.

**C. Dimensions (how low-rank is the relation displacement?)**
- From the fit set only, per (layer, slot): Δ = h(e, r', p) − h(e, r, p) over e ∈ F, and a PCA basis U_k.
- *C2-rank-k:* h(Y, r, p) + U_k U_kᵀ mean(Δ).
- *C1-subspace-k:* h(Y, r, p) + U_k U_kᵀ (C1 − h(Y, r, p)).
- k ∈ {1, 2, 4, 8, 16, 64}, vectors computed offline. Runner-supported, but it needs a builder extension, qualified like C2AB (bit-exact preservation of v1 kinds).

**D. Computation removal (the step that connects to LARQL's goals)**
- Under the current clamp, the model's own computation at the replaced positions is unused at every clamped layer: the residual there is supplied. Only K/V are recomputed from it. So the first measurable saving is to skip the FFN and attention at clamped positions and layers while still producing K/V.
- *D1:* a runner mode that does this, qualified to be bit-identical in output to the current runner on the Test 3 development arms.
- *D2:* wall-time and FLOP accounting per arm. The skipped work is (clamped layers × clamped positions). Reported against a natural run, with variance discipline (repeats, an identity control).
- Not claimed: savings at the readout position, or a sublinear model. D measures only what the compact state actually replaces.
- A compact state in *storage* does not imply cheaper *execution*. A precomputed state injected across 34 layers can still require almost the whole transformer. Only D1 and measured wall time establish an inference benefit.

**E. Relation-state library prototype (after A–C)**
- Precompute the selected compact state per relation and phrasing, store it as a hashed artifact, and load it in place of donor runs or captures. Report its size against the 1.39 MB baseline, and check that it is independent of the entity: one state for all targets.

## 4. Metrics and selection (fixed before any GO)

Per compressed arm, on the validation targets:
- **Retention:** switching share (Axis A of Stage 2) relative to full C2, and the switch margin relative to full C2.
- **Bias:** B3 mean within **+0.1 nats of full C2** (owner-approved, 2026-11-20).
- **Maximum-class bias:** reported separately, with its own non-worsening guard, specified independently and frozen before any compression inference. It is still to be drafted.
- **Size:** parameters = layers × positions × rank × (2,560 for the basis, amortised) + coefficients.
- **Frontier:** the Pareto set of (size, retention). Chosen candidate: the smallest arm whose switching lower 95% bound is ≥ 0.80, whose phrasings are each ≥ 0.60, and whose bias is not worse than full C2. These are the Stage 2 gates, reused.
- Capital→currency is primary; currency→capital is descriptive, given its standing B3 failure.

## 5. Stages and costs (estimates at about 1.1 s per arm)

| Stage | Work | Arms | Runner change |
|---|---|---|---|
| CP-1 | A1 × B on 236 development cells | ~236 × 7 × 4 ≈ 6,600 (about 2 h); can be cut to validation and L1 slots | none |
| CP-2 | C (rank) at the best CP-1 layers and positions | ~236 × 6 × 2 ≈ 2,800 | builder extension |
| CP-3 | A2/A3 prefix, band and single-layer | ~236 × 10 | runner extension and requalification |
| CP-4 | D1/D2 computation skipping and timing | timing runs | runner mode and requalification |
| CP-5 | E library prototype plus a confirmation population | — | — |

## 6. What would change the programme

- **Compressible:** if a single boundary layer, one or two positions and rank ≤ 8 retain the switch, the relation is plausibly a compact, re-usable control signal. That would be the first candidate for (a) a cached library state, (b) remote supply through LARQL's expert infrastructure, and (c) a low-rank weight edit checked through VLP.
- **Not compressible:** if switching needs most layers and full rank, then the "operator" is distributed. Externalising it would save no computation. That is a valid negative, and it redirects effort to the representation library rather than to execution savings.
- **Either way:** multi-hop composition, neuron-level mapping (NEURON-001) and weight edits are later, separate programmes. Success here establishes none of them.

## 7. Open decisions for the owner

1. Decided: a new relation pair; +0.1 nats; the runner extension after Stage 4.
2. Still open:
   - which new relation pair;
   - the maximum-class guard (to be frozen before inference).
