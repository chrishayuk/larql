# GW-COMPRESS-1 CP-3a: single-layer clamp, development only (PROPOSAL, not approved, not run)

**Status:** proposed with the band-runner qualification (`compress1-band-qual-01`), 2026-11-20. It needs a separate execution GO. Nothing here has been run.

## Question

If the constructed relation state is injected at **one** post-FFN carrier layer *l*, at the relation-window positions only, and the rest of the transformer computes naturally, does the readout switch from the capital to the target's own currency code?

A positive result at *l* would mean a single injected state at that boundary is **sufficient** for this intervention. It would not identify an independently executable relation operator, and it would not mean any computation is saved.

## Design

| Item | Value |
|---|---|
| Runner | `gwcompress_band_runner`, as qualified (with `propagation_check` on) |
| Population | the 20 development-validation countries only. No Test 3 holdout country (built-in refusal), no fit country as a target |
| Direction | capital→currency only |
| Phrasings | P2 and P3 (40 target cells) |
| Vectors | the existing Stage 2 vectors (store `test3-stage2-02`), restricted to one layer. **No new fitting or construction** |
| Arms per cell | C2, C1 and S (as reference) at single carrier layers *l* ∈ {0, 2, 4, 6, 8, 12, 16}: 21 arms per cell, 840 in all |
| Controls | ID at *l* = 4 per cell (40 arms); natural replay per cell |
| Full-clamp anchors | Stage 2 L1 records (C1, C2, S), reused bit-exactly and not re-run |
| Cost | about 880 arms plus a fixpoint replay for each, roughly 30 min |

## Analysis (frozen before execution)

- **Metrics:** the Stage 2 `per_arm` metrics, unchanged: outcome order, switch margin, KL to the separable reference, and B3. Plus the record's `above_band_changed` count, as propagation evidence.
- **Per (kind, layer):** the switching share, with a cluster bootstrap over targets (seed 20261118, 10,000 resamples), pooled and per phrasing.
- **Descriptive reading,** using the Stage 2 switching gates: "single-layer sufficient at *l*" if the pooled lower 95% bound is ≥ 0.80 and each phrasing is ≥ 0.60.
- **B3 is descriptive only.** The maximum-class guard has not been drafted or frozen yet.
- **This is development evidence.** It selects nothing for a claim. Confirmation needs the new relation pair already decided (GW-COMPRESS-1 §2), under its own protocol.

## What it can and cannot say

| Outcome | Reading |
|---|---|
| C2 switches at some early *l* | One constructed state at that boundary suffices. Next step: a band search and the position axis (B), then confirmation on the new relation pair |
| Switching only with the full clamp | The effect needs a supplied trajectory; the "operator" is distributed in time. A valid negative |
| Early *l* works but late *l* does not | A causal entry boundary for this intervention, not where the relation is stored |
| C1 and C2 differ by layer | Descriptive only, on 20 countries |

**Not authorised:** the Test 3 holdout, any new relation pair, C3, weight or neuron edits, and timing or skipped-computation claims.
