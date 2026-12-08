# GW-COMPRESS-1 CP3a: single-layer screen, protocol (FROZEN before execution)

**Status:** frozen 2026-11-20 under the owner's GO for CP3a. It is bound by hash in `output/gw-template-factorial/compress1-cp3a-01/binding.json` and registered before any model run.

This is **exploratory layer screening on development-validation countries**, not independent confirmation. A layer that looks promising here is exploratory. Any claim needs future confirmation on genuinely new evaluation data, namely the new relation pair.

## Question

Inject the constructed relation state once, at a single post-FFN carrier layer *l*, at the relation-window positions, and let the remaining layers compute naturally. Does the readout switch from the country's capital to its own currency code?

## Frozen inputs

| Item | Value |
|---|---|
| Runner | `gwcompress_band_runner`, binary `3ac83622…`, source `e8f7de1c…`, qualified in `compress1-band-qual-02` (result 6302); `propagation_check` on |
| Population | the 20 development-validation countries of the frozen Test 3 fit/validation split. The spent 28-country holdout is refused by the runner's built-in list and the plan's holdout list |
| Direction and phrasings | capital→currency; P2 and P3, 40 target cells |
| Layers | single carrier *l* ∈ {0, 2, 4, 6, 8, 12, 16}; arm `{kind}-carrier-L{l}` has `from_layer = l+1` and `to_layer = l` |
| Arms per cell | C2, C1 and S at each layer (21), plus an identity control `ID-carrier-L4` (1). In all, 840 candidate arms and 40 identity arms |
| Vectors | the Stage 2 (`test3-stage2-02`) C2, C1, S and ID vectors at layer *l*, copied bit for bit into a compact store. No recipe change, no fitting |
| Full-clamp reference | the Stage 2 L1 validation groups for C1, C2 and S, copied from `report.json`, not re-run |
| Separable reference | the Stage 2 natural readout of the same country's currency question, reused. The CP3a capital natural readouts must equal Stage 2's |

## Integrity gates (fail closed; no analysis unless all pass)

1. **Binding:** every bound file's hash is unchanged at execution. Runner and source identities equal the qualified ones, and the qualification status is `qualified`.
2. **Before the run:** runner `--check` passes, independent band admission (v1 recipe checker) has 0 failures, and numpy recomputation succeeds for every stored vector.
3. **Spent-holdout refusal:** a plan copy with a spent-holdout country is refused by `--check` (built-in list).
4. **The run:** both shards complete; manifests carry the bound executable hash; continuous power guard (pause on battery).
5. **After the run:** admission has 0 failures. That covers recorded vector and recipe hashes; natural span carriers equal the capture; below-band carriers are natural; the in-band carrier is the injected vector; a bit-exact propagation fixed point; and identity.
6. **Identity and natural readouts:** identity is bit-exact in 40/40 arms, and capital natural readouts equal Stage 2 in 40/40 cells.
7. **Coverage:** exact (replacements = firings = span length) in 880/880 arms.
8. **Test 3 records unchanged:** the Stage 2 binding and report, the Stage 4 binding and holdout-spent marker, the C2AB binding and the qualification record hash the same before and after.

## Analysis (frozen)

- **Per-arm metrics:** the Test 3 Stage 2 `per_arm`, unchanged:
  - outcome classification (r(Y), r′(Y), other-country r′, other-country r, code-like, function/punctuation, word);
  - switch margin m = log p(r′(Y)) − log p(r(Y));
  - gains;
  - KL from the separable reference to the arm's candidate distribution;
  - B3 excess.
- **Propagation descriptive:** the fraction of above-band span carriers that differ from natural.
- **Groups:** kind (C2, C1, S) → layer (0, 2, 4, 6, 8, 12, 16) → phrasing (P2+P3, P2, P3).
- **Confidence intervals:** a cluster bootstrap over target countries, 10,000 resamples, seed 20261118, one generator consumed in that fixed order. Outcome shares come first, then m_switch, gain_rY, gain_rpY, kl_ref, b3_mean, b3_wmean, the propagation fraction, and finally the B3 max.
- **Screen reading** (descriptive, per kind and layer): "switches at this single layer" if the pooled r′(Y) share has a lower 95% bound ≥ 0.80 and each phrasing ≥ 0.60. These are the Stage 2 switching thresholds.
  - It is **not** the compression gate.
  - No candidate is promoted until a maximum-class bias guard is frozen.
- **B3:** mean, weighted mean and max are reported as **descriptive only**.
- **Reported for every layer and arm type:** switching rates (pooled and per phrasing, with CIs), margins, KL, other-country top-1 and B3 (descriptive). Shown beside the full-clamp Stage 2 reference.
- **Every arm and every failure is preserved.** Nothing is reselected or re-run.

## Not authorised

- the spent holdout;
- recipe changes or new fitting;
- additional bands or layers;
- the new relation pair;
- weight or neuron editing;
- timing claims.
