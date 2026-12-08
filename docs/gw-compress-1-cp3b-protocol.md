# GW-COMPRESS-1 CP3b: position-subset single-layer screen, protocol (FROZEN before execution)

**Status:** frozen 2026-11-20 under the owner's GO for CP3b ("all five position sets, including CTRL"). It is bound by hash in `output/gw-template-factorial/compress1-cp3b-01/binding.json` and registered before any CP3b model run.

This is **exploratory screening on development-validation countries**, not confirmation. It chooses no final layer, and it supports no claim about the size of a "representation". Confirmation needs the new relation pair, under its own frozen protocol and maximum-class bias guard.

## Question

CP3a showed that one carrier layer (4 or 6) at the full relation window switches capital→currency on the development countries. CP3b asks two things:
- Does a **subset** of window positions at one layer (3–7) suffice?
- Does the relation word's slot matter, compared with a non-relation slot?

## Position sets (by token, relative to the tokenised window)

| Phrasing | Prompt | Window |
|---|---|---|
| P2 | For Y, the capital is | `,` `the` `capital` (ids 236764 506 5279) |
| P3 | In Y, the capital city is | `,` `the` `capital` `city` (ids 236764 506 5279 3207) |

| Set | P2 | P3 | Purpose |
|---|---|---|---|
| REL | `capital` | `capital` | relation word |
| LAST | = REL (alias) | `city` | final window slot |
| LAST2 | `the capital` | `capital city` | two positions |
| FULL | `, the capital` | `, the capital city` | the CP3a reference |
| CTRL | `,` | `,` | non-relation slot control |

- The window starts at absolute position 3, 4 or 5 depending on the country name's tokens. Positions are found by token identity inside the window (`gwcompress_cp3b_positions.py`). Admission re-derives them independently from the decoded strings.
- **P2 LAST is P2 REL:** it is executed once, as REL, and reported under both labels (`alias_of: REL`). It is never counted twice, and REL vs LAST is not reported for P2.
- **Each set injects the constructed vector of its own slot.** CTRL injects the comma slot's C2 (or S) vector, not the relation-word vector moved there. So **REL vs CTRL differs in both position and injected content. It is not a pure position effect.** Separating the two needs a future transplant experiment with its own qualified address and positional semantics. That is out of scope here.

## Frozen inputs

| Item | Value |
|---|---|
| Runner | `gwcompress_band_runner`, **unchanged**: binary `3ac83622…`, source `e8f7de1c…`. Qualified in `compress1-band-qual-02` (result 6302) and for sub-windows in `compress1-subspan-qual-01`. `propagation_check` on |
| Population | the 20 development-validation countries of the frozen Test 3 fit/validation split. The spent 28-country holdout is refused by the runner's built-in list and the plan's holdout list |
| Direction and phrasings | capital→currency; P2 and P3; 40 target cells |
| Layers | single carrier *l* ∈ {3, 4, 5, 6, 7}. Arm `{kind}-{SET}-L{l}` has `from_layer = l+1`, `to_layer = l` and `target_span` = SET |
| Kinds | C2 and S. No C1 |
| Arms per cell | P2: 4 executed sets × 5 layers × 2 kinds = 40. P3: 5 × 5 × 2 = 50. Plus one identity arm `ID-REL-L4` per cell. In all, **1,800 candidate arms + 40 identity arms** |
| Vectors | the Stage 2 (`test3-stage2-02`) C2, S and ID vectors at (*l*, *p*), copied bit for bit into a compact store (P2 620, P3 820). No recipe change, no fitting |
| Separable reference | the Stage 2 natural readout of the same country's currency question, reused. The CP3b capital natural readouts must equal Stage 2's |

## Integrity gates (fail closed; no analysis unless all pass)

1. **Binding:** every bound file is unchanged at execution. The runner and source identities equal the qualified ones, and both `compress1-band-qual-02` and `compress1-subspan-qual-01` are `qualified`.
2. **Before the run:**
   - runner `--check` passes;
   - band admission (v1 recipe checker) and **sub-window plan admission** both have 0 failures. The latter covers decoded-token position sets, no duplicate equivalent arms, and the exact arm inventory;
   - numpy recomputation succeeds for every stored vector.
3. **Spent-holdout refusal:** a plan copy with a spent-holdout country is refused by `--check`.
4. **The run:** both shards complete; manifests carry the bound executable hash; continuous power guard (pause on battery).
5. **After the run:**
   - band admission has 0 failures. That covers vector and recipe hashes; natural carriers equal the capture; span carriers below the layer are natural; the in-band carrier is the injected vector; a bit-exact propagation fixed point; and identity;
   - **sub-window record admission** has 0 failures. Every window position outside the span equals the captured natural carrier at every layer ≤ *l*. Window positions before the span equal natural at every layer. Positions after the span, above *l*, may change (causal downstream) and are not tested.
6. **Identity and natural readouts:** identity is bit-exact in 40/40 arms, and the capital natural readouts equal Stage 2 in 40/40 cells.
7. **Coverage:** replacements = firings = |span| in 1,840/1,840 arms.
8. **CP3a replication:** FULL at L4 and L6 (C2 and S, 40 cells, 160 arms) equals the CP3a `{kind}-carrier-L{l}` records bit-exactly. The fields compared are the steps, readout, vectors, recipes, counts, band, span, all window carrier hashes, the above-band change list and the fixpoint.
9. **Records unchanged:** the Stage 2 binding and report, the Stage 4 binding and holdout-spent marker, the C2AB binding, the band qualification record, and the CP3a binding, integrity, report and outputs all hash the same before and after.

## Analysis (frozen; `gwcompress_cp3b_analyze.py`)

- **Per-arm metrics:** the Test 3 Stage 2 `per_arm`, unchanged: outcome classification, switch margin m = log p(r′(Y)) − log p(r(Y)), gains, KL from the separable reference, and B3 excess.
- **Groups:** kind → set → layer → phrasing (P2+P3, P2, P3). The P2 LAST group is the P2 REL records under the alias label.
- **Paired contrasts:** cell-matched (country, phrasing) differences in the switch indicator and the margin, A − B, per kind, layer and phrasing:
  - REL − CTRL;
  - REL − LAST2;
  - REL − FULL, LAST − FULL, LAST2 − FULL and CTRL − FULL (compressed vs FULL).

  A pair whose two sides are the same record (P2 REL vs P2 LAST) is excluded.
- **Confidence intervals:** a cluster bootstrap over target countries, 10,000 resamples, seed 20261118, one generator.
  - **Groups first** (kind > set > layer > phrasing): within each group, outcome shares, then m_switch, gain_rY, gain_rpY, kl_ref, b3_mean, b3_wmean, then the B3 max.
  - **Then contrasts** (kind > layer > pair > phrasing): within each contrast, the switch difference, then the margin difference.
- **Screen reading** (descriptive, per kind, set and layer): "switches" if the pooled r′(Y) share has a lower 95% bound ≥ 0.80 and each phrasing ≥ 0.60. These are the Stage 2 switching thresholds. It is **not** the compression gate.
- **B3** is descriptive only. No candidate is promoted until a maximum-class bias guard and independent confirmation exist.
- **Reported:** switching (pooled and per phrasing, with CIs), margin, KL, other-country top-1, B3 (descriptive), the contrasts, and the number of unique interventions. Every arm and every failure is preserved. Nothing is reselected or re-run.

## Not authorised

- the spent holdout;
- recipe changes or fitting;
- C1 or C3;
- other layers or sets;
- position-transplant arms;
- the new relation pair;
- weight or neuron editing;
- timing claims, or a "10 KB representation" claim.
