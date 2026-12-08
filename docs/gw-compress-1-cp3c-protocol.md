# GW-COMPRESS-1 CP3c: exhaustive contiguous-span screen at L4, protocol (FROZEN before execution)

**Status:** frozen 2026-11-21 under the owner's GO ("tightly scoped, development-only exhaustive-span experiment at L4"). It is bound by hash in `output/gw-template-factorial/compress1-cp3c-01/binding.json` and registered before any CP3c model run.

This is **exploratory screening on development-validation countries**, not confirmation. It selects nothing for a claim. The full-window L4 intervention is unchanged and is the exact reference. Prospective confirmation on a new relation pair comes afterwards, under its own frozen protocol.

## Question

At L4, CP3b found that P2's last two positions (`the capital`) switch 20/20 but P3's (`capital city`) switch only 4/20. The relation word alone switches at most 25%. CP3c asks which unit carries the switch. The candidates:
- the relation word;
- the determiner plus the relation word;
- the complete relation phrase;
- a wider context.

It answers this by injecting at **every contiguous span** of the relation window at one layer.

## Spans

Spans are named `W{i}{j}`: the window positions i..j, inclusive and relative to the tokenised window. They are identified by phrasing and **token string**, never pooled by length.

| Phrasing | Window | Spans |
|---|---|---|
| P2 "For Y, the capital is" | `,` `the` `capital` | 6: `,` · `, the` · `, the capital` · `the` · `the capital` · `capital` |
| P3 "In Y, the capital city is" | `,` `the` `capital` `city` | 10: the 6 above plus `, the capital city` · `the capital city` · `capital city` · `city` |

- Positions come from token identity inside each run's window (`gwcompress_cp3c_spans.py`). Admission re-derives them from the decoded strings (`gwcompress_span_admit.py`), with no shared code.
- **Replication set.** Spans already executed in CP3b at L4:
  - P2: `W00`=CTRL, `W22`=REL(=LAST), `W12`=LAST2, `W02`=FULL.
  - P3: `W00`=CTRL, `W22`=REL, `W33`=LAST, `W23`=LAST2, `W03`=FULL.
- Each span injects the constructed vectors of its own positions. Differences between spans are therefore differences in **position and injected content together**, not pure position effects.

## Frozen inputs

| Item | Value |
|---|---|
| Runner | `gwcompress_band_runner`, **unchanged**: binary `3ac83622…`, source `e8f7de1c…`. Qualified in `compress1-band-qual-02` (result 6302) and for sub-windows in `compress1-subspan-qual-01` (result 6309). `propagation_check` on |
| Population | the 20 development-validation countries of the frozen Test 3 split. The spent 28-country holdout is refused by the runner's built-in list and the plan's holdout list |
| Direction and phrasings | capital→currency; P2 and P3; 40 target cells |
| Layer | L4 only: arm `{kind}-W{i}{j}-L4` has `from_layer` 5, `to_layer` 4 and `target_span` = window[i..j] |
| Kinds | C2 and S. No C1 |
| Arms | P2: 6 spans × 2 kinds = 12 per cell. P3: 10 × 2 = 20 per cell. In all, **640 candidate arms**. Plus **320 identity arms** (`ID-W{i}{j}-L4`, one for every span in every cell) |
| Vectors | the Stage 2 (`test3-stage2-02`) C2, S and ID vectors at L4, copied bit for bit into a compact store. No recipe change, no fitting |
| Power | **log only** (owner 2026-11-20): battery intervals are recorded and disclosed; the run is not paused |

## Qualification

The runner and the sub-window operation are already qualified. The new span shapes are interior spans, such as `the` alone or `the capital` within P3. They are qualified **inside this run** by these gates:
- an identity arm on every span in every cell;
- the sub-window record admission;
- bit-exact replication of every span that CP3b executed.

They are also checked by planted defects at binding and after the run.

## Integrity gates (fail closed; no analysis unless all pass)

1. **Binding:** every bound file is unchanged at execution, including the CP3b outputs. The runner and source identities equal the qualified ones. `compress1-band-qual-02` and `compress1-subspan-qual-01` are `qualified`, and the CP3b integrity is `admitted`.
2. **Before the run:**
   - runner `--check` passes;
   - band admission and **span plan admission** have 0 failures. The latter covers the decoded window and the decoded span strings against their labels, span = window[i..j], vectors covering exactly the span at L4, no duplicate equivalent arms, the exact inventory, and every contiguous span present for ID, C2 and S;
   - numpy recomputation succeeds for every stored vector;
   - the synthetic tests pass (band, CP3b, CP3c).
3. **Planted plan defects, each refused:**
   - a span shifted one slot right;
   - a duplicate equivalent arm under another name;
   - a missing span;
   - a mislabelled span;
   - a missing vector (runner and admission);
   - a vector from the wrong layer;
   - a spent-holdout country (runner).
4. **The run:** both shards complete and the manifests carry the bound executable hash. Power events are logged.
5. **After the run:** band admission and sub-window record admission have 0 failures:
   - window positions outside the span equal the natural carriers at every layer ≤ 4;
   - positions before the span are natural at every layer;
   - the propagation fixpoint is bit-exact.
6. **Planted record defects on the real P3 records**, using span `W12`:
   - a changed carrier after the span at the layer: refused;
   - a changed carrier before the span below the layer: refused;
   - a changed carrier before the span above the layer: refused;
   - a changed carrier after the span above the layer: **accepted**, since it is causal downstream.
7. **Identity and natural readouts:** identity is bit-exact in 320/320 arms. The capital natural readouts equal Stage 2 in 40/40 cells.
8. **Coverage:** replacements = firings = |span| in 960/960 arms.
9. **Replication:**
   - every span executed in CP3b equals the CP3b `{kind}-{SET}-L4` record bit-exactly (360 arms);
   - the full window equals the CP3a `{kind}-carrier-L4` record bit-exactly (80 arms).

   The fields compared are those of CP3b's replication: steps, readout, vectors, recipes, counts, band, span, window carrier hashes, the above-band change list and the fixpoint.
10. **Records unchanged:** the Test 3, C2AB, band qualification, CP3a and CP3b records hash the same before and after.

## Analysis (frozen; `gwcompress_cp3c_analyze.py`)

- **Per-arm metrics:** the Test 3 Stage 2 `per_arm`, unchanged. These are outcome, margin m = log p(r′(Y)) − log p(r(Y)), gains, KL from the separable reference, and B3 excess, plus the decoded top-1 token (descriptive).
- **Groups:** kind → phrasing → span, labelled by token string. There is no pooling across phrasings or by span length.
- **Paired contrasts** (cell-matched by country):
  - **span − FULL**, for every non-full span in each phrasing;
  - **one-token extensions** (longer − shorter, left or right) for every span, e.g. `the capital` − `capital`, `the capital city` − `capital city`, `, the capital` − `, the capital city`. The added token is recorded;
  - **token-matched P2 − P3**, for the six spans with the same tokens in both phrasings, paired by country. This includes `, the capital`, which is the full window in P2 but not in P3.
- **Confidence intervals:** a cluster bootstrap over target countries, 10,000 resamples, seed 20261118, one generator, consumed in the order documented in the analysis module: groups, then within-phrasing contrasts, then token-matched contrasts.
- **Screen reading** (descriptive): a span "switches" in a phrasing when that phrasing's r′(Y) share has a lower 95% bound ≥ 0.80. A span is **minimal** if it switches and none of its proper contiguous sub-spans does. This is not a compression gate.
- **B3** is descriptive only.
- **Reported:** every span's switching and margin per phrasing and kind, the contrasts, the minimal spans, the top-1 tokens, and every arm and failure. Nothing is reselected or re-run.

## Not authorised

- the spent holdout;
- refitting or recipe changes;
- C1;
- layers other than L4;
- changes to the full-window intervention;
- position-transplant arms;
- execution of the new relation-pair confirmation (a separate protocol);
- weight or neuron editing;
- a "10 KB representation" claim.
