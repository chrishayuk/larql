# V3-INTERVENE-3: can the decode step change what ONE source position supplies to ONE head, without touching where any head looks?

**FROZEN 2026-11-28** before implementation. The properties V1–V7 and the acceptance
properties VP1–VP5 below are frozen as of this commit. Nothing here claims a result. No
property changes without a new commit that says so.

Branch `vindex3/intervene-3-source-value`, stacked on `vindex3/gpt2-admission`. The first
subject is GPT-2 small, which only that branch executes.

Programme: OBSERVE. This sits above V3-INTERVENE-2 (head `ctx_h`) and V3-HEAD-OBS-1 (the
per-head tap). It is the engineering seam for the EXPLAINER-ATTENTION-001 experiments
(`~/chris-source/transformer-series/research/EXPLAINER-ATTENTION-001/`). Their arms,
controls and gates are that protocol's to pre-register, not this document's.

---

## The question

V3-INTERVENE-2 changes `ctx_h = Σ_t w_t · v_t`, the head's *mixed* value at a destination
position. That answers "what if this head returned something else here". It cannot answer
the QK/OV question: "what if the position this head *finds* supplied something else". For
that, the row `v_s` at a source position `s` must change while every query, key and
softmax weight stays as the model computed it.

In the decode session, a position's K and V rows are projected by its own attention step,
used for that position's own read, and then appended to the KV cache. Every later position
reads them from there. The row in the cache is the address's content. V3-INTERVENE-3 changes
that row, and only that row.

## What already exists

| Fact | Where |
|---|---|
| The step returns the position's `key` and `value` rows (KV width), and the session appends them to the cache after the step | `opplan/exec/decode/run.rs`, Softmax arm; `AttentionStepOut` |
| Later positions read cached rows through `step.rows().value(p)`, on both CPU backends | `reference/ops.rs` and `production/select.rs`, `attention_step_tapped` |
| A head record carries `source_values`, aligned with `weights`. At the record's own position the last row is that position's own `v` | `opplan/exec/observe.rs`, `AttentionHeadRecord` |
| INTERVENE-1/2 vocabulary: address, kind, vector provenance with checked hash, admission before the first token, declaration hash in the identity, receipt counts, unreached addresses named | `intervene.rs`, `intervene_heads.rs` |

What does NOT exist: any way to change a cached K or V row, or to capture a V row with
provenance.

## Contract properties

**V1: the value-row address.** An intervention names `(layer, kv_head, positions)` on a
softmax attention layer. At each declared position `s` it replaces the `kv_head` slice
(`head_dim` wide) of the V row that position's step produced, **after the step and before
the row is appended to the cache**. Consequences, stated so nobody misreads them:
- Position `s`'s own attention read uses the unmodified row; the step has already run.
- Every later position, at every query head that reads `kv_head`, reads `v′`.
- Under GQA one KV head serves several query heads, so the address names the KV head, not a
  query head. On a plan with `num_kv_heads == num_q_heads` (GPT-2), `kv_head` equals the
  query head index.

**V2: two kinds.** `Zero` sets the slice to zero. `Replace(v)` sets it to a declared
`head_dim`-wide, finite vector with provenance: a literal, or a V row captured from a named
run at `(run, layer, kv_head, position)` (V6).

**V3: one seam, both backends.** The change is made in the decode session, between the
backend's step and the cache append. It is backend-agnostic by construction, so no kernel
changes. A value-row-only plan does not require `serves_head_intervention`.

**V4: the no-op law.** An empty plan, and `Replace(v_s)` with the row's own value, are
bit-identical to the unintervened run at every position, on both backends.

**V5: local QK invariance, stated exactly.** With value-row interventions only at layer `l`:
- every attention weight at layer `l` and at every layer below `l` is bit-identical to the
  baseline, at every position;
- layers above `l` read a residual that may have changed, so their weights may differ. This
  is a property of the model, not a defect.

V5 is an instrument-integrity check. It holds by construction, because queries and keys at
layers ≤ `l` depend only on residuals entering those layers, which a V row at layer `l`
cannot reach. A consumer must never report it as a finding about the model.

**V6: capture at the source.** `--capture-values L:kv_head:P` captures, in memory, the
**unintervened** V row slice at `(L, kv_head, P)`. It is fed from the head record at
position `P`, whose last source row is `P`'s own `v` and which fires before V1 applies.
`--capture-values-out` writes the file with the run id and a hash per entry. A declaration
references it as `{file, layer, kv_head, position}`.

**V7: identity, receipt, refusals.**
- The value-row declaration joins the head-intervention declaration hash. A plan with no
  value rows hashes exactly as before this rung.
- The receipt carries `value_interventions_declared`, `value_interventions_applied` and a
  `value_intervention_refusal` naming unreached addresses.
- Each firing is a `value_row_intervened` event at the source position.
- Refused before the first token:
  - a layer outside the executed range, or without softmax heads;
  - `kv_head ≥ num_kv_heads`;
  - a vector of the wrong width, non-finite, or with a hash mismatch;
  - a `Bundle` or `History` carrier;
  - two value-row interventions sharing `(layer, kv_head, position)`.

A value-row and a `ctx_h` intervention may coexist in one plan.

## Frozen acceptance properties

- **VP1, no-op.** V4 on the golden plan and on GPT-2 small, both CPU backends.
- **VP2, exactness.** On an intervened GPT-2 run, all of the following hold:
  - the head record at `s` shows the original `v_s` as its own source row;
  - every head record at a later position for a query head reading `kv_head` shows exactly
    `v′` at source `s`;
  - every event before position `s`'s cache append is bit-identical to the baseline;
  - V5 holds on the recorded weights.
- **VP3, reference gates production.** The same declaration gives the same greedy
  continuation on both backends, with intervened logprobs within the backends' existing
  parity band.
- **VP4, independent implementation.** The same intervention is built in HF transformers by
  decoding position by position with a KV cache and overwriting the cached V row of
  `(layer, head)` at `s` after `s` is appended. LARQL's intervened final-layer logprobs agree
  with it within the unintervened parity band measured for GPT-2 (max |Δlogp| ≤ 1e-3).
- **VP5, on the record.** The firing event, receipt counts, declaration hash and refusals are
  as in V7. Replay is equal.

## Forecasts

- **VF1:** VP1 holds bit for bit.
- **VF2:** VP4's agreement is as close as the unintervened parity (≈1e-4), because the
  intervention adds no arithmetic, only a copy.
- **VF3:** no change to either backend's kernel, `AttentionHeadRecord`, or the `ctx_h` path.

## Not in this rung

- K-row intervention. The same seam would serve it, but a cached key is post-RoPE, so a
  captured key is valid only at its own position. That needs its own provenance rule.
- Q intervention.
- Batch prefill and Metal, as in V3-INTERVENE-2.

---

## Acceptance results (recorded 2026-11-28, before commit)

The CLI was built from this branch's working tree on top of `e07307bf`. The GPT-2 container
was `vindex encode` of HF `openai-community/gpt2` snapshot `607a30d7…`, verified. The
independent implementation was HF transformers 5.24.1 / torch 2.15.0, eager attention, f32,
decoding with a `DynamicCache`.

The GPT-2 arms ran on one sequence: BOS, then 20 random tokens, then the first 5 of them
again (26 positions). The source position is 6. The donor is the same sequence with
position 6 replaced by token 13000. The arms:
- `noop`: L5 kv5 replaced with its own captured row;
- `transplant`: L5 kv5 given the donor row;
- `transplant5`: donor rows at L5 kv5, L5 kv1, L6 kv9, L7 kv10, L7 kv2;
- `zero5`: the same five, zeroed.

This is an engineering witness, not the EXPLAINER-ATTENTION-001 experiment.

| Property | Result |
|---|---|
| VP1 no-op | Golden plan, reference and production: logits and every head record bit-identical (`tests/intervene_values.rs`). GPT-2 reference: max \|Δlogp\| over the vocabulary **0.0** |
| VP2 exactness | Golden plan (GQA 3:1): the source record keeps its own row; all three query heads at later in-window positions read exactly the declared row (zeros, or the literal); outputs up to and including the source position are unchanged; weights at layers ≤ the intervened layer are unchanged. GPT-2: every weight in layers 0–5 at every position bit-identical; layers 6–11 differ by up to 0.24 (V5's permitted change) |
| VP3 reference gates production | GPT-2, all four arms: max \|Δlogp\| ref vs production ≤ **3.9e-4**; same top-1; identical 4-token greedy continuations |
| VP4 independent implementation | GPT-2, all four arms: max \|Δlogp\| LARQL vs HF ≤ **3.6e-4** over 50,257 tokens; same top-1 in every arm. Captured donor rows match HF's own V rows to **3.9e-6** |
| VP5 on the record | `value_row_intervened` event at the source position, receipt counts, refusal naming an unreached address, replay equal (`larql-inference` `tests/record/v3_intervene_3_on_the_record.rs`) |

Forecasts: VF1 held (bit for bit). VF2 held: VP4 agreement 1e-4 to 4e-4, the same band as
unintervened GPT-2 parity (1.3e-4 to 6.9e-4 on EXPLAINER-ATTENTION-001's E2). VF3 held: no
kernel, `AttentionHeadRecord` or `ctx_h`-path change.

`intervene_values.rs` line coverage is 97.4%.

**Renamed 2026-11-28 by V3-INTERVENE-4** (before merge):
- value-row → cache-row family: `CacheRow*` types, `cache_row_intervened` event,
  `cache_row_interventions_*` receipt fields;
- declaration entries gain an optional `row` (`value` default);
- `VectorProvenance::CapturedValue` → `CapturedCacheRow { row, … }`.

V1–V7 are unchanged for `row: value`.
