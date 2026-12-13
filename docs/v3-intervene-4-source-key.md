# V3-INTERVENE-4: can the decode step change how ONE source position is FOUND by one KV head, without touching what it supplies?

**FROZEN 2026-11-28** before implementation. The properties K1–K6 and the acceptance
properties KP1–KP5 below are frozen as of this commit. Nothing here claims a result.

This rung extends V3-INTERVENE-3 (`docs/v3-intervene-3-source-value.md`), whose seam it
reuses. That rung is not merged, so its value-row family is renamed in the same change to a
**cache-row** family with a `row` of `value` or `key`:
- types `CacheRow*`;
- event `cache_row_intervened`;
- receipt `cache_row_interventions_*`;
- declaration field `row` (default `value`).

V3-INTERVENE-3's properties V1–V7 are unchanged for `row: value`.

## The question

V3-INTERVENE-3 changes *what* a source position supplies (its V row) while every weight
stays as computed. The complementary experiment changes *how the position is found*: its K
row, the thing every later query scores against, while every V row stays as computed.
EXPLAINER-ATTENTION-001's E3 tried to reach addressing upstream, through a previous-token
head, and failed its addressing gate. A direct K intervention is the clean instrument.

## Contract properties

**K1: the key-row address.** As V1, with `row: key`. At each declared source position `s`,
the `kv_head` slice of the **K row that position's step produced, exactly as the cache holds
it**, is replaced after the step and before the append. "Exactly as the cache holds it"
means after any declared k-norm and after any rotary position encoding, which is the form
later queries score against. On a plan without rotary keys (GPT-2), this is the projected key.
- Position `s`'s own attention used the unmodified key.
- Every later query at every query head reading `kv_head` scores against `k′`.

**K2: kinds.** `zero` and `replace`, as V2. A captured key's provenance is
`CapturedCacheRow { row: key, … }`.

**K3: position binding.** A **captured** key may be replaced only at the position it was
captured at. The declaration is refused otherwise, because a rotated key is valid only at
its own position. The rule applies on every plan, so a GPT-2 declaration cannot rely on the
absence of rotation. A **literal** key is the declarer's responsibility, and its receipt
says it is a literal.

**K4: local invariance, stated exactly.** With key-row interventions only at layer `l` on
`kv_head` g:
- every weight at layers below `l` is bit-identical;
- every weight at layer `l` of every query head NOT reading g is bit-identical;
- **every V row at layer `l` is bit-identical**, so the values the head mixes are the
  model's own;
- the weights of g's query heads change only at positions after the earliest intervened
  source.

Layers above `l` may change. This is an instrument-integrity check, by construction.

**K5: capture.** `--capture-keys L:kv_head:P` captures the unintervened cached key at
`(L, kv_head, P)`, fed from the head record at `P`, whose last source key is `P`'s own
cached key. `--capture-keys-out` writes it. Capture files from both flags carry `row`.

**K6: identity, receipt, refusals.** As V7, for both rows.
- `(layer, kv_head, position, row)` must be unique.
- A key and a value intervention at the same address coexist: different rows.
- K3 is enforced at declaration and at admission.

## Frozen acceptance properties

- **KP1, no-op.** `replace` with a key's own captured row is bit-identical, on the golden plan
  (both backends, which carry rotary keys there) and on GPT-2.
- **KP2, exactness and locality.** On the golden plan (GQA) all of K4 holds on the recorded
  weights and source rows. Later records' `source_keys` show exactly `k′` at `s`; their
  `source_values` are unchanged.
- **KP3, reference gates production.** As VP3.
- **KP4, independent implementation.** HF transformers, overwriting the cached key of
  `(layer, head)` at `s` after `s` is appended, agrees with LARQL's intervened logprobs within
  1e-3 on GPT-2.
- **KP5, refusals and record.** A captured key at a different position refuses (K3). The
  record and receipt are as in K6. Replay is equal.

## Forecasts

- **KF1:** KP1 bit for bit.
- **KF2:** KP4 within the unintervened band (≈1e-4).
- **KF3:** no kernel change.

## Not in this rung

Q intervention. Cross-position key transplant with explicit re-rotation.

---

## Acceptance results (recorded 2026-11-28, before commit)

Built on V3-INTERVENE-3 (`e3ccf15bc`; recorded before a message-only history rewrite as `ec01ca93a`) plus this change. GPT-2 container and HF stack as in V3-INTERVENE-3's
record.

| Property | Result |
|---|---|
| KP1 no-op | Golden plan (rotary keys), reference and production: logits, weights, source V and K rows bit-identical for both rows (`tests/intervene_rows.rs`). GPT-2, L5 kv5 + kv1 keys at position 6 replaced by their own captured keys: max \|Δlogp\| **0.0** on reference and **0.0** on production. The key must be captured on the same backend: a reference-captured key on production differs by 1.8e-5, as backend arithmetic does |
| KP2 exactness, locality | Golden plan (GQA 3:1), zeroed K row: every query head over the KV head scores against zeros at the source; their weights move; every V row and every untouched K row at the layer is as computed; weights below the layer unchanged; outputs through the source position unchanged |
| KP3 ref vs production | GPT-2 erase-key arm: max \|Δlogp\| **1.0e-4**, same top-1 |
| KP4 independent implementation | GPT-2, 7 key arms on one throwaway item (HF cached-key overwrite): max \|Δlogp\| **4.7e-4**, same top-1 on all; local invariance (layers < 5 and non-intervened layer-5 heads) **0.0** |
| KP5 refusals, record | Captured key at another position refuses (CLI and library); captured value given as a key refuses; `cache_row_intervened` carries `row: key`; refusal names the row; replay equal |

Forecasts: KF1 held. KF2 held (1e-4 to 5e-4). KF3 held (no kernel change).
`intervene_rows.rs` line coverage is 98.1%. Suites: larql-vindex 6,447, larql-inference 2,056
and larql-cli 1,535 passed, 0 failed. Clippy is clean with and without default features.

V3-INTERVENE-3's acceptance record (`v3-intervene-3-source-value.md`) was made at
`e3ccf15bc` (then `ec01ca93a`) under the value-row names; its properties are unchanged by the rename.
