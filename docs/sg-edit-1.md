# SG-EDIT-1 — native single-fact relational edits at three physical sites

**Status: DRAFT r6 pre-registration for review. Not frozen. No experimental code, operands, or model runs exist.**
**Model:** `google/gemma-3-4b-it` only. Cross-model replication is a separate experiment.
**Claim boundary:** selective behavioural editing of one entity–relation mapping, and evidence on which physical
route realises it. Not composition, not proof that the payload is organised into separable per-relation records,
not a universal mechanism, not other models.

## Revision log

- **r7** (2026-11-14), after CONSUMPTION-BF16-1: §4.3 requires and records `LARQL_CPU_MAX_FORMAT=bf16` for any run
  claiming exact BF16 execution; §2.1 and §2.2 state which representation source the I5 (`auto`, library) and I3
  (`stored`, CLI default) qualification runs executed under. Their conclusions are unchanged and their records are
  not regenerated.
- **r1** (2026-11-12): initial draft.
- **r2** (2026-11-12), after review:
  - S1 made token-position-aware: §3.1 and §6.2 add a coordinate table, a subject-position causal localisation,
    and a per-position contribution readout.
  - The H1-necessity ratio is replaced by a paired contrast ΔD plus an absolute gate (§7.3).
  - S3 gets its own relation-routing adjudication (§9.2).
  - A failed activation control is now inconclusive, not a site failure (§9.4).
  - D1–D7 resolved (§11).
  - Statistics are subject-level with a declared multiplicity rule and an underpowered branch (§8).
  - Factorisation is distinguished from addressability; payload localisation is secondary (§7.4, §9.3).
- **r3** (2026-11-12), after r2 review:
  - Numerics now point at v2 `add_low_rank_columns`, with the signed-zero/v1-equivalence conflict to be resolved
    explicitly in that spec (§4.1, §4.3).
  - Null threshold is the upper-tail `Q_{1−γ}`, with subject-clustered calibration and bootstrap and seeds
    nested within subject (§8).
  - COMPETENCE_LIMITED separated from UNDERPOWERED, both decided before held-out (§8).
  - S1's ℓ is named an H1-mediated subject-position restoration site, not a payload-construction site (§6.2).
  - I5 audited (§2.1). (A) partial, (B) absent in production, so the transplant is redefined as H1-only replay
    (§7.4). (C) and (D) supported. (E) needs a positioned `down_proj`-input capture.
  - Post-norm coupling (§3.2a) and KV-head sharing (§3.2b) declared. Contribution readouts are measured post-norm
    from the executed run.
- **r4** (2026-11-12), after r3 review:
  - Three localities named: weight, activation, semantic (§3.2a).
  - Post-norm scale diagnostic added (§7.4).
  - I5 acceptance strengthened: the FFN driver must reproduce the clean carrier at the address; the H1 replay
    needs context agreement **and** a preserved run (§2.1).
  - The transplant is relabelled `H1_ONLY_PAYLOAD_COUNTERFACTUAL`, with explicit limits (§7.4, §9.3).
  - The zero-update rule is stated as a selection, not arithmetic, and the NaN/inf precondition is noted (§4.1).
  - Freeze checklist added (§11).
- **r5** (2026-11-12), final design decisions:
  - Quantitative choices fixed: `n_min` 20, R 8, Holm, L4–L20, matched subject swap with aligned positions,
    continent margin 10 pp (§11).
  - FFN restoration split into a write contract (`a_k + δ_c`) and a full-carrier contract (`r_c`) (§2.1).
  - Statistics restructured: Holm-corrected confirmatory tests, a subject-clustered joint max-statistic control
    distribution, and preservation by equivalence margins with an INDETERMINATE_PRESERVATION branch (§8, §9.1).
  - Freeze versus qualification ordering made explicit; qualification runs on non-cohort prompts only (§11).
- **r6** (2026-11-13), scope review:
  - Two descriptive readouts added (§7.5): the old answer as subject, and the reverse direction of the edited
    fact. Neither is a gate. Neither enters a label, the Holm family or a seal-C threshold.
  - §10 records that reverse-direction propagation is measured but not claimed.
  - §10 states the compiler boundary: held-out entities are tested; held-out relations and per-request site
    choice are not.

## Question

> Can one entity–relation mapping be changed by a native, independently verified stored-weight edit, without
> disrupting the entity's other relations or the same relation for other entities, and does the edited mapping
> still run through the characterised circuit?

Three conclusions are kept apart:

1. **Selective behavioural edit:** the target mapping changes while the registered preservation readouts stay
   inside their empirical null.
2. **Native route:** the new answer depends on L24H1 at least as the edit-specific contrast requires (§7.3).
3. **Payload separability (candidate only):** the selectivity is visible in the payload before L24H1 reads it,
   rather than arising only in the relation-conditioned read (§7.4).

(1) does not imply (2), and (2) does not imply (3). Even (3) is labelled *candidate*. A selective change can
exploit a direction that only the capital-conditioned computation is sensitive to, without the original payload
being organised into separable capital, currency and language records. Showing independently manipulable
per-relation components is out of scope (§10).

## 1. Why this model and this interface

Two independent instruments located the same late read interface:

- **Mechanism arc** (`chris-experiments/semantic_graph/SG_CAUSAL_ARC_SYNTHESIS.md`; MLX/Lazarus, f32, crossed
  8-country × 7-relation corpus): relation cue tokens are read by compact heads (block 6 H6 for the early family,
  which includes capital; block 14 H3 for the late family, and also recruited for capital). The FFN turns that
  read into a carried relation-control state, which sets L24 head 1's relation-controlled gain on a
  relation-neutral entity read. h1's entity payload is necessary and selective for the answer.
- **LARQL GW-HEAD-1** ([gw-head-1.md](gw-head-1.md); 142 edges, 426 executions, train-only exhaustive
  head search): capital, currency and language each independently selected zero-based **L24H1**. Necessity and
  sufficiency passed on both held-out splits (sufficiency 0.95–0.99). Hypernym selected L24H4, matching the arc's
  WordNet h4.

[GW-KEY-1](gw-key-1.md) and [GW-READ-1](gw-read-1-results.md) localise the retained payload to the
**subject/entity V** read by H1. The same arc **did not replicate on 12B** (`sg-rep-12b-stage-a`, 0/3), which is
why this experiment is confined to 4B.

## 2. Instrument prerequisites (engineering gates, outside this protocol's runs)

This protocol cannot be frozen until all of these hold. Each is its own PR or review.

| ID | Deliverable | Gate |
|---|---|---|
| I1 | #805 (structured ops, `VERIFY PATCH`) merged; #806 (independent verifier) retargeted and merged | required checks + independent review |
| I2 | Additive rank-one structured op (§4) with Fraction-exact golden vectors and verifier support | golden vectors reviewed before implementation; verifier rejects injected faults inside and outside the footprint |
| I3 | Gemma 3 4B real-model no-op round trip (§4.3) | exact parity as declared in §4.3. **Pre-freeze qualification passed 2026-11-14 on non-cohort prompts, see §2.2; not P1 verification.** |
| I4 | Head-index and o_proj layout confirmation (§3.3) | LARQL `observe --heads` head-sum law reproduces the recorded attention delta with the declared column slices |
| I5 | Position-restricted activation interventions at the exact addresses SG-EDIT-1 uses: (A) layer-ℓ FFN output at `P_s` (add and clean-run replacement); (B) L24H1 V rows at `P_s` (H1 only, given GQA sharing with H0); (C) one head's write without altering neighbouring heads; (D) carrier `Add` at declared positions; (E) captures of the operand/readout quantities | no-op law and reconstruction **at each intervention address** (not only final logits); position mask verified to leave all other positions bit-identical. **Pre-freeze qualification passed 2026-11-13 (golden fixture and real Gemma 3 4B, production CPU, non-cohort), PR #808 merged (`023fb21c`); see §2.1. Not P1 verification.** |

### 2.1 I5 capability audit (2026-11-12, read-only, against the VINDEX3 intervention code)

Production APIs:
- Carrier interventions in `opplan/exec/intervene.rs`: address = (layer, Attention|Ffn, positions), kinds Zero,
  Add, Replace.
- Head interventions in `opplan/exec/intervene_heads.rs`: address = (layer, query head, positions), kinds Zero,
  Scale, Replace, applied to `ctx_h` before o_proj.
- CLI: `vindex3 observe --intervene`.

All GW-HEAD/KEY/STATE interventions were **experiment harnesses** (`crates/larql-demos/examples/inference/gw*`),
applied as a whole attention-carrier Replace at the final position. They are not production APIs.

| Need | Status | Gap SG-EDIT-1 must close or declare |
|---|---|---|
| (A) layer-ℓ FFN output at `P_s` | **Partial.** The (ℓ, Ffn, P) address is the residual *after* the post-norm FFN write. Add works. Replace replaces the whole residual. No-op and position laws are tested (`tests/intervene.rs` IP1–IP4). | Clean-run restoration of the FFN write alone = `Add(δ_clean − δ_corrupt)` with δ = after(ℓ,Ffn) − after(ℓ,Attention). That needs a small in-process driver (the CLI difference form takes two refs). The raw pre-norm `down_proj` output is not addressable. Declare restoration on the post-norm write. |
| (B) L24H1 V rows at `P_s` | **Absent** in production. No K/V or cache intervention exists, and the cache is per KV head. | Use H1-only offline replay plus head Replace (§7.4). Owed: a no-op law for that path, i.e. replay with unmodified V reproduces the captured H1 context, then Replace gives a bit-identical run. No such test exists today. |
| (C) one head's write | **Supported:** `HeadIntervention` on (24, 1, {final}); JP1 no-op and JP2 position tests exist. | GW-HEAD-1's "H1 replacement" was a harness norm-matched mixture, not this API. P2 must re-establish H1 necessity **with the API form used in §7.3** and report agreement with GW-HEAD-1, rather than inheriting its numbers. |
| (D) carrier Add at positions | **Supported** (single carriers only); IP1/IP2 tests exist. | — |
| (E) captures | Per-head context, KV-head V rows (`source_values`) and per-head projected write: **supported**. `down_proj` input: **partial**. It is library-only, has no position argument, and has no test that capturing leaves the run bit-identical. | Add a positioned `down_proj`-input capture with a non-perturbation test before §6.3 can derive the S1 key. |

**Status 2026-11-13: implemented and QUALIFIED on real Gemma 3 4B (production CPU); PR #808, not yet merged**
(commits `e4e0c248` instruments + `a6c0f0ce` real-model test). Worktree `~/chris-source/larql-sg-edit-i5`, branch
`vindex3/sg-edit-i5` off main `834efb87`, in `larql-vindex` `opplan/exec/`:
`down_input_capture.rs` (E), `ffn_restore.rs` (A) and `source_head.rs` (B), with tests in `exec/tests/`.

Results on the golden fixture (Gemma-like: post-attention and post-FFN norms; 3 query heads on 1 KV head):
- 19 new tests pass; all 6,146 `larql-vindex` tests pass; clippy `-D warnings` and fmt are clean.
- Per-file line coverage from the crate's own tests: 100%, 97.1% and 92.2%.
- **(A)** On both CPU backends and both layers:
  - FFN-write restoration lands within its f32 contract against `a_k + δ_c`, and is bit-exact against the
    residual add it performs. It is demonstrably **not** `r_c`.
  - Full-carrier restoration lands `r_c` bit for bit.
  - Every upstream write is bit-identical.
- **(B)** The replay reproduces `ctx_h` bit for bit, and a `Replace` with it leaves every write and every logit
  bit-identical, **on the production backend only**.
  - The replay shares production's softmax (`softmax_in_place_f32`: vForce `exp`, an f64 sum, multiply by the
    inverse). The reference backend transcribes its own softmax (an f32 sum, then a divide), so there the
    replay is close (relative L2 < 1e-6) but not exact.
  - The H1-only path is therefore admitted on the production backend alone, so the D5 evaluation backend must be
    the production backend for this path. Metal is untested.
- **(E)** Capturing the `down_proj` input at every (layer, position) is bit-identical to not capturing, on both
  CPU backends.

**Real-model qualification, 2026-11-13: ALL GATES PASS.** Ignored test `exec/tests/i5_real.rs`, run on
`~/chris-models/gemma3-4b-it.vindex3` (BF16 only), production CPU backend, release build, 18.7 s. Non-cohort
prompts only: the France pilot, a Germany subject swap (both GW-0 subjects, excluded from the GW-V2 cohort), and
"The weather in the mountains today is". No answer was decoded.
- **G1 geometry:** L6, L14 and L24 each have 8 query heads on 4 KV heads, head_dim 256, a `[2560, 2048]`
  `o_proj`, score scale 0.0625, and no softcap, sinks, gate or `o` bias. L24 H0 and H1 read identical V rows.
  **All three layers are sliding-window (1024)**, not full-span. Equivalent for prompts under 1024 tokens; any
  longer prompt must be declared.
- **G2 capture (E):** 102 (France) and 136 (generic) `down_proj` inputs captured over L4–L20, width 10240. Both
  runs are bit-identical to the uncaptured run.
- **G3 replay (B):** 144 + 192 natural replays (every head at L6, L14, L24, every position) bit-exact.
  `Replace(replay)` at L24 H1, L6 H6 and L14 H3 leaves both runs bit-identical.
- **G4 restoration (A):** at L4, L12 and L20 on the subject position, FFN-write restoration has contract
  ratios 0.228, 0.156 and 0.212 (≤ 1 passes). It is bit-exact against its residual add and differs from `r_c`.
  Full-carrier restoration lands `r_c` bit for bit. Upstream writes are untouched.

**Execution policy (added r7).** The I5 qualification ran as a library test that opens the container with
`OperandStore::open`, whose representation source is `auto`, and did not capture its environment. Its claims are
bit identities and a rounding contract within one process, which hold under either source; under `auto` the
S1-band layers' `down_proj` executed from the manufactured Q8 residency (§4.3). P1 re-verification runs under the recorded exact setting.

Still owed for I5: nothing beyond P1 re-verification; PR #808 merged (`023fb21c`). Metal remains unqualified and is
not the evaluation backend.

The acceptance rules below are those I5 was qualified against (status above). Final-answer recovery is never
accepted as evidence that an intervention is implemented correctly.

- **(A) FFN restoration driver: two separate contracts, each tested against its own correct expected state.**
  At an addressed position, write `r = a + δ`. Here `a` is the carrier entering the FFN residual addition (i.e.
  after(ℓ, Attention)), and `δ` is the executed post-norm FFN write. Subscript `c` = clean, `k` = corrupted.
  - **FFN-write restoration** (used by §6.2): `Add(δ_c − δ_k)` at (ℓ, Ffn, `P_s`) on the corrupted run. The
    expected post-intervention carrier is **`a_k + δ_c`**, not `r_c`, because `a_k ≠ a_c` in general. The test
    checks equality with `a_k + δ_c` within the declared numerical contract.
  - **Full-carrier restoration:** `Add(r_c − r_k)` (or captured `Replace(r_c)`) at (ℓ, Ffn, `P_s`). The expected
    carrier is **`r_c`**, bit-exact for `Replace` (IP4) and within contract for `Add`.

  For both contracts, positions outside `P_s` and all addresses before (ℓ, Ffn) stay bit-identical to the
  corrupted run. The two contracts have different causal meanings, and results always name which one was used.
  §6.2's localisation uses FFN-write restoration; full-carrier restoration is reported only as a descriptive
  ceiling.
- **(B) H1-only replay, two independent checks:**
  1. Replay with unmodified V reproduces the captured H1 context.
  2. Applying that reconstructed context through head `Replace` at (24, H1, {final}) gives a run identical to the
     unintervened run: the L24 attention carrier and all downstream logits.

  Check 1 alone is insufficient, because the post-attention norm couples heads. Head `Replace` acts on `ctx_h`
  **before** `o_proj`, so the executor recomputes the full post-attention norm over all heads. The replay never
  inserts a projected head delta under the old norm scale. Check 2 is what confirms this.
- **(E) Positioned `down_proj`-input capture.** The capture must name the token position, and the run must be
  bit-identical with and without capturing.

### 2.2 I3 no-op round trip: pre-freeze qualification (2026-11-14)

**PASS, non-cohort prompts only. This is pre-freeze qualification, not the P1 verification at the pinned build
(§11).** Record: `~/chris-models/sg-edit-i3-record.json`. The sham container is kept at
`~/chris-models/sg-edit-i3-sham.vindex3` for the independent verifier.

- **Sham form (resolves §4.3's choice):** v2's zero-update identity rule, as a **zero-valued**
  `add_low_rank_columns` op, decided from the operands alone (for every term, `a`'s column or `b`'s row is all
  zero). It compiles as a `weight-patches/v4` operation target with `changed_elements = 0` and result digest =
  base digest. Any other op that changes nothing is still refused (`docs/verification/weight-patches-v4.md` §4a).
- **Build:** PR #810 head `39fcf1c7` (unmerged), release `larql`, binary sha256 `323a6955239d1591…`.
- **Base:** `~/chris-models/gemma3-4b-it.vindex3` (BF16 only), `index.json` sha256 `4d0287a4e15de26c…`.
- **Sham, compiled through the production LQL path** (`USE`, two `ADD LOW RANK`, `COMPILE CURRENT INTO VINDEX`):
  - S2 shape: `24.self_attn.o_proj.weight`, columns 256–511 (H1), `a = 0`; operand file sha256 `c73cc47093765234…`.
  - S1 shape: `12.mlp.down_proj.weight`, all 10240 columns, `a = 0`; operand file sha256 `43ba869ebab7b7e7…`. Layer
    12 stands in for ℓ, which discovery has not chosen (§6.2).
  - `index.json` sha256 `a931cc61abdc4ca3…`, ledger sha256 `9940c4dbffd1cd7f…`.
- **Law 1, tensor bytes:** every segment file is byte-identical to the base (`cmp`), and every representation's
  payload and segment digests are equal. The only differences are the index's `weight_patches` field and the v4
  ledger itself (both targets `changed_elements = 0`, base = result digest).
- **Law 2, fresh-process logits:** `larql vindex3 exec --backend production --prefill-logit-dump`, one fresh
  process per container per prompt, default (stored) representation source. Full-vocabulary final-position logits
  (262,208 floats) bit-identical, base against sham:

  | prompt (non-cohort) | tokens | logits sha256 (base = sham) |
  |---|---|---|
  | France pilot | `2,818,5279,529,7001,563` | `663fc65492711b0b…` |
  | Germany swap | `2,818,5279,529,9405,563` | `5531c2ce681b19c2…` |
  | generic | `2,818,7606,528,506,13254,3124,563` | `2c6cd1029735104d…` |

  The top-1 tokens were inspected only as a sanity check that the runs were real (" Paris", " Berlin",
  " beautiful"); no cohort prompt was run.
- **Execution policy (added r7, corrected the same day).** The record names it: `vindex3 exec --backend
  production`, "default representation source (stored)", at build `39fcf1c7`, which contains #778. Under `stored`
  the loader may not manufacture a lossy residency, so this run executed the stored BF16 bytes. The process
  environment was not captured, so the `LARQL_*` variables are not on record. The record is not regenerated.
- **Limits:** one model, one backend, one unmerged build, three prompts. This shows the no-op law under those
  conditions only, not numerical parity for all inputs. P1 repeats it at the pinned build, with cohort prompts
  compared by hash only.

## 3. Intervention sites

There is one target outcome per edit case (for example France: capital Paris → Lyon). Three sites are tried
**independently**, never stacked in one model.

| Site | Tensor and footprint | Predicted signature if the arc is right |
|---|---|---|
| **S1 subject payload** | FFN `down_proj` at one layer ℓ (chosen on discovery by §6.2); full tensor, rank one | Target moves. France's other relations may move too, because L24's entity read is relation-neutral, unless the write lies in a direction only the capital-gated read decodes. Other countries move only to the extent their activations align with the key. |
| **S2 L24H1 output** | L24 `o_proj` **H1 column slice only** (head-local) | Relation-gated, because H1's gain is relation-controlled. But the projection is shared across entities, so other countries' capitals are at risk. |
| **S3 relation control** (negative mechanistic control) | Block 6 H6 `o_proj` column slice (primary). Block 14 H3 is reported descriptively only. | No France-specific effect. Any effect should be a relation-routing or family-wide change across subjects, adjudicated separately (§9.2). |

### 3.1 S1 coordinates

The S1 hypothesis concerns four distinct coordinates. The protocol fixes each of them and never assumes one
from another.

| Coordinate | Definition | How it is fixed |
|---|---|---|
| **C1 construction positions** | the subject's token positions `P_s` in each prompt (all subject tokens; `p_s*` = last subject token) | pinned tokenizer, recorded per prompt in the cohort manifest |
| **C2 edit layer** | the FFN layer ℓ whose `down_proj` is edited | §6.2 localisation, discovery-only, frozen at seal C |
| **C3 contribution positions** | positions where the edit's write `α·u·(vᵀa_ℓ(x, p))` is non-negligible. A weight edit acts at **every** position, so this is measured, not assumed. | per-position key alignment readout, §7.4 |
| **C4 read** | L24H1 at the final prompt position, reading V rows at `P_s` | GW-KEY-1 interface; confirmed on the cohort in P2 |

The S1 hypothesis is that the edit acts at C1 through C2, changes the V rows at `P_s` that H1 reads at C4, and
contributes little at non-subject positions. An S1 success whose contribution is concentrated at the final
position is a **different route** and is labelled as such (§9.1).

### 3.2 Why `o_proj` slices, not `v_proj`

Gemma 3 4B has 8 query heads over 4 KV heads, so H1 shares `v_proj` with H0. An edit to `v_proj` cannot be
head-local. The column slice of `o_proj` belonging to H1 is head-local by construction, and the verifier checks
that every column outside the slice is unchanged.

### 3.2a Head-local in the weights is not head-local in effect (post-norms)

Gemma 3 applies a **post-attention norm** and a **post-FFN norm** before the residual add. Both are RMS norms
over the whole site output.
- For attention, each head's residual contribution is `s·(1+w_post)⊙c_h` with **one shared** `s = 1/rms(Σ_h c_h)`
  (HEAD-OBS-1 head-sum law).
- For the FFN, `down_proj`'s output is normalised before it is added.

Consequences:
- An S2/S3 edit to one head's `o_proj` slice changes `s`, and so rescales every other head's contribution at
  that layer and position.
- An S1 rank-one `down_proj` edit is **not additive in the residual**: its effect is renormalised together with
  the rest of the FFN output.
- Three localities are therefore distinct, and an S1 result is interpreted against all three:
  - **weight locality:** only the declared tensor elements change. This is verified by the patch verifier.
  - **activation locality:** only the intended positions and heads receive a meaningful executed change. This is
    measured post-norm (§7.4).
  - **semantic locality:** only the intended entity–relation mapping changes. This is the primary readouts (§7.1).

  None implies another.
- The weight footprint is exact (verified); the residual effect is not footprint-local. All contribution and
  head-write readouts (§7.4) are therefore measured **post-norm** from the executed run, never computed as
  `ΔW·a`.
- The S1 key and value derivation (ROME/MEMIT form) assumes a linear output map. The reference implementation
  optimises through the norm (§6.3), so the derived operand is exact for the edited model, not for a linearised
  one.

### 3.2b KV sharing affects the payload readout

L24's V rows are per KV head (`kv_head = q_head / 2`), so H0 and H1 read **identical** V rows at `P_s`. An S1 edit
that changes the payload changes it for H0 as well. The §7.4 payload readout is therefore "the KV-head-0 V rows
H1 reads", and the native-route test (§7.3), which replaces H1 only, is what separates H1's dependence from H0's.

### 3.3 Identities to confirm before freeze (I4)

- Zero-based head indices agree between Lazarus (arc) and LARQL (GW). Both name L24 h1/H1 for countries, but
  this must be shown, not assumed, for B6 H6 and B14 H3.
- The `o_proj` input layout is head-major: H*h* occupies columns `[256h, 256h+256)` of the 2048-wide input. This
  is confirmed against LARQL's `PreparedOperands::head_projection` and the head-sum law.

## 4. Numerical contract

### 4.1 Operation

**Specified as `add_low_rank_columns` in `conformance/vlp-numerics` v2** (written by a separate session; v1
unchanged). It is v1 `add_low_rank` restricted to a strictly increasing column set `J` of the stored
tensor's input axis (`[out, in]` layout), with `J` = all columns byte-equal to v1. There is no scalar in the op:
`α` is folded into the operands by the producer, and `α`, `u`, `v` are recorded as provenance (§4.2). SG-EDIT-1
uses rank K = 1.

**v2 is FROZEN** at commit `4b67591c`, now **pushed** (`origin/research/structured-real-1` = `4b67591c`, checked
2026-11-13; pushed on the user's direct instruction). That branch also carries the REAL-1/REAL-2 results and is
based on the unmerged #806. A numerics-only branch exists **locally, uncommitted and unpushed**: worktree
`~/chris-source/larql-numerics-v2`, branch `numerics/vlp-v2-add-low-rank-columns` off main `834efb87`, with
the 12 v2 files byte-identical to `4b67591c`. Opening a PR from it is the user's decision. Files are in
`~/chris-source/larql-structured-real/conformance/vlp-numerics/v2/` (SPEC.md, vectors.json, generate.py,
FREEZE.json, `independent/`).
- **Cases and reproduction:** 91. A fresh agent wrote an evaluator from the v2 and v1 SPEC.md files alone and
  reproduced all 91 blind. Of the 38 v1-equivalence cases, 37 are identical and 1 differs (the kept −0).
- **Limits of that reproduction:**
  - It is one evaluator, from the same model family, in a fresh context.
  - The spec was revised in response to its report.
  - `ref-column-negative` and `ref-base-word-count` were written after that report, so they are not independent
    predictions (`independent/HISTORY.md`).
- **Contract boundaries:**
  - A negative column index is `columns_invalid`.
  - A base with the wrong word count is `shape_invalid`.
  - Malformed encodings and JSON-type violations are **outside** the numerics contract; the patch parser refuses
    them.
- **Composition:** column-disjointness is required only within one compilation stage. A later patch bound to the
  previous compiled output may edit the same columns. SG-EDIT-1 never stacks edits (§3).
- **Not done:** the engine op kind, the verifier contract and the SPEC §8 fault-injection tests (all part of I2).

The frozen spec states the following rules:
- **Outside `J`:** base bits are never read; NaN, inf, −0 and subnormals are kept.
- **Inside `J`, all operand terms exactly zero:** base bits are kept, including −0. So the sham `a = 0` leaves
  the whole tensor byte-identical. For K = 1, a row with `a[r] = 0` or a column with `b[p] = 0` is untouched
  (vectors `k1-zero-row-of-a-untouched`, `k1-zero-entry-of-b-untouched`).
- **Decided on operands:** an element with any nonzero term is written. A product that underflows, or an exact
  cancellation, gives +0.
- **The one v1 disagreement:** at `J` = all columns, v2 differs from v1 in exactly one class, base −0 with all
  terms zero, and the spec states it.
- **The zero-update rule is a selection, not arithmetic.** Per element, the frozen op first decides "untouched"
  (keep base bits) versus "written" (evaluate the declared rounding expression), on the operands. It never
  computes `W + 0`.
- **NaN or inf inside rows × `J`:** refused even under a zero update. This is a declared precondition, so a zero operation is
  an identity only over tensors with no NaN or inf in rows × `J`, not over arbitrary contents. P1 must therefore confirm that the target tensors hold no
  NaN or inf inside any rows × `J` used (SPEC §5; vector `ref-nan-base-inside-j`).

Intended semantics, in the notation below:

```
W'[i,j] = round_BF16( W[i,j] + α · u[i] · v[j] )   for j ∈ J
W'[i,j] = W[i,j]                                    for j ∉ J
```

It uses the same operand encoding, f64 profile family, single-rounding rule and result-bits ledger as the frozen
`remove_direction` profile in `conformance/vlp-numerics/v1`, differing only in the update form. The exact
definition is written as a numerics SPEC revision with Fraction-exact golden vectors (stdlib, language-neutral)
**before** any Rust implementation (I2). The op's footprint is the column set `J`, and conflict detection
follows #805's structured-structured-by-column rule.

### 4.2 Operand identity

`u`, `v` and `α` are written once to an operand file, bound by SHA-256 into the `.vlp` before compile (LQL-LAB-1
E1: unpinned capture order changes operand bytes). The operand's provenance (derivation method, discovery prompts,
code hash) is recorded, but per #806 the verifier certifies numerical satisfaction only. Correct discovery is a
scientific claim evaluated by this protocol, not by the verifier.

### 4.3 Representation and backend

- Container: Gemma 3 4B VINDEX3 holding **only the BF16 source representation**. Containers with derived
  quantised variants are refused. Derived representations are outside #805/#806 coverage.
- Evaluation: **one BF16-compatible LARQL execution path** for every arm, with backend, precision, thread count
  and build hash frozen at P0.
- **Exact BF16 execution is a required, recorded setting (r7).** On the production CPU backend a loader that is
  permitted to (representation source `auto`) manufactures a lossy Q8 residency at load for any matrix whose BF16
  image does not fit the host's L2 cache (`docs/cpu-load-time-q8-residency.md`); every `down_proj` and `o_proj`
  this protocol edits is such a matrix. `vindex3 exec --backend production` defaults to `stored`, which forbids
  it, but the library entry point and, as read from the code, LQL's `INFER` open under `auto`. A run that claims
  exact BF16 execution therefore runs under representation source `stored` (or sets `LARQL_CPU_MAX_FORMAT=bf16`),
  and its manifest records the source, that variable, `LARQL_CPU_ARITHMETIC`, `LARQL_KQUANT_EXEC`,
  `RAYON_NUM_THREADS` and the host. A run that does not
  record them is not evidence about the exact path. Qualified for one tensor by CONSUMPTION-BF16-1
  (`docs/consumption-bf16-1.md`, PASS 2026-11-14): under that setting a production run's layer-12 FFN write is the
  product of the edited container's stored `down_proj`.
- **Sham path:** whichever identity form the v2 spec freezes. Either an explicit zero-update identity rule
  (preferred), or an explicit identity op / empty patch if that rule would conflict with frozen v1 semantics. The
  choice is recorded at P0.
- **No-op law (I3):** the sham patch compiles to a container whose tensor bytes equal the base. That
  container, loaded in a fresh process with no overlay, gives bit-identical first-answer logits to the base on
  every cohort prompt under the frozen execution conditions.
- Every edited model is evaluated from its compiled container in a fresh process, never from an in-session
  overlay (WSP-001 lesson).

## 5. Population

### 5.1 Cohort

The base is the frozen GW-V2 population: 74 countries from `mledoze/countries`
`c8015eebdd94c533358406b0d709f441389e1f2e`, each with capital, currency and language under the canonical,
question and alternate templates (666 prompts). The existing subject-hash split is kept: **44 discovery, 30
held-out** (V2 validation 15 + test 15).

Disclosure: the 30 held-out subjects were held-out rows for GW-V2/STATE-1/CAR-1A, which asked carrier questions.
No edit outcome has been observed on any subject.

**Pilot:** France (a GW-0 subject, so not in the 74) with target Lyon is a named discovery pilot only. It never
enters held-out statistics.

### 5.2 Competence gate (P2, before any edit)

A subject is eligible only if the unedited model's greedy first answer token equals gold for **every** registered
relation × template of that subject (including the late-family relation if admitted, §5.4). Eligibility is
computed once, on the unedited model, before any operand exists. There is no backfilling from other splits.

### 5.3 Counterfactual targets

Each edit case is (subject, capital, new target). The new target is the capital of a different country in the
**same split**, assigned by a seeded derangement over eligible subjects (seed fixed at P0). Requirements, checked
with the pinned tokenizer only (no model outputs read):
- the target's first token is distinct from the subject's gold capital and from every preservation answer of
  that subject;
- otherwise the derangement is redrawn by the declared seeded procedure.

The donor country's own capital prompts are a named **donor bystander** readout.

### 5.4 Late-family preservation

The GW relations (capital, currency, language) are all in the early family, which shares B6 H6 with capital.
**Continent** (the pinned source's `region` field; new templates with the same three template families) is
admitted if it passes calibration:
- the templates tokenize cleanly;
- discovery-split baseline competence (the fraction of subject × template prompts with greedy first token =
  gold) is at least the discovery early-family competence **minus 10 percentage points**.

The calibration is run and recorded in P2 on discovery subjects only. If continent is not admitted, the
protocol's conclusions are **narrowed in writing**: S1 cannot separate entity-wide damage from early-family-wide
damage, and the ENTITY_WIDE label is renamed ENTITY_OR_FAMILY_WIDE.

## 6. Procedure

### 6.1 Stages

| Stage | Content | Reads outcomes? |
|---|---|---|
| P0 | This document reviewed and frozen; machine protocol, adjudicator and branch tests under `bench/sg-edit-1/` with hashes; calibration **algorithm** (§8) frozen | no |
| P1 | I1–I5 re-verified at the pinned build hashes (they first pass pre-freeze on non-cohort prompts; §11 order) | instrument only |
| P2 | Competence gate; continent calibration (discovery); reconfirm L24H1 necessity on the eligible cohort with the GW-HEAD-1 intervention; eligible held-out count vs `n_min` | baseline only |
| P3 | Discovery: S1 localisation (§6.2), operand derivation, all control arms, run the frozen calibration algorithm on the 44 discovery subjects (+ France pilot, descriptive); **calibration seal C** (hash of thresholds, ℓ, `α` rule) | discovery only |
| P4 | Held-out: the frozen procedure applied to each eligible held-out subject; all arms | held-out, once |
| P5 | Native-route and localisation readouts (§7.3, §7.4) on the same held-out edited models | held-out, once |
| P6 | Adjudication by the sealed pure adjudicator; every branch, including UNDERPOWERED, constructed in a test before P4 | — |

### 6.2 S1 localisation (frozen procedure, discovery only)

For **every integer layer ℓ from 4 to 20 inclusive** (17 candidates, no hand-picked landmarks; L24 is the read
and is excluded), on discovery subjects:

**Corruption: matched subject swap.**
- The corrupted run uses the same relation and template with the recipient's subject replaced by a donor's.
- Donor eligibility:
  - a different discovery subject;
  - a distinct gold-capital first token;
  - a subject span with the **same token count** under the pinned tokenizer and template, so `P_s` maps
    position by position and every later position keeps its index.
- The donor is the first eligible subject in a seeded order (seed fixed at P0). A recipient with no eligible
  donor is excluded from localisation and recorded; it is never patched at shifted addresses.
- The clean-vs-corrupted position mapping is written into the localisation manifest and asserted before any
  patch.

1. **Subject-position restoration:** FFN-write restoration (§2.1 A) at layer ℓ **only at `P_s`**, measuring
   recovery of the clean capital log-odds at the final position.
2. **Final-position restoration (contrast):** the same patch only at the final prompt position.
3. **H1 mediation:** repeat (1) with L24H1 replaced (GW-HEAD-1 intervention). Recovery that survives H1
   replacement is not H1-mediated.

ℓ is the layer maximising H1-mediated subject-position recovery, i.e. recovery(1) − recovery(3), subject to
recovery(1) > recovery(2). If no layer satisfies the constraint, S1 is labelled **NO_SUBJECT_SITE** at P3 and
not run on held-out. That is a localisation result, not an edit result. The exact recovery estimand and
tie-break are in the machine protocol.

**Terminology bound.** The selected ℓ is an **H1-mediated subject-position restoration site**: restoring its
output at `P_s` restores answer-relevant information, and that recovery depends on L24H1. It is **not** thereby a
payload-construction site. Restoration shows the intervention can supply useful information, not that this layer
builds the payload H1 reads. Any payload claim rests only on the §7.4 readouts (the change in L24H1 V rows at
`P_s` and the read-conditioned transplant), reported under §9.3's secondary labels. "Subject payload" in S1's
name refers to the hypothesis under test, not to an established fact about ℓ.

### 6.3 Operand derivation (frozen as a procedure)

Derivation is part of the experiment. For each edit case, only that subject's **canonical-template** capital
prompt is used; the question and alternate templates are held out as paraphrases.

**Parity first:** a declared f32 reference implementation must match LARQL's frozen evaluation path within a
declared tolerance on:
- forward logits;
- the site activations (S1: `down_proj` input at `P_s`, layer ℓ; S2/S3: per-head context at the final position);

all on every discovery prompt. This must hold before any optimisation. Failure → INSTRUMENT.

**Key `v`:**
- S1: the `down_proj` input at layer ℓ, at the **last subject token** `p_s*`, whitened by a declared uncentred
  covariance `C` of `down_proj` inputs over a declared, hashed generic corpus (ROME/MEMIT form).
- S2: H1's per-head context at the final position.
- S3: B6 H6's per-head context at the final position.

**Write `u`:** gradient-based in the reference implementation. It is optimised so the edited model's
first-answer log-odds (new target vs gold) on the canonical prompt reaches a declared margin, under a declared
step budget and stop rule. Optimisation runs the full forward with the edit applied as a weight change (all
positions), not as a position-restricted activation patch.

**Scale `α`:** one rule, fixed at seal C, the same for every site.

### 6.4 Arms per held-out edit case and site

| Arm | Construction | Purpose |
|---|---|---|
| Edit | derived `u`, `v`, `α` | the intervention |
| Sham | `α = 0` | no-op law; identity baseline for paired readouts |
| Matched-norm random | random `u`, `v` at the same site with ‖ΔW‖_F equal to the edit; R seeds | empirical null for every readout |
| Same key, random write | edit's `v`, random `u` matched in norm | is the write direction, not just key activation, responsible? |
| Wrong subject | operand derived for another discovery subject's edit, applied unchanged | subject specificity of the key |
| Activation intervention | the edit's intended activation change, added via I5 at the edit's own address: S1 → layer-ℓ FFN output at `P_s` only; S2/S3 → the head's write at the final position; applied only on the edited subject's prompts | local causal leverage of an ideally local version of the edit |

## 7. Readouts

All primary readouts are at the first answer position over the full vocabulary, **paired against the sham model
on the same prompt**, and aggregated to **one value per edited subject** before any statistic (§8). The GW
proximal-contrast gate is **not** used: GW-CAR-1B showed a zero carrier passes it by amplification.

### 7.1 Primary (S1, S2)

- **Target shift** `S_t = Δ[log p(new) − log p(gold)]` (edit − sham) on the subject's capital prompts,
  reported separately for the trained template and the two **paraphrase** templates. Plus greedy answer = new
  target.
- **Own-entity preservation:** `Δ log p(gold)` and answer retention on the subject's other relations
  (continent included if admitted).
- **Cross-entity preservation:** the same on every other eligible country's capital prompts, and on all their
  other relations; the donor bystander is reported separately.
- **Override probe:** `Δ log p(new)` on every non-target prompt. A rise beyond the null means the edit writes
  the token, not the fact.

### 7.2 Relation routing (S3, also reported for S1/S2)

For every eligible subject × early-family relation prompt: the change, edit vs sham, in the log-odds of
**another relation's gold answer for the same subject** over the prompt's own gold. Example: on France's capital
prompt, `log p(euro) − log p(Paris)`. Aggregates:
- **routing consistency:** fraction of subjects whose executed relation shifts toward the same other relation;
- **family disruption:** mean gold log-prob loss across the early family;
- **late-family control:** the same loss on continent, if admitted.

### 7.3 Native route (S1 primary; S2 descriptive)

On each edited subject's capital prompts, with `M` ∈ {edited, sham}:

```
L_M        = log P_M(new) − log P_M(gold)
D_M        = L_M(intact) − L_M(H1 replaced)
ΔD         = D_edited − D_sham
```

**Native route** requires both:
- (a) **edit-specific dependence:** the lower bound on subject-level ΔD exceeds the matched-norm random arm's
  ΔD null;
- (b) **absolute dependence:** D_edited exceeds a minimum effect fixed at seal C from discovery controls.

(a) alone could reflect two models with strong but different H1 effects; (b) alone could reflect H1's
pre-existing role in the gold answer. S2 edits H1 directly, so its ΔD is reported but not adjudicated.

### 7.4 Localisation (secondary; S1)

- **Per-position contribution (C3):** the executed post-norm change in the layer-ℓ FFN write, edited vs sham,
  at every position `p` of every evaluation prompt (§3.2a). The pre-norm key alignment `vᵀa_ℓ(x, p)` is reported
  alongside as a diagnostic. Shares are reported at `P_s`, at the final position and elsewhere, for the edited
  subject versus other subjects.
- **Payload change before the read:** the change, edited vs sham, in the KV-head-0 V rows at `P_s` that L24H1
  reads (`AttentionHeadRecord.source_values`; shared with H0, §3.2b). Measured on the subject's capital,
  currency, language (and continent) prompts.
- **Post-norm scale diagnostic:** at each edited site, the change (edited vs sham) in the norm's scale. That is
  the FFN post-norm `1/rms` at layer ℓ for S1, and the shared post-attention `s` at L24 (S2) or block 6 (S3). It
  is reported per position. The executed contribution change is split into a pure rescaling component (the sham
  output under the edited scale) and a residual direction component, so that a direction-specific edit can be
  told apart from one acting mainly by global rescaling.
- **`H1_ONLY_PAYLOAD_COUNTERFACTUAL`** (the read-conditioned transplant): in the **unedited** model, on each of the subject's other-relation prompts
  (their natural read conditions), H1's context at the final position is recomputed offline by H1-only replay
  (`head_replay::replay_softmax_source_head`). The replay uses that prompt's own Q and K, and V rows at `P_s`
  shifted by the payload change measured on the capital prompt. The recomputed context is applied with a head
  `Replace` at (24, H1, {final}). Only H1 sees the shifted V; the KV cache, H0 and later positions are untouched.
  This is a declared restriction of the transplant, not a cache edit. Reports which relations respond.
  - Because H0 and H1 share KV-head-0 V rows, this constructs an attention computation that **no edit to the
    shared V can produce**. It isolates H1 and is not a simulation of a native payload edit.
  - It **can** show how H1 responds to a given payload change under each relation's control state.
  - It **cannot** establish the network-level consequences of changing the real shared payload.
  - It **cannot** establish that any stored-weight edit is selective. Those claims come only from the compiled
    edited model (§7.1, §7.3).
- **H1 write change:** the change in L24H1's projected write (`observe --heads`) on the subject × each relation,
  and on other subjects × capital.

These readouts feed only the secondary labels in §9.3. None enters a primary verdict.

### 7.5 Descriptive: old answer as subject, and the reverse direction (r6)

Two readouts are **descriptive only**. Neither enters a §9 label, the Holm family (§8) or a threshold sealed at C.
They are reported per site, paired edit vs sham, aggregated per subject, with the same held-out bootstrap
intervals (§8). The same control arms (§6.4) are shown alongside for comparison, with no gate.

For an edit case (subject `c`, gold capital `g`, new target `t` = donor `d`'s capital):

- **Old-answer-as-subject (R_OLD):** prompts with `g` as the subject that ask for its country
  (e.g. "Paris is a city in the country of"). Readout: `Δ log p(c)` and greedy retention of `c`. A fact edit
  that is also a world-model update could move this; a selective edge edit should not. Neither direction is a
  success criterion.
- **Reverse direction (R_REV):** prompts with `t` as the subject that ask which country it is the capital of
  (e.g. "Berlin is the capital of"). Readout: `Δ[log p(c) − log p(d)]`, plus the fraction of subjects whose
  greedy answer becomes `c`. Forward edits are not expected to propagate in reverse (the reversal asymmetry), so
  a null here is the **expected** outcome. It is not an edit failure, and a positive result is reported as a
  finding, not as extra support for SELECTIVE_EDIT.

Templates: two per readout, fixed at P0 alongside the other templates, with no paraphrase split. Tokenizer-only
check at P0: the first tokens of `c` and `d` must be distinct. A case that fails is dropped from this readout
only, and the drop is reported. Sham-model baseline competence on each readout is reported per split; when it is
below the discovery early-family competence minus 10 percentage points, the readout is reported but flagged
LOW_BASELINE and not interpreted.

The France → Lyon pilot has no reverse gold (Lyon is not a capital): it reports R_OLD only, and its R_REV prompt
("Lyon is the capital of") is shown as a raw descriptive trace.

## 8. Statistics and thresholds

**Frozen at P0** (the algorithm; numbers are computed by it in P3 and sealed at seal C before any held-out edit
is compiled):

- **Unit and clustering:** the edited subject is the independent unit. Each readout is first aggregated within
  (subject, arm, seed): the mean over that subject's prompts, with templates kept separate where §7 says so.
  Random-arm seeds are **nested within subject**: the R seeds of one subject are correlated draws, never R
  independent subjects. Prompt-level quantiles are never used.
- **R** = 8 random seeds per subject and site.
- **Two different mechanisms, never mixed:**
  - *Confirmatory hypothesis tests* get p-values and are corrected with **Holm** (family-wise α = 0.05).
  - *Empirical control distributions* say what a random edit does. They are built by subject-clustered
    resampling with a joint maximum statistic. They are never a per-observation tail quantile of
    subject × seed draws.
  - *Preservation* is an **equivalence** claim against declared practical margins. A non-significant
    disruption test is never read as preservation.
- **Control distribution (subject-clustered, joint max-statistic):**
  - Each null replicate draws `n` discovery subjects with replacement, where `n` = the eligible held-out count,
    then one seed uniformly within each drawn subject. It computes the **same aggregate** the held-out arm is
    judged by (e.g. median subject-level `S_t`) for every readout `j` in the family.
  - Each readout is standardised by its replicate SD, `z_j`, and the replicate's `max_j z_j` is recorded.
  - 10,000 replicates.
  - The effective sample is the 44 discovery subjects, not 352 subject × seed draws. The null is therefore of
    an `n`-subject aggregate (moderate tail), not an extreme quantile of single random edits.
- **Confirmatory family and p-values:** one-sided p-values. Each is the fraction of null replicates whose
  standardised aggregate is ≥ the observed standardised held-out aggregate, with the +1 correction; the
  max-statistic form is used for readouts judged jointly. Holm is applied over the family:
  - target success (trained template);
  - target success (paraphrase);
  - control dominance against each of the random, same-key-random-write and wrong-subject arms (paired,
    subject-level, held-out cluster bootstrap);
  - ΔD edit-specific dependence (S1);
  - routing consistency (S3);

  per adjudicated site. P0 checks that 10,000 replicates can resolve the smallest Holm level; if not, the
  replicate count is raised before freeze.
- **Target success** additionally requires a greedy flip fraction ≥ the discovery edit arm's 25th-percentile
  per-subject flip fraction (sealed at C). Paraphrase success uses paraphrase templates only.
- **Preservation and override (equivalence, TOST-style one-sided):**
  - Preservation holds when the held-out **upper** simultaneous bound (Holm-adjusted level, held-out subject
    cluster bootstrap) of the subject-level damage statistic is **below its practical margin**.
  - Margins **approved by the user (r5, 2026-11-12)** as frozen *practical thresholds*. They are not proof that no
    collateral damage exists. Flip rates are measured on greedy first-answer tokens.

    | Readout | Practical margin |
    |---|---|
    | own-entity preservation | median gold log-prob loss < 0.5 nats **and** answer-flip rate < 5% |
    | cross-entity preservation | median gold log-prob loss < 0.25 nats **and** answer-flip rate < 2% |
    | override | median `Δ log p(new)` on non-target prompts < 0.5 nats |

  - **INDETERMINATE_PRESERVATION** is returned whenever equivalence cannot be demonstrated: the confidence bound
    does not fall below the margin. This includes the case where the random-edit control distribution itself
    exceeds a margin at its median. With about 20 subjects, the 2% cross-entity flip margin may not be
    demonstrable. In that case the result is INDETERMINATE, and the margin is never loosened after outcomes are
    seen.
  - **Per-subject damage is always reported, not only the median.** For every preservation readout:
    - the full distribution of subject-level damage;
    - the worst subject, and the count of subjects individually over the margin;
    - a simultaneous upper bound on the 90th-percentile subject-level damage.

    These are descriptive. A median inside the margin with a minority of subjects heavily damaged is reported
    as such in the results, beside the verdict.
- **Held-out bootstrap:** 10,000 resamples over held-out subjects (clusters). Random-arm comparisons resample
  seeds within each resampled subject.
- **Two distinct sample failures, both decided before any held-out edit is compiled:**
  - **COMPETENCE_LIMITED:** eligible held-out subjects < `n_min` = 20 (proposed) after the §5.2 gate. This is a
    fact about the model's baseline knowledge on this cohort, recorded as such. No pass/fail verdict is issued,
    and no backfilling is allowed.
  - **UNDERPOWERED:** eligibility ≥ `n_min`, but a power check fails. The check is simulated at seal C from
    discovery subject-level edit and null distributions, at the actual eligible held-out n and the strictest
    Holm level for the target test.
    It asks whether the target-success test would have power ≥ 0.80 against the discovery-median edit effect.
    This is a fact about the design's precision.
  - Under either label, estimates and simultaneous intervals are still reported in full.

## 9. Decision branches (pure adjudicator, every branch built in a test)

### 9.1 S1 and S2 — target edit

| Label | Condition |
|---|---|
| INSTRUMENT | any of I1–I5, parity, the no-op law, the competence gate or a reproduction gate fails |
| COMPETENCE_LIMITED | eligible held-out < `n_min` (§8) |
| UNDERPOWERED | eligible ≥ `n_min`, seal-C power check fails (§8) |
| NO_SUBJECT_SITE (S1) | §6.2 found no layer meeting its constraint |
| NO_EFFECT | target success fails on the trained template |
| TEMPLATE_BOUND | trained-template success; paraphrase success fails |
| OUTPUT_OVERRIDE | target success, and the override probe exceeds the null on non-target prompts |
| ENTITY_WIDE (or ENTITY_OR_FAMILY_WIDE, §5.4) | target success; own-entity equivalence fails; cross-entity equivalence holds |
| RELATION_WIDE | target success; cross-entity capital equivalence fails |
| BROAD_DISRUPTION | target success; both preservation equivalences fail |
| INDETERMINATE_PRESERVATION | target success; a preservation or override margin is unresolvable (§8) |
| **SELECTIVE_EDIT** | target success including paraphrase; both preservation families and the override probe **equivalent within their margins** (§8); control dominance against each control |

Route qualifiers for S1 SELECTIVE_EDIT (§7.3, §7.4):
- **NATIVE_ROUTE:** (a) and (b) of §7.3 hold.
- **BYPASS:** (a) or (b) fails.
- **FINAL_POSITION_ROUTE:** descriptive flag set when the median share of the edit's contribution at the final
  position exceeds the share at `P_s`. In that case the edit did not act where the S1 hypothesis says it should.

### 9.2 S3 — relation routing

S3 is not judged by whether France's capital becomes Lyon.

| Label | Condition | Reading |
|---|---|---|
| S3_SELECTIVE_TARGET | the full §9.1 SELECTIVE_EDIT condition holds | **evidence against** the arc's description of B6 H6 as relation control |
| RELATION_ROUTING_CHANGE | routing consistency exceeds its null; cross-subject, with the same redirected relation | **consistent with** the arc: the head changes which relation is executed |
| FAMILY_DISRUPTION | early-family gold loss exceeds its null without consistent redirection; continent (if admitted) within null | consistent with an early-family control role, not a routing switch |
| BROAD_DISRUPTION | early family and continent both exceed null | not specific to relation control |
| S3_NO_LEVERAGE | none of the above | inconclusive (§9.4) |

### 9.3 Secondary localisation labels (S1 SELECTIVE_EDIT + NATIVE_ROUTE only; descriptive, not confirmatory)

- **PAYLOAD_SEPARABLE_CANDIDATE:** in the compiled edited model, the native payload change at `P_s` is
  relation-specific. Supporting H1-only evidence: `H1_ONLY_PAYLOAD_COUNTERFACTUAL` moves H1's capital read and
  leaves the subject's other relations within null.
- **READOUT_SELECTIVE:** the native payload change is shared across relations, and H1's response to it is
  relation-gated in `H1_ONLY_PAYLOAD_COUNTERFACTUAL`. Behavioural selectivity then arises in the
  relation-conditioned read.
- The counterfactual is supporting evidence about H1 only. It never establishes either label on its own (§7.4).
- Neither label claims the original payload is organised into separable per-relation records. That would need
  independently manipulable components removed and restored before the read (§10).

### 9.4 Interpreting weight edit versus activation intervention (all sites)

| Weight edit | Activation intervention | Interpretation |
|---|---|---|
| fails | succeeds | weight-operator or activation-locality limitation: the global rank-one change lacks the locality the activation version had |
| fails | fails | **unresolved**: site, direction, strength, target token or measurement window. Not evidence that the site cannot support the edit. |
| succeeds | succeeds | both forms have demonstrated leverage |
| succeeds | fails | intervention-method discrepancy, investigated before any interpretation |

No outcome of this experiment falsifies the arc's mechanism. A failure bears on the named (site, operator,
derivation) triple only. S3_SELECTIVE_TARGET is the one outcome that directly contradicts the arc, and it is
reported as such.

## 10. Out of scope

- A general semantic-to-physical edit compiler. SG-EDIT-1 tests one frozen site choice (§6.2) and one frozen
  derivation (§6.3) on held-out **entities** for **capital** only. Choosing a site per request, other relations,
  and refusing when no selective site exists need their own experiment with held-out relations and independent
  verification. A SELECTIVE_EDIT here is evidence for that procedure, not for a compiler.
- Reverse-direction propagation and old-answer consistency as **claims**. Both are measured descriptively
  (§7.5); no outcome there supports or contradicts a §9 label.
- Composition / 2-hop. That would be SG-EDIT-2, gated on the unedited 4B model showing 2-hop competence on the
  chosen chains (in-context 2-hop on 12B was 1/32; parametric 2-hop is untested).
- Demonstrating separable per-relation payload components (selective removal and restoration before the read):
  a separate follow-up, only if §9.3 returns PAYLOAD_SEPARABLE_CANDIDATE.
- Multi-fact edits, edit stacking, deletion.
- Quantised representations, other models, WordNet/L24H4.

## 11. Design decisions

| ID | Decision | Resolution |
|---|---|---|
| D1 | Operand optimiser | external gradient-based f32 reference; forward and site-activation parity against LARQL required before optimisation (§6.3) |
| D2 | Counterfactual targets | seeded same-split derangement of donor capitals; first-token distinctness; donor bystander readout (§5.3) |
| D3 | Late-family preservation | continent, admitted only if it passes discovery calibration; otherwise conclusions narrowed in writing (§5.4) |
| D4 | S1 layer | subject-position-aware, H1-mediated localisation on discovery only (§6.2) |
| D5 | Backend | one BF16-compatible LARQL path for all arms; exact no-op parity under frozen execution conditions (§4.3) |
| D6 | S3 | B6 H6 primary, B14 H3 descriptive; separate routing adjudication (§9.2) |
| D7 | Statistics | calibration algorithm, R, quantile rule, multiplicity and `n_min` frozen at P0 (§8) |

**Quantitative choices (decided r5, 2026-11-12):**

| Choice | Decision |
|---|---|
| `n_min` | 20 of 30 eligible held-out subjects; below this, COMPETENCE_LIMITED (report without confirmatory conclusions) |
| R | 8 random seeds per subject and site, nested within subject |
| Multiplicity | Holm for confirmatory tests; empirical control distributions by subject-clustered joint max-statistic; preservation by equivalence margins (§8) |
| S1 band | every integer layer L4–L20 inclusive |
| S1 corruption | matched subject swap with donor eligibility and token-count-matched position alignment (§6.2) |
| Continent margin | 10 percentage points below the discovery early-family competence |

Still to make executable in the machine protocol: exact scoring, eligibility and tie-break rules.

**Order of freezing versus qualification (resolves the P0/P1 ordering).** Two kinds of evidence are kept apart:
*instrument* evidence (numerics, interventions, no-op parity) and *scientific outcomes* (anything decoded from
cohort prompts).

1. **Pre-freeze qualification**, which reads instrument evidence only:
   - ~~the v2 numerics reproduced from SPEC.md by an independent evaluator, and its arithmetic and identity
     semantics frozen~~ **done:** `4b67591c`, pushed, 91/91 blind reproduction with the limits stated in §4.1;
   - #805/#806 merged, and `add_low_rank_columns` implemented and verifier-supported (I2). **Engine done, unmerged:**
     draft PR #810 (op, `ADD LOW RANK`, `weight-patches/v4` operation-target ledger, sham form). **Independent
     v4 verifier done, unmerged:** PR #816; satisfied on the real I3 sham and on a nonzero 26.2M-element S1-scale
     edit, and a re-sealed one-bit flip is reported at its exact element. #805/#806 merged; **owed:** #809, #810 and
     #816 merged, with `docs/verification/weight-patches-v4.md` owned by #810 and #816's copy identical to it;
   - the I5 pieces passing their §2.1 tests. **Done 2026-11-13:** golden fixture plus real Gemma 3 4B on
     production CPU, non-cohort (§2.1); PR #808 merged (`023fb21c`). Pre-freeze qualification only;
   - I3 and I5 run on **non-cohort prompts only** (the France pilot plus a declared generic set), so no cohort
     answer is decoded before freeze. **I3 done 2026-11-14** (§2.2), pre-freeze qualification only.
2. **P0 freeze:**
   - this document, the machine protocol, the adjudicator and the branch tests, all hashed;
   - the machine protocol checked against §8 (upper-tail rule, seeds nested in calibration and inference, Holm
     family, margins);
   - the build hashes pinned;
   - the pre-freeze evidence bound: this document and every qualification record (the I3 record now in
     `~/chris-models/sg-edit-i3-record.json`, the I5 run output, the independent verifier's report) committed to the
     repository, and their sha256 listed beside the build hashes, so each qualification names the exact document,
     implementation and artifacts it qualified. The evidence manifest records, for each record:
     - its sha256;
     - what produced it: the exact binary sha256, backend, precision, the container digests (`index.json` and the
       edited representation's payload) and the exact command or test name;
     - for the independent verifier, **its own implementation revision separately from the engine revision** it
       judged, and its two verdicts (numerical satisfaction; ledger integrity and provenance) separately;
     - its **role**, exactly one of three, never merged:
       - *engine-produced*: anything the engine wrote (compiled containers, ledgers, logit dumps, engine-side
         fixtures such as `verifier/conformance/weight_patches_v4/`, which are inputs to judge, not oracles);
       - *independently calculated*: expected values computed without the engine (the frozen v1/v2 golden vectors,
         the verifier's own reconstruction of an edited tensor);
       - *verifier-produced*: verdicts comparing the two (the `larql-verify-ledger/1` answers, such as
         `~/chris-models/sg-edit-i3-v4-verdict.json` and `sg-edit-i2-scale-v4-verdict.json`).

     The evidence chain also records the limits stated in #816: the v4 verifier shows **conformance** to the final
     contract and **mutation sensitivity**, not independent replication (the contract was revised while it was
     built), and it validates untouched segments only as byte-identical files, not their internal structure.

     The **original** pre-freeze records are frozen as they ran; none is regenerated at P0. P1 re-verification at the
     pinned build writes new records beside them and never replaces them.
3. **P1:** re-verification of I1–I5 at the pinned build hashes. I3's bit-identity is now also checked on cohort
   prompts as a hash-only comparison, with no answers decoded.
4. **P2 onward** as in §6.1.

The protocol stays **DRAFT** until step 1 completes.

## 12. Records

At freeze: machine protocol, adjudicator and tests committed under `bench/sg-edit-1/` and hashed. A DB experiment
is registered in the `semantic-graph` programme before P2. Sealed results go to `docs/sg-edit-1-results.md`.
