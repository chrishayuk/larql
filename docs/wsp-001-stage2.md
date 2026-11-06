# WSP-001 Stage 2: reproduce a published weight-space program in LARQL

**Status: DRAFT. NOT FROZEN.** Two items block the freeze. Both are in the last section:
- C-1: calibrate the parity tolerances for G0;
- D-1: decide which executor runs the behavioural gate (G4).

Until the freeze, change anything below. After it, the gates, thresholds and forecasts are fixed, and a
miss is recorded as a miss.

Programme: WSP (weight-space programming). Stage 1 evidence is at `~/chris-models/wsp001/stage1/README.md`.
It covers a 7-element hand edit on Qwen3-0.6B Q8_0, independent checkers, and 15/15 injected faults
rejected. `UPDATE WEIGHTS` merged in #699.

## The claim under test

> LARQL can express, apply and independently verify a meaningful weight-space program, a structured
> transformation of stored weights with no training, and the program changes a measurable behaviour
> of the model in the direction the published experiment reports.

The claim is about the **toolchain**: expression, application, verification, reversibility. The
published benchmark gains are not the claim. We do not set out to reproduce the MATH-500 number. The
behavioural measurement only shows that the program we express is the one that matters.

## Not claimed

- That LARQL, or any agent driving it, discovers edits. That is the separate milestone, Stage 3.
- That the edit teaches mathematics. The source's own evidence says it removes an obstacle:
  - On the p50c practice confirmation, 576 of 579 rescues were answers that had been truncated.
  - Accuracy on answers the base model already finished was unchanged.
- Anything about models other than `Qwen/Qwen3.5-0.8B` at the pinned revision.

## Facts this draft rests on (checked 2026-11-05)

### The source experiment

Source: `github.com/RikiyaT/lm_understand-logs`, `exp8_math/`, read on 2026-11-05.

- **Base model:** `Qwen/Qwen3.5-0.8B`, revision `2fc06364715b967f1860aea9cf38778875588b17`, the text tensors
  `model.language_model.*`. The evaluated checkpoint is `RikiyaT/Qwen3.5-0.8B-weight-space-programming`,
  revision `d1671a178705bcab7644806d23c535517f35723b`. Its `config.json` is byte-identical to the base's.
- **The 10, 25 and 50-pass results are three different edits.** They are not one edit at three
  budgets. A "budget" is the number of forward passes the agent had *during discovery*. It is not an
  evaluation parameter.

  | run | passes | edit | form | MATH-500 acc | cut share |
  |---|---|---|---|---|---|
  | unedited | — | — | — | 7.9 | 93.0 |
  | p10c | 10 | `W' = W − 1.5·u(uᵀW)` on 30 output matrices (attn + MLP), layers 8–22 | rank-1, global | 12.3 | 87.2 |
  | p25c | 25 | zero the 256 output columns of attention head 7, layer 15 | column zeroing | 14.1 | 86.4 |
  | p50c | 50 | `W' = W − α·u ⊗ (m ⊙ uᵀW)`, α = 6, m = 64 selected columns, `down_proj` of layers 15 and 19 | column-masked rank-1 | 48.1 | 33.1 |

  The cut share is the fraction of MATH-500 answers cut off at 32,768 tokens (`eval/*/merged.json`,
  `math500.cut_share`).
- **What p50c changed:** 2 tensors, both `[1024, 3584]`, 64 columns each, so 131,072 touched entries.
  After BF16 rounding, 130,188 differ from base: 65,260 in L15 and 64,928 in L19.
  - Base sha256: L15 `ef60d2c6…1cca`, L19 `638eedeb…c3e`.
  - Edited sha256: L15 `82e2d733…ee53`, L19 `8ef3c61b…2eb2`.
  - Source: `runs/p50c/edit/manifest.json`.
- **What is published for p50c:**
  - the exact sparse BF16 diff (`edit.npz`: flat indices and new BF16 bits);
  - the 64 column indices per layer (`work_notes/frozen_weights_manifest.json`);
  - α = 6 and the formula (`tool_calls.jsonl`, rows 90 and 97; `final_choice.json`: `KEEP frozen_top64_alpha6`).
- **What is NOT published:** the direction `u`. It lived in `/work/repetition_directions.pt`, and the
  release excludes the work folders. So **no published artifact states the p50c program in structured
  form.** It exists only as its BF16 result.

  The p10c edits are published as rank-1 factors, plus fixups at the entries where rounding differs.
- **Arithmetic of the original:**
  - Astra computed in float32 torch: `w` is f32 from BF16, `u` is f32, `writer = u @ w`, masked,
    `w − α·outer(u, masked)`.
  - It submitted float32 tensors, and the evaluation cast them to BF16.
- **Wall clock:** p50c took 20.3 h from its first turn to its last, including a 4.7 h outage at turn 154.
- **Evaluation protocol:**
  - vLLM, chat template with thinking enabled;
  - temperature 0.6, top_p 0.95, top_k 20, presence penalty 1.5;
  - at most 32,768 new tokens;
  - MATH-500 sampled 4 times per problem.

### LARQL today

- **Admission, measured** with `larql vindex3 plan hf://Qwen/Qwen3.5-0.8B` (semantics_version 23,
  headers only, 12.95 MB staged):
  - `text_generation` is **admissible, 0 blocking**.
  - The whole model is inadmissible, with 14 blocking findings: 7 in the vision tower and 7 in the
    multi-token-prediction head. None is reachable from a text forward pass.
  - So the encode path is `vindex3 encode --capability text-generation`, as for Qwen3.8-27B.
- **Execution precedent:** Qwen3.8-27B is the same `qwen3_5` family. It reproduces HF logits on the
  reference backend: rel_rms 6.3e-3, cos 0.99998, argmax equal (2026-08-24).
  - PARITY-FLOOR-1 is still open: an unexplained 1e-3 to 9e-3 per-layer rel_rms, growing with depth.
  - Where Qwen3.5-0.8B differs from Qwen3.8, none of these is exercised by any existing gate:
    - `linear_num_value_heads == linear_num_key_heads == 16`, so the DeltaNet `repeat_interleave`
      factor is 1, not 3;
    - `tie_word_embeddings: true`;
    - hidden size 1024 and intermediate size 3584;
    - full attention with 8 heads over 2 KV heads, `head_dim` 256;
    - an output gate fused into `q_proj`.
- **`UPDATE WEIGHTS` (#699):**
  - BF16 canonical only, sparse elements only;
  - `MAX_PATCH_ELEMENTS = 4096` (`weight_patch/mod.rs`);
  - patching an already-patched container is refused (`AlreadyPatched`).
  - The p50c sparse diff is 130,188 elements. The current op cannot import it.
- **Export:** `COMPILE … INTO MODEL` is unsupported on VINDEX3. There is no path today from a LARQL
  container to safetensors.

## Design invariants

These hold for every gate.

1. **Immutability.** The base container is never modified. Every candidate is a new container, or a
   patch file bound to the base by its identity digest.
2. **Against base, never stacked.** Every Stage 2 patch applies to the pinned base. Stage 2 needs no
   patch-on-patch composition, so the `AlreadyPatched` refusal stays. Composition is a Stage 3 concern.
3. **Revert means selecting the base.** Reverting never computes an inverse. An inverse would be
   inexact in BF16, because rounding is not invertible. Reverting is selecting the base artifact, and
   G3 proves the selected artifact is byte-identical to the original.
4. **The patch states the transformation.** A structured patch carries the op, its operands (direction,
   columns, scale), the precision and operation-order contract, and the expected result hashes. It
   does not enumerate 131,072 values. An enumerated form exists only as (a) the import of the published
   diff and (b) fixups, and both are labelled as such.
5. **The verifier recomputes, never trusts.** It derives the transformed weights itself from the base
   bytes and the patch's operands, using its own implementation of the arithmetic contract, and only
   then compares hashes. The writer's hashes are cross-checked against that recomputation.

## Gates

A gate runs only after the one before it passes. A failed gate stops the stage and is reported first.

### G0: model compatibility and parity

Nothing touches weights until G0 passes.

- **G0.1 Admission.** `vindex3 plan` at the pinned revision reports `text_generation` admissible with 0
  blockers, recorded with its semantics_version. Measured as passing on 2026-11-05; re-run at freeze.
- **G0.2 Byte identity.** Every `model.language_model.*` tensor in the container's BF16 canonical
  segment is byte-equal to the safetensors tensor (sha256 per tensor, over every text tensor). The two
  `down_proj` hashes must equal the published `base_sha256` values above.
- **G0.3 Tokeniser and template.** For every prompt in the G0 bank, rendered through the chat template
  with thinking enabled, the token ids LARQL produces equal HF `AutoTokenizer` +
  `apply_chat_template(enable_thinking=True)`.
- **G0.4 Numerical parity** against HF transformers at a pinned version. The fp32 forward runs from the
  BF16 weights, with the eager attention path and the recurrent (non-chunked) DeltaNet kernel unless
  C-1 shows the choice is irrelevant. All metrics accumulate in f64.
  - Bank: 32 sequences of 128 tokens, half from the MATH train split and half from text that repeats.
    The selection rule is frozen with this doc.
  - Per-layer residual census (all 24 layers, every position): rel_rms and cosine.
  - Final logits (all 248,320 entries, every position): rel_rms, cosine and top-1 agreement.
  - **Thresholds: set by C-1, not borrowed from Qwen3.8.**
- **G0.5 Discrimination. This gate cannot be waived, and passing G0.4 does not satisfy it.** It
  makes parity meaningful for this experiment: LARQL's disagreement with the reference has to be
  small next to the edit's effect. Otherwise no later gate could attribute anything to the program.
  Metric and aggregation were fixed on 2026-11-05, before any edited model was read:
  - **Inputs:** C-1 sets A and B (`bench/wsp-001/c1/protocol.json`), every position.
  - **Reference:** C-1's R0 configuration, with HF fp32 loaded through `text_config`.
  - **Edited:** the published p50c checkpoint, loaded the same way.
  - **Planes:** the L15 output (the first plane the edit touches), the L19 output, the final norm
    output, and the logits.
  - **Ratio, per plane:** the numerator is the max over positions of rel_rms(LARQL-base vs R0-base).
    The denominator is the median over positions of rel_rms(R0-edited vs R0-base). Pass: ratio
    ≤ 0.1. Worst case over typical case is the conservative direction.
  - **Logits, additionally:** max over positions of KL(R0-base ‖ LARQL-base) ≤ 0.1 × median over
    positions of KL(R0-base ‖ R0-edited).
  - Report every ratio, whether it passes or fails. A plane that fails fails the gate. Choosing other
    planes after the fact is not allowed.
  - **Near-zero denominator** (added 2026-11-06, still before any edited model was read):
    - If a plane's median edit effect is at or below that plane's C-1 rel_rms tolerance, the plane's
      outcome is **INDISTINGUISHABLE**. Under this protocol, the edit's typical effect cannot be
      reliably separated from the disagreement permitted between legitimate implementations.
      - C-1 measures that cross-implementation disagreement. It is not statistical noise.
      - INDISTINGUISHABLE does **not** mean the edit has no measurable effect, and it does not mean
        the edit failed behaviourally. It is a statement about this criterion's resolution.
    - INDISTINGUISHABLE fails the gate, but it is reported apart from **EXECUTION_ERROR**, where the
      numerator is too large against a measurable denominator.
    - Neither outcome may be relabelled as the other.
  - **Reporting** (not pass conditions; they make a failure interpretable):
    - the numerator and the denominator separately, not only the ratio;
    - the full distribution of edit effects (p1, p10, p50, p90, p99, max), per plane and per C-1
      input category (chat_math, prose, loop, code, random_ids, chunk_boundary, long_loop);
    - the same distributions for LARQL-vs-R0 on base;
    - for any failure, which side drives it: a numerator above the C-1 tolerance points at
      execution, and a denominator near the floor points at a sparse edit.

    A sparse edit that acts strongly only in loop contexts can fail on the median while being
    reproduced accurately. The report must make that case visible. It does not convert it to a pass.
    A failed general discrimination criterion is a different finding from an ineffective
    intervention. If the per-category reporting shows the effect concentrated where the edit is
    meant to act, a task-specific discrimination test may follow. It is a **separate experiment,
    pre-registered on its own**. It never replaces G0.5 or revises it after the fact.
  - G0.5 runs on the base model only. Correct execution of the *patched* model is G1.4: edited LARQL
    against edited HF, with the G0 thresholds. Passing G0.5 does not stand in for G1.4.
- **G0.6 Greedy decode.**
  - 8 prompts × 256 new tokens, base model, LARQL vs HF.
  - The token streams must be identical, or diverge only at a position where HF's top-2 logit margin
    is below τ. τ is fixed by C-1.
  - Report the first divergence for each prompt.
- **G0.7 Named falsifiers.** One gate test for each of the Qwen3.8 differences listed above:
  - DeltaNet repeat factor 1;
  - tied embeddings;
  - the per-head interleaved `q_proj` output-gate split at `head_dim` 256.

  Each must fail when its semantics are deliberately broken. A test that cannot fail does not count.

### G1: patch reproduction (import)

- **G1.1** Import each published edit (p50c, p25c and p10c) as an enumerated LARQL patch against the G0
  container. Write a new container for each.
  - p50c needs at least 130,188 elements per patch, so raise the cap or add an import form for the
    published diff. Record which.
  - p10c imports in its published form: rank-1 factors in f64, applied one rank at a time, then BF16
    round-to-nearest-even, then fixups.
- **G1.2 Three-way byte identity**, per edited tensor. These must agree:
  - (a) the tensor in `RikiyaT/Qwen3.5-0.8B-weight-space-programming` (p50c only, the published
    checkpoint);
  - (b) `apply_edit.py` from the published diff;
  - (c) the LARQL patched container's canonical bytes.

  The pass condition is sha256 equal to the manifest's `edited_sha256` for all three. Every
  *unedited* tensor stays byte-equal to base.
- **G1.3** Run the Stage 1 representation and exactness checkers on each imported container.
- **G1.4** Repeat G0.4 and G0.6 on the **edited** p50c container, against HF on the published edited
  checkpoint. Same thresholds as G0.

### G2: native structured operation

Implement in Rust/LQL. The Python writer from Stage 1 stays a prototype.

**The op family.** It covers all three published edits, so the vocabulary isn't shaped by one case.

| op | operands | covers |
|---|---|---|
| `REMOVE DIRECTION` | `u` (in output space), scale α, optional column set `S` | p50c (with `S`), p10c (without `S`, α = 1.5) |
| `ZERO COLUMNS` | column set `S` | p25c |

Exact LQL syntax is decided at implementation time.

**The arithmetic contract** is part of the patch and checked by the verifier:
- Operands are stored at their declared precision, `u` as f32 or f64.
- The computation is done in f64: `w64 = f64(bf16 base)`, `c = uᵀ w64[:, S]`, `w64[:, S] −= α · u cᵀ`.
- A single BF16 round-to-nearest-even at the end.
- Reduction order is declared, sequential over rows.
- The patch records the base and result sha256 values for each tensor.

**`u` for p50c has to be recovered.** It is not published. Recover it from the published diff:
- rank-1 fit of `Δ[:, S]` against `W[:, S]`, restricted to `S`;
- normalise `u` to unit length;
- solve α by least squares and check it against the published α = 6.

Record the recovery residual. The recovered `u` is an **estimate**, so G2 has two outcomes. The
report names which one each tensor reached.
- **Mathematical equivalence.** The structured op applied to base reproduces the published result
  within BF16 rounding. Report:
  - the count and fraction of entries whose bits differ from `edited_sha256`;
  - the maximum difference in ulp;
  - whether every differing entry is exactly 1 BF16 ulp from the published value.
- **Byte equivalence.** The structured op plus an explicit, labelled fixup list reproduces
  `edited_sha256` exactly. This is the same scheme the source uses for p10c.

**Recovery is not pre-registered as small.** BF16 rounding discards information, so the recovered
`u` need not be unique, and the size of the correction list is a measured result, not an assumed
small residual. G2 reports three separate things:
- (i) whether a mathematically plausible direction was recovered: the residual of the rank-1 fit,
  how stable `u` is across fitting choices, and how well α agrees with the published α = 6;
- (ii) whether that direction, with no corrections, reproduces the published transformation: the
  count, fraction and ulp histogram of differing entries;
- (iii) the size of the correction list needed for byte equivalence.

The verifier evaluates the correction list independently. Every correction must sit at a touched
entry (column in `S`), and must take the result to the published bits. A correction outside `S`
fails the patch.
- A working hypothesis, not a pass condition: roughly 1% of touched entries flip by one ulp. Recovery
  noise of about 2⁻⁹·|Δ|/√64, against a BF16 half-ulp with Δ ≈ 10% of ‖W‖, gives that figure.
- p25c is the exception: it is exact by construction (zeroing), so any differing entry there is a
  defect.
- p10c, with its published factors, should reproduce the source's own fixup count.

### G3: independent verifier

- **G3.1** A separate implementation in `transformer-verifiers/dev/wsp001/` that imports nothing from
  LARQL or from the writer. It reads base safetensors bytes and a structured patch's operands, applies
  the arithmetic contract with its own code, and recomputes each result tensor. Its BF16 rounding is
  a separate formulation from LARQL's (frexp-based, as in Stage 1).
- **G3.2** Pass condition: the verifier's recomputed bytes equal LARQL's container bytes for every
  edited tensor, and its hashes equal the patch's declared hashes. The declared hashes alone are never
  accepted.
- **G3.3** Inject at least 15 faults, and each must be rejected:
  - wrong column, wrong sign of α, `u` perturbed by 1 ulp;
  - wrong rounding mode, f32 instead of f64 accumulation;
  - patch bound to the wrong base, fixup at a wrong index;
  - an untouched tensor modified, the result hash forged to match;
  - plus at least six more, listed at freeze.
- **G3.4 Revert.** Selecting the base after a patched run gives byte-identical tensors to the original
  container. Run a fresh process with no overlay, and its logits must be bit-identical to G0's base
  run.

### G4: behavioural reproduction

Run this on the p50c program as expressed by G2. Where byte equivalence holds, the bytes are the
same as G1's.

- **Metric:** `cut_share`, the fraction of answers reaching 32,768 new tokens, paired by problem and
  sample index, base vs edited. Accuracy is secondary and reported alongside.
- **Protocol:** the source's sampling parameters, chat template and thinking setting, as above.
- **Bank:** a pre-registered subset of MATH-500, drawn by a seeded random sample of problem ids
  frozen with this doc. 100 problems × 1 sample per arm.
  - Cost estimate: base ≈ 100 × 30,868 ≈ 3.1 M tokens, edited ≈ 2.2 M tokens.
  - The source effect is 93.0% → 33.1%. At n = 100 paired, a McNemar test separates that by a wide
    margin, while a null-sized effect stays well inside noise.
  - Run the whole bank. No early stopping.
- **Pass condition:** the edited cut share is significantly below base (McNemar, two-sided, α = 0.01),
  and the point estimate lies in a band frozen at freeze time.
- **Secondary arms,** only if D-1's executor makes them cheap: p10c and p25c on the same bank. Each is
  reported separately and labelled as a different edit.
- **Executor:** see D-1.

## Stage 3, a separate milestone that does not block Stage 2

Blind agent discovery. The agent gets the LARQL toolchain plus diagnostics, never the published `u`,
columns or edits. The question is whether it finds an edit with a comparable effect on held-out
problems. Stage 3 needs patch composition and a cost ledger for the edit-evaluate-revert cycle. It gets
its own freeze. Nothing in Stage 2 waits for it.

Carried into the Stage 3 recon (a note, not a gate):
- **Two evaluation tiers.**
  - *Exploration:* a warm-loaded model, small diagnostic sets, reversible patches. It only
    selects candidates.
  - *Validation:* frozen held-out sets, the reconstruction verified independently, G0-class
    numerics, behavioural regression. Only this tier supports a claim.
  - A result from the exploration tier is never reported as a finding.
- **Engineering target:** the measured wall time of one complete patch → evaluate → revert cycle.
  C-1 exposed potentially substantial evaluation costs and sensitivity to execution configuration
  (discovery log D10). Stage 3 will measure, under controlled conditions, whether evaluation
  dominates the complete patch → evaluate → revert cycle. That is measured only after the G0
  numerical gates resolve.
- **Revert must be exact.** Reverting a candidate restores the exact original execution state,
  including every cached or derived representation the edit touched, so candidates cannot
  contaminate one another. This is a Stage 3 requirement and gets its own check at that freeze.

## The demonstration (video)

The demonstration must be on-protocol, not curated:
1. A short LQL program of 2–3 statements applies `REMOVE DIRECTION` to the base.
2. The verifier passes.
3. The same prompt is generated on base and on edited.
4. Revert, and show the bytes are identical.

The prompt is the **first** problem, in the frozen order, from the G4 bank where the base run is
cut off and the edited run finishes. This rule is fixed at freeze, so the demo cannot be
cherry-picked. Generation length is honest: show the real token count, and do not crop out the loop.

## Open before freezing

- **C-1 Calibrate the parity tolerances (blocks G0.4–G0.6).** Protocol frozen in `docs/wsp-001-c1.md`
  and `bench/wsp-001/c1/FREEZE.json`.
  - The floor comes from HF-vs-HF disagreement only, across the supported precisions, kernels and
    devices, on calibration set A.
  - Tolerances are T = 3 × the floor, by a fixed rule. They are validated on holdout set B, with set
    C in reserve.
  - **No LARQL measurement informs any tolerance.** An earlier version of this draft allowed "the
    measured LARQL value plus a 2× margin". That was tuning to the system under test, and it has
    been removed.
  - G0.5 discrimination stays a separate gate.
- **D-1 Executor for G4.** Generation runs about 5 M tokens at 32k context.
  - The recommendation is to run G4 on vLLM or HF, fed safetensors **materialised by the G3 verifier**
    and proven byte-equal to the LARQL container's tensors. LARQL's execution claim rests on G0 and
    G1.4 parity, plus a LARQL-native greedy run of the demo prompt.
  - The alternative is LARQL-native generation. That needs a measured tokens-per-second figure for
    `qwen3_5` at 0.8B on Metal, and G0 parity on that backend first.
  - Either way, the report states which executor produced each number.
- **Gaps to close in code** (for scoping, not gates):
  - the element cap and an import form for published diffs;
  - the `REMOVE DIRECTION` and `ZERO COLUMNS` ops;
  - the patch carrying its arithmetic contract;
  - `represent` dropping the provenance record (from Stage 1);
  - a container-to-safetensors materialisation path, either in LARQL or in the verifier.
