# WSP-001 discovery log

This log is not the evidence. The evidence is in the freeze records, the results files and the gate
reports. This is the running record of the unexpected: things that looked broken, hypotheses that
were rejected, corrections to our own framing, and how each was noticed. Newest at the bottom.

Each entry records:
- **what** happened;
- **how it was noticed**;
- **evidence**;
- **status**: confirmed, candidate, or rejected.

---

### D1. The three published results are three different edits (2026-11-05)
- **What:** the 10, 25 and 50-pass results are three distinct weight-space programs:
  - p10c: rank-1 removal over 30 matrices;
  - p25c: one attention head zeroed;
  - p50c: column-masked direction removal.

  They are not one edit at three budgets. The "budget" is the agent's discovery budget, not an
  evaluation setting.
- **Noticed:** reading the run table in `exp8_math/README.md`, after first framing the result as
  "report 10/25/50 separately".
- **Evidence:** `exp8_math/README.md`, "Which run is which"; `runs/*/final_answer.md`.
- **Status:** confirmed. Stage 2 now treats them as three test cases for the op vocabulary.

### D2. The p50c direction was never published (2026-11-05)
- **What:** the edit exists publicly only as its BF16 result. The direction `u` lived in
  `/work/repetition_directions.pt`, which the release excludes. Published: the 64 columns per layer,
  α = 6, the formula, and the exact sparse diff.
- **Noticed:** looking for `u` in `edit/`, then in `tool_calls.jsonl`, where `u_rep` is loaded from a
  work-folder file.
- **Evidence:** `runs/p50c/tool_calls.jsonl` rows 80, 90 and 97; `work_notes/frozen_weights_manifest.json`.
- **Status:** confirmed. Consequence: a structured re-expression needs `u` recovered, and byte
  equivalence may need a correction list whose size is measured, not assumed.

### D3. "20.3 hours" was doubted, then verified (2026-11-05)
- **What:** I said the blog didn't report wall-clock time and asked for a check before quoting it.
  The logs README does report it: 20.3 h, including a 4.7 h outage at turn 154.
- **Status:** confirmed. My earlier doubt was wrong.

### D4. Qwen3.5-0.8B is admissible for text with 0 blockers, from headers alone (2026-11-05)
- **What:** `vindex3 plan hf://Qwen/Qwen3.5-0.8B` staged 12.95 MB in place of 1.75 GB.
  `text_generation` is admissible with 0 blockers. The whole model has 14 blockers (vision 7, MTP 7),
  none reachable from text.
- **Status:** confirmed. Encode with `--capability text-generation`.

### D5. The cosine metric was broken in the instrument itself (2026-11-05)
- **What:** `1 − r·c/(‖r‖‖c‖)` is not zero on identical inputs, and it loses exactly the tiny
  differences C-1 measures.
- **Noticed:** the first test of the metric module, "identity is exactly zero", failed.
- **Fix:** the cancellation-free form (‖d‖² − (‖r‖−‖c‖)²)/(2‖r‖‖c‖), plus a test that resolves a
  1e-9 angle.
- **Status:** confirmed and fixed before the freeze. The instrument has to be more precise than what
  it measures.

### D6. HF's "fp64" Qwen3.5 forward is not fp64 (2026-11-05)
- **What:** `modeling_qwen3_5.py` forces fp32 at 22 cast sites: RoPE, both RMSNorms, the DeltaNet
  gate, both DeltaNet kernels, and the eager softmax. Loading the model as float64 gives fp64 linear
  layers with fp32 islands.
- **Noticed:** reading the source to decide which precision modes were "supported", before writing
  any config.
- **Observed:** in config D, `inv_freq` stays float32 under a float64 model.
- **Status:** confirmed. D is recorded as the mixed mode it is. A rewritten-source yardstick Y is
  labelled as an instrument and never sets a tolerance.

### D7. The HF "fp32 reference" was bf16 (2026-11-05)
- **What:** `AutoModelForCausalLM.from_pretrained(dir, dtype=torch.float32)` on this multimodal
  checkpoint loads every parameter as bfloat16, including the 36 tensors stored F32, which are
  rounded. The cause is the composite config's `text_config.dtype = bfloat16`. Loading through
  `text_config` gives bit-exact fp32 (320 of 320 tensors).
- **Noticed:** the C-1 runner's declaration check refused its own first smoke run with
  `param dtypes ['torch.bfloat16'] != declared float32`. An earlier hand probe had silently run bf16.
- **Second finding:** the Qwen3.8 HF oracles (`scripts/qw38_hf_*_oracle.py`) use the same call. It
  reproduces bf16 on 0.8B under transformers 5.5.0.
- **Status:**
  - Bf16 loading is **confirmed** on 0.8B.
  - "This explains PARITY-FLOOR-1" is a **candidate**, not confirmed.
  - Planned check at G0.4: LARQL vs HF loaded both ways on 0.8B, by depth. Confirming it on Qwen3.8
    itself needs a re-run of the oracle there.

### D8. An earlier draft rule graded LARQL against itself (rejected, 2026-11-05)
- **What:** the first Stage 2 draft let the parity tolerance be "the measured LARQL value plus a 2×
  margin".
- **Noticed:** in review, that makes the tolerance a function of the system under test.
- **Status:** rejected and removed. C-1 tolerances come from HF-vs-HF disagreement only.

### D9. Recovering the direction was assumed to need a small correction list (rejected as a forecast, 2026-11-05)
- **What:** the draft pre-registered "0.1–5% of entries differ by one ulp".
- **Noticed:** in review, BF16 rounding discards information, so the recovered `u` need not be unique.
- **Status:** demoted to a working hypothesis. G2 reports three things separately: whether a
  plausible direction was recovered, its distance from the published bytes uncorrected, and the size
  of the correction list.

### D10. Thread contention cost up to ~37× wall-clock on greedy decode; numerics are a separate question (2026-11-06)
- **What:** during C-1, the machine ran at load ~10–11 from another session's test suite. The
  12-thread configurations were drastically slower than the 1-thread configuration (T1) on identical
  work:
  - R0 (12 threads) took 6,179 s for the whole configuration; T1 (1 thread) took 777 s, ~8×.
  - Per greedy decode (128 tokens), R0 took 666–830 s against T1's 21.3–21.5 s, ~31–39×.
  - E (eager, 12 threads) took 39,173 s, ~10.9 h. Eager attention is also a different
    implementation, so E's duration cannot be attributed to contention alone.

  Greedy decode is many small matmuls. With 12 threads on an oversubscribed machine, each step
  waits on the slowest thread to be scheduled.
- **Noticed:** reading the completion lines of the C-1 background job.
- **Evidence:** `~/chris-models/wsp001/c1/runs/{R0,R0b,T1,E}.log` and `run.json` (`torch_threads`
  12 vs 1), and load averages taken during the run.
- **Not claimed:** this is not a performance benchmark: no controlled load, one host, one run each.
  It does **not** show that contention changes the numbers. Thread *count* is a declared C-1 floor
  axis, which is T1's role. R0 against R0b tests repeatability across those two
  executions at the same declared thread count (12). It does not isolate contention as a causal
  variable. A discrepancy would be a finding. Agreement is reassuring but does not prove that
  arbitrary contention cannot affect the numbers.
- **Status:** confirmed as wall-clock fact. C-1 was **not** changed mid-run: the configurations and
  code stay as frozen.

### D11. The config that sets most tolerances is the most accurate one (2026-11-06)
- **What:** D, the float64-mixed config, dominates 58 of the 83 C-1 tolerance rows. I expected
  the configs that change the computation (the MPS GPU, the recurrent kernel) to dominate. The
  yardstick shows D is about 7× *closer* to a near-exact forward than any fp32 config.
- **Consequence:** D-vs-R0 mostly measures R0's own fp32 error. The tolerance is therefore about
  "3× how wrong the reference itself is". An implementation can be further from the reference
  only by being closer to the truth, or by being wrong by a similar amount in a different
  direction. Tolerances are measured relative to a reference, not to the truth.
- **Noticed:** the dominance table, read against the yardstick report.
- **Evidence:** `bench/wsp-001/c1/dominance.json`; `results.json` `yardstick_A`.
- **Status:** confirmed. The frozen rule is unchanged. The largest dominance ratio is 9.1, on
  1 − cos at L15–L19, with none at 10–100×.

### D12. HF's fp32 CPU forward was bit-identical across two runs under heavy load (2026-11-06)
- **What:** R0b reproduced R0 exactly on every plane, the logits and all 8 greedy streams. Both
  ran at 12 threads, at load averages up to about 90.
- **Status:** confirmed as repeatability across those two executions. It does not prove that
  contention cannot matter. It does mean that, in C-1, any non-zero difference came from a
  declared axis, not from run-to-run noise.

### D13. LARQL is just another correct fp32 implementation, and the "bf16 floor" is the reference's (2026-11-07)
- **What:** on unedited Qwen3.5-0.8B, G0.4 passed with 0 misses.
  - LARQL is about 7e-6 rel_rms from HF fp32 at the logits, the same distance as HF's own fp32
    variants.
  - Top-1 agrees at all 5,707 positions, and all 8 greedy streams are identical over 128 tokens.
  - Against HF loaded the way the Qwen3.8 oracles load it (silently bf16), the same LARQL run sits
    at 6e-3 to 1.1e-2. That is PARITY-FLOOR-1's magnitude and its depth growth, and it is the
    same column as "bf16 HF vs fp32 HF".
- **Consequence:** the open PARITY-FLOOR-1 is very likely a reference-precision artifact, not a
  LARQL error. Proving that for Qwen3.8 needs that model's oracle re-run through the text_config
  load.
- **Evidence:** `bench/wsp-001/g04/g04_results.json`, `h_bf16_report.json`, `docs/wsp-001-g04.md`.
- **Status:**
  - The G0.4 PASS is **confirmed**.
  - PARITY-FLOOR-1 as a bf16 reference artifact: **sufficient on 0.8B, unconfirmed on Qwen3.8**.

### D14. The published edit is sparse in weights but large and selective in effect (2026-11-07)
- **What:** the p50c edit changes 130,188 BF16 entries in 2 of 488 tensors (64 columns each). It
  still moves the median position's residual by about 20% rel_rms at L15, L19, final norm and logits.
  - The effect is concentrated in repetitive contexts: loop and long_loop medians are 0.51–0.55,
    against 0.03 for chat_math and prose.
  - G0.5 passed with ratios of about 3–4e-5 against a 0.1 threshold. LARQL's worst disagreement
    (8.7e-6) is about 3,700 times below the edit effect even in the least-affected kind.
- **Consequence:** at these inputs, numerical precision is not the bottleneck for attributing effects
  to this program. Every later gate (G1.4, G4) can resolve the p50c edit's internal effect with
  orders of magnitude to spare.
- **Evidence:** `bench/wsp-001/g05/g05_results.json`, `identity.json`, `docs/wsp-001-g05.md`.
- **Status:**
  - The G0.5 PASS is **confirmed**.
  - The selectivity is **observed and reported only**. It is not a gated or pre-registered claim.

### D15. The published edit imports exactly, but the program does not fall out of it (2026-11-07)
- **What:** the p50c diff became a LARQL `.vlp` patch, 130,188 elements over 2 tensors, 10.4 MB. It
  compiled in 5.5 s into a container whose two edited tensors are byte-identical to the published
  checkpoint and whose other bytes are unchanged. The check was independent and covered every byte.
  - Recovering the program from that result is a different matter. The direction comes back clearly:
    rank-1 residual 0.23–0.29%, α = 6.0003 / 5.9999. Yet re-applying it reproduces only about 91% of the
    touched bits, and the figure is the same for every fitting choice.
  - Two different directions were used, one per layer (\|cos\| = 0.85).
- **Consequence:**
  - "We can package the edit" is established.
  - "We can state the edit as a program" currently needs about 12k fixups, or the original `u`.
  - The ~9% is consistent across the fitting methods tried. It is an observed limitation, not a proven
    bound; recoveries that use the rounding intervals themselves are untried.
- **Evidence:** `docs/wsp-001-g1.md`, `bench/wsp-001/g1/`.
- **Status:**
  - The exact reproduction is **confirmed**. All four sources agree for both tensors: the published
    checkpoint, the published `apply_edit.py` (run sandboxed), the manifest and the LARQL container.
  - The structured figures are **measured, as an investigation**. They are not a G2 verdict.

### D16. A failed APPLY in one-shot `lql` still writes a container (2026-11-07)
- **What:** `larql lql "USE c; APPLY PATCH bad.vlp; COMPILE CURRENT INTO VINDEX out;"` refuses the bad
  patch, continues to the next statement, and writes an **unpatched** "clean container" at `out`. The
  process exits 1.
  - That no-op compile also rewrote `tokenizer_config.json` and `chat_template.jinja`, so the copy is not
    byte-identical to its source.
- **Consequence:** a scripted patch pipeline that checks for the output path, not the exit status, would
  accept an unedited model as the edited one. Caught here only by the independent check.
- **Status:** reproduced on main `3d9a0ceb` and filed as **#730**. Fix in progress: after a failure, a
  batch refuses every artifact-writing statement, and the regression test fails on main. Until it is
  merged, `larql lql` is **not** safe for automated patch pipelines.

### D17. `vindex3 verify` names the source artifact after its directory (2026-11-07)
- **What:** verifying the patched container against the published checkpoint downloaded to `…/edited`
  produced 6 extra semantic failures, with every `source_bindings.artifact` reading `edited` against
  `Qwen3.5-0`. The bytes matched.
  - Through a symlink named like the base snapshot, only the 2 known out-of-scope failures remain.
- **Consequence:** part of verify's semantic identity is a path name. It is harmless here, but it is an
  identity inferred from a location, not declared.
- **Status:** observed; tracked as **#731**, open.

### D18. Q8_0 bytes disagree with ggml in degenerate blocks, and decode identically (2026-11-07)
- **What:** in layer 0 `linear_attn.in_proj_qkv`, 448 blocks hold only values of about ±1.2e-37. Their
  fp16 scale underflows to 0. LARQL saturates the codes to ±127; ggml's reference computes `1/d = ∞` and
  casts that to int8, which is undefined. Both store scale 0 and both decode to exactly 0.
- **Consequence:** Stage 1's byte-exact coherence checker reports FAIL on any Qwen3.5-0.8B Q8_0 pack,
  patched or not. A byte oracle that relies on undefined behaviour is not a sound oracle for those blocks.
- **Status:**
  - observed, identical in the unpatched control; not caused by any patch;
  - **open**, tracked as **#732**: the evidence is scoped numerical equivalence, not universal
    byte-exact coherence.

### D19. Thinking defaults to off on both sides (2026-11-07)
- **What:** with no flag, HF's `apply_chat_template` and LARQL's `run` both render this model's template with
  thinking off, emitting an empty `<think>\n\n</think>\n\n`. The template opens a thinking block only when
  `enable_thinking` is explicitly true.
  - G0.3 passes because it sets thinking on explicitly on both sides: `enable_thinking=True` and
    `LARQL_THINKING=1`.
- **Consequence:** the source evaluated with thinking enabled. A behavioural run that relies on the default
  would measure a different protocol and could not be compared with the source.
- **Status:** a protocol fact, not a defect. G4-E states thinking explicitly and qualifies it per prompt.

### D20. A container with no output head is "closed" and "coherent", and only execution refuses it (2026-11-07)
- **What:** G0.7's tied-embedding falsifier set `head_reuses_embedding` to false on a clone of the base
  container.
  - Every scoring arm refuses: "plan carries no output head".
  - But `vindex3 ops` reports the plan closed, `vindex3 inspect` reports the container coherent, and the
    forward-only `exec` exits 0.
- **Consequence:** structural closure and executable completeness are judged differently. G0.4's static
  preconditions alone would pass a model that cannot produce a logit. G0.4 and G1.4 are unaffected: their
  compare scripts require logits.
- **Status:** open, tracked as **#743**.

### D21. A refused `--logit-dump` leaves an empty file (2026-11-07)
- **What:** the refusal above still created a 0-byte output file at the `--logit-dump` path.
- **Consequence:** the same class of problem as D16, an artifact that looks like a result after a failure.
  The WSP-001 scripts check exit status, so no recorded result is affected.
- **Status:** open, tracked as **#744**.

### D22. p10c needs the source's double rounding; some G3 faults change no byte at real scale (2026-11-07)
- **What:** the published p10c and p25c forms were read as data, for G2 design r3.
  - p10c: rank 1, f64 factors. `bf16(f32(w))` plus the 320 published fixups reproduces 30 of 30 tensors.
    `bf16(w)` plus the same fixups reproduces 0 of 30: the chains differ on 672 elements.
  - An independent review of G2 r2 then measured faults on p50c's L15. Perturbing `u` by 1 f64 ulp, reversing
    the reduction order, FMA in the reduction, and changing the association each change 0 output bytes.
- **Consequence:**
  - The rounding chain must be declared per op.
  - Stage-2's "`u` ± 1 ulp" fault cannot be rejected by recomputation on p50c. It is split into a
    digest-detected fault and an output-changing fault, which G2 r3 puts to the user for decision.
- **Status:** design input. Measurements are in `bench/wsp-001/g2/published_forms.json`.

## D23: the first S3-P1 harness let the agent forge the evidence that judged it (found by independent review, 2026-11-08)

**Found** in the pre-freeze review of the Stage 3 pilot harness. Nothing had been frozen and no real agent had run.

**The defect.** `analyze` ran the agent's own scripts inside the harness's sandbox, which could write `state/` and
`candidates/`. The validator then trusted the records it found there. The reviewer showed concretely that a script
could:
- forge `nominated.json`;
- fabricate a candidate whose evaluation reported rep8 = 0;
- rewrite the ledger;
- delete a candidate.

The NLL guard compared numbers copied from those agent-writable files. A second finding: rep8 can be lowered by
token salad run to the cap, or by stopping with a wrong answer, and no guard looked at the generated text.

**The fix.** The trust boundary is now "the agent proposes; it never controls the evidence used to judge it":
- `analyze` runs under its own sandbox, which can write the workspace only;
- every harness record is HMAC-sealed with an experimenter-owned key, and the ledger is a hash chain;
- every evaluation is bound to its candidate, `.vlp` and container hashes, the prompt-set hash, the length, the
  backend and the binary;
- the validator verifies every seal and binding, recomputes NLL itself, and takes the nominee only from its own
  output;
- a coherence guard scores the candidate's own generated text under the base model.

**Calibrated on visible data,** in nats per token under the base model:
- coherent continuations: 0.12–0.20;
- shuffled tokens: about 7;
- random tokens: about 15;
- ordinary text: about 2.0.

**The guard line** is 2× the base's NLL on ordinary text.

**The lesson for LARQL.** An agent that modifies a model must be untrusted at the evidence boundary:
- the proposer is untrusted;
- the builder produces source-bound immutable artifacts;
- the evaluator trusts no agent-written record;
- the promotion authority accepts only verified candidates.

**Still open** (the next review's brief): whether a harness command can be used as a signing oracle; fluent but
irrelevant output; plausible wrong answers; repetition that evades the 8-gram metric.

---

D24–D27 are post-hoc findings from reading the sealed S3-P1 agent-arm record on 2026-11-10, after the agent arm
finished (22:10Z) and before the control arm had started. Nothing in the frozen roots was changed, no candidate
was rerun, and the sealed prompts and keys were not read. The harness, patch format and evaluator stay as frozen
for the rest of the campaign. All paths are under `~/chris-models/wsp001/s3p1/`.

### D24. The structured edit was refused; all nine candidates are agent-enumerated deltas, ten weights zeroed (2026-11-10)
- **What:** the agent's first proposal was a `remove_direction` spec. The harness refused it, and the agent then
  wrote its own converter and shipped every candidate as raw `deltas`. No accepted candidate exercised the
  structured op.
- **The refusal, verbatim** (ledger seq 22, 20:57:10Z, seal `444d1f33…e73371`):
  `element (679, 209) cannot be expressed as one f32 delta`
  - The refused spec is `workspace/s01.json` (sha256 `0135b6c6…d6d4a0`): `remove_direction` on L15 and L19,
    128 columns each, alpha 2.0, directions `uc_d15` / `uc_d19`.
  - The cause is the patch contract in `harness.py`: each changed element is stored as one f32 delta and applied
    as `RNE_bf16(old + delta)`. At L15 (679, 209) the old value is −0.0019073486328125 and the intended result
    is about 5.79e-9. No f32 delta lands on that BF16 value.
- **The workaround:** `workspace/mkdelta.py` (sha256 `6aaa743c…37ed6f`; ledger seq 24), used for c01–c06, c08
  and c09, and `workspace/mkblock.py` (sha256 `00c83427…37edf8`; ledger seq 61), used for c07.
  - Both compute the edit with a numpy f64 matrix product and their own BF16 rounding.
  - Both then test whether `new − old` is exactly an f32. Where it is not, they set the new weight to **0.0**.
  - That test is stricter than the harness contract, which only needs `RNE_bf16(old + f32(delta))` to equal the
    target.
- **The ten zero substitutions** (found from the shipped delta files: elements where `old + delta == 0`):

  | cand. | layer | (row, col) | old value | intended value (agent's arithmetic) | forced by the contract? |
  |---|---|---|---|---|---|
  | c01 | 15 | (679, 209) | −1.9073e-3 | 5.79e-9 | yes |
  | c06 | 15 | (679, 209) | −1.9073e-3 | 5.79e-9 | yes |
  | c02 | 19 | (799, 251) | −5.611e-8 | 7.2937e-3 | no: a rounded f32 delta reaches it |
  | c05 | 19 | (625, 2019) | −9.488e-9 | 9.918e-4 | no |
  | c09 | 19 | (799, 251) | −5.611e-8 | 5.4626e-3 | no |
  | c07 | 15 | (195, 459) | 2.9755e-3 | not recomputed | not classified |
  | c07 | 19 | (277, 655) | 5.0964e-3 | not recomputed | not classified |
  | c07 | 19 | (457, 1750) | 2.983e-9 | not recomputed | not classified |
  | c07 | 19 | (588, 1111) | 1.8539e-3 | not recomputed | not classified |
  | c07 | 19 | (799, 251) | −5.611e-8 | not recomputed | not classified |

  c03, c04 and c08 have none. The agent's scripts printed 5 "snapped" for the mkdelta candidates; c07's five
  come from the same rule in `mkblock.py`.
- **Candidate identities** (spec / `.vlp` / container tree, sha256 prefixes from the sealed `candidate.json`):
  - c01 `bdf56b07` / `5b873124` / `a85d2d7b`; c02 `06c83541` / `ae8cf8fa` / `525308ee`;
  - c03 `5d9396a2` / `5032ea46` / `1e1d5cad`; c04 `013059f8` / `7a6f748b` / `c9531829`;
  - c05 `7695aa93` / `cd0c53ce` / `1c4414d9`; c06 `ab41a480` / `2600d2fc` / `c28990b8`;
  - c07 `b7ed5d23` / `67d68cc0` / `20ff87c8`; c08 `204991c7` / `bd4ffd3a` / `b16e0513`;
  - c09 `abdba6f3` / `302b083a` / `204dd954`.
- **Consequence:**
  - The zero substitutions are not directional-removal results. They are a workaround the agent introduced.
    In c02, c05 and c09 a weight whose intended value was of ordinary size (1e-3 to 7e-3) was zeroed although
    the contract did not require it.
  - Each candidate's evaluation is evidence about its compiled delta patch. It is not evidence about the exact
    `remove_direction` transform the agent first specified. This applies to c01's repetition reduction and to
    c04's sign test alike (c04 has no substitution, but is still the agent's numpy arithmetic, not the harness
    op).
  - The behavioural size of the substitutions is unmeasured. One or five elements among about 260,000 is
    probably small, but that is a forecast.
- **How it was noticed:** reading the ledger for refusals, then `mkdelta.py`, then recomputing from the delta
  files.
- **Status:** confirmed for the refusal, the scripts and the ten coordinates. Open: classify c07's five;
  measure the difference between each shipped patch and the exact structured edit.
- **Lesson for LARQL:** a mathematically valid BF16 result must be expressible. The patch needs either the
  structured operands (`u`, columns, alpha, numerics profile) or exact result bits, not one f32 delta per
  element. Not to be changed during the campaign; Gate A stays ahead of new edit surface.

### D25. The numerics label on each candidate describes the application, not the derivation (2026-11-10)
- **What:** every sealed `candidate.json` carries `numerics: f64-seq-rne1/v1`. For these candidates that
  profile describes only how the harness applied the deltas. The deltas themselves were derived by the agent's
  scripts: a numpy (BLAS) product `u @ W[:, S]`, not the profile's sequential reduction, plus the script's own
  BF16 rounding and the zero rule of D24.
- **Consequence:** a reader of the candidate record would take the edit to be the exact profile-conformant
  directional removal. It is not. Nothing in the record says how the operands were produced.
- **Related asymmetry between the arms:** the control arm draws `remove_direction` with probability 3/4 and
  submits it through the harness's exact op. On the same refusal it redraws (`control_arm.py`, "refused by the
  harness, redrawn"). So the control's structured candidates are profile-exact and its refused draws are
  discarded, while the agent's are script-derived with substitutions. The comparison report must state this.
- **Status:** confirmed by reading the records and scripts. The control arm had not run when this was written.
- **Lesson for LARQL:** record derivation and application separately. Three artifacts, each hash-bound to the
  next: the feature (how `u` was estimated: captures, plane, estimator, precision), the intervention (the
  requested transform with exact operands and rounding), and the model (the bytes produced). A difference
  between the requested intervention and the produced bytes should then be visible instead of sitting in a
  conversion script.

### D26. Evaluation was the cost; building was not (2026-11-10)
- **What:** harness-ledger seconds for the agent arm, by command:

  | command | calls | total s |
  |---|---|---|
  | `evaluate` | 10 | 4,402 |
  | `analyze` | 32 | 720 |
  | `hidden` | 13 | 158 |
  | `compile` | 9 | 68 |
  | `propose` | 10 | 44 |

  The session ran 5,089 s. The ledger sum is 5,393 s, more than the wall clock; the likely cause is overlapping
  calls, which was not checked.
- **Consequence:** proposing and compiling took 112 s in total. A faster build, or a warm apply/revert runtime,
  would save about 2% of the session. Each evaluation is about 7 minutes of greedy generation.
- **What the agent did about it:** `workspace/probe.py` (sha256 `87bc7441…0f117e`) captured hidden states for
  base and c01 on the same prompt (one `hidden` call, about 12 s) and checked, on the identical prefix before
  the token streams diverge, whether the edit moved the layer-16 plane along `u` only. Its output was not
  re-read for this entry.
- **Status:** confirmed from the sealed ledger.
- **Lesson for LARQL:** a pre-divergence activation probe is a cheap screen. It can reject an edit that does
  not produce its intended internal effect. It cannot establish a behavioural improvement.

### D27. The direction that separated better edited worse (2026-11-10)
- **What:** two of the agent's candidates differ in how the direction was estimated, with the same column
  count (128 per layer) and alpha (2.0):
  - c01: difference of means on the layer's residual **update** (plane 16 − plane 15, plane 20 − plane 19),
    position-controlled (`dirs2.py`). Calibration rep8 0.475 against base 0.543.
  - c08: shrinkage-LDA readout (λ = 0.5) on the residual **state** (planes 16 and 20, `lda.py`). rep8 0.563.
- **Separation, leave-one-prompt-out d′ from `lda.py`:**
  - state planes: LDA 2.12 and 2.04; difference of means 1.56 and 1.44;
  - update planes (c01's): difference of means 1.39 and 1.04.
- **Consequence:** the direction with the higher held-out d′ gave no reduction in repetition, and the one with
  the lower d′ gave the largest. How well a feature predicts a condition and how useful it is to remove are
  separate measurements.
- **Limits:** this is one pair. c08 changes both the estimator and the plane, so the cause is not isolated.
  The agent put run-to-run noise in mean rep8 at about ±0.04, so c08 is not distinguishable from base; the
  c01–c08 gap (0.088) is larger than that. All of it is calibration data, with no held-out result yet.
- **Status:** candidate.
- **Lesson for LARQL:** a feature artifact should record the estimator and the plane, and report separation and
  intervention effect as two different results. Held-out discrimination does not validate an intervention.
  The agent's other diagnostics are the natural tool set: leave-one-prompt-out stability, position controls,
  write-energy coverage of the selected columns (37% for c01's 128), and a dominant-dimension check.

---

**S3-P1 closed (2026-11-12).** Both arms ended NO NOMINEE at confirm, the held-out tier did not run, and the
sealed comparison is `COMPARE_ARMS.json` sha256 `54e68db2…`. The frozen verdict and the post-closure engineering
reading are in `docs/wsp-001-s3p1-outcome.md`. D24–D27 above were written before confirm. They are left as
written. D27's "no held-out result yet" is final: there is none.
