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
