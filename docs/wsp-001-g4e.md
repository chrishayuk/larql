# WSP-001 G4-E: behaviour of the enumerated p50c import (DRAFT pre-registration, for approval)

**Status: a draft.** It is not frozen. No problem has been drawn, no executor has been provisioned, nothing has
run.

## What G4-E is, and is not

- **What it is:** a separately pre-registered experiment, outside Stage 2's gate order, run on the weights LARQL
  reconstructed.
  - G1: the container is byte-identical to the published edited checkpoint, 320 of 320 text tensors.
  - G1.4: LARQL executes those bytes within C-1 tolerance.
- **What it is not:** G4. It does not establish that the structured program (G2) produces these weights, or that
  an independent verifier accepts it (G3). It joins Stage 2's evidence only under the existing rules: once G2
  reaches byte equivalence and G3 passes, the bytes are identical, and G4-E's result can stand as G4's.
- **Its report** is labelled G4-E throughout, with the executor named for every number.

**A reduced-sample replication, labelled as such.** The source ran all 500 MATH-500 problems × 4 samples per arm.
G4-E runs 100 problems × 1 sample per arm, paired. It tests whether the effect reproduces, with the power that
sample gives. It is not a re-run of the source's evaluation, and its numbers are never presented as the source's
estimate re-measured.

## Question

> On a pre-registered sample of MATH-500, under the source's sampling protocol, does the p50c-edited model
> reach the 32,768-token cut-off significantly less often than the base model?

## Bank, metric and rule (stage-2 G4's, unchanged)

- **Bank:**
  - 100 MATH-500 problems, drawn by a seeded random sample of `unique_id`s from `HuggingFaceH4/MATH-500`, with
    the dataset revision pinned at freeze;
  - the seed is fixed in FREEZE;
  - 1 sample per problem per arm, paired by problem;
  - the whole bank runs, with no early stopping.
- **Primary metric:** `cut_share`, the fraction of the 100 answers that are **cut**.
  - An answer is cut when the executor reports `finish_reason == "length"` and the generated token count is
    exactly 32,768.
  - Every other ending is not cut. That includes a stop on `<|im_end|>` or any id in the checkpoint's
    `generation_config` `eos_token_id`.
  - An answer that ends neither way, such as an executor error, is **invalid**. It is reported, re-run once with
    the same seed, and if still invalid it counts against the run's validity, not as cut.
  - Prompt tokens are not counted.
- **Pass:** two conditions, each with its own role.
  1. **The effect: McNemar's exact test**, two-sided, α = 0.01, on the paired (base cut, edited cut) table. It
     must show edited below base.
  2. **Agreement with the source's size: a predeclared engineering acceptance range.** Edited `cut_share` must
     lie in **[21.0%, 45.2%]**.
     - **Derivation:** 33.1% ± 2.576 × √(0.331 × 0.669 / 100). This is the normal approximation to the binomial
       sampling spread of a 100-answer proportion, if the true edited rate were exactly the source's 33.1%.
     - **What it is not:** a calibrated 99% predictive interval for this experiment.
       - It ignores the uncertainty in the source's own estimate, about ±1 percentage point at 2,000 answers.
       - It ignores any systematic difference between our executor and the source's.
       - It ignores the normal approximation's error at this n.
     - **How to read it:** "a size consistent with the published one", fixed before any data. A result outside
       it is reported as a size disagreement, even when (1) passes.
  - The band is frozen with this doc and does not change after any data is seen.
- **Secondary (reported, not gated):**
  - accuracy, graded by the frozen grader;
  - mean and median generated length;
  - the paired 2×2 table.
- **Demo-prompt rule (stage-2's):** the first problem, in frozen bank order, where base is cut and edited
  finishes.

## Protocol (the source's)

- **Sampling:** temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.5; at most 32,768 new tokens.
- **Prompting:** the chat template with **thinking explicitly enabled** on both arms. G0.3 found both HF and
  LARQL default to thinking off for this template, so the default must not be relied on.
- **Seeds (common random numbers):**
  - each problem gets one sampling seed, `int(sha256(f"{FROZEN_SEED}:{unique_id}")[:15], 16)`;
  - **both arms use that same seed**, so the pairing differs only by weights;
  - seeds are recorded per request.
- **One request per (problem, arm), no batching across arms.** vLLM's per-request `seed` makes each request's
  sampling independent of how requests are batched. The qualification confirms this (repeat check below).
- **Rendered prompt ids** are recorded per problem.

## Executor (D-1 Option A): proposed vLLM, the source's own executor

**The weights:**
- base: `Qwen/Qwen3.5-0.8B` @ `2fc06364`;
- edited: `RikiyaT/Qwen3.5-0.8B-weight-space-programming` @ `d1671a17`, byte-identical to LARQL's container
  (G0.2 supplementary).

**Qualification before any scored run.** It is recorded, and a failure blocks the run:
1. **Weights, per tensor and per dtype.** The checkpoint stores 284 text tensors as BF16 and 36 as F32: the
   `A_log` and `linear_attn.norm.weight` of the 18 DeltaNet layers. After loading, every text parameter is read
   back from the engine, with fused projections such as `qkv` and `gate_up` split back by their declared layout,
   and classified:
   - **BF16 stored, BF16 loaded:** the bits must be **identical**.
   - **F32 stored, F32 loaded:** the bits must be **identical**.
   - **F32 stored, BF16 loaded:** a **declared conversion**. The loaded bits must equal round-to-nearest-even
     BF16 of the stored F32, computed independently. The tensor is listed by name. It is not "byte-exact".
   - **Anything else is a qualification failure.** That covers an F32 stored and loaded as F16, a BF16 tensor
     whose bits moved, or a parameter that cannot be read back.

   **What the record says.** It lists which tensors run at their stored bits and which run as declared
   conversions. It never says "weights loaded exactly" unless the third class is empty. Whatever vLLM's
   default does to the 36 F32 tensors is what the source's evaluation did too, if it used the same default; the
   source's vLLM version is not recorded in the release.

   **Not a parity claim.** This executor runs in BF16 activations, and LARQL's G1.4 parity is in f32. G4-E's
   numbers are the executor's, on the reconstructed weights. It does not claim that LARQL produces them. This
   point also connects to D7: transformers 5.5 ignored `dtype` on this checkpoint.
2. **Prompt.**
   - For every bank problem, the prompt ids vLLM receives equal HF `apply_chat_template(enable_thinking=True)`.
   - G0.3 already ties those ids to LARQL's.
3. **Sampling.**
   - The effective `SamplingParams` are logged per request and diffed against the protocol.
   - Presence penalty is vLLM's own.
4. **Numerical sanity.** Greedy, with no penalty, on C-1's 8 greedy prompts, base and edited, against the R0 and
   R0-edited streams. This is reported against C-1's bf16 floor; it is a sanity record, not a parity gate.
5. **Edit visibility.** On 2 non-bank prompts, base and edited produce different outputs. This catches loading
   the wrong checkpoint twice.
6. **Seed determinism.** One non-bank prompt is sampled twice with the same seed, once alone and once inside a
   batch of 8. The streams must be identical. If they are not, the seed policy is revised before any scored run.
7. **Throughput, measured.** The tokens per second at batch 100 with long contexts, on the chosen GPU and vLLM
   version, both pinned. This replaces the estimate below.

**Rejected alternatives:**
- **Local HF.** This machine has no fast DeltaNet kernels, so it falls back to torch. 5.3 M sampled tokens up to
  32k context would take days, and HF has no vLLM-identical presence penalty.
- **Local MLX.** The installed mlx-lm 0.29.1 has no `qwen3_5` model and no presence penalty.
- **LARQL-native.** Its reference backend runs at about 1 token/s. Fast backends have no G0 parity yet, and the
  server's API lacks top-k.

**LARQL's part in the result:**
- G0.2: the weights;
- G0.3: the tokens and template;
- G1.4: execution parity;
- a LARQL-native generation of the demo prompt.

## Cost: two approvals, two budgets

**Stage Q, executor qualification only.** It is non-scored and makes no MATH-500 generations.
- **Scope:** qualification steps 1–7, on one CUDA GPU with a pinned vLLM version.
- **Proposed hard cap:** **$5** and **1 wall-clock hour** of leased time, torn down on completion or at the cap.
- **Output:**
  - the qualification record;
  - the **measured** throughput;
  - from it, a measured estimate of Stage S's time and cost.

  These are reviewed before Stage S is authorised.

**Stage S, the scored run.** It is authorised separately, after the Stage Q review and the freeze of this doc.
- **The work:** about 5.3 M generated tokens. Base is about 3.1 M and edited about 2.2 M, from the source's mean
  lengths.
- **Unmeasured estimate:** under 2 GPU-hours. Stage Q replaces this.
- **Proposed hard cap:** **$25** and **4 wall-clock hours**. The cap is firm: a run that hits it is reported as
  incomplete, not extended silently.

## Not established by G4-E

- That LARQL's structured op or verifier is correct (G2, G3).
- Anything about p25c or p10c.
- Generality beyond MATH-500 and this sampling protocol.
