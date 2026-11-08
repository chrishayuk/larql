# WSP-001 Stage Q-L: local GPU executor reconnaissance (non-scored)

Date: 2026-11-07. Machine: M3 Max, 128 GB. Only made-up prompts were used; no MATH-500 prompt, no set C, no
scored run. About 75 minutes of compute, run alongside G0.6 and other jobs (load average about 12), so every
timing was taken under contention.

Labels: **M** = measured, **S** = read from source, **N** = not established. The evidence is in `out/`, and the
scripts are in `scripts/`.

**Verdict:** no local executor can run the strict G4-E protocol as written.

**vLLM's reference semantics (S, vLLM main `v1/worker/gpu/sample`):**
- presence penalty first, on fp32 logits, over generated tokens only, with no window;
- then temperature, then top-k, then top-p over the tempered top-k distribution;
- then a Gumbel draw seeded per request.

## LARQL Metal (pinned binary `larql-4a1849a6`; source origin/main `8ccf4181`)

1. **Model:** unsupported.
   - M: `metal-lowered-f16` refuses with "layer 0 carries `linear_attention`, which this lowering has no kernel
     for".
   - M: the plain `metal` backend refuses with "no CPU projection kernel consumes f16 weights".
   - S: there is no Metal Gated DeltaNet kernel.
2. **Weights:** N. 3. **Sampling:** S. `SamplingConfig` follows vLLM's order, but `vindex3 exec` has no sampling
   flags and the server has no `top_k`. 4–5. N.
6. **Fidelity:** N. A GPU path does **not** inherit the G0.4 and G1.4 parity, which was established on the CPU
   reference backend only.
- **Aside (M):** the CPU `production` backend runs at about 27 tok/s greedy. Its first 8 tokens equal HF fp32,
  but its head runs as Q8 rather than the stored bits.

## MLX (mlx-lm 0.32.2, mlx 0.32.4, in a fresh venv)

1. **Model (M):** `qwen3_5` loads, including the Metal DeltaNet kernel, and its output is coherent.
2. **Weights (M):**
   - all 36 F32 tensors stay F32, with their bits unchanged, and 241 tensors in total keep their stored bits;
   - 18 conv1d tensors are transposed only;
   - **61 norm weights are rewritten to `bf16(w+1)`** where HF computes `1+w` in fp32. This would need to be
     declared or patched.
3. **Sampling:** the built-in sampler **does not match** vLLM (S).
   - It applies top-p before top-k, on untempered values.
   - Its presence penalty uses a 20-token window over prompt and output.
   - A replacement sampler written in vLLM's order exists, but it is not checked against vLLM (N), and it drops
     top-k ties.
4. **Repeatability (M):**
   - Run alone twice with the same seed, the streams are identical over 512 tokens.
   - Alone versus inside a batch of 8, they **diverge at token 53** (re-checked). The cause is in the forward
     pass, so G4-E qualification step 6 fails unless batch composition is fixed and recorded, or B = 1.
5. **Speed (M):** total sampled tokens/s.

   | depth | B=1 | B=8 | B=32 | B=64 | B=128 |
   |---|---|---|---|---|---|
   | 0 | 59 | 322 | 604 | 815 | 1051 |
   | 8k | 93 | 305 | 451 | 548 | 608 |
   | 16k | 54 | 91 | 256 | 192 | 176 |
   | 30k | 77 | 136 | 141 | 111 | 29 (104 GB) |

   The numbers are noisy under contention.
6. **Fidelity (M):**
   - Prompt ids with thinking enabled equal HF's on both prompts.
   - Greedy over 32 tokens against HF fp32: 32/32 on one prompt. The other diverges at token 22, where HF's
     margin is 0.268 and MLX has an exact bf16 tie.

## PyTorch MPS (torch 2.14, transformers 5.5)

1. **Model (M):** greedy matches HF fp32 32/32 on both prompts, in both bf16 and fp32. It runs through the
   plain-torch DeltaNet fallback.
2. **Weights (M):**
   - loaded as bf16, the 36 F32 tensors become BF16;
   - loaded as fp32 through `text_config`, they are exact.
3. **Sampling (S):** the order matches vLLM, but there is **no presence penalty**; it would need a custom
   processor.
4. **Repeatability:** N.
5. **Speed (M):** 10–13 tok/s per sequence, and about the same per sequence at B = 8. At 8k context, 12.9
   tok/s.
6. **Fidelity (M):** as row 1.

## Estimates for 100 problems × 2 arms (about 5.3 M tokens; estimates from the table above, not runs)

| executor and policy | wall time |
|---|---|
| MLX at B = 32, ideal continuous batching | about 4–5 h |
| MLX at B = 32, fixed batches | 6–10 h |
| MLX at B = 1 | 16–27 h |
| MPS | at least 15–18 h |
| LARQL GPU | not possible today |

**Usable only for exploratory footage, or under a revised and separately labelled protocol:** MLX with the
replacement sampler, a fixed recorded batch composition or B = 1, and the norm conversion declared or patched.
It is not the strict G4-E replication.
