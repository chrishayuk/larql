# Qwen3.5-0.8B on LARQL Metal: inventory and plan

The inventory is in `inventory.md`. It covers the source at `7131de4b` and probe runs of the pinned
`larql-4a1849a6`. These are the facts that drive the plan, with the ones I re-checked marked.

## The model's ops

- **Layers:**
  - 18 Gated DeltaNet layers: 16 key / 16 value heads of 128, a conv1d of width 4, f32 state [16,128,128];
  - 6 gated full-attention layers: 8 query / 2 KV heads of 256, rotary on 64 dims, the output gate fused
    into `q_proj`, q/k RMSNorm.
- **Shared ops:** 24 SwiGLU MLPs, (1+w) RMSNorm, and a tied embedding that is also the head.

## What each Metal path does today

**The `metal` interpreter** (matmuls on the device, glue on the CPU):
- It refuses the GDN projections. They reach the f32-only reference projector, which is why `metal-nvfp4`
  panics instead of refusing.
- It refuses the fused q/gate projection.

**`metal-lowered`** (fully resident):
- It refuses any non-softmax layer.
- It refuses rotary-width partial RoPE and MRoPE.
- Its output-gate binding has no check on where the gate comes from. Once those refusals are lifted, it would
  run silently wrong.

**Weights.** Both paths narrow BF16 to **F16** at load.
- Measured on the base checkpoint:
  - 266,897 text-matrix elements (3.6e-4 of 752 M) are not exact in F16, and 15,889 of them flush to zero;
  - the worst tensors are `embed_tokens` (54,169) and L0 `in_proj_qkv` (16,172, of which 14,345 go to zero);
  - in the p50c edited tensors, 63 of the 130,188 edited elements are inexact in F16.
- **So the F16 path does not execute the published weights.** A `bf16_gemv` shader exists already.

**Other gaps:**
- No GDN state on the device.
- No chunked prefill.
- The device does greedy argmax only. The host `Sampler` has temperature, top-k, top-p, the penalties and a
  per-request seed.

**What can be reused:**
- the Kimi KDA Metal kernels and their device-state plumbing: conv+SiLU, L2 norm, softplus decay, beta, the
  [H][D][D] recurrence (fits 128×128) and the gated norm. GDN needs three changes: a per-head scalar decay, a
  SiLU norm gate, and a single conv stream;
- the rope shader's `rotary_dim`;
- `sigmoid_gate_multiply`;
- the KDA device-against-scalar test harness.

## Decisions I recommend

1. **Native BF16 weights on the device for Qwen3.5,** at their stored bits. Not F16 narrowing.
   - F16 stays available as an alternate, declared representation, but it is never used for G4.
   - F32 vectors (A_log and the GDN norms) stay F32 at their stored bits, as the host path already keeps them.
2. **Correctness first on the interpreter path** (device matmuls plus CPU glue). Then GDN kernels. Then the
   fully lowered path for speed.
3. **GPU fidelity is calibrated separately from C-1.**
   - Before any GPU parity verdict, a pre-registered GPU tolerance is set, using the frozen R0 references and
     LARQL's CPU reference.
   - C-1 and every frozen WSP-001 record stay unchanged.

## PR sequence (each reviewed independently; each has CI and coverage)

| PR | Content | Acceptance |
|---|---|---|
| A | Make the `metal-nvfp4` panic a typed refusal. Add an explicit gate-source check on the lowered path, so lifting a refusal later cannot run silently wrong. | Tests for both. A Qwen3.5-shaped fixture is refused by name. |
| B (M1) | Give the interpreter a device projector for the GDN projections, with **BF16 gemv** at stored bits. Split the fused q/gate on the host, as `production` does. | The whole model runs under `--backend metal` with no refusal and no CPU matmul. `layer-diff` against the CPU reference on the frozen prompts is reported, not yet gated. |
| C (M1) | GDN Metal kernels, adapted from KDA, plus a device recurrent and conv state. | Against `step_inner`, prefill and decode over at least 6 tokens, with state read back at 1e-5, the KDA harness's bar. A falsifier per kernel arm. |
| D (M2) | A pre-registered **GPU tolerance protocol**, then the parity run: every layer, the state and the logits, on base and edited, against R0 and LARQL CPU. | Frozen before the run. A failure is reported, not tuned. |
| E (M2) | Long trajectories (512 to 4k tokens), state drift, and resume from a checkpointed state. | No unexplained divergence. |
| F (M1/M3) | Lowered path: an inv_freq table for rotary width, the fused q/gate de-interleaved at load, a GDN layer arm, BF16 residency. | Parity with B/C at the D tolerance. |
| G (M3) | Performance: chunked GDN prefill, fusion. A measurement matrix (prefill and decode tok/s, latency, memory at 1k/8k/16k/30k) against MLX on the same workload, with the precision and batching differences stated. | Measured. No equivalence claims across configurations. |
| H (M4) | Sampling: device top-k feeding the host sampler. Order and presence penalty checked against vLLM (penalty on generated tokens only, before temperature; then temperature, top-k, top-p). A per-request RNG independent of the batch. | Independent sampler tests, and replay of the same seed alone and inside a batch. |

**What stays as it is:** G2/G3 work continues on its own track (PR #748 is in review). G4-E is not started until
the native backend passes D, E and H. G0.6 runs unchanged.
