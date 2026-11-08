# Qwen3.5-0.8B on LARQL Metal: capability-gap inventory (2026-11-08)
Source read: /Users/christopherhay/chris-source/larql-vlp-interp @7131de4b (main + unrelated vindex weight_patch edits). Binary run: larql-4a1849a6.
[M]=measured, [S]=read from source. Raw captures in this dir: ops.txt ops-l0.txt ops-l3.txt ops.json probe-*.txt

## Op graph [M: vindex3 ops / --json]
- embedding BF16 [248320,1024], no scale; head tied to target.embedding, no multiplier/softcap
- RMSNorm weight_offset 1.0 (1+w), eps 1e-6: 24 pre_attn + 24 pre_ffn + 1 final (all BF16 [1024])
- GatedDeltaNet x18 (layers != 3 mod 4): 16k/16v heads, dk=dv=128, conv k=4 over 6144 qkv channels, state f32 [16,128,128]=1 MiB/layer + conv history f32 [6144,4]
  in_proj_qkv [6144,1024] BF16, in_proj_z [2048,1024], in_proj_a [16,1024], in_proj_b [16,1024], out_proj [1024,2048], conv1d [6144,1,4] BF16, A_log [16] F32, dt_bias [16] BF16, norm [128] F32
  glue (CPU gated_delta.rs): causal conv+SiLU (:614-676), head-expand (:695-717), beta=sigmoid(b), g=-exp(A_log)*softplus(a+dt_bias) (:723-726), L2norm q,k then q*=dk^-0.5 (:234-256), recurrence decay->kv->delta->write->read (:226-322), gated RMSNorm w*xhat*SiLU(z) plain w (:748-759), out_proj (:776)
- Attention x6 (layers 3,7,..,23): 8q/2kv, head_dim 256, score_scale 1/16, per-head q/k RMSNorm (1+w), MRoPE theta 1e7 rotary_fraction .25 (64 dims) basis RotaryWidth section [11,11,10] interleaved (text: degenerate to partial RoPE), output gate sigmoid sourced from FUSED q_proj [4096,1024] (q|gate per head), k/v [512,1024], o [1024,2048]
- GatedFFN SiLU x24: gate/up [3584,1024], down [1024,3584]
- Totals: 187 matrices (90 GDN + 24 attn + 72 FFN + head); 320 tensors = 18*14 + 6*11 + emb + final_norm

## Backend families
1. Device interpreter (`metal`, `metal-mxfp4[-all]`, `metal-nvfp4[-no-head|-ffn]`): exec/device.rs DevicePlanBackend; GPU gemv only, CPU production glue; KV + recurrent state on host.
2. Lowered (`metal-lowered[-ffn|-no-head|-mxfp4|-mxfp4-ffn|-f16]`): exec/metal_lowered/* + larql-compute-metal/src/lowering; one CB/token, device KV; softmax-only.
3. Kimi mixed stack (not reachable from exec --backend for Qwen): exec/stack_metal.rs, DeviceState::{Kda,Mla}; device KDA layers + CPU MLA.

See handback report for the status table, gap ranking and PR sequence.
