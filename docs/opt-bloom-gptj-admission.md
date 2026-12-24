# OPT, BLOOM and GPT-J admission

Status: OPT and BLOOM are implemented on the CPU backends. Precedent:
[GPT-1 and GPT-NeoX](gpt1-gptneox-admission.md).

## OPT: reference semantics

Read from the configs of `facebook/opt-125m` and `facebook/opt-350m`, the
125M checkpoint's tensors, and transformers 5.5.0 (`modeling_opt.py`).

| | OPT |
|---|---|
| Block | GPT-2's sequential pre-norm block with separate Q, K, V |
| Position | learned table of `max_position_embeddings + 2` rows; position `p` reads row `p + 2` |
| FFN | ungated ReLU, width `ffn_dim`, biased |
| Biases | `enable_bias` covers Q, K, V, output and both FFN projections |
| Norms | LayerNorm with bias, epsilon 1e-5, a final norm |
| Output head | tied by default |

The 350M checkpoint alone sets `do_layer_norm_before: false` and
`word_embed_proj_dim: 512` against a hidden width of 1024. The first is
GPT-1's block and runs. The second needs `project_in` and `project_out`,
which LARQL has no operator for, so the plan refuses it.

## OPT: ways to be silently wrong, and what stops each

Rows marked "control" are run by `opplan/exec/tests/block_form/opt.rs`: an
independent f64 forward makes that one mistake, and must land at least 20
times further away than the parity tolerance.

| Mistake | What stops it |
|---|---|
| Position `p` read from row `p` | `InputPositionEncoding::LearnedAbsolute.row_offset`, applied once when the table is loaded; control |
| The table's two extra rows accepted as two more positions | the table must hold `max_positions + row_offset` rows, and a position past the last is refused |
| ReLU run as a GELU | the declared activation is judged; control |
| The 350M block run as a pre-norm one | `do_layer_norm_before` read and probed; control |
| Biases dropped, or assumed | `enable_bias` read; closure holds the shipped tensors to it |
| The embedding projections ignored | `word_embed_proj_dim` read and refused when it differs from the hidden width |

A reader that predates `row_offset` expects `max_positions` rows, finds two
more, and refuses the container.

## OPT: refusals

- The plan names the key: `word_embed_proj_dim` other than `hidden_size`,
  `layer_norm_elementwise_affine: false`, and an activation LARQL does not
  know.
- Lowered Metal: "the lowering has no ungated kernel for activation Relu".
- The Metal interpreter: "FFN projection biases are not lowered on this
  backend; run the reference or production backend". Without biases it names
  the activation.
- `opt-350m`'s config: "word_embed_proj_dim — parsed, but VINDEX3 carries a
  different value at Component.hidden_size", and no placement rule owns
  `project_in` or `project_out`.
- GGUF export, attention-head replay, and `INSERT ... MODE COMPOSE`.

## BLOOM: reference semantics

Read from `bigscience/bloom-560m`'s config and tensors, and transformers 5.5.0
(`modeling_bloom.py`).

| | BLOOM |
|---|---|
| Block | sequential pre-norm, as GPT-2's |
| Position | ALiBi: a score loses `slope[head]` per position of distance. No key states it |
| Token embedding | through a LayerNorm with weight and bias before layer 0 |
| Q, K, V | fused inside each head, as GPT-NeoX's |
| FFN | tanh GELU, width `4 * hidden_size`. No key states either |
| Biases | every projection and every norm |
| Output head | tied |

The slopes for `n` heads: with `p` the largest power of two up to `n`, the
first `p` heads take `2^(-8/p)`, `2^(-16/p)` and so on. The rest take the
first, third, fifth and later odd terms of the series `2p` heads would have.

The reference adds `slope * key_position` where LARQL subtracts
`slope * distance`. The two differ by a constant within each row, which the
softmax removes.

## BLOOM: ways to be silently wrong, and what stops each

Controls are in `opplan/exec/tests/block_form/bloom.rs`, whose miniature has
six heads so that both slope series run.

| Mistake | What stops it |
|---|---|
| No position at all | `PositionPolicy::Alibi`, which every executor either applies or refuses; control |
| A rotary at the parser's default base | the family states its policy; resolution test |
| One slope series for a head count that is not a power of two | slopes held to the reference's own values; controls for one series and for consecutive terms |
| The bias added with the wrong sign | control |
| The embedding norm skipped, or its bias dropped | closure requires both tensors when the norm is declared, and refuses them when it is not; controls |
| `query_key_value` split in thirds | `FusedOrder::PerHead`; control |
| The exact GELU | control |
| Branches added to their norms' outputs | `apply_residual_connection_post_layernorm: true` refused; control |

## BLOOM: refusals

- The plan names the key: `apply_residual_connection_post_layernorm: true`
  and `slow_but_exact: true`.
- An embedding norm that is missing or lacks its bias, and ALiBi beside a
  score softcap or attention sinks.
- Lowered Metal: the embedding norm, then ALiBi.
- The Metal interpreter: "FFN projection biases are not lowered on this
  backend; run the reference or production backend".
- GGUF export, attention-head and source-head replay, and
  `INSERT ... MODE COMPOSE`.

Six Megatron keys are preserved and change nothing, because the reference
reads none of them: `attention_softmax_in_fp32`, `bias_dropout_fusion`,
`masked_softmax_fusion`, `offset_alibi`, `skip_bias_add` and
`skip_bias_add_qkv`.

## Parity on the real checkpoints

`scripts/model_qualification.py` against Hugging Face float64. Each number is
the largest log-probability difference over the whole vocabulary and every
position. The records are in [model-qualification/](model-qualification/).

| Model | Backend | 8 tokens | 64 | 300 | HF float32 |
|---|---|---|---|---|---|
| OPT 125M | `reference` | 1.3e-4 | 1.3e-4 | 1.3e-4 | 1.2e-4 |
| OPT 125M | `production` | 7.9e-6 | 7.9e-6 | 1.6e-5 | 1.2e-4 |
| BLOOM 560M | `reference` | 8.5e-4 | **1.1e-3** | **1.7e-3** | 1.7e-3 |
| BLOOM 560M | `production` | 1.2e-4 | 1.2e-4 | 6.9e-4 | 1.7e-3 |

The top token agrees at every position of every run.

**BLOOM's `reference` is over its 1e-3 gate at 64 and 300 tokens, and the gate
is unchanged.** The cause is f32 rounding in the output head. BLOOM's logits
reach 439 at 64 tokens, and `reference` sums each one in a single f32
accumulator. Compared with the float64 forward at 64 tokens:

| Forward | Largest difference |
|---|---|
| float64 throughout, but the output head summed in f32 as `reference` sums it | 1.16e-3 |
| `reference` | 1.10e-3 |
| Hugging Face in float32 | 1.19e-3 |
| `production`, whose f32 kernel sums in blocks | 1.2e-4 |

At 8 tokens, `reference` stays within 3e-6 relative of the float64 residual
after each layer the comparison covers (0 to 23 of 24).

OPT's repository ships a pickle and no `tokenizer.json`. The driver converts the
first with `weights_only=True` and has transformers build the second; LARQL
itself reads only safetensors.
