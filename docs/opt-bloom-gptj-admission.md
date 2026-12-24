# OPT, BLOOM and GPT-J admission

Status: OPT is implemented on the CPU backends. Precedent:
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

## Parity on the real checkpoints

`scripts/model_qualification.py` against Hugging Face float64. Each number is
the largest log-probability difference over the whole vocabulary and every
position. The records are in [model-qualification/](model-qualification/).

| Model | Backend | 8 tokens | 64 | 300 | HF float32 |
|---|---|---|---|---|---|
| OPT 125M | `reference` | 1.3e-4 | 1.3e-4 | 1.3e-4 | 1.2e-4 |
| OPT 125M | `production` | 7.9e-6 | 7.9e-6 | 1.6e-5 | 1.2e-4 |

The repository ships a pickle and no `tokenizer.json`. The driver converts the
first with `weights_only=True` and has transformers build the second; LARQL
itself reads only safetensors.
