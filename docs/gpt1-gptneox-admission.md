# GPT-1 and GPT-NeoX (Pythia) admission

Status: implemented on the CPU backends. Precedent: GPT-2 / GPT-Neo
admission (PR #905).

## Reference semantics

Read from the checkpoints' safetensors headers and configs on the hub, and
from transformers 5.5.0 (`modeling_openai.py`, `modeling_gpt_neox.py`).

| | GPT-1 (`openai-gpt`) | GPT-NeoX (`gpt_neox`, Pythia) |
|---|---|---|
| Block | `n = ln_1(x + attn(x)); h = ln_2(n + mlp(n))` | `h = x + attn(ln_a(x)) + mlp(ln_b(x))` |
| Final norm | none | `final_layer_norm` |
| Position | learned table, 512 rows | rotary on `rotary_pct` = 0.25 of each head |
| Q/K/V | Conv1D, `q \| k \| v` (as GPT-2) | Linear, interleaved PER HEAD: `(heads, 3, head_dim)` |
| Activation | `afn: "gelu"` means `gelu_new` (tanh) | `hidden_act: "gelu"` means exact erf |
| Output head | tied to `tokens_embed` | untied `embed_out` |
| Stored buffers | `attn.bias` | `attention.bias` (U8), `masked_bias`, `rotary_emb.inv_freq` |

## Ways to be silently wrong, and what stops each

Each row marked "control" is run by `opplan/exec/tests/block_form`: an
independent f64 forward makes that one mistake, and the result must land
at least 20 times further away than the parity tolerance.

| Mistake | What stops it |
|---|---|
| GPT-1 run as a pre-norm stack (its norm names and shapes are GPT-2's) | the family declares its block; control |
| GPT-1's missing final norm tolerated rather than declared | `NormSurface.final_site`; a final norm shipped anyway is refused |
| "gelu" read the same way in both families | GPT-1's own word table (`Activation::from_afn_name`); control, both directions |
| `query_key_value` split in thirds (passes every shape check) | `FusedOrder::PerHead`; control; an independent audit in `verify_system` |
| `rotary_pct` unread, so the whole head rotates | read, probed by the planner; control |
| GPT-NeoX's branches run in sequence | `use_parallel_residual` read, probed; control |
| The stored `inv_freq` executed | excluded, and checked against the declared rotation |

The stored `inv_freq` is a rounded copy: F16 on 70M, 160M and 410M, and
bf16 saved as F16 on 1B. transformers recomputes it, and so does LARQL.

## What a consumer sees

- A norm on the carrier replaces the residual stream, so what a write left
  and what the next operation reads differ. An observer's record carries
  both (`after`, `normalised`), and `leaving()` is the second.
- Under parallel branches, changing the attention write cannot change the
  same layer's FFN input. `CAPTURE SITE ffn.input` therefore reads the
  residual that entered the layer.
- The Metal-lowered backend runs both forms with a dense FFN, and refuses a
  routed or hybrid one by name.
- Refused by name on both forms: GGUF export, attention-head replay,
  dense-FFN reconciliation, routed block sessions.

## Parity on the real checkpoints

`scripts/hf_logprob_reference.py` records Hugging Face's float64
log-probabilities for the next token over the whole vocabulary;
`block_form/real.rs` holds the executors to them. The largest error on any
vocabulary entry, beside that of Hugging Face's own float32 forward:

| Model | Production, worst of three prompts | HF float32, worst of three |
|---|---|---|
| GPT-1 | 5.5e-6 | 2.8e-5 |
| Pythia 70M | 5.9e-3 | 9.5e-3 |
| Pythia 160M | 1.8e-3 | 6.3e-3 |
| Pythia 410M | 1.5e-3 | 2.2e-3 |
| Pythia 1B | 1.7e-5 | 6.0e-5 |

Prompts are 12 and 300 tokens and four short of the context limit (508 or
2044). Whole-prompt, one-token-at-a-time and block execution agree with
each other. The scalar reference executor was run on the 12-token prompt
only; its worst error is 4.1e-3, on Pythia 70M, where HF's own is 3.1e-3.

## Interventions on the real checkpoints

Five `INFER` runs of "The capital of France is", each compared with the same
edit made by a hook in Hugging Face's float64 forward: no edit, `WITH ZERO`
and `WITH OUTPUT` on L3H1, `WITH RESIDUAL` leaving layer 2, and `WITH SITE
ffn.write LAYER 3 ZERO`. The replacement values were captured from "The
capital of Italy is". The error is the largest over LARQL's top 50 tokens in
any of the five runs; the top token always agreed.

| Model | Largest log-probability error |
|---|---|
| GPT-1 | 1.2e-6 |
| Pythia 70M | 6.4e-4 |
| Pythia 160M | 8.5e-4 |
| Pythia 410M | 1.2e-4 |
| Pythia 1B | 7.2e-6 |

## Pythia trajectories

- Each repository has 154 step revisions plus `main`. On 70M, `step143000` and
  `main` agree on all 76 shared tensors. Other sizes are unchecked.
- On 70M, `step143000`'s `model.safetensors` is F32 and holds no buffers, while `main` is F16
  with buffers. Every F32 value in it is exactly F16-representable. The steps sampled at
  the other sizes (0, 1000, 143000) have F32-sized files too.
- `larql vindex3 encode hf://EleutherAI/pythia-70m@<commit>` takes a
  revision, so a trajectory can be derived from pinned commits.
