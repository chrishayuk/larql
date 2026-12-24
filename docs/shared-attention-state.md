# Attention state shared between layers

Design for Gemma 4 E2B and E4B. Nothing here is implemented yet.

## What the checkpoint does

`google/gemma-4-E2B-it` has 35 text layers and declares
`num_kv_shared_layers: 20`. Layers 0–14 compute keys and values as usual.
Layers 15–34 compute only a query, and read the keys and values of the last
earlier layer of their own type that computed them: layer 13 for the sliding
layers, layer 14 for the full ones.

Three details decide whether an implementation is right:

- **The borrowed rows include the current position.** A borrowing layer runs
  after its source, so it reads `[.., position + 1)` and adds nothing. A
  normal layer reads `[.., position)` and adds its own row.
- **The unused weights are shipped.** Layers 15–34 still carry `k_proj`,
  `v_proj` and `k_norm` tensors. The model never reads them.
- **Hugging Face shares only while its cache is on.** With `use_cache=False`
  the borrowing layers compute their own keys and values from those shipped
  weights. A reference run without the cache is a different computation.

## The four gaps, classified

| Declared | What is missing |
|---|---|
| `num_kv_shared_layers` | A graph relationship: one layer reading another's state |
| `hidden_size_per_layer_input` (with `per_layer_model_projection`) | A general primitive: a second token table, mixed with a projection of the embedding and gated into every layer |
| `use_double_wide_mlp` | Configuration: the FFN width of the borrowing layers is doubled |
| The unused K/V tensors | Accounting: an operand that is present, declared and never executed |

None of these needs a new container format.

## The relationship

The attention table gains one optional field per layer, `kv_source`: the
layer whose keys and values this one reads. Absent means the layer computes
its own, so existing containers do not change.

Closure refuses a source that is not an earlier layer, that itself borrows,
or that differs from the reader in key/value head count, head width, position
policy, span or window. Reading rows made under another geometry would
produce numbers, not an error.

The op plan carries keys and values as one of two things: the layer's own
projections, or a source layer. A borrowing layer therefore cannot also hold
a K projection by accident. Its unused tensors are listed as superseded, with
the relationship as the reason, and count towards closure.

## Ownership at run time

State belongs to the source layer. The continuation geometry of a borrowing
layer says "reads layer N" and allocates no rows.

- **Append:** only the source appends.
- **Truncate:** rewinding the source rewinds every reader.
- **Retention:** rows may be dropped only when no reader still needs them.
- **Residency:** the rows are counted once.
- **Interventions:** changing a key or value row at the source reaches every
  reader. Cutting one reader's attention edge must not.
- **Split execution:** a layer range that contains a reader but not its
  source is refused, because the state would have to travel between hosts.

## Order of work

1. `kv_source` in the graph, closure and op plan, with the superseded
   operands.
2. Batch and step execution on the reference and production CPU backends.
3. The per-layer input primitive, and the wider FFN.
4. The interpreter Metal backend. The lowered backends, distributed ranges and
   GGUF export refuse by name until each is done.

## What must fail

- A borrowing layer that uses its own shipped K/V weights.
- A borrowing layer that reads the wrong source, or misses the current
  position.
- A sequence no longer than the 512-token window, offered as evidence for the
  sliding layers.
- A Hugging Face reference made with `use_cache=False`.
- A cached continuation that differs from the same tokens run as one batch.
