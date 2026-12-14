# LQL residual-stream statements: compare, lens, previous-token heads, head outputs

**Status:** implemented (larql-lql, VINDEX3 containers): `COMPARE RESIDUAL`, `PREVIOUS TOKEN`,
`CAPTURE HEAD OUTPUT`, `WITH OUTPUT`, `WITH ZERO`, `CAPTURE RESIDUAL` / `CAPTURE POST_ATTENTION`, `WITH RESIDUAL`.
`LENS`, the `attention.head_write` site, and `larql lql --json` (#918, #919); `WITH EDGE` and its `WHEN` rules
(#924). The grammar of record is [spec.md §3.11](spec.md#311-attention-residual-and-site-statements-vindex3).
**Date:** 2026-12-09; `WITH EDGE` added 2026-12-13
**Engine:** the runner the attention statements use ([attention-statements.md](attention-statements.md)): the
decode path `larql vindex3 observe` steps (`step_intervened`). The residual stream is read at the carrier writes
`observe --capture` reads; head outputs are the `ctx_h` `observe --capture-heads` keeps and V3-INTERVENE-2
changes. Nothing here is a second executor.

## Why

The question these answer is whether a position knows what came before it. In "the girl named Lily … the girl
named", an induction head finds "Lily" from the second "named" because an earlier head wrote "named came before
me" into Lily's residual stream. That needs: the stream at one position in two runs, layer by layer, and which
sublayer wrote the difference (`COMPARE RESIDUAL`); which heads attend to the previous token
(`PREVIOUS TOKEN`); and one head's write kept, moved or removed (`CAPTURE HEAD OUTPUT`, `WITH OUTPUT`,
`WITH ZERO`). They are general: any program the engine runs with a single-stream carrier and softmax heads.

## Comparing a position across two runs

```
COMPARE RESIDUAL <a>, <b> [AT POSITION <n> | AT POSITIONS (<p>, <q>)]
                 [LAYERS ALL | LAYERS (<n>, …)] [SITES (<site>, …)];
```

Both prompts run; position p of `<a>` is compared with position q of `<b>` (default: each prompt's last). Each
row prints the cosine, `|a|`, `|b|` and `|a−b|`, in f64 over the f32 vectors the executor wrote.

| Site | Vector | `observe` equivalent |
|---|---|---|
| `embedding` | what enters the first layer: the token embedding, plus the position embedding on a model that learns one (one row) | the entering carrier |
| `post_attention` | the residual after the layer's attention wrote | `--capture <l>:attention:<pos>` |
| `residual` | the residual after the layer, times the layer scale where the program applies one: what the next layer reads | `--capture <l>:ffn:<pos>` (no layer scale) |
| `attention.write` | what the attention sublayer added (the write record's `delta`) | — |
| `ffn.write` | what the FFN sublayer added | — |
| `attention.head_write` | each query head's share `c′_h` of the attention write: `ctx_h` through its slice of `o_proj`, and through the post-attention norm where the layer has one; one row per head, or per `HEADS` head | `--heads`'s `head_write` rows (`norm`) and `head_sum` (`residual`) |

`attention.head_write` uses `observe --heads`'s head-sum law (`head-sum-through-post-norm/v1`): the shares
plus the output bias rebuild the write, and the relative residual of that rebuild is reported per layer
(`head_sum_residual`). On a layer with a post-attention norm (Gemma) a share is the head's part of the normed
write, whose scale depends on every head, so it is the model's own split, not an additive one. On GPT-2 it is
exactly what the head adds. `HEADS` must name heads at layers `LAYERS` reads.

The default is `embedding`, `post_attention` and `residual` at every layer. A layer that performs no such write
prints "no such write at this layer" rather than a number.

Two cautions the statement carries rather than leaves to the reader:

- **Positions.** When p ≠ q a warning says so: on a model with learned absolute position embeddings (GPT-2) the
  residual carries position, so part of any difference is position. Matched experiments put the compared token
  at the same position in both prompts.
- **Large dimensions.** Some models' residual streams have a few dimensions far larger than the rest, so the raw
  cosine between two residuals stays high at every layer. The write sites, and `|a−b|`, show where two runs
  differ more plainly than the cosine of the whole stream.

## Previous-token heads

```
PREVIOUS TOKEN <prompt> [AT POSITION <n>] [TOP <n>];
```

Every softmax head's score is its mean attention weight from each position d to d − 1, over d from 2 to the
last. Position 1 is left out: its previous token is position 0, where attention-sink heads put their weight
whatever the token, and including it would credit a sink head as a previous-token head. With `AT POSITION <n>`
the score is the weight from n to n − 1 (equal, to the printed digit, to the weight `ATTENTION … HEAD <h> AT
POSITION <n>` prints on source n − 1). `TOP` defaults to 10.

The literature names these heads (Olsson et al. 2022 for the mechanism; for GPT-2 small, the IOI circuit of
Wang et al. 2022). The statement measures them on the prompt given; run it on random tokens as well as on text.

## Head outputs: capture, replace, zero

```
CAPTURE HEAD OUTPUT FROM <prompt> AT {POSITION <n> | POSITIONS (<n>, …)}
                    {HEAD <h> | HEADS (<h>, …)} AS <name>;
<edit> := OUTPUT <capture> [HEAD <h> | HEADS (<h>, …)] [AT POSITION <n> | AT POSITIONS (<n>, …)]
        | ZERO {HEAD <h> | HEADS (<h>, …)} [AT POSITION <n> | AT POSITIONS (<n>, …)]
```

A head here is a query head. Its output is `ctx_h`, the attention-weighted sum of the values it read, before the
output gate, `o_proj`, any post-attention norm and any residual scale (V3-INTERVENE-2). On a model with nothing
after `o_proj` but the residual add — GPT-2 — replacing `ctx_h` replaces exactly what that head writes to the
residual stream. Where a post-attention norm follows, it does not: the norm's scale depends on every head, so the
statement changes one head's input to the model's own recombination, which is the model's counterfactual and not
an additive patch (`docs/v3-intervene-2-head-intervention.md` measures the difference).

- `CAPTURE HEAD OUTPUT` keeps the unintervened `ctx_h` of each head at each position, with its SHA-256, as
  `observe --capture-heads` does. `EXPORT CAPTURE` writes the `--capture-heads-out` file
  (`{run_id, captures: [{layer, head, position, sha256, values}]}`); `IMPORT CAPTURE` reads every kind of
  capture file: cached rows (`kv_head`), head outputs (`head`), residuals (`site`), a site mean (`point`), a basis
  (`direction`) and position-only vectors. It tells them apart by those fields and checks every hash (`HELP IMPORT CAPTURE`).
- `WITH OUTPUT` replaces each chosen head's `ctx_h` with the captured one where it was captured, or at `AT`'s
  positions (a head output carries no position encoding, so it may move). The model's own output put back
  changes nothing.
- `WITH ZERO` zeroes `ctx_h` at `AT`'s positions, or at every position the run steps (prompt and `GENERATE`).
- Two edits on one head at one position are refused: which applied first would depend on the order written.
- `INFER` reports `head interventions: <n> declared, fired at <m> head-position(s)`.

This is not `WITH VALUES` / `WITH KEYS`: those change what a source position offers every head that reads its
cached row; `WITH OUTPUT` / `WITH ZERO` change one head's result at a query position.

## Residuals: capture and replace

```
CAPTURE {RESIDUAL | POST_ATTENTION} FROM <prompt> AT {POSITION <n> | POSITIONS (<n>, …)}
        {LAYER <n> | LAYERS (<n>, …)} AS <name>;
<edit> := RESIDUAL <capture> [LAYER <n> | LAYERS (<n>, …)] [AT POSITION <n> | AT POSITIONS (<n>, …)]
```

`CAPTURE RESIDUAL` keeps the residual stream at each position as it leaves each layer — after the FFN wrote,
before any layer scale — and `CAPTURE POST_ATTENTION` as it leaves the layer's attention: the carriers `observe
--capture <layer>:ffn:<pos>` / `<layer>:attention:<pos>` keep (V3-INTERVENE-1). `EXPORT CAPTURE` writes the
`--capture-out` file (`{run_id, captures: [{layer, site, position, sha256, values}]}`), which a declaration's
`{file, layer, site, position}` reference reads; `IMPORT CAPTURE` tells it apart by `site`.

`WITH RESIDUAL` replaces the stream with the captured one, where it was captured or at `AT`'s positions. Only the
declared position at the declared layer and site is replaced. What that layer computed before the replaced point
at that position — its attention, and the key and value it cached there — is the run's own; every later layer at
that position, and every later position that reads it, is recomputed from the replaced stream; earlier positions
are untouched. `tests/attention/records.rs` and `lens_heads.rs` hold the JSON records, the lens's last layer equal to
the run's logits, the heads' shares rebuilding the write, and captures that round-trip through `EXPORT` /
`IMPORT` to a bit-identical log-probability. `gpt2_lily_lens_and_head_writes_match_observe` pins `LENS` and
`attention.head_write` against observe's `readout`, `head_write` and `head_sum` records, bit for bit. Replacing the last layer's residual at the last position therefore gives the donor's prediction
exactly, and replacing a layer after the one a head reads from leaves that head where it was. `INFER` reports
`residual interventions: <n> declared, <m> fired`.

A capture of several layers sweeps: `INFER … WITH RESIDUAL <capture>` runs once per layer, with the residual
replaced at that layer only, and prints each run under `layer <n>:`. `LAYER` or `LAYERS` on the edit chooses which
layers. One edit may sweep; `ATTENTION` takes one layer.

On a model with a layer scale (Gemma 4), the captured `residual` is the stream before the scale, as the CLI keeps
it, while `COMPARE RESIDUAL`'s `residual` site is after it; on GPT-2 there is no layer scale and the two agree.

## The logit lens at a position

```
LENS <prompt> [AT POSITION <n>] [LAYERS ALL | LAYERS (<n>, …)] [PROBE ("<token>", …)] [TOP <k>];
```

The layer output at position n (the FFN write's `after`, times any layer scale) after each layer, read through the
image's own final norm and output head, as `observe --lens-tokens` reads it (V3-LENS-1, method `head-v1`). Each
row gives the top k tokens (default 5) and each probe's log-probability and rank: one plus the number of logits
strictly greater. The default position is the prompt's last. The run stops at n, since attention is causal.
The last layer's row is the run's own prediction at n, to the bit. On a model whose output head is tied to its
embedding, early layers often show the position's own token. A low rank means the stream is not aligned with
that token's output row at that layer, not that the token is absent from it.

## Fixed edges: `WITH EDGE`

```
<edit> := EDGE {HEAD <h> | HEADS (<h>, …)} <sources>
              [WHEN TOKEN AT OFFSET <k> IN (<id>, …) THEN {DENSE | <sources>}] …
<sources> := OFFSET <k> | POSITION <n> | SOURCES ({OFFSET <k> | POSITION <n>} <weight>, …)
```

`WITH EDGE` executes a query head as a fixed positional edge at every position the run steps, prompt and
`GENERATE` alike: its `ctx_h` is the weighted sum of its own value rows at the sources, `OFFSET k` reading
`p − k` and `POSITION n` reading `n` (one source has weight one; a `SOURCES` list must have positive weights that
sum to one). The backend does not compute the head's query rows or its attention scores, nor its key rows when
every query head of its KV group is edged. A source outside the visible span is dropped and the rest renormalised;
with none left the head reads its own position.

`WHEN` rules make the edge conditional. At each position they are tried in order; a rule matches when the token
that entered position `p − k` is one of the ids, and the head then reads the rule's sources there, or runs dense
(`DENSE`). The ids are data the caller declares. An edge with a `DENSE` rule keeps computing its key rows, since a
dense position reads the whole key history. A rule that tests a position entered without a token is refused.

INFER prints, and `--json` carries as `interventions.edges`, `declared` and `fired` (as every intervention record
does), then `dense_fallbacks`, `sources_read`, `keys_not_scored`, `q_rows_skipped` and `k_rows_skipped`.

**An edge replaces the head; it is not equivalent to it.** It reproduces the dense head only as well as the head's
own attention matched the edge. What is exact:

- an edge equals `WITH OUTPUT` of a capture holding the same value rows at the same sources, bit for bit
  (`tests/attention/edges.rs::an_edge_is_the_head_output_replaced_by_its_own_value_rows_at_full_precision`);
- a `DENSE` rule that matches every position is the plain run, bit for bit
  (`a_dense_rule_on_every_token_is_the_plain_run_and_is_counted`).

PR #924 measured GPT-2 small's L4H11 as `OFFSET 1` on its evaluation set (top-1 agreement with dense 1.000 over 80
positions); that is a measurement of one head, not a property of the statement.

Refused before the first token (`an_edge_refuses_what_it_cannot_execute`): a head or layer the program lacks or
without softmax heads, two edges on one head, weights that are empty, non-positive or not normalised, attention
sinks, a gate fused into the query projection, values derived from keys, `WATCH` at an edged layer, and a backend
that does not serve edges (the reference backend, Metal and the other device backends refuse them in this release).

```
INFER p TOP 1 WITH EDGE HEAD L4H11 OFFSET 1;
INFER p TOP 1 WITH EDGE HEADS (L0H0, L1H2) SOURCES (OFFSET 1 0.75, POSITION 0 0.25), ZERO HEAD L0H1;
INFER p TOP 1 WITH EDGE HEAD L4H11 OFFSET 1 WHEN TOKEN AT OFFSET 1 IN (198, 12) THEN DENSE
                                            WHEN TOKEN AT OFFSET 2 IN (7) THEN SOURCES (OFFSET 2 0.5, POSITION 0 0.5);
```

These parse as written in `edge_parses_one_source_or_a_weighted_list` and `rules_parse_in_order_and_say_what_they_expected`.

## JSON output

`larql lql --json '<statements>'` prints one JSON object per statement (JSON lines):

```
{"statement": "<text>", "ok": true,  "kind": "<kind>", "data": {...} | null, "lines": ["..."]}
{"statement": "<text>", "ok": false, "error": "<message>"}
```

`INFER` (kind `infer`), `COMPARE RESIDUAL` (`compare_residual`), `PREVIOUS TOKEN` (`previous_token`) and `LENS`
(`lens`) carry `data`, built from the same values their text prints at full precision. `USE`, `LET`, the
`CAPTURE … AS` forms, `EXPORT` / `IMPORT CAPTURE` and `SHOW PROMPTS` / `SHOW CAPTURES` carry `data: null` and
their text. Every other statement is refused: no statement prints text where records are expected. A
reporting session runs every `INFER` on the stepped path, so every `infer` record has one shape: `runs`, one
per run or per swept layer, each with `top`, `probes` (`logprob`, `rank`), `watch` (each head's full row of
weights over sources 0 … last), the declared and fired counts of each kind of intervention, and `generated`.
A run whose fired count is below its declared count is reported, not refused; a reader checks it.

## Example: Lily in GPT-2

```
USE "larql/gpt2";
LET named  = "<|endoftext|> The girl named Lily had a red ball, and every day the girl named";
LET called = "<|endoftext|> The girl called Lily had a red ball, and every day the girl named";
PREVIOUS TOKEN named AT POSITION 4 TOP 3;
COMPARE RESIDUAL named, called AT POSITION 4 SITES (attention.write, ffn.write, residual);
CAPTURE HEAD OUTPUT FROM called AT POSITION 4 HEAD L4H11 AS called_prev;
INFER named PROBE (" Lily") WATCH L5H5;
INFER named PROBE (" Lily") WATCH L5H5 WITH ZERO HEAD L4H11 AT POSITION 4;
INFER named PROBE (" Lily") WATCH L5H5 WITH OUTPUT called_prev;
CAPTURE RESIDUAL FROM called AT POSITION 4 LAYERS (0, 1, 2, 3, 4, 5, 6) AS called_lily;
INFER named PROBE (" Lily") WATCH L5H5 WITH RESIDUAL called_lily;
EXPORT CAPTURE called_prev TO "called_prev.json";
LENS named AT POSITION 4 PROBE (" Lily");
COMPARE RESIDUAL named, called AT POSITION 4 LAYERS (4) SITES (attention.head_write);
```

" lily" in lower case is two GPT-2 tokens (" l", "ily"); " Lily" is one. `PROBE` refuses a probe that is not
one token.

## Pinned

`tests/attention/gpt2.rs` (ignored; `LARQL_GPT2_CONTAINER`) pins these statements on GPT-2 against `larql
vindex3 observe` on the same prompts: the `COMPARE` rows recomputed from `--capture` files, the head capture's
hash from `--capture-heads-out`, and p(" Lily") and L5H5's sources under `--intervene` `zero` and `replace`
declarations, and the residual sweep's capture hash and layer-4 numbers against `--capture` and a `site`
`replace` declaration reading the exported file. `tests/attention/residual.rs` and `residual_patch.rs` hold the laws on a small container: a run compared with itself, two
runs identical before the token that differs, a head's own output put back, a previous-token score equal to the
weight `ATTENTION` prints, a residual put back, the last layer carrying the donor's prediction, earlier positions
untouched.
