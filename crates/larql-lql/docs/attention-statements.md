# LQL attention statements: heads, cache rows and interventions

**Status:** implemented (larql-lql, VINDEX3 containers; merged in #913, v0.5.0)
**Date:** 2026-12-05; cross-references updated 2026-12-13. The grammar of record is
[spec.md §3.11](spec.md#311-attention-residual-and-site-statements-vindex3).
**Engine:** the same decode path as `larql vindex3 observe` (`DecodeSession::step_intervened`, V3-HEAD-OBS-1 head
records, V3-INTERVENE-3/4 cache-row interventions). Nothing here is a second executor.

## Why

An attention investigation used to leave the REPL: `larql vindex3 observe` with `--heads`, `--capture-values`,
`--capture-keys` and `--intervene <declaration.json>`, then a script over the JSONL record. These statements run
the same engine from a session and print the numbers that answer the question: where a head looks, how much of
the repeated half of a sequence the model gets right, what a value or key row carries, and what changes when one
is swapped in.

## Session names

Spec principle 3 ("no variables that persist across statements") is relaxed for two kinds of session state, held
like the patch overlay and listed by `SHOW`:

- **Prompts**, named with `LET`. A prompt is text (encoded as `INFER` encodes it, no chat template) or token ids.
  Prompts survive `USE`: text is model-independent, and ids are checked against the vocabulary when they run.
- **Captures**, named with `CAPTURE … AS`. A capture is a set of cached K or V rows with the run that produced
  them. Captures belong to the model they came from, so `USE` drops them.

One namespace: a name is a prompt or a capture, never both.

```
LET <name> = "<text>";
LET <name> = TOKENS (<id>, …);
LET <name> = TOKENS FROM "<file>";          -- ids separated by commas or whitespace
SHOW PROMPTS;
SHOW CAPTURES;
```

Wherever these statements take a prompt, it is `"<text>"`, `TOKENS (<id>, …)` or a name. `INFER` now takes the
same three forms.

## Heads

A head is `L<layer>H<head>`, e.g. `L5H5`. In `ATTENTION`, `INDUCTION` and `WATCH` it is a query head. In
`CAPTURE VALUES/KEYS` and `WITH VALUES/KEYS` it is the KV head whose cached row is read or replaced — on a model
without grouped-query attention (GPT-2) the two are the same index. Positions count from 0 over the encoded prompt.

## Inspecting attention

```
ATTENTION <prompt> {HEAD <h> | HEADS (<h>, …)} [AT POSITION <n>] [TOP <n>] [WITH <edit>, …];
INDUCTION <prompt> [TOP <n>];
```

`ATTENTION` prints, for each head, the source positions it weights most from `<n>` (default: the prompt's last
position) and the weights, the softmax distribution the executor computed (`AttentionHeadRecord::weights`). `TOP`
defaults to 5.

`INDUCTION` takes a prompt that ends in a block of P tokens written twice (it finds the largest such P; a leading
BOS is fine). With n tokens, the second copy starts at r = n − P. It prints:

- the model's next-token probability, as the geometric mean over positions of p(actual next token): at random
  (1/vocab), the first time through (positions r−P … r−2) and the second time through (r … n−2);
- the induction score of every softmax head: the mean attention weight from each position d in r … n−2 to
  d − P + 1, the token that followed d's token the first time. The top `TOP` heads (default 10) are listed.

## Capturing cache rows

```
CAPTURE {VALUES | KEYS} FROM <prompt> AT {POSITION <n> | POSITIONS (<n>, …)}
        {HEAD <h> | HEADS (<h>, …)} AS <name>;
EXPORT CAPTURE <name> TO "<file>.json";
IMPORT CAPTURE <name> FROM "<file>.json";
```

`CAPTURE` runs the prompt and keeps the V (or K) row each named KV head caches at each position, unintervened, as
`vindex3 observe --capture-values/--capture-keys` does (`CacheRowCapture`). A key is kept as later queries score
against it, after k-norm and rotary encoding.

`EXPORT CAPTURE` writes the file `--capture-values-out`/`--capture-keys-out` write (`{run_id, captures: [{row,
layer, kv_head, position, sha256, values}]}`), so a CLI declaration can reference it; it never overwrites.
`IMPORT CAPTURE` reads such a file and checks every row's hash. It also reads the other capture kinds (head outputs,
residuals, site means, bases and position-only vectors); [residual-statements.md](residual-statements.md) and
`HELP IMPORT CAPTURE` list them.

## Interventions

`INFER` and `ATTENTION` take `WITH`, a comma-separated list of edits:

```
<edit> := {VALUES | KEYS} <capture> [HEAD <h> | HEADS (<h>, …)] [AT POSITION <n> | AT POSITIONS (<n>, …)]
```

Each selected row of the capture replaces the row its KV head caches at the target positions (default: the
position it was captured at). A key may be placed only where it was captured (V3-INTERVENE-4, K3); the engine
refuses otherwise. The declaration is the CLI's `{"layer", "kv_head", "row", "positions", "kind": "replace",
"vector": {file, …}}`, built in memory, with the capture's run id as provenance.

## Reading a run: `INFER` analysis clauses

```
INFER <prompt> [TOP <n>] [GENERATE <n>] [PROBE ("<token>", …)] [WATCH <h> [TOP <n>]] [WITH <edit>, …];
```

This is the form this note introduced. Later work added `PROBE TOKENS`, `WATCH (<h>, …)`, `SOURCE`, `SCORE` and the
`OUTPUT`, `ZERO`, `EDGE`, `RESIDUAL` and `SITE` edits; [spec.md §3.11](spec.md#311-attention-residual-and-site-statements-vindex3)
has the whole clause.

With `PROBE`, `WATCH` or `WITH`, `INFER` steps the prompt through the decode session (the observe path) and
prints, at the prompt's last position: `TOP`'s predictions if asked; each probe token's probability (each must be
one token); where the watched head looks (top 4 sources by default); the interventions declared and fired; and
`GENERATE`'s greedy continuation. Without those clauses `INFER` is unchanged.

## Example: GPT-2's induction heads

```
USE "larql/gpt2";
LET repeat = TOKENS FROM "repeat.tokens";
INDUCTION repeat TOP 5;
LET snake  = "<|endoftext|> honey tiger milk silver snake glass rice mango honey tiger milk silver";
LET red    = "<|endoftext|> honey tiger milk silver red glass rice mango honey tiger milk silver";
LET stone  = "<|endoftext|> honey tiger milk stone snake glass rice mango honey tiger milk silver";
LET silver = "<|endoftext|> honey tiger milk silver snake silver rice mango honey tiger milk silver";
ATTENTION snake HEAD L5H5;
CAPTURE VALUES FROM red AT POSITION 5 HEADS (L5H5, L5H1, L6H9, L7H10, L7H2) AS red_values;
CAPTURE KEYS FROM stone AT POSITION 5 HEAD L5H5 AS stone_key;
CAPTURE KEYS FROM silver AT POSITION 7 HEAD L5H5 AS silver_key;
INFER snake PROBE (" snake", " red") WATCH L5H5 GENERATE 3;
INFER snake PROBE (" snake", " red") WATCH L5H5 GENERATE 3 WITH VALUES red_values HEAD L5H5;
INFER snake PROBE (" snake", " red") WATCH L5H5 GENERATE 3 WITH VALUES red_values;
INFER snake PROBE (" snake", " red") WATCH L5H5 GENERATE 3 WITH KEYS stone_key, KEYS silver_key;
EXPORT CAPTURE red_values TO "red.json";
```

## Not covered

Zeroing or scaling a cache row, scaling a head (the CLI's `scale` kind), and remote sessions. Each would be a
further clause on the same runner. Head-output (`ctx_h`) captures, `WITH OUTPUT`, `WITH ZERO`, `WITH EDGE`, carrier
captures (`CAPTURE RESIDUAL`), `PREVIOUS TOKEN`, `COMPARE RESIDUAL` and the logit lens (`LENS`) are in
[residual-statements.md](residual-statements.md); sublayer points (`WITH SITE`, `CAPTURE SITE`) and `SCORE` in
[site-interventions.md](site-interventions.md).
