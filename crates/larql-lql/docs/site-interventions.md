# Site interventions and sequence scores

Status: implemented; merged in #920 (points, `SCORE`, `PROBE TOKENS`) and #921 (vector captures). The syntax is additive: nothing here changes what an existing statement means. The grammar of record is [spec.md §3.11](spec.md#311-attention-residual-and-site-statements-vindex3).

## Why

`INFER … WITH` already had four edits, each with its own target:

- `VALUES`/`KEYS`: cache rows.
- `OUTPUT`/`ZERO HEAD`: a head's mixed value `ctx_h`.
- `RESIDUAL`: the residual stream as it leaves a site.

The standard experiments below were not expressible with them:

- **Ablate a sublayer's write.** Replace the FFN or attention write with zero or a mean, while the stream keeps everything else.
- **Substitute a sublayer's input.** Make the FFN read something other than the residual it would read (for example, only the token embedding), while the stream itself is untouched.
- **Score a sequence under an edit.** Report bits per token, not only the last position's distribution.

Rather than one statement per experiment, this adds one noun, the **point** of a site, and one clause, `SCORE`.

## The model

A sublayer site (`attention` or `ffn`) at a layer has three points:

| point    | is                                                                          | addressed by          |
|----------|-----------------------------------------------------------------------------|-----------------------|
| `input`  | the residual the branch reads, before its pre-norm                          | `WITH SITE <site>.input` |
| `write`  | what the branch adds to the residual, after any post-norm and residual scale | `WITH SITE <site>.write` |
| `output` | the residual after the write                                                | `WITH RESIDUAL` (unchanged) |

- Changing an `input` changes only what the branch reads. The stream it writes into is the run's own.
- Changing a `write` changes only what is added.

```
INFER <prompt> … WITH SITE <site>.<point> LAYER <n> [AT POSITION <p> | AT POSITIONS (…)]
                      {ZERO | FROM <value> | USING <capture>}, …
CAPTURE SITE <site>.<point> LAYER <n> FROM (<prompt>, …) MEAN AS <name>;
INFER <prompt> … SCORE [TARGETS (<id>, …)]
```

- `ZERO`: the point becomes zero.
- `FROM`: a **route**. The point becomes a value computed from the same run at the same position. Every point the value reads must already have executed; admission refuses anything else, as well as an `output` source (read the following site's `input`, which is the same vector).
  - `EMBEDDING` is layer 0's `attention.input`.
  - The value grammar:

    ```
    <value> = <term> {+ <term> | - <term>}
    <term>  = [<number> *] <atom>
    <atom>  = ZERO | EMBEDDING | <site>.<point> LAYER <m> | (<value>)
            | FFN (<value>) | FFN SHARED (<value>) | PROJECT(<value> ONTO <basis>) | <vectors>
    ```

  - `FFN (v)` is the addressed layer's own FFN branch on `v` (pre-norm, FFN, post-norm, residual scale), so a value that applies it can only be an `ffn.write`. With it, a write can be split into its parts. For an FFN reading `x + a`, the interaction is `I(x, a) = F(x + a) − F(x) − F(a) + F(0)`, and `FROM FFN(x) + FFN(a) − FFN(ZERO)` is the write without it.
  - `FFN SHARED (v)` divides by the RMS of the FFN's actual input instead of `v`'s. That separates the RMSNorm's own non-additivity from the MLP's. Refused on a norm that is not an RMSNorm, and on an FFN without a pre-norm.
  - `PROJECT(v ONTO b)` is `v`'s orthogonal projection onto the span of a basis capture. A basis is data, not something LQL computes: `IMPORT CAPTURE` reads a file whose entries carry `direction`, `values` and `sha256`, checks each hash and the direction order, and refuses a set that is not orthonormal to 1e-4. The basis's hash is part of the run identity.
  - `<vectors>` names a vector capture: one vector per position, a value from outside the run (the same point captured in another context, a matched-norm control). `IMPORT CAPTURE` reads a file whose entries carry only `position`, `values` and `sha256`; it checks each hash and refuses a repeated position, a ragged width or a non-finite value. At each position the edit applies to, the name is that position's vector; a position the capture does not hold is refused, never zero-filled. Each vector's hash is part of the run identity. A bare name followed by `LAYER`, or containing a dot, is a point.
- `USING`: a `CAPTURE SITE … MEAN` capture of the same site, point and layer. The mean averages each prompt's positions first, then averages over the prompts, so a long prompt weighs what a short one does.
- Without `AT`, every stepped position, `GENERATE`'s included.
- `SCORE` keeps log p(target) at every prompt position: by default the prompt's own next token, or `TARGETS`' `d`-th id at position `d`. It reports their mean in bits.

## Verification

- **Counted twice.** Each changed position is one declared intervention. `INFER` reports the declared and fired counts, and `--json` carries both (`interventions.residual`).
- **Run identity.** The run identity hashes each address's point and each route's source. An `output` address hashes as it did before points existed, so the identity of every earlier run is unchanged.
- **Engine laws, on both CPU backends.** Tested in `larql-vindex` (`opplan/exec/tests/intervene_points.rs`):
  - `add(0)` at a write is the plain run, bit for bit;
  - a zeroed write equals replacing the output with the carrier the write entered;
  - a routed FFN input equals the FFN of a run whose attention write was zeroed, while the stream keeps that write;
  - `FFN(own input)` is the plain run, with and without `SHARED`, and also under LayerNorm (GPT-2 fixture), where `SHARED` is refused;
  - the additive part and the interaction, computed separately, sum to the write;
  - projecting onto a full basis is the plain run, and onto one direction keeps only that component;
  - a supplied vector equal to the write is the plain run, and its hash names the run.
- **LQL laws.** Tested in `tests/attention/sites.rs`:
  - a mean over one position, put back, is the run itself, bit for bit, at all four points;
  - `SCORE`'s last position is the `PROBE` log-probability, bit for bit;
  - a mean capture round-trips through `EXPORT`/`IMPORT`, and a tampered file is refused;
  - `FROM FFN(<the FFN's own input>)` in four spellings is the run; the additive part is not;
  - a full imported basis projects to the run; a skewed, tampered or out-of-order basis is refused (`tests/attention/basis.rs`);
  - a vector capture of the run's own layer-1 input, put back, is the run bit for bit; half of it is not, and twice half is (`tests/attention/vectors.rs`).

## Cross-check (LARQL-GEN-001)

The TinyStories transformers' coarse ablation map was first measured with Hugging Face hooks: zero and mean ablation of each attention/FFN write, scored by valid-vs-invalid AUC and select-chunk bits. These statements alone reproduce it, and the input-substitution table too, within the rounding of the published values on all three seeds, by `coarse_map.py` in the GEN-001 working notes. In that harness, `F(x)` alone and `F(a)` alone also reproduce the input substitutions, which cross-checks the value expressions against the routing primitive.

## Deferred

- **Capturing a point's per-position values as a vector capture inside LQL.** Vector captures are imported today; `CAPTURE RESIDUAL` + `EXPORT CAPTURE` gives the residual rows, and other points are differences of those.
- **Neuron-level addressing** (`ffn.down_input` components). This is the same model with a component index.
- **The attention branch as a value** (`ATTN (v)`). Attention reads other positions' cached keys and values, so its re-evaluation on an alternative query input is well defined, but an alternative key/value input is not one step's computation.
- **Capturing a value expression's rows** over a corpus, so a basis (principal directions of an interaction, say) can come from LQL rather than from an external analysis of `CAPTURE <site> TO` arrays.
- **Attention reach restriction** (masking sources by distance or by sentence). This is an edit on the attention mask, not a point.
