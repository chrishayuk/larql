# V3-INTERVENE-3 — source-position attention blocking (contract draft)

**Status:** DRAFT contract, 2026-11-14. Not implemented. No test written, no
model run. Written so the capability can be reviewed before any of it is
built.
**Why:** GW-ANSWER-PATH-1 and GW-BREADCRUMB-1 need to ask whether a position
depends on what it reads from particular earlier positions. The existing
seams cannot ask that.
**Family:** a sibling of V3-INTERVENE-1 (carrier at an address) and
V3-INTERVENE-2 (a query head's mixed value), above the same decode step.

## What exists, and the gap

| Seam | Acts on | Cannot express |
|---|---|---|
| INTERVENE-1 | the carrier leaving `(layer, site, position)`: zero, add, replace | which earlier positions a later position reads |
| INTERVENE-2 | a query head's mixed value `ctx_h` at `(layer, head, position)`: zero, scale, replace | removing only some sources from that mix |

Replacing a carrier at a path position changes that position's own stream
and, through it, the K and V rows it appends at every later layer. The two
effects cannot be told apart with INTERVENE-1. Zeroing a head's mixed value
removes every source at once. Neither can say "this position may not read
those tokens".

## The operation

A **source block** names a reader and the sources it may not read:

```text
SourceBlock {
    layers:   set of layers
    heads:    set of query heads, or all
    reader:   set of reader positions
    sources:  set of source positions, each < its reader
}
```

At each named `(layer, head, reader)`, the attention distribution over
source positions is recomputed with the named sources excluded.

**Exact semantics, one form only.** The excluded sources' scores are removed
before the softmax, exactly as a causal mask removes future positions, and
the softmax renormalises over the remaining sources:

```text
natural:   w = softmax(scores over [source_start ..= reader])
blocked:   w' = softmax(scores over [source_start ..= reader] minus blocked)
           w'[blocked] = 0
```

Everything the plan applies around the scores keeps its natural order: the
score scale, any softcap, any attention sink. The sink is not a source and
cannot be blocked. A plan with sinks renormalises over remaining sources and
the sink together.

This is "the reader never saw those tokens at this layer", which is the
question the experiments ask. The alternative, zeroing the blocked weights
without renormalising, shrinks the head's output and confounds the missing
source with a smaller write. It is not offered, so that two results cannot
differ by an undeclared choice.

## Properties the implementation must have

**B1 — its own type.** A third plan beside the carrier and head plans,
threaded through the one decode step. Production threads `none`. No new
execution path.

**B2 — no-op law.** A block that names no source, or names only positions
outside the reader's window, is the unintervened run bit for bit: logits,
every carrier write, every head record.

**B3 — only the declared contributions are removed.** For a blocked
`(layer, head, reader)`:

- the recorded distribution is zero on every blocked source and sums, with
  the sink, to one;
- on the remaining sources it equals the natural scores' softmax restricted
  to them, to the backend's arithmetic;
- every other head at that layer, every other reader position, and every
  layer not named, is bit-identical to the natural run up to the first point
  the blocked write reaches.

**B4 — K and V rows are untouched.** A block changes what a reader takes
from the cache. It does not change what any position wrote to it. The
blocked source's K and V rows remain, and unblocked readers and layers read
them as before.

**B5 — causality is preserved.** A source must be strictly earlier than its
reader, or the reader itself only if the plan lets a position attend to
itself and the declaration says so explicitly. A block can never admit a
position the causal mask excludes.

**B6 — firing and receipt.** Each `(layer, head, reader)` that applied
reports a firing with the number of sources removed and the mass they held
in the natural distribution. The receipt names the declaration by hash. A
declared address the run never reached is reported, as in INTERVENE-1 and 2.

**B7 — held through the continuation.** Later positions are not blocked
unless declared. They read the blocked reader's own K and V rows, which
carry the consequence.

## Refusals, before the first token executes

- a layer without softmax attention;
- a head the layer does not have;
- a source not earlier than its reader, or a reader of zero;
- a block that would leave a reader with no source and no sink;
- a `Bundle` or `History` carrier (hyper-connected or attention-residual
  components), as in INTERVENE-1 and 2;
- an attention operator that is not plain softmax attention over a KV cache:
  gated-delta, KDA, MLA and other recurrent or factorised forms;
- a sliding-window span whose window has already dropped a named source:
  refused, not silently ignored, since "blocked" and "already gone" are
  different conditions;
- a backend that cannot serve per-head attention distributions, including
  any lowered or Metal path until it is separately qualified;
- a block combined with a head replacement at the same `(layer, head,
  reader)`, where the order of application would be ambiguous.

## Qualification before any use on a real model

On the golden plan, on both CPU backends:

1. the no-op law (B2);
2. exactness against a reference computed independently from the recorded
   natural scores (B3);
3. locality: every write strictly before the blocked one is bit-identical
   (B3), and the blocked source's K and V rows are unchanged (B4);
4. equivalence with truncation where one exists: blocking every source
   before position p at every layer, for every reader from p on, must equal
   running the suffix alone only if the plan has no position-dependent term
   that makes those differ; where they differ, the test states why and pins
   the difference;
5. every refusal above;
6. a mutation check on the implementation, as for the earlier seams.

On the real model, as an in-run gate of whichever experiment uses it: the
no-op block reproduces the natural run bit for bit, and a block's recorded
distribution passes B3 on every firing.

## What a result with it can and cannot show

Blocking the subject tokens at the answer-emitting position, and finding the
answer survives, does not show the answer was resolved earlier. The entity's
information may have been copied into intermediate positions, which the
reader can still attend to. So a use of this seam needs, at least:

- **source-specific controls:** blocking the subject tokens against blocking
  an equal number of other prompt tokens with matched natural attention mass;
- **path-specific controls:** blocking the subject tokens and the path
  positions together, against each alone;
- **layer scoping:** all layers against a declared band, since a block at
  every layer and a block where the read is believed to happen answer
  different questions.

Those belong to the experiment's protocol, not to this contract. The
contract's job is that whatever is declared is exactly what happens.

## Not in this contract

Editing K or V rows; changing scores other than by exclusion; blocking on
recurrent operators; any lowered or GPU path; and any use before the
qualification above passes.
