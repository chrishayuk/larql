# GW-SG-OPSITE-1 — where is the relation compiled on these prompts?

**Status:** design and analysis frozen 2026-11-14, before the observational
run. Results, when they exist, are in
[gw-sg-opsite-1-results.md](gw-sg-opsite-1-results.md).
**Kind:** observational qualification rung. Unmodified prompts only; no
intervention.
**Population:** GW-V2 construction subjects only (the train split, 44
subjects). No confirmation subject, and none of GW-SG-BRIDGE-1B's held-out
subjects.
**Scope:** Gemma 3 4B on the larql VINDEX3 executor; capital and language;
the canonical and question templates.
**Claim boundary:** candidate sites on this executor and these prompts. Not
that computation from a site is sufficient, not a causal attribution, not a
construction result, and no claim beyond these 44 subjects.

## Why

The semantic-graph (SG) line located relation compilation causally, in MLX,
on its own templates and countries: block 6 head H6 for capital and language
in the statement form, and a late step around block 19 for the question
form. An operator-derived construction would resume one position from such a
site. Before any such arm is registered, the sites need checking on the exact
prompts and executor it would run on. SG's evidence nominates candidates; it
does not establish them here.

A companion rung qualifies the machinery an operator arm would use, on a
synthetic model: `opplan/exec/tests/operator_resume.rs` in `larql-vindex`.
Resuming one position from the carrier entering an upper layer, with a query
head's own value substituted there, reproduces the plain run bit for bit on
the reference and production CPU backends; a foreign or zeroed head value
moves the output; and a head below the resumed range, a head the layer lacks,
a wrong-width or non-finite carrier, and carrier entry on a full image all
refuse before the position advances. That plan has two layers, so it does not
show a deep resume on the real model; that would be an in-run identity gate.

## Prompts

The 176 frozen GW-V2 train rows for capital and language on the canonical
and question templates, token ids unchanged:

| Relation | Canonical | Question |
|---|---|---|
| capital | `The capital of {subject} is` | `Question: What is the capital of {subject}?\nAnswer:` |
| language | `The official language of {subject} is` | `Question: What language is spoken officially in {subject}?\nAnswer:` |

Each prompt token gets one role, from character offsets of the frozen text,
with no model involved:

| Role | Tokens |
|---|---|
| `cue` | tokens overlapping the relation's cue words: `capital`; `official`, `language`; `language`, `spoken`, `officially` |
| `subject` | tokens overlapping the subject's name |
| `final` | the last prompt token |
| `other` | everything else, including the start token |

## What is recorded

One natural run per prompt, observed at the final prompt position only:

- every query head's attention distribution over source positions, at every
  layer;
- the carrier after the attention write and after the FFN write, at every
  layer.

Nothing is replaced, scaled or zeroed. The observer does not alter execution
arithmetic.

## Measures

All are computed per template, since the two templates are expected to
differ.

**M1 — cue attention.** For each (layer, head) and each relation: the mean,
over subjects, of the attention mass the final position puts on `cue` tokens.
The same for `subject` tokens is reported beside it.

**M2 — relation separation.** For each layer and each of its two writes, with
the 88 carriers of a template (44 subjects × 2 relations):

- `accuracy`: leave-one-subject-out nearest-centroid classification of the
  relation. Both of a subject's carriers are held out together.
- `separation`: the distance between the two relation centroids divided by
  the root-mean-square distance of carriers to their own relation's centroid.

**M3 — step.** The change in `separation` across each write, and across each
layer (after its FFN write against after the previous layer's).

## Registered expectations

These are SG's candidates restated as checkable statements. Each is marked
`consistent` or `different`, and when different the observed site is named.

| ID | Template | Statement |
|---|---|---|
| E1 | canonical | Among the heads of layers 4 to 8, layer 6 head 6 has the largest cue attention (M1), for capital and for language. |
| E2 | canonical | The largest single-layer step in separation (M3) over layers 0 to 12 falls in layers 6 to 8. |
| E3 | question | Among layers 12 to 23, the layer whose best head has the largest cue attention (M1) lies in 16 to 20, for both relations. |
| E4 | question | The largest single-layer step in separation (M3) over layers 12 to 23 falls in layers 16 to 20. |

Layers and heads are zero-based, as in the GW documents (the read head of
GW-SG-BRIDGE-1B is layer 24 head 1).

Also reported, with no expectation attached: the first layer at which
`accuracy` reaches 0.95 and stays there; the top five (layer, head) pairs by
cue attention over all layers; and whether the two relations agree on them.

## How the results may be read

- `consistent` on a template means SG's candidate site is also where this
  executor shows the cue being read and the relation separating. It becomes
  the candidate address for a later, separately registered operator arm.
- `different` means the candidate address for that template is the observed
  one, and SG's is not carried over.
- Neither says a resume from that site would reproduce the relation-control
  state. SG found the compiling FFNs depend on the already-carried state, and
  that relation identity is decodable several blocks before it is usable.
  M2 can therefore rise earlier than the causal site. That is why this rung
  is a qualification and not a result about construction.

## Not in scope

Any intervention; confirmation subjects; candidate construction comparisons;
cost or performance claims; currency; the alternate template; 12B.

## Files

- Protocol builder and analysis: `scripts/gwsgopsite1.py`.
- Runner: `crates/larql-demos/examples/inference/gwsgopsite1_observe.rs`.
- Protocol: `bench/gw-sg-opsite-1/protocol.json`.
