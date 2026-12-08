# GW-ANSWER-PATH-1 — is the answer resolved before the model says it?

**Status:** DRAFT design, 2026-11-14. Not frozen. No model run. Items marked
**OPEN** need a decision before anything is built.
**Scope:** Gemma 3 4B on the larql VINDEX3 executor.
**Relation to other drafts:** this absorbs the readout half of
[GW-SG-FORMAT-1](gw-sg-format-1.md). The format comparison there remains a
separate, smaller question.
**Claim boundary:** where along depth and along generated positions the
answer to a relational prompt becomes selected, and whether the generated
path contributes to selecting it. Not construction, not cost, not a graph
executor.

## The observation

On plain completion prompts the model often reaches the answer through other
tokens:

| Prompt | Continuation |
|---|---|
| `The country of Minas Gerais is` | `located in Brazil …` |
| `Question: What is the capital of the Bahamas?\nAnswer:` | `The capital of the Bahamas is Nassau.` |

First-token scoring calls these failures. They are failures of the
instrument, and they raise a question the programme has not asked: are the
answer and the path that expresses it separate things?

## Three accounts, not two

| | Account | Predicts |
|---|---|---|
| A | **Computed along the path.** The generated tokens build the state that retrieves the answer. | The answer is not selected at the final prompt position, and becomes selected only after the path tokens. Disturbing the path's computation loses it. |
| B | **Resolved, then expressed.** The answer is selected at the final prompt position and an output policy chooses how to say it. | The answer is selected among its competitors before any token is generated, specifically for the relation asked. |
| C | **Query held, answer fetched on demand.** A relation state is carried or re-derived across positions, and the entity read that produces the answer happens at the position that emits it. | The relation is identifiable at every path position; the answer becomes selected only at the emitting position; that position reads it from the subject tokens. |

GW-SG-BRIDGE-1B is evidence for something like C on its own surface: the
carrier at the emitting position held the relation, and the entity came from
the context at that moment. C is the account under which a transformer
resembles a query engine most closely, and also the one under which "the
answer exists before generation" is false. The design has to be able to tell
B from C, which a readout alone cannot do.

## The confound that decides the design

A fact about an entity can be decodable from the model's state without the
model having resolved any query. Entity tokens are enriched with attributes
as they are processed, so "Brazil" may be readable wherever "Minas Gerais"
has been read, whatever was asked. SG met this as "readable before usable".

So every readout here is taken as a **relation-crossed contrast**, never as
a raw accuracy:

| | Country answer selected | Seat answer selected |
|---|---|---|
| Country prompt | hit | cross |
| Seat prompt | cross | hit |

The answer counts as resolved for a query only to the extent that hits
exceed crosses. A readout that finds Brazil equally under the seat prompt is
reading the entity. The CONSTRUCT-2 prompts were built so that the two
relations' prompts have equal token length, which this contrast needs.

No learned probe is used at the first rung. The readout is the model's own
output head applied to the state: among the accepted tokens of every answer
to that relation in the population, which has the highest logit. Nothing is
fitted, so nothing can memorise the answers.

## Rung 1 — observation only

Unmodified execution with teacher forcing; no intervention.

For each entity and relation, at three kinds of position:

- **P0**, the final prompt position, before anything is generated;
- **the path positions**, with the model's own modal path forced token by
  token (for the country statement prompt, ` located`, then ` in`);
- **the emitting position**, where the answer is the natural next token.

At each, and at each layer through the model's own head (a logit-lens
reading, with its known unreliability at early layers stated):

1. forced-choice selection of the correct answer among the relation's
   answers, as the relation-crossed contrast above;
2. the same with the relation word replaced by a neutral word of equal token
   length, as the entity-only baseline;
3. chance and the best constant token.

What rung 1 can show:

- **Against B:** hits do not exceed crosses at P0.
- **For B or C, not distinguishing them:** hits exceed crosses at P0.
- **Where along depth and path** the contrast first appears.

What it cannot show: whether the path is necessary, or where the answer is
read from. Those are causal.

Population: the development pool of GW-SG-FORMAT-1 (regions never put to the
model), split into development and held-out. Paths are fixed per template
from the development half and then applied unchanged to the held-out half; an
entity whose natural continuation does not follow the modal path is excluded
by that rule and counted.

## Rung 2 — is the path necessary?

Interventions, sealed, and only if rung 1 gives a surface to work on.

- **Path transplant.** GW-SG-BRIDGE-1B's instrument, moved along the path:
  replace the carrier entering L24 at a path position with the same position
  of a donor run (another entity, same relation; the same entity, other
  relation). If the answer follows the donor's entity, the answer is carried
  in that position's stream. If it stays with the target, it is read from
  the target's context later. This uses the existing carrier seam and nothing
  new.
- **Skipping the path.** Force a continuation that omits the path tokens and
  asks for the answer directly, against the natural path, on the same
  entities. The two prompts differ, so this is reported as a contrast between
  conditions, not as a clean removal.
- **Blocking the read.** At the emitting position, prevent attention to the
  subject tokens. If the answer survives, it was already in the stream
  (A or B); if it is lost, it is fetched there (C). **The seam cannot do
  this today:** it replaces carriers and head values, not attention to chosen
  source positions. It would need a new, separately qualified capability.

## Rung 3 — does the relation state persist?

The bridge's five contrasts at each path position: does the carrier there
still hold the relation choice, does the entity still come from context, do
the two compose. A relation state that can be transplanted at every position
from P0 to the emitting position is what a query execution state would look
like. One that exists only at the emitting position is what a locally
recomputed one would look like.

## What each outcome would mean for the larger question

| Outcome | Reading |
|---|---|
| B | A resolved answer exists before generation. First-token scoring was hiding it; a readout at P0 is a valid outcome for causal experiments, and the construction question can be asked there. |
| C | The model holds the query and fetches on demand. The unit to cache or construct is the relation state, as in GW-SG-CONSTRUCT-1, and the place to measure is the emitting position under a forced path. |
| A | The path is part of the computation. Caching a state at the prompt's end cannot stand in for it, and a graph-style executor would have to reproduce the path. |

None of these is established by the observation that started this.

## Limits stated in advance

- A logit-lens reading through the model's head is unreliable in early
  layers; only the depth profile's late part should carry weight.
- Forced choice inflates accuracy relative to free generation. That is why
  the crossed contrast and the neutral-word baseline are the outcome, not the
  accuracy.
- Teacher forcing a path the model would not have taken is a different
  condition. Entities are restricted to those that take the modal path
  naturally, which restricts the claim to them.
- One model, one domain, two relations.

## Not in scope

Constructing or caching states; cost claims; cities; re-scoring CONSTRUCT-2
responses; any intervention before rung 1 is frozen and reported.

## Open before freeze

1. Whether rung 1 runs on its own first. It is cheap, needs no intervention
   and decides whether rungs 2 and 3 have a surface.
2. The templates and how a modal path is defined and frozen.
3. The floors for "hits exceed crosses", and the sample size they need.
4. Whether attention blocking is worth building and qualifying, given it is
   the one test that separates B from C directly.
