# GW-BREADCRUMB-1 — do path positions carry the answer beyond their tokens?

**Status:** DRAFT design, 2026-11-14. Not frozen. No model run. No address,
threshold or population in it is fixed. It is the causal successor to
[GW-ANSWER-PATH-1](gw-answer-path-1.md) and replaces that draft's rungs 2
and 3. Rung 1 closed with no statement;
[GW-ANSWER-PREFIX-1](gw-answer-prefix-1-results.md) then gave the surface
used in "First experiment" below.
**Scope:** Gemma 3 4B on the larql VINDEX3 executor.
**Claim boundary:** whether the state at a generated position, with the
visible tokens held fixed, is necessary or sufficient for the answer that
follows. Not that the model writes a pointer or an edge; not a faster way to
run it.

## The question

Two prompts can produce the same visible path and different answers:

```text
The country of Minas Gerais is   located  in   Brazil
The country of Bavaria is        located  in   Germany
```

The tokens ` located` and ` in` are identical. If something at those
positions differs between the runs in a way that decides the answer, the
path is carrying computation and not only text.

That transformers hold contextual state at every position is not in
question. The finding would be narrower: that a specific path position holds
state that is necessary or sufficient for which answer is selected, with the
tokens unchanged, and that a matched manipulation that does not move that
state does not move the answer.

## Three carriers, and what the seams can separate today

| Carrier of the breadcrumb | Meaning | Testable now? |
|---|---|---|
| Token | the identity of the path token | Yes: force a different path (rung 1 does this observationally) |
| Residual | the path position's own stream | Partly: a carrier replacement at a path position changes that stream |
| KV | what later positions read from the path position | No: needs source-position attention blocking ([V3-INTERVENE-3](v3-intervene-3-source-attention.md), a draft contract) |

**The entanglement to state up front.** Replacing the carrier at a path
position at layer L changes that position's stream from L on, and therefore
the K and V rows it appends at every layer above L. With today's seam a
"residual" transplant is a residual-and-everything-downstream transplant. It
can show that the position matters. It cannot say whether later positions
needed its stream or its cache entries. Separating those needs the blocking
seam.

## Arms

For a target run (entity A) and a donor run (entity B, same relation,
template and path, different country):

| ID | Arm | Tokens | State | What it tests |
|---|---|---|---|---|
| N | natural | A's | A's | baseline and eligibility |
| I | identity | A's | A's own carrier, replaced at the address | exactness gate |
| T-p | **same tokens, foreign state** | identical | B's carrier at path position p, layer L | does the answer follow the state at p? |
| T-0 | the same at the final prompt position | identical | B's carrier at P0 | where along the path the answer becomes movable |
| R-p | relation donor: A's own run under the other relation | identical path forced | carrier at p | does p carry the relation, the entity, or both (the 1B contrasts, moved along the path) |
| P | permuted carrier at p | identical | scrambled | generic disruption |
| K | matched control | identical | carrier from a donor with **the same answer** as A (another region of A's country) | a transplant that should change nothing if only the answer-relevant state matters |

Arm K is the control the central claim needs. If replacing A's state with
that of another region in the same country leaves the answer in place, and
replacing it with a region of another country moves the answer to that
country, the state at p is carrying something answer-specific and the result
is not just disruption.

Scoring: the answer token at the emitting position, by forced choice within
the relation's candidate set and by the first emitted token, kept apart as
in rung 1. Outcomes per row: A's answer, B's answer, or other.

## What each pattern would mean

| Transplant at a path position | Reading |
|---|---|
| answer follows the donor, control leaves it, permuted destroys it | the position's state carries answer-specific information: a breadcrumb in the residual-or-KV sense |
| answer stays with the target at every path position | the answer is read from the subject tokens at the emitting position; the path carries at most the query (account C) |
| answer follows the donor only from some layer or position on | where along depth and path the answer becomes fixed in the stream |
| relation donor moves the relation but not the entity | the path carries the query and not the answer, as GW-SG-BRIDGE-1B found at a single position |

GW-SG-BRIDGE-1B predicts the second and fourth rows on its own surface: there
the final position's carrier held the relation, and the entity came from
context. Whether that holds at path positions on these prompts is the open
question, and the prediction is recorded here before any run.

## Requirements carried in

- **A surface from rung 1.** A template with an eligible modal path, a
  cohort that takes it naturally, and S1 holding (the readout works at the
  emitting position).
- **Donors by rule.** Same path, different country for T; same country for
  K; assigned from annotations and natural path membership only. Arm K needs
  countries with at least two cohort regions, which this pool has by
  construction.
- **Disjoint entities** from those used to fix paths, and a fresh held-out
  set if rung 1's has been used to choose anything.
- **Layer.** L = 23, the address GW-SG-BRIDGE-1B used, as the primary; a
  small declared set of other layers as a profile. No layer is chosen from
  outcomes.
- **The evidence chain** of GW-SG-BRIDGE-1B: census, seal, identity replay
  for all rows before any transfer arm, landing check, one admission script.
- **The stage after**, once V3-INTERVENE-3 is built and qualified: blocking
  the emitting position's read of the path positions, of the subject tokens,
  and of both, with source-matched controls.

## The hypothesis this serves, and the question after it

The working hypothesis (2026-11-14, not established): a relational query is
executed as state transitions across layers **and** token positions, so the
graph being walked is one of computational states and not of static triples.
It is offered as one reading of why a causal interface was found at L24
while cheap construction of its state failed. That reading is post hoc for
the earlier results, whose prompts emitted the answer with no generated
path; there the only positions in play were prompt positions.

Two cases are kept apart. **Within-prompt:** prompt tokens interact through
attention and a relational state exists before the first generated token;
this is the case GW-SG-BRIDGE-1B and GW-CAR-1B measured. **Across
generation:** generated positions carry, update or fetch relational state
before the answer appears; this is what this experiment measures. They need
not share a mechanism.

**Three competing hypotheses, recorded before any run and none favoured:**

| Hypothesis | A transplant at a path position predicts |
|---|---|
| Answer-specific breadcrumb | the answer moves to the donor's |
| Query-state breadcrumb | the relation follows the donor; the entity stays with the target |
| Late retrieval | the answer stays with the target unless its retrieval is disrupted |

They are not exclusive. GW-SG-BRIDGE-1B, at one position on another
surface, found the second.

**An answer that does not move is not evidence of no breadcrumb.** The
position may carry the relation and not the entity, or its contribution may
be redundant with the subject tokens. The second hypothesis has its own
positive result, measured by arm R-p: the relation transfers, the entity
stays with the target, the answer changes to the target's answer under the
donor's relation, and a matched transplant that carries no relation change
(arm K) does nothing.

**The question after.** If path positions do carry answer-specific state:
are the positions needed, or only what they carry? Replacing their
contribution with a compact state and keeping the answer would be a
construction result, not a mechanism result. It needs the blocking seam to
remove the positions' contribution cleanly, a matched control, and a cost
ledger as in GW-SG-CONSTRUCT-1. It is not part of this experiment.

## What it would and would not license

A positive result shows state carried across token positions that decides
the answer. It does not show the state can be computed without running the
prefix, and it does not show a shorter execution. Reconstructing or
bypassing the state is a later question with its own cost ledger, as in
GW-SG-CONSTRUCT-1.

## First experiment, narrowed after GW-ANSWER-PREFIX-1

A draft. It needs its own protocol text, review, freeze and registry entry
before anything runs.

**What the observational run left open.** At ` in` the region's country is
readable through the output head (59%), not more than before the prefix
(69%), and alike under every relation word. So information is present at the
position. Whether anything later depends on it is untested. A simpler
account fits the readings equally: the country is accessible from the
subject tokens throughout, and ` in` is one more place it shows.

**Question.** With the visible tokens held identical, does replacing the
state at ` in` with another region's change which country the model goes on
to name? And is ` in` different in that respect from the last prompt token?

**Surface.** `The country of {region} is` followed by ` located in`, as in
GW-ANSWER-PREFIX-1.

**Arms**, per target region A:

| ID | State replaced | Donor | Tests |
|---|---|---|---|
| N | none | — | baseline and eligibility |
| I | A's own carrier at the address | A | exactness gate, every row, before any transfer arm |
| T-in | carrier at ` in` | B, a region of another country | does the named country follow the state at ` in`? |
| K-in | carrier at ` in` | C, another region of A's country | a transplant that should change nothing answer-specific |
| T-0 | carrier at the last prompt token | B | the same question one position before the prefix |
| K-0 | carrier at the last prompt token | C | its control |

The comparison of T-in with T-0 is the point. If both move the answer alike,
nothing is special about a generated position.

**Readout: the country the model actually names, two ways.**

1. *Same visible tokens to the answer (primary).* A's own natural
   continuation is teacher-forced after the transplant, up to the position
   where A's natural run names its country. There the next token is scored:
   A's country, the donor's country, or neither, by the model's actual next
   token and by forced choice among candidate countries, kept apart. Every
   visible token is A's own, so only state differs.
2. *Free continuation (secondary).* After the transplant the model continues
   greedily for 12 tokens. The first candidate country token it emits is
   scored the same way; none within 12 tokens is its own outcome.

**A trap to design around.** The token straight after ` in` is produced at
` in` itself, from the replaced state, so it follows the donor almost by
construction. It says nothing about later positions reading the breadcrumb.
In the two halves already run, the country is that immediate token for only
about one eligible region in ten (11 of 106, 8 of 94); otherwise it comes
one to nine tokens later. The registered outcome should use only regions
whose country comes at least one token after ` in`, where a later position
has to get the country from somewhere: the subject tokens, which are A's, or
what ` in` wrote, which is B's.

**Outcomes that separate redirection from damage.** Per row: A's country,
the donor's country, another country, no country. "Follows the donor" is the
donor's country specifically. Another country or none is degradation and is
reported as such. K-in and K-0 show what a transplant does when the donor's
answer is the same.

**Eligibility, by baseline behaviour only.** A region is eligible when its
unmodified run continues ` located in` and names its own country as the
first candidate country token within 12 tokens. In the two halves already
run that is 106 of 216 and 94 of 216. Arm K needs a second eligible region
of the same country: 87 and 77 regions have one.

**What stays open, for the owner:**

1. **Population.** Every region that passed the eligibility rules has now
   been put to the model in some experiment. The 432-region pool is spent
   for confirmation. The GW-SG-CONSTRUCT-2 inventory (1,156 entities) was
   run only in a census that was stopped early, and nothing in this line
   was chosen from it; some of its shards never ran. Using it, or cities,
   or a new entity type, is a decision.
2. **Layer.** A carrier replacement at layer L swaps that position's stream
   from L up. GW-SG-BRIDGE-1B used layer 23. The prefix run's by-layer
   profile shows the country reading stepping up at layer 24, which is a
   description and not an address. A rule should fix one primary layer and
   a small declared profile before any run.
3. **What a transplant cannot say.** It changes the position's stream and
   every key and value it writes above L. It can show the position matters.
   It cannot show whether later positions read it by attention; that needs
   the blocking seam.
4. **Thresholds.** None proposed yet.

## Open for the wider design

1. The relation-donor arm (R-p). The prefix run gives it no target at ` in`,
   where every relation word reads alike. ` located` is where the relation
   word shows, descriptively.
2. Whether to wait for the blocking seam before any second experiment.
