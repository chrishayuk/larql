# GW-SG-FORMAT-1 — qualifying the instrument before the next large run

**Status:** DRAFT design, 2026-11-14. Not frozen. No model run. Items marked
**OPEN** need a decision before anything is built.
**Kind:** instrument qualification. Unmodified prompts only; no
intervention.
**Scope:** Gemma 3 4B on the larql VINDEX3 executor.
**Why it exists:** GW-SG-CONSTRUCT-2's natural-only census is heading for a
formal `infeasible` verdict, not because the model lacks the facts but
because it answers in sentences. That experiment is closed as registered and
is not repaired here. This is a separate protocol about the measurement.
**Claim boundary:** which prompt formats and measurements observe the
intended answer reliably. Nothing about carriers, relations inside the model,
or construction.

## The problem

The programme scores the first emitted token. On plain completion prompts
about sub-national regions the model's first token is usually the start of a
sentence:

| Prompt | Natural continuation begins |
|---|---|
| `The country of Minas Gerais is` | `located …` |
| `Question: What is the capital of …?\nAnswer:` | `The …` |

The interim census figures were 22% first-token accuracy for the seat
relation and 0.3% to 3% for country, with no entity correct on all four
prompts. GW-SG-BRIDGE-1B worked on a surface where the model happened to
answer in one token; the surface is a variable, and it was never qualified.

The fix cannot be to credit an answer that appears later. The intervention
acts on the final prompt position. An answer emitted five tokens on is
produced by further autoregressive computation, and crediting it changes the
causal measurement.

## Three measurements, kept apart

| ID | Measurement | What it is evidence of | What it is not |
|---|---|---|---|
| M-first | The first emitted token is in the answer's accepted set (the current rule) | the answer is the model's immediate output | whether the model knows the fact |
| M-readout | At the final prompt position, among the accepted tokens of every answer to that relation in the population, the correct answer's has the highest logit | the answer is selected over its competitors at the intervention boundary, whatever the model says first | that the model would generate it |
| M-gen | The answer, under a source alias, appears in a greedy continuation of fixed length | the model produces the answer eventually | a measurement at the intervention boundary |

No measurement stands in for another. Their agreement is reported for every
format. M-readout comes from the same forward pass as M-first and adds no
autoregressive step, which is why it is a candidate outcome for a causal
experiment and M-gen is not.

M-readout is a forced choice, and a forced choice can be right for the wrong
reason. Its chance level, and its accuracy under a control where the
relation word is replaced, are part of its qualification (see "Controls").

## Formats, fixed before any run

A small set, each defined for both relations, with the two relations'
prompts equal in token length within a format:

| ID | Format | Seat example |
|---|---|---|
| F1 | plain statement (the current canonical form; baseline) | `The capital of {region} is` |
| F2 | question and answer (the current question form; baseline) | `Question: What is the capital of {region}?\nAnswer:` |
| F3 | record | `Region: {region}\nCapital:` |
| F4 | few-shot record, k fixed exemplars before the query | `Region: {e1}\nCapital: {a1}\n…\nRegion: {region}\nCapital:` |
| F5 | chat instruction, in the model's own chat template, asking for the name only | `<start_of_turn>user\nName the capital of {region}. Answer with the name only.<end_of_turn>\n<start_of_turn>model\n` |

Known risks, stated now:

- **F4 puts other entities' answers in the context.** A later carrier
  experiment reads the entity from context at L24; exemplars are extra
  entities to read. F4 may qualify as an instrument and still be a poor
  surface for the causal experiment.
- **F5 changes the prompt from completion to chat.** GW-SG-BRIDGE-1B was
  measured on completion prompts. Nothing about it carries over to F5
  without a new bridge replication.
- **The designer has seen the CONSTRUCT-2 census outputs.** They motivate
  this rung. They are not used to choose among F1 to F5: the set above is the
  ordinary range of completion, record, few-shot and chat formats, and the
  choice is made only from the development evidence defined below.

**OPEN 1.** Whether this set is the right one, and the exemplars for F4
(they must come from outside every population used here or earlier).

## Populations

Disjoint from every population that has been run:

| Set | Source | Use |
|---|---|---|
| Development | regions that are eligible under the rung 0 rules but were left out of the CONSTRUCT-2 inventory by the ten-per-country cap (about 459 before the tightened function-word rule), first half by rank | comparing formats and measurements; choosing |
| Held-out | the same pool, second half by rank | validating the chosen format on entities it was not chosen on |

These regions have never been put to the model. The 1,156 CONSTRUCT-2
entities are not used: their natural answers under F1 and F2 have been read.
Countries remain a separate diagnostic population.

The pool over-represents countries with more than ten eligible regions,
because that is what the cap removed. That is a stated bias of the
development evidence, and a reason the chosen format must then be validated
on a broader population before any causal use.

## Qualification rule, to be frozen with numbers

On the development set, for each format and each of M-first and M-readout:

1. per-relation accuracy, for seat and for country;
2. entity survival: both relations correct;
3. agreement with M-gen, as a table.

A format-and-measurement pair is **eligible** when its entity survival and
both per-relation accuracies clear fixed floors, and it passes the controls.
At most one pair is chosen, by a fixed order: highest entity survival; on a
tie within a stated tolerance, M-first before M-readout and the lower-numbered
format. The choice is then validated on the held-out set against a floor
fixed in advance. Failing validation is a result; no second choice is tried
on the same held-out set.

**OPEN 2.** The floors. The CONSTRUCT-2 requirements needed 39% to 52% of
entities to survive four prompts; with one format, survival means two
prompts.

## Controls

- **Chance.** M-readout's accuracy when the correct answer is replaced by
  another entity's, to show what the forced choice scores by token frequency
  alone.
- **Relation-word control.** The same prompts with the relation word
  replaced by a neutral word of equal token length. A measurement that still
  scores well without the relation word is reading the entity, not the
  relation.
- **Constant-token baseline.** The best single token per relation and
  format, as in the CONSTRUCT-2 review.

## What a result licenses

- An eligible, validated pair becomes the registered instrument for a later
  natural-only census on a broader population.
- It does not license a carrier experiment. Any new format or scoring rule
  needs a fresh bridge replication (GW-SG-BRIDGE-1B's five contrasts, on the
  new surface) before any construction claim.
- If no pair is eligible, that is a finding about what first-token and
  readout measurements can observe on this domain with this model.

## Cost

About 230 development entities × 5 formats × 2 relations is 2,300 prompts,
with a fixed-length continuation for M-gen, and the same again for held-out
validation of one format. An order of magnitude less compute than the
CONSTRUCT-2 census, and it is spent before the next large run instead of
after it.

## Not in scope

Interventions; carriers; cached or operator-derived states; cities;
re-scoring any CONSTRUCT-2 response; changing CONSTRUCT-2's verdict.

## Open before freeze

1. The format set and F4's exemplars.
2. The qualification floors and the tolerance for ties.
3. The continuation length for M-gen.
4. Whether M-readout's competitor set is every answer in the population or
   a fixed sample.
