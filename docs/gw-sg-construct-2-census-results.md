# GW-SG-CONSTRUCT-2 — natural-only census result

**Status:** CLOSED 2026-11-14. **Terminated early for deterministic
futility**, by the experiment owner's decision, after 11 of 16 shards. This
is not a completed 16-shard census and the frozen report was not run.
**Verdict:** `infeasible`. The validation role is fully observed with no
surviving entity against a minimum of 150, and no unrun shard contains a
validation entity.
**Protocol:** [gw-sg-construct-2-census.md](gw-sg-construct-2-census.md),
frozen before the run and unchanged.
**What this is not:** evidence about any mechanism in the model. No carrier
was observed and no intervention was run. It is also not evidence that the
model lacks these facts.

## What was run

Shards 0 to 10 of the frozen census: 3,179 of 4,624 unmodified prompts, one
generated token each, covering 794 of the 1,156 entities in full. Shards are
in rank order, so the two confirmation roles are complete and the rest are
not:

| Role | Entities | Fully observed |
|---|---:|---:|
| validation | 385 | 385 |
| test | 385 | 385 |
| construction | 193 | 24 |
| selection | 116 | 0 |
| site | 77 | 0 |

Shards 11 to 15 were not run. Ten shards ran under the two workers; shard 10
was run directly, alone, while the workers were paused for another session's
measurement. All eleven have complete manifests, ran under the frozen
protocols with the frozen binary, and are preserved.

## Why it was stopped

The verdict requires at least 150 donor-eligible survivors in validation. An
entity survives when all four of its prompts are first-token correct. With
every validation entity observed and none surviving, the count is zero and
cannot rise: the remaining shards hold only construction, selection and site
entities. Running them would have spent compute without any possibility of
changing the registered decision.

The frozen report requires all 16 shards and refuses otherwise, by design.
It was not modified to accept a partial run. The figures below come from a
separate descriptive tally over the complete shards
(`bench/gw-sg-construct-2/census-early-termination.json`), which checked each
shard's manifest against the freeze index.

## What was observed

First-token accuracy, over the 794 fully observed entities:

| Prompt | Correct |
|---|---:|
| seat, statement | 180 / 794 (23%) |
| seat, question | 181 / 794 (23%) |
| country, statement | 2 / 794 (0.3%) |
| country, question | 22 / 794 (2.8%) |

Correct prompts per entity:

| Correct of four | Entities |
|---|---:|
| 0 | 528 |
| 1 | 152 |
| 2 | 109 |
| 3 | 5 |
| 4 | 0 |

No entity in any role survived.

## Why the prompts failed

The model answers in sentences. Its most frequent first tokens, from an
interim look at the first ten shards (722 entities):

| Prompt | Most frequent first tokens |
|---|---|
| `The country of {region} is` | ` located` (351), ` a` (281), ` known` (40), ` experiencing` (29) |
| `Question: What is the country of {region}?\nAnswer:` | ` The` (137), then the region's own first word |
| `The capital of {region} is` | ` a` (145), ` the` (123), ` located` (72) |
| `Question: What is the capital of {region}?\nAnswer:` | ` The` (358) |

`The country of Minas Gerais is` continues ` located`, on the way to "in
Brazil". Under a first-token rule that is a miss whether or not the model
goes on to say Brazil, and one generated token cannot tell.

The country templates were written for this census so that the two
relations' prompts would have equal token length. Nothing checked, or could
have checked without a model run, that the model completes them with a
country name. The earlier country censuses had shown the same behaviour at a
smaller scale. That risk should have been named in the protocol as its
largest; it was not.

## What the result means

- **For this experiment:** the region population cannot support the planned
  design under the registered instrument. GW-SG-CONSTRUCT-2 stops here,
  before any carrier intervention.
- **For the model:** nothing. First-token correctness is this programme's
  operational outcome. These rates measure how the model begins a sentence
  on these prompts.
- **For the programme:** the instrument is now a larger obstacle than the
  mechanism. First-token scoring on plain completion prompts held on the
  narrow surface where GW-SG-BRIDGE-1B was measured and does not hold beyond
  it.

## Not done, by rule

- The population was not redrawn and no entity was replaced.
- The templates were not changed and no further template was tried.
- The scoring contract was not loosened, and no answer later in a
  continuation was credited.
- Cities were not substituted.
- The frozen report and the scoring script were not edited.

## Where the work goes next

Two drafts, both separate protocols and neither a repair of this one:

- [GW-ANSWER-PATH-1](gw-answer-path-1.md): whether the answer is selected
  before the model says it, and whether the generated path contributes.
- [GW-SG-FORMAT-1](gw-sg-format-1.md): qualifying prompt formats and
  measurements on a population never put to the model.

The census responses motivate both. They are not to be used to choose a
format or a threshold in either.

## Records

- Frozen: population `sha256:772c2d6f…6d87`, freeze index
  `sha256:c059c941…11bd`, scoring script `sha256:69495d8c…6be5`, protocol
  document `sha256:f2128d82…c8b8`, runner binary `sha256:3b48c8b3…9743`; all
  recorded in the experiment registry before the run.
- Early-termination tally: `bench/gw-sg-construct-2/census-early-termination.json`,
  with each complete shard's manifest hash.
- Raw rows and logs: `output/gw-sg-construct-2/` (gitignored), including
  `census.log` with the pause, the directly run shard and the termination.
- The source snapshot: `output/gw-sg-construct-2-sources/`.
