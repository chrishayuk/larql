# GW-SG-CONSTRUCT-2 — natural-only feasibility census protocol

**Status:** protocol text. Frozen before the census runs; the verdict, when
it exists, is in
[gw-sg-construct-2-census-results.md](gw-sg-construct-2-census-results.md).
This file is not edited after the run.
**Kind:** feasibility rung. Unmodified prompts only. No intervention, no
observer, no carrier, head value or attention distribution captured, and no
construction candidate.
**Scope:** Gemma 3 4B on the larql VINDEX3 executor, CPU production backend.
**Decisions it rests on (2026-11-14):** sub-national regions as the primary
domain; the complete capped inventory as the candidate population; the
alias-aware first-token scoring contract; a 0.10 non-inferiority margin with
200 confirmation subjects per split as the planning target. Cities are a
separately registered possible successor, not a fallback inside this
experiment. Countries stay a separate diagnostic population.

## Question

Can the region population support the planned construction design? That is:
after the scoring contract and donor eligibility are applied to the model's
natural answers, are there enough entities in each role?

It is not a question about construction. First-token correctness is the
operational outcome of this programme, not a measure of whether the model
knows a fact: a region the model can describe correctly in a sentence but
does not name in its first token counts as not surviving.

## Population

The 1,210 region entities approved from the rung 0 inventory
([report](gw-sg-construct-2-rung0.md)): first-level administrative units
from a GeoNames snapshot, with exactly one seat, a seat whose name differs
from the region's, a globally unique region name, and at most ten per
country. Every entity is in the census. None is replaced.

An approved entity that fails a check under the final prompts below is kept
in the record as excluded, with its reason. It is not substituted. 54 of the
1,210 are excluded that way, all by the function-word rule in the scoring
contract, which rung 0 had applied to one spelling and to words only. That
leaves **1,156 entities and 4,624 prompts**. The exclusion was decided from
tokens and names alone, before any prompt ran.

**Identity.** `bench/gw-sg-construct-2/population.json`, built by
`scripts/gwsgconstruct2_census.py freeze` from the rung 0 inventory and the
container tokenizer. `bench/gw-sg-construct-2/census-freeze.json` binds the
population, every shard protocol, the runner binary, the requirements and the
hash of the script that scores them. Those hashes, with this document's and the runner's, are
recorded in the experiment registry before any prompt runs.

## Prompts

Two relations, two templates each, four prompts per entity:

| Relation | Canonical | Question |
|---|---|---|
| seat | `The capital of {region} is` | `Question: What is the capital of {region}?\nAnswer:` |
| country | `The country of {region} is` | `Question: What is the country of {region}?\nAnswer:` |

Within a template the two relations' prompts differ in one word and have the
same number of tokens, for every entity. That is a requirement of the
population, checked at freeze: GW-SG-OPSITE-1 was confounded by relation
prompts of unequal length, and anything built on this population later must
not inherit that.

## Scoring contract

1. **Aliases.** A seat's aliases are GeoNames `name` and `asciiname`. A
   country has its GeoNames name. No other alias exists, and none is ever
   taken from model output.
2. **Accepted tokens.** For each alias, the first token of the alias as it
   tokenizes after the prompt. They are computed per prompt and stored in the
   frozen population.
3. **Match.** A prompt is correct when the model's first emitted token is in
   its accepted set. One token is generated and nothing later is consulted.
4. **Entity exclusions, from annotations.** Checked at freeze, on both
   spellings of every answer:
   - *function words.* A fixed list of 45 words that begin ordinary prose
     (`the`, `a`, `an`, `it`, `is`, `in`, `as`, `la`, `el`, `al`, …; the list
     is in the script). An entity is excluded when an answer's first word is
     on the list, splitting on spaces, hyphens and apostrophes (so `Al-Kut`
     is excluded), or when one of its accepted tokens is, as a whole token, a
     listed word in lower, capitalised or upper case. Without the second
     clause a continuation beginning "A vibrant city" or "It is" would score
     as correct for a seat such as Asmara or Ijevan;
   - a prompt/answer boundary that retokenizes;
   - seat and country sharing an accepted token;
   - relation prompts of unequal length.
5. **Collisions.** Two candidate answers collide when their accepted sets
   intersect.

## Roles

Entities are ranked by `sha256` of a fixed seed and the region code. Roles
are fixed shares of the population, assigned by rank before the census, in
the proportions the design needs:

| Role | Entities | Use in the later design |
|---|---:|---|
| validation | 385 | confirmation split |
| test | 385 | confirmation split |
| construction | 193 | building cached states |
| selection | 116 | choosing among candidates |
| site | 77 | locating an operator site, if that arm is pursued |

The shares are 403 : 403 : 202 : 121 : 81, applied to the 1,156.

No entity changes role, whatever the census shows.

## Survival and donor eligibility

- **Survival.** An entity survives when all four of its prompts are correct.
- **Donor.** Within a role, a surviving entity's donor is the next surviving
  entity in rank order, cyclically, that is in a different country and whose
  seat and country answers share no accepted token with the entity's seat
  and country answers, in either template.
- **Donor eligibility.** A survivor with a donor is donor-eligible. One with
  none is not.

The rule is deterministic and fixed here. It uses natural correctness only
through survival; it never looks at which entities would make a result
stronger.

This is the same kind of rule as GW-SG-BRIDGE-1B's eligibility, which also
conditioned on natural correctness, applied to entities instead of rows and
before the cohort is formed instead of after. It means a later experiment on
this population concerns facts the model already answers in its first token.
That is a restriction on what the experiment can claim, and it is stated
here so it is not discovered later.

## Requirements and verdict

Fixed before the run. Counts are donor-eligible survivors per role.

| Role | Target | Minimum |
|---|---:|---:|
| validation | 200 | 150 |
| test | 200 | 150 |
| construction | 100 | 75 |
| selection | 60 | 45 |

| Verdict | Condition |
|---|---|
| `qualifies_at_target` | every role meets its target |
| `qualifies_at_minimum` | every role meets its minimum, and not all meet their target |
| `infeasible` | any role is below its minimum |

The site role is reported and does not enter the verdict; the operator arm
is conditional on a separate localization experiment.

With these role sizes the target needs 52% of entities to survive in every
role and the minimum needs 39%.

The targets come from the full-family simulation: 200 per confirmation split
is where a 0.10 non-inferiority claim becomes reliable, and 150 is the least
worth considering. They are planning figures. Precision is reassessed after
this census, from its measured survival and without any construction
outcome, before a construction protocol is frozen.

If the verdict is `infeasible`, that is the result. The inventory is not
re-drawn, the cap is not lifted, the prominence of entities is not used to
swap them, the scoring contract is not loosened, and cities are not
substituted. A city experiment would need its own registered protocol.

## What is reported

- Natural first-token accuracy for each relation and template.
- Entities surviving, overall and by role; the distribution of correct
  prompts per entity.
- Survival by strata fixed here, all descriptive and none gating: seat
  population band (under 100,000; 100,000 to 1,000,000; over 1,000,000);
  continent; whether the seat has one alias or two; and whether the seat's
  accepted token already appears in the prompt, which marks answers that
  could be copied. A pre-run review found that most seat answers are credited
  on a short word-piece (a single letter for about a fifth of them); a
  constant-token strategy could score at most 2%, but the weakness of
  first-token evidence for such answers is a stated limit of the contract.
- Countries and continents among donor-eligible survivors, by role.
- **Donor audit, by role:** how many entities took the next entity in rank
  and how many skipped; the longest skip; how often a donor is reused and
  the most any donor is reused; mutual pairs; the same-continent rate and
  the mean absolute log10 gap in seat population (a population of zero in
  the source counted as one), each against plain next-in-rank pairing, which
  unlike the rule may pair two entities of one country.
  This is the check that the collision-aware rule is not systematically
  choosing distant, easy or atypical donors. It is evidence for a later
  audit, not a gate here.

## Execution

- 4,624 prompts, one generated token each, in 16 shards of contiguous rank
  order. The runner is started from the repository root.
- Runner: `gwsgconstruct1_census`, the natural-only census binary written
  for GW-SG-CONSTRUCT-1. It attaches no observer and arms no intervention,
  refuses if the population file's hash differs from the protocol's, writes
  rows under a partial name and its manifest last. Its manifest records
  interventions and observers as zero.
- The report refuses unless the freeze index still describes the population,
  shard protocols, requirements and script present; every shard is complete,
  natural-only, run on this population under one of the frozen protocols,
  each exactly once, by one executable and one plan, with the row count and
  row hash its manifest states and exactly one generated token per prompt;
  no prompt appears twice; and the shards together cover exactly the frozen
  prompts.
- Every attempt lives under one parent directory, and the report reads that
  whole directory, not a list it is given. Two complete runs of one shard are
  therefore both seen and the report refuses. A directory without a manifest
  is an incomplete attempt: it is never scored, and its name is listed in the
  report.
- The freeze index also records the runner binary's hash, and a shard run by
  any other binary is refused.

## Not in scope

Carrier capture; interventions; candidate construction; operator sites;
cities; countries; any change of rule in response to the census.

## Files

- `scripts/gwsgconstruct2_census.py` (`freeze`, `protocol`, `report`) and
  `scripts/test_gwsgconstruct2_census.py`.
- `bench/gw-sg-construct-2/population.json`,
  `bench/gw-sg-construct-2/census-protocol-*.json` and
  `bench/gw-sg-construct-2/census-freeze.json`.
