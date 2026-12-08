# GRAPH-ADDR-0 G7 — is "people" a feasible second domain?

**Run 2026-11-21 under the owner's GO for an annotation-only check.** Untracked working note.

## What was and was not done

- **Done:** one public Wikidata snapshot, analysed for coverage, crossing and dependence. Name token counts
  from the Gemma 3 4B tokenizer file (no model loaded).
- **Not done:** no model run, no activation read, no experiment file or sealed example opened.
- **Files:** `bench/graph-addr-0/feasibility/` holds `fetch_people.py`, `analyze_people.py`, `snapshot.json`
  (sha256 `c43a8372…b8db0e0`) and `people_feasibility.json`.

## Snapshot

621 people, selected as the most widely covered members (at least 60 Wikipedia language editions) of 16
occupation classes, from physicist to playwright. **Deceased people only**, so facts are stable and no living
person is included. Sixteen candidate relations were fetched. Religion, gender and cause of death were left out
deliberately.

## Findings

**1. Enough entities, if "applies" is the criterion.** Decoding an address needs the relation to apply to the
entity, meaning at least one annotated value. On that criterion:

| Relation set | People to whom every relation applies |
|---|---:|
| 6 relations, objects neither places nor dates: occupation, field, educated at, award, notable work, language | 209 |
| 7 such relations (adds employer) | 132 |
| 10 mixed relations (adds citizenship, birthplace, deathplace, burial place, birth and death century; drops award, notable work) | 323 |
| 12 mixed relations | 180 |

The working target was 120 entities, about 40 each for construction, admission-only and evaluation. Every row
meets it.

**2. Occupation is almost never a single value.** Only 13 of 621 people have exactly one annotated occupation,
and 442 have six or more. That does not block address decoding, where the relation only has to apply. It does
mean "occupation" has no unique object, which matters for the object-sharing control and for any later
encoding stage. A coarse alternative exists: 402 of 621 people fall in exactly one of the 16 selection classes.

**3. Single-valued relations are mostly places and dates.** The largest fully single-valued set of six is
birth century, birthplace, burial place, citizenship, death century and deathplace (291 people). Four of those
have geographic objects, so a design built on single-valued relations would bring geography back in as the
object. Single-valued relations of other kinds are sparse: field 155 people, movement 141, educated at 132,
employer 119, influenced by 83, notable work 80, award 79.

**4. Relations are mostly independent of one another.** Within that set of six, knowing one relation's object
improves a leave-one-out guess of another's by 0.13 or less for every pair except birth century and death
century (0.17 and 0.26). Those two should not both be used as if independent.

**5. Every relation has shared and unshared objects.** Each of the six has at least 10 objects held by two or
more people, and singletons as well, which the object-sharing control needs.

**6. Names are multi-token.** Of 291 names, 4 are one token, 240 are two to four tokens, and the longest is
nine. All 291 are distinct. The last-subject-token row is therefore the natural single-row arm for this
domain, and length matching has to be done within name-length strata.

**7. No overlap with excluded material as subjects.** Every excluded set is countries or regions. Countries
and cities do appear here as objects of citizenship and place relations.

## Limits

- **Relation generalisation is thin.** With six or seven non-geographic relations, splitting into construction,
  admission-only and held-out leaves two or three relations per split. The relation is the unit for that
  claim, so its resolution will be coarse however many people are used. Both domains together give about six
  held-out relations.
- **Templates are not written or checked.** The study needs six or more paraphrase templates per relation,
  split into build and held-out and matched in token length across relations. That is a writing task checkable
  with the tokenizer alone; it was not part of this check.
- **Popularity is a proxy.** Wikipedia coverage stands in for how familiar the model is with a person. Whether
  the model knows these people or facts was not tested and is not needed for decoding.
- **One snapshot, one selection rule.** The 16 classes and the 60-edition floor were my choices. Counts would
  move under other choices.

## Recommendation

People are feasible as the second domain for entity identification, unseen pairs and new entities. I would
use a mixed set of about ten relations and treat the six non-geographic ones as the core.

For new relations the domain is usable but weak on its own. If relation generalisation is to carry a claim,
either the two domains' held-out relations are pooled and reported as about six units, or a third source of
relations is added.

## Owner decision (2026-11-21)

People are accepted as the second domain for entity identification, unseen pairs and new entities, with the
six non-geographic relations as the core. **Pooling is rejected:** relation generalisation is reported per
domain, and a third domain is considered only if relation generalisation becomes a primary objective.
