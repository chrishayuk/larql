# GW-SG-CONSTRUCT-2 — rung 0 report, for review

**Status:** annotation-only comparison and simulation, 2026-11-14. Nothing is
frozen or selected here. No model was run, no model output was read, and no
construction candidate exists.
**Design:** [gw-sg-construct-2.md](gw-sg-construct-2.md), a draft.
**Asks of the reviewer:** the four decisions at the end.

## 1. Ontology comparison

Two domains were counted from one source, a GeoNames snapshot taken
2026-11-14 (`admin1CodesASCII.txt` `sha256:2e4867f5…1ad3`, `countryInfo.txt`
`sha256:79f8f59e…f04`, `cities5000.txt` `sha256:5ca86543…5c6f`). GeoNames
publishes daily dumps without version tags, so the snapshot's hashes are the
pin; the files are not in the repository.

### Sub-national regions (first-level administrative units)

Entity: an admin-1 unit. Relations: its seat (the unit's single populated
place coded as a first-order seat or national capital) and its country.

| Step | Units |
|---|---:|
| Admin-1 units in the source | 3,865 |
| excluded: seat shares the region's name | 1,749 |
| excluded: no seat, or more than one, in the source | 257 |
| excluded: region name not unique worldwide | 139 |
| excluded: an answer begins with a function word | 83 |
| excluded: region name is also a country's name | 13 |
| excluded: seat and country share a first answer token | 4 |
| excluded: prompt/answer boundary retokenizes | 0 |
| **Eligible** | **1,669** |
| after a cap of 10 per country | 1,210 |
| after the cap, with a seat of at least 100,000 people | 484 |

A unit can carry more than one exclusion, so the rows do not sum.

| | All eligible | Capped | Capped and prominent |
|---|---:|---:|---:|
| Entities | 1,669 | 1,210 | 484 |
| Countries | 202 | 202 | 115 |
| Largest country's share | 2.8% | 0.8% | 2.1% |
| Africa / Asia / Europe / N. America / Oceania / S. America | 422 / 415 / 351 / 217 / 108 / 155 | 329 / 289 / 244 / 145 / 97 / 105 | 124 / 160 / 101 / 35 / 9 / 55 |
| Seats whose first answer token another seat shares | 54% | 50% | 35% |
| Seats with two accepted first tokens (alias spelling) | 117 | 88 | 37 |

What the counts say:

- The count target is met on paper: 1,210 entities across 202 countries
  against the 600 looked for.
- Nearly half of all regions are lost because they are named after their
  seat or the reverse (Baghdad, Tokyo, São Paulo). Those are the well-known
  ones. What remains leans toward regions whose seat has a different name,
  and many are obscure: Ghowr → Fayroz Koh, Nuristan → Parun.
- The prominence floor, taken from the source's population field and not
  from any model output, cuts the pool to 484. That is the number to plan
  against until a census says otherwise, and it is below the requirement in
  section 4.
- The country relation has 202 distinct answers for 1,210 entities. With ten
  regions per country, an entity donor drawn from the same country would
  share the answer. The donor map has to draw donors from another country.
- Half the seats share a first token with some other seat. That only costs a
  row when the colliding seat is among the row's four candidates, which a
  collision-aware donor map can avoid (section 2).

### Cities

Entity: a city of at least 100,000 people. Relations: its country and its
admin-1 region. Counts only; no tokenization pass was run on this domain.

| | |
|---|---:|
| Cities at or above the floor | 6,290 |
| with a globally unique name | 6,034 |
| with country and region in the source | 5,996 |
| Countries | 167 |
| Distinct region answers | 1,591 |
| Largest country's share | 11.0% (China 659, India 529, Brazil 383, USA 310) |

Ten times the regions' pool, and prominent by construction. Its weaknesses:
both relations are containment ("in which country", "in which region"), so
they may be one mechanism asked twice; the country answer has 167 values, so
collisions are heavy; and a per-country cap of 10 would leave at most 1,670
(167 countries), a figure not computed here.

### Not counted

| Domain | Why not counted here | Standing concern |
|---|---|---|
| Chemical elements | 118 entities, below the requirement in section 4 | symbol is spelling, group and period have 18 and 7 values |
| Biological taxa | needs a second source and a pinning scheme | knowledge thin below well-known species |
| Notable people | needs a second source; relations multi-valued | prior probability dominates the answer |
| Countries | retained as a separate diagnostic population, never pooled into confirmation | exhausted: 32 eligible, all exposed |

### Assessment

Neither counted domain is ready to select.

- Regions have the cleaner relation pair (a seat is a fact about the region,
  a country is a containment) and good geographic spread. Their risk is
  knowledge: the naming exclusion removes the famous ones.
- Cities have the numbers and the prominence. Their risk is that the two
  relations are not distinct enough to test relation transfer.
- A hybrid is possible and uncounted: regions as entities with the prominent
  pool, cities as a second population with its own bridge replication.

Which risk is real can only be settled by a natural-only census, which is
rung 2 and has not been run.

## 2. Proposed scoring contract

A source-pinned, alias-aware first-token rule. It is 1B's rule with one
extension (aliases) and two exclusions, all decided from annotations.

1. **Answer aliases.** An answer's aliases are the source's own spellings of
   the name: GeoNames `name` and `asciiname`. No other alias is admitted, and
   none is ever added from model output. This is what would have credited
   "Brasilia" for "Brasília". It would not have credited "Mandarin Chinese"
   for "Chinese", and nothing in this contract does.
2. **Accepted tokens.** For each alias, the first token of the alias as it
   tokenizes after the prompt. An answer's accepted set is the set of those
   tokens: one for most answers, two for 88 of the 1,210 capped seats.
3. **Match.** A continuation is credited with an answer when its first
   emitted token is in the answer's accepted set. Nothing after the first
   token is consulted. A restated question or a description scores as wrong,
   as now.
4. **Function-word exclusion.** An entity is excluded when any of its
   answers begins with a word from a fixed list of articles and particles
   (`the`, `a`, `la`, `el`, `de`, `al`, …; 21 words, listed in the builder).
   Otherwise "The Hague" would credit any continuation beginning "The". 83
   regions are excluded for this.
5. **Collisions.** Two candidate answers collide when their accepted sets
   intersect. A row is in a contrast's scoring set only when the labels that
   contrast compares do not collide, as in 1B.
6. **Collision-aware donors.** 1B fixed donors by rank and then lost the
   rows that collided. Here the donor of an entity is the next entity in
   rank order, within its split, whose country differs and whose four
   candidates do not collide. This is decided from annotations before any
   run. It keeps rows; it must be checked for the dependence it introduces
   between an entity and its donor.
7. **Relation-pair exclusion.** An entity is excluded when its two
   relations' accepted sets intersect. Four regions.

Analytic ambiguity of the rule, on the capped region pool, from tokens alone:

| Quantity | Value |
|---|---:|
| Seats with a single accepted token | 1,122 of 1,210 |
| Seats with two accepted tokens | 88 |
| Seats sharing an accepted token with at least one other seat | 603 (50%) |
| the same, among prominent seats | 167 of 484 (35%) |
| Country answers sharing an accepted token with another entity's | 98%, by design: ten regions per country |

What the contract does not do, on purpose:

- It does not credit an answer that appears later in the continuation.
- It does not accept an alias from any source but the pinned one.
- It is not validated. Validation is rung 2: natural accuracy under the
  rule, and a hand-checked sample of what it credits and refuses. If it
  credits explanations or refuses plain correct answers at a rate the
  protocol cannot carry, the response is to say so, not to loosen it.

A more permissive rule, if one is ever wanted, is a different experiment
with its own rung 3. The first emitted token is where the intervention acts.

## 3. GW-SG-OPSITE-1, recorded as a negative localization

[GW-SG-OPSITE-1](gw-sg-opsite-1-results.md) is closed as a negative result.
Block 6 head 6 and block 19 are not promoted to operator addresses, and the
heads that attention pointed to instead (layer 3 head 0; layers 17, 19, 22
and 23 on the question form) are not promoted either. Any operator arm needs
new causal evidence on this executor with prompt length controlled: relation
prompts of equal token length, or a position control. Until then rung 4 has
a cached arm only.

## 4. Statistical requirements

A simulation of the intended design, not the simplified one used before. It
carries the whole family of eight contrasts (1B's five on the copied-carrier
arms, plus three for a candidate: against the permuted control, against its
own leak, and against the copied foreign carrier), the simultaneous bound,
the target-subject and donor-subject bootstraps with the less favourable
taken, natural-answer attrition propagated through donors, scoring-set
losses and the coverage floors. Rates are frozen from 1B's adjudication and
natural accuracy from the two censuses already run. 300 simulated
experiments per cell.

Probability that the equivalence claim passes on both splits, at a 0.10
margin, by subjects per split:

| Natural accuracy | Candidate truly | 60 | 100 | 150 | 200 | 300 |
|---|---|---:|---:|---:|---:|---:|
| 0.875 | equal to the copied carrier | 0.42 | 0.74 | 0.91 | 0.99 | 1.00 |
| 0.875 | 0.05 worse | 0.02 | 0.08 | 0.17 | 0.25 | 0.44 |
| 0.875 | 0.10 worse | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 0.93 | equal to the copied carrier | 0.51 | 0.83 | 0.94 | 0.99 | 1.00 |
| 0.93 | 0.05 worse | 0.04 | 0.08 | 0.13 | 0.29 | 0.51 |
| 0.93 | 0.10 worse | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

At a 0.15 margin an equal candidate passes 0.90 to 0.93 of the time with 60
subjects per split, but a candidate 0.05 worse passes 0.84 to 0.95 of the
time at 150, and one 0.10 worse passes 0.40 to 0.45 at 300. That margin does
not support the word "equivalent".

Other gates in the same simulation:

| Quantity | 60 | 100 | 150 | 200 | 300 |
|---|---:|---:|---:|---:|---:|
| Every contrast clears its coverage floors, natural accuracy 0.875 | 0.84–0.88 | 0.94–0.95 | 0.97–1.00 | 0.99–1.00 | 1.00 |
| the same, natural accuracy 0.93 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Absolute-effect gate passes (candidate at 0.66 or better) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Bridge gates pass, given coverage | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

What it says:

- **150 subjects per split is the floor for an equivalence claim at 0.10**,
  and 200 is where it becomes reliable (0.99). That is 300 to 400
  confirmation subjects.
- **The gate is honest at its boundary and blunt inside it.** A candidate
  0.10 worse never passes. A candidate 0.05 worse still passes 13% to 29% of
  the time at 150 to 200. A pass therefore licenses "within 0.10 of a copied
  carrier", not "equal to".
- **Coverage is a real risk below 150** when natural accuracy is at the
  CONSTRUCT-1 census level: about one experiment in six would lose a
  contrast to the row floor at 60 per split. It disappears at 0.93.
- **The absolute-effect gate is not the constraint.** It passes at every
  size, so a useful but non-equivalent candidate can always be reported.

Requirement, assembled:

| Set | Subjects | Basis |
|---|---:|---|
| Confirmation | 300 to 400 | 150 to 200 per split, from the table |
| Construction | about 100 | 1B built nothing; CONSTRUCT-1 planned 30 to 44. More subjects make a steadier cached state. A guess, not a result. |
| Selection | about 60 | enough for the absolute gate at its own power |
| Causal site-localisation, if an operator arm is wanted | about 40 | as OPSITE-1 |
| **Total surviving a census** | **500 to 600** | |

The census survival rate on a new domain is unknown. At the 0.875 of the
country census the inventory would need about 600 to 700; at a lower rate,
more. Against that:

- regions, capped and prominent: 484. Short, before any attrition.
- regions, capped: 1,210. Enough only if the model knows obscure seats.
- cities: 5,996. Enough at any plausible survival rate.

Not in the simulation, and each can only raise the requirement: a natural
accuracy below 0.875 on a harder domain; donor dependence beyond the
two-way bootstrap; the collision-aware donor rule's own dependence; and any
between-relation difference in the candidate's shortfall.

## 5. Decisions for review

1. **Domain.** The priority domain meets the count but not, on current
   evidence, the requirement once prominence is applied. Options: (a) regions
   with the prominence floor relaxed, accepting an unknown knowledge risk
   that a census would measure; (b) cities, accepting that the relation pair
   is weaker; (c) both as separate populations, each with its own bridge
   replication. This report does not choose.
2. **Whether to spend a natural-only census on option (a) before choosing.**
   It is the only way to learn whether the model knows obscure seats, and it
   would have to be run on a pre-frozen cohort so that it cannot be used to
   pick subjects.
3. **The scoring contract in section 2**, including the collision-aware
   donor rule, which is new.
4. **The equivalence margin and size.** 0.10 at 150 to 200 per split is what
   the simulation supports. A smaller margin is not attainable with these
   domains.

Countries remain a separately labelled diagnostic population in every
option. They are not pooled into confirmation and their outcomes are not used
to tune the ontology.

## Files

- `scripts/gwsgconstruct2_ontology.py`, `bench/gw-sg-construct-2/ontology.json`
  (funnel, diversity, and the 1,210 capped region entities with their
  accepted tokens).
- `scripts/gwsgconstruct2_family.py`, `bench/gw-sg-construct-2/family.json`.
- `scripts/gwsgconstruct2_samplesize.py`, `bench/gw-sg-construct-2/samplesize.json`
  (the earlier, simplified table).
