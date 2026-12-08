# GRAPH-ADDR-0 — country relations, split check and draft templates

**Run 2026-11-21 under the owner's GO for a model-free check.** Untracked working note.

## What was and was not done

- **Done:** one public Wikidata snapshot of 197 sovereign states and 24 candidate relations; coverage,
  dependence, object-sharing and name-in-answer checks; a seeded split check for both domains; draft paraphrase
  templates checked with the Gemma 3 4B tokenizer file.
- **Not done:** no model run, no activation read, no capture. No exclusion list was opened: the 30 excluded
  held-out subjects are handled as a worst-case subtraction of 30 countries.
- **Files:** `bench/graph-addr-0/feasibility/` (`fetch_countries.py`, `analyze_countries.py`,
  `countries_snapshot.json` sha256 `63d22481…5b624e05`, `check_splits.py`, and their JSON outputs) and
  `bench/graph-addr-0/templates/` (`templates.json`, `check_templates.py`, `template_check.json`).

## Country relations

**1. There are enough relations, but they fall into three groups of unequal value.**

| Group | Relations | Property |
|---|---|---|
| Shared objects | continent, currency, official language, form of government, time zone, lowest point, borders, plug type, driving side | Several countries hold the same object, and some hold it alone. These support the object-sharing control |
| One object per country | capital, calling code, internet domain, highest point, anthem | Almost every object belongs to one country (capital: no object is shared by two). Knowing the answer is knowing the country |
| Answer contains the country's name | flag (97%), coat of arms (96%), highest court (82%), central bank (76%), legislature (64%) | Not usable: the answer restates the subject |

Nine relations are proposed as the core: capital, currency, official language, continent, form of government,
time zone, highest point, calling code and internet domain. Four more are proposed as admission-only: borders,
driving side, plug type and lowest point. All thirteen apply to 150 countries, so at least 120 remain after the
worst-case exclusion. The design needs 60.

**2. The one-object-per-country relations are an answer shortcut.** If an activation carries the answer
("Paris"), it identifies the pair (France, capital) without carrying the entity or the relation separately.
The scoping draft's requirement that every relation has entities sharing an object cannot be met by capital,
calling code, internet domain or highest point. They can stay, but entity decoding on them must be reported
apart from the shared-object relations, where two countries with the same answer still have to be told apart.

**3. Continent is predictable from other relations.** Knowing a country's form of government, official
language or currency improves a leave-one-out guess of its continent by 0.21 to 0.44. No other pair among the
core nine is flagged. Continent should not be read as independent evidence beside those three.

**4. Two relations must not be used together.** "Language used" and "official language" give the same object
for 175 of 194 countries. Only official language is kept.

**5. Three relations are close to constant or mostly multi-valued.** Driving side has two objects, with 73%
of countries on one. Membership has one object for 98%. Borders and plug type are multi-valued for most
countries. They are fit for admission prompts, not for evaluation.

**6. Country names are mostly one token.** 147 of 197 are a single token; 50 are two to seven. At the subject
position, decoding a single-token country is close to reading the token. The informative cases are the 50
multi-token names (fewer after exclusions), aliases, and the final position. This is the opposite of the
people domain, where 287 of 291 names are multi-token.

## Split check, both domains

A seeded split was built from annotations and checked mechanically (`check_splits.py`).

| | Countries | People |
|---|---:|---:|
| Entities with every relation | 150 (120 after worst case) | 180 |
| Entities used: construction / admission-only / evaluation | 20 / 20 / 20 | 40 / 40 / 40 |
| Core relations: construction / new | 4 / 5 | 3 / 3 |
| Unseen pairs of familiar entity and relation | 20 | 40 |
| New entity, familiar relation | 80 | 120 |
| Familiar entity, new relation | 100 | 120 |
| New entity, new relation | 100 | 120 |

- **No admission pair is an evaluated pair**, and no build pair is an evaluated pair. This is asserted in the
  script.
- **The admission-only relations make the split possible.** New entities get their references from prompts
  about the admission-only relations (for people: citizenship, birthplace, deathplace, burial place). That
  leaves all core relations for the construction and new groups. Without them, six people relations would
  split two, two and two.
- **Unseen pairs are thin for people.** Holding out one of three construction relations per person leaves two
  build relations per person and 26 people per relation.
- **Answer collisions inside one entity** are rare in the core sets: occupation and field coincide for 5 of
  180 people. Among admission relations, birthplace and deathplace coincide for 18 of 180. No collision
  crosses from an admission relation to a core relation, so an admission prompt does not carry a core answer.
- **The relation is still the unit.** Five new country relations and three new people relations are five and
  three units, reported per domain.

## Draft templates

Six frames, three for building and three held out. A held-out template changes **both** the frame and the
relation words. Crossed cells (build frame with held-out words, and the reverse) are kept as a diagnostic.

| Frame | Split | Subject | Text |
|---|---|---|---|
| B1 | build | late | `The {R} of {S} is` |
| B2 | build | early | `Regarding {S}: the {R} is` |
| B3 | build | late | `Question: what is the {R} of {S}? Answer:` |
| H1 | held out | early | `{S}'s {R} is` |
| H2 | held out | late | `As for the {R}, that of {S} is` |
| H3 | held out | early | `I looked up {S} and found that the {R} is` |

| Relation | Build words | Held-out words |
|---|---|---|
| capital | capital city | governing seat |
| currency | national currency | legal tender |
| official language | official language | state tongue |
| continent | home continent | world region |
| form of government | political system | regime type |
| time zone | time zone | clock offset |
| highest point | highest point | tallest peak |
| calling code | calling code | phone prefix |
| internet domain | internet domain | web suffix |
| occupation | main occupation | chief profession |
| field | working field | specialist area |
| educated at | alma mater | school attended |
| award | major award | honour received |
| notable work | notable work | famous creation |
| language | spoken language | everyday tongue |

Tokenizer checks, all passing:

- **Length.** Every relation phrase is exactly two tokens, so within a frame every relation gives the same
  prompt length. Length alone identifies the relation at chance (0.11 for countries, 0.17 for people).
- **Position.** The distance from the subject to the final position is the same for every relation within a
  frame (1, 3, 5 or 7 tokens). Both splits contain subject-early and subject-late frames.
- **Final token.** The same for every relation within a frame (` is` or `:`), so the final token carries no
  relation information.
- **Words.** No relation's build and held-out phrases share a content word, and no two relations share one.

## Limits

- **Whether the model reads the held-out wording as the same relation is unknown.** Phrases such as "clock
  offset" and "everyday tongue" were chosen for length and word separation. A failure on held-out templates
  could be the wording and not the factorisation. Only a model run can tell, and none is authorised.
- **All templates are noun-phrase frames.** There are no verb forms ("was educated at"). That buys exact length
  matching and costs naturalness.
- **Not drafted:** templates for the admission-only relations, the relation-free carrier prompts, the two-hop
  prompts and the fictional-entity set.
- **Multi-valued relations** (occupation, award, notable work, borders) are fine for address decoding. The
  prompts ask for "the" value, which is loose wording for them.
- **One snapshot and one seed.** Counts would move a little under another choice.
- **The worst-case exclusion is a bound.** The real list has to be applied mechanically when the bank is built.

## Recommendation

1. Use the nine core country relations and the four admission-only ones.
2. Report entity decoding separately for shared-object and one-object-per-country relations, and drop the
   blanket requirement that every relation has shared objects.
3. Treat continent as dependent on government form, language and currency.
4. Use the place relations as the people domain's admission-only set.
5. Before any capture, decide whether held-out wording should be this far from the build wording, or closer
   and less separated lexically.

## Owner decisions and revision (2026-11-21, later)

- **Single-object relations** stay, in a separate stratum. They cannot alone support the factorisation claim.
- **Continent** is a dependent-relation diagnostic, outside the primary analysis.
- **Held-out wording** is natural first. The separated phrases above are now a secondary stress test.

**Consequence for countries.** Only four shared-object core relations were left (currency, official language,
form of government, time zone). I propose moving lowest point and plug type into the primary set, giving six,
with borders, driving side and anthem as admission-only. 149 countries have all thirteen. The seeded split
then gives three construction and three new primary relations: 20 unseen pairs, 60 cells for each of the
other three kinds, and 80 cells in the single-object stratum. No admission pair is evaluated and no answer
collision is flagged.

**Revised phrases** (`templates.json`; all two tokens; length, position and final-token checks still pass):

| Relation | Build | Natural held-out (primary) | Shared word | Stress |
|---|---|---|---|---|
| currency | local currency | monetary unit | none | legal tender |
| official language | official language | main language | language | state tongue |
| form of government | political system | government system | system | regime kind |
| time zone | time zone | standard time | time | clock offset |
| lowest point | lowest point | lowest elevation | lowest | deepest spot |
| plug type | plug type | socket type | type | electrical connector |
| capital | capital city | national capital | capital | governing seat |
| calling code | calling code | telephone code | code | phone prefix |
| internet domain | internet domain | web domain | domain | web suffix |
| highest point | highest point | tallest mountain | none | tallest peak |
| continent | home continent | own continent | continent | world region |
| occupation | main occupation | primary profession | none | chief profession |
| field | working field | specialist field | field | specialist area |
| educated at | alma mater | former university | none | school attended |
| award | major award | top prize | none | honour received |
| notable work | notable work | famous work | work | famous creation |
| language | spoken language | native tongue | none | everyday tongue |

- Eleven natural phrases share a head word with the build phrase and six share none. That split is by
  relation, so it is a weak lexical control; the stress phrases give the within-relation contrast.
- "Highest point" and "lowest point" share a word across relations. Nothing else does.
- **"Natural" is my judgement.** Some are still imperfect: "native tongue" is narrower than "language
  spoken", "former university" presumes a university, "own continent" is awkward. None is validated; that
  needs the model (GQ1 in the scoping draft) or your reading.
