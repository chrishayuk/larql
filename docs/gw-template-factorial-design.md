# GW-TEMPLATE-FACTORIAL: design note (r4, design only)

Status: design. No factorial baseline, donor transplant or operator fitting
is authorised. It is a separate programme: GW-BREADCRUMB-2 and its frozen
confirmation are not touched.

## r4 decision record (2026-11-15, owner): intervention layer L16

Recorded before any factorial baseline execution:

- **L16 is the primary subject-state intervention coordinate** for the
  exploratory factorial tests.
- The choice rests solely on the completed GW-SUBJECT-PATH-EXPLORE step C
  sweep (run RUN-20261115-230230-01200, artifacts 2507–2510). No further
  layer selection is made from factorial outcomes.
- It does **not** assume L16 is where the relation is stored or computed.
- **Interpretation of step C, as fixed by the owner:**
  - interventions starting at L24 retain substantial causal influence, and
    interventions starting at L28 do not;
  - this is a **causal intervention-sensitivity boundary**, not a localised
    retrieval layer;
  - a late transplant changes which donor key/value states exist at which
    layers, so the decisive operation may occur earlier than the observed
    failure boundary.
- **Unchanged:** the r3 phrasings, the relation fallback order, the
  deterministic cohort rule and the feasibility thresholds.
- **Authorised now:** engineering and qualification of a template-agnostic
  natural-baseline executable, in new files only:
  - `gwtemplate_baseline.rs`;
  - `scripts/gwtemplate_baseline_plan.py`;
  - `scripts/gwtemplate_baseline_qualify.py`.
- **Not authorised:** factorial baseline inference, donor transplantation and
  operator fitting.

Revisions:

- **r2** added the owner's decisions and the first model-free feasibility
  check (`feasibility-01.json`).
- **r3** (2026-11-15) adds:
  - mid-sentence phrasings with identical subject token IDs;
  - a currency alias and class inventory, without curation;
  - the fixed rule that decides whether currency is usable;
  - separate acceptance criteria for each test;
  - exact-answer and output-state measures.

  Check output: `output/gw-template-factorial/feasibility-02.json`
  (`4dff9a5b…`), script `67f961a8…`.

## Question

Can we causally separate three things in how Gemma 3 4B answers a factual
question: the **entity** (which subject), the **relation** (which question
about it), and the **surface template** (how the question is phrased)?

What would favour a reusable relational computation is compositional
transfer: a compact operator that works on combinations it was not fitted
on. Generalisation alone does not discriminate, because rich associations
can generalise across phrasings too.

Two transfer claims are kept apart:

- **combinatorial:** the operator works on (entity, phrasing) combinations
  it was not fitted on;
- **entity:** the operator works on entities entirely absent from fitting.

The operator test requires both.

## Owner decisions

| Item | Decision |
|---|---|
| Relations | Country → **capital**; country → **currency** (provisional, pending validation) |
| Phrasings | Three natural phrasings per relation |
| Positions | **Semantic coordinates** per prompt: subject span, relation span, readout position. Absolute positions are not required to match. |
| Tests 1–2 | Exploratory first |
| Operator test | Separate fitting and held-out evaluation: combinatorial and entity-disjoint holdouts both |
| Ranks | 4, 8, 16, 32, 64, each with parameter count, execution FLOPs, memory and measured latency |
| Operator layer | **L16 (r4)**, from the GW-SUBJECT-PATH-EXPLORE step C sweep only; never revised from factorial or held-out results |
| Lookup baseline | Gets exactly the fitting data the operator gets |
| Cross-position provenance | Qualified, with an independently verified account of positional encoding, before any factorial intervention |

## Model-free feasibility check (r2)

**Sources:** the pinned GeoNames `countryInfo.txt` (`79f8f59e…`) and the
Gemma 3 4B tokenizer (`4667f208…`). Countries with a population: 248; with
both a capital and a currency: 246.

### Capital: suitable

- 224 distinct first answer tokens.
- 211 of 246 countries have a capital whose first token no other country
  shares.
- The shared first tokens are few and predictable: " Port" (6), " San" (4),
  " Saint" (3), " St" (3), " N" (3) and five pairs.
- Donor assignment can require different first tokens at little cost.
- 103 capitals are a single token.

### Currency: usable only with curation

- **GeoNames names carry no country adjective.** The largest first-token
  classes are "Dollar" (54 countries), "Euro" (36), "Franc" (25),
  "Pound" (13), "Peso" (8) and "Dinar" (9).
- There are 81 distinct currency names but only 75 distinct first tokens.
- Only 53 countries have a first token no other country shares.
- **The model's first answer token** after "…is the" may be an adjective
  ("US", "Canadian", "Swiss") or a lowercase noun (" euro"). The GeoNames
  name is neither.

Currency therefore needs:

1. a curated accepted-token set per country (the noun, its lowercase and
   capitalised forms, and the national adjective);
2. donor assignment across currency classes, so that the donor's and the
   target's accepted sets are disjoint. The Euro, Dollar and Franc classes
   limit which pairs are measurable;
3. a natural-baseline check that the model answers it at all. That check is
   model-dependent and waits for the machine.

**r3 inventory (no curation):**

- 155 currency codes, but only 81 GeoNames names.
- 62 names belong to a single country, and 79 countries are in classes of
  three or fewer.
- **Measurement caveat:** many currency first tokens are generic fragments
  (" ba", " af", " Ari", " bal", " bir"). 35 pairs of names share a first
  token (for example Kina, Kip, Krone and Kwanza; Dinar, Dong and Dram).
  First-token identification of a currency answer is therefore weak.
  Disjoint-class donor assignment must use the full first-token set of each
  class.

**Fixed currency feasibility rule (CUR-F, set before any baseline).**
Currency is used only if the natural baseline gives all of the following:

1. at least **60 countries eligible in all three phrasings**. Eligible
   means the greedy first answer token is in the country's class first-token
   set, with a gap of at least 1 nat over the best candidate token outside
   that set;
2. those countries span at least **15 currency classes** whose first-token
   sets are pairwise disjoint;
3. every eligible country has at least **2 eligible donors** from such a
   disjoint class.

If any of these fails, currency is dropped and the second relation is the
first relation on an owner-fixed fallback list (named before the baseline)
that passes the same rule. No substantial alias curation is done before
CUR-F is evaluated.

### r3 lock: fallback order and the deterministic cohort rule

**Second relation, fixed order. It is not changed after any baseline
result.**

1. Currency name, as specified above.
2. ISO 4217 currency code.
3. ISO 3166-1 alpha-3 country code.
4. **STOP:** if none passes, report infeasibility. The experiment is not
   redesigned.

Currency name and currency code are **two readouts of closely related
facts**, not independent semantic relations, and are reported as such. The
alpha-3 code is a different, high-cardinality relation.

**The cohort rule** (`scripts/gwtemplate_cohort.py`, 8 tests) applies
identically to each relation in that order:

1. Keep the classes with at least one eligible country. Eligible means
   eligible in all three phrasings, with the gap of at least 1 nat.
2. Two classes conflict when their accepted first-token sets intersect.
3. Choose an exact **maximum-cardinality** set of non-conflicting classes.
   Tie-break: more eligible countries covered, then the lexicographically
   smallest sorted class names.
4. Ledger every eligible country in an unchosen class.
5. Donor rule: each country needs at least 2 eligible donors in other chosen
   classes. Remove and ledger countries until this is stable, and ledger any
   class left empty.
6. **Feasible only if at least 60 countries and at least 15 classes hold
   together on that final cohort.**

There is no manual step. The first feasible relation in the order is used;
otherwise STOP.

**Fallback validation (model-free, `feasibility-03.json` `8bf28e33…`).**
All fallback phrasings locate their coordinates, with a one-token relation
word (" code") and identical subject token IDs across P1–P3, in 246 of 246
countries:

| | Currency code | Alpha-3 |
|---|---|---|
| P1 | "The ISO currency code of {X} is" | "The ISO alpha-3 code of {X} is" |
| P2 | "For {X}, the ISO currency code is" | "For {X}, the ISO alpha-3 code is" |
| P3 | "In {X}, the ISO currency code used is" | "In {X}, the ISO alpha-3 country code is" |

**Upper bound of the rule, as if every country were eligible.** The
baseline can only lower it:

| Relation | Classes | Conflict edges | Cohort countries | Cohort classes | Codes that are one token |
|---|---|---|---|---|---|
| Currency name | 81 | 35 | 230 | 64 | — |
| ISO 4217 code | 155 | 118 | 192 | 114 | 51 of 155 |
| Alpha-3 code | 248 | 211 | 176 | 176 | 92 of 248 |

All three are feasible in principle. The binding constraint is how many
countries the model answers correctly in all three phrasings.

Most codes are not single tokens, so their first token is often a fragment.
The conflict rule handles that by exclusion, and the ledger records each
exclusion.

**Recommendation:** keep currency provisional. Check its baseline answer
rate and the size of its disjoint-donor pool before committing. If it fails,
fall back to a relation with a cleaner answer space, decided before any
factorial inference.

### Phrasings and coordinates

Every candidate phrasing locates the subject span, a one-token relation
word and the readout position in all 246 countries:

**r3 phrasings.** The sentence-initial phrasing is replaced. Sentence-initial
transfer is deferred to a later robustness test.

| | Capital | Currency |
|---|---|---|
| P1 | "The capital of {X} is" | "The currency of {X} is the" |
| P2 | "For {X}, the capital is" | "For {X}, the currency is the" |
| P3 | "In {X}, the capital city is" | "In {X}, the currency used is the" |

For **both relations, all 246 countries have identical subject token IDs
across P1, P2 and P3**. The subject's absolute position differs between
phrasings. The relation word is one token everywhere.

The P2 issue below is r2's finding, kept for the record and resolved in r3.

**Sentence-initial subjects tokenise differently.** In P2 the country name
has no leading space, so its token IDs differ from P1 and P3 in 246 of 246
countries. Under semantic coordinates this is allowed, and it makes test 1
stronger (the same entity under different surface tokens). But it confounds
"different template" with "different subject tokens".

**Owner decision:** keep P2 as is, or replace it with a phrasing where the
subject is mid-sentence (for example "Tell me the capital of {X}:" or "What
is the capital of {X}? It is").

(r2 only, superseded by r3.) The r2 currency P3 expressed the relation by
" pay". The r3 currency P3, "In {X}, the currency used is the", uses
"currency".

## Tests

1. **Phrasing invariance (entity transfer).** Subject-span states of entity
   X from phrasing Pi go into entity Y's prompt in Pj, same relation, mapped
   by semantic coordinates.
   - Compare i ≠ j against i = j.
   - **Strong result:** X's answer follows equally in both.
2. **Relation switching (relation transfer).** The subject is fixed. The
   relation-span states come from the other relation's prompt for the same
   subject.
   - **Strong result:** the answer switches relation, not entity.
   - **Controls:**
     - a same-relation transplant (identity in meaning);
     - a different subject with the same relation (entity leakage).
3. **Operator generalisation (main test).** For each relation, fit F_r at
   ranks 4, 8, 16, 32 and 64 on the fitting split. Then inject F_r(h_X) at
   Y's readout position.
   - **Evaluation sets:**
     - a combinatorial holdout (entities seen in fitting, but never in
       that phrasing);
     - an entity-disjoint holdout.
   - **Comparators:**
     - a relation-mean state;
     - a per-phrasing operator tested on other phrasings;
     - a lookup table built from the same fitting data.

## Acceptance criteria, separate per test

Each test has its own criterion. **No test's success is read as another's.**

- **Test 1 (entity transfer across phrasings)** shows that subject
  representations are compatible across templates. It does **not** show a
  reusable relation operator.
- **Test 2 (relation switching)** shows that the relation span selects the
  question for a fixed entity.
- **Test 3a (combinatorial holdout)** shows that the operator works on
  unseen (entity, phrasing) combinations of entities seen in fitting.
- **Test 3b (entity-disjoint holdout)** is **the decisive test**: the
  operator works on entities absent from fitting.

For test 3, a directional logit improvement alone is not evidence. An
operator that retrieves **the particular** answer for an unseen entity is
the claim. One that only raises "some plausible capital" is not.

## Measures

Per target:

- **exact answer correctness:** the greedy answer is the intended entity's
  accepted answer;
- **causal output-state agreement:** the injected run's answer-position
  logit distribution compared with the natural run of the intended entity,
  by KL divergence and top-k overlap;
- redirection to the intended answer, and target retention;
- donor gain and target loss (nats), and closed share.

Paired comparisons, distributions and per-country breakdowns are reported
throughout.

**Cost**, reported beside every effect:

- rank, parameters, FLOPs per call, memory and measured latency;
- the same for the FFN and attention work of the layers stood in for;
- the effect recovered per unit cost.

## Integrity

The same pattern as GW-BREADCRUMB-2:

- natural baseline, then eligibility, then selection;
- a pre-treatment seal (the existing seal executable is generic over token
  runs);
- a runner under a live run log;
- admission against the seal;
- a declared spot check.

**Cross-position transplant** is new: a generic runner executes (target
position, layer range, source run, source position). The carrier moves
unchanged. The key/value rows are recomputed at the target position under
its own rotary position encoding, so they are **not** the donor's cached
rows.

That rule must be qualified before use, against an independent
implementation of the position encoding, for example by checking recomputed
rows against a reference projection of the transplanted residual at the
target position.

## Staging (each needs a go-ahead)

1. Model-free: phrasings, coordinates, inventories, accepted-token
   curation, power simulation. **In progress (r2).**
2. Natural baselines for every (country, relation, phrasing) cell, with a
   template-agnostic baseline executable. Eligibility. The currency go or
   no-go.
3. The generic cross-position runner, including its provenance rule:
   build, then qualify.
4. Tests 1 and 2, exploratory, on a development split.
5. Fit at the r4 layer (L16), then evaluate test 3 on the held-out sets.
   Freeze before any held-out evaluation.

Stage 2 is in engineering (r4): the executable is built and qualification is
in progress. Execution of stage 2 needs a separate go-ahead.

## Open owner decisions

- **Resolved in r3:** P2 switched to a mid-sentence phrasing.
- **Resolved in r3:** currency stays provisional, gated by CUR-F, with no
  curation yet.
- **Resolved in r3:** fallback order currency name → ISO 4217 → alpha-3
  → STOP, with the deterministic cohort rule.
- **Open:** fitting, validation and held-out sizes. They come from the
  actual eligible counts, keeping entities disjoint and donors diverse.
