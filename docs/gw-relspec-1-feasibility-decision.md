# GW-RELSPEC-1: model-free domain feasibility decision (2026-11-22)

**Decision: no real-world domain is accepted under the frozen rule.** Airports fail narrowly, and only
because of their source relation. Languages and sports teams fail structurally. The design should not go to
r3 on any of these domains as specified. §4 sets out the two remaining options for the owner.

Everything here is model-free: tokenizer and recorded data only. No model was loaded, no prompt was run, no
entity was screened, and no split was assigned.

Records:

- `scripts/gwrelspec_domains.py` → `output/gw-relspec-1/domains-01/domains.json`;
- airports from `scripts/gwrelspec_feasibility.py` → `output/gw-relspec-1/feasibility-02/`, with OurAirports
  sha256 recorded there.

## 1. The go/no-go rule (frozen in the script before it was run)

- **Eligible entities needed:** fit 45, development 15, confirmation 30.
- **Conservative eligibility:** 0.30, the share of entities whose three natural readouts are all correct.
- **Minimum pool:** a token-feasible pool of at least 300, since (45 + 15 + 30) / 0.30 = 300.
- **Every relation must:**
  - use a 2-token phrase, so the window is 4 tokens and slots 2–3 differ pairwise;
  - have recorded ground truth;
  - have an answer base rate (largest first-token class) ≤ 0.15, unless it is the entity-unique target;
  - have subject echo ≤ 0.10.
- **One target** must have entity-unique first tokens for at least 300 entities.

Disclosure: I wrote this rule myself, just before the run. It is stated here so it can be judged
independently of the outcome.

## 2. Results

| | Airports | Languages | Sports teams |
|---|---|---|---|
| Relations | code / host country / city served (opening year: no truth) | ISO 639-1 code / main country / family | abbreviation / home city / league |
| Phrases (2 tokens, slots differ) | all pass | all pass | all pass |
| Entities | 680 (single-token code, no code or country echo) | 184 (every 2-letter ISO code) | 124 (all four leagues) |
| Entity-unique target | code: 680/680 | ISO code: 184/184 | abbreviation: 34/124 (`▁NY` ×7, `▁PH` ×5; 30 shared across leagues) |
| Second relation | country: base rate 0.251 (`▁United` merges US + UK) | main country: unambiguous for only 62 of 184 | home city: echoed in the name for 73% |
| Third relation | city served: echoed in the name for 61%; 263 entities without echo | family: no recorded ground truth | league: 4 classes, base rate 0.258 |
| Other | derivability: prefix 191 / subsequence 227 / neither 262 | 20 codes are common English words; 72 are prefixes of the language name | ground truth authored, unverified |
| **Verdict** | **reject**: country base rate; city echo, or pool 263 < 300 | **reject**: pool 184 < 300; family has no truth | **reject**: pool, echo, base rate, non-unique codes |

**Airports in detail.** The airport-code relation is close to ideal:

- 680 entity-unique single tokens;
- no echo;
- recorded ground truth.

The country failure can probably be fixed by design: a 15% per-country cap, continuation scoring for the
`▁United`/`▁South`/`▁New` groups, and the owner's permutation baseline. But the rule was frozen with the raw
base rate, so it stands as a failure here.

What cannot be fixed is the **source relation**:

- city served is echo-dominated and ambiguous (municipality is often a suburb), and without echo the pool
  falls to 263;
- opening year has no ground truth.

This is exactly the owner's concern: "a domain chosen for the strength of its target relation while ignoring
the weakness of its source relation."

## 3. What this rules out

There is no well-sourced real-world domain where the source relation and both target relations are all
measurable, entity-specific, unechoed and large enough for an untouched powered confirmation. The domains
with unique codes (elements, airports, ISO languages) all lack a third relation that the model reliably
knows and that has recorded ground truth.

## 4. Options for the owner (not decided here)

**Option S: a synthetic relational domain (recommended to investigate next, model-free).**

The design:

- fictional entities whose attributes are stated in the prompt context, e.g. "Zorvath's port code is KLQ.
  Zorvath's home region is Tessa. Zorvath's founding year is 1873.", followed by the query window;
- every answer is chosen from token-controlled sets: single-token codes, distinct first tokens and no echo,
  all by construction;
- there are effectively unlimited entities, with exact ground truth;
- a fresh population can be generated for each sealed confirmation, so it is truly untouched;
- attribute values can be balanced, so the base rates are fixed by design.

What it costs:

- it tests **in-context attribute selection**, not recall of memorised facts;
- a pass supports H1a for context-bound facts only.

It does, however, open the route to Ambition B: entity binding and composition can be manipulated
explicitly, by swapping which entity carries which facts.

The model-free work it needs is the answer-set construction and tokenizer checks.

**Option A′: airports with an unscored source relation.**

The design:

- source = opening year, used only as the *question* whose window state is h(Y,s);
- eligibility requires the code and country readouts only;
- potency matching uses the source top-1 displacement, and coherence excludes the year/digit class. Neither
  needs the year to be correct.

What it costs:

- it deviates from the owner's requirement that "all three relations need to be naturally measurable";
- r(Y)-based outcomes become uninterpretable;
- the source state may not be a real "s" state if the model does not know the year.

The pool is 680, stratified by derivability, so it passes the size rule; the country fixes above would still
be needed. I would not take this option without the owner explicitly accepting that deviation.

**Not recommended:**

- languages: too few entities, and family has no truth;
- sports teams: fail on every criterion;
- relaxing the frozen rule after seeing these results.
