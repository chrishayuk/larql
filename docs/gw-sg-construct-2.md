# GW-SG-CONSTRUCT-2 — construction on a population large enough to test it

**Status:** DRAFT design, 2026-11-14. Not frozen. No ontology chosen, no
source pinned, no model run. Items marked **OPEN** are decisions to make
before anything is built.
**Predecessors:** [GW-SG-BRIDGE-1B](gw-sg-bridge-1b-results.md) (closed, all
gates pass); GW-SG-CONSTRUCT-1 (closed as infeasible at its population gate:
[census](gw-sg-construct-1-census.md), [precision](gw-sg-construct-1-precision.md));
[GW-SG-OPSITE-1](gw-sg-opsite-1-results.md) (SG's candidate sites not
qualified).
**Scope:** Gemma 3 4B until shown otherwise.
**Claim boundary:** a design. It asserts nothing about the model.

## What the predecessors leave

- **Established.** On countries, capital and language, two templates:
  replacing the carrier entering L24 changes the relation answered, the
  target's context keeps the entity, and the two compose (1B).
- **Not reached.** Whether that carrier can be constructed without a donor
  run. CONSTRUCT-1 never ran a candidate.
- **Why it was not reached.** Three separate limits, each of which this
  design has to remove:
  1. *Population.* After excluding GW-V2 and the SG discovery and replication
     countries, 32 single-valued capital/language subjects remain worldwide,
     all with prior exposure.
  2. *Scoring.* First-token matching loses rows to formatting and naming:
     15 of 120 in the CONSTRUCT-1 census, none of them a wrong fact, and each
     lost row removes the rows that use it as a donor.
  3. *Precision.* At 15 subjects per split a candidate equal to the copied
     oracle passes a 0.10 non-inferiority margin about one time in six.
- **Operator sites unknown.** SG's addresses did not hold up observationally
  on this executor, and the observational measure that could have replaced
  them was confounded by prompt length.

## The order of work

The mechanism was found on countries. A larger population means a different
entity class, different relations, or both, and nothing shown so far
transfers to them automatically. So the design is a ladder, and each rung
gates the next:

| Rung | Question | Model runs |
|---|---|---|
| 0 | Ontology, source and scoring rule, chosen and pinned | none |
| 1 | Annotation-only inventory: are there enough single-valued triples? | none |
| 2 | Natural-only census and scoring validation | unmodified prompts |
| 3 | Bridge replication: does 1B's transfer hold on this population? | interventions, sealed |
| 4 | Construction: cached state, and an operator arm if its site is causally located | interventions, sealed |

Rung 4 is not designed until rung 3 has a result. If the bridge does not
replicate on the new population, there is no carrier to construct there, and
that is the finding.

## Rung 0 — ontology, fixed before any model run

Requirements for a candidate domain:

- an independently maintained source that can be pinned by commit and hash;
- entities with at least two single-valued relations each, so relation
  donors exist within an entity;
- answers that are short and distinct, so that few pairs collide;
- hundreds of entities after the single-valued rule, not tens;
- entities the 4B model plausibly knows, judged from the source's own
  prominence fields and not from model output.

Candidate domains, none examined yet:

| Domain | Entities | Relations | Concern |
|---|---|---|---|
| Sub-national geography (states, provinces, prefectures) | hundreds | capital, containing country, largest city | "containing country" has few distinct answers, so collisions are heavy |
| Cities | thousands | country, continent, time zone | low answer diversity; many cities the model does not know |
| Chemical elements | 118 | symbol, period, group, discoverer | symbol is a spelling task, not a fact lookup; numeric answers |
| Biological taxa | thousands | family, order, class | knowledge thin below well-known species |
| Notable people | many thousands | birth country, occupation, birth year | multi-valued occupations; prior probability dominates |

**OPEN 1.** Which domain. The choice is made from the source and these
requirements, written down with its reasons, before any prompt is run.

**OPEN 2.** Whether countries stay in as a bridge between the old result and
the new population. They cannot serve as confirmation, but a rung-3
replication that includes them would show whether a failure is the domain or
the method.

## Rung 0 — scoring, reconsidered before any model run

First-token matching is strict and cheap and it cost CONSTRUCT-1 its test
split. Three alternatives, each with a cost:

| Rule | Removes | Risk |
|---|---|---|
| First token (as now) | nothing | formatting and naming misses, as observed |
| Answer anywhere in the first N tokens | restatement ("The capital of X is Y") | no longer a first-token mechanism: the answer is produced several positions after the intervened one, by a different computation |
| Alias set per answer | naming ("Mandarin Chinese", "Brasilia") | aliases must come from the source or a second pinned source, never from model output |
| Constrained prompt format (few-shot or "Answer in one word") | description and restatement | changes the prompt, and so possibly the mechanism; 1B's result was not measured on such prompts |

Any change is a change to what is being measured, not only to how. The
intervention acts on the final prompt position; a rule that credits an answer
emitted five tokens later is crediting a different computation. So:

- the rule is chosen at rung 0 and frozen;
- rung 2 validates it on natural runs: agreement with a hand-checked sample,
  and the natural accuracy it yields;
- rung 3 then re-establishes the bridge under that rule. 1B's numbers do not
  carry over to a new rule.

**OPEN 3.** Which rule. An alias set drawn from the pinned source is the
smallest departure from 1B. A constrained format is the largest and needs its
own rung-3 result.

## Sample size

A simulation under the assumptions frozen from 1B (oracle rate 0.76, four
rows per subject, 80% eligible, intra-subject correlation 0 and 0.3), with
candidate and oracle outcomes independent given the subject, which is the
hard case. Probability that a gate passes on both splits, by subjects per
split:

| Gate | Truth | 15 | 30 | 60 | 100 | 150 | 200 | 300 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Non-inferiority, margin 0.10 | candidate equals the oracle | 0.14–0.19 | 0.26–0.41 | 0.60–0.74 | 0.84–0.93 | 0.95–0.99 | 0.99–1.00 | 1.00 |
| Non-inferiority, margin 0.10 | candidate 0.05 worse | 0.04 | 0.04–0.07 | 0.08–0.18 | 0.18–0.29 | 0.29–0.43 | 0.45–0.63 | 0.63–0.80 |
| Non-inferiority, margin 0.10 | candidate 0.10 worse | ≤ 0.01 | ≤ 0.01 | ≤ 0.01 | ≤ 0.01 | ≤ 0.01 | ≤ 0.01 | ≤ 0.01 |
| Non-inferiority, margin 0.05 | candidate equals the oracle | 0.03–0.06 | 0.07 | 0.13–0.17 | 0.22–0.31 | 0.32–0.52 | 0.44–0.65 | 0.68–0.84 |
| Non-inferiority, margin 0.15 | candidate equals the oracle | 0.32–0.50 | 0.65–0.81 | 0.93–0.97 | 0.99–1.00 | 1.00 | 1.00 | 1.00 |
| Absolute bar 0.50 | candidate rate 0.76 | 0.82–0.97 | 0.99–1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Absolute bar 0.50 | candidate rate 0.60 | 0.10–0.21 | 0.21–0.45 | 0.51–0.76 | 0.77–0.96 | 0.92–0.99 | 0.96–1.00 | 1.00 |
| Absolute bar 0.60 | candidate rate 0.76 | 0.47–0.68 | 0.76–0.94 | 0.96–1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Each range spans the two correlations. Full table:
`bench/gw-sg-construct-2/samplesize.json`, from
`scripts/gwsgconstruct2_samplesize.py`.

What it says:

- A 0.10 non-inferiority gate against the copied oracle reaches 90% power for
  a truly equal candidate at 100 to 150 subjects per split. At that size a
  candidate 0.10 worse passes at most 1% of the time, so the gate is honest
  at its boundary; a candidate 0.05 worse still passes 18% to 43% of the
  time, so the gate cannot tell "equal" from "slightly worse".
- A 0.05 margin is out of reach: under 85% power even at 300 per split.
- An absolute bar is far cheaper. A candidate at the oracle's rate clears a
  0.50 bar with 15 to 30 subjects per split and a 0.60 bar with 30 to 60.
- These numbers are optimistic in the ways the CONSTRUCT-1 precision note
  lists: one unadjusted contrast, one bootstrap, independent eligibility.

**Planning figure.** For the oracle comparison to gate at a 0.10 margin:
150 subjects per split, 300 for confirmation. Construction and selection sets
come on top, and so does census attrition. CONSTRUCT-1's census lost 12.5% of
rows directly and about half of its test rows once donor dependence was
counted. An inventory of roughly 600 annotation-eligible entities is the
order of magnitude to look for at rung 1. If only an absolute bar gates, 60
per split would do, but then "as good as a copied carrier" is not something
the experiment can claim.

**OPEN 4.** Which of those two the experiment is for. It decides the
population size by a factor of about five.

## Gates, in outline

Rung 3 reuses 1B's five contrasts and three hypotheses unchanged, on the new
population and rule. Rung 4, sketched and not frozen:

- **Construction, absolute.** `rel`(candidate) − `rel`(permuted) with a bound
  above a fixed bar. This is the gate the sample size supports.
- **Leak.** `rel`(candidate) against the rate of any construction subject's
  answer.
- **Against the oracle.** Reported with its interval. Whether it gates
  depends on the sample size reached; the table above says what that takes.
- **Cost.** Per-switch layer-positions against the natural prompt's, with
  table bytes and amortised construction reported separately. No wall-clock
  claim.

Populations stay disjoint as in CONSTRUCT-1: construction, selection and
confirmation subjects never overlap, and no subject used to locate a
mechanism or a site confirms it.

## The operator arm

Conditional on a separate causal site-localisation on the larql executor,
on construction subjects only, with its own registered design. OPSITE-1
showed that SG's addresses and attention alone are not enough. The resume and
head-substitution machinery passed its synthetic qualification; a deep resume
on the real model still needs an in-run identity gate. Until a site is
causally located, rung 4 has a cached arm only.

## Evidence chain

As in 1B: registered draft pinned by hash, natural-only census, seal, replay
locked to the sealed binary with identity replay first, adjudication through
one admission script. Carried in from 1B's last audit, since these scripts
will be new: a donor-carrier check at admission, strict type equality in seal
verification, a pinned document path. Lessons from this cycle to build in:

- the coverage criterion is written as code and hashed before the census;
- the doc gates only see tracked files, so new documents are checked in a
  scratch repository until they are committed;
- observational measures control prompt length.

## Not in scope

Any model run before rung 0 is frozen; LQL syntax; VINDEX3 causal-edge
records; multi-hop chains; 12B; throughput claims.

## Open before rung 0 can freeze

1. The domain.
2. Whether countries are kept as a bridge population.
3. The scoring rule.
4. Whether the comparison against the oracle gates (about 150 subjects per
   split) or is only reported (about 60).
