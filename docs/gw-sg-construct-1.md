# GW-SG-CONSTRUCT-1 — can the L24 relation-control state be obtained without a donor run?

**Status:** CLOSED 2026-11-14 as infeasible at its confirmation-population
gate. No construction candidate was run and no candidate outcome exists. The
frozen cohort did not meet the coverage criterion fixed before its
natural-only census, and a precision analysis showed the design underpowered
at 15 subjects per split. The cohort, census, precision table and verdict are
preserved as recorded; nothing was re-scored. This document is kept as the
design that was attempted. Successor: [gw-sg-construct-2.md](gw-sg-construct-2.md).
**Drafted:** 2026-11-14.
**Predecessor:** [GW-SG-BRIDGE-1B](gw-sg-bridge-1b-results.md), closed with
all three gates passing.
**Scope:** Gemma 3 4B; relations capital and language; canonical and question
templates. The SG arc did not replicate on Gemma 3 12B.
**Claim boundary:** whether a relation-control state can be constructed, and
at what retained cost. Not a graph-walk executor, not LQL syntax, not a
VINDEX3 schema.

## What 1B established and what it did not

1B copied the carrier entering L24 from a complete natural run of a donor
prompt. On its surface, over eligible rows (validation, test):

| Donor | Outcome | Rate |
|---|---|---|
| same subject, other relation | other relation's answer | 98%, 100% |
| other subject, same relation | original answer kept | 86%, 83% |
| other subject, same relation | donor subject's answer | 8%, 4% |
| other subject, other relation | other relation's answer for the original subject | 75%, 78% |

Every one of those carriers cost a full donor execution. 1B says what the
carrier does. It says nothing about where a carrier can come from.

## Two questions, kept apart

1. **Construction.** Can a state that was not copied from a donor run of the
   wanted prompt control the relation as the copied one does?
2. **Cost.** Does obtaining that state, with every dependency counted, take
   less computation than the donor run it replaces?

A candidate that passes the first and not the second is a finding about the
mechanism, not an inference method. The two are gated separately and neither
verdict is inferred from the other.

## The step being priced

The unit is one relation switch: the model has processed a prompt about
subject A under relation r1, and the wanted output is r2(A).

| Route | What executes for the switch |
|---|---|
| Natural | the whole r2 prompt for A: every layer at every position |
| 1B oracle | the whole r2 prompt for a donor, then L24 onward at one position of A's r1 run |
| Construction | whatever the candidate needs, then L24 onward at one position of A's r1 run |

A's own r1 run is charged to all three routes equally; it is the state the
step starts from. The construction routes differ only in the middle column,
and that is what the cost accounting measures.

## Arms

Reference arms, run on the new population:

| ID | Arm | Role |
|---|---|---|
| N | natural r1 prompt | eligibility |
| T | natural r2 prompt for A | the answer the switch should reach, and its cost |
| I | identity replay | exactness gate, as in 1B |
| O-R | 1B arm R: same-subject donor carrier | full-donor oracle |
| O-X | 1B arm X: other-subject, other-relation donor carrier | single-foreign-donor oracle |
| P | permuted carrier | control validity, as in 1B |

Cached-state candidates, built only from construction-set carriers:

| ID | Candidate | Per-switch dependency |
|---|---|---|
| C-mean | mean carrier over construction subjects for (r2, template) | one table lookup |
| C-pool | mean carrier over construction subjects for r2, templates pooled | one table lookup |
| C-delta | A's own r1 carrier plus the construction-set mean difference (r2 − r1) for the template | one table lookup; uses A's own carrier, which the step already has |

Operator-derived candidates, **form OPEN**:

| ID | Candidate | Per-switch dependency |
|---|---|---|
| OP-site | resume A's final position from the residual entering the template's relation-compilation block, with that block's relation-reading head given a cached r2 head value, and run on through L23 | the layers from that block to L23 at one position, plus a head-value table |

The site is where SG located the compilation of the relation state, and it
depends on the template:

- For the statement form, SG's arc puts capital, currency and language in the
  early family: block 6 head H6 reads the relation tokens, the block-6 FFN
  writes the state conjunctively with the partial carried state, and the state
  is near its ceiling by L8. Resuming at block 6 leaves 18 layers at one
  position.
- For the question form, SG-REP-1C and 1D found the state becoming effective
  late, between L16 and L20, at block 19. Resuming there leaves 5 layers.

So the two templates of this surface may have different sites and very
different costs. Block 14, the late family's site, is not expected to matter
for these two relations.

SG also found the compiling FFNs depend on the carried state itself, not only
on the head's write. An operator arm can therefore fail even with the right
head value, and that failure is informative.

**OPEN 1.** Whether the seam can express the operator arm. Head interventions
exist on the mixed head value, and resuming one position from a mid-stack
residual with every other position's KV natural is the GW carrier entry,
which exists for layer ranges. Combining them needs a qualification rung like
SG-EDIT-1's I5 before the arm is registered. If it cannot be expressed, the
operator half is deferred and stated as deferred; it is not approximated.

**OPEN 2.** Whether SG's sites hold on these templates and this executor. SG
measured them in MLX on its own templates and countries. A natural-only
observational pass with the existing per-head readers, on construction
subjects only, would locate the sites before the arm is fixed.

## Populations

Three disjoint sets of subjects. No subject crosses.

| Set | Subjects | Use |
|---|---|---|
| Construction | GW-V2 train split (44 subjects), part A | carriers and head values the candidates are built from |
| Selection | GW-V2 train split, part B, held back by a frozen rule | choosing among candidates and their settings |
| Confirmation | subjects outside GW-V2 entirely | the only rows that gate |

Why not 1B's rows: its 30 validation and test subjects have been adjudicated.
Using them to choose between cached and operator candidates, or to confirm
one, would spend evidence already spent. They appear here only as the
published oracle benchmark.

The GW-V2 train split was not executed in 1B. It had outcomes read under
other interventions by GW-V2, GW-STATE-1 and GW-CAR-1A, which is declared.

**OPEN 3. The confirmation population is not yet known to exist at size.**
Candidates, to be built from the pinned country source by annotation only:

- GW-CAR-1B's 67 fresh subjects (independent UN members outside GW-0 and
  GW-V2 with one capital). They were registered for capital only. How many
  also have a single-valued language under GW-V2's rule is unknown until
  built, and may be few, since GW-V2 already took the countries single-valued
  on capital, currency and language.
- GW-0's 53 subjects, excluded from GW-V2 for prior exposure in the early GW
  rungs, never used in 1B.

The population was built, frozen and put through a natural-only census:
[gw-sg-construct-1-population.md](gw-sg-construct-1-population.md),
[gw-sg-construct-1-census.md](gw-sg-construct-1-census.md). 32 subjects are
eligible after excluding the SG discovery and replication countries. The
fixed cohort did not qualify: its test split falls below the row floor on
three of 1B's five contrasts. This design is therefore blocked at its
population until that is resolved by an explicit decision.

A confirmation set needs at least 15 subjects per split after the census, as
in 1B. If the annotation build and census cannot supply that, the design
stops there and says so. The single-valued language rule is not loosened to
make it fit.

## Natural-only census first

Before any arm, floor or margin is fixed for confirmation:

1. Build the candidate confirmation rows from annotations.
2. Run them unmodified, both r1 and r2 prompts.
3. Score with 1B's rule unchanged: first emitted token against the short
   answer; collisions from short answers; the same scoring sets.
4. Keep the relation × template cells that clear a threshold fixed now:
   natural accuracy of at least 27 of 30, 1B's weakest kept cell, scaled to
   the cell size.

1B's census showed that first-token scoring excludes currency and the
alternate template on this model. The same can happen to new subjects. The
census decides the population; the scoring rule does not move.

## Gates

Scored on confirmation rows only, over eligible rows, with 1B's machinery:
paired contrasts on shared rows, subject-clustered bootstrap repeated over
donor subjects, simultaneous one-sided bounds, both splits must pass, and the
same verdict order.

**Construction gate, per candidate.** All three must hold:

| Contrast | Meaning | Bar |
|---|---|---|
| `rel`(candidate) − `rel`(P) | it controls the relation at all | bound > δ = 0.20, as in 1B |
| `rel`(candidate) − `rel`(O-X) | it is not worse than one foreign donor run | bound > −m |
| `rel`(candidate) − `leak`(candidate) | the answer is the subject's own | bound > 0 |

`leak` is the candidate emitting the r2 answer of any construction subject
whose carrier it was built from. This is the cached-state form of 1B's
donor-subject leak.

Reported beside every gate, never folded into one number:

- `rel`(candidate) against `rel`(O-R), the full-donor ceiling;
- the distance to natural: `rel`(candidate) against arm T's accuracy;
- 1B's published 98–100%, 75–78% and 4–8% as fixed reference lines;
- by-relation estimates for both directions.

**OPEN 4.** The non-inferiority margin `m` against O-X is not set, and the
gate's form is in question. The precision analysis
([gw-sg-construct-1-precision.md](gw-sg-construct-1-precision.md)) shows that
at 15 subjects per split a candidate exactly as good as the oracle would pass
a 0.10 margin about one time in six unless its outcomes are tightly coupled
to the oracle's row by row.

**Cost gate, per candidate that passes construction.** Dependency-closed
execution is counted in layer-positions (one layer evaluated at one token
position), plus table bytes:

| Quantity | Counted as |
|---|---|
| Per-switch compute | layer-positions executed to produce the state, then L24 onward at one position |
| Natural reference | layer-positions of arm T |
| Amortised construction | layer-positions spent building the tables, reported separately with the number of switches needed to repay it |
| Storage | bytes of every table the candidate reads |

A candidate passes the cost gate when its per-switch compute is below arm
T's. No wall-clock claim is made at this rung; layer-positions are a count,
not a timing. Every retained natural dependency is listed per arm, as in 1B.

**Selection.** At most one cached and one operator-derived candidate go to
confirmation, chosen on the selection set by a rule fixed at freeze. The
confirmation family is those two candidates and no others.

## Registered readings

| Construction | Cost | Reading |
|---|---|---|
| pass | pass | A relation switch can be executed from a constructed state for less than the natural prompt, on this surface. The successor may remove a further natural dependency. |
| pass | fail | The state can be constructed, but not more cheaply than running the prompt. A mechanism finding, not an inference method. |
| fail | — | The candidate does not reproduce the copied carrier's control. For a cached candidate this points at subject-dependent content that averaging removes. |

A cached candidate passing says a per-relation state suffices. It does not
say the SG operators are how the model builds it. An operator candidate
passing says those operators suffice from the stated residual; it does not
say earlier layers are unnecessary beyond what was replaced.

## Evidence chain

Reused from 1B without change of form: registered draft pinned by hash,
natural-only census, seal binding document, input, parameters, scripts,
scoring sets, container identity, executable and census, replay locked to the
sealed binary with identity replay first, adjudication only through the
admission script. Three items from 1B's last audit are taken up here, since
this protocol's scripts are new and not yet bound: a donor-carrier check at
admission, strict type equality in seal verification, and a pinned document
path. Weight segments should be hash-bound if the container exposes segment
hashes cheaply.

## Not in scope

Execution of any arm before a protocol is frozen; new LQL syntax; VINDEX3
causal-edge records; currency; the alternate template; 12B; wall-clock or
throughput claims; multi-hop chains.

## Open before a protocol is written

1. Seam qualification for the operator arms.
2. Language's compilation sites.
3. Whether a confirmation population of sufficient size exists.
4. The non-inferiority margin against the single-foreign-donor oracle.
5. The frozen rule splitting GW-V2 train into construction and selection.
