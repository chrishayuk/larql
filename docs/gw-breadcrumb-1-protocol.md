# GW-BREADCRUMB-1 — protocol

**Status:** design frozen 2026-11-14, after three independent review rounds
and the owner's decisions. This file is not edited after the design freeze.
Nothing has been run on the model and no runner exists yet. Two further
fixings follow, each recorded in the registry: a **stage-B freeze** (runner
executable, protocol builders, candidate set, generic-path vocabulary)
before any baseline run, and a **seal** (cohort, donors, carrier hashes)
after stage B and before any transplant. Results, when they exist, are in a
separate document.
**Kind:** causal. Carrier replacement at one address per run. No head
intervention, no attention blocking.
**Scope:** Gemma 3 4B on the larql VINDEX3 executor, CPU production backend;
sub-national regions; the prompt `The country of {region} is` followed by
` located in`.
**Design background:** [gw-breadcrumb-1.md](gw-breadcrumb-1.md). Surface
from [GW-ANSWER-PREFIX-1](gw-answer-prefix-1-results.md).

## Claim boundary

What a positive result would show: replacing the layer-26 FFN-output carrier
at an intermediate generated position, with every visible token unchanged,
changes which country the model names at a later position, specifically to
the donor's. That is downstream causal influence under intervention.

What it would not show:

- **which part of the replaced state was used**, or that later positions
  read it by attention;
- **that the model naturally relies on that pathway**: a downstream effect
  of changing a state is not evidence the unmodified computation depends on
  it;
- that a generated position has a role a prompt position lacks (see
  "Two addresses that differ in three ways");
- where the country is computed: the layer was chosen from an output-head
  profile, which describes readability and not computation;
- that the position is necessary, that the state can be built cheaply, or
  that any execution is shorter.

## Question

GW-ANSWER-PREFIX-1 showed a region's country is readable at ` in`. It did
not show anything depends on that. A simpler account fits: the country is
available from the subject tokens throughout, and ` in` is one more place it
shows.

This experiment replaces the carrier at ` in` with another region's, keeps
the visible tokens identical, and asks which country the model names several
tokens later. It does the same one position before the prefix, at ` is`.

## Hypotheses, recorded before any run

| Hypothesis | Predicts for a transplant at ` in` |
|---|---|
| Answer-specific breadcrumb | the named country becomes the donor's |
| Late retrieval | the named country stays the target's |
| Query-state only | not tested: there is no relation arm |

GW-SG-BRIDGE-1B, at one position on another surface, found the entity came
from context. None is favoured. A positive result is consistent with the
first and does not establish it: these are accounts of the unmodified
computation, and the experiment measures an effect under intervention.

## Coordinates

For a target region A with a prompt of `n` tokens, and A's baseline
continuation `c[0], c[1], …` (so `c[0]` is ` located` and `c[1]` is ` in`):

| Name | Absolute position | Token there |
|---|---|---|
| P0 | `n − 1` | ` is` |
| P1 | `n` | `c[0]`, ` located` |
| P2 | `n + 1` | `c[1]`, ` in` |
| answer position | `n + 1 + k`, `k ≥ 1` | `c[1 + k]`, the last token before A's country |

The token scored is the model's output **at the answer position**: its
prediction of `c[2 + k]`. It is never the output of the position that was
replaced.

**Address.** The carrier leaving the FFN write of a layer at one position:
`Address(layer, FFN site, [position])`, replaced, as in GW-SG-BRIDGE-1B.
**Layer 26 is primary. Layer 23 is a registered secondary comparison. Layer
20 is descriptive.** The runner refuses an address whose carrier write has a
layer scale, as GW-SG-BRIDGE-1B's does.

**Equivalent coordinates, enforced.** A donor's carrier is captured from the
donor's own unmodified run at the same layer, site and absolute position at
which it is placed in the target. Donor and target must have the same prompt
token count; on a fixed template that means the same subject-token count and
the same P0, P1 and P2 indices. Positions are rotary and prompts are far
shorter than any sliding window. Before each transplant the runner checks:
equal prompt length; ` located` and ` in` at P1 and P2 in both runs; the
same position index for capture and placement; the same plan hash. It
refuses on any mismatch.

The donor's carrier at P2 comes from a run in which ` located in` was
generated; it is placed where the same tokens are forced. The tokens and the
step function are the same.

**The cache.** A transplant run is the target's own run from its first
token, with its own key-value cache. Only one carrier is replaced. No donor
cache entry is imported. The position's keys and values at layers up to and
including the transplant layer stay the target's; at every layer above it
they are computed from the donor's carrier.

## Why layer 26, and what layer 23 is for

GW-ANSWER-PREFIX-1's by-layer profile, descriptively: at ` in` the country
reading is about 0.01 after layer 23, 0.59 after layer 24 and 0.71 after
layer 26. The same step appears at ` is`. GW-SG-BRIDGE-1B found the entity
is taken from context above its layer-23 address.

A carrier placed at layer 23 sits **below** that step. The replaced position
then runs layers 24 and up itself and can read the target's subject tokens
there. If the answer stayed the target's, the simplest account would be that
the replaced position rebuilt it, and the test would say little.

A carrier placed at layer 26 is one in which the donor's country is already
readable. That is the more discriminating test of whether replacing such a
state changes the later answer, so it is primary.

Two cautions, stated before any run:

- **The profile motivated the layer and establishes nothing about where the
  answer is computed.** It applies the final head to intermediate states.
- **The layer was chosen from an observation on other regions.** No outcome
  of this experiment chose it.

Layer 23 is kept as a registered secondary comparison: the same statements,
one address upstream of the step. If layer 26 redirects and layer 23 does
not, that is a depth-dependent result worth reporting. It does not locate a
transition at a particular layer; that needs its own controlled comparison.

A null at layer 26 is weaker evidence than a positive, for two reasons.
Above layer 26 the replaced position still runs seven layers and can still
read the subject tokens. And the position's keys and values at layers 24 to
26 remain the target's, where the target's country is already readable, so
later positions can read the target's country from ` in` itself at those
layers and the donor's only at layers 27 to 33.

The donor carrier's own output-head rank of the donor's country at the
transplant layer is recorded for every transplant, as a description:
"already readable" is an average over other regions, not a fact about each
donor.

## Two addresses that differ in three ways

P0 and P2 are not a matched pair.

1. **Recomputation.** After a transplant at P0, the target's own P1 and P2
   are computed in full. They read the target's subject tokens at every
   layer, and P0's donor-derived keys and values only above the transplant
   layer.
   After a transplant at P2, nothing is recomputed before the answer path.
2. **Distance.** P0 is two positions further from the answer position.
3. **Kind.** P0 is a prompt token; P2 is a generated one.

A larger donor-specific effect at P2 therefore shows a larger effect at the
**later** address. It cannot separate generated-ness from recency or from
the amount of clean recomputation. Separating them needs addresses at equal
downstream distance, or selective blocking of what later positions read.
Neither is in this experiment.

## Population

Source: the GW-SG-CONSTRUCT-2 inventory of 1,156 first-level regions
(`bench/gw-sg-construct-2/population.json`, unchanged).

**Prior exposure.** A region is **fresh** when none of its prompts is in a
census shard that ran. The list is derived by script from the shard
protocols, not counted by hand.

| Stratum | Regions | What has been run on them |
|---|---|---|
| Fresh | 361, in 159 countries | nothing |
| Exposed | 795, in 187 countries | up to four prompts once each, including `The country of {region} is`, with **one** generated token recorded; nothing in this line was chosen from it |
| GW-ANSWER-PATH-1 pool | 432 | fully run; used to design this experiment |

No region is described as unseen unless it is fresh.

**Partition.**

- **Confirmation targets: the 361 fresh regions.** Every registered
  statement is about these.
- **The 795 exposed regions are not targets in this experiment.** A
  replication on them is deferred and needs its own authorisation. They are
  available as donors.
- **Donors** may come from any stratum and from the pool. A donor is not an
  outcome subject. Results are also split by donor stratum, with no
  statement.
- The pool supplies no target.

The census responses are not read to select or estimate anything.

## Stage B — baseline, unmodified

Every fresh region, as a candidate target, and every exposed and pool
region, as a candidate donor, runs `The country of {region} is` with a
14-token greedy continuation.

**Candidate country tokens** are the accepted first tokens of every country
in the inventory and the pool: 190 tokens for 200 countries, fixed before
stage B. Six tokens are shared by more than one country (` North`,
` South`, ` Saint`, ` United` and others). A shared token counts as
**target** when A's country is among its countries, as **donor** when B's
is, and as **other country** otherwise. A donor B is never assigned when B's
and A's countries share a token, so no token is both.

**Eligibility, from the baseline alone.** A region is eligible when:

1. its continuation begins ` located in`;
2. the first candidate country token in the 12 tokens after ` in` is one of
   its own country's;
3. that token comes at least one token after ` in` (`k ≥ 1`).

Rule 3 is the immediate-token exclusion: the token straight after ` in` is
produced at ` in` from the replaced state. In the pool, 179 of 432 regions
pass under the registered candidate set, within the 10 tokens after ` in`
that were recorded there.

**Donors, by rule, per target.** Candidates are eligible regions with A's
prompt length, ranked by the hex digest of
`sha256(json.dumps([seed, A's code, candidate's code]))`, with the seed
`larql-gwbreadcrumb1-donor-rank-v1`. `rank` in `scripts/gwbreadcrumb1.py` is
the authoritative encoding.

- **B** (different country): the first ranked candidate whose country is not
  A's, shares no candidate token with A's, and whose use would not exceed
  the caps below.
- **C** (same country): the first ranked candidate of A's country.

Targets are assigned in rank order of their own codes under the same seed
(the candidate's place left empty). A target without both donors is excluded
and counted, by reason. Fresh regions that are not eligible are counted by
the stage-B builder, by the rule they failed.

**Donor reuse, capped.** Ranking per target spreads donors. In addition: no
region serves as B for more than `B_REUSE` = 3 targets, and no country
supplies B for more than `B_COUNTRY_SHARE` = 10% of the **candidate
targets**: eligible fresh regions that have a C donor. That number is fixed
before any B is assigned, and the same number is used for assignment, for
the feasibility check and at sealing. The sealed protocol records the number
of distinct B donors and B countries and the largest B country's share of
the cohort's rows.

**Feasibility, fixed before stage B.** The confirmation cohort needs at
least `N_MIN` = 80 targets from at least `C_MIN` = 35 countries, with B
donors from at least `B_COUNTRIES_MIN` = 30 countries. If any of the three
fails, the
experiment closes as infeasible. No region is reinstated, no rule relaxed,
and no exposed region becomes a target.

After stage B, the cohort, donors, rank seed and the hash of every captured
donor carrier are sealed and recorded in the registry before stage T.

## Stage T — transplants

For each target, at each layer of {26, 23, 20}:

| ID | Replaced | With | Purpose |
|---|---|---|---|
| N | nothing | — | must reproduce the baseline |
| I-in, I-0 | carrier at P2, at P0 | A's own | exactness gate |
| T-in | carrier at P2 | B's at P2 | does the named country follow it? |
| K-in | carrier at P2 | C's at P2 | chance floor and same-country damage |
| T-0 | carrier at P0 | B's at P0 | the same, two positions earlier |
| K-0 | carrier at P0 | C's at P0 | its floor |

**Gates.**

- **N** matches the stage-B baseline in continuation, in every step's logit
  hash, and in the hashes of the carriers captured at P0 and P2 at the three
  layers. It reports no firing.
- **Identity for every row runs before any transfer arm executes.** I-in and
  I-0 reproduce N bit for bit: continuation and every step's logit hash.
- **Landing**, for every intervened run: exactly one firing, at the declared
  layer, FFN site and position, of kind replace; and the carrier captured at
  that address in the run is bit-equal to the injected vector. The firing
  itself carries no vector hash, so the captured carrier is the check.

A failed gate stops the stage. It is not a row to drop.

**Two readouts, two runs.** The teacher-forced readout and the free
continuation are separate full runs from the first token, each with a fresh
cache and its own landing check. No cache is forked or cloned.

Capturing two positions at three layers from one unmodified run is new code
relative to GW-SG-BRIDGE-1B's runner, and is qualified by its own tests
before stage B.

## Readouts

**Primary: the target's own path, teacher-forced.** After the transplant,
A's baseline tokens are forced up to the answer position: under the P2 arms
`c[2] … c[1 + k]`; under the P0 arms `c[0] … c[1 + k]`, which includes
` located in`. The model's next token at the answer position is classified:

| Outcome | Meaning |
|---|---|
| target | an accepted token of A's country |
| donor | an accepted token of B's country |
| other country | another candidate country token |
| none | not a candidate country token |

Every visible token up to the answer position is A's own in every arm.

**B is the reference in all arms.** "Donor" always means B's country. B's
tokens are disjoint from A's, so the donor share is zero under N by
construction and should be near zero under K. **The K arms are a
chance-naming floor for the donor's country, and a measure of what a
same-country transplant costs. They are not a full control for damage.**

**Limit of the primary.** Forcing A's path tests the effect under a fixed
token path. It does not show what the model would say if left to continue.

**Secondary: free continuation**, with no statement. From the transplant
position the model continues greedily (12 tokens after ` in` for the P2
arms; 14 after ` is` for the P0 arms), and the first candidate country token
is classified the same way. Under T-in the first free token is produced from
the donor's state, so the visible path leaves A's at once.

Also recorded at the answer position: the forced-choice rank of A's and of
B's country among candidate countries.

## Registered statements

Per target, `R(arm)` is 1 when the primary outcome is **donor**. On the
confirmation cohort. `DELTA` = 0.20. `K_FLOOR` = 0.70.

**The bound.** Rows are clustered two ways: by the target's country (T) and
by the B donor's country (D). The registered bound is one-sided 95%:

```text
V     = max(V_T + V_D − V_T∩D, V_T, V_D)
bound = mean − t(0.95, min(G_T, G_D) − 1) × sqrt(V)
```

Each `V` is a cluster-robust variance of the mean with its `G / (G − 1)`
factor: the two-way form of Cameron, Gelbach and Miller, with a floor so it
is never below either one-way variance. `G_T` and `G_D` are the numbers of
target and donor countries. It is `two_way_bound` in
`scripts/gwbreadcrumb1_bound.py`, deterministic, with no random draws.

Three bootstrap bounds are reported beside every statement as diagnostics:
resampling target countries, resampling donor countries, and both at once
(pigeonhole). **They decide nothing.** A statement that holds under the
registered bound and fails the pigeonhole bound is reported as holding and
flagged as fragile.

**At layer 26, in this order.**

| ID | Statement | Holds when |
|---|---|---|
| G1-in | A same-country transplant at ` in` mostly leaves the answer. | under K-in, the share of **target** outcomes ≥ `K_FLOOR` (a point estimate) |
| G1-0 | The same at ` is`. | under K-0, the share of **target** outcomes ≥ `K_FLOOR` |
| **S-in** | **The country named later follows the carrier at ` in`.** | the bound of `R(T-in) − R(K-in)` > `DELTA` |
| S-0 | It follows the carrier at ` is`. | the bound of `R(T-0) − R(K-0)` > `DELTA` |
| P | The donor-specific effect is larger at the later address, by more than the margin. | the bound of `[R(T-in) − R(K-in)] − [R(T-0) − R(K-0)]` > `DELTA` |
| P′ | It is larger at the earlier address, by more than the margin. | the bound of the reverse > `DELTA` |

**S-in at layer 26 is the primary statement.** It answers the experiment's
question: does changing the carrier at an intermediate generated position
redirect a later factual answer, with identical visible tokens?

P and P′ measure **relative address sensitivity**. They are confounded by
recency, distance and recomputation and say nothing about generated tokens
as such. They cannot both hold.

G1-in gates S-in. G1-0 gates S-0. P and P′ need both. A statement whose
gate fails is not read. A gate is needed to read a positive S; it validates
nothing when the answer does not move. Beyond these gates the order of the
table implies no gatekeeping: each statement is read on its own.

**At layer 23, secondary.** The same six statements, with the same rules,
suffixed `@23`. No statement compares the layers; both sets are reported
side by side.

Twelve statements in all, four of them gates, are read without a multiplicity correction. Only
S-in at layer 26 is primary; the rest are reported as registered and
labelled secondary.

**Readings, at layer 26.**

| S-in | S-0 | P | Reading |
|---|---|---|---|
| holds | not shown | holds | The country named later follows the carrier at ` in`, and is not shown to follow the one at ` is`; the later address has the larger effect. Not evidence of a role specific to generated tokens. |
| holds | holds | holds | Both redirect; the later address more. |
| holds | holds | not shown | Both redirect. No difference shown. |
| holds | not shown | not shown | The carrier at ` in` redirects. The difference between addresses is not established. |
| not shown | holds | — | The earlier address redirects and the later is not shown to. |
| not shown | not shown | — | Not shown. Not evidence that ` in` carries nothing, nor that the addresses behave alike: seven layers remain above the transplant, and the cohort detects large effects only. |

Any "S holds" reading is reported with that arm's degradation beside it.

**Layer 26 against layer 23, descriptive only.**

| S-in | S-in@23 | Description |
|---|---|---|
| holds | not shown | Redirects where the country is readable and not shown to upstream of it. Depth-dependent; no transition located. |
| holds | holds | Redirects at both depths. |
| not shown | holds | Redirects upstream only. Unexpected; reported as such. |

## Reported for every arm and layer, with no statement

For N, I, T-in, K-in, T-0 and K-0, at layers 26, 23 and 20:

- the full four-category distribution;
- target loss relative to N: `L(arm) = 1 − share(target)`;
- under K, "other country" and "none" separately, since C's country is A's;
- country-specific loss, `L(T) − L(K)`;
- non-redirecting damage under T, `L(T) − R(T)`;
- the free-continuation distribution;
- every statement with the largest B country left out, and split by donor
  stratum;
- the three diagnostic bounds for every statement;
- the primary on the **generic-path subset**: targets whose forced tokens
  between ` in` and the country all belong to a closed vocabulary of
  direction and function tokens, frozen before stage B. About one path in
  ten names geography that identifies the country (`the Volga region of`),
  which holds the answer in place in every arm.

## Cohort size, calibration and power

Eligibility is unknown until stage B. The exact assignment rule
(`assign` in `scripts/gwbreadcrumb1.py`) was run on the real populations
with simulated eligibility, 300 draws each, with a between-country
correlation of 0.3:

| Per-region eligibility | Passes all three feasibility gates | Targets, median (5th pct) | Target countries | B countries | Largest B-country share |
|---|---|---|---|---|---|
| 0.41 (the pool's rate) | 95% | 97 (79) | 57 (48) | 59 (50) | 6% |
| 0.32 | 20% | 70 (55) | 44 (36) | 47 (38) | 6% |

Produced by `scripts/gwbreadcrumb1_power.py cohort`; output in
`bench/gw-breadcrumb-1/cohort.txt`. No target was left without a B donor in
any draw. The reuse cap of three is reached in a minority of draws. The
country cap is reached in 3% of draws at eligibility 0.41 and 13% at 0.32. At the lower eligibility
the experiment would most likely close as infeasible. That risk is accepted,
not designed around.

**Calibration of the registered bound.** `scripts/gwbreadcrumb1_power.py`,
output in `bench/gw-breadcrumb-1/calibration.txt`. (That output was produced
before the script's `cohort` command was added; the calibration code did not
change.) Real populations;
simulated eligibility at 0.41; donors assigned by the protocol's rule with a
random order standing in for the hash rank; outcomes binary, with effects
correlated within target country, donor country and donor on the logit
scale; the true effect placed **exactly at the margin**; cohorts that fail
feasibility not analysed. About 575 trials per cell, so the Monte Carlo
error is about ±0.01.

How often a statement holds when its true effect equals `DELTA` (nominal
0.05):

| Dependence simulated (logit sd) | S-in | P | P′ |
|---|---|---|---|
| none | 0.043 | 0.051 | 0.043 |
| target country 0.85 | 0.050 | 0.038 | 0.049 |
| donor country 0.85 | 0.045 | 0.047 | 0.028 |
| donor region 0.85 | 0.033 | 0.049 | 0.042 |
| all three 0.7 | 0.043 | 0.043 | 0.030 |
| donor country 1.4 | 0.043 | 0.038 | 0.030 |
| target country 1.1 and donor country 1.1 | 0.042 | 0.035 | 0.030 |

The registered bound is at or under nominal in every cell. A bootstrap over
target countries alone reached 0.069. An independent simulation by the
reviewer, with its own code and an additive model, found 0.028 to 0.046 for
S-in.

What this does not cover: heavy-tailed donor effects; dependence structures
other than these; address effects that are independent or opposed (the P and
P′ rows give both addresses one shared effect); a cohort much more
concentrated than the feasibility gates allow. It is evidence about the tested cases, not a guarantee.

**Power is a model, not evidence.** The table assumes transfer rates nobody
has observed, at any layer. It says what the design could detect at the
primary layer if such effects existed. All three dependences at logit sd
0.7, `R(K)` = 0.03, feasible cohorts only (median 97 targets):

| True rates | S-in holds | P holds |
|---|---|---|
| T-in 0.6, T-0 0.1 | 1.00 | 1.00 |
| T-in 0.5, T-0 0.1 | 1.00 | 0.93 |
| T-in 0.4, T-0 0.05 | 0.88 | 0.76 |
| T-in 0.35, T-0 0.05 | 0.65 | 0.47 |
| T-in 0.3, T-0 0.05 | 0.32 | 0.18 |
| T-in 0.5, T-0 0.3 | 1.00 | 0.03 |

The primary statement is well powered when the donor's country is named in
40% or more of rows and weak below 35%. P needs a gap between addresses of
about 0.35 or more. In the last row both addresses redirect, the true
difference equals the margin, and P does not hold. **A statement not holding
is not evidence of no effect, and P not holding is not evidence that the
addresses behave alike.**

**Constants, decided by the owner:** `DELTA` 0.20; `K_FLOOR` 0.70 (point
estimate); `N_MIN` 80; `C_MIN` 35; `B_COUNTRIES_MIN` 30; `B_REUSE` 3;
`B_COUNTRY_SHARE` 0.10.

## Evidence chain

As GW-SG-BRIDGE-1B: population, rules, candidate set, generic-path
vocabulary and rank seed frozen before stage B; a sealed protocol after
stage B and before stage T, binding cohort, donors, vector hashes,
executable and scripts; one admission script; only a complete run admits
evidence; all attempts under one directory with the first complete one read;
raw outputs archived and checksummed; results in a separate document.

## Cost, roughly

Stage B: about 1,600 natural runs, under an hour. Stage T: per target, one N
plus 3 layers × 6 arms, each as two runs. At 100 targets that is roughly
3,700 runs, about two hours of CPU.

## Not in scope

Attention blocking; head interventions; a relation-donor arm; a matched-
distance comparison of prompt and generated positions; the exposed-region
replication; any other template,
relation or prefix; construction of any state; changes to the executor.

## Implementation fixed with this text

`scripts/gwbreadcrumb1.py`: eligibility (`path_length`), donor assignment
(`assign`), the four outcomes (`classify`) and the decision rule (`decide`).
`scripts/gwbreadcrumb1_bound.py`: the registered bound and the diagnostic
bounds. Both are pure functions with no model. Their tests check the
assignment against an independent re-statement of the rule, the bound
against an independent matrix form, and that a failed gate leaves its
statements unread whatever their bounds.

Still to build after the freeze, and qualified before stage B: the runner,
the stage-B and stage-T protocol builders, the seal and the admission
script.

## Order of work from here

1. Build the runner, the stage-B and stage-T protocol builders, the seal and
   the admission script, and qualify them: identity replay, landing,
   coordinate checks and admission, on tests and on the model's unmodified
   and identity runs only.
2. Stage-B freeze, recorded in the registry. Then stage B.
3. Feasibility by the three counts. If any fails, close as infeasible.
4. Seal, recorded in the registry. Then stage T.

No transfer arm runs until the runner's identity, landing and admission
checks pass.
