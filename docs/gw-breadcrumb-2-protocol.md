# GW-BREADCRUMB-2 — protocol (DRAFT)

**Status:** final pre-freeze revision (r8), 2026-11-15. **Not frozen, not
registered.** Nothing in it has been run on the model beyond qualification
on five spent pairs. A narrowly scoped verification of the code and
calibration bindings has passed. **It may be frozen only on a separate
authorisation from the owner**, and development or confirmation may run
only on further separate go-aheads. Results go in a separate document.

**History:**

| Draft | Review | Outcome |
|---|---|---|
| r1 | first review | 4 blocking findings, fixed in r2 |
| r3 | second (statistical) review | 4 blocking, fixed in r4 |
| r4 | third review | 3 blocking, fixed in r5 |
| r5 | fourth review | 3 blocking, fixed in r6 |
| r6 | fifth review | 3 blocking, fixed in r7 |
| r7 | sixth review, a go/no-go | **GO-WITH-SIMPLIFICATION**, applied here |

**The simplification:**

- **W-in is the only confirmatory intervention.**
- **No confirmatory secondary family.** W-subject, W-sclamp and W-comb run as
  exploratory, descriptive interventions only.
- **Stage-5 development resampling is removed from every decision.**
  Development is descriptive.
- **Calibration covers mechanically constructed cohorts down to the
  120-target floor.**
- **A frozen concentration envelope** decides whether a confirmation cohort
  is analysed.
- **The decision code fails closed.**

**Kind:** causal. Whole-position carrier replacement, using only the
existing FFN-site replacement. No head intervention, no attention blocking,
no embedding-level edit.

**Scope:** Gemma 3 4B on the larql VINDEX3 executor, CPU production backend;
sub-national regions; the prompt `The country of {region} is` followed by
` located in`, as in GW-BREADCRUMB-1.

## Implementation fixed with this text

| File | Role | Tests |
|---|---|---|
| `scripts/gwbreadcrumb2_bound.py` | registered country-membership bound and p-value (role-aware df); the fail-closed W-in decision `decide_primary` | `test_gwbreadcrumb2_bound.py` (18) |
| `scripts/gwbreadcrumb2_score.py` | answer-position records → per-target quantities, behavioural redirection, role labels, descriptive variance shares | `test_gwbreadcrumb2_score.py` (11) |
| `scripts/gwbreadcrumb2_population.py` | admin2 confirmation inventory | `test_gwbreadcrumb2_population.py` (9) |
| `scripts/gwbreadcrumb2_feasibility.py` | cap, target selection, donor assignment, simulated feasibility; development inventory and cohort; the concentration envelope and its hash-checked loader | `test_gwbreadcrumb2_feasibility.py` (11) |
| `scripts/gwbreadcrumb2_calibration.py` | model-free calibration of the primary on natural and constructed cohorts, factors, readiness, envelope, individual and joint power | `test_gwbreadcrumb2_calibration.py` (5); output `bench/gw-breadcrumb-2/calibration.modelfree.json` |
| `crates/larql-demos/examples/inference/gwbreadcrumb2_qualify.rs` | qualification | record: `bench/gw-breadcrumb-2/qualification-log.md` |

## Question

GW-BREADCRUMB-1 replaced one FFN carrier at ` in` (or ` is`), at one layer,
with a different-country donor's. The answer never moved: 0/81 donor
outcomes. Recomputed from its archived rows, the layer-26 transplant at
` in` reduced the target-over-donor margin by a mean of **8.9%** of the
same-country arm's margin (median 7.2%, SD 7.3%, 95th percentile 27%;
registered bound 0.074). At ` is` the reduction was 0.2%.

That uses `M(K)` in place of `M(N)`, because the archive holds no natural
answer-position logits. An exact figure needs the 81 natural paths re-run;
this has not been done.

This experiment replaces **the whole internal state of a position**: its
FFN carrier at every layer, which qualification shows makes its keys and
values the donor's at layers 1–33.

1. **W-in, primary.** Does replacing everything ` in` exposes reduce the
   target's log-odds advantage over the donor's country by more than 25% of
   its natural size, beyond a same-country replacement? If so, is the change
   directed: does each foreign donor raise its own country more than another
   foreign donor's state does?
2. **W-subject, W-sclamp, W-comb, exploratory only.** The same questions
   for the subject positions from layer 1 up; for the subject with ` is`,
   ` located` and ` in` held at the target's state; and for subject and
   ` in` together. They have their own donors and population (see
   "Donors"), make **no confirmatory statement**, and are reported
   descriptively with nominal bounds, labelled exploratory and
   donor-confounded.
3. **Descriptive only:** W-in against the single-layer layer-26 transplant
   (`D_in − D_L26`, and their relative forms), and the W-comb interaction.

## Claim boundary

Three claims are kept apart:

| Claim | Evidence | Status before this experiment |
|---|---|---|
| A transplant influences later logits | GW-BREADCRUMB-1 | already established |
| A whole-position transplant substantially weakens the target's log-odds advantage | S-in: `D_rel` > 0.25 | registered here |
| The weakening is donor-specific in direction | S-in-dir: `Dir` > 0.5 nat, after S-in | registered here |
| The model's greedy answer switches to the donor's country | behavioural redirection `R(T) − R(K)`, `R2(T2) − R2(K)` | **reported, never decided on** |

A **directed** result (S-in and S-in-dir both holding) shows the following,
for regions in this cohort's continents. A whole-position replacement at
` in`, with every visible token unchanged:

- reduces the target country's log-odds advantage over the donor's country
  by more than 25% of its natural size, beyond a same-country replacement;
- raises each foreign donor's own country's log-probability relative to the
  other foreign donor's state, by more than 0.5 nat on average.

That is a substantial donor-directed **logit** effect under a strong
intervention. **It does not imply that the greedy answer changed.** In
GW-BREADCRUMB-1 the same-country margin was at least 13.0 nats (median
21.3). A 25% weakening, about 5 nats, is fully compatible with zero answer
changes, which is what that experiment found (0/81). Whether the answer
switches is the behavioural redirection share, reported beside every
directed reading.

**What a 25% weakening means.** The log-odds advantage of the target
country's best token over the donor country's best token falls by 25% of
its natural value. It is not a 25% fall in the target's probability.

It does not show:

- **that the model naturally relies on that position's state.** A
  whole-position replacement is far from anything the unmodified model does;
- which part of the state, which layer or which head carried the effect;
- that a generated position has a role a prompt position lacks;
- under W-subject, that the effect passes through the subject rather than
  the recomputed ` is`, ` located` and ` in`;
- under W-sclamp, that the subject reaches the answer only directly. The
  path positions after ` in` still read the donor-derived subject from
  layer 2 up. W-sclamp removes mediation through ` is`, ` located` and
  ` in` only;
- that the subject is replaced: its layer-0 keys and values are not;
- that donor-specific disruption is fully excluded. The crossover cancels
  any shift common to both foreign arms, and any uniform lift a donor gives
  every foreign country. It does not cancel:
  - disruption that interacts with each country's baseline logit when B
    and B2 are unequally disruptive;
  - surface cues from the donor's subject (language-specific administrative
    words), which are donor-specific but not country knowledge;
- **anything beyond the continents sampled, or about a population of
  countries.** The estimand is regions in these continents, weighted as in
  the cohort, with countries exchangeable within continent (see
  "Inference");
- anything about cheap execution.

**Weakening alone (S-in without S-in-dir) is not redirection.** It is
reported as "weakening, possibly foreign-state damage". A null does not show
that ` in` or the subject carries nothing the answer uses.

## Coordinates

A target A has a prompt of `n` tokens. P0 = `n − 1` (` is`, token 563), P1 =
`n` (` located`, 5628), P2 = `n + 1` (` in`, 528). The answer position is
`n + 1 + k`, `k ≥ 1`. The template head is the literal tokens
`[2, 818, 2891, 529]` at positions 0–3. **Subject positions** `S(A)` = 4 …
`n − 2`.

**The runner refuses** a pair if:

- the prompt does not begin with the head;
- P0 is not token 563;
- the baseline path does not begin `[5628, 528]`;
- the donor's prompt length differs from the target's.

On five pairs the four conditions held (qualification Q6). The refusal paths
themselves have not been exercised. Stage 0 requires a negative test for
each: a pair built to violate it must be refused.

A donor's states come from the donor's own unmodified run of its prompt
followed by ` located in`. One captured run is used for every arm of that
donor.

## What each arm replaces and changes

At every layer `l` in 0..33, the FFN-site carrier at the stated positions is
replaced with the stated source's carrier at the same layer and position.
Rows at a *replaced* position are *equal* to that position's declared source
run. Rows at a later position are *recomputed*: they attend to changed rows
and equal neither run.

| Arm | Replaced (source) | Equal to the source | Recomputed | Left exactly the target's |
|---|---|---|---|---|
| W-in | P2 (donor) | P2 layers 1–33 | path, layers 2–33 | P2 layer 0 (equal in both); `S`, P0, P1; path layers 0–1 |
| W-subject | `S` (donor) | `S` layers 1–33 | P0, P1, P2, path, layers 2–33 | `S` layer 0; P0, P1, P2, path layers 0–1 |
| W-sclamp | `S` (donor); P0–P2 (A's natural run) | `S` layers 1–33; P0–P2 every layer | path, layers 2–33 | `S` layer 0; path layers 0–1 |
| W-comb | `S` and P2 (donor) | `S`, P2 layers 1–33 | P0, P1, path, layers 2–33 | `S` layer 0; P0, P1, path layers 0–1 |
| L26-in | P2, layer 26 (donor) | P2 layer 27 | P2 layers 28–33; path above 27 | P2 layers 0–26 |

**Which cells a run has shown.** Five pairs; record in
`bench/gw-breadcrumb-2/qualification-log.md`.

| Arm | Run-shown | Inferred by causality | Not yet run |
|---|---|---|---|
| W-in, foreign B | every cell above | — | — |
| W-in, foreign B2 and same-country C (Q6) | P2 at every layer; earlier positions untouched | the path cells | — |
| W-in, C2 | — | — | not run |
| W-subject, W-comb, foreign B | every cell, including path and between-position layers {0, 1} | — | — |
| W-subject, W-comb, B2 / C / C_s | — | — | not run |
| W-sclamp, foreign B | every cell, including P0–P2 equal to A's at every layer | — | — |
| W-sclamp, B2 / C | — | — | not run |
| L26-in | P2 layers 0–26 the target's, 27 the donor's, 28–33 neither | path and earlier-position cells | — |

Stage 0 runs every cell for every donor kind.

**Provenance gate, per position.** At each replaced position, classify each
layer as equal to the declared source, to the target's natural run, to both,
or to neither. The gate requires:

- no "neither";
- the declared source (or both) at layers 1–33;
- at layer 0: the target (or both) for a donor source, and both for A's own
  carriers (W-sclamp's P0–P2);
- "both" at every layer wherever the prefix up to that position is
  identical.

No design arm can produce that last case:

- W-in replaces only P2, whose prefix always contains the differing subject;
- subject-arm donors share no subject token with A.

The rule stays for completeness and is checked by a synthetic test at stage
0. Q7 showed a shared non-first token (AZ.06/AZ.10, position 6): layer 0
equal to both runs, layers 1–33 the donor's only.

## What the subject arms leave

At the subject positions, the target-against-donor relative difference of
the layer-0 keys is 0.57–0.94, and of the values 0.87–1.73: about the size
of the difference at layer 1. Every later position's layers 0–1 stay exactly
the target's.

## Donors

All donors are from the same inventory and level as A, all **eligible**
themselves, all of A's prompt length. The donor rank per target is
`sha256(json.dumps(["larql-gwbreadcrumb2-donor-rank-v1", A, candidate]))`.
The target rank is the same with candidate `""`. `assign` and
`assign_secondary` in `scripts/gwbreadcrumb2_feasibility.py` are the
reference implementation, which the runner must reproduce exactly.

**Primary (W-in, L26-in): B, B2, C, C2.** No subject-token rule applies:
W-in replaces only ` in`, where every donor's token is the same.

| Donor | Rule |
|---|---|
| B | different country; accepted tokens disjoint from A's |
| B2 | a country that is neither A's nor B's; accepted tokens disjoint from A's and B's |
| C, C2 | the first two same-country candidates |

- **Caps for B and B2:** reuse at most 3, counted together; one country at
  most 10% of the selected targets, counted together, the count fixed before
  any B is assigned.
- **No cap for C and C2;** their reuse is reported.
- **Exclusion:** a target lacking C, C2, B or B2 is excluded from the primary
  cohort, counted by reason.

**Subject arms (W-subject, W-sclamp, W-comb): C_s, B_s, B2_s.** Assigned
after the primary cohort, for its targets in its order, by the same rank,
with one added rule: **no subject position carries the same token as A's**.

- C_s: same country. It may coincide with C or C2, and that is recorded.
- B_s and B2_s: as B and B2, under their own caps (reuse 3, counted
  together; 10% of the primary cohort).
- A target lacking any of them has its **subject arms marked unavailable**,
  counted by reason. **It is never removed from the primary cohort.**

**Two estimand populations.**

- The primary population is the primary cohort.
- The secondary population is the primary targets with subject-arm donors.
- `D_in − D_L26` uses the primary population.
- The W-comb interaction and any W-in against subject-arm comparison use
  only the **common** population: targets present in both. They are
  **labelled donor-confounded**. W-in uses B and B2; the subject arms use
  B_s and B2_s, and their `M(N)` is against a different country. A
  difference between arms therefore mixes donor identity with arm. No runs
  are added to separate them.

**Diagnostics, reported, never used to exclude:**

- for every donor, subject-token overlap with A, as positions and as a
  distribution;
- donor–target representational distance at the replaced positions: the
  relative L2 difference of the natural FFN carriers at layers 1, 13 and 26.

## Arms

Per target, teacher-forced on A's own path to the answer position:

| ID | Replaced | Donors | Population |
|---|---|---|---|
| N | nothing | — | all |
| I-in, I-subject, I-sclamp, I-comb, I-L26 | as the arm | A's own | as the arm |
| W-in-T, -T2, -K, -K2 | P2, every layer | B / B2 / C / C2 | primary |
| L26-in-T, -K | P2, layer 26 | B / C | primary |
| W-subject-T, -T2, -K | `S`, every layer | B_s / B2_s / C_s | exploratory |
| W-sclamp-T, -T2, -K | `S` from the donor, P0–P2 from A | B_s / B2_s / C_s | exploratory |
| W-comb-T, -T2, -K | `S` and P2 | B_s / B2_s / C_s | exploratory |

**Order:** every identity run for every target before any foreign arm.
Free continuation is not run.

## Readout and scoring

At the answer position, the runner records for each arm:

- the candidate logits;
- the full-vocabulary log-normaliser (logsumexp);
- the greedy next token.

`scripts/gwbreadcrumb2_score.py` turns these into the per-target quantities.
It is to be frozen with the decision procedure (stage 3). Log-probabilities
are in nats.

| Symbol | Meaning |
|---|---|
| `t(arm)` | A's country's best log-probability |
| `b(arm)` | the same for the arm's B (B or B_s) |
| `b2(arm)` | the same for the arm's B2 (B2 or B2_s) |
| `M(arm)` | `t(arm) − b(arm)` |

`M(N)` is computed against the arm family's own B.

| Quantity | Definition |
|---|---|
| `D_rel_X` | `[M(X-K) − M(X-T)] / M(N)` |
| `D_X` | `M(X-K) − M(X-T)` |
| `Tgt_X` | `t(X-K) − t(X-T)` |
| `Don_X` | `b(X-T) − b(X-K)` |
| `Dir_X` | `½ [b(X-T) − b(X-T2)] + ½ [b2(X-T2) − b2(X-T)]` |
| `Dmg_X` | `t(X-K) − ½ [t(X-T) + t(X-T2)]`, and `Dmg_X / M(N)` |
| `retained_X` | `M(X-K) / M(N)` |
| `Neg` | `[M(W-in-K) − M(W-in-K2)] / M(N)` (the scorer's `Neg`; `Neg_abs` is the same without the denominator) |

- **Target share:** the greedy next token is one of A's accepted tokens, as
  GW-BREADCRUMB-1's `classify`.
- **Behavioural outcome of each arm**, against that arm's own foreign donor:
  - T and the same-country arms are classified against B;
  - **T2 against B2.**

  The same-country arm is also classified against B2, which gives the floor
  for the B2 share.
- **Behavioural redirection** (`redirection` in the scoring code):
  `R(T) − R(K)`, the share of targets whose greedy answer is B's country
  under T, less the same under K; and `R2(T2) − R2(K)`, likewise for B2. It is
  reported beside every directed reading, for both populations, and decides
  nothing.
- **Shared country first tokens** (" United": US, UK, UAE; " South"; " North";
  " Guinea"; " New"; " Saint"; " French"): A's tokens are A's whole accepted
  set, so `t` cannot tell such countries apart. B and B2 are always
  token-disjoint from A. Targets of these countries are listed and reported
  separately as a sensitivity.
- **Median** of an even count: the mean of the middle two.

**Reported for every W-arm, whatever the gates and statements:**

- mean, median and registered bound of `D_rel`, `D`, `Tgt`, `Don`, `Dir`,
  `Dmg` and `retained`;
- the four-category outcome shares;
- behavioural redirection for B and for B2;
- GW-BREADCRUMB-1's `L(T) − R(T)`;
- the distribution of `M(N)`, and the ratio-of-means form `ΣD / ΣM(N)` beside
  the mean of `D_rel`.

A gate failure stops a statement being read, never a quantity being
reported.

## Eligibility

A region is eligible when, in its own stage-B baseline:

1. its continuation begins ` located in`;
2. the first candidate country token within 12 tokens after ` in` is one of
   its own country's;
3. that token comes at least one token after ` in` (`k ≥ 1`);
4. **at the answer position, A's best accepted token exceeds the best
   candidate token not among A's tokens by at least `GAP_MIN` = 1.0 nat**
   (`gap` in the scoring code).

Rule 4 does not depend on B. It is a pre-treatment restriction that narrows
the estimand to regions with a clear baseline answer. It is fixed before any
confirmation run and is not relaxed if it lowers eligibility, including to
infeasibility. On first-level regions it barely binds: the third review found
the smallest gaps were 0.67–0.92 and the median about 9.7. Its effect on
admin2 is unknown.

## Gates

On every row (a failure stops the stage; it is not a row to drop):

- N reproduces the stage-B baseline: continuation and every step's logit
  hash.
- Every identity arm reproduces N bit for bit.
- **Landing:** one firing per declared address, of kind replace; the carrier
  at each address bit-equal to the injected vector.
- **Provenance:** per position, as above.
- Coordinates, as above.

Per arm X, on its population:

| Gate | Holds when |
|---|---|
| **G-X** | target share under X-K ≥ `K_FLOOR` = 0.70 **and** the median of `retained_X` ≥ 0.75 |

## Inference

**Estimand:** the mean over the cohort's targets: **regions in these
continents, weighted as in the cohort, with countries exchangeable within
continent**. It is not a claim about a population of countries or of
continents.

The model-free calibration shows why. If model behaviour shared an effect
across a continent's countries, and that effect were treated as resampled,
the bounds would reject 14–16% of the time at a true null. The cohort spans
six continents, too few to cluster on. With continent effects treated as
fixed, the bounds pass. This narrowing was made before any data, from a
model-free result. It is a change of estimand, not a rescue.

**One country namespace, every role.** A row touches its target's country
and its donors' countries. The fourth review showed that in every
calibration structure 98–100% of targets' countries also supply a donor
somewhere. One country's effect can therefore enter a statistic through
several roles. r5's separate target and donor clusterings missed that
covariance: 0.085–0.110 for weakening and 0.077–0.128 for direction, with
a cross-role country effect taking 15–30% of the per-target variance.

The registered variance (`bound_country`, `p_value_country`) uses one
country namespace with **multiple membership**. Each row's centred score
enters the cluster of every country it touches, given as per-role label
lists:

- **roles [A, B]** for weakening (`D_rel`), and for the negative control
  `Neg` (C and C2 are both A's country);
- **roles [A, B, B2]** for direction (`Dir`).

The variance is `G/(G − 1) · Σ_g (Σ_{i ∋ g} c_i)² / n²`, over the G
countries touched, with c the centred values. It is checked against an
independent indicator-matrix computation (tests).

**Degrees of freedom are role-aware (r7):** the smallest number of distinct
countries in any one role, minus one (`role_df`). Donor-only countries add
none. A statement is not read if any of its roles has fewer than two
distinct countries.

**Where the estimator can fail.** It is shown valid only in the calibrated
cases. Each row's own variance enters once per role it touches, so at low
dependence it over-covers. As dependence grows, its size climbs. Known
failure routes:

- a cross-role country effect taking 50–70% of the variance on structures of
  about 22 countries (0.064 at 0.05, fifth review);
- target-role effects taking 90% of the variance with 28 target countries;
- reciprocal rows (A in one row is B in another and the reverse) with
  negative covariance, which are double-counted in the wrong direction;
- a country touching every row, which contributes nothing after centring;
- a dominant country, whose sum centring mostly removes.

These lie outside the calibrated cases. The protocol makes no claim there.

**Level factors.** The two primary tests are each held to a calibrated
factor × 0.05:

- weakening at factor **0.65** (level 0.0325);
- direction at factor **0.85** (level 0.0425).

The factors are a frozen record, `{"weakening": {"1.0": 0.65},
"direction": {"1.0": 0.85}}`, produced mechanically by the model-free
calibration (below). Nothing after the freeze changes them.

**The decision fails closed** (`decide_primary`). It refuses unless given:

- the frozen factor record, with both kinds present and each factor on the
  calibration grid;
- a runner qualification record `{"status": "qualified", "runner_sha256":
  ...}` from stage 0.

A missing or invalid record raises; no default factor exists. A p-value of
None (a role with fewer than two countries) is not read.

**Primary, a fixed sequence:**

1. G-in, or nothing at W-in is read.
2. **S-in:** mean `D_rel_in` > 0.25, at 0.0325.
3. **S-in-dir**, only if S-in holds: mean `Dir_in` > 0.5, at 0.0425.

A directed result needs both.

**The guarantee, stated as it is:** in every admitted calibration case, the
simulated rejection rate at the threshold is **at most 0.06** (a point
estimate, Monte Carlo SE about 0.0017), with the cases and structures below.
It is **not** a proved family-wise 0.05 guarantee. Outside those cases (see
"Where the estimator can fail") nothing is claimed.

**There is no confirmatory secondary family.** The graphical procedure, the
secondary factor table, the secondary readiness states and the secondary
stage 5 are removed. Exploratory arms get nominal one-sided 95% bounds from
the same estimator, reported beside their descriptives, never tested
against a threshold for a claim.

**Negative control:** the two one-sided 95% bounds of `Neg`. If either
excludes 0, a **control anomaly** is reported beside every statement: C and
C2 differ beyond what the variance allows. Under correct calibration this
happens in at most about 10% of cohorts; less when the variance
over-covers. It may reflect chance, a real C/C2 difference, or an
anti-conservative variance. It changes no decision. `Neg` uses the
registered country-membership bound with roles [A, B] and role-aware degrees
of freedom.

## Readings, at W-in (primary)

| G-in | S-in | S-in-dir | Reading |
|---|---|---|---|
| fails | — | — | No statement read: the same-country control itself disrupts the answer. Every quantity is still reported. |
| holds | holds | holds | **Directed (logits), in these continents.** The whole ` in` state cuts the target's log-odds advantage by more than a quarter, and raises each donor's own country's log-probability beyond the other foreign donor's state. A forced state transfer, not natural reliance, and **not by itself an answer switch**: read with the behavioural redirection beside it. |
| holds | holds | not shown | Weakening, possibly foreign-state damage; not shown to be directed. |
| holds | not shown | — | Not shown. Routes left include the subject at every layer, every later position's layers 0–1, and the target's path tokens. Not evidence that ` in` is unused. |

**Exploratory arms, labelled exploratory, no statement.** Read together with
their limits:

- W-subject changes the subject's layers 1–33 and every later position's
  layers 2–33, and does not separate the subject from the recomputed prefix;
- W-sclamp holds ` is`, ` located` and ` in` at the target's state, but the
  path positions after ` in` can still carry an effect;
- every comparison with W-in is donor-confounded.

## Sensitivity, with no decision

- **Continent report**, beside every statement:
  - target and donor continent composition;
  - per-continent means with n;
  - leave-one-continent-out means and bounds, flagged if any falls below
    its threshold;
  - the between- to within-continent variance ratio of the per-target
    statistic.
- The generic-path subset, using GW-BREADCRUMB-1's frozen generic vocabulary
  **unchanged**. It was derived from model runs, so it cannot be extended
  model-free. `k` is reported per target.
- Without the largest B country.
- Targets whose country shares a first token with another country, separately.
- Absolute-nat forms of every statement (`D`, `Dmg`), and the ratio-of-means
  form of `D_rel`.
- **Exploratory arms:** a nominal bound whose rows touch fewer than two
  countries in a role is not reported.

## Populations

**Development: the GW-SG-CONSTRUCT-2 inventory (1,156 first-level regions)
and the GW-ANSWER-PATH-1 pool,** all run before (`development_regions` in
`scripts/gwbreadcrumb2_feasibility.py`, tested).

- **Cohort** (`development_cohort`, tested): every development region
  eligible under rules 1–4 in its own development baseline, with B, B2, C
  and C2 by the confirmation rules, **without the 200-target cap**. The
  subject-arm donors (C_s, B_s, B2_s) follow for those targets. A target
  without them keeps its primary rows; its subject arms are marked
  unavailable. The function records, for each target, whether it has
  subject-arm donors.
- Development:
  - checks the implementation;
  - reports effects descriptively, apart from the model-free calibration;
  - reports the descriptive variance shares (`variance_shares`): pair
    correlations of `D_rel` and `Dir` by relation (same target country,
    shared donor country, one row's target the other's donor), with pair
    counts. Estimates may be negative and are reported as they come. A
    relation with no pairs is marked non-identifiable. **They are never a
    gate**: the estimator and its uncertainty are not qualified.
- **Development changes nothing.** No rule, threshold, gate, factor or
  continuation decision depends on it. There is no stage 5.

**Confirmation: GeoNames second-level administrative regions (admin2),**
under their original GeoNames ASCII names. No administrative prefix is
stripped.

- **Source:** the snapshot of 2026-11-15.
  - `admin2Codes.txt`: `sha256:67492a022984623460aaaec97f4d1d49e74356c8b5730be9fe23e736223b71dc`, Last-Modified 2026-11-15 03:39:51 GMT.
  - `admin1CodesASCII.txt` (`sha256:2e4867f5…1ad3`) and `countryInfo.txt`
    (`sha256:79f8f59e…f04`) are byte-identical to the 2026-11-14 files
    GW-SG-CONSTRUCT-2 pinned.
- **Tokenizer:** `sha256:4667f2089529e8e7657cfb6d1c19910ae71ff5f28aa7ab2ff2763330affad795`.
- **Previously run populations whose names are excluded:**
  - `bench/gw-sg-construct-2/population.json`: `sha256:772c2d6ff127377ec98251afafa266f38a9417680fcece15f1e0c80692366d87`;
  - `bench/gw-answer-path-1/pool.json`: `sha256:d5f71d3d5fe0e1487b40fde168c4432dcaad341e074e0d9c78b09ef981a64ff0`.
- **Rules** (`scripts/gwbreadcrumb2_population.py`, tested; it reproduces 60
  first-level prompts and their accepted tokens exactly):
  - the name is plain Latin;
  - it is not a country name and contains none, as whole words;
  - it is not a first-level name;
  - it is not shared across countries or duplicated within a country;
  - it is not a previously run name;
  - the country's name does not begin with a function word;
  - the prompt is head + subject + ` is`;
  - the country's first token neither retokenizes, nor is a function word,
    nor appears in the prompt.
- **Result:** 40,694 of 47,753 units, 182 countries.
  - Excluded wholesale by the function-word rule: Netherlands, El Salvador,
    Åland, as in the first-level inventory.
  - 715 capped names are GeoNames transliterations.
  - Two odd capped names: one double-space name and "Budapest XXIII.". They
    pass every rule and are kept.
  - The builder records every exclusion reason, not only the first. Its
    output is `bench/gw-breadcrumb-2/population.draft.json`,
    `sha256:23052dea…`. The included set is unchanged from the r4 build.
- **Cap:** 20 per country, the first by
  `sha256(["larql-gwbreadcrumb2-admin2-cap-v1", code])`: 3,324 regions,
  stage B about 1.9 hours. 30 countries have fewer than 20 units.
- **Primary target selection:**
  1. eligible regions with C and C2;
  2. at most **200**, country-balanced: countries in the order of
     `sha256(["larql-gwbreadcrumb2-target-balance-v1", country])`, each
     country's targets in target-rank order, one per country per round;
  3. B and B2 assigned.

  The subject-arm donors follow. Selection uses only the baseline.
- **Candidate country set:** GW-BREADCRUMB-1's set, extended model-free with
  every admin2 country's accepted first token. Frozen before stage B.

**Feasibility, model-free** (`bench/gw-breadcrumb-2/feasibility.draft.json`,
300 draws per rate, between-country eligibility correlation 0.3):

| Eligibility | Primary targets, median (5th pct) | Primary target countries | B/B2 countries | Draws meeting 120 / 35 / 30 | Secondary targets (target countries) |
|---|---|---|---|---|---|
| 0.10 | 142 (100) | 24 (18) | 63 | 3% | 98 (17) |
| 0.15 | 200 (174) | 37 (29) | 86 | 70% | 134 (26) |
| 0.20 | 200 (200) | 50 (41) | 99 | 99.7% | 133 (35) |
| 0.30 | 200 (199) | 77 (68) | 116 | 100% | 134 (55) |

- "B/B2 countries" counts countries supplying B or B2, as the caps do. It is
  what `B_COUNTRIES_MIN` counts.
- **Proposed floors, for the primary cohort only:** `N_MIN` 120, `C_MIN` 35,
  `B_COUNTRIES_MIN` 30.
- **The exploratory subject arms' population** is reported with its size,
  target and donor countries, and its largest donor-country share. It has no
  floor, because it makes no statement.
- **The confirmation envelope (frozen):** the primary cohort is analysed only
  if both concentration metrics (`concentration`, `envelope_check`) are within
  the largest values covered by the admitted calibration structures:
  - **target:** the largest number of rows sharing one target country, over
    n. Envelope: **16/194** (8.2%);
  - **donor:** the largest number of rows in which one country is B or B2,
    over n. Envelope: **14/139** (10.1%).

  Each is compared exactly as a fraction (a/b ≤ c/d as a·d ≤ c·b), with no
  tolerance. **The envelope is never retyped.** It is read from the
  calibration output's `envelope` field by `load_envelope`, which refuses
  unless the file's sha256 equals the frozen calibration hash. The registry
  record at stage 2 carries that field and hash as they are. A cohort outside either closes the experiment as **infeasible**
  and is not analysed. The check runs after confirmation stage B and donor
  assignment, before the seal and before any transplant.
- Rule 4 lowers eligibility by an amount nothing model-free can estimate
  (first-level fresh regions were 31% eligible under rules 1–3). **This
  experiment may close as infeasible even though the model-free population
  is large. That outcome is accepted, not designed around.**

## Calibration

**Model-free, frozen** (`scripts/gwbreadcrumb2_calibration.py`; output
`bench/gw-breadcrumb-2/calibration.modelfree.json`, `sha256:d4e259f1…`;
seeds 20261115 for structures and cases, 20261116 for thinning; R = 20,000
per case).

**Admitted structures: only cohorts the protocol would analyse**, meaning
those meeting the primary floors of 120 targets, 35 target countries and 30
B/B2 countries. All come from 60 seeded feasibility draws at each of
eligibility 0.10, 0.15 and 0.20, under the confirmation assignment rules.

- **Natural** (99 permitted draws): the median, the fewest targets, the
  fewest target countries, the most target-concentrated and the most
  donor-concentrated.
- **Constructed near the floor** (sixth review's recipe, fixed in code; 295
  permitted cohorts with n < 175):
  - each draw re-assigned with target caps 120, 140 and 160;
  - each draw's eligible set thinned per region at keep rates 0.35, 0.45 and
    0.55 from the thinning seed, then assigned with the cap of 200;
  - the same extremes taken.
- **Duplicates** are kept once, under the first name in sorted order. Two
  were dropped.

| Admitted structure | n | Target countries |
|---|---|---|
| constructed, fewest target countries (also fewest targets) | **120** | **35** |
| constructed, most donor-concentrated | 139 | 38 |
| constructed, most target-concentrated | 160 | 36 |
| natural, fewest targets | 175 | 36 |
| natural, fewest target countries | 194 | 35 |
| natural, median | 200 | 46 |
| natural, most donor-concentrated | 200 | 43 |

**Cases** (true mean exactly at the threshold; 1,064 cases):

- **Row noise:** normal, t(3), right-skewed and left-skewed (90/10
  mixtures, mean 0, variance 1).
- **Country-effect distribution:** normal or left-skewed. It applies to every
  country component.
- **Dependence**, as variance shares, not correlations between rows:
  - none;
  - target role 0.1 and 0.3;
  - donor roles 0.3;
  - cross-role 0.15 and 0.3 (one effect per country, entering every role);
  - all together with a fixed continent effect, at three fixed draws;
  - all together with a resampled continent effect, outside the estimand.

**Factor rule:** for each kind, the largest factor on the grid 1.00,
0.95, …, 0.50 whose **worst in-estimand point-estimate rate over every
admitted structure is at most 0.06**. If none passes, the result is `STOP`.

**Result: `PRIMARY_READY`.**

| Kind | Factor | Level | Worst in-estimand rate at that factor | Worst at factor 1.0 |
|---|---|---|---|---|
| weakening | **0.65** | 0.0325 | 0.0577 | 0.077 |
| direction | **0.85** | 0.0425 | 0.0589 | 0.067 |

**The factors.**

- Both are set by left-skewed country effects with a cross-role share of 0.3
  on the natural structure with the fewest target countries (35). The
  constructed n = 120 structures are not the binding ones.
- r7 had weakening at 0.70. Under the expanded cases its worst rate is
  **0.0604**, just over the limit and within Monte Carlo noise of it. By the
  owner's rule ("retain 0.70 only if it passes the expanded cases") and the
  frozen point-estimate criterion, the factor is 0.65.
- Direction keeps 0.85.

**Power of the primary, individual and joint** (normal noise; target-role
and cross-role shares 0.1 each; the two statistics correlated at ρ; true
means above the thresholds in per-target SD).

At ρ = 0.3:

| Structure | +0.3 / +0.3 | +0.4 / +0.4 | +0.5 / +0.5 |
|---|---|---|---|
| natural median (n 200, 46 target countries) | weakening 0.78, direction 0.69, **joint 0.57** | 0.95, 0.91, **0.87** | 1.00, 0.99, **0.99** |
| floor (n 120, 35 target countries) | 0.58, 0.50, **0.33** | 0.83, 0.76, **0.66** | 0.97, 0.93, **0.90** |

- At ρ = 0 and 0.6, the joint power at +0.4 / +0.4 is 0.87 and 0.89 at the
  median, and 0.65 and 0.71 at the floor.
- **80% joint power needs about +0.35 to +0.4 SD above both thresholds at
  the median cohort, and about +0.45 to +0.5 SD at the 120-target floor.**
- **In units, for weakening:** +0.45 SD is a true mean `D_rel` of about 0.28
  at SD 0.07 (GW-BREADCRUMB-1's single-layer SD), 0.32 at SD 0.15, and 0.36
  at SD 0.25. The SD of `Dir` is unknown.
- **A negative result therefore does not rule out modest effects**,
  especially for a cohort near the floor.
- The thresholds are not moved for power. These are models, not evidence.

**Remaining untested routes:**

- dependence beyond the shares simulated (above 0.3);
- reciprocal rows with negative covariance;
- a country touching every row;
- a dominant country;
- heavier skew than the 90/10 mixture.

See "Where the estimator can fail". The envelope keeps confirmation inside
the calibrated concentration range. It does not test dependence strength.

**Methods rejected by calibration, kept on record:**

- r5's two-way variance with separate target and donor clusterings;
- the two-way t at 0.05 for weakening;
- a restricted wild cluster bootstrap-t;
- r6 and r7's stage-5 development resampling, which placed clusters by row
  position (r6), then did not carry donor dependence and was mis-centred
  (r7, sixth review). It is removed.

## Stages

Each stage needs the owner's go-ahead. None is authorised by this document.

1. **Verification:** a narrowly scoped check that the code, tests,
   calibration output and this text agree. No redesign.
2. **Confirmation inventory and feasibility frozen**, model-free, recorded in
   the registry:
   - inventory and builder hashes;
   - the source, tokenizer and prior-population hashes above;
   - the cap, donor-rank and target-balance seeds; `TARGET_CAP` 200;
     `B_REUSE` 3; the 10% share;
   - the feasibility script hash; the candidate set; `GAP_MIN`;
   - the floors;
   - **the envelope (16/194, 14/139)**, copied from
     `calibration.modelfree.json`'s `envelope` field together with that
     file's sha256, and loaded at stage 6 by `load_envelope`.
3. **Decision procedure frozen**, recorded in the registry:
   - this document;
   - the bound, decision, scoring, feasibility and calibration code with
     their tests;
   - the calibration output and its hash;
   - the thresholds and gate;
   - **the primary factor record**,
     `{"weakening": {"1.0": 0.65}, "direction": {"1.0": 0.85}}`.

   Nothing in it changes after this point.
4. **Stage 0, runner qualification**, on development pairs:
   - every provenance cell for every donor kind and arm, plus a synthetic
     test of the identical-prefix rule;
   - a negative test for each refusal: head, P0 token, ` located in`,
     length;
   - readout determinism under every foreign plan;
   - the runner's assignment against the reference implementation;
   - the scoring code against the runner's records;
   - the spot-check executable against the runner.

   Its output is the **runner qualification record**: status and the runner
   executable's hash, which `decide_primary` requires. One runner executable
   and one spot-check executable are frozen and used in both later stages.
5. **Development** (descriptive only): every arm on the development cohort
   (`development_cohort`). Effects and variance shares are reported apart
   from the model-free results. Nothing is decided.
6. **Confirmation stage B:**
   - the capped admin2 inventory's baseline;
   - eligibility (rules 1–4);
   - primary target selection; primary and exploratory donor assignment;
   - the floors, then **the envelope check**.

   A failure of either closes the experiment as infeasible; no rescue.
7. **Seal**, recorded in the registry:
   - the cohorts and every donor;
   - every donor carrier hash at every layer and replaced position;
   - the donors' key/value row hashes there;
   - executables and scripts.
8. **Stage T:** every arm, every gate on every row. Each row records:
   - the carrier hash at every address;
   - the key/value row hash at every replaced position and layer;
   - the readout record.
9. **Admission** by one script. It re-verifies landing and provenance from
   the recorded hashes against the seal, not from the runner's pass flags.
   Then the **declared spot check**, then the registered report via
   `decide_primary` with the frozen factor record and the qualification
   record, in that order. Only a complete run admits evidence. An integrity
   failure in shared machinery (scoring, inference, admission, provenance)
   stops the experiment.

## Spot check, declared at the seal

The seal names spot-check targets chosen by hash rank, from both
populations. The frozen spot-check executable, sharing no code with the
runner, re-executes their T, T2 and K arms of every W-arm, and L26-in. It
records:

- firings;
- the carrier at every address;
- key/value provenance at the replaced positions;
- the next token, the logit hash and the log-normaliser.

It compares them with the run's rows. It is an independent application-level
reproduction on the same VINDEX3 library, not an independent implementation.
It decides nothing.

## Cost, roughly

| Population | Runs per target | Contents |
|---|---|---|
| Primary | about 13 | N, two identity runs, six foreign arms, four donor runs |
| Secondary | about 15 more | three identity runs, nine foreign arms, three donor runs |

About 2 seconds per run, measured in qualification: roughly 3 hours for 200
primary and about 133 secondary targets, plus stage B (about 1.9 hours) and
development.

## Not in scope

Attention blocking or masking; head interventions; an embedding-level
replacement; stripping administrative prefixes; W-path; free continuation;
other templates, relations or models.

## Settled by the owner (2026-11-15)

**Science:**

- W-in is the sole confirmatory intervention: the same-country gate,
  weakening `D_rel` > 0.25, then the B2 crossover `Dir` > 0.5 nat;
- W-subject, W-sclamp and W-comb are exploratory and descriptive only;
- the thresholds are not moved for power.

**Population:**

- GeoNames admin2, disjoint, original names; 20 per country; at most 200
  primary targets, country-balanced;
- primary floors 120 / 35 / 30;
- the concentration envelope, to be frozen at stage 2 from the calibration
  output.

**Inference:**

- one country namespace, multiple membership, role-aware degrees of freedom;
- estimand conditional on the cohort's continents;
- factors 0.65 / 0.85 from the model-free calibration on natural and
  constructed cohorts;
- the guarantee is stated as simulated size ≤ 0.06 in the admitted cases;
- the decision fails closed;
- no stage 5;
- development is descriptive, and its variance shares are never a gate.

**Reporting:**

- behavioural redirection (B and B2) beside every directed reading;
- exploratory arms with nominal bounds, labelled donor-confounded;
- joint power and its limits near n = 120 stated in advance.

**Not authorised:** freezing, registration, development runs or confirmation
runs, each of which needs a separate go-ahead.
