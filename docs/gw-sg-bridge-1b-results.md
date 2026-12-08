# GW-SG-BRIDGE-1B — result

**Status:** CLOSED — all three gates pass on validation and on test.
**Sealed:** 2026-11-14T13:49:01Z. **Replayed and adjudicated:** 2026-11-14.
**Protocol:** [gw-sg-bridge-1b.md](gw-sg-bridge-1b.md), unchanged since the seal.
**Scope:** Gemma 3 4B; relations capital and language; canonical and question
templates; 15 held-out subjects per split. Nothing here generalises beyond
that surface.

On this surface, replacing the last-position carrier entering L24 with the
same country's carrier under the other relation switches the answer to that
relation; replacing it with another country's carrier under the same relation
leaves the answer in place; and a carrier from another country and the other
relation yields the other relation's answer for the original country.

## Gates

| Gate | Hypothesis | Validation | Test | Verdict |
|---|---|---|---|---|
| G-R | Relation transfer | pass | pass | **pass** |
| G-E | Entity preservation | pass | pass | **pass** |
| G-X | Composition | pass | pass | **pass** |

Validity: G0 identity replay was bit-exact on all 120 rows before any transfer
arm ran. G1 was valid on both splits: the permuted carrier produced neither
the true other-relation answer nor the donor subject's on any eligible row
(point 0.000, upper bound 0.000).

## Contrasts

Rate differences over shared eligible rows. The bound is the simultaneous
one-sided 95% lower bound, the less favourable of the target-subject and
donor-subject bootstraps.

| Contrast | Bar | Validation point | Validation bound | Test point | Test bound |
|---|---:|---:|---:|---:|---:|
| C-R `rel`(R) − `rel`(E) | > 0.20 | 0.978 | 0.940 | 1.000 | 1.000 † |
| C-E1 `own`(E) − `own`(X) | > 0.20 | 0.870 | 0.761 | 0.814 | 0.696 |
| C-E2 `own`(E) − `ent`(E) | > 0 | 0.788 | 0.578 | 0.796 | 0.677 |
| C-X1 `rel`(X) − `rel`(E) | > 0.20 | 0.761 | 0.615 | 0.767 | 0.644 |
| C-X2 `rel`(X) − `cross`(X) | > 0 | 0.688 | 0.454 | 0.756 | 0.619 |

† Degenerate: every eligible test row transferred, so the bootstrap has no
variance and the bound is the point estimate, as the protocol registers.

Eligible rows per contrast were 43 to 52 of 54 to 58, as tabulated in the
protocol before the seal. No bootstrap draw was redrawn.

## By relation

Descriptive, as registered. Each relation is the target relation of its rows.

| Contrast | Validation capital | Validation language | Test capital | Test language |
|---|---:|---:|---:|---:|
| C-R | 0.952 | 1.000 | 1.000 | 1.000 |
| C-E1 | 0.810 | 0.920 | 0.682 | 0.952 |
| C-E2 | 0.792 | 0.786 | 0.714 | 0.905 |
| C-X1 | 0.810 | 0.720 | 0.773 | 0.762 |
| C-X2 | 0.696 | 0.680 | 0.727 | 0.783 |

No gate is carried by one direction alone. Entity preservation is weaker for
capital targets than for language targets on test.

## Label rates

On the all-distinct scoring set, over each arm's eligible rows.

| Arm | Split | `own` | `rel` | `ent` | `cross` | Rows |
|---|---|---:|---:|---:|---:|---:|
| R relation transfer | validation | 0.000 | 0.979 | 0.000 | 0.000 | 48 |
| R relation transfer | test | 0.000 | 1.000 | 0.000 | 0.000 | 47 |
| E entity transfer | validation | 0.857 | 0.000 | 0.082 | 0.000 | 49 |
| E entity transfer | test | 0.826 | 0.000 | 0.043 | 0.000 | 46 |
| X cross transfer | validation | 0.000 | 0.750 | 0.000 | 0.062 | 48 |
| X cross transfer | test | 0.000 | 0.778 | 0.000 | 0.022 | 45 |
| P permuted | validation | 0.000 | 0.000 | 0.000 | 0.000 | 51 |
| P permuted | test | 0.000 | 0.000 | 0.000 | 0.000 | 50 |
| Z zero | validation | 0.000 | 0.000 | 0.000 | 0.000 | 51 |
| Z zero | test | 0.000 | 0.000 | 0.000 | 0.000 | 50 |

Three things the rates show beyond the gates:

- Relation transfer is near total (0.98 and 1.00), above SG's 62% answer
  transfer on its own corpus and templates.
- Under another subject's carrier the target's answer survives on 83% to 86%
  of rows, and the donor subject's answer appears on 4% to 8%. The carrier is
  not free of subject content.
- The crossed carrier gives the composed answer on 75% to 78% of rows, about
  20 points below relation transfer alone. Composition holds but is lossy.

Secondary contrasts against the permuted carrier: `rel`(R) − `rel`(P) 0.981
and 0.981; `own`(E) − `own`(P) 0.865 and 0.837; `rel`(X) − `rel`(P) 0.750 and
0.778 (validation, test).

## Registered reading

G-R and G-E pass, so the first row of the protocol's table applies:

> Consistent with the carrier holding the relation choice while natural KV
> keeps the entity, on this surface.

G-X also passes, so that row's successor is authorised: an operator-derived or
cached relation-state construction experiment, then progressive removal of
natural-state dependencies.

What this does not show, as registered:

- It is not a cheap graph walk. Every arm kept the target's natural prefix and
  KV, recomputed L24 attention from them, ran every later layer and needed a
  complete natural run of the donor prompt.
- It is not general semantic transfer. Two relations, two templates, one
  model, 15 subjects per split.
- With two relations, the other relation is the only alternative answer.
  Transfer is distinguished from a nonspecific flip by arm E as comparator and
  by the permuted and zero arms, which produced no candidate answer at all.
- It does not re-test GW-STATE-1's result, which supplied head values directly
  and scored the H1 contrast. The two are compatible: here L24 attention was
  recomputed and the answer was scored.
- The SG arc did not replicate on Gemma 3 12B. This result says nothing about
  12B.

## Relation to the two lines

SG's claim was that a relation-control state entering L24 gates a
relation-neutral entity read. GW's open question was what the carrier that
its cheap constructions failed to reproduce actually holds. On one metric and
one executor, the carrier's answer-relevant content on this surface is mostly
the relation choice, and the entity comes from the target's own context. The
4% to 8% leak under arm E and the 20-point loss under arm X are the measured
size of what that summary leaves out.

## Integrity record

| Item | sha256 |
|---|---|
| Sealed protocol | `93b502f0ed56ea323c08f71dd0733aebfec2056ef64815caa53cbeff5b0f7b7b` |
| Protocol document | `aa305d84ff8529fbc6d99a2702ffc3b732293f8d0e042ad333db78d117ff5ca5` |
| Runner executable | `58b0d0dda87cda38b88978624afd4b45184a47285b848d232dc2441e16fcda46` |
| Replay rows `outcomes.jsonl` | `2f0e5f510dcfa9e0a22aff2c7205e1b7dea9a522895d8a6156946b920678d6eb` |
| Replay manifest | `eed8e2bfe39d7cced5abd15f9fe7f8c0ea5f0e113a9edddfe5319b827c928e82` |
| Adjudication | `b13c594b793495aadab41656304e012d9e97da69236feb9a5729d24778717a69` |

- One replay was run. It completed; there was no failed or partial attempt.
- The replay reproduced the bound census bit for bit on all 120 natural runs
  before any intervention.
- The adjudication was produced once, by `scripts/gwsgbridge1_report.py`,
  which verified the seal, the bound scripts and parameters, the replay
  manifest and every row before scoring.
- The sealed hash was recorded in the experiment registry
  (`gw-sg-bridge-1b`) before the replay started.
- Scoring, the margin and the population were not changed after the seal.

The adjudication, replay manifest and census manifest are kept beside the
sealed protocol in `bench/gw-sg-bridge-1/`. The raw replay rows (2.3 MB) are
in the worktree's ignored `output/gw-sg-bridge-1/replay-1b/` and are not yet
archived.

## Known limits of the evidence chain

Declared before the seal and unchanged: weight segments are bound by the plan
and by bit-exact census reproduction, not by a hash of their bytes; the
document path and executable hash inside the sealed file are protected by the
externally recorded sealed hash. Three optional hardening changes suggested by
the last pre-seal audit were not applied, so that the sealed code was exactly
the audited code.
