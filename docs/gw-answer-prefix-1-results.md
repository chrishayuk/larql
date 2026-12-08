# GW-ANSWER-PREFIX-1 — results

**Outcome:** S1 holds. S2, S3, S4 and S5 are not shown. After ` located in`,
the output head ranks a region's own country first for 59% of held-out
regions, and it does so equally whichever relation word the prompt had.
**Date:** 2026-11-14. **Protocol:** [gw-answer-prefix-1.md](gw-answer-prefix-1.md),
unchanged since the freeze. Thresholds, population and reading rules are as
registered.
**Kind:** observation only. Nothing here is causal.

## What ran

1,512 rows over all 216 held-out regions (47 countries): one natural run
each, and the country, capital and topic prompts under ` located in` and
under ` known for`. One attempt, complete, admitted by the frozen script.
An earlier launch was stopped before it observed anything; see
`bench/gw-answer-prefix-1/launch-log.md`.

| Identity | Value |
|---|---|
| Freeze index | `bench/gw-answer-prefix-1/freeze.json`, `sha256:a3aaa4d4…1f20` |
| Run manifest | `sha256:fffe8248…787e` |
| Plan | `sha256:f8f24893…5ddf`, the plan stage D ran |
| Report | `bench/gw-answer-prefix-1/report.json`, `sha256:4a7175a1…45b6` |

## Registered statements

`hit` is "the region's own country ranks first among the 56 candidate
countries" under the country prompt, at the last layer. Bounds are one-sided
95%, resampling countries. A statement holds when its bound exceeds 0.20.

| ID | Statement | Value | Bound | Holds |
|---|---|---|---|---|
| S1 | After the prefix, the own country is readable beyond a constant answer | `hit` 0.588; over constant 0.495 | 0.287 | **yes** |
| S2 | Before generation, the reading depends on the relation word | 0.120 | 0.011 | no |
| S3 | After the prefix, the reading depends on the relation word | −0.056 | −0.131 | no |
| S4 | The reading rises along the prefix | −0.102 | −0.209 | no |
| S5 | After two forced tokens, the reading is higher under the prefix than the alternative | −0.069 | −0.139 | no |

With the largest country (United States, 20 regions) left out, every
statement comes out the same way; S1's bound is 0.464.

"No" means not shown. For S3, S4 and S5 the point estimates are negative, so
the data lean against them and do not merely fall short.

## The reading by position

Share of 216 regions whose own country ranks first, last layer.

| Position | Country prompt | Capital prompt | Topic prompt | Country − capital |
|---|---|---|---|---|
| P0, ` is` | 0.690 | 0.569 | 0.366 | 0.120 |
| P1, ` located` | 0.356 | 0.056 | 0.204 | 0.301 |
| P2, ` in` | 0.588 | 0.644 | 0.667 | −0.056 |
| P1, ` known` | 0.347 | 0.440 | 0.449 | −0.093 |
| P2, ` for` | 0.657 | 0.648 | 0.583 | 0.009 |

The country is the model's actual next token for no region at P0 and for
4.6% after ` located in`. The forced choice is among candidates, as the
protocol says.

## What the registered reading rules give

**S1 holds, S3 does not.** By the protocol's table: after ` located in` the
reading is conditioned on the region and not shown to be conditioned on the
prompt's relation word. The protocol leaves open whether that is the prefix
posing the question or a region-to-country association already present, and
points to the change in `cross`. That change is small: the capital-prompt
reading goes from 0.569 at P0 to 0.644 at P2 (+0.074, bound 0.011).

**S2 is not shown**, as the development half suggested: 0.120 here, 0.153
there.

**S4 is not shown, and the reading falls.** 0.690 before the prefix, 0.588
after. The protocol warned S4 was close to out of reach. It did not predict
a fall.

**S5 is not shown.** After two forced tokens the reading under ` known for`
(0.657) is not lower than under ` located in` (0.588).

## Reported with no statement attached

These carry no registered statement and no decision.

- **The relation word matters most at ` located`, and not at ` in`.** At P1
  the country reading is 0.356 under the country prompt and 0.056 under the
  capital prompt. At P2 the three prompts read alike (0.59, 0.64, 0.67). The
  topic prompt's reading rises from 0.366 at P0 to 0.667 at P2. One reading
  of that: by ` in`, the prompts have converged on the same question. This
  is a description of point values, with no bound on the P1 contrast.
- **Ordinary-word candidates dominate the reading inside the prefix.** At P1
  under the country prompt, ` North` is the top candidate for 137 of 216
  regions. At P2, ` Central` is top for 51 and ` North` for 38. The protocol
  disclosed this risk. It means `hit` at P1 and P2 is depressed by the head
  preparing a direction word, so the fall in S4 is partly the instrument.
  Under ` known for` the top candidates at P2 are spread (` New` 20,
  ` China` 19, ` Russia` 15).
- **Regions that naturally say ` located in` are the ones whose country is
  already readable.** 116 of 216 begin that way. Their reading is 0.931 at
  P0 and 0.845 at P2. For the other 100 it is 0.410 and 0.290. The split
  selected nothing. It does show that forcing the prefix on a region that
  would not take it does not produce the reading.
- **The seat.** Under the capital prompt the seat's own reading in the seat
  set is 0.565 at P0, 0.333 after ` located in` and 0.139 after ` known
  for`.
- **By layer, at P0.** The country reading stays under 0.37 through layer
  23, steps to 0.50 at layer 24 and ends at 0.69. Country − capital is 0.19
  to 0.26 over layers 16 to 23, turns negative at layer 24 (−0.16) and
  recovers to 0.12 by the last layer. These apply the final head to
  intermediate states and are a profile only.
- **By layer, at P2.** The country reading is near 0.01 at layer 23 and 0.59
  at layer 24. Country − capital is within 0.12 of zero at every layer.

## What was and was not established

Established, on this template, prefix and pool, through the output head:

- After the shared words ` located in`, the state at ` in` exposes the
  region's own country for most regions, well beyond a constant answer.
- That reading is not shown to depend on whether the prompt asked for the
  country, the capital or a topic.
- It is not higher than before the prefix, and not higher than after a
  different two-token opening.

Not established:

- That the state at ` in` matters for what the model goes on to say. No
  intervention was made.
- That the relation is absent at ` in`. The head there is preparing the next
  word, often a direction, and a reading that fails is not information that
  is absent.
- Anything about other templates, relations or prefixes.
- Which of "computed along the path", "resolved before generation" and
  "query held, answer fetched later" is right. The readings are compatible
  with the country being accessible from the last prompt token onward and
  staying accessible; they do not show it is carried by the prefix
  positions.

## What this gives GW-BREADCRUMB-1

Nothing is fixed here; that draft stays a draft.

- **No relation-specific target at P2.** The relation-donor arm would have
  little to move at ` in` on this surface, because the three prompts already
  read alike there.
- **The entity is the live question at P2.** A transplant of another
  region's state at ` in`, with a same-country donor as control, tests
  whether the country readable there is used.
- **P1 is where the relation word shows**, descriptively. If a relation arm
  is wanted, ` located` is the position this run points at, subject to the
  ordinary-word confound above.
- **Layer 24 is where both readings step up**, at P0 and at P2. That is
  consistent with the address GW-SG-BRIDGE-1B used (layer 23, read after it)
  and is not evidence for it.
- **The natural-opening split matters for any cohort.** A causal experiment
  that forces ` located in` should expect two different populations.

## Raw evidence archive

The run's observations, manifest and log are archived in the experiment
registry under run `RUN-20261114-193536-01176` of `gw-answer-prefix-1`:
`gw-answer-prefix-1-readout.tar.zst` (`sha256:5f7aa7ff…a2f1`, artifact 2449)
and its checksum list (artifact 2450). The per-file checksums are also in
`bench/gw-answer-prefix-1/readout-raw-outputs.sha256`. The archive was
unpacked and checked against them before upload. It has not been downloaded
back and re-checked.

## Files

`bench/gw-answer-prefix-1/report.json`, `bench/gw-answer-prefix-1/freeze.json`,
`bench/gw-answer-prefix-1/protocol.json`,
`bench/gw-answer-prefix-1/launch-log.md`; raw rows in the ignored
`output/gw-answer-prefix-1/readout/attempt-01/` (archived as above).
