# GW-ANSWER-PATH-1, rung 1 — results

**Outcome:** no registered statement. Under the frozen rule no template has a
path that enough development regions share, so stage R had nothing to force
and was not run. The held-out half has never been put to the model.
**Date:** 2026-11-14. **Protocol:** [gw-answer-path-1-rung1.md](gw-answer-path-1-rung1.md),
unchanged since the freeze.
**What this is not:** it is not evidence for or against any of accounts A, B
or C. The readout was never taken.

## What ran

Stage D only: 864 unmodified greedy continuations (216 development regions,
two relations, two templates, 12 tokens each), one attempt, complete,
admitted by the frozen script.

| Identity | Value |
|---|---|
| Freeze index | `bench/gw-answer-path-1/freeze.json`, `sha256:a382a035…3321` |
| Discovery manifest | `sha256:61d2965a…0e8e` |
| Observations | `sha256:08c2152d…bf08` |
| Plan | `sha256:f8f24893…5ddf` |
| Paths | `bench/gw-answer-path-1/paths.json`, `sha256:c9ce32d2…0241` |

## The path rule's outcome

A template is path-eligible when its modal path, the exact token sequence
before the first accepted answer token, is followed by at least 20% of
development regions.

| Template | Answer first | Answer within 6 path tokens | Distinct paths | Modal path | Modal share | Eligible |
|---|---|---|---|---|---|---|
| seat, statement | 83 | 87 | 4 | ` the city of` | 0.5% (1) | no |
| seat, question | 81 | 100 | 16 | ` The capital of` | 1.4% (3) | no |
| country, statement | 0 | 99 | 42 | ` located in` | 5.1% (11) | no |
| country, question | 9 | 68 | 59 | ` The` | 0.5% (1) | no |

The largest share is 5.1%, against a floor of 20%.

## Why, descriptively

These are counts over the development continuations
(`bench/gw-answer-path-1/discovery-descriptive.json`). They are not part of
the protocol and carry no statement.

- **The seat relation mostly has no path.** About 38% of regions give the
  seat as the first token. Most of the rest never give it within reach
  (129 and 116 of 216).
- **The country statement template has a shared opening and no shared
  path.** 123 of 216 continuations (57%) begin ` located in`. What follows
  varies: ` located in the heart of`, ` located in southeastern`,
  ` located in the northern part of`. The rule counts the whole sequence up
  to the answer, so these are 42 different paths.
- **The question templates restate the question with the region's name**
  (` The capital of Monagas is`), so every region's path is its own.
- 117 of 216 country-statement continuations never reach the country within
  six path tokens. Some describe the region as a country (`a small, isolated
  island nation`), which is the confusion GW-SG-CONSTRUCT-2's census also
  met.

## What was and was not established

- Established: on this pool and these four templates, natural continuations
  do not share an exact token path to the answer. The protocol's surface
  does not exist as defined.
- Not established: anything about where answer evidence is readable. No
  forced run was made and no reading was taken.
- The 20% floor, the exact-path rule and the six-token reach were fixed
  before the run and are not revisited here.

## What a successor could use

The one shared structure seen is a **prefix**, not a path: ` located in` on
the country statement template, in 57% of development regions. A successor
could read at fixed positions of a shared prefix, without requiring the
answer to follow at a fixed position. That is a different protocol with its
own freeze. It would be designed from the development half, which is what
that half is for, and run on the held-out half, which is unopened.

Such a design would have to settle, before any held-out run: that the
position after a prefix is not an emitting position for most regions (the
natural next token is often ` the` or a direction word); whether one
template and one relation is enough to say anything; and that the reading
at ` in` is compared with the same position under the other relation's
word, where ` located in` is a less natural continuation.

## Raw evidence archive

Stage D's observations, manifest and log are archived in the experiment
registry under run `RUN-20261114-193534-01174` of `gw-answer-path-1-rung1`:
`gw-answer-path-1-discovery.tar.zst` (`sha256:2eab41a8…ea03`, artifact 2447)
and its checksum list (artifact 2448). The per-file checksums are also in
`bench/gw-answer-path-1/discovery-raw-outputs.sha256`. The archive was
unpacked and checked against them before upload. It has not been downloaded
back and re-checked.

## Files

`bench/gw-answer-path-1/paths.json`,
`bench/gw-answer-path-1/discovery-descriptive.json`; raw rows in the ignored
`output/gw-answer-path-1/discovery/attempt-01/` (archived as above).
