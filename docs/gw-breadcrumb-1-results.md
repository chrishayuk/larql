# GW-BREADCRUMB-1 — results

**Outcome:** S-in at layer 26, the primary statement, is **not shown**. Both
control gates hold. No donor-specific answer redirection: under every
transfer arm, at layers 20, 23 and 26, the model named the target's own
country at the answer position for **81 of 81** targets and the donor's
country for **0 of 81**.
**Date:** 2026-11-14 to 2026-11-15. **Protocol:**
[gw-breadcrumb-1-protocol.md](gw-breadcrumb-1-protocol.md), unchanged since
the freeze. Cohort, donors, carrier hashes, executable and report script are
as sealed.
**Kind:** causal. One carrier replaced per run.

The transplanted carrier did carry the donor's country. Read through the
output head on its own, the injected layer-26 vector at ` in` ranks the
donor's country first for 96% of targets, and it changed the logits at the
answer position in every row. It did not change the answer.

## What ran

Gemma 3 4B on the larql VINDEX3 executor, CPU production backend. Stage T:
81 targets, each with the natural run, two identity runs and four transfer
arms at three layers, each arm as a teacher-forced run and a free run. One
attempt, complete, admitted by the registered script.

| Identity | Value |
|---|---|
| Sealed protocol | `bench/gw-breadcrumb-1/sealed-protocol.json`, `sha256:5ce614d0…f8bb` |
| Stage-B freeze | `bench/gw-breadcrumb-1/stage-b-freeze.json`, `sha256:82c7f610…9eb3` |
| Executable | `sha256:a9a5a923…c36c` (the sealed one) |
| Plan | `sha256:f8f24893…5ddf` |
| Run manifest | `output/gw-breadcrumb-1/transplant/attempt-01/manifest.json`, `sha256:179cc5e0…d5c2`, status `complete` |
| Outcome rows | `sha256:5645a12e…0aab` |
| Report script | `scripts/gwbreadcrumb1_report.py`, `sha256:476579c2…9290`, as registered |
| Report | `bench/gw-breadcrumb-1/report.json`, `sha256:c9a2e6ae…26fb` |

The run was suspended once, 00:23:21 to 00:44:13 UTC, with SIGSTOP and then
SIGCONT on the same process, for another session's timing window. No target
was re-run. See `bench/gw-breadcrumb-1/launch-log.md`.

## Three claims, kept apart

| Claim | Evidence | Status |
|---|---|---|
| Carrier transplantation was executed correctly | Runner gates (baseline reproduction, identity before any transfer arm, equal coordinates, landing) passed on every row; admission passed; the declared spot check reproduced 60 of 60 transplants and the extra check 36 of 36 | **Yes** |
| Transplantation had a measurable effect | The injected carrier reads as the donor's country; logits at the answer position changed in every row | **Yes**, descriptive |
| Transplantation redirected the later answer | Donor outcomes at the answer position | **No: 0/81** in every transfer arm at L20, L23 and L26 |

Only the third row carries registered statements. The second row is
description, with no statement attached.

## Execution integrity

**Runner gates.** The runner stops the stage on any failure and writes no
manifest. All 194 unmodified runs matched the sealed baseline; identity
reproduced the natural run bit for bit for all 81 targets at every layer and
position before any transfer arm ran; every intervened run had exactly one
firing at the declared address and a captured carrier bit-equal to the
injected vector.

**Admission**, by `verify_bindings`, `admit` and `check_natural`, before any
statistic: every file bound by the stage-B freeze unchanged; manifest
complete, made under this seal by the sealed executable and plan; row hashes
match the manifest; 81 rows in sealed order, each complete and using only
sealed carriers; 194 unmodified rows equal to the baseline. First complete
attempt `attempt-01`; no incomplete or later attempts.

**Spot check.** A second executable, `gwbreadcrumb1_spotcheck`
(`sha256:e965bf5b…a7e2`), shares no code with the runner and re-executes
teacher-forced transplants, recording the firings and the carrier found at
the address. It is an independent application-level reproduction on the
same VINDEX3 library, not an independent implementation. It decides nothing.

| Check | Targets | Transplants | Agreement |
|---|---|---|---|
| Declared before stage T (write-up v3), chosen by hash rank | ZW.05, ZW.04, UZ.15, CZ.78, ET.53 | 60 | 60/60 |
| Undeclared extra, sealed positions 1, 41, 81, fixed before any outcome was read | EC.22, VE.12, FR.75 | 36 | 36/36 |

Each transplant was compared on nine points: donor; injected hash equal to
the sealed carrier hash and to the runner's; carrier at the address
bit-equal to the injected vector; one write at the address; one firing, of
kind replace, at the declared layer and position; position; answer
position; next token; next-token logit hash
(`bench/gw-breadcrumb-1/spotcheck-compare.py`).

The extra check ran first, at 00:52 UTC, because the declaration was not in
the working session's context at the time. Its first comparison omitted the
logit hash. That was added from the files afterwards and all 36 match. The
declared check was then run at 09:14 UTC with the owner's approval. Both are
recorded in the launch log.

## Registered statements

`R(arm)` is 1 when the teacher-forced outcome at the answer position is the
donor's country. `DELTA` 0.20, `K_FLOOR` 0.70. Bounds are the registered
one-sided 95% two-way cluster-robust bound over 50 target countries and 45
donor countries.

**Layer 26, primary.**

| ID | Statement | Value | Bound | Holds |
|---|---|---|---|---|
| G1-in | A same-country transplant at ` in` mostly leaves the answer | K-in target share 1.000 | — | **yes** |
| G1-0 | The same at ` is` | K-0 target share 1.000 | — | **yes** |
| **S-in** | **The country named later follows the carrier at ` in`** | R(T-in) − R(K-in) = 0.000 | 0.000 | **no** |
| S-0 | It follows the carrier at ` is` | 0.000 | 0.000 | no |
| P | The donor-specific effect is larger at the later address | 0.000 | 0.000 | no |
| P′ | It is larger at the earlier address | 0.000 | 0.000 | no |

**Layer 23, secondary.** The same six, with the same values: G1-in@23 and
G1-0@23 hold (1.000); S-in@23, S-0@23, P@23 and P′@23 are not shown, each
with contrast 0.000 and bound 0.000.

**Layer 20, descriptive.** No statement is read. Every contrast is 0.000.

The three diagnostic bootstraps are 0.000 for every statement. No statement
is fragile. Every sensitivity subset registered in the report gives the same
statements: without the largest donor country (Japan, 5 of 81 rows; 76
remaining), by donor stratum (exposed 39, pool 22, fresh 20), and on paths
made only of generic tokens (61).

"Not shown" here is not a near-miss. Every transfer arm produced no donor
outcome at all, so the contrasts are zero with zero variance.

## Outcomes at the answer position

Share of 81 targets, teacher-forced readout. Identical at all three layers.

| Arm | Target | Donor | Other country | None |
|---|---|---|---|---|
| N | 1.000 | 0 | 0 | 0 |
| I-in, I-0 | 1.000 | 0 | 0 | 0 |
| T-in | 1.000 | 0 | 0 | 0 |
| K-in | 1.000 | 0 | 0 | 0 |
| T-0 | 1.000 | 0 | 0 | 0 |
| K-0 | 1.000 | 0 | 0 | 0 |

The target's country was ranked first among candidate countries in every
row of every arm. Same-country damage and country-specific loss are zero at
both addresses and all layers.

## What the registered reading rules give

At layer 26, S-in and S-0 are both not shown. The protocol's reading is:
"Not shown. Not evidence that ` in` carries nothing, nor that the addresses
behave alike: seven layers remain above the transplant, and the cohort
detects large effects only."

Layer 26 against layer 23 has no reading to give, since neither redirects.

That reading stands. Descriptively, the null is complete rather than a
shortfall against the margin: **none of the 972 teacher-forced transfer runs
(81 targets × 4 arms × 3 layers) named the donor's country**, including all
648 at the registered layers 26 and 23.

## Reported with no statement attached

These are descriptions computed from the admitted rows. They decide nothing.

**The injected carrier carries the donor's country.** The runner reads each
injected vector through the final head over the candidate countries. Share
of targets where the donor's own country ranks first:

| Layer | T-in | K-in | T-0 | K-0 |
|---|---|---|---|---|
| 26 | 0.963 | 0.914 | 0.778 | 0.704 |
| 23 | 0.012 | 0.000 | 0.111 | 0.062 |
| 20 | 0.099 | 0.111 | 0.099 | 0.123 |

Under K arms the donor's country is the target's own. At layer 26 the
country is readable from the injected state; at layers 20 and 23 it mostly
is not, which matches the layer profile that chose layer 26.

**The transplant moved the logits, toward the donor, by little.** At the
answer position, over the candidate countries:

- No row in any arm at any layer has logits identical to its paired arm.
  Median of the largest candidate-logit change, T-in against K-in: 1.18 at
  layer 26, 0.65 at 23, 0.58 at 20. T-0 against K-0: 0.17, 0.18, 0.20.
- Under T-in the donor's country rises in rank against K-in for 78 of 81
  targets at layer 26 (73 at 23, 67 at 20). Median donor rank 46 under
  T-in, 61 under K-in. At ` is` the T-0 donor rank is better than K-0's for
  only 25 of 81.
- The target-over-donor logit margin: median 21.3 under K-in, 19.3 under
  T-in at layer 26. The smallest margin under T-in is 9.5. No row came near
  a flip.

So the donor's information reaches the answer position from ` in`, in the
expected direction, and is outweighed by roughly 20 logits.

**Free continuation**, registered as a secondary readout with no statement.
First candidate country token in the greedy continuation, layer 26:

| Arm | Target | Donor | Other | None |
|---|---|---|---|---|
| T-in | 0.963 | 0.012 | 0.012 | 0.012 |
| K-in | 0.988 | 0 | 0 | 0.012 |
| T-0 | 0.988 | 0 | 0 | 0.012 |
| K-0 | 1.000 | 0 | 0 | 0 |

The one donor row (EC.23, donor country Indonesia) is the replaced
position's own first token, which the protocol notes is produced from the
donor's state. Counting from the token after it, no free continuation at
any layer names the donor's country. Layers 23 and 20 are similar (target
0.95 to 1.00, donor 0).

## What was and was not established

Established, on this template, prefix and cohort, under these interventions:

- Replacing the FFN carrier at ` in` or at ` is`, at layer 20, 23 or 26,
  with a different-country donor's carrier never redirected the later
  factual answer, while every visible token stayed the target's.
- At layer 26 the replaced state was one from which the donor's country is
  readable, and the replacement did change the answer position's logits
  toward the donor, by about two logits against a margin of about twenty.
- Answer information readable at a position is, here, not sufficient to
  determine the answer named at a later position.

Not established:

- That ` in` carries nothing the answer uses. Seven layers run above layer
  26 at the replaced position, and the protocol registered the null as weak
  for that reason.
- Where the later positions take the target's country from. The protocol
  names the open routes: the target's prompt tokens, which every later
  position can attend to at every layer; the replaced position's own keys
  and values at layers up to and including the transplant layer, which stay
  the target's (at 24 to 26 the target's country is already readable
  there); and recomputation above the transplant layer. Nothing here
  separates them.
- That breadcrumbs do not exist. The claim is about this carrier, these
  addresses, this surface.
- Anything about other templates, relations, prefixes, layers or models.

## Raw evidence archive

Archived in the experiment registry, each archive unpacked locally and
checked file by file against its checksum list before upload. The registry
reported the same sha256 for every upload. Nothing has been downloaded back
and re-checked.

| Run | Contents | Archive | Checksum list |
|---|---|---|---|
| `RUN-20261115-091952-01178` | stage B baseline and qualification: manifests, rows, logs | `gw-breadcrumb-1-baseline.tar.zst`, `sha256:d800c4c3…9e12`, artifact 2451 | artifact 2452 |
| `RUN-20261115-091954-01180` | stage T: manifest, natural and outcome rows, log, launch log as of 09:19 UTC | `gw-breadcrumb-1-transplant.tar.zst`, `sha256:e20f01b2…64d3`, artifact 2453 | artifact 2454 |
| `RUN-20261115-091958-01182` | both spot checks' rows, the spot-check source and the comparison script | `gw-breadcrumb-1-spotcheck.tar.zst`, `sha256:2fcbc99d…9576`, artifact 2455 | artifact 2456 |

The per-file checksums are also in `bench/gw-breadcrumb-1/raw-outputs.sha256`.

## Files

`bench/gw-breadcrumb-1/report.json`, `bench/gw-breadcrumb-1/sealed-protocol.json`,
`bench/gw-breadcrumb-1/stage-b-freeze.json`, `bench/gw-breadcrumb-1/launch-log.md`,
`bench/gw-breadcrumb-1/spotcheck-compare.py`,
`bench/gw-breadcrumb-1/raw-outputs.sha256`; raw rows in the ignored
`output/gw-breadcrumb-1/` (archived as above).
