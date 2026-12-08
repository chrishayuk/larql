# GW-ANSWER-PREFIX-1 — observational protocol

**Status:** protocol text. Frozen before any held-out run; results, when they
exist, are in [gw-answer-prefix-1-results.md](gw-answer-prefix-1-results.md).
This file is not edited after the freeze.
**Kind:** observation only. Unmodified execution with teacher forcing. No
carrier replacement, no head intervention, no attention masking, nothing
zeroed, scaled or substituted.
**Scope:** Gemma 3 4B on the larql VINDEX3 executor, CPU production backend;
sub-national regions; one prompt template; one two-token prefix.
**Successor to:** [GW-ANSWER-PATH-1 rung 1](gw-answer-path-1-rung1.md), which
closed with no statement
([results](gw-answer-path-1-rung1-results.md)). This is a separate protocol
with its own freeze and registry entry. It revisits none of that protocol's
rules.
**Claim boundary:** whether, at positions that hold the same generated
tokens for every region, the model's own output head exposes that region's
country, and whether that depends on the relation word in the prompt. Not
what the model has computed, not what is necessary, not construction.

## Question

GW-ANSWER-PATH-1's development half found no shared path to the answer and
one shared **opening**: 123 of 216 continuations of `The country of {region}
is` begin ` located in`. What follows differs by region.

So the tokens ` located` and ` in` are the same for most regions, and the
answer is not. This protocol asks what the output head reads at those two
positions:

1. Is the region's own country readable there, beyond a constant answer?
2. Is it readable more under the prompt that asks for the country than under
   the same prompt asking for the capital?
3. Is it more readable there than at the last prompt token?
4. Does that depend on these two words, or only on being two tokens further
   on?

The answer is **not** required to follow the prefix. For most regions it
does not: the natural next token is often ` the` or a direction word.

## What a reading means, and does not

The readout is the model's own output head applied to the state at a
position. Nothing is fitted.

- A positive reading shows the country is accessible through the output
  head there. It does not show the country was computed there, or earlier,
  or that the position is needed for anything.
- **A negative reading does not show the information is absent.** At these
  positions the head is producing the next word of a phrase.
- The reading is a forced choice among candidate countries. It is not the
  model's next token. The full-vocabulary rank is recorded beside it.
- That the same tokens sit on different hidden states for different regions
  is true of any transformer and is not the finding. The finding would be
  that the difference is readable as the region's country, and how that
  depends on the relation word and the prefix words.

Whether those states are **causally** relevant is not addressed. That is
[GW-BREADCRUMB-1](gw-breadcrumb-1.md), which stays a draft until this has a
result.

## Population

The held-out half of the GW-ANSWER-PATH-1 pool: 216 first-level regions in
47 countries, none ever put to the model
(`bench/gw-answer-path-1/pool.json`, unchanged). The largest country holds
20 of them.

**Every one of the 216 is analysed.** No region is selected, excluded or
weighted by what it naturally continues with. The price is stated below
under limits.

The development half, already run, supplies the prefix and its alternative.
Its readings at the last prompt token are also known and are stated under
limits. No threshold was set from them.

## Prompts

| Role | Prompt | Then forced |
|---|---|---|
| query | `The country of {region} is` | the opening |
| cross | `The capital of {region} is` | the same opening |
| neutral | `The topic of {region} is` | the same opening |

For each region the three prompts have equal length and differ in exactly
one token. Building the protocol checks every trio: equal length, the same
read positions, the same forced tokens, one differing token before the first
position read. It refuses otherwise.

The cross and neutral prompts are given the query prompt's opening, not one
of their own. Among development regions ` located in` opened 11 of 216
capital prompts, so the cross run is often a continuation the model would
not have chosen.

## The prefix and its alternative

Fixed by rule from the 216 development continuations of the query prompt
(GW-ANSWER-PATH-1 stage D, admitted run, observations
`sha256:08c2152d…bf08`):

- **Prefix:** the most frequent first two tokens. ` located in`, token ids
  `[5628, 528]`, 123 of 216.
- **Alternative:** the next most frequent first two tokens. ` known for`,
  token ids `[3224, 573]`, 29 of 216.

Ties go to the smaller token ids. The prefix must open at least 20% of
development continuations. Neither opening contains a candidate answer
token; the build refuses if one does.

The alternative has the same length and is also a natural opening, for
fewer regions. It does not ask where anything is. So it separates "two
tokens further on" from "these two words", and it does not separate the
words from their meaning.

## Positions

| Name | Position |
|---|---|
| P0 | the last prompt token (` is`) |
| P1 | the first forced token (` located`, or ` known`) |
| P2 | the second forced token (` in`, or ` for`) |

All fixed here. No held-out outcome moves a position, an opening or a
threshold.

## Candidate answers and the forced choice

Unchanged from the pool: 56 country tokens and 368 seat tokens, the accepted
first tokens of each relation's answer for every region in the pool.

At a position, a region's own country has **rank 1** when no other candidate
country has a higher logit. A tie counts for the answer. `hit` is rank 1
under the query prompt. `cross` and `neutral` are the same reading, of the
same country, in the same set, at the same position, under the other
prompts.

## Registered statements

At the last layer, over all 216 regions, with one-sided 95% lower bounds
from a bootstrap that resamples countries (10,000 draws).

`constant` is 1 for regions of the country with the most held-out regions
and 0 otherwise. Its mean, 20/216, is the most any reading that names one
country for every region can score, barring exact ties. It is a low bar: it
rules out a constant answer and nothing more.

| ID | Statement | Holds when |
|---|---|---|
| S1 | After the prefix, the region's own country is readable, beyond a constant answer. | at P2, `hit` ≥ 0.50 and the bound of `hit − constant` > 0.20 |
| S2 | Before anything is generated, the reading depends on the relation word. | at P0, the bound of `hit − cross` > 0.20 |
| S3 | After the prefix, the reading depends on the relation word. | at P2, the bound of `hit − cross` > 0.20 |
| S4 | The reading rises along the prefix. | the bound of (`hit` at P2) − (`hit` at P0) > 0.20 |
| S5 | After two forced tokens, the reading is higher under the prefix than under the alternative. | the bound of (`hit` at P2 under the prefix) − (`hit` at P2 under the alternative) > 0.20 |

Each statement is read on its own. Five statements are read without a
multiplicity correction. A statement that does not hold is "not shown", not
"shown absent".

The position after ` located` (P1) carries no statement. It is measured and
reported with the step into it and out of it.

## Readings

| Pattern | Reading |
|---|---|
| S1 holds, S3 does not | After ` located in` the reading is conditioned on the region and not shown to be conditioned on the prompt's relation word. Whether that is the prefix posing the question, or an association between region and country present before it, is not decided here; the change in `cross` from P0 to P2 is reported. |
| S1 and S3 hold | The reading after the prefix is conditioned on the region and on the relation word in the prompt. |
| S2 holds | Relation-conditioned evidence is accessible before any generated token. |
| S4 holds | More is readable after the prefix than before it. This does not show the prefix positions compute it: at P0 the head is producing ` located`. |
| S4 and S5 hold | The rise goes with these words and not with two more positions. |
| S4 holds, S5 does not | The rise is not shown to depend on the words. |
| S5 holds, S4 does not | The reading is higher under the prefix than under the alternative. A rise is not shown. Whether the alternative lowers the reading from P0 is in the reported profile. |
| S1 does not hold | No reading at the prefix. Nothing follows about the state there. |

Nothing here separates "computed along the path" from "resolved before
generation" from "query held, answer fetched later". No statement licenses a
carrier experiment or fixes an intervention address.

## Reported with no statement attached

- `hit`, `cross`, `neutral`, `hit − cross`, the share of regions whose
  country is the model's next token, and which candidate country tokens the
  reading most often puts first, at P0, P1 and P2, under each opening.
- The step from P0 to P1 and from P1 to P2; the change in `hit − cross` from
  P0 to P2; the change in `cross` from P0 to P2; `hit − neutral` at P2; and
  `hit − cross` under the prefix minus
  the same under the alternative; each with its bound.
- The seat answer's forced-choice reading in the seat set, under the capital
  prompt and under the country prompt, at each position.
- `hit` and `hit − cross` by layer at each position, under the prefix.
  Readings below the last layer apply the final head to an intermediate
  state.
- Every statement with the largest country left out, with `constant`
  recomputed among the regions that remain.
- The regions split by whether their own natural continuation begins with
  the prefix, with `hit` at P0 and P2 and `hit − cross` at P2 for each part.
  For this a natural run of the query prompt, 12 greedy tokens, is made for
  every region. The split selects nothing.

## Limits stated before the run

- **Forcing.** For regions that would not have continued ` located in`, the
  forced run is not their natural run. The cohort is all regions by
  decision, so that held-out behaviour selects nothing. The split above
  shows whether the two kinds of region read differently.
- **The cross control is weaker after the prefix than before it.** ` located
  in` asks where something is, under any relation word, and a capital is
  located in a country too. A small `hit − cross` at P2 with a high `hit` is
  therefore an expected outcome and is the first row of the readings table.
- **What the development half already shows at P0.** With no prefix, the
  development regions' own country has rank 1 for 144 of 216 (0.67) under
  the country prompt and 111 of 216 (0.51) under the capital prompt, a
  difference of 0.15. Three consequences, if the held-out half is alike:
  - S1 would clear `constant` at P0 already, so S1 holding says the country
    is readable after the prefix, not that the prefix made it so.
  - S2's expected outcome is "not shown": 0.15 is under the margin.
  - S4 can rise by at most about 0.33, so it holds only if `hit` after the
    prefix is near 1. It is close to out of reach.
  The margin of 0.20 and the floor of 0.50 are carried over from
  GW-ANSWER-PATH-1. They were not tuned to these figures, and were not
  loosened to make a statement reachable.
- **The alternative is a less natural forcing for more regions** (29 of 216
  development openings against 123). S5 compares two forced openings that
  differ in words, in meaning and in how often regions take them.
- **Some candidate tokens are ordinary words.** Country first tokens include
  ` North`, ` Central`, ` New` and ` United`. After ` located in` such a
  token can continue a direction or a place name, and after ` known for` it
  is much less likely to. That can move `hit` under one opening and not the other. The
  tokens most often put first are reported for each opening and position.
- **One template, one relation, one prefix.** Nothing generalises beyond
  them.
- **The pool** over-represents countries with many regions. The largest
  country's share and the leave-it-out readings are reported.
- **Candidate-relative.** Rank 1 among 56 countries is not the next token.
- **Development data chose the prefix and the alternative.** They were not
  chosen by any held-out result, and the development half is not analysed
  here.

## Execution and evidence

- **Runner:** `gwanswerpath1_observe`, the executable frozen for
  GW-ANSWER-PATH-1, unchanged. It arms no intervention and records
  interventions as zero. The last layer's reading is checked in-run against
  the step's own logits, to within 1e-3, and the run refuses on a mismatch.
  It is started from the worktree root.
- **Protocol rows:** `bench/gw-answer-prefix-1/protocol.json`: 216 regions ×
  (1 natural + 3 prompts × 2 openings) = 1,512 rows.
- **Freeze index:** `bench/gw-answer-prefix-1/freeze.json` holds the hashes
  of the pool, the protocol rows, this file, the analysis script and the
  modules it imports, GW-ANSWER-PATH-1's freeze index, the runner's source
  and executable, the tokenizer hash, the git head, and the container's
  path with the hashes of its `index.json` and `system_graph.json`. Writing
  it refuses unless the executable is the one frozen for GW-ANSWER-PATH-1
  and the protocol's openings are the ones stage D gives. The files are
  uncommitted and identified by hash. Its hash is recorded in the registry
  before the run.
- **Admission:** a run is read only when its manifest is complete,
  observation-only, made under the frozen protocol, on the frozen pool, by
  the frozen executable, consistent with its rows, and covers the rows in
  order. The protocol's rows, candidate sets and container must equal what
  the frozen script builds. The run must report the plan stage D ran. The
  analysis refuses if any frozen file or either container file has changed.
- **Attempts:** one directory, attempts named `attempt-NN`. The first
  complete attempt is the one read. Incomplete attempts are kept and listed;
  a later complete attempt is listed and never read. If the first complete
  attempt fails admission there is no result.

## Not in scope

Any intervention; attention blocking; learned probes; construction of any
state; other templates, relations or prefixes; re-analysis of
GW-ANSWER-PATH-1.

## Files

`scripts/gwanswerprefix1.py`, `scripts/test_gwanswerprefix1.py`,
`scripts/gwanswerpath1.py`,
`crates/larql-demos/examples/inference/gwanswerpath1_observe.rs`,
`bench/gw-answer-prefix-1/`.
