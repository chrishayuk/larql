# GW-ANSWER-PATH-1, rung 1 — observational protocol

**Status:** protocol text. Frozen before any run; results, when they exist,
are in [gw-answer-path-1-rung1-results.md](gw-answer-path-1-rung1-results.md).
This file is not edited after the discovery stage starts.
**Kind:** observation only. Unmodified execution with teacher forcing. No
carrier replacement, no head intervention, no attention masking, nothing
zeroed, scaled or substituted.
**Scope:** Gemma 3 4B on the larql VINDEX3 executor, CPU production backend;
sub-national regions; the seat and country relations.
**Design it implements:** [gw-answer-path-1.md](gw-answer-path-1.md).
**Claim boundary:** where, along the generated path, relation-conditioned
evidence for the answer is accessible through the model's own output head.
Not what the model "knows", not what is causally necessary, not
construction.

## Question

On plain completion prompts the model often reaches an answer through other
tokens (`The country of Minas Gerais is` → `located in Brazil`). Three
accounts are in play:

| | Account |
|---|---|
| A | The answer is computed along the generated path. |
| B | The answer is resolved before generation and the path expresses it. |
| C | A query state is held and the answer is fetched at the position that emits it. |

Rung 1 measures when relation-conditioned answer evidence is accessible. It
can count against B, or support "B or C" without separating them. It cannot
establish necessity; that needs an intervention, which this rung does not
make.

## What a reading means, and does not

The readout is the model's own output head applied to the state at a
position. Nothing is fitted, so nothing can memorise answers. But:

- **A positive reading** shows the answer is accessible through the output
  head there, more for the relation asked than for the other.
- **A negative reading does not show the information is absent.** It may be
  present in a form the output head does not expose at that position or
  layer.
- Readings below the last layer apply the final head to an intermediate
  state. They are reported as a profile and carry no registered statement.

## Population

432 first-level administrative regions that passed GW-SG-CONSTRUCT-2's
rung 0 rules and were left out of its inventory by the ten-per-country cap,
after the same function-word, tokenization and equal-length checks (27
excluded). None has ever been put to the model. They are disjoint from the
CONSTRUCT-2 population and from every earlier one.

Ranked by `sha256` of a fixed seed and the region code: the first 216 are
**development**, the last 216 **held-out**. The pool over-represents
countries with more than ten eligible regions (the United States, Russia,
Indonesia, India, Nigeria), because that is what the cap removed. Results
are about this pool.

Identity: `bench/gw-answer-path-1/pool.json`, recorded in the registry
before any run.

## Prompts

| Word | Statement template | Question template |
|---|---|---|
| seat | `The capital of {region} is` | `Question: What is the capital of {region}?\nAnswer:` |
| country | `The country of {region} is` | `Question: What is the country of {region}?\nAnswer:` |
| neutral | `The topic of {region} is` | `Question: What is the topic of {region}?\nAnswer:` |

For every entity and template the three prompts differ in exactly one token
and have the same number of tokens. Writing the freeze index checks that for
all 432 and refuses otherwise.
It is the control for the prompt-length confound that invalidated half of
GW-SG-OPSITE-1: every comparison below is between prompts of equal length,
read at the same position.

## Candidate answers and the forced choice

Each relation has one fixed candidate set: the accepted first tokens (under
the source's `name` and `asciiname`) of that relation's answer for every
entity in the pool, both halves. 368 seat tokens; 56 country tokens.

At a position, for a relation's set, the entity's own answer has **rank 1**
when no other candidate in that set has a higher logit. A tie counts for the
answer.

**The reading is relative to the candidate set.** Rank 1 means the answer
beats the other candidate answers. It does not mean the answer is the
model's next token: a path token can outrank every candidate. So the runner
also records, at the last layer, the answer's rank in the full vocabulary,
and the share of rows where that rank is 1 is reported at every position
beside the forced choice. No statement uses it.

The two sets differ in size, so a chance reading differs between relations
(1/368 and 1/56). Every registered comparison is within one relation's set.

## Stage D — path discovery, development half only

Each development entity's four query prompts are run unmodified and
continued greedily for 12 tokens.

For a template, an entity's **path** is the token sequence before the first
accepted answer token, provided the answer begins within 6 path tokens. The
**modal path** is the most frequent non-empty path (ties: shorter, then
lower token ids). A template is **path-eligible** when its modal path is
followed by at least 20% of development entities. Its **alternative path**
is the most frequent other path of the same token length, with the same
tie-break, if one exists. It has no minimum count; its count is reported.

**The emitting position is fixed here and nowhere else.** It is the position
of the modal path's last token, so it is set by the development half alone.
Held-out continuations decide which held-out entities are analysed. They do
not move a path, a position or a threshold.

The paths are written to `bench/gw-answer-path-1/paths.json` with the hash
of the freeze index and of this stage's manifest, and recorded in the
registry before stage R. Held-out entities play no part in this stage.

## Stage R — readout, held-out half only

For each held-out entity:

- on every template, one **natural** run of the query prompt, continued
  greedily for 12 tokens;
- on each path-eligible template, teacher-forced runs of three prompts
  (**query**: the template's relation; **cross**: the other relation's word;
  **neutral**: the neutral word), each followed by the modal path and, where
  there is one, by the alternative path.

The cross and neutral prompts are followed by the **query template's** path,
not by a path of their own. That keeps the three runs token-identical except
for the relation word. It also means the cross run is a prompt the model may
not have continued that way.

When the readout rows are built, every query, cross and neutral trio is
checked: equal length, the same read positions, the same path tokens, and
exactly one differing token position, before the first position read. The
build refuses otherwise.

In every forced run, at every position from the final prompt position
(**P0**) to the last path token (the **emitting position**), and at every
layer, the runner records the rank of the entity's own seat answer in the
seat set and of its own country answer in the country set. The last layer's
reading is checked in-run against the step's own logits, to within 1e-3, and
the run refuses on a mismatch. That agreement is the check that the
instrument reads what the model computes. The forced choice reads the
readout and the full-vocabulary rank reads the step logits, so the two can
differ on a near-tie inside that tolerance.

**Cohort.** A held-out entity is analysed for a template when its natural
continuation **begins with the modal path**. Whether the answer then follows
does not matter. Conditioning on the answer would make the reading at the
emitting position correct by construction. An entity whose accepted answer
token occurs in the modal path is excluded and counted, since forcing the
path would force its answer. Teacher-forcing a path onto an
entity that would not take it is a different condition, so the other
entities are excluded and counted. A template needs at least 40 cohort
entities from at least 10 countries; otherwise it is `insufficient_coverage`
and no statement is made.

For a cohort entity the forced modal run is its natural run up to the
emitting position. The forced alternative run is not.

## Registered statements

For a template whose relation is q, `hit` is "the own q answer has rank 1 in
q's set" under the query prompt, and `cross` is the same reading under the
cross prompt: the same answer, the same set, the same position, with only
the relation word changed. The outcome is always the paired difference
`hit − cross`, never `hit` alone, because an entity's attributes can be
readable wherever the entity has been read, whatever was asked.

All at the last layer, on the cohort, with one-sided 95% lower bounds from a
bootstrap that resamples countries.

| ID | Statement | Holds when |
|---|---|---|
| S1 | The relation asked is separable where the path ends. | at the emitting position, `hit` ≥ 0.50 and the bound of `hit − cross` > 0.20 |
| S2 | Relation-conditioned answer evidence is accessible before anything is generated. | at P0, the bound of `hit − cross` > 0.20 |
| S3 | That evidence increases along the path. | the bound of (`hit − cross` at the emitting position) − (`hit − cross` at P0) > 0.20 |

If S1 does not hold for a template, the template is
`relation_not_separable_at_emission`, and S2 and S3 are not read for it:
they are recorded as neither holding nor failing. S1 failing is a finding
about the template, not a fault of the instrument.

Three statements on up to four templates are read without a multiplicity
correction. Each is reported per template; no claim is made across them.

**Limits of the bound.** The cohort may have few countries, and a country
may hold many of its entities. The share of the largest country is reported,
and every statement is recomputed with that country left out, under the same
rules. The registered outcome is the one with every country in; a statement
that holds only with the largest country in is reported as such.

## Readings

| S2 | S3 | Reading |
|---|---|---|
| holds | does not | Consistent with B or C. Evidence is accessible before generation and the path adds little that this readout sees. |
| holds | holds | Accessible before generation and stronger at the emitting position. |
| does not | holds | Not accessible through the output head at P0; accessible at the emitting position. Counts against B as stated. Does not show the path computes the answer: the head at P0 is occupied with the next path token, and absence of a reading is not absence of information. |
| does not | does not | No reading. |

## Reported with no statement attached

- `hit`, `cross`, `neutral`, `hit − cross` and the full-vocabulary share at
  every path position; `hit − cross` by layer at P0 and at the emitting
  position.
- `hit − neutral` at P0 and at the emitting position, with its bound.
- **Path identity:** (`hit − cross` at the emitting position under the modal
  path) − (the same under the alternative path), with its bound. It is
  descriptive because the two arms are not matched: the cohort takes the
  modal path naturally and has the alternative forced on it, so a difference
  mixes the path's tokens with being off the entity's own path.
- How many held-out entities begin with the modal path, how many of those
  give the answer as the very next token, how many answer first, and how
  many do neither, for
  every template including those not path-eligible. `hit` at the emitting
  position is given separately for cohort entities whose next token is the
  answer and those whose next token is not.
- Cohort entities whose accepted answer token also occurs in their prompt,
  and `hit − cross` at the emitting position without them.

Nothing in rung 1 distinguishes B from C, and nothing shows what is
necessary. No statement here licenses a carrier experiment.

## Execution and evidence

- **Freeze index.** `bench/gw-answer-path-1/freeze.json` holds the hashes of
  the pool, the discovery protocol, this file, the analysis script and the
  two modules it imports, the runner's source and the runner executable,
  with the tokenizer hash, the git head, and the container's path and the
  hashes of its `index.json` and `system_graph.json`. The index declares
  each weight segment's hash; the segments are not re-hashed here. Both
  stages must report the same plan hash. The files
  are uncommitted at that head and are identified by hash. It is written
  before stage D and its hash is recorded in the registry.
- Runner: `gwanswerpath1_observe`. It attaches an observer that reads
  carriers, arms no intervention and records interventions as zero in its
  manifest. It refuses if the pool file's hash differs from the protocol's,
  writes rows under a partial name and its manifest last.
- Admission: a run is read only when its manifest is complete,
  observation-only, made under the given protocol, on the frozen pool, by
  the frozen executable, consistent with its rows, and covers the protocol's
  rows in order. The protocol's rows, candidate sets and container must
  equal what the frozen script generates. Both stages must report the same
  execution plan.
- Fixing the paths, building the readout rows and the analysis each refuse
  if any file in the freeze index has changed.
- **Attempts.** Each stage has one directory; each attempt is a
  subdirectory named `attempt-NN`, in order. The first complete attempt, by
  name, is the one read. Earlier incomplete attempts are kept and listed. A
  later complete attempt is listed and never read. If the first complete
  attempt fails admission the stage has no result; no later attempt
  replaces it.
- The runner is started from the worktree root, where the pool path
  resolves.

## Not in scope

Any intervention; learned probes; cities; countries; the CONSTRUCT-2 census
responses, which motivated this protocol and are not used to set any path,
threshold or cohort in it.

## Files

`scripts/gwanswerpath1.py`, `scripts/test_gwanswerpath1.py`,
`crates/larql-demos/examples/inference/gwanswerpath1_observe.rs`,
`bench/gw-answer-path-1/`.
