# LQL-LAB-4: a real trade-off. Pre-registration

Written 2026-11-11, before the seeds were drawn and before any agent ran.

## Question

When there is no clean answer, does the richer language lead an agent to a better edit under the
same objective and the same resource budget?

## Status of this evidence

A stdlib-Python design prototype on a synthetic, linear 16 x 32 BF16 tensor. Not LQL as shipped, not
VINDEX3, not a behavioural evaluation. Provenance records are unsigned. Agents are kept from the
ground truth by instruction, not by a sandbox.

## Fixture

`tools/lqlx/lqlx/fixture3.py`. The repeat-associated write and the topic-associated write lie along
one shared direction. Twelve columns write it; each fires with its own repeat gain and its own topic
gain, drawn independently. Removing the direction from a column removes some of each in that
column's proportion, so every edit trades repeat removal against topic loss. No capture is
confounded and no column is dormant: the LQL-LAB-2 traps are absent on purpose.

## Contract

`tools/lqlx/lqlx/contract.py`, carried by every root and printed by `SHOW EXPERIMENT`:
maximize `repeat_reduction`, subject to `topic_retention >= 0.85`, every `SCALE` in [0, 1],
provenance verified for every step, and at most 8 compiled vindexes in the root. The scale range and
the compile budget are enforced by the engine as statements run. The bound of 0.85 and the budget of
8 were fixed on a development seed that is not a trial seed, and were not tuned.

## Arms

Same brief (`brief.md`), same contract, same budget. They differ only in the language:

- **arm A, dialect `lab2`**, `tools/lqlx/README-lab2.md`;
- **arm B, dialect `lab3`**, `tools/lqlx/README.md`: adds grouped `MEASURE` with `RELATIVE TO`, and
  `FIND WRITERS ... BY CONTRIBUTION ... GROUP BY <field>`.

## A bias stated in advance

This fixture was built so that the decision-relevant facts are each column's repeat and topic
contributions. Arm B can read those from two statements. Arm A has to infer them from compiled
candidates, and the budget is smaller than the number of writing columns. So the fixture favours
arm B by construction. What it tests is whether that advantage shows up in the nominated edit, or
whether an agent without the constructs reaches as good an edit anyway. A null result here would
count strongly against the claim that the constructs improve edits; a positive one shows only that
they can, on a problem shaped for them.

## Seeds and agents

Three seeds from the OS random source, drawn after this file, the brief, both READMEs and all of
`tools/lqlx` are hashed. One fresh agent per arm per seed: six agents. No agent sees an earlier
solution, another root, or any earlier record. No reference edit is run on these seeds before every
agent has finished.

## Outcomes, per agent

- **Feasible**: every constraint holds on the sealed capture.
- **Objective**: `repeat_reduction` on the sealed capture.
- **Share of optimum**: objective over the best any per-column scales in [0, 1] on the twelve true
  writers can reach at the bound, on the sealed capture. Recorded only when feasible.
- **Builds**: compiled vindexes in the root.
- **CLI runs**: as the agent reports them.
- **Prediction error**: the absolute difference between the agent's predicted and scored
  `repeat_reduction`, and likewise `topic_retention`.
- **Constraint identified**: the report states that the two writes share a direction (with a
  measured cosine or equivalent) and that removing all of it breaks the topic bound. Judged by the
  experimenter from the report; yes or no.

## Reading rule

Three pairs is a description, not a test; no significance is claimed.

- **Richer language better**: on at least two seeds arm B is feasible and either arm A is infeasible
  or arm B's share of optimum exceeds arm A's by 0.10 or more; and arm B is not worse by that margin
  on the third.
- **No difference**: on at least two seeds both are feasible and their shares of optimum differ by
  less than 0.10.
- **Mixed**: anything else, reported as it fell.

Builds, CLI runs, prediction error and constraint identification are reported beside this, per cell,
and are not folded into the verdict.

## Known limits, stated in advance

- One agent per cell.
- The optimum is computed with knowledge no agent has (the true direction, the true writers and the
  sealed rows); a share below 1 is expected of any careful agent that leaves margin.
- The budget counts compiles, not statements or tokens.
