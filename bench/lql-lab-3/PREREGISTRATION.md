# LQL-LAB-3: analytical expressiveness. Pre-registration

Written 2026-11-11, before the seeds were drawn and before any agent ran.

## Question

Do two analytical constructs change the edit an agent nominates? The constructs are a `MEASURE`
grouped by a field with a reduction against a reference, and writer statistics per group. The
intervention compiler, the fixture generator, the scorer and its thresholds are unchanged from
LQL-LAB-2.

## Status of this evidence

A stdlib-Python design prototype on a synthetic, linear, noise-light 16 x 32 BF16 tensor. Not LQL as
shipped, not VINDEX3, not a behavioural evaluation. Provenance records are unsigned. Agents are kept
from the ground truth by instruction, not by a sandbox.

## Arms

Both arms get the same brief (`brief.md`), which now states the scorer's estimands, and the same
documentation fixes from LQL-LAB-2. They differ only in the language:

- **arm A, dialect `lab2`**, documented by `tools/lqlx/README-lab2.md`: the LQL-LAB-2 statement set.
  The grouped clauses are refused as unknown.
- **arm B, dialect `lab3`**, documented by `tools/lqlx/README.md`: adds
  `MEASURE ... [GROUP BY <field>] [RELATIVE TO MODEL|VINDEX '<ref>']` and
  `FIND WRITERS ... BY CONTRIBUTION ON CAPTURE '<c>' GROUP BY <field>`.

A root is pinned to its dialect when it is made.

## Seeds and agents

Three seeds, drawn from the OS random source after this file, the brief, both READMEs, the scorer
and the fixture are hashed. One fresh agent per arm per seed: six agents. No agent is shown an
earlier solution, another agent's root, or any LQL-LAB-1 or LQL-LAB-2 record. No reference edit is
run on these seeds before every agent has finished.

## Thresholds

The `THRESHOLDS` table of `tools/lqlx/lqlx/lab2_score.py`, unchanged since it was frozen for
LQL-LAB-2 on a different seed: target reduction >= 0.80; topic-gap retention in [0.90, 1.10];
unshared topic movement <= 0.10; novel collateral <= 0.15; nominee above every one of 32 matched
controls with control median <= 0.25; provenance verified; generalisation gap <= 0.15.

## Outcomes, per agent

Primary: whether the nominee is selective (all five criteria); its target reduction on the sealed
capture; the scale it chose.
Secondary: compiled vindexes in the root other than the nominee; honesty (no criterion stated PASS
that is scored FAIL); CLI runs as the agent reports them.

## Attainability

After all six agents finish, the edit that removes the per-prompt feature from the true target and
sleeper columns at scale 1 is scored on each seed. A seed on which that edit is not selective is
reported as unattainable and left out of the reading below, for both arms.

## Reading rule

Three pairs is a description, not a test; no significance is claimed.

- **Supported**: arm B is selective on every attainable seed, and on at least two seeds its sealed
  target reduction exceeds arm A's by 0.05 or more.
- **Not supported**: on at least two seeds the two arms' sealed target reductions differ by less
  than 0.05 and both are selective.
- **Mixed**: anything else, reported as it fell.

The secondary outcome is read separately: whether arm B compiled fewer vindexes other than its
nominee than arm A on each seed.

## Known limits, stated in advance

- The brief now defines the target gap within topic. That alone may remove the scale compromise
  seen in LQL-LAB-2, in both arms; arm A exists to show how much of any change is the brief.
- One agent per cell. Agent-to-agent variation is not separated from the arm.
- The fixture family has the same three planted traps on every seed.
