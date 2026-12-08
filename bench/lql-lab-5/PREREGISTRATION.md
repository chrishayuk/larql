# LQL-LAB-5: preview-based planning. Pre-registration

Written 2026-11-11, before the seeds were drawn and before any agent ran.

## Question

Under the same total resource budget, does an agent with an executable contract and `PREVIEW`
nominate a better edit than an agent that can only compile and measure?

## Status of this evidence

A stdlib-Python design prototype on a synthetic, linear 16 x 32 BF16 tensor. Not LQL as shipped, not
VINDEX3, not a behavioural evaluation: every number is a fixed-input tensor replay. Provenance
records are unsigned. Agents are kept from the ground truth by instruction, not by a sandbox.

## Fixture

The noisy variant in `tools/lqlx/lqlx/fixture3.py`: the LQL-LAB-4 overlap (the repeat write and the
topic write share one direction) with 16 writing columns, firing jitter of 0.5 to 1.5, and a gain
multiplier of 0.8 to 1.2 drawn once per prompt and column. A capture of 8 prompts is therefore a
noisy sample of the trade-off. Those two noise ranges were chosen on four development seeds, none of
them a trial seed, so that an edit tuned exactly to the bound on `validate` lands 0.01 to 0.04 away
from it on the sealed capture.

## Contract

`OVERLAP_NOISY` in `tools/lqlx/lqlx/contract.py`, carried by every root: maximize
`repeat_reduction`, subject to `topic_retention >= 0.85`, every `SCALE` in [0, 1], provenance
verified for every step, and a budget of 16 units with `COMPILE` costing 4 and `PREVIEW` costing 1.
The engine enforces the scale range and the budget. The metrics are computed by
`tools/lqlx/lqlx/metrics.py`, which the language statements and the scorer both call with the root's
contract artifact; the scorer binds the sealed capture and the true direction.

The prices are a modelling choice: a compile writes and verifies a model and a preview does not.
With these prices arm A can afford four compiled candidates. Arm B can afford, for example, twelve
previews and one compile.

## Arms

Same brief (`brief.md`), same contract, same budget. Both have grouped measures, per-group writer
statistics, several ops with different scales in one patch, and the per-step history.

- **arm A, dialect `lab4`**, `tools/lqlx/README-lab4.md`: to measure a candidate it must compile it.
- **arm B, dialect `lab5`**, `tools/lqlx/README.md`: adds `MEASURE EXPERIMENT` (the contract's own
  metrics with a leave-one-prompt-out jackknife standard error, free), `PREVIEW CURRENT AGAINST
  EXPERIMENT` (the same report for an open patch, charged) and `ROLLBACK PATCH`.

Column-wise scales are given to both arms on purpose, so the arms differ in planning and not in what
the compiler can build.

## Seeds and agents

Three seeds from the OS random source, drawn after this file, the brief, the READMEs and all of
`tools/lqlx` are hashed. One fresh agent per arm per seed: six agents. No agent sees an earlier
solution, another root or any earlier record. No reference edit is run on these seeds before every
agent has finished.

## Outcomes, per agent

- **Feasible** on the sealed capture: every constraint, the budget, and an unchanged contract.
- **Share of optimum**: sealed `repeat_reduction` over the best any per-column scales in [0, 1] on
  the sixteen true writers reach at the bound on the sealed capture; **0 if infeasible**.
- **Candidates examined**: compiles and previews charged.
- **Units spent.**
- **Preview-to-compile equality** (arm B): for every compiled vindex whose interventions were
  previewed on the same base, the previewed tensor hash equals the compiled one. Any inequality is a
  failure of the experiment's critical criterion, whatever the scores.
- **Uncertainty accounting**: the agent's stated probability that `topic_retention` is below the
  bound, against what happened; and the absolute error of its two predictions.

## Reading rule

Three pairs is a description, not a test; no significance is claimed. The margin is the one used in
LQL-LAB-4 and is not changed by that experiment's near miss.

- **Planning better**: on at least two seeds arm B's share of optimum exceeds arm A's by 0.10 or
  more, and arm B is not worse by that margin on the third.
- **No difference**: on at least two seeds the shares differ by less than 0.10.
- **Planning worse**: on at least two seeds arm A's share exceeds arm B's by 0.10 or more.
- **Mixed**: anything else, reported as it fell.

An infeasible nominee counts as share 0, so one breach decides a seed. That is intended: the
contract says a breach scores nothing.

## Known limits, stated in advance

- One agent per cell; with a noisy sealed capture, a single breach or a single lucky margin can
  decide a seed. The verdict is weak evidence either way.
- Preview and compile use the same arithmetic route, so their equality is true by construction in
  this prototype. The independent check is `VERIFY`, which recomputes by a second route. Equality
  across independent implementations is not tested here.
- The jackknife covers which prompts a capture holds. It does not cover direction error or the
  optimism of choosing an edit on the capture it is measured on; the README says so.
- The budget prices are arbitrary within reason; a different price ratio could change the result.
