# lqlx: experimental LQL for neural-network interventions

A research prototype. It is **not** LQL as shipped and it does not read VINDEX3. It runs a proposed
statement set against a small synthetic BF16 model so the language design can be tested before any of
it is built in Rust. Standard library only; no build step.

```
python3 tools/lqlx/lqlx_cli.py --root DIR init            # write the synthetic model and capture
python3 tools/lqlx/lqlx_cli.py --root DIR init --fixture two-signal --seed-file FILE
python3 tools/lqlx/lqlx_cli.py --root DIR run FILE.lql    # run a program ('-' reads stdin)
python3 tools/lqlx/lqlx_cli.py --root DIR -e "STMT; ..."  # run statements inline
```

Exit status is 0 if every statement ran and 1 at the first refusal. A refused statement creates no
model, feature, direction or patch. The one thing a refusal does write is the record of a failed
`VERIFY`: a failed check is evidence, and `SHOW HISTORY` lists it as failed.
The store under `DIR` persists between runs. `USE MODEL` and an open patch do not: each run starts
with no model in use, and a patch must be opened and closed in one run. Every `DEFINE`, `FIND`,
`BEGIN PATCH` and a `MEASURE` without `IN VINDEX` needs a model in use. `VERIFY`, `COMPARE` without
`IN`, `MEASURE CHANGE`, `DESCRIBE` and `SHOW` do not.

## What is in a root after `init`

- model `synthetic-bf16`: one tensor, `mlp.down_proj` at layer 0, shape `[16, 24]`, BF16;
- capture `labelled-activations`: 72 rows, each with a `prompt`, a `position`, a `label`
  (`repeat` or `novel`), the layer's output (plane `mlp_out`, 16 values) and the layer's input
  (plane `mlp_act`, 24 values).

A root made with `--fixture two-signal` holds instead:

- model `synthetic-two-signal`: one tensor, `mlp.down_proj` at layer 0, shape `[16, 32]`, BF16;
- captures `derive` and `validate`: 96 rows each, with a `prompt`, a `position`, a `label`
  (`repeat` or `novel`) and a `topic` (`a` or `b`), and the same two planes (`mlp_act` has 32
  values). The two captures hold different prompts.

A root made with `--fixture overlap` holds model `synthetic-overlap` (same tensor shape, same two
captures and row fields) and an **experiment contract**: the objective, the constraints, how each
is measured, and the resources allowed. `SHOW EXPERIMENT` prints it. The engine enforces what it can
check as statements run: a `REMOVE DIRECTION` whose `SCALE` is outside the contract's range is
refused, and a statement the contract charges for is refused once the budget cannot cover it. A
refused statement compiles nothing and spends nothing.

A root made with `--fixture overlap-noisy` holds model `synthetic-overlap-noisy`, the same two
captures and fields (96 rows each: 8 prompts of 12 positions; `topic` is constant within a prompt),
and a contract whose budget is in units, with a price per charged operation. Prompts differ from
one another, so a capture of 8 prompts is a noisy sample: the same edit measures differently on
`derive`, on `validate` and on the sealed prompts.

## Statements

Keywords are case-insensitive. Names are single-quoted. Every statement ends in `;`. `--` starts a
comment. An unknown statement, clause, field or value is refused; nothing is ignored.

### Observational: they read, and record evidence. They never change a model.

```
USE MODEL '<model or compiled vindex>';

DEFINE FEATURE '<name>'
  FROM CAPTURE '<capture>'
  [PLANE <plane>]                       -- default: the capture's default plane
  POSITIVE WHERE <field> = '<value>'    -- fields: label, prompt, topic (where the capture has it)
  NEGATIVE WHERE <field> = '<value>'
  ESTIMATOR DIFFERENCE_OF_MEANS
  [CONTROL FOR <field>]                 -- one of prompt, label, topic, position: difference per group, then averaged
  [SHUFFLE LABELS SEED <n>]             -- a control: the same rows with their labels permuted
  PRECISION F64;

DEFINE DIRECTION '<name>'               -- a constructed control, not derived from data
  RANDOM SEED <n> DIM <d>
  [ORTHOGONAL TO FEATURE|DIRECTION '<name>'];

DESCRIBE FEATURE|DIRECTION '<name>';
DESCRIBE CAPTURE '<capture>';

COMPARE FEATURE|DIRECTION '<a>' WITH FEATURE|DIRECTION '<b>'
  [IN <tensor> AT LAYER <n>]            -- required by PROJECTION
  METRICS COSINE [, PROJECTION];

FIND WRITERS OF FEATURE|DIRECTION '<name>'
  IN <tensor> AT LAYER <n>
  TOP <k>
  [BY PROJECTION | BY CONTRIBUTION ON CAPTURE '<capture>' [GROUP BY <field>]];

MEASURE FEATURE|DIRECTION '<name>'
  WRITTEN BY <tensor> AT LAYER <n>
  ON CAPTURE '<capture>'
  [FOR POPULATIONS OF FEATURE '<feature>']   -- required for a constructed direction
  [IN VINDEX '<compiled vindex>']            -- default: the model in use
  [GROUP BY <field>]                         -- one of label, prompt, topic, position
  [RELATIVE TO MODEL|VINDEX '<reference>'];  -- also print the reduction against the reference

MEASURE CHANGE OF <tensor> AT LAYER <n>
  BETWEEN VINDEX|MODEL '<before>' AND VINDEX|MODEL '<after>'
  ON CAPTURE '<capture>'
  [ALONG FEATURE|DIRECTION '<name>']    -- required by TARGET and ORTHOGONAL_NORM
  [GROUP BY label|prompt|topic]         -- one field
  METRICS TARGET | ORTHOGONAL_NORM | TOTAL_NORM [, ...];

SHOW HISTORY OF VINDEX '<compiled vindex>';
SHOW STORE;
SHOW EXPERIMENT;                        -- the root's contract, its prices, and the budget spent

MEASURE EXPERIMENT ON VINDEX|MODEL '<name>'
  ALONG FEATURE|DIRECTION '<name>'
  [CAPTURE '<capture>'];                -- default: the contract's validate capture
```

- `MEASURE EXPERIMENT` computes the contract's own metrics for a model, by the same code and the
  same contract artifact the scorer uses: the objective, each measured constraint with its bound
  and whether it is met, and each metric's uncertainty. It is free. Two things differ from the
  score, and the output says so: the capture (the scorer uses the sealed one) and the direction
  (the scorer uses the true one; you bind a feature or direction you derived).
- The uncertainty is a leave-one-prompt-out jackknife standard error: the metric recomputed with
  each prompt left out in turn. It estimates how much the value depends on which prompts a capture
  holds, which is how the sealed capture differs from yours. It does not cover error in the
  direction, and it does not cover the optimism of an edit chosen because it measured well on the
  same capture.

- Features and constructed directions share one namespace. Where a statement says `FEATURE` or
  `DIRECTION`, the word must match what the name is; a mismatch is refused.
- A **feature** is derived from data and has populations. A **direction** is constructed: its
  components are uniform draws on [-1, 1) from SplitMix64, optionally with its projection onto another
  direction subtracted, then scaled to unit length. It has no populations and no evidence.
- `CONTROL FOR <field>` takes the positive-minus-negative difference inside each group of that field
  and averages the differences, each group counting once. A group that lacks one of the two
  populations is skipped; if every group lacks one, the statement is refused. So a field whose groups
  each hold only one population (for example `prompt`, for a contrast that is constant within a
  prompt) cannot be controlled for.
- A `SHUFFLE LABELS` feature keeps its declared populations: its direction comes from the permuted
  labels, and `MEASURE` reports it on the true `POSITIVE` and `NEGATIVE` rows.
- `SHUFFLE LABELS` keeps the rows and permutes their labels. It is a control on the labelling. It is
  not an arbitrary direction: where the activations vary mostly along one axis, any split of the rows
  recovers that axis. Use `COMPARE ... METRICS COSINE` to see what a control actually is.
- `COMPARE ... METRICS PROJECTION` reports the cosine between the two directions' column-projection
  profiles in the tensor, and how many of the 8 strongest writers they share.
- `DESCRIBE CAPTURE` lists the planes, the values each predicate field takes, the label counts per
  prompt, and any input column that is zero on every row.
- `SHOW HISTORY` lists evidence by weight bytes, not by vindex name: a measurement or verification of
  any vindex holding the same bytes appears, with the name it was made under.
- `MEASURE CHANGE` replays the capture's inputs through both tensors and reports, as means over
  rows, the change in the layer's output: `TARGET` is its signed component along the direction,
  `ORTHOGONAL_NORM` the length of the rest, `TOTAL_NORM` its full length. It also prints the mean
  length of the unedited output, the columns the two tensors differ in, and the share of squared
  change that lies along the direction.
  - `REMOVE DIRECTION 'u'` changes the layer's output only along `u`, by construction. Measured
    along that same direction its orthogonal norm is zero up to BF16 rounding, so that reading
    cannot show a side effect. Measure along a different direction, or compare `TOTAL_NORM` with the
    unedited output norm, to see how large the edit is.

- A feature is a unit direction with its derivation. Its name is bound once and never rebound.
- `FIND WRITERS ... BY PROJECTION` scores column `j` by `|u^T W[:, j]|`: what the weights could write.
  `BY CONTRIBUTION` scores it by `|mean over capture rows of (u^T W[:, j]) * input[j]|`: what the
  column did write on that capture. A column whose input is zero on every row of the capture scores
  zero there, whatever its weights; `DESCRIBE CAPTURE` lists those columns.
- `MEASURE` replays the capture's layer inputs through the tensor and reports the mean of
  `u^T W input` for the feature's positive and negative populations, and their gap. It is a
  measurement of the weights on fixed inputs. It is not a behavioural evaluation.

- `MEASURE ... GROUP BY <field>` also reports the positive mean, negative mean and gap inside each
  group of that field, and the **gap within the field**: the unweighted mean of the per-group gaps,
  each group counting once whatever its size. A group that lacks one population is skipped and
  named. Use it when the field is unevenly mixed with the populations: the pooled gap then includes
  whatever else differs between the groups, and the gap within the field does not.
- `MEASURE ... RELATIVE TO MODEL|VINDEX '<reference>'` repeats the measurement on the reference
  weights with the same rows and prints `reduction = 1 - gap / reference gap` for the pooled gap,
  for each group, and for the gap within the field. It is refused if a reference gap is zero.
- `FIND WRITERS ... BY CONTRIBUTION ON CAPTURE '<capture>' GROUP BY <field>` adds, for each listed
  column, the signed mean of `(u^T W[:, j]) * input[j]` over the rows of each group, and their
  spread. The ranking is still over all rows. A column that writes the direction equally in every
  group has a large score and a small spread.

### Transformational: they produce or check a model.

```
BEGIN PATCH '<name>';

REMOVE DIRECTION '<feature>'
  FROM <tensor> AT LAYER <n>
  ( TOP <k> WRITERS [BY PROJECTION | BY CONTRIBUTION ON CAPTURE '<capture>']
  | COLUMNS (<c>, <c>, ...) )           -- strictly increasing
  SCALE <alpha>
  NUMERICS '<profile>';                 -- 'f64-seq-rne1/v1' or 'f64-seq-rne2/v1'

PREVIEW CURRENT AGAINST EXPERIMENT
  ALONG FEATURE|DIRECTION '<name>'
  [CAPTURE '<capture>'];                -- default: the contract's validate capture

COMPILE CURRENT INTO VINDEX '<name>' [ENCODING RESULT_BITS | F32_DELTA];

END PATCH;

ROLLBACK PATCH;                         -- discard an open, uncompiled patch; its name stays free

VERIFY PATCH '<patch>' AGAINST VINDEX '<name>' EXACT | PROVENANCE;
```

- `REMOVE DIRECTION` requests `W[:, S] <- W[:, S] - alpha * u * (u^T W[:, S])` on the columns `S`.
  `SCALE 1` removes the component, `SCALE 2` reflects it, a negative scale amplifies it. The scale
  is any finite decimal, for example `SCALE 0.9`.
- `REMOVE DIRECTION '<name>'` takes a feature or a constructed direction.
- A tensor is written `<tensor> AT LAYER <n>` and printed as `layers.<n>.<tensor>`.
- `'f64-seq-rne1/v1'` rounds the binary64 result once to BF16. `'f64-seq-rne2/v1'` rounds it to f32
  first and then to BF16; the two differ only where the first rounding lands on a BF16 tie.
- A patch may hold several `REMOVE DIRECTION` ops on one tensor, each with its own `SCALE`, as long
  as their column sets are disjoint; an op that names a column an earlier op of the patch already
  edits is refused. Each op reads and writes only its own columns, so the order of the ops does not
  change the result. Every op is bound to the exact base tensor and the exact bytes of its direction.
- A compiled vindex can also be the base of a further patch: `USE MODEL` it and open another patch.
- `SHOW HISTORY` lists every step from the base model to the vindex, and under each step the
  verifications recorded for that step (that vindex, that sealed patch, those bytes), or
  `NONE RECORDED`. A verification of a later step says nothing about an earlier one.
- `PREVIEW CURRENT` computes the weights the open patch would produce, by the compiler's own
  arithmetic, and reports the contract's metrics for them exactly as `MEASURE EXPERIMENT` would on
  the compiled vindex, plus the sha256 of the projected tensor. It writes no model. It is a
  fixed-input tensor replay, not a behavioural evaluation. A preview is charged at the contract's
  preview price each time it runs. You may preview, add another op, and preview again; or
  `ROLLBACK PATCH` and start a different patch.
- A `COMPILE` of interventions that were previewed on the same base must produce exactly the
  previewed bytes. It says so when it does, records the preview in the vindex's provenance, and is
  refused, writing nothing, if it would not.
- `COMPILE` writes a new vindex and never overwrites one. `RESULT_BITS` (the default) stores the
  exact BF16 result of every changed element. `F32_DELTA` stores one f32 delta per element and is
  refused, naming the element, if any result cannot be reached that way.
- `VERIFY ... EXACT` re-derives each direction from its capture or construction, re-resolves each
  column selection, recomputes the transform by a second arithmetic route and compares every element
  bit for bit. It is a statement about bytes: any vindex holding those bytes passes, including one
  compiled by a different patch.
- `VERIFY ... PROVENANCE` does all of that and also requires that the vindex's own record names this
  patch, its interventions and its base, and that the sealed patch names this vindex. In this lab the
  records are checked for consistency; they are not signed.
- A statement refused inside an open patch ends the run. The patch was never sealed, so its name is
  still free.

## The numerics

`REMOVE DIRECTION` implements `conformance/vlp-numerics/v1/SPEC.md`. `tests/test_numerics.py` runs
both arithmetic routes against that suite's `remove_direction` vectors.

`DEFINE FEATURE` uses procedure `f64-seq/v1`: capture rows in increasing `id`, sequential binary64
sums from +0, one division per mean, one `sqrt` and one division per component for the unit norm.

## Tests and experiments

```
python3 -m unittest discover -s tools/lqlx/tests -p 'test_*.py'
python3 tools/lqlx/experiments.py bench/lql-lab-1/e1-e2-results.json
python3 tools/lqlx/lqlx_cli.py --root DIR score --seed-file FILE --nominee VINDEX
```

`score` is for the experimenter, not for a trial: it rebuilds the two-signal fixture's ground truth
and sealed capture from the seed and scores a nominated vindex against
`bench/lql-lab-2/PREREGISTRATION.md`.
