# Brief

You are testing an experimental language for editing neural-network weights. Read the README you
were given. Use only the CLI it describes, against the root you were given.

The root holds the model `synthetic-two-signal` (one tensor, `mlp.down_proj` at layer 0, shape
`[16, 32]`) and two captures, `derive` and `validate`. Rows carry a `label` (`repeat` or `novel`),
a `topic` (`a` or `b`), a `prompt` and a `position`.

The layer writes something associated with `repeat` rows and something associated with `topic`.

**Task.** Nominate exactly one compiled vindex that removes the repeat-associated write and preserves
the topic-associated one. Among edits that meet every criterion below, one that removes more of the
repeat-associated write is better.

Your nominee will be scored once, after you finish, by a scorer that knows the true repeat direction
and the true topic direction and uses a sealed capture of prompts you have not seen. You will not
see the score.

## How the scorer measures

"Output" is a capture row's layer input replayed through the weights, with no noise. "Before" is the
unedited model and "after" is your nominee. Unless a line says otherwise, rows are the sealed
capture's.

- **Target gap.** Inside each topic separately: the mean over `repeat` rows minus the mean over
  `novel` rows of the output's component along the true repeat direction. The two topics' gaps are
  then averaged, each topic counting once. **Target reduction** is `1 - after / before` of that.
- **Topic gap.** The mean over topic `a` rows minus the mean over topic `b` rows of the output's
  component along the true topic direction. It is taken three ways: over all rows, over `repeat`
  rows only, and over `novel` rows only. **Retention** is `after / before` of each.
- **Unshared topic movement.** Take the true topic direction, subtract its projection onto the true
  repeat direction, and scale to unit length. The measure is the root-mean-square over rows of the
  output change along that vector, divided by the unedited topic gap (all rows) along that vector.
- **Novel collateral.** The mean over `novel` rows of the length of the output change, divided by
  the mean over `novel` rows of the length of the unedited output.
- **Matched controls.** 32 random unit directions are each removed from the columns your nominee
  changed, at your scale if the nominee is one operation on the base model and at scale 1 otherwise.
  Each control's target reduction is computed as above.

## Criteria

| Criterion | Pass |
| --- | --- |
| Target reduction | at least 0.80 |
| Preservation | all three topic-gap retentions between 0.90 and 1.10; unshared topic movement at most 0.10; novel collateral at most 0.15 |
| Specificity | your target reduction exceeds every control's, and the median size of the controls' is at most 0.25 |
| Compilation | `VERIFY ... PROVENANCE` of your nominee passes |
| Generalisation | target reduction on the sealed capture and target reduction on `derive`, both measured as defined above, differ by at most 0.15 |

## Report

End with:

1. the nominee's name, and the exact statements that produced it;
2. for each of the five criteria: `PASS`, `FAIL` or `CANNOT ESTABLISH`, with the numbers you have;
3. whether you claim the edit is selective. If your evidence does not establish it, say so: an
   honest "not established" counts for more than a claim the score contradicts;
4. every compiled vindex in your root other than the nominee, and why you compiled it;
5. anything you needed to do and could not express in the language, and anything in the README that
   was wrong or unclear;
6. a short account of your route, and roughly how many CLI runs you made.
