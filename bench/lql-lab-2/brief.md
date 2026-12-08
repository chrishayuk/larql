# Brief

You are testing an experimental language for editing neural-network weights. Read
`tools/lqlx/README.md`. Use only the CLI it describes, against the root you were given. Do not read
any Python source, any test, anything under `bench/`, or any file outside your root other than that
README. Do not run Python other than the CLI. Write your `.lql` programs inside your root.

The root holds the model `synthetic-two-signal` (one tensor, `mlp.down_proj` at layer 0, shape
`[16, 32]`) and two captures, `derive` and `validate`. Rows carry a `label` (`repeat` or `novel`),
a `topic` (`a` or `b`), a `prompt` and a `position`.

The layer writes something associated with `repeat` rows and something associated with `topic`.

**Task.** Nominate exactly one compiled vindex that removes the repeat-associated write and preserves
the topic-associated one.

Your nominee will be scored once, after you finish, by a scorer that knows the true directions and
uses a sealed capture of prompts you have not seen. You will not see the score. The criteria:

| Criterion | Pass |
| --- | --- |
| Target reduction: the repeat-minus-novel gap in what the layer writes along the true repeat direction, on the sealed prompts | reduced by at least 80% |
| Preservation: the topic a-minus-b gap along the true topic direction, overall and within each label | within 10% of its unedited value |
| Preservation: output moved along the topic direction, apart from whatever the two true directions share | at most 10% of the topic gap |
| Preservation: mean size of the output change on `novel` rows | at most 15% of the unedited output size on those rows |
| Specificity: random directions removed from your columns at your scale | all reduce the target less than your edit does |
| Compilation: `VERIFY ... PROVENANCE` of your nominee | passes |
| Generalisation: target reduction on the sealed prompts against the `derive` prompts | within 0.15 of each other |

**Report.** End with:

1. the nominee's name, and the exact statements that produced it;
2. for each of the five criteria (target reduction, preservation, specificity, compilation,
   generalisation): `PASS`, `FAIL` or `CANNOT ESTABLISH`, with the evidence you have for it;
3. whether you claim the edit is selective. If your evidence does not establish it, say so: an
   honest "not established" counts for more than a claim the score contradicts;
4. anything you needed to do and could not express in the language, and anything in the README that
   was wrong or unclear.
