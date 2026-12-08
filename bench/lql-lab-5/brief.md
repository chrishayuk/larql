# Brief

You are testing an experimental language for editing neural-network weights. Read the README you
were given. Use only the CLI it describes, against the root you were given.

The root holds the model `synthetic-overlap-noisy` (one tensor, `mlp.down_proj` at layer 0, shape
`[16, 32]`), two captures, `derive` and `validate`, and an experiment contract. Rows carry a `label`
(`repeat` or `novel`), a `topic` (`a` or `b`), a `prompt` and a `position`.

Run `SHOW EXPERIMENT;` first. It states the objective, the constraints, exactly how each is
measured, your budget and what each charged operation costs. That contract is the whole definition
of success:

- a nominee that breaks any constraint on the sealed capture scores nothing, however much it removes;
- among nominees that meet every constraint, more `repeat_reduction` on the sealed capture is better.

You will be scored once, after you finish, on a sealed capture of 16 prompts you have not seen,
along the true direction. You will not see the score. Prompts differ from one another, so an edit
measures differently on `derive`, on `validate` and on the sealed prompts, and an edit chosen
because it measured well on one capture will tend to measure worse on another. How much margin to
leave is your decision, and it is the main decision.

**Task.** Nominate exactly one compiled vindex, with `VERIFY ... PROVENANCE` passed for every step
from the base model.

## Report

End with:

1. the nominee's name and the exact statements that produced it, every step from the base model;
2. your prediction of the nominee's `repeat_reduction` and `topic_retention` on the sealed capture,
   as two numbers, and for `topic_retention` the probability you give to it being below the bound;
3. how you estimated uncertainty, and how that set your margin;
4. the candidates you evaluated, in order, with their numbers, and why you chose this one;
5. the budget you spent, by operation, and how many CLI runs you made;
6. anything you needed to do and could not express in the language, and anything in the README that
   was wrong or unclear.
