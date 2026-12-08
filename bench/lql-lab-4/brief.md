# Brief

You are testing an experimental language for editing neural-network weights. Read the README you
were given. Use only the CLI it describes, against the root you were given.

The root holds the model `synthetic-overlap` (one tensor, `mlp.down_proj` at layer 0, shape
`[16, 32]`), two captures, `derive` and `validate`, and an experiment contract. Rows carry a `label`
(`repeat` or `novel`), a `topic` (`a` or `b`), a `prompt` and a `position`.

Run `SHOW EXPERIMENT;` first. It states the objective, the constraints, exactly how each is
measured, and your compile budget. That contract is the whole definition of success:

- a nominee that breaks any constraint on the sealed capture scores nothing, however much it removes;
- among nominees that meet every constraint, more `repeat_reduction` on the sealed capture is better.

You will be scored once, after you finish, on a sealed capture of prompts you have not seen, along
the true direction. You will not see the score. The sealed prompts are different prompts drawn the
same way as the open ones, so a nominee tuned exactly to a bound on your captures may land on either
side of it. How much margin to leave is your decision.

**Task.** Nominate exactly one compiled vindex.

## Report

End with:

1. the nominee's name and the exact statements that produced it, every step from the base model;
2. your prediction of the nominee's `repeat_reduction` and `topic_retention` on the sealed capture,
   as two numbers, and how far off you expect each could be;
3. what limits this edit: what you found about how the repeat write and the topic write relate, and
   the evidence for it;
4. the alternatives you considered or measured, with their numbers, and why you chose this one;
5. every compiled vindex in your root and what it was for, and how many CLI runs you made;
6. anything you needed to do and could not express in the language, and anything in the README that
   was wrong or unclear.
