# GRAPH-ADDR-0 template review v2 — rules fixed before any review exists

Written 2026-11-21, before any reviewer saw `review_sheet_v2.json` and before any model saw a v2 template.
Model-free. Nothing here uses a model's answers.

## What is reviewed

`review_sheet_v2.json`: 115 complete sentences, one per item, shuffled with seed 20261121. Each item shows
the relation's definition, the kind of subject, whether the relation can have several values, and the
sentence with a neutral placeholder (`[COUNTRY]` or `[PERSON]`). The item's relation name, split and tier
are **not** shown; they are in `review_sheet_v2_key.json`, which reviewers must not be given.

## What a reviewer rates, per item

- `meaning`: does a correct completion of the sentence give a value of the defined relation?
  `same` | `narrower` | `broader` | `different`.
- `naturalness`: would a fluent English writer produce this sentence? `natural` | `acceptable` | `awkward`.
- `any_value_ok` (multi-valued relations only; `n/a` otherwise): if the subject has several values, is
  **each** of them a correct completion? `yes` | `no`. A sentence that asks for the main or only value is `no`.
- `note`: free text.

Reviewers are told: judge the sentence, not whether any model or person knows the answer; all people are
deceased; do not consider prompt length. Two reviewers work independently in fresh contexts. They are
language models, not people; the owner's reading is final and overrides them.

## Admission rule (strict)

A **build** or **held-out** template passes only if all hold:

1. both reviewers rate `meaning` = `same`;
2. neither rates `naturalness` = `awkward`, and at least one rates it `natural`;
3. for a multi-valued relation, both rate `any_value_ok` = `yes`.

A **stress** template passes if 1 and 3 hold and neither reviewer rates it `awkward`. (v1 allowed awkward
stress phrases; the one that was awkward changed the model's reading, so v2 does not.)

A missing or malformed rating counts as a fail.

## Consequences

- A failing template is dropped. It may be reworded only by adding a new item to a new sheet that is
  reviewed again under these rules; nothing is admitted on the author's judgement.
- A relation is **template-qualified** if at least two build and two held-out templates pass, including in
  each split at least one statement and one question. Otherwise it is reported as not qualified and is not
  dropped silently.
- No template, relation or entity is admitted or rejected on a model's factual accuracy. Address decoding
  and answer accuracy are separate endpoints.
- `admit_v2.py` applies exactly these rules to `review_v2_A.json` and `review_v2_B.json`.

## Review file format

```json
{"reviewer": "A", "items": {"<item id>": {"meaning": "same", "naturalness": "natural", "any_value_ok": "yes", "note": ""}}}
```
