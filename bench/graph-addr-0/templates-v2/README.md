# GRAPH-ADDR-0 templates v2 — sentence-level paraphrases (G14)

**Draft, 2026-11-21. Model-free.** No model was run and no activation was read. Only the Gemma 3 4B tokenizer
file was used. Not reviewed, not validated, not frozen. Untracked.

## What changed from v1, and why

| | v1 (`../templates/`) | v2 (here) |
|---|---|---|
| Unit | a frame with a `{R}` slot filled by a two-token noun phrase | a complete sentence or question with only a `{S}` slot |
| Paraphrase | a different noun ("governing seat") | a different sentence around the standard name ("Which city is the capital of X?") |
| Multi-valued relations | "the main occupation of X" | indefinite forms: "An occupation of X was", "One of X's occupations was", "Name one occupation of X." |
| People | present tense | past tense (all are deceased) |
| Length | forced equal across relations | not matched; measured, and left to the position-only baseline |
| Stress tier | every relation, lexically separated, often awkward | 13 of 17 relations, only where a natural distinct wording exists |

Reasons, from the v1 review and GQ1: only 4 of 17 relations had a passing build and natural phrase; singular
noun phrases were narrower than multi-valued relations; several relations have one standard name; the two-token
limit excluded natural wording; and the one awkward phrase tested changed the model's reading.

## Contents

- `templates_v2.json` (from `gen_templates_v2.py`): 17 relations, 115 templates. Every relation has 3 build
  and 3 held-out templates; 13 also have one stress template. Each records its split, tier, subject position,
  whether it is a question, its relation-bearing words, and that any annotated value is a valid answer.
- `check_templates_v2.py`, `check_output_v2.txt`, `template_check_v2.json`: tokenizer checks.
- `review_sheet_v2.json` (115 items, seed 20261121), `review_sheet_v2_key.json` (hidden key; not for
  reviewers), `REVIEW-rules-v2.md` (written before any review), `admit_v2.py` (dry-run on synthetic ratings
  only; no real review exists).

## Shapes

The same six shapes are used for every relation, so within a split the sentence shape says nothing about
the relation.

| Split | Shape | Subject | Example |
|---|---|---|---|
| build | statement | late | `The capital of {S} is` |
| build | question | late | `Question: What is the capital of {S}? Answer:` |
| build | two sentences | early | `{S} is a country. Its capital is` |
| held-out | possessive or locative | early | `{S}'s capital is` |
| held-out | question, other interrogative | late | `Question: Which city is the capital of {S}? Answer:` |
| held-out | reported | early | `I looked up {S} and found that its capital is` |

## Length and position baselines

Placeholder subjects of 1, 2 and 4 tokens gave identical figures, because the subject adds the same length to
every template. Figures are the accuracy of naming the relation from one feature alone.

| Feature | Countries (chance 0.091) build → held-out | People (chance 0.167) build → held-out |
|---|---:|---:|
| Prompt length | 0.115 (0.133 with mixed subject lengths) | 0.056 (0.122 mixed) |
| Final token | 0.091 | 0.167 |
| Subject-to-end distance | 0.040 | 0.185 |
| All three together | 0.102 | 0.130 |

- **Across splits these features are at chance.** That is the comparison the held-out result uses.
- **Within a split they are not.** Fitted and scored on the same templates, length alone reaches 0.30
  (countries) and 0.44–0.50 (people); all three together 0.49 and 0.56–0.61. Leave-one-template-out drops
  these below chance, so the in-sample figures are memorised lengths. A decoder evaluated on templates it
  was built from must still be compared with the position-only baseline.
- **Final token:** every core statement ends in ` is` (countries) or ` was` (people), every question in `:`.
  No core template has a final token unique to its relation. Stress templates do (` a`, ` at`, ` dial`,
  ` in`, ` of`, ` the`), so stress results must be read with that in mind.
- **Unique lengths (2-token subject):** five core templates have a length no other relation has in their
  split: internet domain B2, occupation B1 and H2, notable work H1 and H3.

## Lexical overlap

- Build and held-out templates of a relation now **share** the relation's standard name by design (Jaccard
  0.33–1.00 on content words). v2 therefore tests sentence-level generalisation, not transfer to new words.
  The stress tier is the only lexically separated test, and it shares no content word with the build
  templates except plug type ("plug").
- Between relations: "point" (highest point / lowest point) and "work" (field / notable work). Nothing else.

## Open issues

1. **Plug type** still fails the shared-object rule (every plug type is shared). Its templates are drafted
   and flagged `primary_shared_object_RULE_NOT_MET`; the owner decides whether to drop it, replace it or
   change the rule.
2. **Currency answers contain the country's name** for 50 of 128 countries. No template fixes that; it needs
   a control in the analysis.
3. **No natural second wording** for official language, time zone, lowest point and highest point, so they
   have no stress template. Their held-out forms vary only the sentence.
4. **Wording I am least sure of**, for the reviewers and the owner to judge: "In {S}, a time zone in use
   is" and "In {S}, a plug type in use is"; "A field of work of {S} was"; "One of {S}'s places of education
   was"; "{S}'s continent is"; the two-sentence people form "{S} was a historical figure. One of their …"
   (singular "their"); "An official language there is". Single-valued countries read slightly oddly under
   the indefinite "An official language of".
5. **Article forcing.** "{S} worked as a" excludes values that need "an"; it is stress-tier for that reason.
   "Politically, {S} is governed as a" has the same limit.
6. **Not drafted:** admission-only relations, relation-free carrier prompts, two-hop prompts, fictional
   entities.
7. **Tense** differs between domains (` is` against ` was`). Domains are never pooled, so this does not leak
   within an analysis.

## Answer scoring

- Address decoding never scores the answer, and no template is admitted or dropped on answer accuracy.
- If answer accuracy is measured, first-token scoring must not be used (GQ1: "the Kwanza" scored as wrong).
  Use the likelihood of each annotated value's full string as a continuation, or a full-string match on a
  longer continuation, taking the best over all annotated values. Question forms and statement forms start
  answers differently, so they need the same string-level scoring, not a shared first token.
- Report decoding results split by whether the model's answer was right.
