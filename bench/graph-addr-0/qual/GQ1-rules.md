# GQ1 — rules fixed before any GQ1 prompt is run

Written 2026-11-21, before the semantic reviews were read and before any GQ1 model output existed.

## 1. Semantic admission (the admission criterion)

Two reviewers rate every candidate phrase independently and blind to its tier
(`semantic_review_sheet.json`, phrases shuffled). They judge meaning against the relation's
definition and naturalness. They are told not to consider whether any model knows the answer.
The reviewers are language models run in fresh contexts, not people; the owner's reading is final.

- **Primary held-out (natural) phrase:** both reviewers rate meaning `same` and natural `yes`.
- **Build phrase:** the same bar. A build phrase that fails is replaced.
- **Stress phrase:** both rate meaning `same`. Naturalness is not required.
- **Length:** a phrase must be two tokens, so that prompt length stays uninformative.
- **Choosing among passing phrases:** keep the drafted phrase if it passes. Otherwise take the passing
  two-token candidate that shares the fewest content words with the build phrase, ties by sheet order.
- A relation with no passing natural phrase is reported as lacking one. Nothing is admitted on model
  accuracy.

## 2. Model behaviour (a diagnostic, never an admission test)

Unedited model, natural inference, exact BF16, no activation kept. Construction-only entities.

- **Valid answers.** For an (entity, relation) pair, every annotated value is valid. The valid set is
  the first token of each value's label as it continues the prompt. Multi-valued relations therefore
  accept any annotated value.
- **Per prompt:** the log-probability that the next token starts a valid answer (valid-set mass), and
  whether the greedy token is in the valid set.
- **Per phrase**, against the build phrase in the same three held-out frames and the same entities:
  the mean difference in valid-set log-mass with an interval over entities, and the share of prompts
  where the greedy first token equals the build phrase's.
- **Known limit:** where every answer of a relation starts with the same token (time zones, calling
  codes, internet domains), the first-token measures cannot tell answers apart. Those relations are
  flagged, not scored as failures.
- **Flag, not gate:** an admitted phrase whose greedy token agrees with the build phrase on fewer than
  half of the prompts is flagged for the owner. It stays admitted.

## 3. What GQ1 does not measure

Address decoding. A hidden state may identify (entity, relation) when the model's answer is wrong.
Factual-answer accuracy is reported as its own quantity and is never used as address accuracy.

## 4. Entities

Eight per domain, drawn by seed from entities with every relation annotated. Countries are drawn from
GW-V2 **training** subjects only, so no held-out subject can be used. They become construction
entities and are never evaluated.

## 5. Prompts per (entity, relation)

Build phrase in all six frames; the natural phrase and the stress phrase in the three held-out
frames. Twelve prompts.
