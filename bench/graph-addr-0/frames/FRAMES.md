# GRAPH-ADDR-0 — sentence frames (owner decision G22, option b)

Written 2026-11-21, model-free, **before any activation of this study has been decoded**. The classification
is fixed here. It must not be revised after decoding results exist and must not be used to select a decoder,
layer, position or window. The relation-specific build / held-out split of the admitted sentences is
unchanged; frames are an independent second label.

Source: `../templates-v2/templates_final_v4_tagged.json` minus the two sentences the owner rejected
(`{S} has its capital in`, `{S} counts among its official languages`): 135 sentences.

## What a frame is

A frame is the syntactic skeleton of the sentence with the relation words abstracted to `R`. Two sentences
are in the same frame when they differ only in:

- the relation noun or noun phrase (`currency` / `top-level internet domain`), including a wrapper such as
  `the name of the R`;
- number agreement and tense (`is` / `was` / `include` / `included`);
- the one-valid-value wording a multi-valued relation needs (`the R` / `a R` / `one R` / `one of the Rs`);
- the kind of postmodifier that attaches the subject to the relation noun: a preposition (`of`, `by`, `in`),
  a participle (`used in`, `received by`) or a relative clause (`{S} worked in`, `where {S} studied`);
- the pronoun or adverb that refers back to the subject (`its`, `their`, `it`, `they`, `there`);
- a single fronted sentence adverb (`Geographically,` `Politically,`).

Two sentences are in different frames when they differ in any of: statement against question; the question
type; whether the subject is a possessor, a postmodifier, a fronted `In {S},` adjunct or the grammatical
subject of a lexical verb; whether the predicate is a copula after the relation noun phrase, `include(d)`,
or a relation-specific verb phrase; and whether the clause is embedded under `I looked up {S} and found that`.

These rules merge generously on purpose. A held-out sentence counts as frame-novel only when no build
sentence has its skeleton, so merging makes novelty harder to claim.

## Frames

| Id | Skeleton | Membership and borderline rules |
|---|---|---|
| F01 NP-COP | `[The / A / One of the] R(s) <postmodifier with {S}> is/was` | Relation noun phrase first, subject inside its postmodifier, copula last. Includes relative-clause postmodifiers (`One of the fields {S} worked in was`). `The seat of government of {S} is` belongs here |
| F02 NP-INCLUDE | `The Rs <postmodifier with {S}> include(d)` | As F01 but the predicate is `include(d)` |
| F03 NP-CALLED | `The R used in {S} is called the` | Copula plus naming verb and a trailing article. One stress sentence |
| F04 POSS-COP | `[One of] {S}'s R(s) is/was` | Subject as possessor, copula last |
| F05 POSS-INCLUDE | `{S}'s Rs included` | Subject as possessor, `included` last |
| F06 IN-S | `In {S}, [the / one of the] R(s) [used] is` | Fronted locative adjunct holding the subject |
| F07 AMONG | `Among {S}'s Rs is` / `Among the Rs <postmodifier with {S}> was` | Fronted `Among` phrase with inverted copula |
| F08 S-PRED | `[Adverb,] {S} <verb phrase specific to the relation>` | Subject is the grammatical subject of a lexical verb or of `is` + locative; the sentence ends inside the predicate (`{S} was educated at`, `{S} has the calling code`, `{S} is located on the continent of`, `{S} uses plug types including`). A single fronted adverb does not make a new frame |
| F09 S-WHOSE | `{S} is a country whose R is` | Classifying clause plus `whose` relative. One sentence |
| F10 LOOKUP-COP | `I looked up {S} and found that <R noun phrase with a back-reference> is/was` | Embedded copular clause; any postmodifier or possessive pronoun (`its R`, `one of the Rs they worked in`) |
| F11 LOOKUP-INCLUDE | `I looked up {S} and found that their Rs included` | Embedded `included` |
| F12 LOOKUP-PRED | `I looked up {S} and found that <pronoun> <verb phrase specific to the relation>` | Embedded F08 |
| F13 Q-WHAT-COP | `Question: What is/was [the / a / one / one of the] R(s) <postmodifier with {S}>? Answer:` | `What` + copula + relation noun phrase. Includes `What is the name of the R in {S}?` |
| F14 Q-WHICH-COP | `Question: Which <category noun> is the R <of / in> {S}? Answer:` | The wh-phrase names the answer's category (`city`, `place`), the relation noun follows the copula |
| F15 Q-WH-VERB | `Question: [Prep] Which/What R <auxiliary or verb> ... {S} ...? Answer:` | The wh-phrase contains the relation noun and the clause has a lexical verb, an auxiliary or a locative copula (`does {S} have`, `is used in {S}`, `is {S} part of`, `On which continent is {S}`) |
| F16 Q-WH-NAMEONE | `Question: <wh-question about the Rs of {S}>? Name one [R]. Answer:` | Two-sentence question ending in `Name one` |
| F17 Q-NAME | `Question: Name [a / one / one of] R(s) <postmodifier or possessive with {S}>. Answer:` | Imperative `Name`. Possessive and postmodifier variants are one frame |

## Frame novelty

For a scope (a set of relations), a **held-out** sentence is `frame_novel` when no **build** sentence of
**any** relation in that scope has the same frame. Stress sentences are neither build nor held-out and are
not counted on either side. Scopes: all country relations; all people relations; the GQ3 pilot set (five
primary and four single-object country relations).

Every decoding result on held-out sentences is reported twice: on all held-out sentences and on the
frame-novel subset. A relation with no frame-novel held-out sentence in a scope is **unavailable** for the
frame-novel analysis in that scope. Nothing is substituted.
