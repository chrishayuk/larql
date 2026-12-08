# GRAPH-ADDR-0 — qualification: relation check, wording review and GQ1

**Run 2026-11-21 under the owner's GO.** Untracked working note. The study itself is not frozen, registered,
implemented or run. GQ2 was not started.

## What was and was not done

- **Done, annotation-only:** the shared-object and coverage check for the primary country relations, with the
  GW-V2 held-out exclusion applied by name from the public split labels (names and labels only).
- **Done, no model:** two blind reviews of 80 candidate relation phrases for meaning and naturalness.
- **Done, model run (GQ1):** 696 prompts through the unedited Gemma 3 4B IT container, natural inference,
  exact BF16. Answers only. No activation was kept, no decoder was fitted, nothing was edited.
- **Not done:** GQ2 (capture smoke test); any address decoding.
- **Files:** `bench/graph-addr-0/qual/` (rules, review sheet and reviews, bank builder, analyses, reports);
  run outputs in `~/chris-models/graph-addr-0-qual/`.

## 1. Primary country relations (G12)

128 countries have all thirteen relations and are not GW-V2 held-out subjects. 37 of them are GW-V2 training
subjects.

| Relation | Countries sharing an object | Countries with an unshared object | Shared-object rule |
|---|---:|---:|---|
| currency | 37 | 91 | met |
| official language | 95 | 33 | met |
| form of government | 124 | 4 | met, with few unshared; applies to 160 countries overall |
| time zone | 117 | 11 | met |
| lowest point | 62 | 66 | **met** |
| plug type | 128 | 0 | **not met**: every plug type is shared, so no country has an unshared object |

- **Lowest point is confirmed** for the primary set. **Plug type is not.** It could enter under a rule that
  looks at a country's whole set of plug types (47 distinct sets), or be replaced.
- Currency answers contain the country's name for 50 of 128 countries ("Angolan kwanza"), a partial lexical
  leak that needs a control.
- 16 of the 621 people in the snapshot have no English label and are unusable; the people counts in the
  earlier note are that much too high.

## 2. Semantic review of the wording (G13)

**Method.** Rules were written before the reviews were read (`GQ1-rules.md`). Two reviewers rated every phrase
against the relation's definition, blind to which phrase was the drafted one, and were told to ignore whether
any model knows the answer. **The reviewers are language models in fresh contexts, not people.** A phrase
passes for the build or natural tier only if both rate the meaning "same" and the wording natural, and it is
two tokens.

**Result: the drafted template design does not survive.**

| Outcome | Relations |
|---|---|
| Build and natural phrase both pass | currency, capital, highest point, notable work |
| Build passes, no natural alternative passes | official language, time zone, lowest point, plug type, calling code, educated at |
| No build phrase passes | form of government, internet domain, continent, occupation, field, award, language |

Three causes account for nearly all failures:

1. **Multi-valued relations cannot be asked with a singular noun phrase.** "The main occupation of X" asks for
   one principal occupation, which is narrower than "an occupation of X". Both reviewers marked every
   occupation, award and language phrase narrower. These relations need a different sentence form.
2. **Many relations have one standard name.** "Time zone", "lowest point" and "calling code" have no natural
   synonym. The alternatives change the meaning: "local time" is the clock reading, "lowest elevation" is a
   number, "country code" is also the ISO code.
3. **The two-token limit excludes the natural wording.** "Form of government", "field of work" and "dialling
   code" pass on meaning and are three tokens.

The reviewers also rated two frames awkward: "Regarding {S}: the {R} is" (one reviewer) and "As for the {R},
that of {S} is" (both). Present-tense "is" reads slightly oddly for deceased people.

## 3. GQ1: how the model answers under the admitted wording

**Bank.** Only relations with a passing build phrase entered: eight country relations and two people
relations, on eight construction-only entities per domain. Countries were drawn from GW-V2 training subjects.
The build phrase was run in all six frames; passing natural and stress phrases in the three held-out frames.

**The pre-fixed first-token score failed, as the owner warned.** It counted an answer valid only if the first
generated token started an annotated value. The model answers "the Kwanza", so currency scored 0% while the
answers were right. I added a second score **after seeing that**: the four-token continuation contains a
distinctive word of an annotated value. It is post hoc and still misses formats such as "UTC+1" against
"UTC+01:00". Both are reported in `bench/graph-addr-0/qual/`.

Share of held-out-frame prompts whose continuation contains a valid answer:

| Relation | Build phrase | Natural phrase | Stress phrase |
|---|---:|---:|---:|
| capital | 1.00 | 0.96 (national capital) | 0.42 (governing seat) |
| currency | 0.92 | 0.92 (monetary unit) | 0.83 (legal tender) |
| official language | 1.00 | none passed | 0.83 (state tongue) |
| highest point | 0.62 | 0.50 (highest peak) | none passed |
| notable work | 0.29 | 0.33 (famous work) | 0.33 (famous creation) |
| educated at | 0.17 | none passed | 0.17 (school attended) |
| calling code | 0.58 | | |
| lowest point | 0.17 | | |
| time zone | 0.12 | | |
| plug type | 0.00 | | |

- **Semantically admitted natural phrases behave like the build phrase.** In all four cases the answer rate is
  within about 0.1, and for capital the model gives the same first token in 96% of prompts.
- **A phrase the reviewers called awkward did break the model's reading.** "Governing seat" drops the capital
  answer from 1.00 to 0.42. The reviewers' naturalness rating predicted this without using the model.
- **The model's knowledge varies far more than the wording does.** It answers capital, official language and
  currency, and mostly does not produce the annotated lowest point, time zone, plug type, university or work.
  Part of that is the scoring, part is knowledge, and part is the frame: "The notable work of X is" is
  continued with a description, not a title. This is the reason accuracy cannot admit or reject a template.
- **Frames differ little in answer rate** (0.39–0.55 across the six). The question form is lowest and starts
  its answer differently: the first token matches the plain form's in 31% of prompts.

**Address decoding was not measured.** Nothing here says whether the activations identify the pair, including
for the relations the model answers badly. Those are the cases of most interest for a graph-backed memory.

## Limits

- Eight entities per domain, and only two people relations entered, so the people domain is barely tested.
- The reviewers are models. Their agreement is not a human judgement, and the owner's reading is final.
- Four generated tokens and a word-match score; several relations are scored poorly by both measures.
- The runner is a research-branch binary, not a pinned release.
- The eight countries and eight people are now construction entities and must not be evaluated
  (`gq1_bank_manifest.json`).

## What this changes

1. **The two-token noun-phrase template design should be replaced.** A workable direction: vary the sentence
   frame and syntax, not the noun; give multi-valued relations a "one of" form; control prompt length with
   the position-only baseline and matched fillers instead of forcing every phrase to two tokens.
2. **The people domain needs the most rework.** Four of its six core relations have no passing build phrase.
3. **Scoring of answers must use the answer's likelihood or the full string**, not the first token.
4. **Naturalness review comes before any model run.** It was cheap and it predicted the one clear failure.

## GQ2 status

Not started, for two reasons.

- **No fixed capture bank.** The template bank it would draw from has just failed review.
- **No capture path for the specified activation.** The built tools record the post-FFN residual carrier. The
  draft specifies the FFN input row and `a(h)`. Capturing those needs new code and a build, or a decision to
  capture the residual carrier instead.

---

# Round 12 addendum (2026-11-21): template redesign and capture path

Under the owner's decisions G14 (redesign) and G15 (implement capture). **No GRAPH-ADDR-0 prompt was put to
a model in this round.** GQ2 stays on hold.

## 4. Template redesign (G14), model-free

**Design.** Complete sentences. The relation keeps its standard name and the sentence varies. Multi-valued
relations ask for one valid value ("One of the time zones used in X is", "Name one award received by X").
People are in the past tense. Statements and questions appear in both the build and the held-out split.
Files are in `bench/graph-addr-0/templates-v2/`.

**Review.** The rule was fixed before any review (`REVIEW-rules-v2.md`): both reviewers rate the meaning
"same"; neither rates the wording awkward and at least one rates it natural; for a multi-valued relation both
say every annotated value is a correct completion. A relation qualifies with at least two build and two
held-out templates, including a statement and a question in each split. Reviewers were two language models
in fresh contexts, blind to relation name, split and tier. **They are not people; the owner's reading is
final.**

| Round | Sentences reviewed | Meaning "same" (reviewer A / B) | Relations qualified |
|---|---:|---:|---:|
| First draft | 115 | 108 / 108 | 5 of 17 |
| Rewording of the failures only | 110 | 98 / 97 | **16 of 17** (116 templates admitted) |

- **The first draft fixed meaning and failed on naturalness.** Three wordings never rated natural: the
  two-sentence frame ("X is a country. Its currency is"), indefinite noun statements for people ("An
  occupation of X was"), and the possessive for continent ("X's continent is").
- **What rated natural:** plain statements for single-valued relations, "one of the ... is" and "... included"
  for multi-valued ones, "Name one ..." questions, and "on the continent of".
- **The one relation that fails is the people's language relation.** Its definition is "spoken, written or
  signed". Natural sentences say "spoke or wrote", which both reviewers rated narrower. The sentence that
  carries all three verbs was not rated natural. This is an owner decision: accept "spoke or wrote", restrict
  the relation's definition, or drop the relation.
- **Five country relations qualify but have no subject-early template in one split** (official language, form
  of government, capital, calling code, internet domain). The surviving forms all end with the subject late.
  One more rewording round would be needed to restore the position contrast for them.
- **Stress tier:** only currency, form of government, capital and "educated at" have an admitted stress
  sentence. No awkward wording was admitted.

**Length and position are no longer matched, so the position-only baseline matters more.** On the first
draft, prompt length, final token and subject-to-end distance each identified the relation from build to
held-out templates at or near chance (countries 0.04–0.12 against chance 0.09; people 0.06–0.19 against
0.17). On the unreviewed round-two candidates the best single feature rose to 0.16 and 0.25, partly because
some new sentences end in a relation-specific word (" of" for continent, " at" for "educated at"). **This
check has not been re-run on the admitted set alone and is owed before any capture bank is fixed.**

**Scoring consequence.** Multi-valued forms accept any annotated value, and sentences ending in "included"
or "Answer:" invite lists and articles. Answer accuracy needs full-string or likelihood scoring over all
annotated values. It stays a separate endpoint from address decoding.

**Still open:** plug type now has admitted wording but still fails the shared-object rule; currency answers
often contain the country name; admission-only relations, carrier prompts, two-hop prompts and fictional
entities are not drafted.

## 5. Capture path (G15)

- **Finding:** `main` already exposes the FFN input row, the FFN output, `a(h)` and the post-FFN residual to
  a step observer. Section "GQ2 status" above said no capture path existed; that was true of the built tools
  only. No engine change is needed for capture.
- **Built:** a recording tool in a separate worktree off `main`, uncommitted.
- **Equivalence, on 112 non-graph qualification prompts** (1,101 token steps, exact BF16): capture on
  against no observer, logits bit-identical on every step; repeat in a second process, captures bit-identical
  on 28 prompts; FFN input rows bit-identical to those an independent in-process provider received (37,434
  rows).
- **Primary and secondary:** the FFN input row is primary; the residual after the FFN write is recorded
  beside it as the secondary comparison.
- **GQ2 remains on hold.** It needs the owner's acceptance of the admitted sentences, a fixed capture bank,
  and the length and position baseline re-run on the admitted set.

## 6. Final rewording round and controls on the admitted set (round 13)

Under the owner's decisions G16–G18. Model-free. The admission rule was not changed.

- **Final round:** 38 new sentences reviewed blind by two fresh model reviewers; 37 rated the same meaning by
  each. **All 17 relations now qualify, with 137 admitted sentences** (`templates_final_v4.json`).
- **People's language (G16):** qualifies with the full definition. The admitted wording uses "used" and
  "communicated in", which cover signed languages ("One of the languages used by X was", "Name a language
  in which X communicated"). It has no admitted subject-early build sentence.
- **Position contrast (G18):** restored for official language, capital, calling code and internet domain.
  **Still missing:** a subject-early build sentence for form of government and for people's language. Per
  the decision these are reported and not chased further.
- **Plug type (G17):** marked as a secondary shared-only control; five primary country relations.

**Length and position baselines on the admitted set** (fitted on build sentences, scored on held-out
sentences; mixed subject lengths):

| Stratum | Chance | Length | Final token | Subject-to-end distance | All three |
|---|---:|---:|---:|---:|---:|
| Countries, primary (5 relations) | 0.200 | 0.248 | 0.194 | 0.208 | 0.217 |
| Countries, single-object (4) | 0.250 | 0.256 | 0.250 | 0.304 | 0.288 |
| Countries, all (11) | 0.091 | 0.100 | 0.158 | 0.101 | 0.132 |
| People (6) | 0.167 | 0.176 | **0.393** | 0.247 | 0.216 |

- **Countries are close to chance**, at most 5 points above it in the primary stratum.
- **People are not.** The final token alone identifies the relation at 0.39 against 0.17. The cause is the
  verb-form sentences that rated most natural: they end in a relation-specific word (" at" for "educated
  at", " of" for field, " included", " including"). **Corrected count:** 21 admitted sentences have a final token unique to their relation within their
  domain and split (13 country, 8 people). The "four country" figure first reported was the single-object
  stratum only.
- **Consequence.** For people, a decoder at the final position must be compared with the final-token
  baseline, or the sentences with a relation-specific final token must be set aside as a tagged subset.
  This is a decision for the owner (G19). Naturalness and a neutral final token pull against each other.

**GQ2 remains on hold.** Owed before it: the owner's own reading of the 137 sentences, the G19 decision, and
a fixed capture bank.

**Owner decision (G19), applied.** All sentences are kept; the 21 are tagged in
`templates_final_v4_tagged.json`. Decoder results are reported against the final-token baseline and against
the combined baseline (final token, length, subject-to-end distance), with an ablation that is not used for
selection. On the admitted set the combined baseline scores 0.22 for primary countries (chance 0.20), 0.29
for single-object countries (0.25), 0.13 for all countries (0.09) and 0.22 for people (0.17): on this
simple fit it is weaker than the final token alone for people (0.39), so both are reported and the stronger
one is the bar.

**Prepared for the owner, not run:** a reading sheet of the 137 sentences (`OWNER-REVIEW.md`) and a draft
20-prompt GQ2 bank on construction-only entities (`qual/gq2_bank_draft.json`; 249 tokens; both domains, all
strata, statements and questions, both splits). GQ2 runs only after the owner's reading and a freeze of that
file.

## 7. Owner's reading, GQ2, frames and admission sentences (round 17)

**Owner's reading.** Two sentences rejected: "{S} has its capital in" and "{S} counts among its official
languages". 135 sentences remain; official language and capital keep three build sentences each, including a
subject-early one. 19 sentences are tagged for a relation-unique final token (11 country, 8 people). The
text-feature baselines are unchanged to two decimals except single-object subject distance (0.27).

**GQ2, capture smoke test: passed.** Frozen bank (20 prompts, 249 token positions) and frozen rules
(`qual/GQ2-rules.md`), run twice in separate processes, exact BF16, on a `main`-based build.

| Criterion | Result |
|---|---|
| Logits with capture on against no observer | bit-identical on all 249 steps, both runs |
| Two runs | captures and logits bit-identical (file hashes equal) |
| Row counts and order | 249 positions × 34 layers; position-major, layer-minor |
| File sizes | as computed: 86.7 MB for each of the FFN input rows and the post-FFN residual, 30.6 MB for `a(h)` at layers 6, 17 and 28 |
| Hashes and manifest | every hash recomputed and equal; build, bank, tokenizer and environment recorded |
| Token ids | equal to the bank's |

No row was decoded or inspected; the check reads manifests, the index and file hashes only. The rows stay
unread until GQ3's rules are registered. Limit: the build is the uncommitted qualification worktree, not a
pinned release.

**Frames (G22).** 17 frames, defined before any decoding (`bench/graph-addr-0/frames/FRAMES.md`), merged
generously so that novelty is harder to claim. In the GQ3 pilot set 24 of 32 held-out sentences are
frame-novel and every one of the nine relations has at least two. For people only 9 of 25 are, with one each
for "educated at", award and language.

**Admission sentences for GQ3.** 27 drafted, reviewed blind under rules fixed first. Admitted: 11 of 12
relation-free carriers, 4 of 5 driving-side, 4 of 5 anthem, 1 of 5 borders. Borders is left out for every
country: one sentence is too few, and the annotation mixes land and maritime neighbours. Each country
therefore gets the same 19 admission prompts. All 37 eligible countries have both relations.
