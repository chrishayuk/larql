# GRAPH-ADDR-0 GQ3 — development decoding pilot: rules (DRAFT r8, not frozen, not run)

Drafted 2026-11-22 under the owner's GO to write the protocol. **No GO to execute.** Nothing here has been
run; no captured activation has been read. This is a development pilot: no verdict, no bar, and nothing
chosen here carries into the main study without a fresh split.

**r2** applies an independent review of r1 (a language model in a fresh context; findings in
`GQ3-review-r1.md`). The largest change: r1's joint test compared error co-occurrence with permutation
nulls, which does not test pair-specific information. It is replaced by a direct interaction test (§6).

**r3** applies the owner's review of r2 (approved for model-free preparation, interaction test kept): the
interaction test is restricted to non-initial subjects and to pair means with the same statement and
question composition in both splits; an object-sharing diagnostic is added; the synthetic tests must cover
additive, frame, object and pair cases; a timing and memory pilot with a hard cap precedes any run.

**r4** applies the corrections the owner approved after the first synthetic run and the implementation
review (`GQ3-corrections-proposed.md`, A1–A2, B1–B10, C1–C4, with two refinements):

- Layer 0 stays in every curve but cannot be chosen as the headline entity layer. Entity results give
  three numbers: absolute accuracy, the difference from layer 0, and the difference from the
  admission-reference baseline (§4).
- The pair-reference against composite comparison is descriptive only and is flagged uninformative when the
  composite is at 0.95 or above (§6 step 6).
- The primary interaction test uses frame-novel held-out sentences only. That leaves five of the nine
  relations; the other four are unavailable for it and are listed (§6 step 0).
- The object-sharing diagnostic is given per relation, only where at least 10 pairs of build entities share
  an object. Every relation carries an interpretation: `object-like`, `unresolved (object vs pair cannot be
  separated)` or `unavailable` (§6 step 7).
- Centring, baselines, tie-breaks, capture integrity checks and several definitions are pinned (§3, §5).
- The answer rule now has frozen tables built from the annotations alone (§7, `ANSWER-rules.md`).

**r6** applies the owner's decisions on the freeze candidate: the five-relation frame-novel interaction
test is accepted as primary; the all-held-out test is exploratory and feeds neither the verdict nor any
layer choice; the power statement is narrowed to the synthetic generator; a bare number is a calling code
only in telephone-code context. No decoding definition, statistic or threshold changes.

**r7** applies the owner's decisions on the third independent review (verdict: not fit to freeze). The
interaction statistic, its permutation nulls and every threshold are unchanged.

- The capture reader is fail-closed and checks the capture against expectations pinned in the analysis
  script, not against the manifest alone (§3).
- Entity layer selection uses the 16 build entities as its only candidates and reads no held-out entity's
  row (§4).
- The report generates its caveats itself (§6 step 5), and every secondary or residual interpretation is
  prefixed.
- The answer rule is replaced by a narrow one: a match is one complete annotated answer in the answer
  position; an annotated value present in any other way is unresolved (§7). The unresolved rate is
  reported per relation, and a pair can be undetermined.
- The synthetic suite is larger and every required case must pass before anything is frozen (§8).

**r5** applies the second independent implementation review (`GQ3-corrections-round2.md`). No decoding
definition and no threshold is changed. Changed: the answer rule's wording (§7), the interpretation and
reading strings (§6), the reader's checks (§3), a detectable-size sentence for a null pair result (§6),
and the list of synthetic gates (§8).

**r8** (owner, 2026-11-23, after the targeted acceptance review failed the r7 scorer on open-vocabulary
retractions and hedges) changes the answer ENDPOINT only (§7, `ANSWER-rules.md`): the label scores the
**first stated answer**, which is a different measurement from the model's final asserted answer and from
factual accuracy. Later retractions and hedges are tagged and counted, never scored. The interaction
statistic, decoder, permutation nulls, thresholds, entity split and capture reader are unchanged
(`gq3_analysis.py` keeps sha256 `2f9d7c08…`).

## 1. Question

At the FFN input row of the unedited Gemma 3 4B IT, can the relation and the entity of a prompt be recovered
on sentences not used to build the references, beyond what the text gives? Good decoding would show
recoverable information. It would not show a graph-like computation.

## 2. Fixed inputs

| Item | Value |
|---|---|
| Entities | 24 countries drawn by seed 20261122 from 26 eligible: GW-V2 training subjects with every relation, not GW-V2 held-out, not GQ1 construction entities, and with a usable surface form. Three are excluded for surface form, by a rule fixed here: two names need the article "the", one is ambiguous with another well-known entity (`pilot_entities.json`). First 16 **build**, last 8 **held-out** |
| Relations | Primary: currency, official language, form of government, time zone, lowest point. Single-object: capital, calling code, internet domain, highest point. Reported apart. No held-out relation |
| Evaluated sentences | The 29 build and 32 held-out sentences of those relations in `templates_final_v5.json`. Stress sentences are not used |
| Admission sentences | 19 per country, the same for all: 11 carriers, 4 driving side, 4 anthem. The one admitted borders sentence is not used |
| Prompts | 24 × (61 + 19) = 1,920, raw text with BOS |
| Run | Natural inference, exact BF16, the capture tool qualified in GQ2 |
| Captured | FFN input row and post-FFN residual, every layer and position (21,927 token positions, about 15.3 GB). Two position classes are analysed |
| Answers | A separate natural run continues each evaluated prompt greedily for 8 tokens, for §7 only; the decoded text, plus one line break if generation ended on an end-of-sequence or end-of-turn token (r8) |

**Positions.** The subject's token span is found from tokenizer character offsets, never by counting.

- **Final position:** the last prompt token. No evaluated sentence ends with the subject.
- **Subject position:** the last token of the subject's span.
- **Sentence-initial subjects are a different token class.** A name at the start of a sentence is split
  differently from the same name after a space (16 of the 24 names change length). Subject-position
  results are therefore given for **non-initial** sentences (50 of 61 evaluated) as the main reading and
  for sentence-initial sentences (11) apart. References are built within the same class. Only capital,
  calling code and internet domain have a sentence-initial build sentence, so in that class relation
  decoding is scored for those three relations only, with those three as candidates, and the other six
  are **unavailable**.

## 3. Decoder (no fitting)

For a layer `ℓ`, a position class `p` and, at the subject position, a token class:

- **Centring.** Evaluated rows have the mean evaluated **build** row subtracted: the 16 build entities ×
  the build sentences **of the class being decoded** (29 at the final position, 25 for non-initial
  subjects, 4 for sentence-initial subjects), each sentence weighted equally. Admission rows have
  subtracted the mean, over the **16 build entities**, of exactly the admission prompts that the reference
  version uses: the carriers-only references are centred by the carriers' mean, the all-prompt references
  by the mean of all admission prompts of the class. No mean ever includes a held-out entity or a held-out
  sentence.
- **Relation reference:** the mean over build sentences of the per-sentence mean over the 16 build
  entities, so each sentence counts once.
- **Entity reference**, for all 24 alike, from admission prompts only. Reported side by side: **carriers
  only** and **all admission prompts**. At the final position only admission sentences that do **not** end
  with the subject are used (6 carriers and the 8 relation sentences), so a final-position reference is
  never a subject-token row.
- **D0:** highest cosine similarity; ties go to the first label in a fixed alphabetical order (relations
  by name, entities by label). The same tie-break is used by every decoder, DP and DC included. Relation
  candidates: the stratum's relations (5 or 4), and separately all 9. Entity candidates: **always all 24;
  chance is 1/24; no 8-way restriction is reported.**
- **DT:** D0 on layer-0 rows. **DC (composite):** scores a pair by the sum of its entity and relation
  similarities; it is reported with the same candidate pairs as DP (build entities × relations) and also
  with all 24 entity references. **DP:** one reference per (entity, relation) pair from build sentences.
  A supplementary additive composite **DA** (entity and relation main effects of the pair references) is
  reported beside them and labelled supplementary.
- **Capture integrity: fail-closed (r7).** Before any row is read the analysis verifies the capture. Any
  failure, a malformed file included, ends the run with a message that starts `REFUSED:`; no report is
  written and no other error escapes.
  - **Pinned in the analysis script, independent of the manifest:** 34 layers; hidden size 2,560; the
    sha256 of the bank (`4e3f03f2…`). The synthetic tests have their own pins (4 layers, hidden 96).
  - **Manifest:** complete (schema, status, cells, positions, layers, hidden, layout, the sha256 of both
    row files and of the index, bank hash, tokenizer hash; for a real capture also the byte counts and
    `steps_differing_with_capture`); schema and layout strings as expected; layers and hidden equal to the
    pins; bank hash equal to the bank that is read and, for a real capture, to the pinned bank; tokenizer
    hash equal to the bank's; a real capture changed no model output (`steps_differing_with_capture` 0,
    in the manifest and on every index line).
  - **Index:** its sha256; one well-formed line per bank cell **in the bank's order**; contiguous
    positions; token ids and token counts equal to the bank's; each cell's subject and final positions
    inside its own prompt.
  - **Rows:** file size equal to positions × 34 × 2,560 × 4; sha256; **every value finite** (the whole
    file); no row that is read entirely zero; the residual rows not the same bytes as the FFN-input rows.
  - A manifest whose status is "synthetic" is read only under an explicit `--synthetic` flag, and a real
    one never under it.
  - The corruption cases of the third review are permanent regression tests (`test_gq3_analysis.py`).
- **Report integrity (r5).** The report records the sha256 of the bank, of the analysis script and of the
  capture manifest (and of the answers file when one is used). It holds no timing and no absolute path,
  so two runs on the same inputs are byte-identical; timings go to a side log.
- The post-FFN residual gets the identical treatment as the secondary comparison.

**What "held-out entity" means for entity decoding.** Every entity, held-out or not, has a reference built
from its own admission prompts, so this is identification among 24 supplied references. It is not
recognition of an unseen entity. What is tested is transfer from admission contexts to evaluated-relation
contexts. A held-out entity differs only in that none of its evaluated prompts entered a centring mean or
a relation reference.

## 4. What is reported, each separately

Curves over all 34 layers at both position classes, descriptive, without p-values.

1. **Relation** on held-out sentences: build entities, and held-out entities.
2. **Entity** on evaluated prompts: build and held-out entities; carriers-only against all admission
   prompts; by evaluated relation.
3. **Joint**: entity and relation both correct, with the product of the two accuracies beside it. Entity
   from the all-admission references (24 candidates), relation with 9 candidates. This is descriptive. It
   is not a test of pair-specific information (§6).
4. Subject position against final position for each.

Each with: the frame-novel subset (`frames/frames.json`); the ablation without tagged sentences, with
references rebuilt; primary and single-object strata apart; per-entity values and a confusion matrix,
since three held-out countries are neighbouring Arabic-speaking states with build neighbours.

**Layer for any quoted number.** Chosen on build entities and build sentences only, by
leave-one-build-sentence-out; ties go to the lower layer. The quoted number is then read on held-out
entities and held-out sentences.

- Relation: relation accuracy (9 candidates) at the final position. All layers are eligible.
- Entity: entity accuracy (all-admission references), chosen **separately** for the subject position
  (non-initial class) and for the final position. **The candidates are the 16 build entities only (r7).**
  No row of a held-out entity, admission or evaluated, enters the choice; a regression test replaces all
  of them with noise and requires every selection score to be exactly unchanged. The chosen layer is then
  evaluated with the full 24 candidates. **Layer 0 is not eligible**: it is the token layer, and a
  layer chosen there would quote the token baseline as the result. Layer 0 remains in every curve.

**Entity results are three numbers, never one** (owner, r4), at each of the two positions:

1. **Absolute** identification accuracy among the 24 references.
2. **Difference from layer 0**: the same decoder on the same prompts at layer 0 (DT). A model can carry the
   subject's name from its input to any layer without doing anything relational; this number says how much
   of the result the input tokens already give.
3. **Difference from the admission-reference baseline.** The baseline is how well the references identify
   their own kind of context: each admission sentence of the class is left out in turn, references are
   rebuilt for all 24 entities from the remaining admission sentences (centred by the build entities' mean
   over those remaining sentences), and the left-out sentence's 24 prompts, centred by the same mean, are
   identified among the 24. It is computed for the carriers-only and the all-prompt versions, at the same
   layer and class. The difference (evaluated-context accuracy minus this baseline) is the cost of moving
   from admission contexts to relation contexts.

**Uncertainty.** Percentile bootstrap, 2,000 resamples, references fixed: over sentences and over entities
separately. With eight held-out entities the resolution is one eighth; per-entity values and exact ranges
are printed and the entity intervals are described as indicative only.

## 5. Baselines and controls

- **Text baselines**, each a lookup table fitted on build sentences (majority relation per feature value,
  global majority otherwise; ties to the first relation alphabetically), scored on the same held-out
  prompts as the decoder: in a class where only some relations have a build sentence, both are scored on
  those relations only. Lengths are in tokens excluding the subject span.
  - Final position: final token; final token + length + subject-to-end distance.
  - Subject position: the **prefix** (the text before the subject, and whether anything follows it). At the
    subject token the confound is the prefix, such as "Among" or "In", not the final token.
  - The strongest applicable baseline is the bar.
- **DT** for entity decoding. Entity accuracy that DT matches is the name.
- **Shuffled labels**, 1,000 times: relation labels permuted across build sentences, entity labels across
  entities. Used as the empirical chance band on every curve.
- **Relation under a change of entity:** references from build entities 1–8 scored on 9–16 and on the
  held-out eight, and the reverse.
- **Causal-order diagnostic:** in sentences where nothing but the subject and a neutral prefix precede the
  subject token, relation decoding at the subject position is expected to match the prefix baseline. A
  prefix is **neutral** when build sentences of at least two relations begin with it, or when it is empty.
  A difference is investigated before it is interpreted.
- **Frame mix.** Build sentences are 2 to 5 per relation with different statement, question and position
  mixes, so a relation reference also carries its frame mix. Relation results are therefore also given for
  questions and statements apart. This is a stated limit, not removed.

## 6. Pair-specific information: the interaction test

**Why r1's test was dropped.** Whether entity errors and relation errors fall on the same prompts says
nothing about whether the pair is represented as such, and additive difficulty alone passes it.

**Test, on build entities, at one pre-chosen layer and position** (the relation layer of §4, final
position):

0. **Comparable averages.** Only sentences whose subject is not sentence-initial are used. A pair's mean is
   the average of its statement mean and its question mean, in the build split and in the held-out split
   alike, so every pair mean has the same composition whatever the relation's sentence mix. Every entity
   sees the same sentences for a relation, so sentence and frame effects fall into the relation main
   effect.
   - **Primary test: frame-novel held-out sentences only** (owner, r4). A held-out sentence whose frame
     also occurs among build sentences could carry an entity-by-frame effect into the statistic. A
     relation needs a non-initial statement and a non-initial question among its build sentences and
     among its **frame-novel** held-out sentences. **Available: official language, time zone, lowest
     point, capital, highest point (16 × 5 = 80 pairs). Unavailable: currency, form of government, calling
     code, internet domain**, each because it has no frame-novel held-out question. This is not relaxed.
   - **Exploratory secondary test: all held-out sentences**, all nine relations (144 pairs), labelled
     "secondary, not a finding" and open to the entity-by-frame effect. It never substitutes for the
     primary test, **contributes nothing to the primary result and is not used to choose a layer, a
     position or a row type** (owner, r6). The four relations missing from the primary test are reported
     there as unavailable, whatever the exploratory test shows for them.
1. From **build sentences**, compute each pair's mean centred row and remove the entity and relation main
   effects (two-way decomposition `h = μ + E_e + R_r + I_er`). What remains is the pair's interaction
   vector.
2. Do the same, independently, from **held-out sentences**.
3. **Statistic:** the mean, over pairs, of the cosine between a pair's two interaction vectors.
4. **Null:** the same statistic after re-pairing. One permutation of the 16 entities is applied to every
   relation (16! arrangements), and separately one permutation of the relations to every entity. Each
   keeps both main effects and whole-entity or whole-relation structure intact and breaks only the
   pairing. The entity null is sampled: 10,000 draws, one-sided `p = (1 + count ≥ observed) / (1 + draws)`.
   The relation null is sampled the same way when it has more than 10,000 arrangements (nine relations:
   362,880). **With five relations it has only 120 arrangements, so all 120 are enumerated and
   `p = count ≥ observed / 120`, the identity included.** Its smallest possible value is 1/120 = 0.0083:
   the primary test can pass the relation null at 0.01 only if no other arrangement reaches the observed
   statistic. This is a stated limit of the frame-novel restriction. **A positive result therefore needs
   the true pairing to beat all 119 others, and a failure to detect an interaction is weak evidence: it
   is reported with this limit beside it and is not read as absence** (owner, r6).
5. A pair effect is noted only if the statistic exceeds **both** nulls at 0.01 (a null value within 1e-12
   of the observed statistic counts as reaching it, in both nulls). Otherwise the result is
   "no pair-specific component detected; this does not establish absence".
   - **Caveats are generated by the analysis, in the JSON and the text report, beside every interaction
     result (r7). They are part of the result, not commentary:**
     - the relation-permutation null has only 120 arrangements, so its smallest possible p is 1/120
       (whenever the null is enumerated);
     - a failure to detect an interaction does not establish that none is present (whenever no pair
       effect is noted);
     - synthetic detection rates describe the synthetic generator only and do not establish an
       equivalent detection threshold for real model activations (always), with the measured counts
       quoted from `synth_rates.json` when it is passed with `--rates` (required for the real run);
     - the result is secondary, not a finding, and contributes nothing to the primary result or to any
       choice of layer, position or row type (exploratory test; residual rows).
   - **A null result carries a detectable-size statement (r5).** The report quotes the synthetic power
     sweep beside it, in this form: "In the synthetic sweep (96 dimensions, noise 0.15 per dimension,
     entity and relation components of unit length, 80 pairs) a pair component of relative amplitude A
     was flagged in N of 100 simulated runs, and one of amplitude B in M of 100. This does not establish
     an equivalent detection threshold for real model activations." A, B, N and M are read from
     `synth_rates.json` (at this draft: amplitude 0.3 flagged in 100 of 100 runs for a pair component and
     for an object component; amplitude 0.15 in 17 of 100 for each). **No sentence of the form "no
     component at or above size X" is written about the model** (owner, r6). A null result is never
     worded as absence.
   - **Readings (r5).** The primary test on the FFN-input rows is the only one that can be a finding.
     Every reading **and every per-relation interpretation** of the secondary (all-held-out) test, and
     of either test on the residual rows, begins "secondary, not a finding:" (interpretations: r7).
6. **DP against the composite, descriptive only** (owner, r4), on build pairs' held-out sentences. When the
   composite is at 0.95 or above the comparison is flagged **uninformative**: a per-pair reference cannot
   beat a composite that is already at ceiling, whatever the rows contain. "DP no better than the
   composite" is never read as "no pair-specific information". The interaction test is the only pair test.

7. **Object-sharing diagnostic, per relation** (owner, r4). Within one relation, compare the cosine
   between interaction vectors of two *different* pairs (one from each split) when the two entities share
   an annotated object and when they do not; the null permutes the entities' object sets within the
   relation; positive at 0.01.
   - A relation is **available** only if it is in the test and at least **10 pairs of build entities**
     share an object for it (fixed here from the annotations, before any synthetic or real output). Among
     the 16 build entities: form of government 28, time zone 12, official language 7, currency 6, lowest
     point 1, highest point 1, the rest 0. So in the primary test only **time zone** is available; in the
     secondary test, time zone and form of government.
   - **When no pair effect is noted, every interpretation is "not applicable: no pair effect noted"**
     (r5): there is nothing to interpret, and the diagnostic's numbers are kept for the record only.
   - Otherwise every relation in a test carries one **interpretation**:
     - `object-like`: available and positive. Pairs that share an object have alike interaction vectors.
     - `unresolved (object vs pair cannot be separated)`: available and not positive. A null here is
       **not** evidence that the component is unrelated to the object.
     - `unavailable`: too little sharing to ask.
   - Within any relation, pairs whose object is unique to them are always `unresolved`: an object held by
     one pair looks exactly like a pair-specific component. The report counts shared-object and
     unique-object pairs and gives the mean cosine for each.

**What a positive result would and would not mean.** It would show information specific to the pair that is
stable across sentence wording, and it is called **stable pair-specific information**, never an address.
The most likely such information is the **answer itself** (the object). The pilot cannot separate the two. The result is therefore also split by whether the model
gave the annotated value as its first stated answer (a pair is **answered** when at least half of the prompts that entered its
two means are scored match, **unanswered** when otherwise at least half are scored no match, and
**undetermined** when neither holds; r7; first-answer endpoint, r8), and described as pair-specific information, with the answer named as the
leading explanation. No report field or sentence calls it anything else. Multiplicity: one layer, one position, one row type; the residual stream version is
labelled secondary.

## 7. Answer accuracy, kept apart

- **Frozen tables and rule** (`answer_tables.json`, `ANSWER-rules.md`, `score_answers.py`), built from the
  annotation snapshot alone. No model continuation was consulted in writing them, and they are frozen
  before any answer run.
- **The endpoint (r8, owner): the FIRST STATED ANSWER.** It is not the model's final asserted answer and not
  its factual accuracy; the three are reported apart and never used interchangeably. Full statement in
  `ANSWER-rules.md`; in short:
  - the first answer is extracted by a fixed rule: it begins the continuation, after at most three lead-in
    words from a closed list, and ends at an answer boundary. The continuation is never searched for a
    matching value elsewhere: later text can make a label unresolved, never match;
  - **match**: the first answer is one complete annotated value of the pair (a label; a currency's or a
    peak's short form no other value of the 197 countries shares; a cleanly written UTC or GMT offset; the
    calling code with "+" or "00", or bare with at most three digits; the dotted domain), followed by an
    answer boundary, with no competing value in its first sentence (for time zone, calling code and domain,
    whose format can continue across punctuation, in the whole continuation);
  - uncertainty **before or within** the first answer keeps it **unresolved**: a lead-in that is not on
    the list ("Maybe Dakar", "Not Dakar"), interrogative order ("Is it Dakar?"), a question mark closing
    the answer ("Dakar?"), a second candidate joined to it ("Dakar or Porto-Novo", "Dakar, Porto-Novo"),
    the value being part of a longer phrase ("Dakar Rally");
  - **truncation**: the bare end of the text is not an answer boundary, so a continuation that stops at or
    inside the value is **unresolved**, never forced into a match. The answer runner writes a line break
    after the text when generation ended on an end-of-sequence or end-of-turn token;
  - what follows the first answer's boundary (retractions, hedges, questions, other values) does **not**
    change the label. It is **tagged** (clean, continues, retraction, hedge, question, other value later,
    own value later) with closed word lists, so the tag counts are a lower bound, descriptive only, and
    used in no decision;
  - **no match**: no annotated value of the pair in any form, or (label relations) the first answer is
    cleanly another country's value of the relation with no own value in its sentence.
- Outcome per prompt: match, no match or unresolved. Unresolved is never a match and never a failure.
- **Adversarial bank** (`answer_adversarial.json`): every counterexample the reviews found, none of which
  may score match, and invented clean answers that must. It is a permanent test.
- **Reported with the outcomes:** per relation and overall, the three counts and the **unresolved rate**
  over all evaluated prompts (analysis report), and the tag frequencies per relation and outcome (scorer
  output, `score_answers.py score ... OUT_TAGS.json`). An answers file that does not score every evaluated
  prompt is refused.
- The rule is not a measure of answer accuracy: it gives up recall to keep match clean, and a high
  unresolved rate is expected. Match counts are always given with the unresolved count. First-answer match
  rates are reported as first-answer match rates, never as factual accuracy.
- Even a clean first-answer split cannot separate an emerging answer representation from an already
  retrieved object, nor either from an address: a pair interaction that follows the first answer is
  consistent with all three. That needs causal intervention, which GQ3 does not do.
- Used only to split decoding results. It admits or drops nothing.

## 8. Order of work and integrity

1. **Bank.** Build it; check token ids, subject spans by offsets, and exclusions, without a model.
2. **Analysis.** Implement these rules; unit tests for the pure functions.
3. **Synthetic tests.** The analysis is run on synthetic rows in the capture file format, with the real
   bank's sentence structure. Expectations and thresholds are written first (`SYNTH-expectations.md`).
   Required cases:
   - nothing planted: every decoder at chance, no pair effect;
   - additive entity and relation effects only: both decoded, entity decoded at a planted layer above 0,
     **no** pair effect;
   - frame effects under the real unbalanced sentence mix, an entity-by-statement/question effect and an
     entity-by-frame effect, **each with both signs**: **no** pair effect in the primary test;
   - an object-only component from the real annotations: pair effect detected and time zone `object-like`;
   - a genuine pair-specific component: pair effect detected, no relation `object-like`, time zone
     `unresolved`;
   - the same with weak entity and relation signals: the pair reference beats the composite and the
     comparison is flagged informative;
   - shared against unique objects at controlled frequencies: shared-object pairs `object-like`,
     unique-object pairs `unresolved` although their interaction is stable;
   - text-only structure with a relation-predictive final token and prefix: decoders do not beat the text
     baselines; entity at chance above layer 0.
   - **r5, single run:** a component that passes one null only (entity-distinguishing, the same up to sign
     for every relation of an entity): **no** pair effect and every interpretation "not applicable";
     residual rows and the secondary test read "secondary, not a finding"; the sentence-initial class, the
     causal-order diagnostic, the half-split relation control, the tagged ablation, the answer split
     (with a synthetic answers file) and an admission-reference baseline below ceiling each have a stated
     expectation; the reader refuses a synthetic capture without the flag and an index with a missing,
     repeated or extra id; a second run gives a byte-identical report.
   - **r5, many seeds, false-positive rate (required):** the primary decision rule over 200 seeds in each
     of five null cases (nothing; additive; entity-by-question with both signs; an entity-by-structure
     effect shared by build and held-out sentences): **at most 6 flags in 200 in each case**.
   - **r5, many seeds, power (reported, no criterion):** detection rate of a pair component and of an
     object component at seven amplitudes, 100 seeds each; quoted with any null result (§6 step 5).
   - **r7, single run:** every interaction result carries the generated caveats (synthetic power always;
     absence exactly when no pair effect is noted; the 120-arrangement limit in the primary test; the
     secondary caveat on the exploratory test and the residual rows and not on the primary); every
     secondary and residual interpretation is prefixed and no primary one is; the caveats appear in the
     text report; with a synthetic answers file the outcomes are reported per relation with an unresolved
     rate and no pair is undetermined.
   - **r7, unit tests (required):** the reader refuses every corruption of the third review and accepts a
     well-formed capture; layer-selection scores are unchanged when all held-out entities' rows are
     replaced by noise; the adversarial answer bank never scores match and the clean answers do.
   **If any required case fails, work stops and the failure is reported. No threshold or expectation is
   changed to obtain a pass.** A code bug may be fixed and the whole suite re-run, with both results kept.
4. **Independent review** of the implementation against these rules.
5. **Freeze** the bank, these rules, the answer tables and the analysis script, with hashes, only if every
   required case passed and the review is closed. The owner approves the freeze.
6. **Timing and memory pilot, on the real capture path** (needs its own GO): 40 prompts drawn from the
   frozen bank across sentence lengths (`gq3_timing_pilot.json`). The full run is projected from it.
   **Cap: 8 hours of wall time and 12 GB for the capture, 3 hours for the answer run.** If the projection
   exceeds a cap the pilot stops there; the run is not extended.
   The pilot's capture is timed and sized only. The analysis reader would refuse it, since it is not made
   from the pinned bank, and it is not decoded.
7. **Capture and analysis** (needs its own GO). Capture once; a second process repeats a 5% sample to
   confirm bit identity. Then the analysis is run on the captured rows, once.

Deviations are listed in the report. An instrument fault ends the pilot as INSTRUMENT with no decoding
result.

## 9. Limits stated in advance

- Eight held-out entities, nine relations, countries only: a pilot. No relation generalisation, no unseen
  pairs, no unseen entities in the strict sense.
- Names are mostly one token after a space, so entity decoding at the subject token is close to reading
  the token; DT is the comparison that matters.
- Entity references at the final position come from 14 sentences that end differently from the evaluated
  ones. Weak entity decoding there may reflect the reference.
- Form of government has no subject-early build sentence; cells that need that contrast are unavailable.
- The primary interaction test covers five relations and 80 pairs, and its relation null has 120
  arrangements. The object-sharing diagnostic can speak for time zone only in that test. For every other
  relation, and for every pair with a unique object, object and pair cannot be told apart.
- The answer tables hold labels and rule-made variants, not human aliases. Alternative spellings and names
  the snapshot does not list will score as no match. The rule is strict: a correct answer given inside a
  sentence, before a list or cut off by the 8-token limit scores unresolved, so the answered/unanswered
  split may rest on few pairs. A first answer followed by a retraction still scores match (r8): the split
  is by first stated answer, not by what the model finally asserts. A bare number of at most three digits that opens the continuation is read as a
  calling code on the strength of the prompt.
- The primary test's power is known only for the synthetic generator (§6 step 5); no detection threshold
  is established for real activations.
- Frame mix differs between relations (§5).
- Sentence review was by language models and the owner; this protocol's review was by a language model.
- The build is an uncommitted worktree, accepted by the owner for this pilot only.
- Cost: about 1,920 capture passes plus 1,464 answer passes, roughly five to seven hours in one process of
  about 10 GB.
