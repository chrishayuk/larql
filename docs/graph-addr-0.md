# GRAPH-ADDR-0 — can Gemma 3 4B's activations address a symbolic graph by entity and relation?

**Status: SCOPING DRAFT r14, 2026-11-21. Read-only research proposal.**
Not a protocol, not frozen, not registered. The study itself is not implemented or run. One bounded qualification check (GQ1) was run on the unedited model under the owner's GO, the templates were redesigned and reviewed without a model, and a capture tool was built and checked for numerical equivalence; see `docs/graph-addr-0-qualification.md`. GQ2 is on hold. Untracked working
draft for owner review.

## Revision log

- **r14 (2026-11-22):** GQ2 accepted by the owner as an instrumentation qualification. GQ3 rules drafted
  and independently reviewed (`bench/graph-addr-0/gq3/GQ3-rules-draft.md`, r2; review in
  `GQ3-review-r1.md`). The review found six blocking faults in r1, all addressed in r2. The rules file
  supersedes the GQ3 summary in §9a where they differ. Execution on hold.

- **r13 (2026-11-21):** owner's reading applied and GQ2 run.
  - Two sentences rejected by the owner; 135 remain and every relation keeps its coverage
    (`templates_final_v5.json`). 19 carry a relation-unique final token.
  - **GQ2 passed** on the frozen 20-prompt bank: every frozen criterion met. It is an instrumentation
    result only; no activation was decoded or inspected.
  - G22 decided: frames classified by syntactic structure; held-out results are reported for the full set
    and for the frame-novel subset, which is not used for selection.
  - GQ3 admission sentences drafted and reviewed: 19 per country. GQ3's joint-decoding test now uses a
    permutation null, and the subject-token check is a diagnostic, not proof of leakage. Execution on hold.

- **r12 (2026-11-21):** owner direction on GQ3 applied (design approved, execution on hold). GQ3 now
  reports relation, entity and joint decoding separately, gives held-out entities a reference that uses no
  evaluated relation, and adds cross-condition and independence controls (§9a). GQ2 is GO in principle;
  its bank and the sentence list are presented for the owner's inspection and are not frozen. A new
  limitation is raised as G22: held-out sentences are held out per relation, not by sentence frame.

- **r11 (2026-11-21):** the owner moved priority to this study. A third qualification step, GQ3, is proposed
  in §9a: a small development-only decoding pilot against the text-feature baselines. It is a proposal and
  is not authorised.

- **r10 (2026-11-21):** owner decision G19 applied; missing position contrasts settled.
  - G19: all 137 sentences stay in the bank; those whose final token is unique to their relation are
    tagged. Every primary decoder result is reported against a matched text-feature baseline (§7).
  - The two missing position contrasts are a documented limitation. Analyses that need them mark those
    cells unavailable; nothing is substituted.
  - Correction: 21 sentences carry a relation-unique final token within their domain and split (13 country,
    8 people), not 12 as first reported.

- **r9 (2026-11-21):** owner decisions G16–G18 applied.
  - G16: the people's language relation keeps its full definition. Wording must accommodate signed
    languages or the relation is dropped. Admission is not loosened for coverage.
  - G17: plug type leaves the primary shared/unshared-object analysis and is kept as a secondary
    shared-only control.
  - G18: one final bounded rewording round; missing position contrasts are then reported, not chased.
  - GQ2 stays on hold until the admitted sentences are reviewed by the owner and the length and position
    controls are re-run on the admitted set.

- **r8 (2026-11-21):** owner decisions G14 and G15 applied.
  - G14: templates are complete sentences that vary the sentence and keep the relation's standard name.
    Multi-valued relations ask for one valid value. The two-token phrase design is withdrawn (§6.3).
  - G15: the FFN input row is the primary captured activation. The post-FFN residual is a secondary
    comparison (§3). The capture tool and its equivalence check are described in §6.4.
  - GQ2 stays on hold until the revised templates are accepted and the capture is validated.
  - §1 names the three questions that are kept separate: address (this study), installation and isolation
    (EXT-FFN-1).

- **r7 (2026-11-21):** owner decisions G12 and G13 applied; address decoding separated from factual-answer
  accuracy as endpoints (§2c). G12 verified mechanically: lowest point meets the shared-object rule, plug type
  does not. The semantic review rejected most drafted phrases, so the template design in §6.3 no longer
  stands as drafted (G14). GQ1 was run on the admitted phrases; GQ2 was not started (G15).

- **r6 (2026-11-21):** owner decisions G9–G11 applied. Relations are now in three strata (§6.3). Held-out
  templates use natural paraphrases as the primary bank and the lexically separated phrases as a stress test.
  New §9a lists the smallest qualification experiments; none is authorised.

- **r5 (2026-11-21):** model-free country check, split check and draft templates run
  (`docs/graph-addr-0-country-domain.md`). Country relations, admission-only relation sets and the template
  design are entered in §6.3 as proposals. Three points need an owner decision (G9–G11).

- **r4 (2026-11-21):** owner decisions applied. People are accepted as the second domain (G7), with the six
  relations whose objects are neither places nor dates as the core. Relation generalisation is reported per
  domain and never pooled (§2a). Multi-valued graph results are recorded as a requirement on the later Encode
  stage, outside this study (§8).

- **r3 (2026-11-21):** G7 feasibility check run (annotation-only; `docs/graph-addr-0-people-domain.md`) and
  G8 decided: spent hold-out stores stay excluded, and only published aggregate findings are cited.

- **r2 (2026-11-21):** owner decisions G1–G6 applied (§10). Added the four kinds of generalisation and the
  reference-admission procedure (§2a), construction-cost reporting (§2b), and a second domain that differs in
  kind (§6.3). Stage I0 was authorised and run from manifests and listings only; its result is in
  `docs/graph-addr-0-inventory.md` and summarised in §6.1.
- **r1 (2026-11-21):** first scoping draft.

## Boundaries

- **Separate from EXT-FFN-1** (`docs/ext-ffn-1.md`). Neither is a prerequisite of the other, and no data,
  bank or stage is shared.
- **Read-only.** Natural forward runs and analysis of captured activations. No intervention, no edit, no
  contribution added to any run.
- **GW-SYNTH** protocols are not changed and its models and graphs are not used.
- **No sealed or unopened evaluation material is read** (§6).
- **Semantic-to-Weight stays parked.** No LQL semantics are defined here.
- No graph database, adapter or provider is built. Whether a decoded address can be turned back into a useful
  contribution is out of scope.

## 1. Question

Can entity identity and relation identity be recovered separately from Gemma 3 4B activations, and combined
into a graph address `(entity, relation)`, for combinations that were never used to build the addressing rule?

**Three questions, kept separate (owner, r8).** Address: can an activation identify the subject and relation
being queried? That is this study. Installation (can a controlled FFN contribution associate a key with a new
answer?) and isolation (does it leave unrelated behaviour alone?) belong to EXT-FFN-1. The programmes share
no data, bank or stage. A decodable address would not show a graph-like memory; that needs causal
interventions, which are out of scope here.

A graph address is a pair of symbols, so the combining function does not have to be linear or even a vector
operation. The requirement is that the entity can be decoded whatever the relation is, and the relation
whatever the entity is. That is what lets `N` entity references and `R` relation references serve `N × R`
edges. The comparison case is a rule built per pair, which is memorisation and scales with edges.

## 2. Four outcomes, measured separately

| | Outcome | Measure |
|---|---|---|
| O1 | Entity identification across paraphrases | accuracy of decoding the entity on templates not used to build the entity references |
| O2 | Relation identification with the subject held constant | accuracy of decoding the relation, within one subject, on held-out templates |
| O3 | Unseen combinations | accuracy of decoding both on `(entity, relation)` pairs where neither that pair nor any prompt of it was used to build the rule |
| O4 | Two-hop distinguishability (diagnostic) | whether a composed query (`r2` of the `r1` of `e`) is told apart from `(e, r1)` and from `(e, r2)` |

O3 is the result that matters. O4 may fail without affecting the others and is reported as an exploratory
diagnostic with no bar.

## 2a. Four kinds of generalisation, reported separately

Success on unseen pairs of familiar relations is weaker than success on a relation the decoder has never seen.
A decoder limited to a fixed relation vocabulary must not be credited with open-world addressing.

**Construction set.** The entities, relations and prompts used to choose anything: layer, window, whitening,
and any fitted map.

**Reference.** One vector per identity, at the decoder's site. Admitting a reference adds an identity to the
address space without changing the decoder.

| Kind | Entity | Relation | The pair |
|---|---|---|---|
| G-pair | in construction set | in construction set | never seen in any prompt |
| G-entity | **new**: admitted by reference only | in construction set | never seen |
| G-relation | in construction set | **new**: admitted by reference only | never seen |
| G-joint | **new** | **new** | never seen |

**Reference admission, frozen as a procedure.**

- An **entity reference** is built from a fixed number of admission prompts that contain the entity and none of
  the evaluated relations. Two forms are declared: relation-free carrier prompts, and prompts using relations
  from a separate admission-only relation set.
- A **relation reference** is built from a fixed number of admission prompts that use the relation with
  entities from a separate admission-only entity set. No evaluated entity appears.
- No admission prompt contains an evaluated `(entity, relation)` pair. This is checked mechanically from the
  prompt bank before any run.
- Admission never refits anything. If a decoder needs refitting to accept a new identity, it scores zero on
  G-entity, G-relation and G-joint by rule.

This changes the decoder classes in §4. A fixed-label classifier can only be scored on G-pair. To be scored on
the other three, the fitted class is a linear map fitted on the construction set followed by nearest-reference
decoding in the mapped space, so new identities enter by reference.

The first milestone does not require all four to pass. Each is reported with its own null.

**Reporting by domain.** Every kind is reported for each domain separately. Domains are never pooled into one
headline figure, because pooling could hide poor transfer in one of them. For G-relation and G-joint the unit
is the relation, so each domain contributes two or three held-out relations and the claim is correspondingly
modest: the number of entities does not add independent replications. A third domain would be needed before
relation generalisation could be a primary objective.

## 2c. Address decoding is not factual accuracy (owner, r7)

- **Address-decoding accuracy** is whether the activations identify `(entity, relation)`. It is the endpoint
  of this study.
- **Factual-answer accuracy** is whether the unedited model predicts the object. It is measured and reported
  separately, and never substitutes for the first.
- Every decoding result is reported split by whether the model answered the pair correctly. A pair whose
  address is decoded while the model's answer is wrong is the case of most interest for a graph-backed
  memory, since the graph could then supply what the model lacks.
- No entity, relation or template is admitted or dropped because of the model's factual accuracy.

## 2b. Construction cost, reported beside accuracy

| Cost | Unit | Target |
|---|---|---|
| Per new entity | forward passes (admission prompts) and stored floats | small and constant |
| Per new relation | forward passes and stored floats | small and constant |
| Per new edge | forward passes | **zero**. Any decoder that needs a capture per edge is the memorisation case, whatever its accuracy |
| One-off | construction-set forward passes and any fitting | reported; amortised over the graph |

Accuracy is reported as a function of the number of admission prompts per identity, down to one.

## 3. Representation arms

The single-row arms are what the existing `DenseFfnProvider` can see: one normalised FFN input row, with no
position or prompt. Each arm is evaluated at every layer.

| Arm | What the decoder sees | Corresponds to |
|---|---|---|
| R1 final row | the FFN input row at the final position | Option A |
| R2 subject row | the row at the last subject token | Option A, if the adapter is called at that position |
| R3 two rows | last subject token and final position together | smallest Option B |
| R4 bounded window | the last `W` positions, for a declared set of `W` | Option B |
| R5 full prompt | every position | ceiling |

**Primary variable (owner, r8): the FFN input row**, the normalised residual that enters the FFN. It is what
an FFN-side provider is given, so it answers whether the incoming representation identifies an address the
FFN could use. **Secondary comparison: the residual after the FFN write** at the same layer and position. It
shows what the FFN adds or removes, and is never substituted for the primary variable. For each single-row
arm the `down_proj` input `a(h)` is a further variant, at a declared subset of layers.

## 4. Decoder classes

"Without training a new adapter" has to be given a meaning, so each class is declared and reported separately.

| Class | Construction | Trained? |
|---|---|---|
| D0 nearest reference | one reference vector per entity and one per relation, each the mean over its build prompts; decode by nearest reference under a declared whitening | no fitting; costs forward passes per entity and per relation |
| D1 fitted map | linear map fitted on the construction set, then nearest reference in the mapped space (§2a). A fixed-label classifier variant is scored on G-pair only | yes: a trained adapter, disclosed as such |
| DP pair lookup | one reference per `(entity, relation)` pair | the memorisation comparison; cannot do O3 by construction |
| DT token baseline | D0 and D1 applied to layer-0 rows | shows what the tokens alone give |

A result counts for the model's internal state only where it beats DT. Entity decoding at the subject position
in early layers is close to a token lookup and proves nothing on its own; the informative cases are aliases,
multi-token subjects, and the final position.

## 5. What existing results already say

These are from documents on `main` and from my programme notes. None was designed to answer this question, and
all are Gemma 3 4B only.

| Source | Finding | Bearing |
|---|---|---|
| GW-KEY-1 (`docs/gw-key-1.md`) | The L24 head-1 read needs one natural source role: the subject entity's V rows. Sufficiency 0.94–0.98 on held-out splits | Entity information is at the subject position until layer 24. A single final-position row before that layer may not contain it |
| GW-READ-1 (`docs/gw-read-1-results.md`) | The final-position query is reproduced by a cached template × relation mean (train retention ≈ 1.0) | Relation state at the final position is largely entity-independent, which favours O2. It was cached per template, so paraphrase transfer is untested |
| GW-V2 (`docs/gw-v2-results.md`) | No cheap construction of the entity payload cleared any of 35 held-out cells | Rebuilding the payload is hard. Identifying which entity it is may be much easier; this study tests only identification |
| GW-SG-BRIDGE-1B (notes; results doc in another worktree) | The state at layer 23, final position, transfers the relation at 0.98–1.00, keeps the entity at 0.83–0.86, and composes crossed pairs at 0.75–0.78 | Direct support for a factorised relation state at one row. Two relations and two templates only |
| GW template-factorial CP3 (notes) | Switching the relation in layers 3–7 needed the whole relation phrase; one position did not suffice | Against single-row relation decoding in early layers |
| GW-SG-OPSITE-1 (notes) | A separation measure was uninformative because prompts for one relation were always one token longer | Prompt length and position must be controlled here (§7) |
| GW-SYNTH-1A/1B (notes; synthetic models) | Two-hop behaviour depended on training exposure; inserted one-hop facts did not compose | O4 has no supporting evidence on any model |
| `docs/ffn/README.md` | Embedding-keyed graph and entity-routed FFN backends scored 0% | Keys must come from the residual at the site, never from embeddings |

**Prior, stated before any run:** O2 is likely at the final position in late layers. O1 is likely at the
subject position and uncertain at the final position. So a two-row arm (R3) may be the smallest that supports
O3 below layer 24, with R1 possible only at or after it. O4 is unknown.

## 6. Data

### 6.1 Existing evidence that may be used

The published results in §5, as priors.

**Stage I0 result (2026-11-21, manifests and listings only):** no stored capture can serve this study, so the
new capture in §6.3 is required. Stored activations exist for two relations and two templates at a relation
window or the final position. None covers all positions, a third relation, a held-out template family or a
second domain, and several stores include held-out or spent subjects. Details and limits are in
`docs/graph-addr-0-inventory.md`.

### 6.2 Material that must not be read

- the 30 held-out subjects of the GW-V2 population (SG-EDIT-1 and GW-SG-BRIDGE-1B both rely on them);
- the 216 held-out regions of GW-ANSWER-PATH-1, which have never been put to the model;
- BREADCRUMB-2 confirmation material and any other sealed or unopened set in the graph-walk programme;
- COMPOSE-CORRECTION-1's registered bank;
- EXT-FFN-1's confirmatory facts, once they exist;
- all WSP and GW-SYNTH evaluation material.

### 6.3 New captures that would be required (specified here, not run)

Existing studies used at most three relations and three templates, which is too few for held-out relations,
held-out templates and unseen combinations at once. A new, natural-run capture is therefore expected to be
needed:

| Item | Proposed (*provisional*) |
|---|---|
| Domain 1 | countries, outside every excluded set. **Primary (shared-object) relations:** currency, official language, form of government, time zone, lowest point. **Secondary shared-only control (owner, r9):** plug type. **Single-object stratum, reported apart:** capital, calling code, internet domain, highest point. **Dependent diagnostic:** continent. **Admission-only:** borders, driving side, anthem. 149 countries have all thirteen non-diagnostic relations. *Moving lowest point and plug type into the primary set is my proposal (G12)* |
| Domain 2 | **people** (owner, r4): deceased, widely covered people from the checked snapshot. Core relations: occupation, field, educated at, award, notable work, language (209 people have all six). Relations with place or date objects may be added as a secondary set, reported apart. A relation applies when the entity has at least one annotated value; several values are allowed |
| Fictional entities | a separate diagnostic set, analysed and reported apart from both domains |
| Entities | about 60 per domain, split into construction, admission-only and evaluation |
| Relations | Three strata (owner, r6). **Primary:** relations where several entities share an object; only these support the factorisation claim, because the representation has to survive a change of object and separate entities with the same answer. **Single-object:** kept and reported apart; they cannot support the claim alone. **Dependent:** diagnostic only. Each primary set is split into construction and new; a separate admission-only set builds references for new entities |
| Templates | **Redesigned (owner, r8).** Complete sentences that keep the relation's standard name and vary the sentence; multi-valued relations ask for one valid value; statements and questions in both splits; past tense for people. Admission is by blind semantic review under a rule fixed in advance, never by model accuracy. After three review rounds all 17 relations have at least two build and two held-out sentences (135 after the owner's reading; `bench/graph-addr-0/templates-v2/templates_final_v5.json`). Two position contrasts are still missing (form of government, people's language). Lengths are no longer matched, so the position-only and length-only baselines carry that control. Not yet drafted: admission-only relations, carrier prompts, two-hop, fictional entities |
| Two-hop prompts | a small set over relation pairs that chain |
| Captured | FFN input row at every layer and position (primary); the residual after the FFN write at the same sites (secondary); `a(h)` at a declared subset of layers |
| Run type | unedited model, forward only, exact BF16 execution, raw prompts |

At about 2,000 prompts of 20 tokens, the rows are roughly 14 GB in f32; each layer of `a(h)` adds about 1.6 GB.
These are estimates to be recomputed from the frozen design.

Because this study decodes activations and never scores the model's answer, it does not depend on first-token
answer scoring, which failed on sentence-style continuations in earlier graph-walk censuses.

### 6.4 Capture path (G15; built and checked, not yet used on this study's prompts)

- **No engine change was needed for capture.** `main` already hands a step observer the FFN input row, the
  FFN output, `a(h)`, and the residual after the FFN write. My earlier statement that nothing records the FFN
  input row was true of the built tools and wrong about the engine.
- **Tool.** `extffn_qual` in a separate worktree off `main` (uncommitted) records all four at every layer and
  position. It was built for EXT-FFN-1's provider gates and is a tool only: no data or bank is shared.
- **Equivalence check**, on 112 qualification prompts that contain no country or person subject (1,101
  token steps, exact BF16): logits with capture on are bit-identical to logits with no observer on every
  step; a second process reproduced the captures of 28 prompts bit for bit; the FFN input rows equal, bit
  for bit, the rows an independent in-process FFN provider received at the same sites (37,434 rows).
- **Not done:** GQ2 on this study's prompts; a size and layout check of a full capture file; a pinned build.

## 7. Controls and confounds

- **Text-feature baselines (owner, r10).** Sentences are no longer length-matched. Every primary decoder
  result is reported beside two baselines fitted and scored on the same splits: the final token alone, and
  the **combination of final token, prompt length and subject-to-end distance**. A decoder is credited only
  with what it adds over the combined baseline, on held-out subjects and held-out phrasings, with an
  interval.
- **Tagged sentences.** The 21 sentences whose final token is unique to their relation are kept and tagged.
  An ablation without them is reported. Its result is not used to choose a decoder, layer or window.
- **Unavailable cells.** Form of government and people's language have no subject-early build sentence. Any
  analysis that needs that contrast marks those relation cells unavailable.
- **Shared words.** Held-out templates for a relation avoid the build templates' relation words where the
  language allows, and the shared-word cases are reported separately.
- **Token identity.** Baseline DT, plus alias and multi-token subject sets for O1.
- **Template leakage.** Splits are by template as well as by entity and by pair.
- **Known against fictional entities.** Reported separately; a graph that only addresses entities the model
  already knows is a weaker result.
- **Chance and nulls.** Shuffled-label decoders give the null for every cell.
- **Selection.** Layer, window and whitening are chosen on a development split and frozen before the held-out
  split is decoded.

## 8. What the result would decide

| Result | Reading |
|---|---|
| O1–O3 hold for a single row (R1 or R2) with D0 | Option A is viable: the existing provider interface can carry a factorised address with no fitted adapter |
| O1–O3 hold only for R3 or R4 | Option B is needed. The smallest sufficient window is the specification for a context-aware sidecar |
| O1–O3 hold only with D1 | Addressing needs a trained adapter; the "no training" claim is dropped |
| O1 and O2 hold but O3 fails | Entity and relation are each readable but not independently of each other: addressing would be per pair, which is memorisation |
| Nothing beats DT | The activations add nothing over the tokens for addressing; a text-side parser would do as well |
| O4 fails with O1–O3 holding | One-hop addressing only; multi-hop traversal would need the graph, not the model, to be told the path |

None of these says whether a returned graph result can be used by the model. That is the Encode half and
belongs to a later proposal.

**Carried forward to that proposal, not solved here.** A graph query does not always return one object: in the
people snapshot, occupation has six or more values for 442 of 621 people and exactly one for 13. An Encode
stage will need declared behaviour for several valid objects, a missing relationship, an ambiguous identity,
conflicting or time-dependent facts, and multi-token outputs. Address decoding is unaffected, since it needs
only that the relation applies.

## 9. Stages

| Stage | Content | Needs |
|---|---|---|
| I0 | inventory of existing captures from manifests only: what exists, what is durable, what touches an excluded set | GO |
| P | full protocol with frozen splits, metrics, bars and labels | owner review of this scope first |
| C | the new capture in §6.3 | GO; compute to be agreed with sessions that hold priority |
| A | development analysis, selection, seal, held-out decode | GO per step |

## 9a. Smallest qualification experiments for the model-dependent blockers (GQ1 run; GQ2 on hold)

| | Experiment | Closes | Size |
|---|---|---|---|
| GQ1 | **Template validity.** Unedited model, forward only, on about 12 construction-eligible entities per domain, every relation and every template (build, natural, stress). Score whether the top continuation matches an annotated value | whether each held-out phrase is read as the intended relation. A phrase qualifies if its accuracy is within a declared distance of the build phrase's | about 12 × 17 relations × 18 templates ≈ 3,700 short forward passes; no activations kept |
| GQ2 (HOLD, owner r8) | **Capture smoke test.** About 20 prompts through the capture path: FFN input row at every layer and position, `a(h)` at the declared layers | that the capture records the intended activation, repeats bit for bit, and has the estimated size | 20 prompts, run twice |

**GQ3, a development-only decoding pilot. Design direction approved (owner, r12); execution on HOLD until
GQ2 is qualified and the rules are registered before any captured activation is examined.**

| Item | Design |
|---|---|
| Entities | 24 countries from the non-excluded GW-V2 training subjects: 16 build, 8 held-out. Development entities, never evaluated in the main study |
| Relations | Five primary and four single-object, reported apart. No held-out relation |
| Relation references | One per relation: the mean row over build sentences with the 16 build entities, per layer and position |
| Entity references | One per entity, **for all 24, built the same way and without any evaluated relation**: the mean row over the same 19 admission prompts (11 relation-free carrier sentences, 4 driving-side and 4 anthem sentences, all admitted by blind review; borders is left out for every country). A held-out entity's evaluated-relation prompts contribute to nothing. The candidate set is all 24 |
| Captured | FFN input row (primary) and post-FFN residual (secondary), every layer, at the last subject token and the final position |
| Decoders | D0 nearest reference; DT, the same at layer 0; DP, one reference per pair, on build pairs only |

**Reported separately (owner, r12):**

1. **Relation** identification on held-out sentences, for build entities and for held-out entities.
2. **Entity** identification on evaluated-relation prompts, from admission-built references, for build and
   held-out entities. If admission sentences cannot be drafted and admitted in time, entity identification
   is reported as **unavailable**, and the pilot is limited to entity-independent relation decoding. It is
   never run as a closed-set lookup built from the evaluated prompts.
3. **Joint** identification: both correct on the same prompt.
4. Each of these at the **last subject token** and at the **final position**, by layer.

**Controls:**

- **Relation under a change of entity:** relation references from one half of the build entities, scored on
  the other half and on the held-out eight.
- **Entity under a change of relation:** entity references come from admission relations only, so every
  evaluated relation is a changed relation; also reported leaving one evaluated relation out at a time.
- **Name persistence:** entity decoding is compared with DT. Entity identity at the subject token that DT
  also achieves is the name, not an address.
- **Causal-order diagnostic (owner, r13):** in subject-early sentences the relation words follow the
  subject, so relation decoding at the last subject token is expected at chance. Above chance is investigated
  before it is interpreted: token positions, text before the subject, and which sentences drive it.
- **Joint result (owner, r13):** the product of the separate entity and relation accuracies is reported,
  but an excess over it is **not** taken as evidence of a pair-specific representation, because errors are
  correlated across easy and hard prompts and entities. The test is a permutation null that keeps every
  observed entity prediction and relation prediction and re-pairs them within groups (same entity, same
  sentence, same layer and position), so prompt and entity difficulty are preserved. A joint effect counts
  only beyond that null. DP on build pairs gives the memorisation comparison. The grouping is fixed in the
  rules file before capture.
- **Frame novelty (G22):** every held-out result is also reported on the frame-novel subset (24 of the
  pilot's 32 held-out sentences; no pilot relation is without one). Not used to select anything.
- **Text features:** the final-token baseline and the combined baseline, the tagged-sentence ablation (not
  used for selection), shuffled-label nulls, and intervals by bootstrap over entities and sentences.
- **Unavailable cells:** form of government has no subject-early build sentence; analyses needing that
  contrast mark it unavailable.

**Not claimed.** Good joint decoding would show recoverable information about the pair. It would not show a
graph-like computation; that needs an intervention on the representation that changes retrieval as
predicted, which is out of scope. No layer or position chosen here carries into the main study without a
fresh split.

**Owed before GQ3 can run:** the owner's reading of the 19 admission sentences; a rules file fixing the 24
countries, the split, the permutation grouping and the answer scoring, registered before capture; a GO.

- **Order:** GQ1 first. It decides the template bank, and a capture built on unvalidated wording would have to
  be repeated.
- **Boundaries:** GQ1's entities become construction entities and are never evaluated. No excluded subject
  is used. No decoder is fitted or scored in either experiment; GQ2's rows are checked for layout and hashes
  only.
- **Not closed by these:** how strong the token baseline is, and every decoding question. Those are the study.

## 10. Decisions

| | Decision | State |
|---|---|---|
| G1 | Programme | **decided (owner, r2):** a separate programme. Graph-walk evidence is an input; no shared experimental ownership |
| G2 | Decoder classes | **decided:** D0, D1, DP and DT, with D0 as the headline training-free method |
| G3 | Entity domain | **decided:** countries plus a second domain different in kind; fictional entities analysed separately |
| G4 | Exclusions | **decided:** every exclusion in §6.2 stands |
| G5 | Two-hop | **decided:** O4 in, as an exploratory diagnostic |
| G6 | Inventory | **done.** Authorised and run from manifests and listings only |
| G7 | Which second domain | **decided (owner, r4):** people, for entity identification, unseen pairs and new entities. Six non-geographic relations are the core; mixed relations secondary. Relation generalisation reported per domain, not pooled (`docs/graph-addr-0-people-domain.md`) |
| G8 | Spent hold-out stores | **decided (owner, r3):** excluded. Published aggregate findings may be cited; evaluation rows are not reused |
| G9 | One-object-per-entity relations | **decided (owner, r6):** kept in a separate stratum; they cannot alone support the primary factorisation claim |
| G10 | Held-out wording | **decided (owner, r6):** natural, semantically validated paraphrases are primary, with lexical overlap recorded; the fully separated phrases are a secondary stress test |
| G11 | Continent | **decided (owner, r6):** dependent-relation diagnostic, excluded from the primary independent-relation analysis |
| G12 | Primary country relations | **accepted provisionally (owner, r7), then verified.** Lowest point meets the shared-object rule (62 countries share an object, 66 do not). **Plug type does not:** every plug type is shared, so no country has an unshared object. Five primary relations stand; plug type needs a rule decision or a replacement |
| G13 | Validation rule for wording | **decided (owner, r7):** semantic equivalence, reviewed independently of the model, is the admission criterion; model answer accuracy is a diagnostic |
| G14 | Template design | **decided (owner, r8) and carried out:** sentence-level paraphrases with multi-valued support; 17 of 17 relations qualify after three blind review rounds (137 sentences). Owed: the owner's own reading |
| G15 | Capture path | **decided (owner, r8):** FFN input row primary, post-FFN residual secondary, through a narrowly scoped capture that is checked for numerical equivalence and does not change inference (§6.4). GQ2 on hold |
| G16 | People's language relation | **decided (owner, r9):** full definition kept; wording must accommodate signed languages, else the relation is dropped |
| G17 | Plug type | **decided (owner, r9):** out of the primary shared/unshared-object analysis; kept as a secondary shared-only control. Five primary country relations |
| G18 | Position contrast | **decided (owner, r9):** one final bounded rewording round, then report any missing contrasts |
| G19 | Relation-specific final tokens | **decided (owner, r10):** keep and tag; mandatory comparison with the final-token baseline and with the combined final-token, length and distance baseline; ablation without the tagged sentences, not used for selection; credit only for performance beyond the baseline on held-out subjects and phrasings, with uncertainty |
| G20 | Owner's inspection of the sentences and the GQ2 bank | **done (owner, r13):** two sentences rejected, bank frozen, GQ2 run and passed (`bench/graph-addr-0/qual/gq2_report.json`) |
| G21 | GQ3 decoding pilot | **rules drafted (r2) and independently reviewed; execution HOLD.** Needs the owner's review of the rules, then bank, analysis script and synthetic test, freeze, and a GO |
| G22 | Held-out sentences are not frame-disjoint | **decided (owner, r13):** keep the split; classify frames by syntactic structure; report the full held-out set and the frame-novel subset; never used for selection. 17 frames (`bench/graph-addr-0/frames/`) |
