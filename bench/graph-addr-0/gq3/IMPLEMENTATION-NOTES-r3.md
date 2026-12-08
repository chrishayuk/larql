# GQ3 preparation — implementation notes (2026-11-22)

Model-free. No model was run, no capture was made, and no captured activation was read (the GQ2 runs
included; only the GQ2 manifest and index were opened, to copy the file layout). Nothing is frozen.
Implemented against `GQ3-rules-draft.md` r3. Where the rules were ambiguous the most literal reading was
implemented and is listed here for review. Nothing in the rules was changed.

## Synthetic tests: two required expectations FAILED

`synth_report.json`; expectations were written first in `SYNTH-expectations.md`. Per the rules, nothing
should be frozen until these are reviewed. Neither is a code bug.

| Case | Result | Key numbers (FFN-input rows, selected layer) |
|---|---|---|
| A nothing | pass | relation 0.10 (band top 0.15); entity 0.035 (band top 0.07); interaction p 0.69 / 0.73 |
| B additive | pass | relation 1.00; entity 1.00 (all and carriers); interaction statistic 0.004, p 0.32 / 0.33; DP − DA −0.02 |
| C frame | pass | interaction statistic 0.012, p 0.07 / 0.09 (no pair effect); relation 0.96; DP − DA −0.14 |
| C2 entity × frame (supplementary, no pass/fail) | no false positive | interaction statistic −0.034, p 1.00 / 0.98 |
| D object | pass | interaction 0.49, p 0.0005 / 0.0005; object-sharing difference 0.27, p 0.0005 |
| E pair | **FAIL** on one of three | pair effect detected (0.52, p 0.0005 / 0.0005) and object-sharing null (p 0.60) as expected; **DP − DA = 0.00, expected ≥ 0.10** |
| F text only | **FAIL** on one of four | relation 0.07 against text bar 0.125; relation at subject 0.10 against prefix bar 0.16; no pair effect; **entity 1.00, expected at chance** |

**Failure E — the pair-decoder comparison is blind at ceiling (method).** With entity and relation
strongly decodable, the composite already identifies the pair on every prompt (DC 0.99, DA 1.00), so a
per-pair reference cannot do better (DP 1.00) even though a pair-specific component of the same amplitude
is present. Rules §6 step 6 reads "no better than the composite" as "the pair adds nothing for decoding";
that is true of decoding accuracy and must not be read as "no pair-specific information". The interaction
test did detect the planted component. Also note the opposite distortion in case C: DP is 0.14 *below* the
composite when frame vectors are present, because pair references carry their build sentences' frames.

**Failure F — the entity layer rule selects the token layer (method).** Entity-layer selection (highest
leave-one-out entity accuracy at the subject position, ties to the lower layer) chose **layer 0 in every
case**, because the name's token is there. The "quoted" entity number is then the token baseline DT
itself. In case F, with no entity vector planted in layers 1–3, the quoted entity accuracy is 1.00 while
layers 1–3 are at chance (0.02, 0.035, 0.03). On real data the same is likely. The rules do not exclude
layer 0 from selection and do not say the entity result is read as an excess over DT at the same layer.
Not changed here.

## Ambiguities and literal readings (for decision)

1. **Sentence weighting in centring.** Every build sentence has the same 16 entities, so "each sentence
   weighted equally" is implemented as the mean of per-sentence means.
2. **Which entity reference and relation candidate set feed "joint".** Not pinned. Implemented: entity
   references from all admission prompts, relation with 9 candidates.
3. **Admission centring for "carriers only".** Implemented: both versions are centred by the mean over the
   whole admission pool of that position class (build entities), not by a carriers-only mean.
4. **Sentence-initial class.** "References are built within the same class" leaves only three relations
   with a sentence-initial build sentence (capital, calling code, internet domain) and an entity reference
   from 4 admission sentences (3 carriers, 1 anthem). Relation decoding in that class is scored only for
   prompts whose relation has a reference, with those three as candidates; six relations are unavailable.
5. **"Names change length" count.** The rules say 14 of 24; for the redrawn 24 it is **16**. The rules text
   is stale.
6. **Relation under a change of entity.** Centring uses the same eight reference entities. "1–8" and
   "9–16" are the draw order in `pilot_entities.json`.
7. **Layer selection.** Leave-one-sentence-out also leaves that sentence out of the centring mean. All
   layers including 0 are eligible (see failure F). For entity selection only the centring depends on the
   left-out sentence, since entity references never use evaluated prompts.
8. **Quoted entity number.** Read on held-out entities × held-out sentences at the subject position,
   non-initial class. Entity accuracy at the final position and for the initial class is in the curves only.
9. **"Neutral prefix" in the causal-order diagnostic** is not defined. Implemented: a prefix shared by build
   sentences of at least two relations, or empty. Per-sentence values are printed so it can be re-read.
10. **Split of the interaction test by answer.** Not defined at pair level. Implemented: a pair counts as
    answered when at least half of its non-initial prompts match. Needs an answers file.
11. **Text baselines** are fitted on build sentences (one item per sentence, since the features exclude the
    subject) and scored per held-out sentence, which equals the per-prompt score.
12. **Shuffled-label band** is computed for relation (9 candidates) and entity (all admission prompts) on
    held-out sentences, for build and held-out entities, at every layer. Its 97.5% point is wide for
    relation (about 0.15 to 0.32) because only 29 build sentences are permuted.
13. **DC candidate set.** DP has 144 candidates (build pairs). DC is reported twice: restricted to the same
    144, and with all 24 entity references. The rule "entity candidates always all 24" conflicts with a
    like-for-like DP comparison; both are given.
14. **DA is an addition.** A supplementary composite built from the entity and relation main effects of the
    build-sentence pair references, labelled as not in the rules. DC uses admission-context entity
    references and DP uses evaluated-context ones, so DP − DC mixes context transfer with pair specificity;
    DA removes that difference.
15. **Object-sharing diagnostic.** Implemented as the mean cosine between different-entity pairs of one
    relation (both directions averaged) for sharing minus non-sharing entity pairs, pooled over primary
    relations; the null permutes entities' object sets within relation. Among the 16 build entities there
    are 54 sharing entity pairs in the primary relations.
16. **Object vectors and the diagnostic's limit.** A pair whose object is unique to it looks pair-specific.
    The diagnostic can show object information only where objects are shared; it cannot rule it out for the
    single-object relations.
17. **Tagged-sentence ablation.** Four tagged sentences are in the pilot set. Reported at the two quoted
    layers, references rebuilt.
18. **Bootstrap** uses the correctness matrix entity × sentence of the quoted cells; sentences and entities
    are resampled separately, 2,000 times, references fixed.

## Not implementable as written

- **§7 answer rule.** It refers to "a listed pattern" for calling codes and time zones and "a listed alias"
  of annotated values. No pattern or alias list exists, and the snapshot holds labels only. The scorer is
  **not implemented**. The analysis takes an optional answers file (`{cell id: "match" | "no match" |
  "unresolved"}`) and reports the answer splits as unavailable without it.
- **The answer run itself** needs a continuation runner; the capture tool does not generate. Not built.
- **§8 step 3 (5% repeat)** and **step 6 (timing pilot)** need the model. `gq3_timing_pilot.json` holds the
  40 prompts (5 per length octile, seeded); it has not been run.

## Bank

`gq3_bank.json`, sha256 `4e3f03f2…a7cbc6fb`, identical on a second build. 1,920 cells (1,464 evaluated: 696
build-sentence and 768 held-out-sentence; 456 admission). 21,927 token positions, longest prompt 21 tokens.
Projected capture: 7.63 GB per row file, **15.3 GB** for both (the rules say about 17), plus 0.9 GB per
`a(h)` layer if the tool is given one. All subject spans found by offsets decode to the name. No excluded
entity. No evaluated sentence ends with the subject. 50 evaluated sentences are non-initial and 11 initial.
Final-position reference pool: 6 carriers, 4 anthem, 4 driving side. Every relation has a non-initial
statement and a non-initial question in both splits, so **no relation is unavailable for the interaction
test**. 24 held-out sentences are frame-novel in the pilot scope.

## Runtime

Analysis on a synthetic case (4 layers, hidden 96, fast resample counts): about 10 seconds for both row
files. **Not timed at full size** (34 layers, hidden 2,560, full resample counts). Rows held in memory at
full size: about 2.7 GB per row file. Estimate, unverified: 10 to 30 minutes.

## Files (sha256, first 16 hex)

See `FILES.sha256`.
