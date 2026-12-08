# GW-BREADCRUMB-2 — research note (unexecuted)

**Status:** note only. Not a protocol, not frozen, no registry entry, no
runner. Nothing here has been run on the model. Attention blocking is not
built and is not proposed for building here.
**Date:** 2026-11-15.
**Follows:** [gw-breadcrumb-1-results.md](gw-breadcrumb-1-results.md).

## The question BREADCRUMB-1 leaves

Replacing the FFN carrier at ` in` (or ` is`) at layer 20, 23 or 26 with a
different-country donor's carrier never changed the answer: 0/81 donor
outcomes in every arm. At layer 26 the injected vector reads as the donor's
country for 96% of targets, and the answer position's logits did move
toward the donor, but by about 2 logits against a target-over-donor margin
of about 20.

So the later positions get the target's country from somewhere the
transplant did not touch. **What are they reading?**

## What the transplant left target-derived

Under T-in at layer `L`, at the answer position, these sources remain the
target's:

| Source | Target-derived under T-in at L | Route name |
|---|---|---|
| Prompt tokens, especially the subject (region) tokens: their states and keys/values at every layer | all layers | **R1, direct retrieval from the prompt** |
| ` in` itself: its residual entering layers ≤ L, so its keys/values at layers 0..L | layers 0..L (at L = 26, 24–26 already have the target's country readable) | **R2, the replaced position's own lower-layer keys and values** |
| ` is`, ` located`: every layer (only ` in` was replaced) | all layers | **R3a, the other prefix positions** |
| The path tokens between ` in` and the answer (`c[2] … c[1+k]`): computed by reading the target's prompt at every layer, and ` in`'s keys and values below L | almost all | **R3b, the generated path after ` in`** |
| ` in` above L: recomputed from the donor carrier, but its attention at L+1..33 still reads the target's prompt | partly | **R4, recomputation above the transplant** |

BREADCRUMB-1 cannot tell these apart. R2 was named in its protocol as a
reason a layer-26 null would be weak evidence.

## Three accounts, and what each predicts

1. **Direct retrieval (R1).** Each answer-path position re-reads the
   subject tokens and fetches the country itself. The generated prefix
   carries the query ("which country"), not the answer. Prediction: making
   every generated position donor-derived at every layer changes nothing;
   making the subject tokens donor-derived redirects.
2. **Lower-layer persistence at the prefix (R2, R3).** The target's country
   is already written into the prefix positions' states, and later
   positions read it from their keys and values at layers BREADCRUMB-1 did
   not replace. Prediction: a whole-position transplant at ` in` (every
   layer) moves the answer much more than a single-layer one; doing it at
   all prefix and path positions redirects.
3. **Redundancy.** Both routes carry it, and either is enough. Prediction:
   neither family alone redirects much; only the combination does.

These are not exhaustive, and the outcomes need not be all-or-none.

## Interventions that separate them, with the existing seams

The qualified seam is carrier replacement at `Address(layer, site,
positions)`, several per run. It is enough for everything below. **No
key/value edit, attention mask or source-position seam is needed.**

**A position's keys and values follow its residual.** Replacing the FFN
carrier at every layer `0..L` at a position makes the residual entering
each layer `1..L+1` the donor's, so that position's keys and values at
those layers are the donor's. Layer 0's input is the token embedding.
Whether this holds is examined from the code in "Semantics of a carrier
replacement" below; it holds for ` in` and only in part for subject
positions. Call this a **depth-L position transplant**. With `L` = the last
layer it is a **whole-position transplant**. It changes which states a
position offers, not what later positions are allowed to read. That is why
it is not attention blocking.

Candidate arms, each against a same-country control as in BREADCRUMB-1:

| Arm | What becomes donor-derived | Separates |
|---|---|---|
| W-in | ` in`, whole position | R2 against single-layer T-in |
| W-prefix | ` is`, ` located`, ` in`, whole positions | R2 + R3a |
| W-path | every generated position up to the answer, whole positions, from a donor run teacher-forced on the **target's** path tokens | R2 + R3 together. If the answer stays, R1 is left |
| W-subject | the subject-token positions, whole positions, every visible token still the target's | R1 directly |
| Depth sweep | depth-L transplant at ` in` for several L | where in depth ` in`'s contribution sits |

W-path needs donor states for the target's path tokens. Those come from the
donor's own run with the target's path forced. The tokens are identical and
only the context differs. This keeps the "same visible tokens" property and
needs equal coordinates, as BREADCRUMB-1 enforced.

W-subject is the closest to classic activation patching. It shows whether
the subject positions are sufficient, not that they are the only route.

## Semantics of a carrier replacement, from the code

Read from the larql-gw-sg-bridge worktree's executor on 2026-11-15
(`crates/larql-vindex/src/format/vindex3/opplan/exec/decode.rs`,
`decode/run.rs`, `intervene.rs`). Nothing here has been run. "Code"
means read from the source; "run" means still to be shown by a run.

**One decode step computes one position through every layer.** Per layer,
in this order: the pre-attention norm reads the carrier `h`; the attention
step computes this position's key and value from that normalised input,
appends them to the layer's cache (`kv.append(index, key, value)`), and
attends over the cache; the attention output is added to `h`; the FFN reads
`h`, and its output is added to `h`; a declared FFN-site intervention then
acts on `h` itself; the carrier-write record reports `after = h`; a layer
scale, if declared, multiplies `h` after the record.

| Question | Answer | Source |
|---|---|---|
| Is the FFN-site carrier the whole residual leaving the layer? | Yes, on a single-stream carrier: `h` after the FFN add, not the FFN's output. It is the residual entering the next layer **unless the layer has a layer scale**, which applies after the record. | code (`leave_site`; `run.rs` 534–583) |
| Does Gemma 3 4B have layer scales? | Layer scales are Gemma 4's `layer_scalar`, so none is expected. BREADCRUMB-1's runner refused any scaled record at layers 20, 23 and 26 and none fired. All layers are not yet confirmed. | code (`opplan/layer.rs` 226); run, partly |
| Which keys and values does a replacement at layer `l`, position `p` change? | Those of `p` at layers `l+1` and above. `p`'s keys and values at layers `0..l` were appended before the replacement, in the same step, and stay as computed. | code |
| Does replacing at every layer `0..33` make `p`'s keys and values the donor's? | At layers `1..33`, yes, provided each replacement is the donor's own carrier from the same layer and position. Layer 0's keys and values come from the token embedding, which no carrier seam reaches. | code; run, to show bit-exactly |
| Can one run declare replacements at many layers and positions? | Yes, provided no two addresses overlap (`with` refuses overlap). | code |
| Is a self-replacement a no-op? | The executor treats a replacement that leaves `h` bit-identical as a no-op in the record. Logit-level identity for a whole-position self-transplant is still to be shown. | code; run |

**Consequence for W-in.** ` in` is the same token in target and donor, so
its layer-0 keys and values are already identical. A whole-position
transplant at ` in` makes every key and value the answer path reads from
` in` the donor's. W-in is complete with the existing seam.

**Consequence for W-subject.** The subject tokens differ between target and
donor. Even a whole-position transplant leaves the subject positions'
**layer-0 keys and values computed from the target's own token
embeddings**, and at layer 1 every later position still reads them. W-subject
is therefore *the subject positions' states at layers 1 and up*, not the
whole subject. Closing that gap needs an embedding-level replacement, which
does not exist. That would be a new seam and would need its own
qualification. A design decision for the owner: accept the layer-0 residue
and say so, or build the seam. A second W-subject constraint: the subject
token **count** must match, which the BREADCRUMB-1 equal-prompt-length rule
already enforces. Positions are rotary, so equal counts also give equal
positions for ` is` and later.

**Still to show by run, before any design is frozen** (qualification only,
no causal arm):

1. Whole-position self-transplant at ` in` (target as its own donor):
   bit-exact continuation and every step's logit hash, as N.
2. The same for the subject positions.
3. A whole-position transplant at ` in` from a real donor: the keys and
   values appended at ` in` for layers 1..33 are bit-equal to the donor's
   own run's, and layer 0's are equal to the target's. This needs a
   read-only K/V observation at append time. If none exists, it is new
   observer code, not a new intervention.
4. No layer scale at any of the 34 layers on the container (from the
   plan, no model run needed).
5. For W-subject, the layer-0 key/value difference at subject positions,
   measured, so the residue is a number and not an assumption.

## Qualification results (2026-11-15)

All five checks above passed, on five pairs. The record is in
`bench/gw-breadcrumb-2/qualification-log.md`. Constraints for the
BREADCRUMB-2 protocol, from that record:

1. **W-in is a complete replacement of what ` in` exposes.** Its keys and
   values are the donor's at layers 1–33 and identical to both runs at
   layer 0. Self-transplant is bit-exact. Earlier positions are untouched.
   It can be described as substituting the whole internal state of the
   ` in` position while its visible token stays the same. As the owner
   noted, it is a strong and unnatural intervention: a redirection would
   show a forced state transfer, not that the model naturally relies on
   that state.
2. **W-subject replaces the subject positions at layers 1–33 only.** At
   layer 0 the subject's keys and values remain the target's, and the
   residue is not small. The target-against-donor difference at layer 0 is
   about the size of the difference at layer 1 (keys 0.57–0.94 against
   0.69–0.87, relative L2). By the downstream count, every later position's
   layer-1 state stays exactly the target's under W-subject. That is
   inferred from the counts and the code, not recorded per layer. So a
   later position can still read the target's subject identity directly at
   layers 0 and 1. A null under W-subject is therefore weak evidence. It
   must be reported as "subject state from layer 1 up", never as a subject
   replacement.
3. **Qualified only as run:** teacher-forced up to the answer position;
   these five pairs; W-in and W-subject separately. Not qualified: the
   combined arm (positions are disjoint, so the plans can be merged, but no
   merged plan has been run); W-path, which needs a donor run on a forced
   foreign path; the free continuation.
4. **Cost.** 34 replacements per replaced position. A full pair ran in about
   13 seconds on CPU, including the four natural runs.

## The readout should change

At a margin of about 20 logits, a binary donor-or-not outcome is close to
uninformative short of a full redirection. BREADCRUMB-1 shows that the
transplant moved the margin by about 2 and the binary readout recorded
nothing. A successor should pre-register **the target-over-donor logit
margin at the answer position** as the primary continuous outcome. The
donor-naming share would be a secondary one. The margin also gives a dose
response across arms and depths, which a binary outcome cannot.

The margin needs its own care: it is a logit difference among candidate
countries, scale-sensitive, and its null distribution under K arms must be
measured before any threshold is fixed.

## What would need qualifying before any run

- **Multi-address plans at scale.** Up to `34 × positions` replacements in
  one run. The landing gate becomes "one firing per declared address and
  each captured carrier bit-equal to its injected vector". The runner and
  the spot check must both report it.
- **Donor runs on a forced foreign path** (W-path): a new capture stage, with
  its own identity checks (forcing the target's path on the target must
  reproduce the target's baseline).
- **Whole-position identity:** a W-arm with the target as its own donor must
  reproduce N bit for bit. That is the strongest available check that a
  position's keys and values really follow its carriers.
- **Equal coordinates:** prompt length, path length and positions equal
  between target and donor, as before. The path-length match for W-path
  will cut the eligible cohort. Feasibility must be checked from data
  already collected before anything is frozen. BREADCRUMB-1 cleared its
  minimum by one target.

## Population

The BREADCRUMB-1 targets are now spent as confirmation targets for any
claim about these arms: their outcomes under single-layer transplants have
been read. The 795 exposed regions remain available as a replication
population, which BREADCRUMB-1 deferred. A fresh confirmation population
would have to come from outside the GW-SG-CONSTRUCT-2 inventory. This is
the owner's decision.

## Not in scope here

Attention blocking or masking of any kind; head interventions; key/value
edits that differ from what a carrier replacement implies; other templates,
relations or models; any run.

## Open decisions for the owner

1. Whether to pursue this before or instead of another line.
2. Which arms make a first experiment. W-in plus W-subject is the smallest
   pair that bears on both accounts.
3. The primary readout: the margin, as argued above, or the binary share
   kept for continuity.
4. The population.
5. Whether the depth sweep is descriptive or registered.
