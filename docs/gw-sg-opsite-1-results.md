# GW-SG-OPSITE-1 — result

**Status:** CLOSED 2026-11-14. Observational; no intervention was run.
**Verdict:** the SG candidate sites are **not qualified** on this executor
and these prompts. All four registered expectations came out `different`.
Two of the four rest on a measure that turned out to be uninformative, for a
reason that should have been designed out. The operator-derived arm stays
unregistered.
**Design:** [gw-sg-opsite-1.md](gw-sg-opsite-1.md), frozen before the run and
unchanged.
**Population:** the 44 GW-V2 construction subjects, 176 prompts. No
confirmation subject.

## Expectations

| ID | Template | Expected | Observed | Verdict |
|---|---|---|---|---|
| E1 | canonical | layer 6 head 6 has the largest cue attention among layers 4 to 8 | layer 8 head 5 for capital (0.30); layer 8 head 0 for language (0.58) | different |
| E2 | canonical | largest separation step over layers 0 to 12 falls in 6 to 8 | layer 11 | different, uninformative |
| E3 | question | best cue-attention layer among 12 to 23 lies in 16 to 20, both relations | layer 17 for language (0.52); layer 23 for capital (0.38) | different |
| E4 | question | largest separation step over layers 12 to 23 falls in 16 to 20 | layer 13 | different, uninformative |

## What the attention measure shows

Mean attention mass from the final position onto the relation's cue words,
best head per layer.

**Canonical template.** The cue is read early and hard, and not at layer 6:

| Rank | Capital | Language |
|---|---|---|
| 1 | layer 3 head 0 (0.83) | layer 3 head 0 (0.91) |
| 2 | layer 3 head 2 (0.45) | layer 17 head 3 (0.72) |
| 3 | layer 1 head 4 (0.35) | layer 1 head 4 (0.70) |
| 4 | layer 10 head 1 (0.34) | layer 8 head 0 (0.58) |
| 5 | layer 8 head 5 (0.30) | layer 14 head 0 (0.56) |

Layer 3 head 0 is the top cue reader for both relations. At layer 6 the best
head puts 0.24 (capital) and 0.37 (language) on the cue, which is
unremarkable beside its neighbours.

**Question template.** The cue is barely read before layer 11 (best head
under 0.10 through layer 10 for capital) and is read from layers 14 to 23:

| Rank | Capital | Language |
|---|---|---|
| 1 | layer 23 head 0 (0.38) | layer 17 head 3 (0.52) |
| 2 | layer 17 head 3 (0.32) | layer 19 head 5 (0.48) |
| 3 | layer 22 head 6 (0.28) | layer 15 head 7 (0.46) |
| 4 | layer 19 head 5 (0.26) | layer 22 head 6 (0.41) |
| 5 | layer 11 head 1 (0.21) | layer 14 head 0 (0.37) |

Layer 17 head 3, layer 19 head 5 and layer 22 head 6 are in the top four for
both relations. The broad SG picture, that the question form reads the
relation late, holds. Its specific window does not hold for capital, whose
strongest reader is at layer 23.

## Why the separation measure is uninformative

The relation is linearly separable at the final position from layer 0
onward: leave-one-subject-out accuracy is 0.89 to 1.00 at every layer on the
canonical template and 0.90 to 1.00 on the question template. There is no
layer at which it "becomes" decodable, so the largest step in separation is a
fluctuation in a curve that starts high, not the location of anything.

The cause is in the prompts. On both templates the language prompt is exactly
one token longer than the capital prompt, for all 44 subjects. The final
position therefore sits at a different absolute position for the two
relations, and position alone separates them before any relation word has
been read. The design did not control for this. E2 and E4 are reported as
registered and carry no weight.

A measure that could locate compilation observationally would have to remove
that confound, for example by comparing relations whose prompts have equal
length, or by projecting out a position direction estimated on unrelated
prompts. Neither was registered, and neither was tried here.

## What this does and does not establish

- SG's addresses (block 6 head 6; a step at block 19) are not where this
  executor shows the cue being read most strongly on these prompts. They are
  not carried over as intervention addresses.
- The observed candidates are layer 3 head 0 for the canonical template and
  layers 17 to 23 (heads 17/3, 19/5, 22/6, and 23/0 for capital) for the
  question template.
- Attention on the cue word is not compilation. SG located its sites by
  patching, on other templates, countries and an MLX executor, and a head can
  read a token without that read being what sets the relation-control state.
  The disagreement may be a difference between measures as much as between
  sites.
- The two lines agree on head numbering where they overlap: both found layer
  24 head 1 as the entity read. So the disagreement is unlikely to be an
  indexing artefact, though that was not separately tested.
- Nothing here is causal, and nothing here concerns construction.

## What the operator arm now needs

Its address cannot be taken from SG, and cannot be taken from attention
alone. Locating it needs a causal rung on this executor: patching or head
substitution at the candidate sites above, on construction subjects, with its
own registered design. The machinery for that passed its synthetic
qualification (see the design document). That rung has not been designed or
run.

## Integrity

- Design, analysis script and protocol were hashed and registered before the
  run (`gw-sg-opsite-1` in the experiment registry); the hashes are unchanged.
- The run manifest records 176 rows, 34 layers, 8 heads per layer and zero
  interventions.
- Report: `bench/gw-sg-opsite-1/report.json`. Raw observations and carriers
  (about 120 MB): `output/gw-sg-opsite-1/run/`, gitignored and not archived.
