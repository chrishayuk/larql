# Test 3: derived-vector runner, proposed qualification plan (for owner decision)

**Status:** PROPOSAL, 2026-11-18. The runner and candidate builder are engineered but **not qualified and not executed** on any model input. Owner GO is needed both for this qualification and, separately, for any candidate intervention.

## What was engineered (no execution)

**`crates/larql-demos/examples/inference/gwtemplate_test3_derived_runner.rs`**
- A new sibling of the qualified `gwtemplate_xpos_runner`. That runner, its binary and its Cargo entry are unchanged.
- Arms name a vector for every (layer, target position) they replace, from layer a−1 to 33, the same all-layer clamp as Test 2.
- Vectors come from a hashed vector store: an f32 file plus an index carrying `vector_sha256` and a **recipe sha256**.
- The engine sees `Literal` provenance, and the runner records the recipe hashes per arm. No larql-vindex library change was needed: `VectorProvenance::Literal` already exists.
- Checks carried over from the qualified runner:
  - natural replay bit-exact and equal to the declared step hashes;
  - landing, with one firing per address carrying the injected vector;
  - locality: steps and K/V before the span are natural;
  - K/V below the start layer are natural;
  - declared identity is bit-exact;
  - a holdout country refuses;
  - the span must lie in the declared window;
  - vector keys must cover exactly layers a−1 to 33 × the span;
  - the store sha and every vector sha are checked;
  - it never overwrites.
- The readout record format is unchanged, so the Test 2 analysis can be adapted.

**`scripts/gwtemplate_test3_candidates.py`** (8 synthetic-data tests pass)
- Builds C0/S references and C1, C1A/C1B, C2 and C1E candidates from the stage 1b capture.
- Enforces the d2 information rule: a candidate for Y reads only h(Y, r, p) and fit countries other than Y. Anything else raises.
- Holdout countries refuse.
- Means are accumulated in float64 in sorted order and cast to f32 once, so they are deterministic and can be recomputed independently.
- Recipes are canonical JSON, and their hashes change with membership.

**Design correction found during engineering:** **C2-E is degenerate.** Translating Y's own r-window by the r→r displacement adds zero, so it is the identity arm. It is dropped, and B4 is defined for C1 (as C1E) only. This will be applied to the design as d3, after the stage 1b run that binds d2 has finished.

## Proposed qualification (needs GO; no candidate readouts)

The aim is to show that the derived path is the same intervention as the qualified captured path whenever the vectors are equal, and that derived vectors are what their recipes say.

| # | Check | Inputs | Pass |
|---|---|---|---|
| Q1 | **Equivalence:** C0 arms built as `Literal` store vectors from the stage 1b capture reproduce the declared 12 D + 4 E Test 2 arms | Dev captures (already-measured arms; no new readout) | 16/16 `next_logit_sha256` bit-exact |
| Q2 | **Identity:** every run's own captured window via the store | 236 dev runs (or a declared salted 40) | Bit-identical to natural |
| Q3 | **Recipe recomputation:** an independent numpy script, sharing no code with the builder, recomputes a salted sample of C1/C2/C1E vectors from the capture files | Builder store vs independent recompute | sha-equal |
| Q4 | **Information-rule attacks:** a builder asked to read h(Y, r', p), a non-fit country, or a holdout country | Synthetic and dev metadata | All raise |
| Q5 | **Runner refusals:** corrupted store, vector sha mismatch, wrong recipe format, span outside the window, incomplete layer coverage, holdout run, wrong step hashes, existing output, identity not bit-exact (a tampered vector on an identity arm) | Mutated plans | All refuse |
| Q6 | **Mechanics on a non-population pair:** derived arms on HU/AT (neither development nor holdout, as Test 2 qualification), with K/V provenance and landing checked | Needs its own capture of the HU/AT runs, which stage 1b did not authorise | Landing and locality pass; readouts recorded but not analysed |

- Q1–Q5 inject only vectors that reproduce already-measured Test 2 arms or natural runs, so they produce no new candidate readout. Q6 runs new derived arms, but on non-population countries only.
- Cost is about 45–60 min of CPU, dominated by Q2. Q2 can be reduced to a declared sample of 40 runs (~15 min) if the owner prefers.
- Nothing in Q1–Q6 builds C1/C2 vectors for, or runs them on, any development target. Candidate readouts on the 59 development countries remain unauthorised until a separate GO, after the d3 materiality bounds are fixed.

## Decision requested

1. GO or no-GO for Q1–Q5 (development, reproduction only).
2. Q6: authorise a HU/AT capture plus derived mechanics arms, or skip Q6 and rely on Q1–Q5.
3. Q2 scope: all 236 runs, or a salted 40.
