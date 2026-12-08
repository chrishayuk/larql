# GRAPH-ADDR-0 stage I0 — inventory of existing captures

**Run 2026-11-21 under the owner's GO for a manifests-only inventory.** Untracked working note.

## What was and was not done

- **Done:** directory listings, file sizes and types, and the JSON manifest and plan files beside stored
  vectors. Two registry title searches.
- **Not done:** no `.f32` store, `.jsonl` row file or archive was opened. No model was run. No analysis of any
  activation was made.
- **Not opened at all, beyond directory names:** `gw-breadcrumb-2` (confirmation pending) and every
  `gw-synth-*` directory.

## Verdict

**No existing capture can serve GRAPH-ADDR-0.** A new natural-run capture is required for every outcome.

Reasons, each sufficient on its own:

1. No store holds rows at every position. The stores hold a relation-phrase window plus the readout position,
   or one position at two sites.
2. No store covers more than two relations or more than two templates. Held-out relations and held-out
   template families cannot be formed.
3. Every store is countries only. There is no second domain and no fictional entity.
4. The manifests do not state which activation the vectors are (residual carrier or FFN input row). That
   would have to be established from each runner's source before any reuse.
5. Several stores include held-out subjects, and one family is derived from a spent hold-out.

## Stored activations found

All under `~/chris-source/larql-gw-sg-bridge/output/` (a worktree's ignored output directory; durable on disk,
not in git).

| Store | Content, from its manifest | Use here |
|---|---|---|
| `gw-template-factorial/test3-capture-01` | 236 runs: 59 countries × {capital, currency} × {P2, P3}. Each run is `[34 layers][window positions + readout][2560]` f32, with 3–4 window positions. Status complete; per-vector hashes. The plan carries a `holdout` field | Not usable: two relations, two templates, window and readout only, and hold-out subjects are in the plan |
| `gw-template-factorial/test3-stage2-*`, `test3-c2ab-01`, `test3-stage4-02`, `test3-derived-qual-01`, `test3-pilot1-01`, `compress1-*` | Derived vector stores for intervention runs (stage 2 manifest: 59 targets). Up to 0.7 GB each; about 14 GB in total with archives | Not usable: derived for interventions, same two relations |
| `gw-template-factorial/test3-holdout-qual-01`, `-02` | Four stores each, with a sealed stand-in file | Excluded: hold-out material (recorded as spent) |
| `gw-sg-opsite-1/run/carriers.f32` | 176 rows × 2 sites × 34 layers × 2560 (the file size matches exactly). Observation only, zero interventions, status complete | The closest fit: natural runs on construction subjects. Still not usable: one position, two relations, two templates, and its prompts differ in length by relation, which made its own separation measure uninformative |
| `gw-breadcrumb-1`, `gw-subject-path-explore` | 25 MB and 59 MB, mostly JSON and JSONL | Not activation stores of the kind needed |

## Without stored activations

| Location | Content |
|---|---|
| `bench/gw0`, `gw-v2`, `gw-read-1`, `gw-state-1`, `gw-car-1`, `gw-ts-1` on `main` | Protocols, inputs, role maps and adjudications as JSON and JSONL, about 5 MB in total. No vectors |
| `gw-answer-path-1`, `gw-answer-prefix-1`, `gw-sg-bridge-1`, `gw-sg-construct-1`, `gw-sg-construct-2`, `gw-element-1` | Run outputs as JSONL with logs. No vector stores |
| `~/chris-models/sg-edit-i2-*`, `sg-edit-i3-*` | Edited containers and verdicts from SG-EDIT-1 qualification. Not captures |
| `~/chris-models/map7-kshape-capture-v1` | A manifest and a self-test report only (8 KB) |
| `~/chris-models/gw-loop-1` | 20 GB, about 30,600 files, with a checkpoint directory. Not inspected further; it is not a Gemma 3 4B capture set by its layout |

## Not covered by this inventory

- **Registry artefact lists.** The `larql` programme (45 experiments) and `semantic-graph` (52) were searched by
  title only. Artefacts archived to Drive, such as the GW-SG-BRIDGE-1B raw rows, were not enumerated.
- **The SG causal arc's activations**, which were produced in MLX in a different repository. They are from a
  different execution stack and would need a parity argument before any use beside LARQL rows.
- **Other machines.** Only this host was listed.

None of these could change the verdict, because the limits on relations, templates and domain come from the
designs of the earlier studies, not from where their files are kept.

## What can be reused

- The **published results** already cited as priors in the scoping draft.
- The **prompt and population files** on `main` (for example the GW-V2 input and split definitions), as the
  source for the exclusion list and for the countries domain's construction subjects.
- The **capture layout and manifest scheme** of `test3-capture-01` (per-vector hashes, plan hash, status), as
  the model for the new capture.
