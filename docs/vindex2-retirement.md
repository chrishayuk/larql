# One primary engine: what still depends on VINDEX2, and how to consolidate it

**Status:** approved by the owner on 2026-12-12, starting with stage 0 and the server's query routes. This is engine
consolidation, not the retirement of capabilities: **retire duplicated infrastructure, not the research ideas.** No
execution capability is removed until the owner has reviewed the measured table from stage 0 and the migration
options.

The lists come from reading the code at `751e8e0d7`: callers of the VINDEX2 loaders, routes that call
`v2_or_unsupported`, and the VINDEX3 refusals. They were not produced by running every command on both formats. Stage
0 does that.

## 1. Where things stand

- `extract` already asks for VINDEX3 by default, and the README says new work uses it.
- VINDEX2 containers still open, run, serve, patch and compile.
- A VINDEX3 container that reaches a VINDEX2 loader is refused by name, so the two are not confused.

## 2. What only VINDEX2 provides

**"Needed"** is a recommendation, not a decision.

### People using `larql`

| capability | on VINDEX3 today | needed before retirement? |
|---|---|---|
| `run --image` | works on CPU for a vision checkpoint of the same family with a fixed number of tokens per image; not on Metal | decide how much wider it must be |
| `run --experts`, `--moe-remote`, `--units` | refused; layer workers and dense and routed FFN workers exist | the capability yes, the flags no (section 4) |
| `COMPACT MINOR`, `SHOW COMPACT STATUS` | refused | decide: the patch overlay may make them unnecessary |
| `TRACE` with options | refused; plain `TRACE` works | yes |
| `COMPILE … INTO MODEL` | refused | decide: GGUF export covers part of it |
| `slice` into client and server parts | works on VINDEX2 parts; VINDEX3 workers select layers at load | decide |
| `convert quantize` (Q4_K, FP4), `add-feature-major-down` | replaced by `vindex3 represent` for Q4_K; no FP4 equivalent checked | no |

### Server

These answer 501 for a VINDEX3 model.

| routes | note |
|---|---|
| describe, walk, select, relations, explain, infer, insert | LQL offers all of these on VINDEX3, so the work is in the server |
| patches | changes session state; needs the same identity rules as LQL |
| embed, OpenAI embeddings | no VINDEX3 session exposes an embedding yet |
| WebSocket stream, gRPC | same operations, other transports |
| `walk-ffn`, expert, shard, topology, warmup | the older distributed design; VINDEX3 has its own workers |

### Libraries

- **Python:** direct NumPy arrays of gates and features (`Session.vindex`). VINDEX3 offers queries, named tensors and
  captures.
- **KV engines (`larql-kv`):** ten engines for VINDEX2. VINDEX3 ships five continuation providers: `row`, `canonical`,
  `window`, `codec` and `codec-recent`. The research engines (Apollo, Markov residual, TurboQuant, the
  boundary engines, semantic promotion and windowed checkpoints) are not among them under those names. Whether one of
  the five already covers any of them is for stage 0.
- **`larql-inference`:** the sparse FFN walk, `layer_graph` generation, and the ternary (BitNet) loader.

### Research

`larql dev ov-rd`, `parity`, `shannon`, `accuracy` and parts of `bench` and `dec-bench` load VINDEX2. They are the
largest group of callers, and they back recorded results. Those results stay reproducible from the release that
produced them, so this group does not need porting on that account. Tools still in use do.

## 3. What retirement would protect, and its risks

Two engines mean two answers to one question. The hardening review found both kinds: a defect fixed on one side and
still present on the other, and `DELETE` meaning different things.

- **Published VINDEX2 files.** People have downloaded them. Reading must outlive writing, and a container must never
  become unreadable without a way forward.
- **The sparse walk and distributed execution.** Both are kept. Section 4 says how.
- **Families.** Some model families may run on VINDEX2 and not be admitted by VINDEX3. Stage 0 must produce that list.

## 4. What is kept, and in what form

**The sparse FFN walk** is central to what LARQL is for. The VINDEX2 code is not copied. It becomes the reference, and
the work is to find how its computation can be expressed as a VINDEX3 execution strategy. Dense execution stays the
numerical authority. A strategy declares its fidelity, and an approximate one never silently replaces dense execution.

| strategy | place in VINDEX3 |
|---|---|
| canonical dense execution | numerical authority |
| sparse FFN walk | alternative strategy, qualified against dense |
| fixed and conditional edges | existing experimental primitives |
| indexed contextual addressing | research |
| demand-driven execution, incremental reuse | exact |
| native graph programs | possible new class, studied separately |

**Distributed expert, FFN and layer execution** is consolidated around the VINDEX3 workers. Stage 0 lists what they
cannot do yet. An older route or flag is retired once its function has an adequate replacement, and is not ported for
its own sake.

## 5. Stages

Each stage ends in a decision.

| stage | work | done when |
|---|---|---|
| 0 | Run every command, statement and route on both formats, and every supported family. An inventory, not an instruction to port everything | a table replaces section 2, and a test keeps it true |
| 1 | Close the gaps that are needed, the server's query routes first, because LQL already has the operations | each route gives the LQL answer on the same container |
| 2 | Stop writing VINDEX2. `--generation v2` needs an explicit legacy flag | a release with notes; reading is unchanged |
| 3 | Move the execution code behind a `legacy-vindex2` build feature, on by default | the default build behaves as before; the build without it passes all VINDEX3 tests |
| 4 | Turn the feature off by default, after at least one release with a notice | reading, browsing and the route forward still work without it |
| 5 | Remove the duplicated execution code | every capability kept in section 4 runs on VINDEX3 |

Stages 2 to 5 each need their own approval. This work does not come before resident execution, REUSE-002 or the graph
execution research.

**The way forward for an existing container** is to encode the original checkpoint as VINDEX3. Converting directly
from VINDEX2 is not proposed: many of these files hold weights that have already been rounded, and a conversion would
present them as the original. Patches stay a separate question, because a slot number can only be carried over if both
containers were built from the same weights in the same order.

## 6. Until then

- Security and correctness defects on supported VINDEX2 paths are fixed.
- New capabilities go to VINDEX3 only. A request that needs VINDEX2 is answered by adding it to section 2.
- A new caller of a VINDEX2 loader needs a reason in its pull request. Stage 0 can add a test that holds the list of
  files that call one, so the number can fall but not rise unnoticed.
