# VINDEX2: what still depends on it, and how it could be retired

**Status:** inventory and proposal for owner review, 2026-12-12. Nothing is removed or scheduled by this document. It
follows decision 2 of the engine hardening review: VINDEX3 becomes the primary execution format, and VINDEX2 keeps
correct and secure on its supported paths without gaining new capabilities.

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
| `run --experts`, `--moe-remote`, `--units` | refused; layer workers and dense and routed FFN workers exist | yes, or drop by decision |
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
- **The sparse walk.** It is VINDEX2's distinctive feature, with its own performance claims. VINDEX3 runs the FFN
  densely. Whether the walk should move, or be retired as a measured result, is a decision of its own.
- **Families.** Some model families may run on VINDEX2 and not be admitted by VINDEX3. Stage 0 must produce that list.

## 4. Proposed stages

Each stage ends in a decision. None starts without one.

| stage | work | done when |
|---|---|---|
| 0 | Run every command, statement and route on both formats, and every supported family. Publish the table | the table replaces section 2, and a test keeps it true |
| 1 | Close the gaps marked as needed. Server query routes first, because LQL already has the operations | each route gives the LQL answer on the same container |
| 2 | Stop writing VINDEX2. `--generation v2` needs an explicit legacy flag | a release with notes; reading is unchanged |
| 3 | Move the execution code behind a `legacy-vindex2` build feature, on by default | the default build behaves as before; the build without it passes all VINDEX3 tests |
| 4 | Turn the feature off by default, after at least one release with a notice | reading, browsing and the route forward still work without it |
| 5 | Remove the execution code | nothing in use needs it |

**The way forward for an existing container** is to encode the original checkpoint as VINDEX3. Converting directly
from VINDEX2 is not proposed: many of these files hold weights that have already been rounded, and a conversion would
present them as the original. Patches stay a separate question, because a slot number can only be carried over if both
containers were built from the same weights in the same order.

## 5. Until then

- Security and correctness defects on supported VINDEX2 paths are fixed.
- New capabilities go to VINDEX3 only. A request that needs VINDEX2 is answered by adding it to section 2.
- A new caller of a VINDEX2 loader needs a reason in its pull request. Stage 0 can add a test that holds the list of
  files that call one, so the number can fall but not rise unnoticed.

## 6. Decisions needed

1. Do you agree with the order, starting with stage 0 and the server's query routes?
2. Are the remote-expert options and the older distributed routes to be ported or dropped?
3. Should the sparse walk be carried to VINDEX3, or kept only as a recorded result?
