# VINDEX3 status

**Class: CURRENT.** This page describes repository capabilities, not release
availability. [Generated facts](../generated/current-facts.md) are the authority
for package version, schemas, planner semantics, extraction default and command
inventories. The [candidate specification](../../crates/larql-vindex/docs/vindex3-format-spec.md)
owns the versioned format contract; its byte-level ABI remains candidate.

| Surface | Implemented scope and boundary |
|---|---|
| Plan / encode / inspect | Local and HF source admission, graph/container construction and inspection; support is determined by admission and closure |
| Execute / serve | Canonical component program, CPU and scoped Metal realizations, sessions and HTTP serving; backend support is operator-specific |
| Input / state | CPU Gemma 3 image-prefix adapter; row/canonical continuation and exact full-history replay; multimodal HF parity remains unestablished |
| Dense FFN workers | CPU dense FFN operations with local attention and row KV; artifact/realization binding and fatal failure semantics; [scope](../ffn/distributed.md#dense-ffn-operation-provider) |
| Layer workers | Stateless CPU softmax-prefix RPC and endpoint-only coordinator; no remote KV cache or grid integration; [scope](runtime-followups.md) |
| Represent | Compilation (`represent`: NVFP4, K-quants, plugin encoders; role policy, protections, deployment images), codecs, selection/accounting, teacher-forced measurement over sealed token banks (`token-bank`, `measure`) and evidence/search machinery; quality and promotion require their own evidence |
| Plugins | Codecs, encoders and lowering providers loaded from Unix shared libraries named with `--plugin` on `represent`, `exec` and `measure`, behind a compiler-and-commit ABI stamp; no discovery; lowered Metal arms cannot use plugin providers; [scope](plugins.md) |
| Observe | Canonical decode carrier records, provenance/receipts and optional logit lens through `larql vindex3 observe` |
| Observatory | Recorded-data import, validation, lenses and replay; importing a recording does not execute the model |
| Heads / attribution | `observe --heads`, per-head coverage and reconstruction, measured evidence and descriptive-support contracts; softmax capture has narrower support than Standard observation |
| Intervene | `observe --intervene` supports declared carrier changes and in-kernel CPU softmax head counterfactuals; backend/operator scope is explicit |
| Graph walks | Active transition-support research; its prediction, attribution and executability claims have separate gates |
| V2 / LQL | Existing extraction, query, patch and compilation surfaces remain supported; generation selection is deliberate |

## Planned capabilities

Two capabilities are on the [VINDEX3 roadmap](../../ROADMAP.md#planned-v3-capabilities-added-2026-09-22)
and are **not** part of the current surface. Both are refused explicitly rather
than approximated; the refusal is the truthful boundary until each has a frozen
execution contract and parity gates.

| Planned | Current behaviour |
|---|---|
| **Partial execution / sharding** | CPU layer workers and dense FFN workers are supported; see the current capabilities above. Routed-expert ownership, remote Metal/KDA/MLA workers and grid placement remain open. V3 still refuses `--experts`, `--units`, `--moe-remote`, `--embed-only` and `--no-infer`. |
| **Multimodal embedding handoff** | Partly available. `larql run --image` with `--mm-weights` runs on CPU when the vision checkpoint is of the container's own family, has a fixed number of tokens per image and uses sequential positions; other cases are refused. A general handoff, with the identity and provenance of the embedding's producer, is still planned. Text generation does not depend on the tower. |

Partial execution comes first: the multimodal handoff should reuse its
boundary, identity and provenance rules rather than add a special-case path.

## Current research

The format is the stable conceptual foundation; research tests what can be
learned from execution and its representations. Read these with their own
dates, frozen scopes and stated limitations:

- **Observe:** [carrier observation](../v3-obs-1-carrier-observation.md),
  [logit lens](../v3-lens-1-logit-lens.md), and
  [Observatory bridge](../../observatory/V3-BRIDGE.md).
- **Attribute:** [descriptive head/source support](../v3-attr-1d-descriptive-support.md)
  and [per-head observation](../v3-head-obs-1-per-head-observation.md).
- **Intervene:** [carrier intervention](../v3-intervene-1-carrier-intervention.md)
  and [in-kernel head intervention](../v3-intervene-2-head-intervention.md),
  including the additive-versus-counterfactual comparison.
- **Walk:** [transition-support protocol](../gw-transition-support-paths.md)
  and [dependency freeze](../gw-ts-1-dependencies.md), which separate
  observational prediction, causal attribution and eventual executability;
  the separate causal-read chain records the [GW-V2 result](../gw-v2-results.md).
- **Represent:** [representation contracts](../represent-v1-contract-index.md)
  and [optimizer contracts](../optimizer-contract-index.md).

The [documentation index](../README.md) includes deeper records and proposals.
An index entry or a successful unit test is not a universal model-conformance,
performance or causal witness. See the [documentation policy](../documentation-policy.md)
for CURRENT, NORMATIVE, RECORD and ARCHIVE boundaries.
