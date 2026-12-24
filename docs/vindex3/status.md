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
| Integrity | New containers record `system_graph_sha256` in `index.json` (encode, `represent`, `COMPILE`); inspection, verification and execution refuse a mismatched or malformed digest and never repair it. Containers without the field stay readable and are reported as *not covered*. The independent verifier accepts weight-edited containers with and without the digest and refuses one whose digest was dropped, changed or added (PR #944) |
| Continuation identity | Saved server K/V state resumes only on the prepared load that wrote it; otherwise refused as `model_changed` with a fresh prefill. Per load and per process; `ExecutionIdentity` names ordered edits, the platform, the BLAS linkage and the CPU features the kernels choose between, and a backend that does not declare its settings covered is refused reuse (PRs #945, #954; [runtime §4.1](../vindex3-runtime.md#41-three-identities-and-what-each-one-settles)) |
| V2 / LQL | Existing extraction, query, patch and compilation surfaces remain supported; generation selection is deliberate. A staged retirement of VINDEX2 is proposed, not scheduled ([VINDEX2 retirement](../vindex2-retirement.md), PR #941) |

## Changes since v0.6.1

The [v0.8.0](../releases/v0.8.0.md) and [v0.7.0](../releases/v0.7.0.md) release
notes carry the full list with limitations.

| Change | What it means for users | PR |
|---|---|---|
| Interpreter Metal for GPT-1, GPT-2, GPT-Neo and Pythia | `larql run --metal` runs them; f32 checkpoints are rounded to f16 there | #973 |
| OPT, BLOOM and GPT-J | Admitted on the CPU backends and on `larql run --metal`; GPT-J 6B has not been run | #971, #973 |
| GPT-1 and GPT-NeoX (Pythia) | Two new block layouts, declared in the container's graph; five hosted models | #967 |
| Metal for GPT-1, GPT-2, GPT-Neo and Pythia | `metal-lowered-f16` runs them; three f32 checkpoints are over tolerance there ([measurements](../model-qualification.md)) | #969 |
| Raw-prompt BOS | SmolLM2 and gpt-oss prompts no longer start with BOS, as in Hugging Face | #969 |
| Hosted containers on first use | `larql run`, `serve` and `USE` on an `hf://` VINDEX3 repo fetch the whole container; before, they failed until `larql pull` had run | v0.7.0 release pull request |
| Container writers | Outputs are staged and published only once checked; `represent` onto its own output no longer empties the source | #966 |
| Full review | Silent fallbacks and ignored clauses became refusals; some outputs changed on purpose | #968 |
| Resident LQL | `--resident-memory` keeps prepared weights between statements; off by default | #955 |
| Execution identity | Names ordered edits and the host's arithmetic; reuse it can't vouch for is refused | #954 |

## Changes since v0.5.0

All merged to `main` before v0.6.0; the [release notes](../releases/v0.6.0.md)
carry the full list with limitations.

| Change | What it means for users | PR |
|---|---|---|
| Graph digest | See *Integrity* above. v0.5.0 ignores the digest; a v0.5.0 `represent` run on a digested container produces one this release refuses — repeat the step with this release | #944 |
| Continuation model binding | See *Continuation identity* above | #945 |
| FFN output cache removed | The server's FFN output cache (keyed on fired features only, ignoring activation strength and `DELETE`-only layers) is gone; the server always computes the output. `FfnL1Cache` in `larql-inference` (opt-in, demos/benchmarks) is unaffected | #943 |
| Engine hardening | Failed steps and prefills settle like failed blocks (#929); Metal steps past K/V capacity or vocabulary are refused (#934); session edits stay with their bound model (#931); cached `DESCRIBE` answers only its own request (#932); WebSocket `INFER` off the async thread (#930); `DELETE` of a composed VINDEX3 edge removes all of it (#935); `auto-rep` reference reads stored weights (#936); random edit/failure sequence tests (#928, #933); local CI parity (#938). Open items: [hardening inventory](../engine-hardening-inventory.md) (#937) | #928–#938 |
| Metal prompt head once | Lowered Metal prompts run final norm, vocabulary projection and argmax only for the last prompt token; outputs bit-identical on five real models (60/60 runs); `larql bench` lowered-arm prefill figures are not comparable with older runs | #927 |
| Prefill last row | Batched CPU prefill skips the final layer's unread rows (bit-identical; observed/streaming/capture paths still compute every row) | #925 |
| `sysctl` memoisation | Each `sysctl` value is read once per process. No measured latency claim | #946 |
| VINDEX2 retirement plan | Documentation only; nothing removed | #941 |

## Supported architectures and backends

Recognition, admission, encoding and execution are separate gates. A family
in this table is **recognised**: `larql-models` has a row for it in
[`detect/registry/table.rs`](../../crates/larql-models/src/detect/registry/table.rs)
(`larql capabilities` prints the same list). Admission is per checkpoint and
decided by `larql vindex3 plan`; the verdicts cited come from the
[conformance sweep](../arch-conformance/README.md), which judged config and
tensor headers only and carried only Qwen3-0.6B through encode and verify.
A backend is marked only where a cited test, PR or document runs that family on
it. "Not established" means no such evidence was found — not that it fails.

| Family (`model_type`) | Example checkpoints | Admission evidence | CPU (`reference`/`production`) | Metal | Sources |
|---|---|---|---|---|---|
| `qwen` (Qwen3 dense) | Qwen3-0.6B | Admitted; full plan → encode → verify chain; in the production registry | Runs; registry model | Lowered: bit-identical to head-every-token control, 60/60 runs | conformance README; `registry/models/qwen3-0.6b.json`; [getting started](../getting-started.md); PR #927 |
| `gemma3` | gemma-3-270m-it, 1b-it, 4b-it, 12b-it | 4b/27b GREEN in sweep; 270m, 1b, 4b, 12b in the registry | Runs (registry models); real 4B production-CPU test | Lowered: 270m, 1b, 4b measured (PR #927) | registry; `opplan/exec/tests/i5_real.rs`; PR #927 |
| `gemma4` | gemma-4-12b-it, gemma-4-26B-A4B | 12b in registry; 26B-A4B GREEN in sweep | Miniature on every CPU backend; registry 12b runs via `larql pull` | Not established on a real model (lowering covers its semantics in code) | `opplan/exec/tests/gemma4.rs`; getting started |
| `granite` | granite-4.1-3b | In the registry | Runs via `larql pull` | Interpreter `metal` and `metal-lowered-f16` agree token-for-token | registry; getting started; PR #524 |
| `llama` | Llama-3.2-1B | GREEN after wave 4 | Dense fixture only; real-model CPU run not established | Lowered: llama-3.2-1b measured | `fixtures.rs`; PR #927 |
| `gpt2`, `gpt_neo` | gpt2, TinyStories-1M | Admitted, encoded | `reference`/`production` match HF (≤3.4e-4 GPT-2, ≤1.1e-4 GPT-Neo on PR #905's prompts; [more prompts](../model-qualification.md)) | GPT-2 Small runs on `metal-lowered-f16`: ≤3.5e-4 from the CPU when both hold f16-rounded weights. Its checkpoint is f32, and rounding that to f16 moves log-probabilities by up to 1.7e-1 at 300 tokens, over the 5e-2 production tolerance. TinyStories 8M and 33M stay within it; 1M is just over (5.6e-2). Every size: [model qualification](../model-qualification.md). Interpreter `metal` runs them too ([figures](../model-qualification.md)) | PR #905; `metal_lowered/tests/parity` |
| `openai-gpt` (GPT-1), `gpt_neox` (Pythia) | openai-gpt, pythia-70m, 160m, 410m, 1b | Admitted, encoded, verified; GPT-1 and Pythia 1B in the registry ([accuracy test](../hf-f64-accuracy-gpt1-pythia.md)) | `production` matches HF f64 over the whole vocabulary at up to 2044 tokens: ≤5.5e-6 GPT-1, ≤5.9e-3 Pythia on the admission record's prompts (HF's own f32: 2.8e-5, 9.5e-3); [more prompts](../model-qualification.md) give up to 3.1e-2 (HF's own f32: 4.8e-2) | GPT-1 and Pythia 70M, 160M, 410M and 1B run on `metal-lowered-f16`: Pythia ≤2.0e-2 at 300 tokens ([model qualification](../model-qualification.md)), GPT-1 ≤7.2e-5 on f16-representable weights and ≤2.9e-2 on the f32 checkpoint (f16 rounding). Interpreter `metal` runs them too ([figures](../model-qualification.md)) | [admission](../gpt1-gptneox-admission.md); `opplan/exec/tests/block_form` |
| `opt` | opt-125m | Admitted, encoded, verified. opt-350m too, through its projections to and from a 512-wide token table | opt-125m matches HF f64 over the whole vocabulary at 300 tokens: `production` ≤1.6e-5, `reference` ≤1.3e-4 (HF's own f32: 1.2e-4) | Interpreter `metal` ≤1.1e-5 at 300 tokens. Lowered: **refused** (no ungated ReLU kernel) | [admission](../opt-bloom-gptj-admission.md); `opplan/exec/tests/block_form/opt.rs` |
| `bloom` | bloom-560m | Admitted, encoded, verified | bloom-560m against HF f64 over the whole vocabulary at 300 tokens: `production` ≤6.9e-4. `reference` 1.7e-3, **over its 1e-3 gate** from f32 rounding (HF's own f32: 1.7e-3). Every top token agrees | Interpreter `metal` ≤6.3e-4 at 300 tokens. Lowered: **refused** (embedding LayerNorm, ALiBi) | [admission](../opt-bloom-gptj-admission.md); `opplan/exec/tests/block_form/bloom.rs` |
| `gptj` | tiny-random-GPTJ (GPT-J 6B **not run**) | Admitted, encoded, verified | Random miniature checkpoint only: `reference` and `production` within 2.1e-7 of HF f64 at 300 tokens. Its head bias is all zeros, so only the fixture controls test that | Interpreter `metal` ≤2.4e-4 on the miniature. Lowered: **refused** (head bias, interleaved rotary) | [admission](../opt-bloom-gptj-admission.md); `opplan/exec/tests/block_form/gptj.rs` |
| `gpt_oss` | gpt-oss-20b | GREEN in sweep | Routed-MoE miniature on every backend | Lowered `metal-lowered`/`metal-lowered-f16` measured on gpt-oss-20b | `opplan/exec/tests/routed.rs`; [head-fid-2](../head-fid-2.md) |
| `kimi_linear` | Kimi-Linear-48B-A3B | GREEN in sweep | Real-weight stack, logits and greedy tokens (ignored tests, fixture env vars) | Interpreter: KDA and MoE on device with MLA on CPU; lowered: **refused** (non-softmax layers) | `opplan/exec/tests/{stack_real,generate_real,generate_metal}.rs`; `construct.rs` |
| `qwen` (Qwen3.8 hybrid, Gated DeltaNet) | Qwen3.8-27B | GREEN in sweep | Gated DeltaNet executes; HF parity test on real weights (fixture env var) | **Refused**: no DeltaNet Metal kernel; fused query/gate projection refused by the interpreter device path | `opplan/exec/tests/gated_delta_parity.rs`; `vindex3_cmd/args.rs` (`ProductionNvfp4` doc); `construct.rs`; `device_refusal.rs` |
| `mamba2` | (miniature) | Miniature admits | Miniature on `reference` and `production` | Lowered: **refused** (non-softmax) | `opplan/tests/mamba2.rs`; `construct.rs` |
| `qwen` (Qwen2 / Qwen2-MoE) | Qwen2.5, Qwen1.5-MoE | Cleared in sweep waves 6 / 10 | Miniature; real-model run not established | Not established | `opplan/exec/tests/qwen2_moe.rs`; conformance README |
| `kimi_k3` | Kimi-K3 | RED in sweep | Operator closure tests only | MLA q-LoRA, MLA output gate and full-rank KDA gate refused on device | `opplan/tests/k3_*`; `device_refusal.rs` |
| `deepseek_v4` | V4-Flash | AMBER | Hyper-connection miniature only | Not established | `fixtures_hyper_connection.rs` |
| `gemma2`, `mistral`, `mixtral`, `olmo2`, `olmoe`, `exaone4`, `starcoder2`, `glm_moe_dsa`, `glm5_next` | various | Sweep verdicts vary by checkpoint (see conformance README) | Not established | Not established | conformance README |
| `gemma` | gemma-2b, gemma-1.1-2b-it | Admitted, encoded, verified. `hidden_act: gelu` is read as the tanh form | gemma-2b against HF f64 running tanh: `production` ≤1.1e-4 at 300 tokens, `reference` ≤5.0e-4 at 64 (HF's own f32: 6.7e-4) | Interpreter `metal` ≤5.9e-5 at 300 tokens | [model qualification](../model-qualification.md) |
| `lfm2`, `deepseek`, `bitnet`, `muse_glimmer`, `tinymodel`, `moss_tts_realtime` | — | RED, miniature-only or not swept | Not established on a real model | Not established | `table.rs`; conformance README |

Release binaries: Metal backends exist only in the macOS archive's `larql`
(built with `larql-cli/gpu`). Linux and Windows archives are CPU-only, and the
release `larql-server` is built without `vindex3-metal`, so it serves VINDEX3 on
CPU (`.github/workflows/release.yml`).

## In-progress research (not capabilities)

These are not merged and are not part of the current surface: **REUSE-002** incremental execution, a **batched Shannon scorer**, and **QLM
interoperability**. The resident-execution design and its prerequisites are in
the [hardening inventory](../engine-hardening-inventory.md) §5.1.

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
