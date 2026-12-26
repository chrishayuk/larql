# LARQL CLI Reference

```
larql <COMMAND> [OPTIONS]
```

## Primary commands

Ollama-style day-to-day verbs. Models can be referenced by cache
shorthand (`gemma-3-4b-it-vindex`), `owner/name`, `hf://owner/name`, or
a local directory path — see [Model resolution](#model-resolution) below.

`larql --help` lists the everyday verbs (`run`, `chat`, `pull`, `list`,
`show`, `rm`, `link`, `serve`, `repl`, `lql`, `vindex3`, `bench`, `doctor`) first and
groups the rest — models and cache, build, server, factory, graph-file
query, research and diagnostics — under their own headings.

| Command | Description |
|---|---|
| `run <model> [prompt]` | Run inference. One-shot if prompt given; chat loop if not. |
| `chat <model>` | Alias for `run <model>` with no prompt. |
| `pull <model>` | Cache or refresh a Hugging Face repo: download a vindex, encode a raw checkpoint to VINDEX3, or re-encode an encoded checkpoint whose revision moved. |
| `model <subcmd>` | Manage HuggingFace **model** repos — stage a checkpoint's own files (companion to `pull`, which caches vindexes and encodes checkpoints). |
| `link <path>` | Register a local vindex directory with the cache so `run` / `list` / `show` find it by shorthand. |
| `list` | Show cached vindexes (source, generation, size, layers, hidden, and whether this build can open them). |
| `show <model>` | Vindex metadata and file inventory. |
| `slice <source>` | Carve a subset of a vindex (`client` / `attn` / `embed` / `server` / `browse` / `router` / `expert-server`). |
| `publish <source>` | Publish a vindex to HuggingFace — full + slice siblings + collections. |
| `rm <model>` | Evict a cached vindex. |
| `registry check [DIR]` | Validate the VINDEX3 production registry (`registry/index.json` + `registry/models/*.json`): schema, pinned revisions, attestation, every referenced model file present, `default_variant` resolvable, ABI supported. Without `DIR` it checks the registry embedded in the binary. |
| `bench <model>` | Benchmark decode throughput on a real vindex or VINDEX3 container (Metal / CPU / Ollama). |
| `accuracy <model>` | Split-axis accuracy suite for KV engines — parametric vs in-context vs conflict, scored by top-1 match and Shannon bits/token. |
| `dec-bench <subcmd>` | DEC residual-replay loadgen — `capture` a residual pool, `replay` batch × wire × dispatch sweeps, `drift` the C6 wire-fidelity gate. |
| `k3-ledger <subcmd>` | K3 serving ledger — miss budget, weight touch, dense-precision frontier and speculative block economics, derived from the checkpoint's own tensor table. *(research builds only — see [the `research` feature](#research-tooling-and-the-research-feature))* |
| `shannon <subcmd>` | Next-token bit scoring, slot probes, repetition probes, layer lens, demo arithmetic coding. `shannon verify` is research builds only. |
| `serve <model>` | Serve a vindex over HTTP + gRPC. |
| `server-capabilities <SERVER_URL> [--json] [--routes]` | Ask a running LARQL server what it will and will not do (`GET /v1/capabilities`). Distinct from `capabilities`, which reports what this release recognises. |
| `serve-session --config <POLICY.json> --socket <PATH>` | Unix only. Serve one VINDEX3 container to one client over a Unix socket: typed JSON-line operations only (no LQL text), under a policy that fixes the container, workdir, allowed operations, edit-execution budget and limits, with an append-only audit log. Not an OS sandbox. See [the session service](lql-session-service.md). |
| `doctor` | Check this install is ready for the quick start: version, hardware, backends, `larql-server`, caches, Hugging Face access. |

## Build / extract

| Command | Description |
|---|---|
| `extract <model-id>` | Build a .vindex from a HuggingFace model (safetensors/GGUF/MLX → queryable). |
| `extract-index` | Backwards-compat alias of `extract`. |
| `build` | Build a custom vindex from a Vindexfile (FROM + PATCH + INSERT + DELETE). |
| `compile` | Compile vindex patches into model weights (AOT). |
| `convert` | Convert between formats (GGUF ↔ vindex, safetensors → vindex; `quantize` for FP4/Q4_K_M). |
| `hf` | HuggingFace Hub: `download` / `publish` a vindex, or flip a published repo's `visibility`. |
| `verify` | Verify a container. VINDEX2: SHA256 checksums. VINDEX3: structural inspection with every payload re-hashed, plus the system-graph digest where the container records one. |
| `diag` | Engine diagnostic — print which kernel paths fire for a vindex, validate Q4_K/Q6_K strides, optional `--probe` runs a real forward pass. |
| `parity` | Cross-backend numerical diff (`reference` / `cpu` / `metal`) at well-known checkpoints. *(research builds only — see [the `research` feature](#research-tooling-and-the-research-feature))* |
| `moe-locality <trace>` | Expert-selection locality over a routing trace — does speculative decoding amortise the expert bank, and can a hot cache work? *(research builds only — see [the `research` feature](#research-tooling-and-the-research-feature))* |

## Factory

Vindex Factory tooling ([docs/vindex-factory.md](vindex-factory.md)) —
recipe validation, `build_id`, capability reporting, card generation,
the PREFLIGHT→RELEASE build driver, checkpoint inventory, and the
VINDEX3 container verbs.

| Command | Description |
|---|---|
| `recipe validate <FILE>` | Structurally validate a recipe file; prints every problem found. |
| `recipe build-id <FILE>` | Print a recipe's `build_id` (content hash over source+extractor+outputs). |
| `recipe estimate <FILE>` | Upstream size, per-output size, executor recommendation, and a cost band. Touches the network. |
| `recipe build <FILE> [--scratch-dir DIR]` | Run PREFLIGHT→RELEASE: fetch the pinned revision, extract, slice, verify checksums, publish private, then flip public. Prints a `BuildRecord` as JSON; exits non-zero on a stage failure. |
| `capabilities` | Print this release's capability manifest — recognised architectures and what each supports. |
| `card render` | Render a Hub model card from a recipe, manifest, and verification report. |
| `inspect-hf <dir>` | Machine-readable architecture inventory of an HF checkpoint dir — identity, per-layer attention policy, tensors, and every config key this build does not consume. |
| `vindex3 <subcmd>` | VINDEX3 container verbs — `plan`, `encode`, `inspect`, `references`, `verify`, `ops`, `exec`, `represent`, `observe`, `sensitivity`, `consequence`, `token-bank`, `measure`, `auto-rep`. See [`larql vindex3`](#larql-vindex3). |
| `optimizer-mcp` | Serve a stored physical-plan search record over MCP, read-only. *(research builds only)* |

## LQL

| Command | Description |
|---|---|
| `repl` | Launch the LQL interactive REPL (type `help`; it always exits 0). |
| `lql '<stmts>'` | Run one or more `;`-separated LQL statements in one process and one session. Exit 0: all succeeded; 1: any failed; 2: a verification contract was violated and nothing failed. `larql lql 'HELP;'` lists the statements. |

## Research tooling and the `research` feature

Research and interpretability tooling is compiled only when larql-cli's
`research` cargo feature is on. It is a **default** feature, so
`cargo build`, `cargo install --path crates/larql-cli` and CI all include
it; the tagged release binaries (`.github/workflows/release.yml`) are built
**without** it. Gated commands:

- `larql dev <subcmd>` — the whole tree, including `ov-rd`, and every
  legacy top-level alias of it (`larql walk`, `larql weight-extract`, …)
- `larql k3-ledger`, `larql parity`, `larql moe-locality`, `larql optimizer-mcp`
- `larql shannon verify` (it drives repo-relative Python scorers)

A binary built without the feature refuses these by name, with exit code 2:

```
Error: `larql walk` is a research command; this larql binary was built
without the `research` cargo feature (rebuild with `--features research`)
```

To build the release shape locally: `cargo build -p larql-cli
--no-default-features` (CPU-only) or `--no-default-features --features gpu`
(Metal). `dec-bench` and `accuracy` are **not** gated: the DEC driver
scripts run `dec-bench replay` from the release archive, and `accuracy` is
the KV-engine quality suite that sits beside `bench`.

## Research / interpretability tools — `larql dev <subcmd>`

Research builds only (see
[the `research` feature](#research-tooling-and-the-research-feature)).

All extraction / probing / benchmark tooling lives under `larql dev`.
The pre-redesign top-level invocations (`larql walk …`,
`larql weight-extract …`, etc.) are rewritten to `larql dev <name>`
transparently by an argv trampoline, so existing scripts continue to
work.

```
larql dev --help
larql dev walk --index X.vindex --prompt "..." --predict
```

See [Research commands (dev)](#research-commands-dev) below for the full
list.

## Model resolution

The `<model>` argument on `run`, `chat`, `serve`, `show`, `rm`, and
`pull` resolves in this order:

1. **`hf://owner/name[@rev]`** —
   - already encoded (see below) → the encoded cache entry, no network;
   - a published vindex (the repo carries `index.json`) → download (if
     not cached) via HF hub API, return the cache path — unchanged;
   - a raw Hugging Face checkpoint (`config.json` + safetensors, no
     `index.json`) → **encoded to VINDEX3 on first use** and cached.
2. **Existing local directory** — use as-is.
3. **`owner/name`** — cache lookup first; fall back to step 1 on
   `hf://owner/name`.
4. **Plain name** — search every cache for a unique entry: local links
   by their name, HF and encoded entries by the `name` half of
   `owner/name`. Ambiguous shorthands error out and list candidates.

`rm` never downloads — it only resolves against the cache.

### Inspection and research verbs never download

Every `larql vindex3` verb that reads an existing container (`inspect`,
`references`, `verify --container`, `ops`, `exec`, `represent`, `observe`,
`sensitivity`, `consequence`, `token-bank`, `measure --reference/--candidate`,
`auto-rep`), and `larql shannon decode-diff`, takes the same identifier as
`run`: a directory, `hf://owner/name[@rev]`, `owner/name`, or a cache
shorthand. They resolve against what is already on this machine and never
fetch or encode:

1. **An existing path** is used unchanged, even if a cached entry shares
   its name.
2. **Something that can only be a path** (absolute, `./`, `../`, `~`, or
   containing `\`) is passed to the verb unchanged even when it does not
   exist, never looked up as a name.
3. **`hf://owner/name[@rev]`** — the encoded cache at that revision; for
   the default revision, also a cached vindex of that repo.
4. **`owner/name`** and **plain names** — the cache lookup of
   [Model resolution](#model-resolution) steps 3–4 without its download
   fallback, with the same ambiguity error.

A name that is not on this machine is an error naming the commands that
fetch it (`larql run hf://…`, `larql pull hf://…`, `larql link <dir>`), so
pointing an inspection verb at a name never starts a multi-gigabyte
download.

```bash
larql run hf://Qwen/Qwen3-0.6B "Hello"     # first run: fetch and encode
larql vindex3 inspect Qwen3-0.6B           # later: by name, no network
larql vindex3 observe Qwen3-0.6B --prompt "The capital of France is" --record run.jsonl
```

`larql lql` and `larql repl` apply the same rule to LQL's `USE`, so
`USE "Qwen3-0.6B";` binds the cached model and an uncached name gives the
same fetch guidance. An `hf://` URI in `USE` keeps LQL's own behaviour
(it downloads a published vindex).

### First run of a Hugging Face checkpoint

```bash
larql run hf://Qwen/Qwen3-0.6B "The capital of France is"   # encodes once, then runs
larql run Qwen3-0.6B "The capital of France is"             # later: shorthand, no encode
```

When `hf://owner/name` is a checkpoint rather than a vindex, LARQL runs
the `larql vindex3 encode` pipeline on it — safetensors headers staged,
the plan gated on the text-generation capability, then only the tensors
the plan needs fetched by byte range — and writes the container to the
**encoded cache**:

```
$LARQL_HOME/encoded/                 (default ~/.cache/larql/encoded/)
  models--<owner>--<name>/
    refs/<rev>                       commit <rev> resolved to at encode
    snapshots/<commit>/              the VINDEX3 container
```

- **Keyed by repo and commit.** The revision (default `main`) is resolved
  to its commit before anything is encoded; a later run of the same
  revision is answered from `refs/` with no network; `run` never asks the
  hub whether the revision moved.
- **Refreshed by `pull`.** `larql pull hf://owner/name[@rev]` (or
  `larql pull <name>`, the encoded entry's shorthand) re-resolves the
  revision against the hub. Unchanged → `already up to date (commit …)`,
  nothing encoded. Moved → the new commit is encoded through the same
  atomic store, `refs/<rev>` is repointed, and only then is the superseded
  snapshot pruned (kept if another recorded revision still names it). A
  refresh that is refused or interrupted leaves the old entry runnable.
- **Atomic.** The encode writes into a `.partial-*` directory beside
  `snapshots/` and is renamed into place only on success; an interrupted
  encode never leaves an entry that looks valid, and its leftovers are
  swept by the next encode of that repo.
- **Listed, removable, runnable by shorthand.** Entries show in
  `larql list` with source `encoded`; `larql rm <name>` evicts the whole
  repo; `larql run <name>` (the repo's name half, e.g. `Qwen3-0.6B`) or
  `larql run owner/name` runs it.
- **Refusal.** If the plan is not admissible for text generation the run
  is refused with the blocking findings listed one per line — after
  reading only headers, before anything is announced as encoding — and a
  pointer to `larql vindex3 plan hf://owner/name --capability
  text-generation`, which applies the same gate and prints the full plan.

### `larql run`

One-shot inference or interactive chat.

```
larql run <MODEL> [PROMPT] [OPTIONS]
```

| Flag | Description | Default |
|---|---|---|
| `<MODEL>` | Vindex dir, VINDEX3 container, `hf://owner/name`, `owner/name`, or cache shorthand | — |
| `[PROMPT]` | Prompt text; omit to enter chat mode | — |
| `-n, --max-tokens <N>` | Max tokens to generate autoregressively | 64 |
| `--raw` | VINDEX3 only: send the prompt verbatim (plain completion) instead of through the container's chat template. VINDEX2 runs refuse it; set `LARQL_RAW_PROMPT=1` there | false |
| `--no-verify` | VINDEX3 only: skip checking segments against the hashes in `index.json`. The check reads the whole model on the first run, then only when a file has changed; a mismatch refuses the run | false |
| `--top <N>` | Show the top-K prediction table per step instead of just the argmax (implied by `--verbose`) | 1 |
| `--kv-cache <KIND>` | KV cache strategy: `standard` (full FP32, unbounded), `markov-bounded` (sliding window), `none` (no cache, O(N²)) | standard |
| `--context-window <N>` | Sliding-window size when `--kv-cache markov-bounded`; `0` = unbounded | 0 |
| `--metal` | Force the Metal GPU path (macOS only). Default is CPU on non-macOS, Metal on macOS when available | auto |
| `--ffn <URL>` | Route dense FFN to a remote larql-server. Attention runs locally; each layer's FFN is a round trip | — |
| `--ffn-timeout-secs <N>` | HTTP timeout for `--ffn` | 60 |
| `--ffn-dispatch <streaming\|batch>` | Dense FFN dispatch when `--ffn` is set. `streaming` runs N sequential round-trips per token; `batch` predispatches all layers in parallel and refines in a second Metal pass | streaming |
| `--ffn-predispatch-iters <N>` | Refinement iterations for `--ffn-dispatch batch`. Higher = more accurate, slower | 1 |
| `--moe-shards <SPEC>` | MoE expert dispatch: `"0-63=URL1,64-127=URL2"`. Client runs the router locally; expert calls fan out | — |
| `--moe-units-manifest <PATH>` | Fine-grained per-(layer,expert) shard map from JSON. Mutually exclusive with `--moe-shards` | — |
| `--moe-dispatch <streaming\|batch>` | Same shape as `--ffn-dispatch`, applied to MoE expert calls | streaming |
| `--moe-predispatch-iters <N>` | Refinement iterations for `--moe-dispatch batch` | 1 |
| `--experts` | Enable WASM-expert dispatch (gcd, base64, …) at FFN slots | false |
| `--experts-dir <PATH>` | Directory of `.wasm` experts (overrides default lookup) | — |
| `--ops <NAME[,…]>` | Restrict `--experts` to a comma-separated subset of op names | all |
| `--constrained` | Run constrained-decoding mode (require all generated tokens to satisfy declared ops) | false |
| `-v, --verbose` | Verbose load / timing output | false |
| `--emit-ids` | Print the prompt token ids and the generated ids to stderr, so the run can serve as an id-level oracle for `larql vindex3 exec --tokens` on the same model (VINDEX3 containers; `--routed-from --metal` composed runs) | false |

Remote shards and FFN servers started with `--api-key` need the key from the client. Set `LARQL_SHARD_API_KEY` and it is sent as `Authorization: Bearer <key>` to every `http://`, `https://` and `unix://` shard and to `--ffn` servers. The gRPC shard transport (`grpc://`, `grpcs://`) cannot send it yet, and a gRPC shard is refused while the key is set.

**VINDEX3 containers.** A container written by `larql vindex3 encode` is
detected from its `index.json` generation and routed to its own arm: the
container's program runs through the VINDEX3 interpreter — the same one
`larql vindex3 exec` reports on, prepared by the same code — with the
tokenizer the container carries. Decode is greedy. The prompt goes
through the chat template the container carries (`chat_template.jinja`,
else `tokenizer_config.json::chat_template`), rendered by the same
`larql_inference::chat` machinery the VINDEX2 run uses; `--raw` sends it
verbatim instead, and a container with no template runs raw and says so
once on stderr. Generation stops at the first EOS from the container's
`generation_config.json` (for an instruct model, its end-of-turn token)
or at `--max-tokens`. `--metal`
selects the Metal realisation (macOS, `gpu` feature); otherwise the
`larql-compute` CPU kernels run. Weights load once; each prompt — one on
the command line, or every line of chat mode — starts from a fresh
continuation state; in chat mode the conversation so far is re-rendered
through the template every turn, so earlier turns reach the model as
text (a VINDEX2 chat loop answers each line on its own). Flags that describe the dense VINDEX2 engine
(`--top`, `--ffn`, `--routed-from`,
`--moe-shards`, `--moe-units-manifest`, `--experts`, `--experts-dir`,
`--ops`, `--constrained`, and the `--kv-cache` and `--engine` values
VINDEX3 does not provide) are refused by name
rather than ignored. `--image` runs on CPU with `--mm-weights` naming a
vision checkpoint of the container's own family; other combinations are
refused. A container encoded from a checkpoint that had no
`tokenizer.json` cannot tokenise text and is refused; run it from ids
with `larql vindex3 exec --tokens`.

Examples:

```bash
larql run gemma-3-4b-it-vindex "The capital of France is"
larql run chrishayuk/gemma-3-4b-it-vindex           # chat mode
larql run hf://chrishayuk/gemma-3-4b-it-vindex      # explicit HF
larql run hf://Qwen/Qwen3-0.6B "…"                  # HF checkpoint: encoded on first run
larql run gemma4-31b.vindex --ffn http://server:8080 "…"
larql run qwen3-0.6b.vindex3 "Write a haiku about Rust."  # VINDEX3, chat template
larql run qwen3-0.6b.vindex3 --raw "The capital of France is"  # plain completion
larql run qwen3-0.6b.vindex3 --metal --emit-ids "…"       # Metal; ids to stderr
```

### `larql chat`

Interactive chat. Alias for `run <model>` with no prompt.

```
larql chat <MODEL> [OPTIONS]
```

| Flag | Description | Default |
|---|---|---|
| `<MODEL>` | Vindex dir, `hf://owner/name`, or cache shorthand | — |
| `-n, --max-tokens <N>` | Max tokens per chat response | 64 |
| `--raw` | VINDEX3 only: send each line verbatim (no template, no history) | false |
| `--no-verify` | VINDEX3 only: skip the segment check, as in `larql run` | false |
| `--ffn <URL>` | Route FFN to a remote larql-server | — |
| `--ffn-timeout-secs <N>` | HTTP timeout for `--ffn` | 60 |
| `-v, --verbose` | Verbose load / timing output | false |

`larql chat` is a thin shim — under the hood it constructs the same `RunArgs`
as `larql run` (with `prompt: None`) and the chat-loop UX is implemented in
`run_cmd::run`. The richer flag surface above (sampling, KV cache, MoE) is
available via `larql run <model>` with no prompt.

### `larql bench`

Benchmark decode throughput on a real vindex. Reports tok/s for each backend
(default `metal`) and optionally a side-by-side against a local Ollama server
or a remote larql-server FFN grid.

```
larql bench <MODEL> [OPTIONS]
```

| Flag | Description | Default |
|---|---|---|
| `<MODEL>` | Vindex dir, `hf://owner/name`, or cache shorthand | — |
| `--prompt <TEXT>` | Prompt to time (kept short to keep prefill consistent across runs) | "The capital of France is" |
| `-n, --tokens <N>` | Number of decode steps to measure | 50 |
| `--warmup <N>` | Discarded warmup steps before measurement (smooths first-call allocation effects) | 3 |
| `--backends <LIST>` | Comma-separated backend list. Supported: `metal`, `cpu` | metal |
| `--ollama <MODEL>` | Also query a local Ollama server with this model name (e.g. `gemma3:4b`). Requires `ollama serve` running | — |
| `--engine <LIST>` | Comma-separated KV engines to bench alongside the GPU path. Supported: `markov-rs`, `unlimited-context` | — |
| `--ffn <URL>` | Bench the grid path: route FFN to a remote larql-server | — |
| `--ffn-dispatch <streaming\|batch>` | Same shape as `larql run --ffn-dispatch` | streaming |
| `--moe-shards <SPEC>` | Bench the remote MoE expert path | — |
| `--routed-from <DIR>` | Serve the routed expert banks from a VINDEX3 container, exactly as `larql run --routed-from` composes them — the plain bench on the same spine is the controlled comparison | — |
| `--moe-dispatch <streaming\|batch>` | Same shape as `larql run --moe-dispatch` | streaming |
| `--moe-predispatch-iters <N>` | Refinement iterations for batch dispatch | 2 |
| `--profile` | Print per-stage timing breakdown for each engine (markov-rs only for now) | false |
| `--wire <f32,f16,i8>` | Comma-separated wire formats to compare end-to-end. Requires `--ffn` | — |
| `--bench-grid` | Shard-count scaling sweep: with `--moe-shards`, reruns with 1..N shards from the provided map | false |
| `--concurrent <N>` | Simulate N concurrent clients; reports aggregate tok/s and per-client p99 | 1 |
| `--output <json>` | Emit machine-readable JSON alongside the table output | — |
| `--output-file <PATH>` | Write JSON output to this file instead of stdout | — |

Examples:

```bash
larql bench gemma3-4b-it-vindex --backends metal,cpu
larql bench gemma3-4b-it-vindex --ollama gemma3:4b
larql bench gemma4-26b-a4b.vindex --moe-shards "0-63=http://a:8081,64-127=http://b:8082"
LARQL_GPU_ROUTE=1 larql bench gpt-oss-20b-q4k.vindex --warmup 16 -n 256 --routed-from ~/models/gpt-oss-20b-experts-mxfp4.v3
larql bench model.vindex3 --backends cpu,metal,production-q4k --ollama gemma3:4b
```

**VINDEX3 containers.** A V3 container is detected by generation and benched
through its own program on the serving path: operands prepared once, a batch
prefill into fresh continuation state, then a decode session stepping one
greedy token at a time. Opening and preparation are reported on stderr and
excluded from the row. The row statistic is the V2 one (mean, p50 and p99 over
every step after `--warmup`), so V2 and V3 rows are the same measurement;
`larql vindex3 exec --generate` reports a last-half mean instead.

In `--backends`, `cpu` is the `production` kernels that `larql run` and
`larql serve` execute, and `metal` is the Metal realization (`larql run
--metal`). Any `larql vindex3 exec --backend` name is also accepted, for
example `production-q4k` or `metal-lowered`. Rows are labelled
`vindex3-<backend>`. On device backends, the note splits each token into
time inside device calls, interpreter glue and submissions per token. When
the device measures its own command buffers (Metal does), the device time is
split further, as `device D ms/tok (host H + queue Q + gpu G)`:
- **host:** work around each submission (staging, encode, readback);
- **queue:** commit to completion that is not GPU execution;
- **gpu:** the GPU's own span. Flags that configure
the V2 engine or its remote paths (`--engine`, `--ffn`, `--wire`,
`--ffn-policy`, `--moe-shards`, `--routed-from`, `--bench-grid`,
`--via-executor`, `--profile`, `--metal`, `--concurrent`) are refused by name.
`--ollama` remains available as an external baseline.

The lowered Metal arms (`metal-lowered`, `metal-lowered-ffn`,
`metal-lowered-no-head`, `metal-lowered-mxfp4`, `metal-lowered-mxfp4-ffn`,
`metal-lowered-f16`) execute outside the interpreter, one command buffer per
token, and are timed by the same row statistic:
- **Loading:** weights are made resident once.
- **Warm-up:** one untimed token, then the session is reset to position 0.
- **Prompt:** executed one position per step. There is no batch prefill on
  this path, so its prefill column is not comparable with an interpreter row's.
  Since PR #927 the final norm, vocabulary projection and argmax run only for
  the last prompt token (`LoweredSession::prefill`); lowered-arm prefill
  figures taken before that change are not comparable with later ones.
- **Device note:** `gpu G ms/tok + off-gpu O ms/tok`. The note sums the command
  buffers' GPU span, and counts submissions at each commit. The host never
  blocks inside a device call on this path, so there is no call time to split.
- **Reset check:** the timed run must begin with the same ids as the warm-up
  from a fresh session, or the row is refused.
- **Fingerprint:** covers the generated text only. The lowered decode reads
  back the device argmax id, not the logits.

### `larql accuracy`

Split-axis accuracy suite for KV engines. Runs each selected engine through
three corpora and reports them **separately**, because a single aggregate score
hides the thing that discriminates engines:

- **Parametric** — short factual completions; the answer is in the weights, so
  any K/V strategy should score near 100%. A low score here means something is
  broken, not compressed.
- **In-context** — needle-in-haystack at scaling context lengths. The answer is
  planted in the prompt, so compressed engines (sliding window, residual
  replacement, quantised K/V) may lose it as context grows.
- **Conflict** — the in-context premise contradicts pretraining; scored as
  `followed_context` vs `parametric_fallback`. The most engine-discriminating
  axis of the three.

Each cell reports both top-1 match rate and Shannon bits-per-token
(`-log2 P(expected_first_token | prompt)`, lower = more confident).

```
larql accuracy <MODEL> [OPTIONS]
```

| Flag | Description | Default |
|---|---|---|
| `<MODEL>` | Vindex dir, `hf://owner/name`, or cache shorthand | — |
| `--engines <LIST>` | Comma-separated KV engine specs (same syntax as `larql bench --engine`) | `standard,markov-rs,unlimited-context,turbo-quant,apollo` |
| `--quick` | 5-prompt parametric, 2 shortest needles, 5-prompt conflict | false (full: 101 parametric + 7 needles + 20 conflict) |
| `--parametric-n <N>` | Override parametric corpus size; ignored under `--quick` | — |
| `--needle-max-tokens <N>` | Max needle context length; `32768` for the full sweep | 8192 |
| `--no-conflict` | Skip the conflict corpus | false |
| `--ffn <SPEC>` | FFN dispatch policy, e.g. `dense`, `walk:k=100`, `'{walk:k=100}@layers=14-27;{dense}@otherwise'` | uniform `dense` |
| `--output-file <PATH>` | Write a JSON report; the split table still prints to stdout | — |

Apollo is in the default engine set deliberately: without a constellation store
loaded it shows a 0% served rate on every corpus, surfacing as
`SkippedRetrievalMiss` outcomes with a visible `served_rate < 1.0`. That row is
honest about being unable to serve rather than silently dropped or
mis-attributed.

```bash
larql accuracy gemma3-4b-it-vindex --quick
larql accuracy gemma3-4b-it-vindex --engines standard,turbo-quant --needle-max-tokens 32768
```

### `larql dec-bench`

The DEC funnel's residual-replay loadgen ([`docs/dec-funnel.md`](dec-funnel.md)).
larql's decode loop is single-sequence — `--ffn-dispatch batch` batches *layer
dispatches* within one token step, not sequences — so the batch axis cannot be
measured with `larql bench`. `dec-bench` captures real per-layer residuals from
single-stream decode, then replays them as B-row requests against an expert
server. Replay is model-free, so a pool captured on a Mac runs unchanged on the
x86/Linux arms.

```
larql dec-bench <capture|replay|drift> [OPTIONS]
```

#### `larql dec-bench capture`

Runs single-stream decode over a fixed prompt set against a live expert server,
recording each step's pre-normed per-layer residuals into a portable pool
(`manifest.json` + `residuals.bin`).

| Flag | Description | Default |
|---|---|---|
| `<MODEL>` | Vindex dir, `hf://owner/name`, or cache shorthand | — |
| `--ffn <URL>` | Expert-server URL (loopback for DEC-0 arm M) | — |
| `--prompts-file <PATH>` | Prompts file, one per line (fixed set, checked in) | — |
| `--num-prompts <N>` | Prompts to capture — this is the **max replay batch size** | 64 |
| `--steps <N>` | Decode steps captured per prompt | 16 |
| `--routing` | Also capture routed-experts sidecars (`raw.bin`/`normed.bin`/`routing.bin`) for the routed replay arm. `top_k` comes from the model arch; errors if the model has no MoE. Without it the pool is byte-identical to the walk-ffn-only format | false |
| `--metal` | Use the Metal GPU attention backend (required on macOS for remote-FFN decode) | false |
| `--out <PATH>` | Output pool directory | — |
| `--ffn-timeout-secs <N>` | Per-request timeout | 60 |

#### `larql dec-bench replay`

Sweeps batch × wire × dispatch against the server using B-row frames built from
the pool, emitting the `dec/*` metric schema. Distinct prompts per row keep MoE
routing realistic.

| Flag | Description | Default |
|---|---|---|
| `--ffn <URL>` | Expert-server URL | — |
| `--capture <PATH>` | Capture pool directory | — |
| `--endpoint <walk-ffn\|experts>` | `walk-ffn` = dense/shared-expert path; `experts` = routed multi-layer path (needs a `--routing` pool; wire limited to f32/q8k) | walk-ffn |
| `--batch <LIST>` | Comma-separated rows per request | 1,8,16,32,64 |
| `--wire <LIST>` | `f32`/`f16`/`i8`/`q8k`, or asymmetric in/return pairs like `f16/i8` (walk-ffn only — q8k is its own endpoint and cannot pair) | f32,f16,i8,q8k |
| `--dispatch <LIST>` | `streaming` (sequential per-layer), `batch` (all layers in parallel) | streaming,batch |
| `--layers <A-B>` | Inclusive layer range to replay | all |
| `--steps <N>` | Steps replayed per repeat | all captured |
| `--repeats <N>` | Repeats per sweep point | 3 |
| `--warmup-passes <N>` | Discarded full passes per point — mmap-backed weights pay first-touch faults per layer | 1 |
| `--timeout-secs <N>` | Per-request timeout (note: `capture` and `drift` spell this `--ffn-timeout-secs`) | 60 |
| `--output-file <PATH>` | Full JSON run record | — |
| `--pulse-file <PATH>` | `dec/*` pulse JSONL (rig `$CHUK_METRICS` format) | — |
| `--pulse-per-layer` | Include per-layer p50/p99 in pulse lines (always in the JSON record) | false |
| `--net-rtt-ms <F>` / `--net-gbps <F>` | Record measured link characteristics (spec §6 gate) | — |

i8 **return** frames need `LARQL_I8_WIRE=1` server-side or the direction falls
back — the fallback is recorded in `served_wire_out`, never silently.

#### `larql dec-bench drift`

The C6 wire-fidelity gate. Scores a pinned corpus **teacher-forced** (NLL of
fixed text, not generation) through the production remote-FFN decode path once
per wire arm plus once at f32/f32 as the in-run baseline, then gates each arm's
bits/char drift. The metric is exact math given weights + wire — no sampling, no
timing — so unlike `replay` and `larql bench` it is **battery- and thermal-safe**.

| Flag | Description | Default |
|---|---|---|
| `<MODEL>` | Client-side attention weights — must match the expert server's model | — |
| `--ffn <URL>` | Expert-server URL, or an `A-B=URL,...` shard map | — |
| `--corpus <PATH>` | UTF-8 corpus to score | the shannon-verify CI corpus |
| `--bytes <N>` | Limit to first N bytes (UTF-8 boundary) | whole corpus |
| `--wire <LIST>` | Arms to score; the f32/f32 baseline always runs first regardless | f32,f16,i8,q8k |
| `--gate-pct <F>` | Max \|bits/char drift\| vs baseline, percent (pre-registered C6 gate) | 0.5 |
| `--metal` | Metal GPU attention backend (required on macOS) | false |
| `--output-file <PATH>` / `--pulse-file <PATH>` | JSON run record / `dec/*` pulse JSONL | — |

Examples:

```bash
# capture a 64-prompt pool, routed sidecars included (DEC-0 arm M)
larql dec-bench capture gemma4-26b-a4b.vindex --ffn http://127.0.0.1:8081 \
  --prompts-file bench/dec0/prompts.txt --routing --metal \
  --out bench/dec0/residuals-gemma4-26b-a4b-q4k

# dense batch curve
larql dec-bench replay --ffn http://127.0.0.1:8081 \
  --capture bench/dec0/residuals-gemma4-26b-a4b-q4k --pulse-file dec0.jsonl

# routed-experts arm (needs the --routing pool)
larql dec-bench replay --ffn http://127.0.0.1:8081 --endpoint experts \
  --capture bench/dec0/residuals-gemma4-26b-a4b-q4k --wire f32,q8k

# C6 fidelity gate, including asymmetric pairs
larql dec-bench drift gemma4-26b-a4b.vindex --ffn http://127.0.0.1:8081 \
  --wire f16,i8,q8k,f16/i8 --metal
```

Drivers wrapping these for whole DEC stages live in `scripts/dec0-loopback.sh`
(arm M), `scripts/dec0-arm-l.sh` (arm L / Linux) and `scripts/dec0p5-x86.sh`.

### `larql k3-ledger`

Research builds only (see
[the `research` feature](#research-tooling-and-the-research-feature)).

Checkpoint-derived serving arithmetic for the DEC-8/9 ladder — see
[`docs/dec-funnel.md`](dec-funnel.md). Most subcommands are zero-compute: two
HTTP range requests against the model repo for its tensor table, then division.
Subcommands: `budget`, `touch`, `frontier`, `block`, `ceilings`, `formats`,
`transcode-scan`, `symbol-census`, `kda-graph`, `freq-mass`.

`formats` and `freq-mass` take **no checkpoint and no network** — the first is
decided by counting the source alphabet, the second reads a local capture pool.

#### `larql k3-ledger freq-mass`

**Frequency-mass coverage**: what fraction of routing *events* a resident set of
C symbols per layer actually serves. Support asks *which* symbols a session
touches; mass asks *how often* — and only the second prices a cache. Consumes a
`dec-bench capture --routing` pool.

Four estimators, all scored on the **same** held-out window so only the
residency-ranking key differs:

| Arm | Key |
|---|---|
| `λ=1` static slice | pooled prior, **leave-one-out** so a session never fits itself |
| `λ=0` causal cache | that session's own history only |
| interior `λ` | shrinkage cache — the design that exists if neither pure arm wins |
| oracle | ranks by the scored events themselves; unrealisable upper bound |
| null | eval half redrawn from the pooled marginal, session identity destroyed |

The null is load-bearing: a short fit window concentrates by counting noise
alone, so `oracle − null` is the locality signal and `oracle` alone overstates it.

| Flag | Description | Default |
|---|---|---|
| `--pool <DIR>` | Capture pool written with `dec-bench capture --routing` | — |
| `--cache-sizes <LIST>` | Resident-set sizes, symbols per stratum | 1 2 4 8 16 32 64 |
| `--lambdas <LIST>` | Shrinkage weights on the pooled prior | 0 .25 .5 .75 .9 1 |
| `--fit-fraction <F>` | Share of each session's steps used to fit the adaptive key | 0.5 |
| `--seed <N>` | Seed for the marginal-preserving null | 20260801 |
| `--support-steps <LIST>` | Step counts at which to report support growth | 1 2 4 8 16 |
| `--operating-residency <F>` | Residency fraction to grade at (K3's 55–65 GB slice is 5–7%) | 0.0625 |
| `--per-symbol` | Also emit the measured per-symbol mass vector (JSON only) | false |
| `--json` | Full record as JSON | false |

```bash
# grade a resident set against the banked DEC-0 routed pool
larql k3-ledger freq-mass --pool bench/dec0/residuals-gemma4-26b-a4b-q4k-routed

# DEC-8.4's allocator input: per-expert counts and probabilities, per layer
larql k3-ledger freq-mass --pool bench/dec0/residuals-gemma4-26b-a4b-q4k-routed \
  --per-symbol --json > mass.json
```

The instrument is **symbol-agnostic**: `SelectionTrace` calls the selected
things *symbols* and never learns whether they are MoE experts (DEC-8.4) or FFN
feature rows (DEC-8.1), so one set of conventions grades the resident-bank bet
and the compact-subexpert bet. The export names its unit rather than assuming.

Cold-tail counts (`observed_symbols`, `unobserved_symbols`, per-stratum
coverage) are emitted whether or not `--per-symbol` is set — the row vector is
opt-in because at K3's 92 × 896 it dwarfs the rest of the document. An absent
symbol means **unobserved in this capture**, never zero probability.

### `larql model`

Manage HuggingFace **model** repos (raw safetensors + tokenizer + config).
Companion to `pull`, which caches vindexes and encodes checkpoints to
VINDEX3 rather than staging their files.

```
larql model pull <model-id> [OPTIONS]
```

| Subcommand | Description |
|---|---|
| `pull <model-id>` | Download a HuggingFace model repo. Stages a raw HF model on disk for `convert safetensors-to-vindex` (or for any non-LARQL tool that wants the original weights). |

Use `larql pull` for vindex artifacts; use `larql model pull` to get the
upstream HF safetensors that an extraction would consume.

### `larql link`

Register a local vindex directory with the cache so `run` / `list` / `show`
can find it by shorthand.

```
larql link <PATH> [OPTIONS]
```

| Flag | Description | Default |
|---|---|---|
| `<PATH>` | Path to a vindex directory (must contain `index.json`) | — |
| `--as <NAME>` | Override the registered name (defaults to the directory basename with its container suffix — `.vindex` or `.vindex3` — stripped) | basename |
| `-f, --force` | Replace an existing link of the same name | false |

### `larql shannon`

Shannon-style measurement tools for scripted demos. These use the dense
transformer forward pass to score the actual next token as
`-log2 p(token | context)`. They are measurement tools, not production
compressors.

```bash
larql shannon score google/gemma-3-4b-it --corpus frankenstein.txt --bytes 50000
larql shannon slot google/gemma-3-4b-it --prefix "The capital of France is " --answer Paris
larql shannon repeat google/gemma-3-4b-it --text frankenstein.txt --needle "created"
larql shannon encode google/gemma-3-4b-it --in frankenstein_4kb.txt --out compressed.lsc
larql shannon decode google/gemma-3-4b-it --in compressed.lsc --out recovered.txt
larql shannon encode google/gemma-3-4b-it --vindex ./gemma-q4k.vindex --metal --in frankenstein_4kb.txt --out compressed.lsc
larql shannon decode google/gemma-3-4b-it --vindex ./gemma-q4k.vindex --metal --in compressed.lsc --out recovered.txt
```

| Subcommand | Description |
|---|---|
| `score` | Score a corpus and print bits/token, bits/char, bits/byte, and total bits. |
| `slot` | Score an answer span after a prefix and show top predictions before the slot. |
| `repeat` | Score each occurrence of a string in its real preceding context. |
| `layers` | Per-layer Shannon bits via the final-norm logit lens. At every layer L (embed plus each post-block residual), project through `final_norm + lm_head` and report bits/token, KL-to-final, and adjacent `bits_saved[L]` deltas. |
| `encode` | Write a real arithmetic-coded bitstream driven by model probabilities. Intended for short excerpts. |
| `decode` | Reconstruct text from `encode` output using the same model. |
| `layer-dump` | Dump every end-of-layer residual of one forward pass as raw f32 planes — the *where* half of a cross-engine comparison. |
| `layer-diff` | Compare two `layer-dump` directories (or a dump against `scripts/dump_layers_hf.py` output) layer by layer and name the first capture that drifts. |
| `decode-diff` | CPU-vs-Metal parity across the prefill→decode seam, which `layer-diff` (a prefill comparison) cannot see. |
| `block-norms` | Dump every (layer, expert)'s down-projection column norms (routed-MoE checkpoints). |
| `verify` | *(research builds only)* Three-engine cross-engine correctness check (LARQL Rust ↔ HF/PyTorch ↔ MLX) on the same corpus. Pretty delta table, exits non-zero if any pair-wise delta exceeds `--threshold`. See [Cross-engine verify](#cross-engine-verify) below. |

Without `--vindex`, `encode` / `decode` rerun the dense model for each
recovered token and are intended only for short excerpts. With `--vindex
--metal`, Q4K vindexes use the Metal KV-cache path and a full-vocabulary
LM-head query for each forced token. The vindex codec is segmented into
512-token arithmetic blocks so encode/decode stay byte-exact despite tiny GPU
float drift. The payload is real entropy-coded data; the file also includes a
small header with the first token, token count, original byte count, context
size, and payload length.

#### Cross-engine verify

Research builds only (see
[the `research` feature](#research-tooling-and-the-research-feature)).

`larql shannon verify` orchestrates the three independent bits/char scorers
(LARQL Rust in-process, plus MLX and HF/PyTorch as Python subprocesses) on
the same corpus and prints a delta table. Exits non-zero if any pair-wise
delta exceeds `--threshold`.

```bash
larql shannon verify google/gemma-3-4b-it \
    --corpus data/gutenberg/frankenstein.txt \
    --bytes 1024 \
    --context 512 --stride 256 \
    --threshold 0.5
```

Output:

```
engine     tokens   bits/token    bits/char     total bits   Δ vs ref    elapsed
--------------------------------------------------------------------------------
rust          247       4.3239       1.0712       1068.014    +0.000%       6.6s
mlx           247       4.3264       1.0718       1068.611    +0.056%       5.2s
hf            247       4.3239       1.0712       1068.011          —       6.8s

max pair-wise delta: 0.056% (mlx vs hf)
threshold:           0.500%
PASS
```

Flags:

| Flag | Default | Meaning |
|---|---|---|
| `--engines mlx,hf` | both | Comma list. `rust` always runs. |
| `--threshold 0.5` | 0.5% | PASS/FAIL boundary on max pair-wise delta. |
| `--python` | `.venv/bin/python` | Interpreter for the MLX and HF scripts. |
| `--mlx-script` | `scripts/shannon_score_mlx.py` | Path to the MLX scorer. |
| `--hf-script` | `scripts/shannon_score_hf.py` | Path to the HF scorer. |
| `--hf-device` | `cpu` | `cpu` is deterministic; `mps` is faster on Apple Silicon. |

Apparent quirks worth knowing about (also in
[`scripts/README_shannon_score.md`](../scripts/README_shannon_score.md)):

- The corpus is CRLF-normalized internally (Python `read_text` strips `\r`
  silently; LARQL Rust doesn't, and the difference would split tokenization).
- BOS handling matches LARQL's `encode_prompt(..., add_special_tokens=true)`
  semantics; don't strip BOS from the Python scripts manually.
- F32 throughout — the Python references cast bf16/fp16 weights to F32 on
  load. Mixed-precision would introduce its own noise.

When verify reports a real divergence, see
[`docs/diagnoses/shannon-cross-engine-divergence.md`](diagnoses/shannon-cross-engine-divergence.md)
for the bisection methodology and the three diagnostic env vars
(`LARQL_FORCE_GLOBAL_LAYERS`, `LARQL_ROPE_POS_DIVISOR_GLOBAL`,
`LARQL_LLAMA3_ROPE_SCALING`, `LARQL_NORM_EPS_OVERRIDE`) used to localise
the bugs in LARQL's forward path.

For a multi-architecture sweep covering F32 reference and the Q4K Metal
path in one shot:

```bash
.venv/bin/python scripts/diagnose_models.py
```

That runs `shannon verify` against every architecture LARQL supports
(SmolLM2, Llama, Mistral, Gemma 3) and additionally runs `shannon encode
--vindex --metal` for models with a local Q4K vindex to verify the GPU
path stays within typical Q4K_M quantization gap (~30–40%).

### `larql pull`

Cache or refresh a Hugging Face repo.

```
larql pull <MODEL>
```

Accepts `hf://owner/name[@rev]`, `owner/name`, or the shorthand of an
encoded checkpoint. A published vindex is downloaded into the HF hub cache
(`~/.cache/huggingface/hub/`), including every file its `index.json`
declares. A raw checkpoint is encoded to VINDEX3 into the encoded cache, as
`larql run hf://…` does on first use. A checkpoint already encoded is
refreshed: its revision is re-resolved against the hub and re-encoded only
if it moved (see [First run of a Hugging Face
checkpoint](#first-run-of-a-hugging-face-checkpoint)). Prints the resolved
cache directory and basic metadata.

### `larql list`

Show every cached vindex, one row per entry.

```
larql list
```

Columns: `SOURCE`, `MODEL`, `GEN` (`v2` / `v3`), `SIZE (MB)`, `LAYERS`,
`HIDDEN`, `STATUS`. Scans the LARQL local registry (`larql link`), the
HF hub cache (`{models,datasets}--<owner>--<name>/snapshots/<sha>/index.json`;
sizes follow the snapshot's symlinks to its blobs) and the encoded cache
(`hf://` checkpoints LARQL encoded to VINDEX3 on first use; source
`encoded`, see [First run of a Hugging Face checkpoint](#first-run-of-a-hugging-face-checkpoint)).
Identity is read the same way for both generations, and each entry is
checked against this build's opener without hashing payloads: one it cannot
open (for example a VINDEX3 container whose system graph predates this
build's schema) is listed as `unusable`, with the reason in a note under
the table. A VINDEX2 entry is also checked for the files its extract level
requires — those every vindex claiming that level carries, whichever slice
produced it: `norms.bin` from `attention` up, plus `embeddings.bin` from
`inference` up, `browse` requiring none — counted only where `index.json`
declares them by checksum, and for a `gate_vectors.bin` shorter than its
declared layers. A download that stopped after the metadata is `unusable` —
`incomplete download: N of M file(s) required at extract level … missing
(first: …) — re-run larql pull <repo>`. Published slices, whose checksums
still list their source's files, are judged by their level and list
`ready`.

### `larql doctor`

A first-run self-check. Run it after installing, and first when something
does not work.

```
larql doctor [--offline] [--json]
```

Prints a checklist — `✓` fine, `!` worth fixing, `✗` stops the quick start,
`-` not checked — with a one-line fix under every line that is not fine:

| Group | Checks |
|---|---|
| LARQL | Version, build target, Metal + CPU or portable CPU build, research tools |
| Platform | OS and architecture; the CPU features the kernels dispatch on (NEON/dotprod on arm64, AVX2 on x86_64) and the kernel classes selected; physical memory against the quick start's 4 GB; on macOS, whether the Metal backend finds a device (the same registry `--backend metal` uses) |
| Server | `larql-server`, found as `larql serve` finds it (beside `larql`, then on `PATH`), and whether its `--version` matches |
| Caches | The HF hub cache (`HF_HOME`) and the encoded-model cache (`LARQL_HOME`) — location, size, whether writable — and free disk under the encoded cache against the quick start's 3 GB |
| Hugging Face | Whether a token is configured (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN` or the `hf auth login` token file — the source is shown, never the token; gated models such as Llama and Gemma need one), and whether the hub (`HF_ENDPOINT` honoured) serves the quick start model |
| Updates | Whether a newer LARQL release exists on GitHub |

It exits `1` only on a `✗`: too little memory or disk, no `larql-server`,
an unwritable encoded cache, or an unreachable hub. Warnings exit `0`.

| Flag | Effect |
|---|---|
| `--offline` | Skip the two network checks (hub reachability, newest release) |
| `--json` | Print the checklist as JSON: `larql_version`, `ready`, `problems`, `warnings` and `checks` (each with `group`, `name`, `status` `ok`/`warn`/`fail`/`skip`, `summary` and, when not fine, `hint`) |

### `larql show`

Vindex metadata plus file inventory.

```
larql show <MODEL>
```

Prints layer count, hidden size, dtype, quant format, and each file in
the vindex with size. Resolves the same way as `run`.

For a quantised vindex it also prints a **precision map**, derived from the
build's own manifests — which projection got which block format, and the
effective bits/weight that follows. This is the difference between what a
build is *called* and what it *is*: the Ollama-compatible Q4_K_M mix is
neither 4 bits nor uniform.

```
Precision (from this vindex's own manifests):
  projection  format          weights           bytes  bits/weight
  -----------------------------------------------------------------
  q_proj      Q4_K        178,257,920     100,270,080       4.5000
  k_proj      Q4_K         89,128,960      50,135,040       4.5000
  v_proj      Q6_K         89,128,960      73,113,600       6.5625
  o_proj      Q4_K        178,257,920     100,270,080       4.5000
  gate_proj   Q4_K        891,289,600     501,350,400       4.5000
  up_proj     Q4_K        891,289,600     501,350,400       4.5000
  down_proj   Q6_K        891,289,600     731,136,000       6.5625
  -----------------------------------------------------------------
  TOTAL       mixed     3,208,642,560   2,057,625,600       5.1302

  same weights at f16      5.98 GB
  quantised                1.92 GB   (3.12x)
```

Rows come from the manifests in layer order and the geometry comes from the
`quant::registry` dispatch table, so a newly registered format reports here
with no change to `show`. Float vindexes print no map.

### `larql rm`

Remove a cached vindex. Cache-only — never downloads.

```
larql rm <MODEL> [-y]
```

Accepts `owner/name` or cache shorthand. Prompts for confirmation unless
`-y` is passed.

### `larql serve`

Serve a vindex over HTTP. Loads a vindex into memory and exposes REST endpoints for knowledge queries, feature walks, edge selection, and patch management.

```
larql serve <VINDEX_PATH> [OPTIONS]
larql serve --dir <DIR> [OPTIONS]
```

`larql serve` execs the `larql-server` binary and forwards every argument
to it unchanged, so every `larql-server` flag works here and the server's
defaults apply. The one argument it reads is the model: when the first
argument is not a flag, it is resolved first (cache shorthand, `hf://`,
registry name). Put the model first — a model given after a flag is passed
to the server unresolved. The server owns the flag list, and
`larql serve --help` prints it; the tables below are a guide.

The server is looked for beside `larql` (`larql-server.exe` on Windows), then
on `PATH`. On Unix it replaces the `larql` process, keeping its PID, so a
signal sent to `larql serve` reaches the server and cannot orphan it. Windows
has no `exec`: the server runs as a child that `larql` waits on; Ctrl-C stops
both, but terminating `larql` alone leaves the server running.

| Flag | Description | Default |
|---|---|---|
| `<VINDEX_PATH>` | Path to .vindex directory or `hf://` URL | — |
| `--dir <DIR>` | Serve all .vindex directories in folder | — |
| `--port <PORT>` | Listen port | 8080 |
| `--host <HOST>` | Bind address. A non-loopback address needs `--api-key` or `--insecure-public` | 127.0.0.1 |
| `--no-infer` | Disable inference endpoint (browse-only, saves memory) | false |
| `--ffn-only` | Run as an FFN-service endpoint for `larql run --ffn URL` clients. Implies `--no-infer`; advertises `mode: ffn-service` in `/v1/stats`. | false |
| `--cors` | Enable CORS headers for browser access | false |
| `--api-key <KEY>` | Require Bearer token auth (health exempt) | — |
| `--rate-limit <SPEC>` | Per-IP rate limit (e.g., "100/min", "10/sec") | — |
| `--trust-forwarded-for` | Use the first `X-Forwarded-For` IP for rate limiting. Enable only behind a proxy that removes the header a client sends. | false |
| `--client-ip-header <HEADER>` | Rate limit by the address in a header the proxy sets itself, e.g. `Fly-Client-IP`. Conflicts with `--trust-forwarded-for`. | — |
| `--max-concurrent <N>` | Max concurrent requests | 100 |
| `--cache-ttl <SECS>` | Cache TTL for DESCRIBE results (0 = disabled) | 0 |
| `--layers <START-END>` | Only load and serve layers in this range (e.g. `0-14`). Pages outside the range are never faulted in; RSS scales with shard size. | — |
| `--experts <START-END>` | Only serve expert IDs in this range (e.g. `0-63`). MoE shard filter. Mutually exclusive with `--units`. | — |
| `--units <PATH>` | Fine-grained per-(layer,expert) ownership manifest (JSON). Mutually exclusive with `--experts`. | — |
| `--moe-shards <SPEC>` | Server-side MoE expert dispatch: `"0-63=URL1,64-127=URL2"`. When set, the `walk-ffn` handler fans out MoE expert calls to remote shard servers. Combine with `--layers` for 2D layer × expert sharding. | — |
| `--moe-units-manifest <PATH>` | Fine-grained per-(layer,expert) server-side shard map. Mutually exclusive with `--moe-shards`. | — |
| `--join <ADDRS>` | Join one or more router grids (comma-separated gRPC addresses, e.g. `grpc://router:50052`). Self-assembling grid. Requires `--public-url`. | — |
| `--public-url <URL>` | Public HTTP URL for this server (used with `--join`). | — |
| `--grid-key <SECRET>` | Shared secret for grid auth (also `LARQL_GRID_KEY` env var). | — |
| `--max-gate-cache-layers <N>` | LRU cap on decoded f16 gate layers (0 = unlimited). | 0 |
| `--release-mmap-after-request` | `madvise(DONTNEED)` on all mmaps post-request. Linux: strict. Darwin: advisory. | false |
| `--embed-only` | Load only embeddings + lm_head (embed-server mode, ADR-0008). | false |
| `--grpc-port <PORT>` | Enable gRPC server on this port | — |
| `--uds-path <PATH>` | Bind a Unix domain socket alongside TCP for same-host MoE shard clients. | — |
| `--warmup-hnsw` | Eager-build HNSW index for every owned layer at startup. Requires `--hnsw`. | false |
| `--warmup-walk-ffn` | Pre-load inference weights and prefetch all owned layer mmap pages at boot. | false |
| `--tls-cert <PATH>` | TLS certificate for HTTPS | — |
| `--tls-key <PATH>` | TLS private key for HTTPS | — |
| `--log-level <LEVEL>` | Logging level | info |

More flags:

| Flag | Description | Default |
|---|---|---|
| `--lazy-weights` | Defer model-weight loading until the first inference request instead of loading at startup. Also skips the startup memory pre-flight check | false |
| `--no-memcheck` | Skip the startup cgroup memory pre-flight check (`memory.max` vs the vindex's estimated resident size + headroom) | false |
| `--memcheck-headroom-mib <MIB>` | Headroom (MiB) to reserve below `memory.max` for the OS, allocator overhead, and the request-handling working set. Ignored when `--no-memcheck` is set | 512 |
| `--infer-timeout-secs <N>` | Per-request hard timeout for `/v1/infer` and other inference endpoints. On expiry the handler responds 504; 0 disables | 60 |
| `--no-docs` | Disable the built-in Swagger UI and `/v1/openapi.json` endpoint | false |
| `--hnsw` | Use HNSW for gate KNN instead of brute-force matmul. Indexes are built lazily per layer; approximate (recall 80–95% depending on `--hnsw-ef-search`). Wins for high-feature MoE; break-even or net loss for dense ≤ 10K-feature models | false |
| `--hnsw-ef-search <N>` | HNSW beam width. Higher = better recall, slower search. 50 is the floor; 400 is the practical ceiling | 200 |
| `--max-q4k-cache-layers <N>` | Cap the number of layers held in the Q4_K/Q6_K FFN dequant cache (0 = unlimited). Only fires on the CPU per-position fallback in walk-ffn | 0 |
| `--shard-query-tau <TAU>` | Cosine threshold for the gRPC `ShardService.Query` KNN cache. When set, the gRPC server registers a `ShardService` backed by an in-memory cache | — |
| `--http3-port <PORT>` | Enable an HTTP/3 listener on this port for the h3 shard transport (ADR-0019). Requires building with `--features http3`; coexists with the HTTP/1.1 listener on `--port` | — |
| `--available-ram <SIZE>` | Mode B: advertise available RAM to the router (no vindex preloaded); the router assigns a shard. Requires `--join` and `--vindex-store` | — |
| `--vindex-store <PATH>` | Mode B: directory where router-assigned shards are downloaded | — |
| `--allow-unverified-shards` | Mode B: accept an assignment that carries no content hash (`AssignMsg.shard_sha256`) and load the shard unverified. Without it such an assignment is refused; a hash that is present but wrong is refused either way | off |
| `--quic-cert-fingerprint <HEX>` | SHA-256 fingerprint of the router's QUIC server cert. Required only when `--join` uses the `quic://` scheme; without it the QUIC client skips certificate verification (LAN / dev only) | — |

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| GET | `/v1/describe?entity=France` | Knowledge edges (with probe relation labels) |
| GET | `/v1/walk?prompt=...&top=5` | Feature scan for a prompt |
| POST | `/v1/select` | SQL-style edge query |
| POST | `/v1/infer` | Full forward pass (walk/dense/compare) |
| GET | `/v1/relations` | List known relation types |
| GET | `/v1/stats` | Model and index statistics |
| POST | `/v1/patches/apply` | Apply a patch in-memory |
| GET | `/v1/patches` | List active patches |
| DELETE | `/v1/patches/{name}` | Remove a patch |
| POST | `/v1/walk-ffn` | Decoupled inference. Two modes — see below. |
| POST | `/v1/walk-ffn-q8k` | walk-ffn with Q8_K-quantised wire payloads |
| POST | `/v1/explain-infer` | Predictions with per-layer feature traces |
| POST | `/v1/insert` | Constellation insert |
| GET | `/v1/expert/topology` | Expert ownership range for this shard |
| POST | `/v1/expert/{layer}/{expert_id}` | Single expert forward |
| POST | `/v1/expert/batch` | Legacy multi-expert batch (one residual per item) |
| POST | `/v1/experts/layer-batch` | Current MoE wire: one residual + K (expert_id, weight) pairs → router-weighted sum (binary) |
| POST | `/v1/experts/layer-batch-f16` | layer-batch with f16 wire payloads |
| POST | `/v1/experts/multi-layer-batch` | N packed layer tasks in one call, run in parallel |
| POST | `/v1/experts/multi-layer-batch-q8k` | multi-layer-batch with Q8_K wire payloads |
| POST | `/v1/warmup` | Pre-load inference weights / prefetch mmap pages without a restart |
| POST | `/v1/embed` | Token-id → embedding lookup (JSON or binary) |
| GET | `/v1/embed/{token_id}` | Single-token embedding |
| POST | `/v1/logits` | Residual → top-K tokens from lm_head |
| GET | `/v1/token/encode` | Tokenize text |
| GET | `/v1/token/decode` | Decode token ids to text |
| GET | `/v1/shard/{model_id}/{range}` | Mode B shard handoff: donor streams its on-disk vindex as a tar |
| WS | `/v1/stream` | WebSocket streaming (layer-by-layer DESCRIBE) |
| GET | `/v1/health` | Health check (auth exempt) |
| GET | `/v1/runtime` | Server + model + backend + memory + performance snapshot |
| POST | `/v1/runtime/model` | Load a model into an idle single-model server (single-model topology only; no atomic A→B replacement — `DELETE` first) |
| DELETE | `/v1/runtime/model` | Unload the bound model (drains in-flight generations, fails closed on timeout; single-model topology only) |
| GET | `/v1/models` | List loaded models (OpenAI-compatible shape) |
| POST | `/v1/completions` | OpenAI-compatible text completions (SSE streaming with `stream: true`) |
| POST | `/v1/chat/completions` | OpenAI-compatible chat completions (SSE streaming with `stream: true`) |
| POST | `/v1/embeddings` | OpenAI-compatible embeddings (mean-pooled lookup; not contrastively trained) |
| GET | `/v1/openapi.json` | OpenAPI spec (with `/swagger-ui`; disabled by `--no-docs`) |
| POST | `/v1/responses` | (landing — OpenAI Responses API workstream) |
| GET | `/v1/responses/{response_id}` | (landing — OpenAI Responses API workstream) |
| DELETE | `/v1/responses/{response_id}` | (landing — OpenAI Responses API workstream) |
| GET | `/v1/models/{model}` | (landing — OpenAI Responses API workstream) |

**`POST /v1/walk-ffn`** has two modes:

- **Features-only (default).** Client POSTs a `[hidden]` residual; server
  runs gate KNN only and returns feature indices + scores. Client still
  needs `up_features.bin` + `down_features.bin` locally to compute the
  FFN output.
- **Full-output (`"full_output": true`).** Client POSTs a
  `[seq_len × hidden]` row-major residual plus `"seq_len": N`; server
  runs the architecture-correct `WalkFfn` path (gate KNN → activation →
  up gather → down projection) and returns the hidden-size FFN output
  for each requested layer. This is what the `larql run --ffn URL`
  client uses — the server holds all FFN weights, the client holds only
  attention.

Example (full-output):
```bash
curl -X POST http://server:8080/v1/walk-ffn \
  -H 'Content-Type: application/json' \
  -d '{
        "layers": [0, 1, 2],
        "residual": [/* seq_len * hidden floats */],
        "seq_len": 4,
        "full_output": true
      }'
```

Response shape: `{ "results": [{ "layer": N, "output": [...], "seq_len": 4 }, ...] }`.

The gRPC `WalkFfn` RPC mirrors the HTTP endpoint — see `vindex.proto`.

**Multi-model:** When using `--dir`, each model gets its own namespace: `/v1/{model_id}/describe`, etc.

**Examples:**

```bash
# Development — single model
larql serve output/gemma3-4b-v2.vindex --port 8080

# Multi-model server
larql serve --dir ./vindexes/ --port 8080

# From HuggingFace
larql serve "hf://chrishayuk/gemma-3-4b-it-vindex" --port 8080

# Browse-only with CORS for web clients
larql serve output/gemma3-4b-v2.vindex --no-infer --cors --port 8080

# With auth + HTTPS
larql serve output/gemma3-4b.vindex --api-key "sk-abc123" --tls-cert cert.pem --tls-key key.pem

# With rate limiting + DESCRIBE cache
larql serve output/gemma3-4b.vindex --rate-limit "100/min" --cache-ttl 300

# With rate limiting behind a trusted reverse proxy
larql serve output/gemma3-4b.vindex --rate-limit "100/min" --trust-forwarded-for

# Query from the REPL
larql repl
> USE REMOTE "http://localhost:8080";
> DESCRIBE "France";
> INFER "The capital of France is" TOP 5;
> APPLY PATCH "local-facts.vlp";    -- applied to this session on the server
```

**Sessions:** Clients can send `X-Session-Id` header to isolate patches per session. Without the header, patches apply globally.
The REPL's `USE REMOTE` mints one session id and sends it on every request, so its INSERT, DELETE,
UPDATE and APPLY/SHOW/REMOVE PATCH only ever change its own session, and its reads carry the same id.

See `crates/larql-server/README.md` for full API documentation.

### `larql repl`

Launch the LQL interactive REPL. Tab completion, history, multi-line input.
`USE` takes a path or a cached model name, as `larql lql` does.

```bash
larql repl
```

```sql
larql> USE "gemma3-4b.vindex";
larql> DESCRIBE "France";
larql> WALK "The capital of France is" TOP 5;
larql> INSERT INTO EDGES (entity, relation, target) VALUES ("John", "lives-in", "London");
larql> BEGIN PATCH "edits.vlp";    -- names the patch; the INSERT above is kept
larql> SAVE PATCH;
```

Direct model access (no extraction needed):
```sql
larql> USE MODEL "google/gemma-3-4b-it";
larql> INFER "The capital of France is" TOP 5;
-- WALK/DESCRIBE/SELECT require EXTRACT into a vindex first
```

Remote mode:
```sql
larql> USE REMOTE "http://localhost:8080";
larql> DESCRIBE "France";
```

### `larql lql`

Execute a single LQL statement from the command line. `USE` takes a path or
a cached model name, as `larql vindex3` does
([rule](#inspection-and-research-verbs-never-download)).

```bash
larql lql 'USE "gemma3-4b.vindex"; DESCRIBE "France";'
larql lql 'USE "gemma3-4b.vindex"; WALK "Einstein" TOP 10;'
```

| Flag | Description | Default |
|---|---|---|
| `--representation-source <stored\|auto\|transient>` | Where a VINDEX3 container bound by `USE` may take its execution representation from. `stored` executes the stored weights; `auto` lets the CPU loader quantise large matrices at load, which is faster and is not the stored arithmetic. `LARQL_LQL_REPRESENTATION_SOURCE` sets it when the flag does not, for `larql repl` too. An unrecognised word is an error | `stored` |
| `--resident-memory <BYTES>` | Keep a VINDEX3 container's prepared weights in memory between statements, in at most this many bytes. Results do not change. A model that does not fit is refused, never run in a cheaper form. `LARQL_LQL_RESIDENT_MEMORY` sets it when the flag does not, for `larql repl` too | off |

`USE` prints the source it bound under. Sessions bound under `auto` before this default changed; see the LQL
spec, section 3.2.

## Research commands (dev)

Research builds only (see
[the `research` feature](#research-tooling-and-the-research-feature)).

These commands live under `larql dev <subcmd>`. They predate the REPL
and vindex format and remain available for low-level extraction,
debugging, and interpretability research.

The pre-redesign top-level invocations — `larql walk …`,
`larql weight-extract …`, `larql qk-templates …`, etc. — are still
accepted and rewritten to `larql dev <name>` transparently so existing
scripts keep working. Running any of them with `--help` prints the new
`Usage: larql dev <subcmd> …` form to signal the canonical home.

### `larql dev weight-extract`

Extract edges from FFN weight matrices. Zero forward passes. Pure matrix multiplication.

```
larql dev weight-extract <MODEL> --output <OUTPUT> [OPTIONS]
```

| Argument/Flag | Description |
|---|---|
| `<MODEL>` | Model path or HuggingFace model ID (e.g. `google/gemma-3-4b-it`) |
| `-o, --output <OUTPUT>` | Output file (`.larql.json` or `.larql.bin`) |
| `-l, --layer <LAYER>` | Single layer to walk. Default: all layers |
| `--top-k <TOP_K>` | Top-k tokens per feature [default: 5] |
| `--min-score <MIN_SCORE>` | Minimum raw activation score for top-k selection [default: 0.02] |
| `--min-confidence <MIN_CONFIDENCE>` | Minimum normalized confidence [0-1] to keep an edge [default: 0.0] |
| `--stats <STATS>` | Write layer statistics to a separate JSON file |

**Model resolution:** Accepts a local directory path or a HuggingFace model ID. Model IDs are resolved from the HuggingFace cache at `~/.cache/huggingface/hub/` (or `$HF_HOME/hub/`).

**Resume:** If the output file already exists, completed layers are detected from edge metadata and skipped. Saves after each layer. Safe to interrupt and re-run.

**Confidence scoring:** Each edge gets a normalized confidence `c` in [0, 1], computed as `(c_in × c_out) / max(c_in × c_out)` per layer. Raw scores `c_in` (input selectivity) and `c_out` (output strength) are stored in metadata.

**Examples:**

```bash
# Full extraction
larql dev weight-extract google/gemma-3-4b-it -o knowledge.larql.json

# Single layer test
larql dev weight-extract google/gemma-3-4b-it --layer 26 -o L26.larql.json

# Filtered extraction with stats
larql dev weight-extract google/gemma-3-4b-it \
    -o knowledge.larql.json \
    --min-confidence 0.1 \
    --stats stats.json

# MessagePack output (smaller, faster)
larql dev weight-extract google/gemma-3-4b-it -o knowledge.larql.bin
```

### `larql dev attention-extract`

Extract routing edges from attention OV circuits. Zero forward passes.

```
larql dev attention-extract <MODEL> --output <OUTPUT> [OPTIONS]
```

| Argument/Flag | Description |
|---|---|
| `<MODEL>` | Model path or HuggingFace model ID |
| `-o, --output <OUTPUT>` | Output file (`.larql.json` or `.larql.bin`) |
| `-l, --layer <LAYER>` | Single layer to walk. Default: all layers |
| `--top-k <TOP_K>` | Top-k tokens per head [default: 3] |
| `--min-score <MIN_SCORE>` | Minimum score [default: 0.0] |

**How it works:** For each attention head, computes the OV circuit (`O_h @ V_h`), projects all vocab tokens through it, finds the most amplified inputs, and decodes what output tokens each produces.

**Resume:** Same as `weight-extract` — detects completed layers and skips them.

**Examples:**

```bash
larql dev attention-extract google/gemma-3-4b-it -o attention.larql.json
larql dev attention-extract google/gemma-3-4b-it --layer 12 -o attention-L12.larql.json
```

### `larql dev predict`

Run a full transformer forward pass from extracted safetensors weights and return top-k next-token predictions. Pure Rust inference — no MLX, no PyTorch.

```
larql dev predict <MODEL> --prompt <PROMPT> [OPTIONS]
```

| Argument/Flag | Description |
|---|---|
| `<MODEL>` | Model path or HuggingFace model ID |
| `-p, --prompt <PROMPT>` | Prompt text to predict the next token for |
| `-k, --top-k <TOP_K>` | Number of top predictions to show [default: 10] |

**How it works:** Loads all safetensors weights, tokenizes the prompt (with BOS token), runs the full forward pass through all layers (embedding, attention with RoPE, GQA, QK norm, FFN with SiLU gating, all layer norms), projects the final residual against the embedding matrix, and returns softmax probabilities.

**Architecture awareness:** Uses the `ModelArchitecture` trait to handle model-specific behavior. Gemma 3 gets +1 norm offset, sqrt(hidden) embedding scale, QK normalization, and 4 norms per layer. Llama/generic gets standard behavior.

**Examples:**

```bash
# Basic prediction
larql dev predict google/gemma-3-4b-it --prompt "The capital of France is" -k 5
# 1. Paris (99.67%)

# Factual queries
larql dev predict google/gemma-3-4b-it --prompt "The largest planet is" -k 3
# 1. Jupiter (99.86%)

# Works with any HuggingFace model in cache
larql dev predict google/gemma-3-4b-it -p "Water freezes at" -k 10
```

For day-to-day inference against a `.vindex`, use
[`larql run`](#larql-run) — same forward pass, slimmer flag surface,
ollama-style ergonomics.

### `larql dev index-gates`

Build a precomputed gate index for graph-based FFN. Offline step — run once per model. Eliminates the gate matmul at inference time.

```
larql dev index-gates <MODEL> --output <OUTPUT> [OPTIONS]
```

| Flag | Description |
|---|---|
| `<MODEL>` | Model path or HuggingFace model ID |
| `-o, --output <OUTPUT>` | Output index file (`.gate-index.jsonl`) |
| `--features-per-token <N>` | Features to index per token per layer [default: 100] |
| `--top-tokens <N>` | Top tokens to match at runtime [default: 10] |
| `--layers <LAYERS>` | Layers to index (e.g. `0-33` or `26,27,28`). Default: all |

**Examples:**

```bash
larql dev index-gates google/gemma-3-4b-it -o gates.gate-index.jsonl
larql dev index-gates google/gemma-3-4b-it -o gates.gate-index.jsonl --layers 24-33
```

### `larql dev walk`

Walk the model as a local vector index — gate KNN followed by down token lookup. No forward pass needed when using a `.vindex`. This is the research-grade inference path with the full flag surface; for everyday use prefer [`larql run`](#larql-run).

```
larql dev walk --prompt <PROMPT> [OPTIONS]
```

| Flag | Description |
|---|---|
| `-p, --prompt <PROMPT>` | Prompt text to walk through the model |
| `--index <PATH>` | Path to a `.vindex` directory (self-contained, no model needed) |
| `-m, --model <MODEL>` | Model path or HuggingFace model ID |
| `--gate-vectors <PATH>` | Path to extracted ffn_gate vectors (alternative to `--index`) |
| `--down-vectors <PATH>` | Path to extracted ffn_down vectors (alternative to `--index`) |
| `-k, --top-k <N>` | Top-K features per layer for gate KNN [default: 10] |
| `-l, --layers <LAYERS>` | Layers to walk. Comma-separated or range. Default: all |
| `--predict-top-k <N>` | Number of top predictions to show [default: 10] |
| `--predict` | Run full forward pass with walk FFN and show predictions (requires `--model`) |
| `--compare` | Compare walk FFN predictions against dense ground truth (requires `--model`). Incompatible with `--ffn-remote`. |
| `--down-top-k <N>` | Number of down tokens to show per feature [default: 5] |
| `-v, --verbose` | Show verbose loading and timing info |
| `--ffn-remote <URL>` | Route FFN to a remote `larql-server` via `POST /v1/walk-ffn` (`full_output: true`). Attention still runs locally; all layers are sent in a single binary batch round trip (`application/x-larql-ffn`, little-endian f32). Falls back to JSON if the server does not support binary. Same wire protocol that [`larql run --ffn`](#larql-run) uses. |
| `--ffn-remote-timeout-secs <N>` | Per-request HTTP timeout for `--ffn-remote` [default: 60] |

**Examples:**

```bash
# Walk with a pre-built .vindex
larql dev walk --prompt "The capital of France is" --index model.vindex

# Walk with loose vector files
larql dev walk --prompt "The capital of France is" \
    --gate-vectors vectors/ffn_gate.vectors.jsonl \
    --down-vectors vectors/ffn_down.vectors.jsonl

# Walk + compare against ground truth
larql dev walk --prompt "The capital of France is" --index model.vindex --model google/gemma-3-4b-it --compare

# Walk + FFN on a remote server (Act 2 of the demo)
larql dev walk --prompt "The capital of France is" --index client.vindex \
    --model google/gemma-3-4b-it --predict \
    --ffn-remote http://server:8080
```

### `larql dev attention-capture`

Capture and compare attention patterns across multiple prompts. Shows which heads attend similarly or differently.

```
larql dev attention-capture <MODEL> --prompts <PROMPTS> [OPTIONS]
```

| Flag | Description |
|---|---|
| `<MODEL>` | Model path or HuggingFace model ID |
| `-p, --prompts <PROMPTS>` | Prompts to compare (comma-separated) |
| `-l, --layers <LAYERS>` | Layers to capture. Comma-separated or range. Default: all |
| `--threshold <F>` | Attention threshold — only show heads with max attention above this [default: 0.1] |
| `-v, --verbose` | Show verbose per-head details |

**Examples:**

```bash
larql dev attention-capture google/gemma-3-4b-it \
    --prompts "The capital of France is,The capital of Germany is,The capital of Japan is"

larql dev attention-capture google/gemma-3-4b-it \
    --prompts "The capital of France is,The language of France is" \
    --layers 20-33 --threshold 0.2
```

### `larql dev qk-templates`

Extract attention template circuits from QK weight decomposition. Identifies which heads are "fixed" (same pattern regardless of entity) vs "variable".

```
larql dev qk-templates <MODEL> [OPTIONS]
```

| Flag | Description |
|---|---|
| `<MODEL>` | Model path or HuggingFace model ID |
| `-t, --templates <TEMPLATES>` | Template prompts (format: `relation:prompt`, comma-separated). Uses built-in templates if omitted |
| `-l, --layers <LAYERS>` | Layers to analyze. Default: all |
| `--threshold <F>` | Correlation threshold below which a head is "variable" [default: 0.95] |
| `--top-components <N>` | Number of top SVD components to show per head [default: 5] |

**Examples:**

```bash
larql dev qk-templates google/gemma-3-4b-it
larql dev qk-templates google/gemma-3-4b-it --layers 20-33 --threshold 0.90
```

### `larql dev ov-gate`

Map attention OV circuits to FFN gate features. Shows what each attention head activates in the next layer's FFN.

```
larql dev ov-gate <MODEL> [OPTIONS]
```

| Flag | Description |
|---|---|
| `<MODEL>` | Model path or HuggingFace model ID |
| `-l, --layers <LAYERS>` | Layers to analyze. Default: all |
| `-k, --top-k <N>` | Top-K gate features to show per head [default: 10] |
| `--heads <HEADS>` | Only show specific heads (for focused analysis) |
| `-v, --verbose` | Show verbose per-feature details |

**Examples:**

```bash
larql dev ov-gate google/gemma-3-4b-it --layers 25,26,27
larql dev ov-gate google/gemma-3-4b-it --layers 26 --heads 0,1,2 -k 20 -v
```

### `larql dev vector-extract`

Extract full weight vectors to intermediate NDJSON files.

```
larql dev vector-extract <MODEL> --output <OUTPUT> [OPTIONS]
```

| Flag | Description |
|---|---|
| `<MODEL>` | Model path or HuggingFace model ID |
| `-o, --output <OUTPUT>` | Output directory for `.vectors.jsonl` files |
| `--components <COMPONENTS>` | Components to extract (comma-separated): `ffn_down`, `ffn_gate`, `ffn_up`, `attn_ov`, `attn_qk`, `embeddings` |
| `--layers <LAYERS>` | Layers to extract (comma-separated). Default: all |
| `--top-k <TOP_K>` | Top-k tokens for metadata per vector [default: 10] |
| `--resume` | Resume from existing output files |

**Examples:**

```bash
# Extract all components
larql dev vector-extract google/gemma-3-4b-it -o vectors/

# Extract only FFN down projections from layers 25-33
larql dev vector-extract google/gemma-3-4b-it -o vectors/ \
    --components ffn_down --layers 25,26,27,28,29,30,31,32,33
```

### `larql dev residuals capture`

Capture residual stream vectors for entities via forward passes. The residuals are the hidden state at a specific layer — the signal that the next layer's features actually see during inference.

```
larql dev residuals capture <MODEL> --entities <ENTITIES> --output <OUTPUT> [OPTIONS]
```

| Flag | Description |
|---|---|
| `<MODEL>` | Model path or HuggingFace model ID |
| `-e, --entities <ENTITIES>` | Comma-separated entities, or path to a text file (one per line) |
| `-l, --layer <LAYER>` | Layer(s) to capture at. Can specify multiple times. [default: 25] |
| `--all-layers` | Capture at every layer |
| `-o, --output <OUTPUT>` | Output directory for NDJSON files |
| `--template <TEMPLATE>` | Prompt template. `{entity}` is replaced. Default: bare entity name |
| `--activations` | Also capture sparse FFN activations (top-K features per layer) |
| `--activation-top-k <N>` | Number of top features to record per layer [default: 50] |

**How it works:** Tokenizes each entity, runs a full forward pass through the transformer up to the target layer(s), and saves the last-token hidden state as a vector in NDJSON format.

**Use case:** Capture real residual vectors for a small set of entities (50–100). These can be used as query vectors for vindex gate KNN lookups to discover factual edges without additional forward passes.

**Examples:**

```bash
# L25 residuals for seed entities
larql dev residuals capture google/gemma-3-4b-it \
    --entities "France,Germany,Japan,Mozart,Einstein" \
    --layer 25 -o residuals-L25.vectors.ndjson

# Multiple layers
larql dev residuals capture google/gemma-3-4b-it \
    --entities entities.txt \
    --layer 25 --layer 26 --layer 29 \
    -o residuals.vectors.ndjson

# Full trajectory (all layers)
larql dev residuals capture google/gemma-3-4b-it \
    --entities "France" --all-layers \
    -o residuals-full.vectors.ndjson

# With prompt template
larql dev residuals capture google/gemma-3-4b-it \
    --entities "France,Germany" \
    --layer 25 \
    --template "The capital of {entity} is" \
    -o residuals-capital.vectors.ndjson
```

**Output format:** Same NDJSON as `vector-extract`:

```json
{"_header": true, "component": "residuals", "model": "google/gemma-3-4b-it", "dimension": 2560}
{"id": "France_L25", "layer": 25, "feature": 0, "vector": [...], "top_token": "Paris", "c_score": 12.4, ...}
```

### `larql dev bfs`

BFS extraction from a running model endpoint.

```
larql dev bfs --seeds <SEEDS> --templates <TEMPLATES> --output <OUTPUT> [OPTIONS]
```

| Flag | Description |
|---|---|
| `-s, --seeds <SEEDS>` | Comma-separated seed entities |
| `-t, --templates <TEMPLATES>` | Path to templates JSON file |
| `-o, --output <OUTPUT>` | Output file (`.larql.json` or `.larql.bin`) |
| `-e, --endpoint <ENDPOINT>` | Model endpoint URL [default: `http://localhost:11434/v1`] |
| `-m, --model <MODEL>` | Model name for the endpoint |
| `--mock` | Use mock provider instead of HTTP |
| `--mock-knowledge <PATH>` | Path to mock knowledge JSON (with `--mock`) |
| `--max-depth <N>` | Maximum BFS depth [default: 3] |
| `--max-entities <N>` | Maximum entities to probe [default: 1000] |
| `--min-confidence <F>` | Minimum edge confidence [default: 0.3] |
| `--resume <PATH>` | Resume from a checkpoint file |

**Requires:** Templates JSON file defining prompt templates for each relation. See [format.md](format.md) for template format.

**Examples:**

```bash
# Against Ollama
larql dev bfs \
    --seeds "France,Germany,Japan" \
    --templates templates.json \
    --endpoint http://localhost:11434/v1 \
    --model gemma3:4b-it \
    -o knowledge.larql.json

# With mock provider
larql dev bfs \
    --seeds "France,Germany" \
    --templates templates.json \
    --mock --mock-knowledge mock.json \
    -o knowledge.larql.json
```

### Other `larql dev` subcommands

The following research subcommands exist and respond to `--help` but are
not documented in detail above. They are stable enough to use but are
mostly driven by the comments in their args structs and the experiment
write-ups in `chris-experiments/larql_probes` (see
[crates/larql-demos/README.md](../crates/larql-demos/README.md)).

| Subcommand | One-line summary |
|---|---|
| `qk-rank` | SVD rank analysis of attention QK products. |
| `qk-modes` | Extract interpretable modes from low-rank QK heads via SVD → gate projection. |
| `ov-rd` | OV rate-distortion + residual-table attention compilation experiments. |
| `circuit-discover` | Discover attention → FFN circuits from weight decomposition. |
| `attn-bottleneck` | Bottleneck analysis of attention components. |
| `ffn-bottleneck` | Bottleneck analysis of FFN components. |
| `ffn-overlap` | Measure overlap between entity-routed and ground-truth gate features. |
| `kg-bench` | Knowledge graph retrieval benchmark. |
| `trajectory-trace` | Trace residual stream trajectories on the sphere across layers. |
| `projection-test` | Test rank-k projection through the residual stream. |
| `fingerprint-extract` | Extract OV fingerprint basis from attention weights. |
| `bottleneck-test` | Test rule-based bottleneck — if-else rules replace early layers. |
| `embedding-jump` | Embedding jump — raw token embeddings → projected L13 → decoder. |
| `ffn-latency` | Measure round-trip latency breakdown against a remote FFN server. |

Run `larql dev <subcmd> --help` for the full flag surface of any of
these.

## Build commands

Top-level verbs for producing, converting, and publishing vindexes.

### `larql extract-index`

Build a vindex from a model. **The default is VINDEX3** (since the M4 flip,
2026-11-06; see the [generation policy](vindex-generation-policy.md)): the
checkpoint is encoded into a `.vindex3` container through the same pipeline
as `larql vindex3 encode`. Pass `--generation v2` for a VINDEX2 `.vindex`,
which the transcoding flags below (`--quant`, `--level`, `--compact`, …) and
GGUF sources require. A V2-only flag without `--generation v2` is refused by
name; it is never silently downgraded.

`larql extract` is the canonical form; `larql extract-index` is kept as
a backwards-compatible alias.

```
larql extract-index [MODEL] --output <OUTPUT> [OPTIONS]
```

| Flag | Description | Default |
|---|---|---|
| `<MODEL>` | Model path or HuggingFace model ID (not needed with `--from-vectors`) | — |
| `-o, --output <OUTPUT>` | Output path for the container directory | — |
| `--generation <v2\|v3>` | Container generation to write | `v3` |
| `--level <LEVEL>` | V2 only. `browse` / `attention` / `inference` / `all` — strict increasing tiers. See below. | `inference` |
| `--f32` | V2 only. Opt out of f16 on side-channel tensors. Rarely wanted — doubles file sizes. | off (f16) |
| `--quant <FORMAT>` | V2 only. Inline-quantise forward-pass weights: `none`, `q4k`, or `kquant` (alias). The k-quant family emits Q4_K/Q6_K Ollama-compatible blocks; implies `--level all` + f16 side-channels. For VINDEX3, compile a quantised representation with `larql vindex3 represent` instead. | `none` |
| `--compact` | V2 only. Skip `up_weights.bin` + `down_weights.bin`; FFN weights live only in feature-major files. `WalkFfn`-only. | off |
| `--drop-gate-vectors` | V2 only. Skip `gate_vectors.bin` entirely; loader rebuilds gate from `interleaved_kquant.bin` (or legacy `interleaved_kquant.bin`) at load. Only with `--quant q4k` / `kquant`. | off |
| `--down-q4k` | V2 only. Quantise FFN down-proj as Q4_K instead of Q6_K. Smaller than the Q6_K default (Q4_K has fewer bits per weight) and noisier in the output distribution; no measured speed or drift figure is published for this flag. Validated by `walk_correctness`, which auto-relaxes its prob-delta gate from 0.02 to 0.035 when it detects Q4_K down. Only with `--quant q4k` / `kquant`. | off |
| `--from-vectors <PATH>` | V2 only. Build from already-extracted NDJSON vector files instead of model weights | — |
| `--down-top-k <N>` | V2 only. Top-K tokens per feature in down metadata | 10 |
| `--include-weights` | V2 only. Alias for `--level all` (deprecated — use `--level` directly) | — |
| `--resume` | V2 only. Skip stages that already have output files | off |

**V2 extract tiers (`--level`).** Each tier is a strict superset of the
previous:

| Tier | Adds | Enables |
|---|---|---|
| `browse` | gate + embed + down_meta + tokenizer | WALK / DESCRIBE / SELECT (no forward pass) |
| `attention` | + attention + norms | client-side of `run --ffn URL` (Act 2 demo) |
| **`inference` (default)** | + FFN up/down | full local forward pass (INFER) |
| `all` | + lm_head + COMPILE extras | COMPILE |

**Examples:**

```bash
# Default — a VINDEX3 container (check admission first with `larql vindex3 plan`)
larql extract Qwen/Qwen3-0.6B -o qwen3-0.6b.vindex3

# VINDEX2, inference-ready, f16 (~6 GB for 4B)
larql extract google/gemma-3-4b-it -o gemma3-4b.vindex --generation v2

# VINDEX2 browse-only (no forward pass, ~3 GB)
larql extract google/gemma-3-4b-it -o gemma3-4b.vindex --generation v2 --level browse

# Attention-only slice for Act 2 of the demo — carve out the
# client-side half of an FFN-over-HTTP pair
larql extract google/gemma-4-31b-it -o gemma4-31b.client.vindex --generation v2 --level attention

# All (+ lm_head for COMPILE)
larql extract google/gemma-3-4b-it -o gemma3-4b.vindex --generation v2 --level all

# Q4_K/Q6_K quantised inline — smallest disk footprint, Ollama-compat
larql extract google/gemma-3-4b-it -o gemma3-4b.vindex --generation v2 --quant q4k

# Maximum size reduction on Q4K — drop the redundant f16 gate, rebuild
# from the Q4K at load time
larql extract google/gemma-3-4b-it -o gemma3-4b.vindex --generation v2 \
  --quant q4k --drop-gate-vectors

# All-Q4K FFN — gate + up + down all Q4_K: smaller than the Q6_K down
# default, at more softmax-probability drift; validate with `walk_correctness`.
larql extract google/gemma-4-31b-it -o gemma4-31b.vindex --generation v2 \
  --quant q4k --down-q4k

# Legacy name still works
larql extract-index Qwen/Qwen3-0.6B -o qwen3-0.6b.vindex3

# Build from pre-extracted vectors (V2)
larql extract -o gemma3-4b.vindex --generation v2 --from-vectors vectors/

# Resume an interrupted V2 build
larql extract google/gemma-3-4b-it -o gemma3-4b.vindex --generation v2 --resume
```

**`--quant q4k` (alias `--quant kquant`) details:**

- Q/K/O + gate/up: Q4_K (144 bytes per 256 values = 4.5 bits/weight)
- V + down: Q6_K (210 bytes per 256 values = 6.5625 bits/weight), or
  Q4_K with `--down-q4k`
- 148 bytes was the pre-2026 Q4_K stride and is **stale** — see
  `LEGACY_BLOCK_Q4_K_STRIDE` in `quant::registry`. `larql diag` flags a
  vindex still written that way; `larql show` prints the bits/weight a
  build actually achieved.
- Writers emit `attn_weights_kquant.bin`, `interleaved_kquant.bin`,
  `lm_head_kquant.bin` (plus matching `*_manifest.json` sidecars).
  Readers also accept the legacy `*_q4k.bin` / `lm_head_q4.bin`
  filenames so pre-rename vindexes keep loading. `index.json` records
  `"quant": "q4k"` for v1 vindexes; readers accept `"kquant"` too.
- `--level browse` is implicitly promoted to `--level all` — the
  k-quant writer materialises all of attention, FFN, norms, and
  `lm_head` in one pass, so a browse-only k-quant vindex would be
  incoherent.
- Side-channel tensors that k-quant doesn't quantise — `gate_vectors.bin`
  and `embeddings.bin` — are stored at f16 by default under `--quant q4k`.
  Leaving them at f32 pairs 4-bit main weights with 32-bit lookup
  tables, roughly doubling the vindex footprint for no accuracy gain.
- V-shares-K fallback: on Gemma 4 31B global layers where `v_proj` is
  absent, K's bytes are stored in V's slot (still tagged `Q6_K`, still
  keyed by the V tensor name) so downstream 4-per-layer indexing
  stays valid.
- `VindexConfig.quant = Q4k` is written to `index.json`; loaders
  should dispatch on this field rather than sniffing filenames.

### `larql build`

Build a custom vindex from a Vindexfile (declarative: FROM + PATCH + INSERT +
DELETE). The base is opened read-only, the edits are applied in order, and
base and edits are written together as one complete vindex.

```
larql build [DIR] [OPTIONS]
```

| Flag | Description |
|---|---|
| `[DIR]` | Directory containing the Vindexfile [default: `.`] |
| `--stage <NAME>` | Build stage (e.g. `dev`, `prod`, `edge`) |
| `-o, --output <PATH>` | Output directory for the built vindex [default: `build/vindex/` under `[DIR]`]. Must be absent or empty, and not the base or nested with it |
| `--compile <FORMAT>` | Not supported: refused before anything is built |

**Examples:**

```bash
# Build from Vindexfile in current directory
larql build .

# Build a specific stage
larql build . --stage prod

# Build to a custom output path
larql build . --output custom.vindex
```

- `INSERT` stores a retrieval (KNN) fact, as LQL `INSERT ... MODE KNN` does.
  The base needs embeddings and a tokenizer, and the target must be a single
  token.
- `DELETE` removes a fact that an earlier `INSERT` or `PATCH` installed, or
  that the base's retrieval store holds. A `DELETE` that matches nothing
  fails the build.
- `LABELS`, `EXPOSE`, a second `FROM`, `PATCH hf://...`, `http(s)://`
  references and any edit the output cannot store are refused by name, and no
  output is written.
- `FROM hf://...` downloads the whole vindex, weights included, unless it is
  already in the cache.
- To export a build as model weights, use LQL `COMPILE CURRENT INTO MODEL` on
  it. Nothing yet exports retrieval facts, so a build with an `INSERT` stays a
  vindex.

See the [Vindexfile spec](../crates/larql-vindex/docs/ecosystem-spec.md#6-vindexfile--declarative-model-builds).

### `larql convert`

Convert between model formats.

```
larql convert <SUBCOMMAND>
```

| Subcommand | Description |
|---|---|
| `gguf-to-vindex` | Convert a GGUF model to a vindex (dequantized to f32) |
| `safetensors-to-vindex` | Convert safetensors model to a vindex |
| `gguf-info` | Show GGUF file metadata and detected architecture |
| `quantize fp4` | Quantise an existing f32/f16 vindex to the LARQL FP4/FP8 format |
| `quantize q4k` | Quantise an existing f32/f16 vindex to GGML Q4_K_M (Ollama-compatible) |

**Examples:**

```bash
# Convert GGUF to vindex
larql convert gguf-to-vindex model-Q4_K_M.gguf -o model.vindex --f16

# Show GGUF metadata
larql convert gguf-info model-Q4_K_M.gguf

# Convert safetensors to vindex
larql convert safetensors-to-vindex ./model/ -o model.vindex --level inference --f16

# Quantise an existing f16 vindex to FP4 (Option B: source-dtype gate + FP4 up + FP8 down)
larql convert quantize fp4 \
    --input  output/gemma3-4b-f16.vindex \
    --output output/gemma3-4b-fp4.vindex

# Quantise an existing f16 vindex to Q4_K_M (attn Q/K/O + FFN gate/up at Q4_K, V + FFN down at Q6_K)
larql convert quantize q4k \
    --input  output/gemma3-4b-f16.vindex \
    --output output/gemma3-4b-q4k.vindex

# Q4_K_M with FFN down also at Q4_K (saves ~30 MB/layer on 31B at modest precision cost)
larql convert quantize q4k \
    --input  output/gemma4-31b-f16.vindex \
    --output output/gemma4-31b-q4k.vindex \
    --down-q4k
```

Supported GGUF quantization types for reading: F32, F16, BF16, Q4_0, Q4_1, Q8_0. All tensors are dequantized to f32 during conversion.

**`quantize` family** — see [`crates/larql-cli/docs/quantize-spec.md`](../crates/larql-cli/docs/quantize-spec.md) for the full surface (flags, exit codes, output layout, atomic-rename semantics). Both subcommands require the source vindex to carry full model weights (`--level inference` or `--level all`); browse-only sources are rejected with a clear error.

### `larql hf`

HuggingFace Hub: download or publish vindexes.

```
larql hf <SUBCOMMAND>
```

| Subcommand | Description |
|---|---|
| `download` | Download a vindex from HuggingFace to local cache |
| `publish` | Upload a local vindex to HuggingFace |
| `visibility <REPO> (--public \| --private) [--repo-type model\|dataset]` | Flip an already-published repo's visibility (the Factory RELEASE step: publish `--private`, verify, then `--public`) |

**Examples:**

```bash
# Download a vindex
larql hf download chrishayuk/gemma-3-4b-it-vindex

# Download to a specific directory
larql hf download chrishayuk/gemma-3-4b-it-vindex -o ./gemma3-4b.vindex

# Download a specific version
larql hf download chrishayuk/gemma-3-4b-it-vindex --revision v2.0

# Publish a vindex
larql hf publish ./gemma3-4b.vindex --repo chrishayuk/gemma-3-4b-it-vindex
```

HuggingFace vindexes can also be used directly from the REPL:

```sql
larql> USE "hf://chrishayuk/gemma-3-4b-it-vindex";
larql> DESCRIBE "France";
```

Publishing requires `HF_TOKEN` environment variable or `huggingface-cli login`.

### `larql verify`

Verify a container. The generation is detected from `index.json`.

```
larql verify <VINDEX>
```

- **VINDEX2** (`.vindex`): re-hash each file against the SHA256 checksums
  stored in `index.json`. A vindex with no checksums prints a notice and
  exits 0.
- **VINDEX3** (`.vindex3`): reconstruct the system from its own graph,
  re-hash every payload and report structural defects (non-zero exit on any
  defect). A container whose `index.json` records `system_graph_sha256`
  (written by `vindex3 encode`, `represent` and `COMPILE` since PR #944) has
  its graph checked against it; a mismatch is refused, never repaired. A
  container without the field still verifies, and the output lists the graph
  as `not covered`. A legacy bank container gets structural checks and a
  migration note.

Verification excludes execution parity: it runs no forward pass.

**Example (VINDEX2):**

```bash
larql verify gemma3-4b.vindex
# gate_vectors.bin ... OK (1.66 GB)
# embeddings.bin ... OK (1.25 GB)
# down_meta.bin ... OK (2.0 MB)
# All 3 files verified.
```

### `larql compile`

Compile vindex patches into model weights (AOT — bake patches at install
time so live inference doesn't need to consult the patches). Used to
materialise compiled fact / passage edges into a deployable model.

```
larql compile --base <BASE> --output <OUTPUT> [OPTIONS]
```

| Flag | Description | Default |
|---|---|---|
| `--base <PATH>` | Path to the base model (directory with safetensors, or HF model ID) | — |
| `--vindex <PATH>` | Path to the vindex with patches to compile (not needed for fact mode) | — |
| `-o, --output <PATH>` | Output directory for the compiled model safetensors | — |
| `--gate-scale <F>` | Gate scale for compiled edges (1.0 keeps natural usage clean on Gemma 3 4B; previous default 30.0 saturated silu and leaked the edge into unrelated queries) | 1.0 |
| `--alpha <F>` | Initial write-magnitude multiplier; the balancer refines this after install | 0.3 |
| `--floor <F>` | Minimum target-token probability before the balancer stops scaling up | 0.40 |
| `--ceiling <F>` | Maximum target-token probability before the balancer scales down | 0.85 |
| `--max-iters <N>` | Balancer iterations (`0` = opt-out, install at `--alpha` / `--gate-scale` and trust the caller's defaults) | 0 |
| `--no-chat-template` | Skip applying the base model's chat template before tokenising. Default behaviour wraps the prompt so the captured trigger residual matches a chat-wrapped deployment | off |
| `--prompt <TEXT>` | Prompt whose residual becomes the trigger direction | — |
| `--answer <TEXT>` | Correct answer token to compile into the weights | — |
| `--layer <N>` | Layer to install the compiled edge at | 30 |
| `--slot <N>` | FFN slot to install the compiled edge at | 9000 |

Patch mode (`--vindex`) installs one FFN edge per `insert` op. A patch set holding any other op (`update`,
`delete`, `insert_knn`, `delete_knn`, or a stored-weight op: `weight_delta`, `structured_weight`,
`low_rank_columns_weight`) is refused whole before the model is loaded, and nothing is written: the mode has no
form for those ops, and compiling the inserts alone would drop the rest. Stored-weight ops compile into a
VINDEX3 container with `APPLY PATCH` and `COMPILE CURRENT INTO VINDEX`.

The balancer is opt-in (`--max-iters 0` by default) because
`larql_inference::forward::predict` is systematically peakier than HF's
`forward` on the same weights — leaving the balancer off installs at the
hand-tuned `g=1.0, α=0.3` sweet spot from the paraphrase sweep.

### `larql diag`

Engine diagnostic. Loads a vindex through the production path and prints
which kernel paths the loader picks (lm_head fast/slow, attn fused/per-proj),
validates Q4_K/Q6_K manifest strides against the canonical 144-byte GGUF
layout, and surfaces silent-slowdown classes (stale 148-byte stride,
`vocab_size=0`) at a glance.

```
larql diag <MODEL> [OPTIONS]
```

| Flag | Description | Default |
|---|---|---|
| `<MODEL>` | Vindex dir, `hf://owner/name`, `owner/name`, or cache shorthand | — |
| `--probe` | Run a real forward pass and print per-stage timings | off |
| `--probe-tokens <N>` | Token count for `--probe` (caps at 100 to keep the diagnostic snappy) | 5 |
| `--block <TENSOR>` | Decode one quantised block of TENSOR and print it, then stop | — |
| `--block-index <N>` | Which block of `--block`'s tensor to decode | 0 |
| `--against <VINDEX>` | Float vindex to measure `--block`'s quantisation error against | — |

**Examples:**

```bash
# Static check only — no forward pass
larql diag gemma3-4b-q4k-v2.vindex

# Static check + 50-token probe with per-stage timing breakdown
larql diag gemma3-4b-q4k-v2.vindex --probe --probe-tokens 50

# Decode one block and measure its error against the float source
larql diag gemma3-4b-q4k.vindex \
  --block layers.0.mlp.up_proj.weight \
  --against gemma3-4b-f16.vindex
```

Two-pass output:
1. **Static** — config (`hidden_size`, `vocab_size`, dtype), file inventory,
   stride validation. Doesn't load the vindex; safe for huge models.
2. **Loaded** — opens via `open_inference_vindex`, reports which kernels
   would actually fire (lm_head fast path, attention fused/per-proj, etc.).

**`--block` — one block, decoded.** Stride validation says the bytes are the
right *length*; `--block` says what they decode *to*. It's the tool for a
vindex that passes every structural check and still produces wrong numbers.
Decoding routes through `QuantFormatInfo::dequantize_block` — the same
dispatch table the kernels use — and reads at the manifest's recorded offset,
so a stale vindex decodes exactly as the engine would read it.

`--block` answers and exits; it does not run the kernel-path report. With
`--against`, the same weights are read from a float vindex built from the same
checkpoint and the error is measured directly:

```
  stride      144 bytes / 256 weights  =  4.5000 bits/weight
  stride ok   ✓ matches canonical geometry

   original      reconstructed          error
   ----------------------------------------------
   +0.015076      +0.014552      -0.000524
   +0.008667      +0.009891      +0.001224
   +0.008362      +0.009891      +0.001529
   ...
  over all 256 weights in this block:
    distinct values       99 of 256 weights
    max error             0.004449
    rms error             0.001604
```

Note rows 2 and 3: two originals that differed have collapsed onto one
reconstructed value. `distinct values` counts that loss across the block —
a 4-bit format cannot keep more than 16 levels per 32-weight sub-block.

### `larql parity`

Research builds only (see
[the `research` feature](#research-tooling-and-the-research-feature)).

Cross-backend numerical parity diff. Runs the same input through multiple
backends (`reference`, `cpu`, `metal`) and reports the first checkpoint where
they diverge beyond `--tolerance`. Catches "I refactored quantization /
activation / norm and silently broke something" regressions that latency
benches and synthetic-weight unit tests miss.

```
larql parity <MODEL> --component <C> [OPTIONS]
```

| Flag | Description | Default |
|---|---|---|
| `<MODEL>` | Vindex dir, `hf://` URL, or cache shorthand | — |
| `--component <C>` | Inference checkpoint to diff: `moe-expert`, `moe-block`, `lm-head`, `layer` | moe-block |
| `--layer <N>` | Layer index | 0 |
| `--expert <N>` | Expert index (used when `--component moe-expert`) | 0 |
| `--backends <LIST>` | Comma-separated backends. First is the reference; others are diffed against it | reference,cpu |
| `--prompt <TEXT>` | Prompt for `--component layer` (drives the actual forward pass). For `moe-*`, seeds a synthetic residual; otherwise a deterministic sin pattern is used | — |
| `--seed <N>` | Random-ish seed for the synthetic residual. Ignored when `--prompt` is set | 0 |
| `--tolerance <F>` | Max element-wise abs diff before declaring divergence (per-expert ≈ 1e-3; full forward needs more headroom for accumulated f32 noise) | 1e-3 |
| `-v, --verbose` | Print intermediate values at each checkpoint, not just diffs | off |

**Components:**

| Component | What it diffs |
|---|---|
| `moe-expert` | Single expert forward (gate matmul, up matmul, gelu_tanh, down matmul) |
| `moe-block` | Full MoE block, one layer (router → top-K → K experts → weighted sum → post-norm) |
| `lm-head` | Final projection parity (Q4_K vs f32 reference). Backend-agnostic; works on any vindex with an lm_head |
| `layer` | Full transformer layer end-to-end. Reads per-layer `metal_layer_NN_h_out.f32` / `metal_layer_NN_h_post_attn.f32` dumps; works on dense models too |

Requires the `metal` feature on macOS — Metal is the reference backend the
CPU output is compared against.

```bash
# Smoke-test MoE block on layer 0
larql parity gemma4-26b-a4b.vindex --component moe-block --layer 0

# Diff lm_head Q4_K against f32 reference on a dense vindex
larql parity gemma3-4b-q4k.vindex --component lm-head

# Per-layer residual diff between CPU and Metal across a real prompt
larql parity gemma4-31b.vindex --component layer --prompt "The capital of France is"
```

### `larql moe-locality`

Research builds only (see
[the `research` feature](#research-tooling-and-the-research-feature)).

Expert-selection locality over a routing trace. Answers two questions
that gate whether a disk-resident MoE can be served faster than its
routed bytes suggest: does speculative decoding amortise the expert bank
(union of experts across `K` drafted tokens vs `K`), and can a hot cache
work (LRU hit-rate curve for a resident expert subset)? Both are
reported against a uniform baseline and a skew-preserving shuffle,
because those two extrapolate differently to a load-balanced model.

Collect the trace with `LARQL_MOE_ROUTE_TRACE=<path> larql shannon score`.

```
larql moe-locality <TRACE> [OPTIONS]
```

| Flag | Description | Default |
|---|---|---|
| `<TRACE>` | JSONL routing trace, as written by `LARQL_MOE_ROUTE_TRACE=<path>` | — |
| `--num-experts <N>` | Expert count for the uniform baseline. Defaults to the largest expert id in the trace plus one, which under-counts if an expert never fired | from trace |
| `--blocks <LIST>` | Block sizes for the union curve | 2,4,8,16,32 |
| `--per-layer-block <N>` | Block size for the per-layer breakdown | 8 |
| `--seed <N>` | Seed for the skew-preserving shuffle control | 20260730 |

## Factory commands

Vindex Factory tooling — [docs/vindex-factory.md](vindex-factory.md) is
the full spec; [crates/larql-factory/README.md](../crates/larql-factory/README.md)
is the crate reference. `recipe estimate` fetches the upstream repo's
file listing and `config.json` over HTTP; `recipe build` goes further
and actually runs the pipeline (network + Hub credentials + disk) —
everything else here is local and read-only. The recipe repo's
remaining PR checks (upstream existence, licence allowlist, Hub name
collision) aren't built yet.

### `larql recipe validate`

Structurally validate a recipe file: schema shape, required fields,
value ranges. Prints every problem found in one pass — not just the
first — and exits non-zero if any exist.

```
larql recipe validate <FILE>
```

**Example:**

```bash
larql recipe validate gemma-3-4b-it.yaml
# ✓ gemma-3-4b-it.yaml is structurally valid (gemma-3-4b-it)

larql recipe validate broken-recipe.yaml
# ✗ broken-recipe.yaml — 3 problem(s):
#   - spec.source.revision 'main' must be a full 40-character commit SHA, not a branch or short SHA
#   - spec.outputs[2].preset 'bogus-preset' is not a known preset (full, client, attn, ...)
#   - spec.budget.max_usd (0) must be greater than 0
```

### `larql recipe build-id`

Print a recipe's `build_id` — the content hash of the fields that
determine its produced bytes (`source`, `extractor`, `outputs`).
Changing `verify`/`publish`/`budget`/`metadata` doesn't change it.

```
larql recipe build-id <FILE>
```

**Example:**

```bash
larql recipe build-id gemma-3-4b-it.yaml
# 398f1b8e29adecf2ef3838748558ae6b82b292b96ed8ab412725886e4194e30a
```

### `larql recipe estimate`

Upstream download size, per-output size, an executor recommendation,
and a cost band (§6.1 step 4) — so a recipe PR's approval is informed.
The only `recipe` subcommand that touches the network: it fetches the
upstream repo's file listing and `config.json` from HuggingFace.

```
larql recipe estimate <FILE>
```

Model dimensions come from the same architecture-detection path the
real extractor uses. Per-output byte estimates are a coarse
order-of-magnitude model, not manifest-exact. The cost band prices the
recipe's own declared `budget.max_wall_minutes` against
[docs/dec-funnel-v0.2.md](dec-funnel-v0.2.md) §7's rate basis — it does
not predict a duration from bytes, since there's no real throughput
measurement in this codebase to ground that in.

**Example:**

```bash
larql recipe estimate gemma-3-4b-it.yaml
# {
#   "upstream_bytes": 8500000000,
#   "outputs": [
#     { "preset": "full", "estimated_bytes": 6200000000 },
#     { "preset": "client", "estimated_bytes": 1100000000 },
#     ...
#   ],
#   "total_estimated_output_bytes": 10900000000,
#   "recommended_executor": "leased",
#   "executor_threshold_gib": 40.0,
#   "declared_executor": "auto",
#   "cost_estimate_usd": { "low_usd": 1.31, "high_usd": 2.60 },
#   "declared_max_usd": 12.0,
#   "budget_warning": null
# }
```

### `larql recipe build`

Run PREFLIGHT through RELEASE (§7): check the scratch directory is
writable, fetch the recipe's pinned revision, `larql extract`, `larql
slice` for each declared output, measure what came out, `larql verify`
(checksum integrity — not the numeric reconstruction/logit-match
checks §8.1 describes, which need per-architecture tensor knowledge
this driver doesn't have), `larql hf publish --private` per output,
then `larql hf visibility --public` once every output has verified
(§8's "nothing goes public unverified"). Every step self-invokes this
same `larql` binary as a subprocess.

MIRROR (R2) and REGISTER (chuk-experiments-server) aren't run here —
nothing in this codebase talks to either, and the spec's own text
assumes both belong to the rig worker. Pipe the printed `BuildRecord`
JSON to whatever external harness owns them, the way `dec0-loopback.sh`
already wraps `dec-bench`'s own JSON output.

```
larql recipe build <FILE> [--scratch-dir <DIR>]
```

| Flag | Description | Default |
|---|---|---|
| `--scratch-dir <DIR>` | Working directory for the HF cache and extracted/sliced outputs | a fresh temp directory, removed when the build finishes |

Always prints a `BuildRecord` as JSON, whether the build passed or
failed — a stage failure is data (`"status": "failed"`, which stage,
its error message), not a crash. Exits non-zero when `"status"` isn't
`"passed"`.

**Example:**

```bash
larql recipe build gemma-3-4b-it.yaml
# {
#   "build_id": "398f1b8e29adecf2ef3838748558ae6b82b292b96ed8ab412725886e4194e30a",
#   "recipe_name": "gemma-3-4b-it",
#   "outputs": [
#     { "preset": "full", "size_bytes": 6198374400, "repo": "chrishayuk/gemma-3-4b-it-vindex", "released": true },
#     { "preset": "client", "size_bytes": 1073741824, "repo": "chrishayuk/gemma-3-4b-it-vindex-client", "released": true }
#   ],
#   "status": "passed"
# }

# A stage failure keeps whatever earlier stages completed:
# {
#   "build_id": "...",
#   "recipe_name": "gemma-3-4b-it",
#   "outputs": [{ "preset": "full", "size_bytes": 6198374400, "repo": null, "released": false }],
#   "status": "failed",
#   "stage": "publish",
#   "message": "larql hf publish failed for chrishayuk/gemma-3-4b-it-vindex: 401 unauthorized"
# }
```

### `larql capabilities`

Print this release's capability manifest as JSON: every architecture
`larql` recognises, its attention mechanism, and its supported quant
formats. Built from `larql-models`' real architecture registry, not a
hand-typed list — see [`larql capabilities`'s module
docs](../crates/larql-factory/src/capabilities/mod.rs) for why that
matters.

```
larql capabilities
```

**Example:**

```bash
larql capabilities
# {
#   "larql_version": "0.2.0",
#   "architectures": [
#     { "model_type": "gemma3", "attention_kind": "standard", "quant_formats": ["none", "q4k"] },
#     { "model_type": "deepseek", "attention_kind": "mla", "quant_formats": ["none"] },
#     ...
#   ]
# }
```

### `larql card render`

Render a Hub model card from a recipe, its manifest, and a verification
report: YAML frontmatter, model dims, slice table, `USE "hf://..."`
snippet with a computed revision tag, verification summary, and the
inlined recipe for reproduction.

```
larql card render --recipe <FILE> --manifest <FILE> --verification <FILE> [--slices <FILE>]
```

| Flag | Description | Default |
|---|---|---|
| `--recipe <PATH>` | Recipe YAML file | — |
| `--manifest <PATH>` | vindex-v1 manifest (`index.json`) | — |
| `--verification <PATH>` | Verification report JSON (§8's VERIFY-A/B output) | — |
| `--slices <PATH>` | Slice-summary JSON — array of `{"preset": ..., "size_bytes": ...}` | none (no slice table) |

`build_id` is never passed in — it's derived from the recipe the same
way `larql recipe build-id` does, so it can't drift from what the
recipe actually hashes to.

**Example:**

```bash
larql card render \
  --recipe gemma-3-4b-it.yaml \
  --manifest index.json \
  --verification verification.json \
  --slices slices.json
```

### `larql inspect-hf`

Machine-readable architecture inventory of an HF checkpoint directory:
identity, per-layer attention policy, tensors, and every config key this
build does not consume. Reads `config.json` and the safetensors shard
headers only (no tensor data) and prints the inventory as JSON. The
resulting JSON can be passed to `larql vindex3` verbs in place of the
checkpoint directory.

```
larql inspect-hf <PATH> [OPTIONS]
```

| Flag | Description | Default |
|---|---|---|
| `<PATH>` | HF checkpoint directory (`config.json` + `*.safetensors`) | — |
| `--output <PATH>` | Write the inventory JSON here instead of stdout | stdout |
| `--no-tensor-list` | Omit the per-tensor list (keep totals and per-prefix groups) for a compact report on large checkpoints | false |

### `larql vindex3`

VINDEX3 container programme verbs. Each artifact argument is either an
HF checkpoint directory or a saved `inspect-hf` inventory JSON; multiple
artifacts are treated together as one model system. Each container
argument takes the same identifier as `larql run` — a directory,
`hf://owner/name`, `owner/name` or a cache shorthand — resolved without
network ([details](#inspection-and-research-verbs-never-download)).

```
larql vindex3 <SUBCOMMAND> [OPTIONS]
```

| Subcommand | Description |
|---|---|
| `plan <artifacts...>` | Semantic representability plan over HF checkpoint dirs and/or saved `inspect-hf` inventory JSONs. Prints the plan as JSON; exits non-zero when the plan is inadmissible, so scripts can gate on it. |
| `encode <artifacts...> --output <DIR>` | Encode the system into a self-contained container. Refuses an inadmissible plan; consumes the built graph, never re-interprets the checkpoint. |
| `inspect <container>` | Reconstruct and check a container solely from its own contents — no source checkpoint, no architecture registry. `--verify` re-hashes every segment; `--execution-complete` additionally requires every component with executable objects to carry the surface those operations read. |
| `verify <artifacts...> --container <DIR>` | Prove source ≡ encoded: four-authority semantic comparison plus per-representation byte equivalence, both ends re-hashed now. Exits non-zero on any disagreement. |
| `references <container> [--declare]` | List the dependencies a container declares between its own tensors (today, the `scales` grid of every fine-grained FP8 weight). `--declare` derives the table from the segment headers and writes it, for a container encoded before the encoder declared them; refused if one is already declared. |
| `ops <container>` | Emit the generic operation plan of one component, solely from the container. Operand closure is the gate: every stack tensor must classify into a role a declared op consumes, with the geometry the surface states. Exits non-zero on any closure defect. |
| `exec <container> --tokens <IDS>` | Execute one component's own program from the container alone. `--dump-layers` writes per-layer hidden states in the `shannon layer-dump` format so `layer-diff` can compare against an upstream trace. `larql run <container> [prompt]` is the text-in/text-out shell over the same interpreter. `--plugin <PATH>` loads codecs and lowering providers from a shared library; `--representation <ENCODING>` asks for a stored representation the backend does not name; `--lowering <family/vN>` executes on another registered provider ([plugins](vindex3/plugins.md)). |
| `represent <container> --output <DIR> [--encoding <E>] [--deployment] [--object <O>]... [--include-role <R>]... [--protect <P[@LO-HI]>]... [--protect-layers <LO-HI>]... [--plugin <PATH>]... [--moments <JSON>]` | Compile a physical representation of the container's objects beside the canonical bytes (or, with `--deployment`, in place of them). `--encoding` is `NVFP4` (default), a K-quant, or an encoding a `--plugin`'s encoder registers. The conservative role policy compiles the bulk projections and preserves embedding, head and small vectors; `--include-role` and `--protect`/`--protect-layers` move that boundary deliberately. Each pack is `segments/<object>@<ENCODING>.bin`, marked `approximate`, with its codec identity and encoder recipe recorded. `--moments` encodes under per-input-feature weights from a `sensitivity --calibration` capture of the same container (encoders that implement weighting only) ([representation](vindex3/representation.md)). |
| `observe <container> (--prompt <TEXT> \| --tokens <IDS>) --record <FILE> [--heads [--heads-top-k <N>]] [--intervene <DECL.json>] [--capture <L:site:p,…> --capture-out <FILE>]` | A prompt in, a run record out (V3-OBS-1 + V3-STREAM-1). Tokenises with the container's own tokenizer (or takes ids), prepares the image once, steps every token through the canonical decode session with the lossless recorder and the stats observer attached — carrier and delta norms, a fixed projection (`--basis-dims`/`--basis-seed`, or `--basis-rows <JSON>` for a registered reader with `--basis-id`), the run's provenance and a verified receipt — and writes it as JSON lines. `--generate <N>` continues greedily with those positions observed too. Prints the ids that ran, the provenance fingerprint, the log hash and the final position's top `--top-k` candidates with log-probabilities. `--backend` as for `exec` (default `production`). Never a logit lens, never a second traversal. |
| `token-bank export <container> --prompts <JSON> --output <DIR> [--max-tokens <N>]` / `token-bank import <container> --ids <JSON> --output <DIR>` / `token-bank check <bank> --container <DIR>` | MEASURE-PLAN-1's corpus (`docs/measure-plan-1.md`). `export` tokenises a prompt file (Q-BANK-1's `prompts.json` shape) with the container's own tokenizer into a sealed bank (`teacher-forced-token-bank/v1`): one `seq-NNN.u32` per sample, each with a sha256 seal, and a bank id derived from the manifest. It tokenises exactly as `bench/prompts/quality-bank-1/run_bank.py` does (raw text, special tokens, a 128-id cap by default). `import` seals ids another harness already tokenised (`{"bank", "samples": [{"id", "category", "ids"}]}`) verbatim — no text, no special tokens, no cap — refusing a sample shorter than three ids or holding an id outside the container tokenizer's vocabulary. `check` reads every sample against its seal and refuses a bank from another tokenizer. |
| `measure --reference <DIR> --reference-backend <B> --candidate <DIR> --candidate-backend <B> --bank <DIR> --sequences <N> --label <NAME> --output <DIR>` | MEASURE-PLAN-1's procedure (`teacher-forced-two-arm/plan-v1`). It teacher-forces two realizations over a token bank and compares them. Every metric is over the full vocabulary, in nats: KL, top-1, top-5, ΔNLL, split by category and by the reference's top-1 margin. Before any number counts, it proves the null arm (the reference, twice, bit for bit), the changed variable, each arm's physical attribution, byte identity of what both arms share, every seal, and that the bank belongs to both models. Refusals are typed: `Inadmissible` means numbers exist but are not evidence; `ExecutionFailure` means nothing was measured. Writes `report.json`, `positions.jsonl` and `receipt.json`; a refusal exits non-zero and still writes a receipt. Backends are `exec`'s, including lowered Metal arms. `--plugin` loads plugins for both arms; `--reference-lowering`/`--candidate-lowering` (`family/vN`) and `--reference-representation`/`--candidate-representation` (an encoding) override, per arm, the provider and the stored representation the backend would name — a lowered Metal arm refuses both. The candidate defaults to `--candidate-source stored`. No gate is applied: the procedure characterises, and decisions are pre-registered separately. |

| `sensitivity <container> --output <JSON> [--calibration <JSONL> --moments <JSON>] [--reconstruction <DIR>]` | Research instrument (SENSITIVITY-1). Without `--calibration`, score every eligible tensor by the relative error quantising it introduces, from the weights alone (no forward pass). With `--calibration`, capture per-feature activation second moments over a prompt set. `--reconstruction` also writes each scored tensor's NVFP4 reconstruction as f32. |
| `consequence <container> --moments <JSON> --expect-token-digest <HEX> --output <JSON>` | Research instrument (SENSITIVITY-1B'): per-tensor activation-weighted consequence from a frozen capture. Emits numbers only; aggregation and the bar live in `bench/prompts/quality-bank-1/`. |
| `auto-rep init` / `auto-rep run` | Research instrument (AUTO-REP) over a `plan-v1` record: `init` produces a characterisation-only record from a container and a token bank; `run` advances one through the propose → compile → measure → cut loop. Never promotes a representation by itself. |

These verbs are present in release binaries: none of `larql vindex3` is
behind the `research` feature. The Metal backends (`metal*`) exist only in
builds with the `gpu` feature on macOS — the macOS release archive includes
it; the Linux and Windows archives are CPU-only.

**`larql vindex3 exec`** flags:

| Flag | Description | Default |
|---|---|---|
| `<CONTAINER>` | Container directory, `hf://owner/name`, `owner/name`, or cache shorthand (never downloaded) | — |
| `--component <ID>` | Component to execute | target |
| `--tokens <IDS>` | Comma-separated token ids. Given, never tokenised here: a tokenizer is part of the fixture and only one side may choose it | — |
| `--backend <B>` | Numerical realisation. CPU: `reference` (naive f32, sharing no arithmetic with `larql-compute`), `production` (`larql-compute` kernels, stored bytes), and `production-nvfp4` / `production-q8` / `production-q6k` / `production-q4k` (bind a compiled pack of that encoding), `production-q4k-q8k` / `production-nvfp4-q8` (the same packs against a quantised activation — lossy by declaration). Metal, macOS `gpu` builds only: `metal` (interpreter, matrix work on the device), `metal-mxfp4`, `metal-mxfp4-all`, `metal-nvfp4`, `metal-nvfp4-no-head`, `metal-nvfp4-ffn`, and the lowered arms `metal-lowered`, `metal-lowered-ffn`, `metal-lowered-no-head`, `metal-lowered-mxfp4`, `metal-lowered-mxfp4-ffn`, `metal-lowered-f16` (whole stack and head in one command buffer per token, K/V resident). Same program, same interpreter; only the arithmetic and residency differ. Operator support differs by backend, and an unsupported operator is refused | reference |
| `--representation-source <auto\|stored\|transient>` | Whether a representation may be manufactured at load (`auto`), must already be stored (`stored`), or is manufactured even when a pack exists (`transient`). `reference`/`production` default to `stored`; backends that name a format default to `auto` ([execution](vindex3/execution.md)) | per backend |
| `--dump-layers <DIR>` | Write per-layer planes + manifest here instead of a summary. Planes are written as each layer completes, so an interrupted run leaves everything it finished | — |
| `--resume` | Continue an interrupted `--dump-layers` run from its last complete plane. The recorded fixture (tokens, container, engine) must match | false |
| `--generate <N>` | Greedy-decode N new tokens after the prompt, printing per-step timing and a decode report. Runs on a `DecodeSession`: operands load once and each token advances one position against the session's continuation state (KV cache, or recurrent state), so weight load, prompt ingestion and steady decode are priced separately | — |
| `--stop-at-eos` | With `--generate`: stop at the container's declared end-of-turn ids instead of decoding the full count; refused when no stop resolves to an id | false |
| `--speculate <N>` | With `--generate` on a `metal-lowered*` backend: prompt-lookup speculative decoding, verifying `N` (2–8) positions per forward. Output ids are the greedy ids exactly; only the schedule changes | — |
| `--logit-dump <PATH>` | Step the tokens through one position at a time and write every position's logits as `[positions, vocab]` f32 (teacher forcing — what a KL/NLL gate needs; `--generate` cannot supply it) | — |
| `--profile` | Lowered backends only, requires `--generate`: attribute each decode token's GPU time to its stage classes and print the ledger against the bytes each class reads | false |

## Graph-file commands

These operate on the NDJSON/MessagePack knowledge-graph files produced
by `larql dev weight-extract` / `larql dev bfs` — the pre-vindex output
format. For a vindex, use LQL (`DESCRIBE` / `SELECT` / `STATS` in the
REPL) instead.

### `larql query`

Select edges from a subject, optionally filtered by relation.

```
larql query --graph <GRAPH> <SUBJECT> [RELATION]
```

```bash
larql query --graph knowledge.larql.json France
larql query --graph knowledge.larql.json France capital-of
```

### `larql describe`

Show all outgoing and incoming edges for an entity.

```
larql describe --graph <GRAPH> <ENTITY>
```

```bash
larql describe --graph knowledge.larql.json France
```

### `larql stats`

Show graph statistics: entity count, edge count, relation count, connected components, average degree, average confidence, source distribution.

```
larql stats <GRAPH>
```

```bash
larql stats knowledge.larql.json
```

### `larql validate`

Check a graph file for issues: zero-confidence edges, self-loops, empty subjects/objects.

```
larql validate <GRAPH>
```

```bash
larql validate knowledge.larql.json
```

### `larql merge`

Merge multiple graph files into one.

```
larql merge <INPUT>... --output <OUTPUT> [OPTIONS]
```

| Flag | Description |
|---|---|
| `<INPUT>...` | Input graph files to merge (at least 2) |
| `-o, --output <OUTPUT>` | Output merged graph file |
| `--strategy <STRATEGY>` | Merge strategy: `union`, `max_confidence`, `source_priority` [default: `union`] |

**Examples:**

```bash
larql merge weights.larql.json attention.larql.json -o combined.larql.json
larql merge weights.larql.json bfs.larql.json -o combined.larql.json --strategy max_confidence
```

### `larql filter`

Filter graph edges by confidence, layer, selectivity, relation, or source, and
write the surviving subgraph to a new file. Predicates combine with AND; the
repeatable flags accumulate.

```
larql filter <GRAPH> --output <OUTPUT> [OPTIONS]
```

| Flag | Description |
|---|---|
| `<GRAPH>` | Input graph file (`.larql.json` or `.larql.bin`) |
| `-o, --output <OUTPUT>` | Output graph file |
| `--min-confidence <F>` / `--max-confidence <F>` | Confidence band (0.0–1.0) |
| `--min-layer <N>` / `--max-layer <N>` | Layer band, inclusive, from edge metadata |
| `--min-selectivity <F>` | Minimum selectivity, from edge metadata |
| `--min-c-in <F>` / `--min-c-out <F>` | Minimum `c_in` / `c_out` magnitude, from edge metadata |
| `--relation <REL>` | Include only these relations (repeatable) |
| `--exclude-relation <REL>` | Exclude these relations (repeatable) |
| `--source <SRC>` | Include only these source types — `parametric`, `document`, … (repeatable) |
| `--subject-contains <TEXT>` | Subject must contain this substring |
| `--object-contains <TEXT>` | Object must contain this substring |

**Examples:**

```bash
larql filter knowledge.larql.json -o high-conf.larql.json --min-confidence 0.8
larql filter knowledge.larql.json -o late-layers.larql.json --min-layer 20 --relation capital-of
```

## Templates format

Used by `larql dev bfs`. A JSON array of prompt templates:

```json
[
  {
    "relation": "capital-of",
    "template": "The capital of {subject} is",
    "multi_token": true,
    "stop_tokens": [".", "\n", ",", ";"]
  }
]
```

| Field | Type | Description |
|---|---|---|
| `relation` | string | Relation name for edges produced by this template |
| `template` | string | Prompt text. `{subject}` is replaced with the entity name |
| `multi_token` | bool | Chain multiple forward passes for multi-token answers |
| `reverse_template` | string? | Optional reverse probe (`{object}` placeholder) |
| `stop_tokens` | char[] | Characters that terminate multi-token chaining |

## Mock knowledge format

Used by `larql dev bfs --mock`. A JSON array:

```json
[
  {"prompt": "The capital of France is", "answer": "Paris", "probability": 0.89}
]
```

## Distribution: `slice`, `publish`, `pull`

The three commands form the distribution pipeline: extract once, carve
the deployment variants you need, push them to HuggingFace as sibling
repos under a shared collection, pull them on the consumer side with
progress + resume.

Architectural rationale (why each slice exists, how collections get
composed, SHA256 skip semantics, empty-gate loader for attention-only
clients) is in
[`docs/adr/0007-vindex-distribution.md`](adr/0007-vindex-distribution.md).
Command reference below.

### `slice`

Carve a built vindex into deployment variants. Pure file I/O + `index.json`
rewrite — no re-extract.

| Flag | Description | Default |
|---|---|---|
| `<SRC>` | Source vindex: directory, `hf://owner/name`, cache shorthand | — |
| `-o, --output <DST>` | Destination directory. Must not exist unless `--force`. | — |
| `--preset <NAME>` | `client`, `attn`, `embed`, `server`, `browse`, `router`, `expert-server`, `all` | — |
| `--parts <list>` | Explicit parts (embed, norms, attn, gate, down_meta, ffn, expert_layers, lm_head, ple, router, tokenizer, manifest, labels, readme). `index.json` is always copied. `lm_head` and `ple` are added when the slice could not load without them; any other missing part is refused by name. | — |
| `--force` | Overwrite `<DST>` if it exists | false |
| `--dry-run` | Preview what would be copied | false |

**Preset sizes (Gemma 3 4B Q4_K measured; 31B figures scaled):**

| Preset | Topology | 4B | 31B Q4K | 26B MoE | Pairs with |
|---|---|---|---|---|---|
| `client` | 2-tier | 3.0 GB | 7.4 GB | 2.1 GB | `larql run --ffn URL` |
| `attn` | 3-tier | 310 MB | 4.8 GB | — | `larql run --embed URL --ffn URL` (ADR-0008) |
| `embed` | 3-tier | 1.28 GB | 2.6 GB | — | `larql serve --embed-only` (ADR-0008) |
| `server` | either | 1.8 GB | 27 GB | — | `larql serve --ffn-only` |
| `browse` | — | 1.3 GB | 16 GB | — | DESCRIBE/WALK only |
| `expert-server` | MoE | — | — | 14.1 GB | `larql serve --experts START-END` |
| `full` | — | 1.3 GB | 32 GB | 16 GB | everything |

`expert-server` includes embed, norms, dense FFN (`interleaved_kquant.bin`),
and the per-layer expert weights (`layers/`). Everything `larql serve` needs
to boot and serve `POST /v1/expert/batch` calls on a CPU-only machine.

Use `attn` + `embed` when laptop RAM matters and you can run an embed
server alongside the FFN server. `attn` alone is 10× smaller than
`client` on 4B because the embedding table (2.7 GB) is the biggest
piece of a client vindex.

### `publish`

Upload the full vindex plus sibling slices to HuggingFace and file them
into three nested collections.

| Flag | Description | Default |
|---|---|---|
| `<SRC>` | Source vindex | — |
| `--repo <OWNER/NAME>` | HF repo ID for the full vindex. Siblings derive from `--slice-repo-template`. | required |
| `--full` / `--no-full` | Upload the full vindex | `--full` |
| `--slices <list>` | Presets to upload alongside the full vindex. `none` to skip. Covers both 2-tier (`client`) and 3-tier (`attn` + `embed`) topologies by default. | `client,attn,embed,server,browse` |
| `--slice-repo-template <T>` | `{repo}` → `--repo`, `{preset}` → preset. | `{repo}-{preset}` |
| `--collections <list>` | `model`, `family`, `library`. `none` to skip. | `model,family,library` |
| `--model-title <T>` | Override per-model collection title | derived |
| `--family <NAME>` | Override family collection group | derived |
| `--library-title <T>` | Override library collection title | `LARQL Vindex Library` |
| `--force-upload` | Re-upload every file; ignore SHA256 skip | false |
| `--tmp-dir <DIR>` | Staging directory for slice carving | system temp |
| `--dry-run` | Preview, no HF writes | false |

**Skip-if-unchanged** (default on): before each upload the client fetches
the repo's LFS file index and compares `lfs.oid` against the local
SHA256. Matches skip. Small json files always re-upload. Re-publishing
a 27 GB server slice where nothing changed transfers only a few KB.

**Streaming + progress**: uploads stream the file via a counting
`Read` adapter that ticks a per-file indicatif bar as bytes flow out.
No whole-file-into-RAM pre-read. An interrupted `publish` restarts via
the SHA256 skip on completed files; the interrupted file re-uploads.

### `pull`

Download a vindex (or a slice, or a whole collection) with per-file
progress bars. hf-hub handles `.incomplete` partial-file resume
internally. A raw checkpoint is encoded instead, and an encoded one
refreshed — see [`larql pull`](#larql-pull).

| Flag | Description | Default |
|---|---|---|
| `<MODEL>` | `hf://owner/name[@rev]`, `owner/name`, or local path. Omit with `--collection`. | — |
| `--preset <NAME>` | Pull `{repo}-{preset}` instead of the named repo. | — |
| `--all-slices` | Full + every default sibling (`-client`, `-attn`, `-embed`, `-server`, `-browse`). Missing siblings warn, don't fail. | false |
| `--collection <SLUG\|URL>` | Pull every dataset in an HF collection. | — |
| `--sibling-template <T>` | Must match `publish --slice-repo-template`. | `{repo}-{preset}` |
| `--output <PATH>` | Download to this path instead of the default local cache. Idempotent: skips if `index.json` already present. Use in container startup scripts. | cache |

After a plain `pull <repo>`, `larql` HEAD-probes for standard siblings
and prints an "also available" hint if any exist — so the sliced layout
is self-announcing from a single repo URL.

```bash
larql pull chrishayuk/gemma-4-31b-it-vindex
# → progress bars per file, then:
#   Also available on HuggingFace:
#     --preset client   → hf://chrishayuk/gemma-4-31b-it-vindex-client
#     --preset attn     → hf://chrishayuk/gemma-4-31b-it-vindex-attn
#     --preset embed    → hf://chrishayuk/gemma-4-31b-it-vindex-embed
#     --preset server   → hf://chrishayuk/gemma-4-31b-it-vindex-server
#     --preset browse   → hf://chrishayuk/gemma-4-31b-it-vindex-browse
#   Use `larql pull <repo> --all-slices` to grab them all.
```

Requires `HF_TOKEN` or `~/.huggingface/token` only for private repos
and collections; public pulls work unauthenticated.
