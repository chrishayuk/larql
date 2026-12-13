# Execute a VINDEX3 artifact

**Class: CURRENT.** [Command inventory](../generated/current-facts.md).

Build the source checkout with the pinned Rust toolchain:

```bash
cargo build --release -p vindex-cli -p larql-cli
```

On Linux or Windows add `--no-default-features` to avoid the default Metal
backend. Examples below use a local Hugging Face checkpoint directory and
an admitted text component; replace the paths with your own.

```bash
vindex plan /path/to/checkpoint --json
vindex encode /path/to/checkpoint --output model.vindex3
vindex inspect model.vindex3 --json
vindex verify model.vindex3
larql vindex3 ops model.vindex3
larql vindex3 exec model.vindex3 --backend production --tokens 1,2,3 --generate 8
larql vindex3 observe model.vindex3 --backend production \
  --prompt "The capital of France is" --record run.jsonl
```

Cargo puts the binaries in its configured release target directory; add that
directory to PATH or invoke the binaries there. Token IDs are model-specific;
the numeric example demonstrates the interface, not a portable prompt.
`observe --prompt` uses the container's tokenizer. `plan` and `encode` also
accept `hf://org/repo@revision`; remote access and gated repositories require
the appropriate network access and credentials.

`vindex verify` checks the artifact against its recorded hashes. It does not
establish HF forward parity or behavioral fidelity of an approximate pack.
The source-versus-container verifier, layer comparisons, and representation
quality instruments answer those separate questions.

Opening resolves a component program and representation policy. Preparation
binds operands and a numerical realization; a `DecodeSession` advances
continuation state. `LogitsSession` lets generation and serving consume logits
without reconstructing a V2 `ModelWeights` object. Backend support and
representation compatibility are checked at their respective boundaries.

`exec` runs the representation its `--backend` asks for on that backend's
provider. Two overrides separate those choices: `--representation <ENCODING>`
asks for a stored representation the backend does not name, and
`--lowering <family/vN>` executes on another registered provider. `--plugin
<PATH>` loads codecs and providers this build does not ship; see
[Plugins](plugins.md). Lowered Metal backends refuse both overrides.

`--representation-source` says whether the runtime may manufacture a
representation at load (`auto`), must find it already stored (`stored`), or
must manufacture it even when a pack exists (`transient`). The `reference` and
`production` backends name no representation and default to `stored`: they
execute the container's bytes and quantise nothing. Every backend that names a
format (`production-q8`, `metal-mxfp4`, `metal-lowered`, …) defaults to
`auto`, so naming the format is the opt-in to quantising at load when no pack
is compiled. `larql run`, `larql bench`, `vindex3 observe`, the `vindex3
measure` reference arm and CPU serving (`larql serve`) follow the same rule.

> **Changed 2026-11.** `production` used to default to `auto`, under which its
> CPU size policy requantised every BF16 matrix whose BF16 bytes exceed the
> host's L2 cache to Q8 (block 64) at load. That traded a speed-up on those
> matrices (roughly 1.16x, measured on one M3 Max, Gemma 3 4B BF16 container,
> PR #778) for a lossy change of arithmetic that varied with the machine: on
> Gemma 3 4B it moved logits by up to 3.0 logprob against transformers f32,
> where the stored bytes agree within 6e-4 (PREC-DIAG-1, PR #778). To keep the
> requantising policy, pass `--representation-source auto`. The logit dump's
> `.meta.json` records the resolved `representation_source`, the number of
> tensors quantised at load (`runtime_quantised`) and the projection kernels
> that ran (`projection_plans`).

`larql bench model.vindex3 --backends cpu,metal` times the serving path's
prefill and decode with the same statistic as a VINDEX2 bench row; see the
[CLI reference](../cli.md#larql-bench). Its numbers describe the machine and
backend they ran on and do not establish behavioral fidelity.

Use `larql serve model.vindex3 --port 8080` for the server surface; build
`larql-server` as well. HTTP state and API behavior are detailed in the
[runtime guide](../vindex3-runtime.md). To inspect execution evidence, continue
with [observation](observation-and-intervention.md).

`larql run` also exposes exact continuation providers, CPU Gemma 3 image
prefixes and stateless CPU layer workers. See [inputs, continuation and
workers](runtime-followups.md) for commands, numerical tests and limitations.
