# Getting started

This guide takes you from nothing to a running, served and inspected model in
about ten minutes. Most of that is downloading the model. Every command
below was run on an Apple Silicon Mac. The outputs are illustrative: each block
says which release it was captured on, and numbers can differ slightly between
releases, backends and machines.

You need:

- macOS (Apple Silicon), Linux (x86_64) or Windows (x86_64)
- About 3 GB of free disk space and 4 GB of RAM for the starter model
- An internet connection to Hugging Face

## 1. Install

```bash
# macOS (Apple Silicon)
curl -L https://github.com/chrishayuk/larql/releases/latest/download/larql-aarch64-apple-darwin.tar.gz | tar xz
sudo mv larql-aarch64-apple-darwin/larql* /usr/local/bin/

# Linux (x86_64). Needs the OpenBLAS runtime: sudo apt-get install -y libopenblas0
curl -L https://github.com/chrishayuk/larql/releases/latest/download/larql-x86_64-unknown-linux-gnu.tar.gz | tar xz
sudo mv larql-x86_64-unknown-linux-gnu/larql* /usr/local/bin/
```

On Windows, download `larql-x86_64-pc-windows-msvc.zip` from the
[latest release](https://github.com/chrishayuk/larql/releases/latest) and put
both executables on your `PATH`.

Check it worked:

```console
$ larql --version
larql <version> (commit <commit>, aarch64-apple-darwin)
```

The line names the release, the commit it was built from and the target, so a
run can record exactly which binary produced it.

`larql doctor` goes further: it checks your hardware, `larql-server`, disk
space and Hugging Face access against what this guide needs.

To build from source instead, see the [README](../README.md#install).

## 2. Run a model

Give `larql run` a Hugging Face model and a prompt:

```console
$ larql run hf://Qwen/Qwen3-0.6B "What is the capital of France? Answer in one word. /no_think"
Qwen/Qwen3-0.6B is a Hugging Face checkpoint, not a vindex; planning a VINDEX3 encode (first run only)…
  commit c1899de289a04d12100db370d81485cdf75e47ca
  staged 11.47 MB of headers and metadata; planning…
  plan admissible for text generation; fetching tensor payloads…
  fetched 1.50 GB (1.40 GiB) of 1.50 GB (1.40 GiB) declared across 311 tensor(s)
  encoded 4 representation(s), 1.50 GB (1.40 GiB) payload
  cached at ~/.cache/larql/encoded/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca
  next time `larql run Qwen3-0.6B` runs it with no encode
<think>

</think>

Paris
```

*Illustrative output, captured before v0.2.0.*

The first run checks the model, downloads it and converts it to VINDEX3,
LARQL's model format (a few minutes for this 1.5 GB model). From then on it
starts immediately and works offline, under its short name:

```bash
larql run Qwen3-0.6B "Write a haiku about Rust. /no_think"
larql chat Qwen3-0.6B        # interactive; remembers the conversation
```

(`/no_think` is a Qwen3 convention that skips its reasoning step.)

Prompts go through the model's own chat template, so instruct models answer
them. For plain text completion, add `--raw`:

```console
$ larql run Qwen3-0.6B "The capital of France is" -n 12 --raw
 Paris. The capital of Italy is Rome. The capital of
```

*Illustrative output, captured before v0.2.0.*

`-n` sets how many tokens to generate.

**Or pull a ready-made model.** Some models are published already converted,
so there's nothing to encode:

```bash
larql pull granite-4.1-3b       # 6.8 GB
larql run  granite-4.1-3b "Write a haiku about Rust."
```

The ready-made models are `openai-gpt` (0.5 GB; GPT-1, a base model that continues
text), `gemma-3-270m-it` (0.5 GB), `qwen3-0.6b` (1.5 GB),
`gemma-3-1b-it` (2.0 GB), `pythia-1b` (2.0 GB; another base model),
`granite-4.1-3b` (6.8 GB), `gemma-3-4b-it` (8.6 GB), `gemma-3-12b-it` (24.4 GB)
and `gemma-4-12b-it` (24.0 GB). Each was checked against Hugging Face transformers on the same checkpoint; the model card on
Hugging Face (`larql/<name>`) records the comparison. `gemma-3-270m-it` was
checked against an audited float64 transformers reference
(`hf-f64-accuracy/1`); its card also reports the failed bf16 comparison and
why. `qwen3-0.6b` passed `hf-f64-accuracy/2` as a prospective measurement with
a post-run reporting repair, and failed the original v1 criterion; its card
gives both. `gemma-3-1b-it` failed `hf-f64-accuracy/1` at one position and
passed `hf-f64-accuracy/2` retrospectively (the v2 rule was adopted after that
failure); its card says so and does not present the two as equivalent.
`openai-gpt` and `pythia-1b` passed `hf-f64-accuracy/2` as prospective
measurements, and the v1 criterion too. The other hosted Pythia models failed v2
and are not in the registry ([results](hf-f64-accuracy-gpt1-pythia.md)).

**Manage your models:**

```console
$ larql list
SOURCE    MODEL                 GEN   SIZE (MB)   LAYERS    HIDDEN  STATUS
encoded   Qwen/Qwen3-0.6B       v3       1514.7       28      1024  ready
hf        larql/granite-4.1-3b  v3       6812.9       40      2560  ready

$ larql show Qwen3-0.6B         # details, including where it lives on disk
$ larql rm Qwen3-0.6B           # delete it
```

*Illustrative output, captured before v0.2.0.*

## 3. Serve it

`larql serve` starts an HTTP server with OpenAI-compatible endpoints, so
existing clients and SDKs can use it.

```bash
larql serve Qwen3-0.6B --port 8080
```

In another terminal:

```console
$ curl -s http://localhost:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"Write a haiku about Rust. /no_think"}]}'
{"choices":[{"message":{"role":"assistant","content":"<think>\n\n</think>\n\nRust's flame ignites the dark,  \nA scar on the edge of the sky.  \nThe world burns, but it stays."},"finish_reason":"stop", ...}], ...}
```

*Illustrative output, captured before v0.2.0.*

`"model"` accepts the name you served it under or the model's own ID, and can
be left out when one model is loaded.

| Endpoint | What it does |
|---|---|
| `GET /v1/models` | The loaded model, its `id` and any `aliases` |
| `POST /v1/completions` | Plain text completion |
| `POST /v1/chat/completions` | Chat, with the model's chat template applied |
| `GET /swagger-ui` | Interactive API documentation |

The [runtime guide](vindex3-runtime.md) covers the full API, multi-model
serving and sessions.

## 4. Benchmark it

```bash
larql bench Qwen3-0.6B
```

It prints one row per backend: prefill time, mean and median step time,
tokens per second and the number of steps. Numbers depend on your machine and
backend. On the lowered Metal backends the prefill figure now times a prompt
that runs the output head only once
([#927](https://github.com/chrishayuk/larql/pull/927)), so don't compare it
with figures from earlier releases. The [CLI guide](cli.md#larql-bench) covers
backends and options.

## 5. Look inside

This is where LARQL differs from other runtimes. A VINDEX3 file describes the
model's structure as well as storing its weights, so you can query it. These
commands take the same model name as `larql run`, and they only look at models
already on your machine; they never download one.

**Ask for the model's next-token probabilities** with LQL, LARQL's query
language:

```console
$ larql lql 'USE "Qwen3-0.6B"; INFER "The capital of France is" TOP 5;'
Predictions (VINDEX3 program):
   1.  Paris               (65.71%)  [id 12095]
   2.  located             (2.78%)  [id 7407]
   3.  the                 (2.35%)  [id 279]
   4. ...                  (1.57%)  [id 1112]
   5.  ____                (1.38%)  [id 30743]
```

*Captured on v0.6.0 (production CPU, Apple Silicon) and checked by [`scripts/doc_examples.py`](../scripts/doc_examples.py).*

**Look at its structure:**

```console
$ larql lql 'USE "Qwen3-0.6B"; STATS;'
Model:           Qwen3-0.6B (VINDEX3)
Layers:          28
Attention:       0 sliding / 28 full (windows from the plan)
Continuation:    KV rows (kv_dim 1024), growing with the prefix
...
```

*Illustrative output, captured before v0.2.0.*

`SHOW LAYERS;` lists each layer's attention shape. `larql repl` opens an
interactive shell so you don't need to retype `USE` each time.

**Follow a prediction through the layers.** `LENS` reads the residual stream
after each layer through the model's own final norm and output head, and gives
each `PROBE` token's probability and rank:

```bash
larql lql 'USE "Qwen3-0.6B"; LENS "The capital of France is" LAYERS (0, 19, 20, 21, 22, 27) PROBE (" Paris");'
```

On v0.6.0, " Paris" stayed below rank 1,000 until layer 20 and was the top
token from layer 22. The last layer's row is the run's own prediction. Add `--json`
(`larql lql --json '…'`) for one JSON record per statement, with the numbers at
full precision.

**Record a run.** `observe` runs a prompt and writes down what every layer
wrote into the model's internal state, along with the final prediction:

```console
$ larql vindex3 observe Qwen3-0.6B --backend production \
    --prompt "The capital of France is" --record run.jsonl
  ...
  final position, top 10:
       12095  logp -0.4202 " Paris"
        7407  logp -3.5819 " located"
         279  logp -3.7498 " the"
  ...
```

*Captured on v0.6.0 (production CPU, Apple Silicon) and checked by [`scripts/doc_examples.py`](../scripts/doc_examples.py).*

`run.jsonl` is a self-describing record you can analyse yourself or load into
the [Observatory](../observatory/README.md). Add `--lens-tokens 12095` to put
the logit lens for " Paris" on the record and the terminal.
[Observation and intervention](vindex3/observation-and-intervention.md)
explains what the record contains and what it can and can't tell you.

## 6. Where next

| To… | Read |
|---|---|
| Learn LQL properly | [LQL guide](lql-guide.md) |
| Analyse attention heads, the residual stream and interventions | [README: an investigation in LQL](../README.md#an-investigation-in-lql-gpt-2-small) · [mech-interp surface](mech-interp.md) |
| See what is production, experimental and research | [README](../README.md#what-is-production-experimental-and-research) |
| Shrink the model to 4-bit and measure the quality cost | [Representation](vindex3/representation.md) |
| Edit what the model knows (experimental) | [LQL guide](lql-guide.md) — see the note below |
| Understand the file format | [What is VINDEX3?](vindex3/what-is-vindex3.md) |
| Look up a term | [Glossary](glossary.md) |

> **Knowledge edits are experimental.** `INSERT INTO EDGES` in a patch session
> does change the answer for the prompt you target, and the base model file is
> never modified. But today the edit can also take over *unrelated* prompts.
> Always check a control prompt before trusting an edit. On VINDEX3,
> `DELETE FROM EDGES` hides a slot from `SELECT` and `DESCRIBE` while `INFER`
> still computes it; see [delete semantics](delete-semantics.md).

## Which models work?

`larql run hf://…` checks every part of the model against what it knows how
to run *before* downloading the weights. It only needs the parts used for
text generation; if one is missing, it refuses after reading the file
headers and lists what is unsupported:

```console
$ larql run hf://microsoft/Phi-4-mini-instruct "hi"
...
Error: cannot run hf://microsoft/Phi-4-mini-instruct@cfbefacb…: LARQL does not yet represent everything text generation needs (10 blocking finding(s)); only headers were read
  - [unrepresented] target: architecture_family — `phi3` matches no registered family, …
```

`larql run` executes on the `production` CPU backend unless you pass
`--metal`, so every **runs** row below names the backend it was run on. Results
first recorded on 2026-11-06, with later rows dated:

| Model | Status | Backend |
|---|---|---|
| `Qwen/Qwen3-0.6B` | **runs**: everything in this guide | `production` (CPU) via `larql run` |
| `google/gemma-3-4b-it` (gated) | **runs** via `larql run hf://` (8.6 GB) | `production` (CPU) |
| `granite-4.1-3b` (registry) | **runs** via `larql pull` | `production` (CPU) |
| `gemma-3-4b-it`, `gemma-3-12b-it`, `gemma-4-12b-it` (registry) | **runs** via `larql pull` (2026-11-07) | `production` (CPU) |
| `gemma-3-270m-it` (registry) | **runs** via `larql pull` (2026-11-16) | `production` (CPU) |
| `qwen3-0.6b` (registry) | **runs** via `larql pull` (2026-11-20) | `production` (CPU) |
| `gemma-3-1b-it` (registry) | **runs** via `larql pull` (2026-11-21) | `production` (CPU) |
| `openai-gpt`, `pythia-1b` (registry; base models) | **runs** via `larql pull` (2026-12-24), and on Metal with `--metal` ([measurements](model-qualification.md)) | `production` (CPU) |
| `hf://larql/pythia-70m`, `-160m`, `-410m` (hosted containers; base models) | **runs** (2026-12-24), and on Metal with `--metal` ([measurements](model-qualification.md)) | `production` (CPU) |
| `openai/gpt-oss-20b` | **runs** on the lowered Metal backends, measured with `larql bench` ([head-fid-2](head-fid-2.md)); a `larql run hf://` encode is not recorded here | `metal-lowered`, `metal-lowered-f16` |
| `hf://larql/llama-3.2-1b`, `-3b`, and their `-instruct` versions (hosted containers) | **runs** (2026-12-24), and on Metal with `--metal` ([measurements](model-qualification.md)); on 1B, lowered Metal prompt logits are also bit-identical to the control ([#927](https://github.com/chrishayuk/larql/pull/927)) | `production` (CPU) |
| `hf://larql/gemma-1.1-2b-it`, `gemma-2-2b`, `gemma-2-2b-it`, `gemma-3-270m`, `gemma-3-1b-pt` (hosted containers) | **runs** (2026-12-24), and on Metal with `--metal` ([measurements](model-qualification.md)) | `production` (CPU) |
| `hf://larql/gpt2-medium`, `gpt2-large`, `gpt2-xl`, `tinystories-33m` (hosted containers; base models) | **runs** (2026-12-24), and from v0.8.0 on Metal with `--metal`; Metal rounds their weights to f16 ([measurements](model-qualification.md)) | `production` (CPU) |
| `hf://larql/smollm2-135m`, `-360m`, `-1.7b`, `-135m-instruct`, `-360m-instruct`, `olmo-2-0425-1b`, `tinyllama-1.1b-chat-v1.0` (hosted containers) | **runs** (2026-12-24), and on Metal with `--metal` ([measurements](model-qualification.md)) | `production` (CPU) |
| `hf://larql/qwen3.5-0.8b`, `qwen3.5-2b` (hosted containers; need v0.8.0) | **runs** (2026-12-24); Metal is refused | `production` (CPU) |
| `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B`, `Qwen/Qwen2.5-1.5B-Instruct` | admitted, not yet run end to end | — |
| `mistralai/Mistral-7B-Instruct-v0.3` | admitted, not yet run end to end | — |
| `HuggingFaceTB/SmolLM2-1.7B-Instruct` | admitted (its 135M and 360M siblings are [measured](model-qualification.md)), not yet run end to end | — |
| `microsoft/Phi-4-mini-instruct` | **refused** | — |

This table covers the models this guide was checked with. For every recognised
architecture family, and which CPU and Metal backends have evidence for it, see
[Supported architectures and backends](vindex3/status.md#supported-architectures-and-backends).

Gated models (Llama, Gemma) need a Hugging Face token: run
`hf auth login` or set `HF_TOKEN`.

`larql vindex3 plan hf://<model> --capability text-generation` prints the full
analysis as JSON and judges it the way `run` does; the last line is the
verdict. Without `--capability` it judges the *whole* model, including parts
text generation doesn't use (Gemma 3's vision tower, for example), so it can
refuse a model that `run` accepts. The [status page](vindex3/status.md#supported-architectures-and-backends)
records supported architectures and backends in more depth.

## Troubleshooting

**Run `larql doctor` first.** It checks the install, the hardware, the
backends, `larql-server`, the caches, disk space and Hugging Face access, and
prints a one-line fix for anything wrong (`--offline` skips the network
checks):

```console
$ larql doctor
LARQL
  ✓ larql           <version> for aarch64-apple-darwin (Metal + CPU build)
...
Ready for the quick start. No problems found.
```

*Illustrative output, captured on v0.2.1.*

**`system_graph.json is schema v5, this build reads v6 — re-encode the container`**
The file was written by an older LARQL. Encode it again from the source model
with `larql vindex3 encode`.

**`no cached vindex matches <name>`**
The short name isn't known yet. Run `larql list` to see what is, use the full
`hf://org/name` form the first time, or `larql link <dir>` to add a model
directory you encoded yourself. You can always pass a directory path instead
of a name.

**`STATUS unusable` in `larql list`**
The model can't be opened by this build; the note under the table says why.
An `incomplete download` names the `larql pull` that finishes it; otherwise
`larql rm` it and run it again.

**`cannot run hf://…: LARQL does not yet represent everything text generation needs`**
The model uses something LARQL doesn't support yet; each finding is listed.
Nothing large was downloaded.

**Picking up a newer version of a model**
A converted model is cached at the revision it was first run at, and `run`
never checks for a newer one. `larql pull <name>` (or `larql pull
hf://org/name`) asks the hub: if the revision moved it converts the new
version and removes the old one, otherwise it says `already up to date`.

**Older `.vindex` (VINDEX2) files**
These still open with `run`, `serve` and LQL. New work should use VINDEX3.
[What still depends on VINDEX2](vindex2-retirement.md) lists the gaps and the
consolidation plan.
