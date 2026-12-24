# LARQL

**A computational database and execution engine for mechanistic interpretability and model engineering.**

LARQL runs transformer models, and it lets you query, record, intervene on and
edit the computation while it runs. A model is stored once in **VINDEX3**, a
format that declares what the model computes as well as holding its weights.
The same container is what you run, serve, inspect and edit. **LQL** (Lazarus
Query Language) is the declarative surface over it, so an investigation is a
short script you can rerun and get the same numbers.

```bash
larql run   hf://Qwen/Qwen3-0.6B "What is the capital of France?"   # run it
larql serve Qwen3-0.6B --port 8080                                   # serve it (OpenAI-compatible)
larql lql   'USE "Qwen3-0.6B"; LENS "The capital of France is" PROBE (" Paris");'   # look inside it
```

LARQL can do what an inference engine does: run, chat, serve and benchmark.
What it adds is access to the computation:

- **Mechanistic interpretability.** Capture residuals, head outputs and cached
  K/V rows. Read attention per head. Run a logit lens. Make causal
  interventions at declared sites: zero a head, transplant a value or key row,
  replace the residual, or rewrite what an FFN reads or writes. Every
  intervention reports how many changes it declared and how many fired.
- **Information theory.** Report next-token log-probability in bits per
  position (`INFER … SCORE`), per layer through the lens (`LENS`), and over
  whole corpora (`larql shannon`, experimental).
- **Model engineering.** Edit stored weights as reversible patch overlays
  (`.vlp` files). Apply a patch, measure it, remove it and get the original
  numbers back. Then compile it into a new container and export GGUF. The base
  model is never modified.
- **Graph execution.** The executor runs the plan that the container declares.
  Parts of that plan can be replaced by other operators. The first, which is
  experimental, is a *fixed graph edge*: an attention head executed as a
  declared positional edge instead of a softmax.
- **VINDEX3.** One representation of the model's computation, with execution
  contracts that a backend either meets or refuses by name. See
  [What is VINDEX3?](docs/vindex3/what-is-vindex3.md).
- **Performance.** CPU and Metal backends. The optimisations in this release
  were each qualified for exactness against the unoptimised path (see
  [Performance](#performance)).
- **Engine reliability.** The engine checks graph integrity and binds state to
  the model that produced it. Edits are transactional, and random-sequence
  regression tests cover them (see [Reliability](#reliability)).

## Install

Download a prebuilt binary. You don't need a Rust toolchain.

```bash
# macOS (Apple Silicon)
curl -L https://github.com/chrishayuk/larql/releases/latest/download/larql-aarch64-apple-darwin.tar.gz | tar xz
sudo mv larql-aarch64-apple-darwin/larql* /usr/local/bin/

# Linux (x86_64). Needs the OpenBLAS runtime: sudo apt-get install -y libopenblas0
curl -L https://github.com/chrishayuk/larql/releases/latest/download/larql-x86_64-unknown-linux-gnu.tar.gz | tar xz
sudo mv larql-x86_64-unknown-linux-gnu/larql* /usr/local/bin/
```

Windows: download `larql-x86_64-pc-windows-msvc.zip` from the
[latest release](https://github.com/chrishayuk/larql/releases/latest).
Each archive contains `larql` and `larql-server` (used by `larql serve`).
GPU execution uses Metal on Apple Silicon. Linux and Windows builds run on the
CPU, and there is no CUDA backend.
Then run `larql doctor` to check the install, hardware, backends, caches and
Hugging Face access before the quick start.

<details>
<summary>Build from source instead</summary>

```bash
git clone https://github.com/chrishayuk/larql && cd larql
cargo build --release -p larql-cli -p larql-server   # Linux/Windows: add --no-default-features
export PATH="$PWD/target/release:$PATH"
```

The repository pins its Rust toolchain, so `cargo` picks the right version.
macOS builds use Metal; `--no-default-features` builds the portable CPU backend.
</details>

## Quick start

Full walkthrough with expected output: **[Getting started](docs/getting-started.md)**.

**1. Run a model.** Give `larql run` any supported Hugging Face model. The first
run converts it to VINDEX3 and caches it (Qwen3-0.6B is about 1.5 GB); later
runs start immediately, offline.

```console
$ larql run hf://Qwen/Qwen3-0.6B "What is the capital of France? Answer in one word. /no_think"
Qwen/Qwen3-0.6B is a Hugging Face checkpoint, not a vindex; planning a VINDEX3 encode (first run only)…
  ...
<think>

</think>

Paris
```

*Illustrative output, captured before v0.2.0.*

Prompts go through the model's chat template, so instruct models answer them.
Add `--raw` for plain text completion. `larql chat Qwen3-0.6B` starts an
interactive conversation. Or pull a ready-made VINDEX3 model:

```bash
larql pull granite-4.1-3b
larql run  granite-4.1-3b "Write a haiku about Rust."
```

`qwen3-0.6b`, `gemma-3-270m-it`, `gemma-3-1b-it`, `gemma-3-4b-it`,
`gemma-3-12b-it` and `gemma-4-12b-it` are ready to pull the same way, and so are
the base models `openai-gpt` (GPT-1) and `pythia-1b` ([registry](registry/index.json)).

**2. Serve it** over an OpenAI-compatible API:

```bash
larql serve Qwen3-0.6B --port 8080

curl http://localhost:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-0.6B","messages":[{"role":"user","content":"Write a haiku about Rust."}]}'
```

**3. Look inside it.** These commands take the same model name:

```console
$ larql lql 'USE "Qwen3-0.6B"; INFER "The capital of France is" TOP 3;'
   1.  Paris               (65.71%)  [id 12095]
   2.  located             (2.78%)  [id 7407]
   3.  the                 (2.35%)  [id 279]
```

*Captured on v0.6.0 (production CPU, Apple Silicon) and checked by [`scripts/doc_examples.py`](scripts/doc_examples.py).*

**At which layer does the model settle on "Paris"?** `observe` runs the prompt
and records what every layer writes. `--lens-tokens` adds a logit lens. At each
layer it reads the state through the model's own final norm and output head,
and it reports the token's rank among the 151,936 tokens in the vocabulary:

```console
$ larql vindex3 observe Qwen3-0.6B --prompt "The capital of France is" \
    --lens-tokens 12095 --record run.jsonl
  lens: 140 head passes; position 4 by depth (token: logp rank; then top-1):
    L  0 Ffn  12095 " Paris": -18.081 #11876  top 1172 " only"
  ...
    L 19 Ffn  12095 " Paris": -15.878 #1049  top 2130 "____"
    L 20 Ffn  12095 " Paris": -10.384 #43  top 2130 "____"
    L 21 Ffn  12095 " Paris": -4.359 #9  top 2130 "____"
    L 22 Ffn  12095 " Paris": -0.596 #1  top 12095 " Paris"
  ...
    L 27 Ffn  12095 " Paris": -0.420 #1  top 12095 " Paris"
```

*Captured on v0.6.0 (production CPU, Apple Silicon) and checked by [`scripts/doc_examples.py`](scripts/doc_examples.py).*

In that capture, "Paris" ranked below 1,000 through the first twenty of the
model's 28 layers, and reached the top over layers 20 to 22. `run.jsonl` holds every layer's write,
with its provenance and a receipt. You can analyse it yourself or load it into
the [Observatory](observatory/README.md). `LENS` is the same lens as an LQL
statement. `larql repl` opens an interactive LQL shell. `larql lql 'HELP;'`
prints every statement with its syntax, and `larql lql --help` explains how
several statements share one session and what the exit status means.

**4. Change it.** Write an edit to the stored weights as a `.vlp` patch, apply
it to a running session, and take it away again. The model on disk never
changes:

```console
$ larql lql 'USE "gemma-3-4b-it";
    BEGIN PATCH "edit.vlp";
    UPDATE WEIGHTS SET DELTA = 4.0 WHERE TENSOR = "20.mlp.down_proj.weight" AND ROW = 7 AND COL IN (0, 1, 2, 3);
    SAVE PATCH;'

$ larql lql 'USE "gemma-3-4b-it";
    INFER "The capital of France is" TOP 3;
    APPLY PATCH "edit.vlp";
    INFER "The capital of France is" TOP 3;
    REMOVE PATCH "edit.vlp";
    INFER "The capital of France is" TOP 3;'
   1.  Paris               (81.11%)  [id 9079]
   2.  a                   (2.31%)  [id 496]
   3. :                    (2.04%)  [id 236787]
Applied: edit.vlp (... 4 stored-weight edit(s), bound to this container ...)
   1.  Paris               (80.96%)  [id 9079]
   2.  a                   (2.29%)  [id 496]
   3.  the                 (1.92%)  [id 506]
Removed patch #1
   1.  Paris               (81.11%)  [id 9079]
   2.  a                   (2.31%)  [id 496]
   3. :                    (2.04%)  [id 236787]
```

*Illustrative output, captured on v0.3.0.*

Removing the patch restores the original predictions exactly. The four-weight
edit only illustrates the mechanism. It isn't meant to improve anything.

**A real edit, with its evidence.** Asked for a raw JSON object with "no code
fence", Gemma 3 4B IT wraps it in a ```` ```json ```` fence anyway. In
[examples/gemma-json-neuron](examples/gemma-json-neuron/README.md), an AI agent
working through LQL repurposed one feed-forward neuron (7,676 stored weights, no
training). The edited model answers with raw JSON when asked to, and still fences
it when a code block is requested. The patch was then scored on 48 prompts that
were sealed before the run:

| Sealed prompts | Unedited | With the patch |
| --- | --- | --- |
| Asking for raw JSON (24) | 3 pass | 16 pass |
| Asking for fenced JSON or a code block (24) | | every reply byte-identical to the unedited model |

After compiling and exporting to GGUF, llama.cpp produced the same tokens as
LARQL on 53 of the 54 prompts. The patch doesn't fix every prompt: 8 of the 24
still fail. The example's README has the patch, the commands to reproduce it,
and its limits.

Then make it permanent: compile the patch into a new container and export that
as GGUF for llama.cpp or Ollama.

```bash
larql lql 'USE "gemma-3-4b-it"; APPLY PATCH "edit.vlp"; COMPILE CURRENT INTO VINDEX "gemma-edited.vindex3";'
larql convert vindex-to-gguf gemma-edited.vindex3 gemma-edited.gguf --text-only
```

`CAPTURE` and `EXPORT WEIGHT` write activations, logits and weights to NumPy
files. `larql lql 'HELP CAPTURE;'` and the [LQL guide](docs/lql-guide.md) have
the details.

## An investigation in LQL: GPT-2 small

The examples below use GPT-2 small, whose circuits are well studied. Each one
reproduces numbers that the ignored GPT-2 tests in
[`crates/larql-lql/tests/attention/gpt2.rs`](crates/larql-lql/tests/attention/gpt2.rs)
pin against `larql vindex3 observe`. Encode the model once (about 500 MB):

```bash
larql vindex3 encode hf://openai-community/gpt2 --output gpt2.vindex3
```

**Induction heads, and what they read.** The prompt is a list of words, then the
start of the same list again, so GPT-2 predicts " snake". Capture the value rows
the five induction heads cache at position 5 of a run where that word is " red",
and put them into the original run:

```bash
larql lql 'USE "gpt2.vindex3";
  LET snake = "<|endoftext|> honey tiger milk silver snake glass rice mango honey tiger milk silver";
  LET red   = "<|endoftext|> honey tiger milk silver red glass rice mango honey tiger milk silver";
  ATTENTION snake HEAD L5H5 TOP 4;
  CAPTURE VALUES FROM red AT POSITION 5 HEADS (L5H5, L5H1, L6H9, L7H10, L7H2) AS red_values;
  INFER snake PROBE (" snake", " red") WATCH L5H5 GENERATE 3;
  INFER snake PROBE (" snake", " red") WATCH L5H5 GENERATE 3 WITH VALUES red_values;'
```

Without the intervention, p(" snake") is 0.967 and GPT-2 continues
" snake glass rice". With the five value rows transplanted, p(" snake") falls to
0.018, p(" red") rises to 0.214, and it continues " red wine white", although
"red" is nowhere in the prompt. L5H5's attention weights don't move (0.688 on
" snake" in both runs): the intervention changes what the head reads, not where
it looks.

**Previous-token head, residual stream and lens.** Two prompts differ in one
token: "named" and "called".

```bash
larql lql 'USE "gpt2.vindex3";
  LET named  = "<|endoftext|> The girl named Lily had a red ball, and every day the girl named";
  LET called = "<|endoftext|> The girl called Lily had a red ball, and every day the girl named";
  PREVIOUS TOKEN named AT POSITION 4 TOP 3;
  COMPARE RESIDUAL named, called AT POSITION 4 LAYERS (0, 4) SITES (post_attention, residual);
  LENS named LAYERS (0, 5, 11) PROBE (" Lily");
  INFER named PROBE (" Lily") WATCH L5H5;
  INFER named PROBE (" Lily") WATCH L5H5 WITH ZERO HEAD L4H11 AT POSITION 4;'
```

`PREVIOUS TOKEN` finds L4H11 putting all its weight (1.000) on the previous
token. `COMPARE RESIDUAL` prints cosine, both norms and the norm of the
difference per layer and site. `LENS` shows " Lily" rising from rank 5,650 at
layer 0 to rank 1 at layer 11 at the last position. Zeroing L4H11's output at
"Lily" lowers p(" Lily") to 0.687, and it lowers L5H5's weight on "Lily" to
0.640.

**Prediction cost in bits, and a head replaced by a graph edge.** `SCORE` keeps
the log-probability of every next token in the prompt and prints their mean in
bits. `WITH EDGE` executes L4H11 as a fixed edge to position *p − 1*. Its query
rows, its key rows and its attention scores are not computed, and the run
reports what was skipped. Compare the two scores:

```bash
larql lql 'USE "gpt2.vindex3";
  LET named = "<|endoftext|> The girl named Lily had a red ball, and every day the girl named";
  INFER named SCORE;
  INFER named SCORE WITH EDGE HEAD L4H11 OFFSET 1;'
```

A fixed edge approximates the dense head. It isn't equivalent: it reproduces
the head only as well as the head's own attention matches the edge (evidence and
limits: [#924](https://github.com/chrishayuk/larql/pull/924)).

**Machine-readable records.** `larql lql --json` prints one JSON line per
statement. `INFER`, `COMPARE RESIDUAL`, `PREVIOUS TOKEN` and `LENS` carry
their numbers at full precision, so a harness can pin them bit for bit:

```bash
larql lql --json 'USE "gpt2.vindex3";
  LET named = "<|endoftext|> The girl named Lily had a red ball, and every day the girl named";
  LENS named AT POSITION 4 LAYERS (0, 5, 11) PROBE (" Lily");'
```

The statements also cover residual capture and patching (`CAPTURE RESIDUAL`,
`WITH RESIDUAL`), head-output transplants (`CAPTURE HEAD OUTPUT`,
`WITH OUTPUT`), key-row transplants (`CAPTURE KEYS`, `WITH KEYS`) and
site interventions with value expressions:

```sql
INFER named PROBE (" Lily") WITH SITE ffn.write LAYER 0 ZERO;
INFER named PROBE (" Lily") WITH SITE ffn.input LAYER 1 FROM attention.input LAYER 1;
```

Every number quoted in this section was reproduced on the v0.6.0 release build by [`scripts/doc_examples.py`](scripts/doc_examples.py). The script runs each documented example in its own process, checks every statement's own record, and compares the results with values pinned in [`scripts/doc_examples.json`](scripts/doc_examples.json), together with the model revision and the backend. Every example checks its own model identity: a pinned revision, the digest of the encoded container, or the pinned snapshot path. A qualification run refuses a binary that does not declare its build commit (`--commit <sha>` pins it), and an empty selection of examples fails. Run it against your own build with `python3 scripts/doc_examples.py --larql target/release/larql --workdir <dir>`.

`EXPORT CAPTURE` writes the same files that `larql vindex3 observe --intervene`
reads, so a finding made in the REPL can be rerun from the CLI.
[`examples/gpt2-interventions`](examples/gpt2-interventions/) is the same value
and key experiment as a script with pinned output. Statement design:
[attention](crates/larql-lql/docs/attention-statements.md),
[residual](crates/larql-lql/docs/residual-statements.md),
[sites](crates/larql-lql/docs/site-interventions.md).

## GPT-1 and Pythia: watching induction arrive with scale

[GPT-1](https://huggingface.co/larql/openai-gpt) and four sizes of Pythia
([70M](https://huggingface.co/larql/pythia-70m),
[160M](https://huggingface.co/larql/pythia-160m),
[410M](https://huggingface.co/larql/pythia-410m),
[1B](https://huggingface.co/larql/pythia-1b)) are hosted as VINDEX3 containers.
They are base models: they continue text and don't answer questions.
The other hosted models, including Gemma, Llama 3.2, Qwen and SmolLM2, are at
[huggingface.co/larql](https://huggingface.co/larql/models).

```bash
larql run hf://larql/pythia-160m "The capital of France is" --max-tokens 6
```

`INDUCTION` shows a model a block of tokens twice and reports how well it
predicts the second copy, and which heads look back to the first:

```bash
larql lql 'USE "hf://larql/pythia-160m";
  LET repeat = TOKENS (30390,4251,32095,17649,7168,12843,38658,2732,10107,27207,13314,3691,10570,36026,4111,1435,7764,23061,23532,35254,28756,3032,14526,8979,1859,30390,4251,32095,17649,7168,12843,38658,2732,10107,27207,13314,3691,10570,36026,4111,1435,7764,23061,23532,35254,28756,3032,14526,8979,1859);
  INDUCTION repeat TOP 3;'
```

| Model | p(next token), first copy | p(next token), second copy | Strongest induction head |
|---|---|---|---|
| GPT-1 | 1.5e-06 | 2.2e-04 | L8H8, 0.421 |
| Pythia 70M | 1.4e-06 | 5.2e-03 | L3H6, 0.774 |
| Pythia 160M | 2.9e-06 | 0.35 | L4H6, 0.952 |
| Pythia 410M | 3.0e-06 | 0.60 | L8H6, 0.975 |
| Pythia 1B | 3.9e-06 | 0.76 | L4H4, 0.913 |

This is one prompt, chosen to show the statement. It isn't a benchmark, and the
same ids are different text in GPT-1's vocabulary. The other statements above
work on these models too. They run on the CPU by default, and on a
Mac's GPU with `larql run --metal`. The lower-level
`larql vindex3 exec --backend metal-lowered-f16` is faster and takes token ids;
plain `metal-lowered` is not accurate enough for them. How closely each one
matches Hugging Face is in [model qualification](docs/model-qualification.md)
and the [admission record](docs/gpt1-gptneox-admission.md).

## What is production, experimental and research

**Production** means merged, in the release binaries, tested, and documented
with its limits. **Experimental** means it works and is tested, but its meaning
or scope may still change, or it has known side effects. **Research** means it
is not a capability of this release.

| | |
|---|---|
| **Production** | `run`, `chat`, `serve` (OpenAI-compatible), `pull`, `bench`, `doctor` on VINDEX3; admission that refuses an unsupported model after reading only headers |
| | LQL inspection: `INFER`, `STATS`, `SHOW LAYERS / COMPONENTS / REPRESENTATIONS / TENSORS / PROVENANCE`, `EXPORT WEIGHT`, `CAPTURE … TO "<file>.npy"` |
| | LQL attention and residual analysis and interventions on VINDEX3: `ATTENTION`, `INDUCTION`, `PREVIOUS TOKEN`, `LENS`, `COMPARE RESIDUAL`, `CAPTURE VALUES / KEYS / HEAD OUTPUT / RESIDUAL / SITE`, `INFER … PROBE / WATCH / SCORE / WITH …`, `--json` |
| | `larql vindex3 observe`: run records, logit lens, per-head observation, declared interventions ([scope](docs/vindex3/observation-and-intervention.md)) |
| | Stored-weight patches: `UPDATE WEIGHTS`, `REMOVE DIRECTION`, `ADD LOW RANK`, `BEGIN / SAVE / APPLY / REMOVE PATCH`, `COMPILE CURRENT INTO VINDEX`, GGUF export |
| | Representations: `represent`, `token-bank`, `measure` ([scope](docs/vindex3/representation.md)) |
| **Experimental** | Fixed graph edges (`WITH EDGE`): approximate by design; the production backend only, and the reference and Metal backends refuse them; skipped K rows still take cache space ([#924](https://github.com/chrishayuk/larql/pull/924)) |
| | Knowledge edits (`INSERT INTO EDGES`): change the targeted answer, but can take over unrelated prompts. `DELETE` on VINDEX3 hides a slot from browsing while `INFER` still computes it; the fix is approved and not yet implemented ([delete semantics](docs/delete-semantics.md)) |
| | `larql shannon` corpus scoring and arithmetic coding: runs the dense forward pass over Hugging Face checkpoints, not over VINDEX3 containers |
| | Rust/Python hook API (capture, ablation, steering, patching) on the dense forward pass over Hugging Face checkpoints and VINDEX2 `.vindex` files, not VINDEX3 ([mech-interp surface](docs/mech-interp.md)) |
| | Multimodal (`run --image`), layer and FFN workers ([status](docs/vindex3/status.md)) |
| | Resident LQL execution: `larql lql --resident-memory <BYTES>` keeps a container's prepared weights between statements, within that budget; off by default ([#955](https://github.com/chrishayuk/larql/pull/955)) |
| **Research** | Not capabilities of this release: incremental reuse of unedited computation, batched Shannon scoring, QLM interoperability, adaptive sparse execution, hybrid models. See the [hardening inventory](docs/engine-hardening-inventory.md) and the [research record](docs/README.md#formats-specs-and-research-records) |

VINDEX2 `.vindex` files still open, run, serve, patch and compile. New work uses
VINDEX3, and the [consolidation plan](docs/vindex2-retirement.md) lists what
still depends on VINDEX2.

## Performance

Each optimisation below was qualified for exactness against the unoptimised path
before it merged. A speedup is quoted only where it was measured, and only for
what was measured.

- **Metal prompt loop runs the output head once** ([#927](https://github.com/chrishayuk/larql/pull/927)).
  The prompt's logits are bit-identical to the old path in 60 of 60 runs over
  five models. Prompt time fell by 7–16% for 200-token NVFP4 prompts on the
  lowered Metal backends. Decode was not timed. Because `larql bench` prefill
  figures now time the cheaper prompt, don't compare them with older runs.
- **Prefill skips the final layer's unread rows** ([#925](https://github.com/chrishayuk/larql/pull/925)).
  This removes unread work and doesn't approximate anything. Logits and every
  stored K/V row are bit-identical across the fixture architectures. No speedup
  is claimed.
- **`INFER … GENERATE` loads the model once** ([#926](https://github.com/chrishayuk/larql/pull/926)).
  This halves the operand reads per generating statement, and the output is
  identical.

Metal kernels, dispatch policy and the measurement protocol are documented in
the [Metal crate README](crates/larql-compute-metal/README.md).

## Reliability

- **Graph integrity.** New containers record a digest of their system graph.
  Inspection, verification and execution refuse a graph that doesn't match it,
  and `larql verify` reports an older container's graph as not covered
  ([#944](https://github.com/chrishayuk/larql/pull/944),
  [format spec](crates/larql-vindex/docs/vindex3-format-spec.md)).
- **Continuation identity.** Saved K/V state resumes only on the loaded weights
  that produced it ([#945](https://github.com/chrishayuk/larql/pull/945)).
  A server session's edits stay with the model it is bound to
  ([#931](https://github.com/chrishayuk/larql/pull/931)).
- **Transactional state.** A failed step or prefill restores the decode state
  or marks it unusable. A caller can't continue from a state that matches no
  position ([#929](https://github.com/chrishayuk/larql/pull/929)).
  `APPLY PATCH` stages all of a patch's operations or none of them.
- **Regression testing.** Random sequences of edits, failures and inference
  must match a clean session bit for bit
  ([`weight_patch_lql/sequences.rs`](crates/larql-lql/tests/weight_patch_lql/sequences.rs)).
  Random sequences of prefills, steps and blocks must match a recomputation from
  the first token.

[Engine hardening inventory](docs/engine-hardening-inventory.md) records what
the engine guarantees and what is still open.

```bash
larql verify gpt2.vindex3     # re-hash every segment and check the graph digest
```

## What you can do

| I want to… | Start here |
|---|---|
| Run or chat with a model | [Getting started](docs/getting-started.md) |
| Serve a model to an app or agent | [Serving](docs/getting-started.md#3-serve-it) · [runtime/API reference](docs/vindex3-runtime.md) |
| Query a model with LQL | [LQL guide](docs/lql-guide.md) · `larql lql 'HELP;'` |
| Analyse attention, the residual stream and interventions | [GPT-2 investigation](#an-investigation-in-lql-gpt-2-small) · [mech-interp surface](docs/mech-interp.md) |
| See what happens inside during a run | [Observation and intervention](docs/vindex3/observation-and-intervention.md) |
| Shrink a model (4-bit etc.) and measure the cost | [Representation](docs/vindex3/representation.md) |
| Edit a model's weights, live, and export the result to GGUF | [Quick start, step 4](#quick-start) · [worked example](examples/gemma-json-neuron/README.md) · [LQL guide](docs/lql-guide.md) |
| Edit what a model knows | [LQL guide: knowledge edits](docs/lql-guide.md) (experimental) |
| Use it from Python | [Python bindings](crates/larql-python/README.md) |
| Understand the format | [What is VINDEX3?](docs/vindex3/what-is-vindex3.md) · [vindex3.org](https://vindex3.org) |
| Check what works today | [Status](docs/vindex3/status.md) · [generated facts](docs/generated/current-facts.md) |

New to the vocabulary? See the [glossary](docs/glossary.md).

## Which models work?

LARQL checks every part of a model against what it knows how to run before
it downloads the weights. If something is missing, `larql run` refuses after
reading only the file headers, and lists exactly what is missing. It doesn't
produce something that runs wrong.

Models run end to end so far include Qwen3, Gemma 3, Gemma 4, Granite 4.1,
GPT-1, GPT-2, GPT-Neo and Pythia on the CPU. Qwen3 and Gemma 3 also run on the lowered Metal
backends, and so do GPT-OSS-20B, Llama 3.2 1B, GPT-1, GPT-2 and Pythia. [Model
qualification](docs/model-qualification.md) records the measured error of each
checkpoint on each backend. Which backends have evidence for which architecture family is in
the [supported architectures and backends](docs/vindex3/status.md#supported-architectures-and-backends)
table. [Getting started](docs/getting-started.md#which-models-work) lists the
models that guide was checked with.

## Contributing

Start with [CONTRIBUTING.md](CONTRIBUTING.md). It covers setup, where things
live, a first-change walkthrough and the checks to run before a pull request.
[AGENTS.md](AGENTS.md) is the detailed workspace reference, and the
[stack architecture](docs/architecture-stack.md) maps every crate. The
[documentation index](docs/README.md) leads to specifications, design records
and research results.

## License

See [LICENSE](LICENSE).
