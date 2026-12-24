# Model qualification

What has been measured on each base-model checkpoint, and the record behind it.
The records are the JSON files in [`model-qualification/`](model-qualification/),
one per checkpoint revision. `scripts/model_qualification.py` writes them and
`scripts/model_matrix.py` renders the table below from them.

## How to read it

- A number is the largest absolute log-probability difference from the Hugging
  Face forward, over the whole vocabulary and every position. The bracket gives
  the longest prompt tested.
- `reference` is held to 1e-3. Every other arm is held to 5e-2. On all of them
  the top token must also match wherever Hugging Face separates its first two
  choices. "Over its gate" means the number is measured and too large.
- "Refused" means LARQL declined by name instead of computing something else.
- "-" means not measured. It does not mean the checkpoint fails.
- Each record names the Hugging Face precision it was compared with. Records
  written before the driver moved to float64 used f32, and leave "HF f32" empty.

## Results

| Checkpoint | HF f32 | Reference | Production (CPU) | Metal (interpreter) | Metal (lowered f16) | Tokens | Attention, lens | Transplant | Head ablation | Edge patch |
|---|---|---|---|---|---|---|---|---|---|---|
| `allenai/OLMo-2-0425-1B` @ a1847dff | 2.3e-04 | refused | 3.5e-05 (to 300) | 3.2e-02 (to 300) | refused | pass | pass | pass | pass | refused |
| `bigscience/bloom-560m` @ ac2ae5fa | 1.7e-03 | 1.7e-03 (to 300, over its gate) | 6.9e-04 (to 300) | 6.3e-04 (to 300) | refused | pass | pass | pass | pass | pass |
| `EleutherAI/pythia-160m` @ 50f5173d | 4.8e-02 | 1.1e-02 (to 300, over its gate) | 3.1e-02 (to 300) | 2.5e-02 (to 300) | 1.8e-02 (to 300) | pass | pass | pass | pass | pass |
| `EleutherAI/pythia-1b` @ f73d7dcc | 1.4e-04 | 8.4e-05 (to 64) | 4.4e-05 (to 300) | 3.6e-05 (to 300) | 3.7e-05 (to 300) | pass | pass | pass | pass | pass |
| `EleutherAI/pythia-410m` @ 9879c9b5 | 7.4e-03 | 1.8e-03 (to 64, over its gate) | 5.9e-03 (to 300) | 7.7e-03 (to 300) | 6.2e-03 (to 300) | pass | pass | pass | pass | pass |
| `EleutherAI/pythia-70m` @ a39f36b1 | 1.6e-02 | 1.4e-02 (to 300, over its gate) | 1.8e-02 (to 300) | 1.9e-02 (to 300) | 2.0e-02 (to 300) | pass | pass | pass | pass | pass |
| `facebook/opt-125m` @ 27dcfa74 | 1.2e-04 | 1.3e-04 (to 300) | 1.6e-05 (to 300) | 1.1e-05 (to 300) | refused | pass | pass | pass | pass | pass |
| `facebook/opt-350m` @ 08ab08cc | 5.2e-05 | 5.8e-05 (to 300) | 1.3e-05 (to 300) | 1.3e-05 (to 300) | not run | pass | pass | pass | pass | pass |
| `google/gemma-2b` @ 9cf48e52 | 6.7e-04 | 5.0e-04 (to 64) | 1.1e-04 (to 300) | 5.9e-05 (to 300) | not run | pass | pass | pass | pass | pass |
| `google/gemma-1.1-2b-it` @ d750f5ec | 7.4e-04 | 6.1e-04 (to 300) | 1.1e-04 (to 300) | 5.0e-05 (to 300) | 5.2e-05 (to 300) | pass | pass | pass | pass | pass |
| `google/gemma-2-2b` @ c5ebcd40 | 1.3e-04 | 1.6e-04 (to 300) | 3.9e-05 (to 300) | 2.1e-02 (to 300) | 2.1e-02 (to 300) | pass | pass | pass | pass | pass |
| `google/gemma-2-2b-it` @ 299a8560 | 3.7e-04 | 2.3e-04 (to 300) | 6.2e-05 (to 300) | 8.2e-05 (to 300) | 1.0e-04 (to 300) | pass | pass | pass | pass | pass |
| `google/gemma-3-1b-it` @ dcc83ea8 | 2.7e-04 | 1.1e-04 (to 64) | 2.3e-04 (to 528) | 1.6e-04 (to 528) | 1.3e-04 (to 528) | pass | pass | pass | pass | pass |
| `google/gemma-3-1b-pt` @ fcf18a2a | 3.5e-04 | 2.7e-04 (to 528) | 6.7e-05 (to 528) | 7.6e-05 (to 528) | 1.7e-04 (to 528) | pass | pass | pass | pass | pass |
| `google/gemma-3-270m` @ 9b0cfec8 | 5.6e-03 | 5.7e-03 (to 528, over its gate) | 1.5e-04 (to 528) | 2.8e-04 (to 528) | 1.9e-03 (to 528) | pass | pass | pass | pass | pass |
| `google/gemma-3-4b-pt` @ cc012e0a | 2.1e-03 | 3.0e-04 (to 300) | 6.3e-03 (to 1040) | 5.2e-03 (to 1040) | 1.2e-03 (to 1040) | pass | pass | pass | pass | pass |
| `hf-internal-testing/tiny-random-GPTJForCausalLM` @ 7362d24c | 1.9e-07 | 2.1e-07 (to 300) | 1.2e-07 (to 300) | 2.4e-04 (to 300) | refused | pass | pass | pass | pass | pass |
| `HuggingFaceTB/SmolLM2-1.7B` @ effd688a | 2.4e-04 | 2.6e-04 (to 8) | 4.4e-05 (to 300) | 4.6e-05 (to 300) | 3.8e-05 (to 300) | pass | pass | pass | pass | pass |
| `HuggingFaceTB/SmolLM2-135M` @ 93efa2f0 | 2.3e-04 | 2.1e-04 (to 300) | 9.2e-05 (to 300) | 4.1e-05 (to 300) | 6.0e-05 (to 300) | pass | pass | pass | pass | pass |
| `HuggingFaceTB/SmolLM2-135M-Instruct` @ 12fd25f7 | 8.6e-05 | 7.2e-05 (to 64) | 3.1e-05 (to 300) | 3.4e-05 (to 300) | 2.8e-05 (to 300) | pass | pass | pass | pass | pass |
| `HuggingFaceTB/SmolLM2-360M` @ f8027fd0 | 1.6e-04 | 1.7e-04 (to 64) | 3.3e-05 (to 300) | 2.6e-05 (to 300) | 2.5e-05 (to 300) | pass | pass | pass | pass | pass |
| `HuggingFaceTB/SmolLM2-360M-Instruct` @ a10cc151 | 1.8e-04 | 7.6e-05 (to 64) | 5.3e-05 (to 300) | 5.7e-05 (to 300) | 5.4e-05 (to 300) | pass | pass | pass | pass | pass |
| `meta-llama/Llama-3.2-1B` @ 4e20de36 | 1.2e-04 | 1.1e-04 (to 300) | 3.7e-05 (to 300) | 2.7e-05 (to 300) | 3.3e-05 (to 300) | pass | pass | pass | pass | pass |
| `meta-llama/Llama-3.2-1B-Instruct` @ 92131767 | 9.6e-05 | 1.0e-04 (to 300) | 4.0e-05 (to 300) | 3.7e-05 (to 300) | 4.9e-05 (to 300) | pass | pass | pass | pass | pass |
| `meta-llama/Llama-3.2-3B` @ 13afe512 | 2.3e-04 | 1.4e-03 (to 300, over its gate) | 5.3e-04 (to 300) | 3.6e-04 (to 300) | 2.0e-04 (to 300) | pass | pass | pass | pass | pass |
| `meta-llama/Llama-3.2-3B-Instruct` @ 0cb88a4f | 1.1e-03 | 6.1e-04 (to 300) | 3.2e-04 (to 300) | 2.8e-04 (to 300) | 3.9e-04 (to 300) | pass | pass | pass | pass | pass |
| `openai-community/gpt2` @ 607a30d7 | 8.7e-04 | 8.7e-04 (to 300) | 1.7e-04 (to 300) | 1.3e-01 (to 300, over its gate) | 1.3e-01 (to 300, over its gate) | pass | pass | pass | pass | pass |
| `openai-community/gpt2-large` @ 32b71b12 | 1.6e-04 | 6.0e-05 (to 8) | 2.2e-05 (to 300) | 1.8e-02 (to 300) | 1.8e-02 (to 300) | pass | pass | pass | pass | pass |
| `openai-community/gpt2-medium` @ 6dcaa7a9 | 1.2e-03 | 4.2e-04 (to 64) | 2.0e-04 (to 300) | 4.0e-01 (to 300, over its gate) | 4.0e-01 (to 300, over its gate) | pass | pass | pass | pass | pass |
| `openai-community/gpt2-xl` @ 15ea56de | 1.8e-04 | 5.5e-05 (to 8) | 6.5e-05 (to 300) | 3.5e-02 (to 300) | 3.5e-02 (to 300) | pass | pass | pass | pass | pass |
| `openai-community/openai-gpt` @ 1e0d4f30 | 5.5e-05 | 6.4e-05 (to 300) | 1.3e-05 (to 300) | 1.4e-02 (to 300) | 1.4e-02 (to 300) | pass | pass | pass | pass | pass |
| `Qwen/Qwen3.5-0.8B` @ 2fc06364 | 9.2e-05 | 6.6e-05 (to 64) | 6.3e-05 (to 300) | refused | refused | pass | pass | pass | pass | refused |
| `Qwen/Qwen3.5-2B` @ 15852e8c | 3.3e-04 | 3.7e-05 (to 8) | 8.0e-05 (to 300) | refused | refused | pass | pass | pass | pass | refused |
| `roneneldan/TinyStories-1M` @ 77f1b168 | 1.5e-04 | 1.6e-04 (to 300) | 1.3e-04 (to 300) | 5.6e-02 (to 300, over its gate) | 5.6e-02 (to 300, over its gate) | pass | pass | pass | pass | pass |
| `roneneldan/TinyStories-33M` @ 2ad0a164 | 1.1e-04 | 1.2e-04 (to 300) | 3.4e-05 (to 300) | 2.6e-02 (to 300) | 2.6e-02 (to 300) | pass | pass | pass | pass | pass |
| `roneneldan/TinyStories-8M` @ 8612e3b1 | 8.9e-05 | 7.7e-05 (to 64) | 3.9e-05 (to 300) | 1.9e-02 (to 300) | 1.9e-02 (to 300) | pass | pass | pass | pass | pass |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` @ fe8a4ea1 | 1.9e-04 | 1.9e-04 (to 8) | 2.4e-05 (to 300) | 3.8e-05 (to 300) | 3.5e-05 (to 300) | pass | pass | pass | pass | pass |

`google/gemma-2b` was compared with Hugging Face running the tanh form of GELU.
Its config says `gelu`, which Google's code and current Hugging Face code run as
tanh and Hugging Face 5.5, the version used here, runs as the exact form.
Against the exact form the same container is 9.8e-02 away
(`--reference-activation gelu`).

The Pythia-70M training steps have records too, and are below.

## Pythia-70M through training

Ten of the published training revisions, each admitted, encoded and run through
every stage. Numbers are as in the table above, at up to 300 tokens.

| Step | HF f32 | Reference | Production (CPU) | Metal (lowered f16) | Strongest previous-token head |
|---|---|---|---|---|---|
| 0 | 5.3e-06 | 5.4e-06 (to 300) | 1.1e-06 (to 300) | 1.1e-06 (to 300) | L5H7, 0.07 |
| 1 | 5.3e-06 | 5.4e-06 (to 300) | 1.1e-06 (to 300) | 1.1e-06 (to 300) | L5H7, 0.07 |
| 16 | 6.9e-06 | 5.2e-06 (to 300) | 9.6e-07 (to 300) | 9.3e-07 (to 300) | L1H2, 0.07 |
| 128 | 7.3e-06 | 7.9e-06 (to 300) | 1.2e-06 (to 300) | 1.4e-06 (to 300) | L5H4, 0.10 |
| 512 | 1.5e-05 | 1.8e-05 (to 300) | 8.1e-06 (to 300) | 7.2e-06 (to 300) | L2H1, 0.44 |
| 1000 | 2.8e-05 | 2.5e-05 (to 300) | 1.1e-05 (to 300) | 9.4e-06 (to 300) | L2H1, 0.80 |
| 4000 | 4.9e-05 | 4.9e-05 (to 300) | 3.4e-05 (to 300) | 2.4e-05 (to 300) | L2H1, 0.87 |
| 16000 | 1.1e-04 | 1.2e-04 (to 300) | 8.5e-05 (to 300) | 8.7e-05 (to 300) | L2H1, 0.82 |
| 64000 | 1.0e-02 | 1.1e-02 (to 300, over its gate) | 5.6e-03 (to 300) | 6.4e-03 (to 300) | L2H1, 0.77 |
| 143000 | 1.6e-02 | 1.4e-02 (to 300, over its gate) | 1.8e-02 (to 300) | 2.0e-02 (to 300) | L2H1, 0.78 |

On the one passage these records use, no head scores above 0.10 through step
128. Head L2H1 becomes the strongest
previous-token head at step 512 with a score of 0.44, and reaches 0.80 at step
1000. At `main` it scores 0.78. This is one
passage on one model: an example of what the revisions let you look at, not a
finding about training in general.

The published weights of step 0 and step 1 are identical, tensor for tensor.
Those of step 143000 equal `main`, which stores them as f16.

## Limits

- **f16 on Metal costs f32 checkpoints accuracy.** `metal-lowered-f16` rounds
  the stored weights to f16. That puts GPT-2 Small, GPT-2 Medium and
  TinyStories-1M over the 5e-2 gate, with every top token still agreeing. With
  both sides holding f16-rounded weights, Metal and the CPU agree within 3.5e-4
  on all three. Use `--backend production` when the numbers matter.
- **`metal-lowered` is not usable on GPT-2 Small or Pythia-70M.** It converts to
  NVFP4 at load. At 64 tokens its top token matches `reference` at 1 of 64
  positions on both, and at 47 of 64 on GPT-1.
- **Pythia 70M, 160M and 410M are over the `reference` gate, and so is Hugging
  Face's f32.** Against a float64 forward at 300 tokens, Hugging Face's f32 is
  off by 4.8e-2 on 160M and LARQL's `reference` by 1.1e-2. On 410M the figures
  are 7.4e-3 and 3.7e-3, and on 70M 1.6e-2 and 1.4e-2. The gate is unchanged.
- **BLOOM 560M is over the `reference` gate for the same reason.** Its logits
  reach 439, and Hugging Face's own f32 forward is off by 1.7e-3 at 300 tokens.
  A float64 forward whose output head alone is summed as `reference` sums it is
  off by 1.2e-3 at 64. `production` is within 7e-4.
- **Llama 3.2 3B base and Gemma 3 270M are over the `reference` gate**, at 1.4e-3
  (300 tokens) and 5.7e-3 (528 tokens) against 1e-3. On Gemma 3 270M, Hugging
  Face's own f32 is off by 5.6e-3. `production` is within 5.4e-4 on both.
- **Compare Gemma 2 with Hugging Face's `eager` attention.** Its default `sdpa`
  path does not apply the attention score capping the config declares, so its
  text can differ. The driver here always uses `eager`.
- **Gemma 4 E2B is not admitted.** Its per-layer inputs, shared KV layers and
  double-width MLP have no VINDEX3 representation yet.
- **GPT-J has only a tiny random checkpoint here**, on which both gates are too
  loose to catch a mistake. [Its admission](opt-bloom-gptj-admission.md#parity-on-the-real-checkpoints)
  gives what the measured differences do and do not rule out. GPT-J 6B has not
  been run.
- **OLMo 2** is refused by `reference` and by the lowered Metal arms, which have
  no execution for a Q/K norm over the full projection.
- **Qwen3.5** is refused by both Metal arms: its output gate is read from a fused
  query projection, and the interpreter arm has no kernel for it.
- **The interpreter Metal arm** is over the gate on the same three checkpoints as
  the lowered one (GPT-2 Small and Medium, TinyStories-1M), because it also
  holds the f32 weights as f16. A bias on a gated up projection is refused.
- **OPT, BLOOM and GPT-J** run on the interpreter Metal arm (`larql run --metal`)
  and are refused by the lowered arms.
- **The Pythia-70M training steps** were measured before the interpreter Metal arm
  had FFN biases, so their records still show it refusing.
- **Performance entries** in the records are single runs on a shared machine,
  each with its load average. They are not benchmarks.

## Add a checkpoint

```bash
python3 -I scripts/model_qualification.py \
  --repo HuggingFaceTB/SmolLM2-135M --revision <commit> \
  --larql target/release/larql --work <scratch dir> \
  --out-dir docs/model-qualification
python3 -I scripts/model_matrix.py docs/model-qualification
```

The scalar `reference` arm is slow. `--reference-max-length` caps its prompt
length, and the record lists the lengths it skipped.
