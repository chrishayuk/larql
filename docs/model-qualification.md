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
| `allenai/OLMo-2-0425-1B` @ a1847dff | - | refused | 2.4e-04 (to 300) | 3.2e-02 (to 300) | refused | pass | pass | pass | pass | refused |
| `bigscience/bloom-560m` @ ac2ae5fa | 1.7e-03 | 1.7e-03 (to 300, over its gate) | 6.9e-04 (to 300) | refused | refused | pass | pass | pass | pass | pass |
| `EleutherAI/pythia-160m` @ 50f5173d | - | 5.8e-02 (to 300, over its gate) | 1.7e-02 (to 300) | refused | 3.0e-02 (to 300) | pass | pass | pass | pass | pass |
| `EleutherAI/pythia-1b` @ f73d7dcc | - | 6.1e-05 (to 8) | 1.2e-04 (to 300) | refused | 1.5e-04 (to 300) | pass | pass | pass | pass | pass |
| `EleutherAI/pythia-410m` @ 9879c9b5 | - | 3.0e-03 (to 64, over its gate) | 9.0e-03 (to 300) | refused | 1.1e-02 (to 300) | pass | pass | pass | pass | pass |
| `EleutherAI/pythia-70m` @ 0f7e8c5c | - | 1.3e-04 (to 300) | 1.1e-04 (to 300) | refused | 1.4e-04 (to 300) | pass | pass | pass | pass | pass |
| `facebook/opt-125m` @ 27dcfa74 | 1.2e-04 | 1.3e-04 (to 300) | 1.6e-05 (to 300) | refused | refused | pass | pass | pass | pass | pass |
| `google/gemma-3-1b-it` @ dcc83ea8 | - | 1.4e-04 (to 64) | 2.7e-04 (to 528) | 2.8e-04 (to 528) | 3.2e-04 (to 528) | pass | pass | pass | pass | pass |
| `google/gemma-3-270m` @ 9b0cfec8 | - | 9.4e-05 (to 64) | 5.6e-03 (to 528) | 5.3e-03 (to 528) | 7.6e-03 (to 528) | pass | pass | pass | pass | pass |
| `hf-internal-testing/tiny-random-GPTJForCausalLM` @ 7362d24c | 1.9e-07 | 2.1e-07 (to 300) | 1.2e-07 (to 300) | refused | refused | pass | pass | pass | pass | pass |
| `HuggingFaceTB/SmolLM2-1.7B` @ effd688a | - | 7.5e-05 (to 8) | 2.2e-04 (to 300) | 2.7e-04 (to 300) | 2.3e-04 (to 300) | pass | pass | pass | pass | pass |
| `HuggingFaceTB/SmolLM2-135M` @ 93efa2f0 | - | 7.0e-05 (to 64) | 2.5e-04 (to 300) | 2.2e-04 (to 300) | 2.4e-04 (to 300) | pass | pass | pass | pass | pass |
| `HuggingFaceTB/SmolLM2-135M-Instruct` @ 12fd25f7 | - | 7.1e-05 (to 64) | 9.1e-05 (to 300) | 8.8e-05 (to 300) | 9.0e-05 (to 300) | pass | pass | pass | pass | pass |
| `HuggingFaceTB/SmolLM2-360M` @ f8027fd0 | - | 6.2e-05 (to 64) | 1.7e-04 (to 300) | 1.5e-04 (to 300) | 1.6e-04 (to 300) | pass | pass | pass | pass | pass |
| `HuggingFaceTB/SmolLM2-360M-Instruct` @ a10cc151 | - | 8.0e-05 (to 64) | 1.4e-04 (to 300) | 1.5e-04 (to 300) | 1.4e-04 (to 300) | pass | pass | pass | pass | pass |
| `meta-llama/Llama-3.2-1B` @ 4e20de36 | - | 9.2e-05 (to 8) | 1.2e-04 (to 300) | 1.2e-04 (to 300) | 1.2e-04 (to 300) | pass | pass | pass | pass | pass |
| `openai-community/gpt2` @ 607a30d7 | - | 5.3e-04 (to 300) | 8.8e-04 (to 300) | refused | 1.3e-01 (to 300, over its gate) | pass | pass | pass | pass | pass |
| `openai-community/gpt2-large` @ 32b71b12 | 1.6e-04 | 6.0e-05 (to 8) | 2.2e-05 (to 300) | refused | 1.8e-02 (to 300) | pass | pass | pass | pass | pass |
| `openai-community/gpt2-medium` @ 6dcaa7a9 | - | 2.1e-04 (to 64) | 1.0e-03 (to 300) | refused | 4.0e-01 (to 300, over its gate) | pass | pass | pass | pass | pass |
| `openai-community/gpt2-xl` @ 15ea56de | - | 3.0e-05 (to 8) | 1.7e-04 (to 300) | refused | refused | pass | pass | pass | pass | pass |
| `Qwen/Qwen3.5-0.8B` @ 2fc06364 | - | 5.0e-05 (to 64) | 1.0e-04 (to 300) | refused | refused | pass | pass | pass | pass | refused |
| `Qwen/Qwen3.5-2B` @ 15852e8c | - | 3.5e-05 (to 8) | 3.5e-04 (to 300) | refused | refused | pass | pass | pass | pass | refused |
| `roneneldan/TinyStories-1M` @ 77f1b168 | 1.5e-04 | 1.6e-04 (to 300) | 1.3e-04 (to 300) | refused | 5.6e-02 (to 300, over its gate) | pass | pass | pass | pass | pass |
| `roneneldan/TinyStories-33M` @ 2ad0a164 | 1.1e-04 | 1.2e-04 (to 300) | 3.4e-05 (to 300) | refused | 2.6e-02 (to 300) | pass | pass | pass | pass | pass |
| `roneneldan/TinyStories-8M` @ 8612e3b1 | 8.9e-05 | 7.7e-05 (to 64) | 3.9e-05 (to 300) | refused | 1.9e-02 (to 300) | pass | pass | pass | pass | pass |
| `TinyLlama/TinyLlama-1.1B-Chat-v1.0` @ fe8a4ea1 | - | 4.2e-05 (to 8) | 1.9e-04 (to 300) | 1.8e-04 (to 300) | 1.8e-04 (to 300) | pass | pass | pass | pass | pass |

GPT-2 XL's lowered-Metal cell was recorded before that arm could run GPT-2, and
is due a rerun. GPT-1 is not in the table yet. Its parity is in
[GPT-1 and GPT-NeoX admission](gpt1-gptneox-admission.md).

## Limits

- **f16 on Metal costs f32 checkpoints accuracy.** `metal-lowered-f16` rounds
  the stored weights to f16. That puts GPT-2 Small, GPT-2 Medium and
  TinyStories-1M over the 5e-2 gate, with every top token still agreeing. With
  both sides holding f16-rounded weights, Metal and the CPU agree within 3.5e-4
  on all three. Use `--backend production` when the numbers matter.
- **`metal-lowered` is not usable on GPT-2 Small or Pythia-70M.** It converts to
  NVFP4 at load. At 64 tokens its top token matches `reference` at 1 of 64
  positions on both, and at 47 of 64 on GPT-1.
- **Pythia 160M and 410M are over the `reference` gate because the f32
  comparison is.** Against a float64 forward at 300 tokens, Hugging Face's f32 is
  off by 4.8e-2 on 160M and LARQL's `reference` by 1.1e-2. On 410M the figures
  are 7.4e-3 and 3.7e-3. The gate is unchanged.
- **BLOOM 560M is over the `reference` gate for the same reason.** Its logits
  reach 439, and Hugging Face's own f32 forward is off by 1.7e-3 at 300 tokens.
  A float64 forward whose output head alone is summed as `reference` sums it is
  off by 1.2e-3 at 64. `production` is within 7e-4.
- **GPT-J has only a tiny random checkpoint here**, on which both gates are too
  loose to catch a mistake. [Its admission](opt-bloom-gptj-admission.md#parity-on-the-real-checkpoints)
  gives what the measured differences do and do not rule out. GPT-J 6B has not
  been run.
- **OLMo 2** is refused by `reference` and by the lowered Metal arms, which have
  no execution for a Q/K norm over the full projection.
- **Qwen3.5** is refused by both Metal arms: its output gate is read from a fused
  query projection, and the interpreter arm has no kernel for it.
- **The interpreter Metal arm** refuses FFN projection biases, so it refuses
  every GPT-2, GPT-Neo and Pythia checkpoint.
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
