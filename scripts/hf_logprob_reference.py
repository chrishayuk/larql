#!/usr/bin/env python3
"""Record a Hugging Face causal LM's next-token log-probabilities in float64.

    hf_logprob_reference.py <checkpoint dir> <output dir> [text file]

Writes one `<case>.f64` (little-endian, whole vocabulary) per prompt length
and a `reference.json` naming the cases, their tokens and how far the same
model's own float32 forward sits from the float64 one. The Rust side is
`block_form/real.rs` in larql-vindex, which holds the executors to these
files.
"""

import json
import pathlib
import sys

import torch
import transformers

SHORT, MEDIUM = 12, 300
# Leaves the last positions free, so a length off by one still fits.
MARGIN = 4


def logprobs(checkpoint, dtype, prompts):
    model = transformers.AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=dtype, attn_implementation="eager"
    ).eval()
    assert next(model.parameters()).dtype == dtype
    with torch.no_grad():
        return [
            torch.log_softmax(model(torch.tensor([p])).logits[0, -1].double(), -1)
            for p in prompts
        ]


def main():
    checkpoint, out = sys.argv[1], pathlib.Path(sys.argv[2])
    text = pathlib.Path(sys.argv[3] if len(sys.argv) > 3 else __file__).read_text()
    out.mkdir(parents=True, exist_ok=True)
    config = transformers.AutoConfig.from_pretrained(checkpoint)
    ids = transformers.AutoTokenizer.from_pretrained(checkpoint)(text)["input_ids"]
    longest = config.max_position_embeddings - MARGIN
    if len(ids) < longest:
        raise SystemExit(f"the text gives {len(ids)} tokens; {longest} are needed")
    lengths = {"short": SHORT, "medium": MEDIUM, "long": longest}
    prompts = [ids[:n] for n in lengths.values()]
    exact = logprobs(checkpoint, torch.float64, prompts)
    single = logprobs(checkpoint, torch.float32, prompts)
    cases = []
    for name, tokens, want, f32 in zip(lengths, prompts, exact, single):
        (out / f"{name}.f64").write_bytes(want.numpy().astype("<f8").tobytes())
        drift = (want - f32).abs().max().item()
        cases.append({"name": name, "tokens": tokens, "hf_f32_drift": drift})
        print(f"{name}: {len(tokens)} tokens, HF f32 drift {drift:.3e}")
    (out / "reference.json").write_text(json.dumps({"cases": cases}))


if __name__ == "__main__":
    main()
