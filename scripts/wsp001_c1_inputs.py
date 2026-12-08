"""Build the frozen WSP-001 C-1 protocol: inputs, configurations, metrics and the tolerance rule.

    python scripts/wsp001_c1_inputs.py <model dir> <out protocol.json>

Deterministic: authored texts are constants here, random sequences come from fixed seeds, token ids
are produced by the pinned model's own tokenizer and stored in the protocol. Running this twice must
give a byte-identical file; the runner refuses a protocol whose sha256 differs from FREEZE.json.

Three disjoint input sets:
  A  calibration: sets the floor and the proposed tolerances
  B  holdout:     validates the tolerances; read only after the rule has produced numbers from A
  C  reserve:     not run; used only if the rule fails validation on B and a REVISED rule is proposed
Each set covers the same categories with different content, seeds and lengths.
"""
import hashlib
import json
import sys

import numpy as np

MODEL_REPO = "Qwen/Qwen3.5-0.8B"
MODEL_REVISION = "2fc06364715b967f1860aea9cf38778875588b17"
RANDOM_ID_CEILING = 248000  # ordinary-vocabulary ids; specials start at 248044
GREEDY_NEW_TOKENS = 128

MATH = {
    "A": [
        "Let x be a positive real number such that x + 1/x = 5. Find x^2 + 1/x^2.",
        "A rectangle has perimeter 36 and area 80. What is the length of its diagonal?",
    ],
    "B": [
        "How many positive divisors does 360 have?",
        "The sum of three consecutive odd integers is 87. What is the largest of them?",
    ],
    "C": [
        "If 3^(2a) = 81, what is the value of a?",
        "A bag has 4 red and 6 blue marbles. Two are drawn without replacement. What is the probability both are red?",
    ],
}

PROSE = {
    "A": (
        "The lighthouse keeper climbed the spiral stairs each evening at dusk, counting the steps out of habit "
        "rather than necessity. There were one hundred and twelve of them, worn smooth in the middle where "
        "generations of boots had pressed. At the top he trimmed the wick, polished the great lens until it "
        "threw his own reflection back at him in a hundred fractured pieces, and wound the clockwork that "
        "turned the light. Ships he would never meet depended on that rotation. He liked the thought that "
        "his small, careful routine reached so far into the dark, touching strangers who would never know "
        "his name, and that the measure of the work was simply that nothing happened."
    ),
    "B": (
        "Glaciers move more slowly than almost anything we call motion, yet they carve valleys, carry boulders "
        "the size of houses across continents, and leave behind the long ridges of gravel that farmers still "
        "plough around. A glacier flows because ice, under enough pressure, deforms like a very stiff fluid. "
        "Near the base, meltwater can lubricate the bed and let the whole mass slide. Scientists measure this "
        "creep with stakes driven into the surface and surveyed year after year, and more recently with "
        "satellites that compare radar images taken weeks apart, revealing rivers of ice that were once "
        "thought to be frozen in place."
    ),
    "C": (
        "The market opened before sunrise, when the fishmongers laid their catch on beds of crushed ice and "
        "the bakers stacked loaves still warm enough to fog the glass of their cases. By seven the aisles were "
        "full of people who knew exactly what they wanted and people who had come only to look."
    ),
}

LOOP = {
    "A": "Wait, let me check that again. So the answer should be 25, but let me verify. ",
    "B": "Hmm, actually I need to recompute this step. Let me redo the calculation carefully. ",
    "C": "Let me reconsider. Maybe I made an error earlier, so I will go back and check. ",
}

CODE = {
    "A": (
        "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n"
        "        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n"
        "            out.append(b[j]); j += 1\n    out.extend(a[i:]); out.extend(b[j:])\n    return out\n\n"
        "def test_merge():\n    assert merge_sorted([1, 4, 9], [2, 3, 10]) == [1, 2, 3, 4, 9, 10]\n"
    ),
    "B": (
        "struct Stack<T> { items: Vec<T> }\n\nimpl<T> Stack<T> {\n    fn new() -> Self { Stack { items: Vec::new() } }\n"
        "    fn push(&mut self, x: T) { self.items.push(x); }\n    fn pop(&mut self) -> Option<T> { self.items.pop() }\n"
        "    fn peek(&self) -> Option<&T> { self.items.last() }\n    fn len(&self) -> usize { self.items.len() }\n}\n"
    ),
    "C": (
        "SELECT customer_id, COUNT(*) AS orders, SUM(total) AS spend\nFROM orders\nWHERE placed_at >= '2026-01-01'\n"
        "GROUP BY customer_id\nHAVING COUNT(*) > 3\nORDER BY spend DESC\nLIMIT 20;\n"
    ),
}

SEEDS = {"A": (1001, 1002, 1003), "B": (2001, 2002, 2003), "C": (3001, 3002, 3003)}
# Chunked DeltaNet uses chunk_size 64: lengths straddle chunk boundaries differently per set.
BOUNDARY_LENGTHS = {"A": (1, 63, 64, 65, 129), "B": (2, 127, 128, 192, 257), "C": (31, 96, 100, 160, 200)}
RANDOM_LENGTH = {"A": 512, "B": 640, "C": 384}
LONG_LENGTH = {"A": 1024, "B": 1280, "C": 768}


def chat(tok, text):
    s = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                add_generation_prompt=True, enable_thinking=True)
    return s, tok(s, add_special_tokens=False).input_ids


def plain(tok, text):
    return text, tok(text, add_special_tokens=False).input_ids


def repeat_to(tok, phrase, n):
    ids = tok(phrase, add_special_tokens=False).input_ids
    out = (ids * (n // len(ids) + 1))[:n]
    return f"{phrase!r} repeated to {n} tokens", out


def build_set(tok, name):
    seqs = []

    def add(kind, label, text_ids, greedy=False):
        text, ids = text_ids
        seqs.append({"id": f"{name}.{label}", "set": name, "kind": kind, "text": text, "ids": ids,
                     "length": len(ids), "greedy": greedy})

    add("chat_math", "math0", chat(tok, MATH[name][0]), greedy=True)
    add("chat_math", "math1", chat(tok, MATH[name][1]), greedy=True)
    add("prose", "prose", plain(tok, PROSE[name]), greedy=True)
    add("loop", "loop", repeat_to(tok, LOOP[name], 300))
    add("code", "code", plain(tok, CODE[name]), greedy=True)
    s_rand, s_bound, _ = SEEDS[name]
    r = np.random.default_rng(s_rand)
    add("random_ids", "random", (f"uniform ids < {RANDOM_ID_CEILING}, seed {s_rand}",
                                 r.integers(0, RANDOM_ID_CEILING, RANDOM_LENGTH[name]).tolist()))
    r = np.random.default_rng(s_bound)
    for n in BOUNDARY_LENGTHS[name]:
        add("chunk_boundary", f"len{n}", (f"uniform ids < {RANDOM_ID_CEILING}, seed {s_bound}, length {n}",
                                          r.integers(0, RANDOM_ID_CEILING, n).tolist()))
    add("long_loop", "long", repeat_to(tok, LOOP[name] + PROSE[name][:200] + " ", LONG_LENGTH[name]))
    return seqs


CONFIGS = [
    # id, role, device, dtype, attention, deltanet prefill kernel, threads
    {"id": "R0", "role": "reference", "device": "cpu", "dtype": "float32", "attn": "sdpa", "deltanet": "chunk", "threads": "default",
     "note": "HF's default path on this host: SDPA attention, torch chunked gated-delta prefill"},
    {"id": "R0b", "role": "floor", "device": "cpu", "dtype": "float32", "attn": "sdpa", "deltanet": "chunk", "threads": "default",
     "note": "R0 repeated in a fresh process: run-to-run determinism"},
    {"id": "T1", "role": "floor", "device": "cpu", "dtype": "float32", "attn": "sdpa", "deltanet": "chunk", "threads": 1,
     "note": "R0 with one thread: reduction order"},
    {"id": "E", "role": "floor", "device": "cpu", "dtype": "float32", "attn": "eager", "deltanet": "chunk", "threads": "default",
     "note": "eager attention (explicit matmul + fp32 softmax)"},
    {"id": "K", "role": "floor", "device": "cpu", "dtype": "float32", "attn": "sdpa", "deltanet": "recurrent", "threads": "default",
     "note": "HF's recurrent gated-delta kernel for prefill (the kernel HF uses at decode)"},
    {"id": "EK", "role": "floor", "device": "cpu", "dtype": "float32", "attn": "eager", "deltanet": "recurrent", "threads": "default",
     "note": "eager attention + recurrent kernel"},
    {"id": "MPS", "role": "floor", "device": "mps", "dtype": "float32", "attn": "sdpa", "deltanet": "chunk", "threads": "default",
     "note": "Apple GPU via torch MPS, fp32"},
    {"id": "D", "role": "floor", "device": "cpu", "dtype": "float64", "attn": "sdpa", "deltanet": "chunk", "threads": "default",
     "note": "HF loaded as float64. NOT a true fp64 forward: HF forces fp32 in RoPE, both RMSNorms, the DeltaNet gate, "
             "both DeltaNet kernels and the eager softmax. Recorded as the supported mode it is."},
    {"id": "Y", "role": "yardstick", "device": "cpu", "dtype": "float64", "attn": "eager", "deltanet": "recurrent", "threads": "default",
     "note": "INSTRUMENT, not a reference implementation: the HF source with its forced-fp32 casts rewritten to fp64. "
             "Used only to report how far each mode is from a near-exact forward; never used to set tolerances."},
]

UNSUPPORTED = [
    {"mode": "flash_attention_2 / flash_attention_3", "why": "CUDA only; this host is Apple M3 Max"},
    {"mode": "fla chunk/fused_recurrent gated-delta kernels, causal_conv1d", "why": "flash-linear-attention and causal_conv1d need CUDA/Triton; not installable here, HF falls back to its torch kernels"},
    {"mode": "true fp64 HF forward", "why": "HF casts to fp32 internally (see config D); only the patched yardstick Y removes those casts"},
    {"mode": "vLLM", "why": "not installed on this host; out of scope for the numerical floor (D-1 concerns behaviour)"},
]

PLANES = "embedding, the output of each of the 24 decoder layers, the final norm output, and the logits"

TOLERANCE_RULE = {
    "floor_set": "configs with role 'floor' compared against R0, on set A only",
    "floor": "F(plane, metric) = max over floor configs, sequences in A and positions of metric(config vs R0)",
    "k": 3,
    "gated_metrics": ["rel_rms", "one_minus_cos", "max_abs_over_rms", "kl_ref_cand (logits only)"],
    "tolerance": "T(plane, metric) = k * F(plane, metric). If F == 0 for a plane, T == 0: that plane must be bit-exact.",
    "logits_cos_ceiling": "T(logits, one_minus_cos) is additionally capped at 1e-4 (cos >= 0.9999); the cap can only tighten",
    "tau": "tau = 2 * T(logits, max_abs). A top-1 flip needs margin < |d(top1)| + |d(top2)| <= 2 * max_abs, so under the "
           "tolerance a flip is only permitted where the reference margin is below tau",
    "top1_rule": "top-1 must agree with R0 at every position where R0's margin >= tau",
    "greedy_rule": "the candidate's greedy stream must equal R0's up to the first step where R0's margin < tau; "
                   "comparison stops at a permitted divergence",
    "validation": "on set B, every floor config vs R0 must satisfy every T, the top-1 rule and the greedy rule. Any miss "
                  "is reported as a validation FAILURE of the rule; k is not changed silently. A revised rule is a new, "
                  "labelled rule and is validated on set C, which is not read before then.",
    "not_inputs": "LARQL is not run in C-1. No LARQL measurement may inform T or tau.",
    "depth": "for each floor config, report the per-layer max and p99 rel_rms and the least-squares slope of "
             "log10(p99 rel_rms) against layer index (PARITY-FLOOR-1 asks whether error grows with depth)",
}


def main(model_dir, out):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    sets = {name: build_set(tok, name) for name in ("A", "B", "C")}
    protocol = {
        "experiment": "WSP-001 C-1: numerical parity floor for Qwen3.5-0.8B (unedited)",
        "model": {"repo": MODEL_REPO, "revision": MODEL_REVISION},
        "greedy_new_tokens": GREEDY_NEW_TOKENS,
        "planes": PLANES,
        "configs": CONFIGS,
        "unsupported_modes": UNSUPPORTED,
        "tolerance_rule": TOLERANCE_RULE,
        "metrics_module": "scripts/wsp001_c1_metrics.py",
        "metrics_module_sha256": hashlib.sha256(open(__file__.replace("wsp001_c1_inputs.py", "wsp001_c1_metrics.py"), "rb").read()).hexdigest(),
        "raw_storage": "hidden planes for every config at native dtype; full logits for R0 and Y; per-position logit "
                       "metrics vs R0 and vs Y computed during the run for every other config; greedy ids and per-step top-5",
        "sets": sets,
    }
    blob = json.dumps(protocol, indent=1, ensure_ascii=False, sort_keys=False).encode()
    open(out, "wb").write(blob)
    for name, seqs in sets.items():
        print(name, len(seqs), "sequences,", sum(s["length"] for s in seqs), "tokens,",
              sum(s["greedy"] for s in seqs), "greedy prompts")
    print("sha256", hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main(*sys.argv[1:3])
