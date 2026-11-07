"""WSP-001 G0.3: tokenizer and chat-template parity, LARQL against HF.

    <C-1 venv>/bin/python scripts/wsp001_g03_template.py <protocol.json> <HF snapshot dir> <larql binary> <container> <out.json>

Criterion (docs/wsp-001-stage2.md G0.3): for every prompt in the G0 bank, rendered through the chat template with
thinking enabled, the token ids LARQL produces equal HF `AutoTokenizer` + `apply_chat_template(enable_thinking=True)`.

- **Bank.** The user texts of C-1 sets A and B, read verbatim from `scripts/wsp001_c1_inputs.py` (parsed, not
  executed): 2 math, prose, code and the loop phrase per set, 10 prompts in all. Set C stays in reserve.
  random_ids and chunk_boundary entries are id sequences, not text, and have no template form.
- **HF.** `apply_chat_template([user], tokenize=False, add_generation_prompt=True, enable_thinking=True)`, then
  `tok(s, add_special_tokens=False)`. That is C-1's own `chat()` rule. For the 4 chat_math prompts, these ids must
  also equal the frozen protocol's ids.
- **LARQL.** Its production path: `larql run <container> <text> -n 1 --emit-ids` with `LARQL_THINKING=1`. The
  container's own template is rendered and encoded, and the ids are printed. Other LARQL_* prompt variables are
  cleared.
"""
import ast
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SETS = ("A", "B")
IDS_LINE = re.compile(r"prompt ids: \[([0-9, ]*)\]")


def c1_texts():
    tree = ast.parse(open(os.path.join(HERE, "wsp001_c1_inputs.py")).read())
    v = {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
         if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) and n.targets[0].id in ("MATH", "PROSE", "LOOP", "CODE")}
    out = []
    for s in SETS:
        out += [(f"{s}.math0", v["MATH"][s][0]), (f"{s}.math1", v["MATH"][s][1]), (f"{s}.prose", v["PROSE"][s]),
                (f"{s}.code", v["CODE"][s]), (f"{s}.loop_phrase", v["LOOP"][s])]
    return out


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def larql_ids(larql, container, text):
    env = {k: v for k, v in os.environ.items() if not k.startswith("LARQL_")}
    env["LARQL_THINKING"] = "1"
    p = subprocess.run([larql, "run", container, text, "-n", "1", "--emit-ids"], capture_output=True, text=True, env=env)
    m = IDS_LINE.search(p.stdout + p.stderr)
    if p.returncode != 0 or not m:
        raise SystemExit(f"larql run failed ({p.returncode}): {(p.stderr or p.stdout)[-400:]}")
    return [int(x) for x in m.group(1).replace(",", " ").split()]


def main(protocol_path, snapshot, larql, container, out):
    from transformers import AutoTokenizer, __version__ as tf_version
    tok = AutoTokenizer.from_pretrained(snapshot)
    proto = json.load(open(protocol_path))
    frozen = {s["id"]: s["ids"] for n in SETS for s in proto["sets"][n] if s["kind"] == "chat_math"}
    rows, ok = {}, True
    for pid, text in c1_texts():
        rendered = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=True)
        hf = tok(rendered, add_special_tokens=False).input_ids
        lq = larql_ids(larql, container, text)
        first = next((i for i, (a, b) in enumerate(zip(hf, lq)) if a != b), None if len(hf) == len(lq) else min(len(hf), len(lq)))
        row = {"n_hf": len(hf), "n_larql": len(lq), "equal": hf == lq, "first_difference": first}
        if pid in frozen:
            row["hf_equals_frozen_protocol_ids"] = hf == frozen[pid]
            ok &= row["hf_equals_frozen_protocol_ids"]
        ok &= row["equal"]
        rows[pid] = row
        print(("PASS " if row["equal"] else "FAIL ") + pid, json.dumps(row), flush=True)
    rep = {"verdict": "PASS" if ok else "FAIL", "prompts": rows,
           "files": {"container chat_template.jinja": sha(os.path.join(container, "chat_template.jinja")),
                     "snapshot chat_template.jinja": sha(os.path.join(snapshot, "chat_template.jinja")),
                     "container tokenizer.json": sha(os.path.join(container, "tokenizer.json")),
                     "snapshot tokenizer.json": sha(os.path.join(snapshot, "tokenizer.json")),
                     "container tokenizer_config.json": sha(os.path.join(container, "tokenizer_config.json")),
                     "snapshot tokenizer_config.json": sha(os.path.join(snapshot, "tokenizer_config.json"))},
           "inputs": {"larql_sha256": sha(larql), "container_index_sha256": sha(os.path.join(container, "index.json")),
                      "protocol_sha256": sha(protocol_path), "transformers": tf_version}}
    json.dump(rep, open(out, "w"), indent=1)
    print(json.dumps(rep["files"], indent=1), "\nG0.3:", rep["verdict"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:6]))
