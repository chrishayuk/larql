"""WSP-001 G0.6: greedy decode, 8 prompts x 256 new tokens, LARQL vs HF (docs/wsp-001-stage2.md G0.6).

    <C-1 venv>/bin/python scripts/wsp001_g06_greedy.py hf      <protocol.json> <FREEZE.json> <HF model dir> <out.json>
    python                scripts/wsp001_g06_greedy.py larql   <protocol.json> <FREEZE.json> <larql> <container> <out.json>
    python                scripts/wsp001_g06_greedy.py compare <protocol.json> <c1 results.json> <hf.json> <larql.json> <out.json>

The prompts are the 8 greedy prompts of C-1 sets A and B (the `greedy: true` entries), fed as their protocol ids.
- **HF:** C-1's frozen runner functions (`build`, `greedy`) under config R0, imported unchanged. Only n = 256.
- **LARQL:** the same `exec --backend reference --generate` arm as G0.4's runner.
- **Rule** (C-1's `greedy_agreement`, tau from C-1): the streams are identical, or the first divergence is at a step
  where HF's top-1 minus top-2 margin is below tau. Each prompt's first divergence is reported.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SETS = ("A", "B")
NEW_TOKENS = 256


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_freeze(protocol_path, freeze_path):
    fr = json.load(open(freeze_path))
    for rel, want in fr["sha256"].items():
        if sha(os.path.join(HERE, "..", rel)) != want:
            raise SystemExit(f"FREEZE mismatch: {rel}")
    if sha(protocol_path) != fr["sha256"]["bench/wsp-001/c1/protocol.json"]:
        raise SystemExit("protocol hash mismatch")
    return fr


def prompts(protocol_path):
    proto = json.load(open(protocol_path))
    return [(s["id"], [int(x) for x in s["ids"]]) for n in SETS for s in proto["sets"][n] if s["greedy"]]


def run_hf(protocol_path, freeze_path, model_dir, out):
    check_freeze(protocol_path, freeze_path)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    import wsp001_c1_run as R  # frozen, unchanged
    proto = json.load(open(protocol_path))
    cfg = next(c for c in proto["configs"] if c["id"] == "R0")
    t0 = time.time()
    model, facts = R.build(cfg, model_dir, os.path.dirname(out))
    rec = {"model_dir": model_dir, "config": cfg, "observed": facts, "environment": R.environment(), "new_tokens": NEW_TOKENS,
           "greedy": {}}
    for sid, ids in prompts(protocol_path):
        ts = time.time()
        rec["greedy"][sid] = R.greedy(model, ids, NEW_TOKENS, cfg["device"])
        print(f"hf {sid} {time.time() - ts:.1f}s", flush=True)
    rec["seconds"] = round(time.time() - t0, 1)
    json.dump(rec, open(out, "w"), indent=1)


def run_larql(protocol_path, freeze_path, larql, container, out):
    check_freeze(protocol_path, freeze_path)
    if os.path.exists(out):
        raise SystemExit(f"{out} exists")
    rec = {"larql": larql, "larql_sha256": sha(larql), "container": container,
           "container_index_sha256": sha(os.path.join(container, "index.json")), "new_tokens": NEW_TOKENS, "greedy": {}, "seconds": {}}
    for sid, ids in prompts(protocol_path):
        cmd = [larql, "vindex3", "exec", container, "--backend", "reference", "--tokens", ",".join(map(str, ids)),
               "--generate", str(NEW_TOKENS)]
        ts = time.time()
        p = subprocess.run(cmd, capture_output=True, text=True)
        m = re.search(r"^generated ids: (.*)$", p.stdout, re.M)
        if p.returncode != 0 or not m:
            raise SystemExit(f"{sid}: exec failed ({p.returncode}): {p.stderr[-400:]}")
        rec["greedy"][sid] = [int(x) for x in m.group(1).replace(",", " ").split()]
        rec["seconds"][sid] = round(time.time() - ts, 1)
        print(f"larql {sid} {rec['seconds'][sid]}s", flush=True)
    json.dump(rec, open(out, "w"), indent=1)


def compare(protocol_path, c1_results, hf_path, larql_path, out):
    import wsp001_c1_metrics as M  # frozen, unchanged
    tau = json.load(open(c1_results))["tau"]
    hf, lq = json.load(open(hf_path)), json.load(open(larql_path))
    rows, ok = {}, True
    for sid, _ in prompts(protocol_path):
        ref = hf["greedy"][sid]
        g = M.greedy_agreement([x["id"] for x in ref], lq["greedy"][sid], [x["margin"] for x in ref])
        g["hf_len"], g["larql_len"] = len(ref), len(lq["greedy"][sid])
        g["pass"] = g["hf_len"] == g["larql_len"] == NEW_TOKENS and (g["first_divergence"] is None or g["ref_margin_at_divergence"] < tau)
        ok &= g["pass"]
        rows[sid] = g
        print(("PASS " if g["pass"] else "FAIL ") + sid, json.dumps(g), flush=True)
    rep = {"verdict": "PASS" if ok else "FAIL", "tau": tau, "prompts": rows,
           "inputs": {"hf": hf_path, "hf_sha256": sha(hf_path), "larql": larql_path, "larql_sha256": sha(larql_path),
                      "hf_model_dir": hf["model_dir"], "larql_container": lq["container"]}}
    json.dump(rep, open(out, "w"), indent=1)
    print("G0.6:", rep["verdict"])
    return 0 if ok else 1


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    sys.exit({"hf": run_hf, "larql": run_larql, "compare": compare}[mode](*args) or 0)
