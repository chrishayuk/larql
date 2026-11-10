"""WSP-001 S3-P1 executor qualification PQ-1: LARQL `production` against G0.6's HF references (docs/wsp-001-s3p1-prodqual.md).

    python3 -I scripts/wsp001_prodqual.py run     <FREEZE.json> <larql> <base container> <edited container> <out dir>
    python3 -I scripts/wsp001_prodqual.py compare <FREEZE.json> <out dir>

Reuses G0.6's prompt selection and C-1's `greedy_agreement`, unchanged.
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
ROOT = os.path.join(HERE, "..")
PROTOCOL = os.path.join(ROOT, "bench/wsp-001/c1/protocol.json")
C1_RESULTS = os.path.join(ROOT, "bench/wsp-001/c1/results.json")
NEW_TOKENS = 256
ARMS = {"base": "hf_base", "edited": "hf_edited"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def check_freeze(freeze_path):
    fr = json.load(open(freeze_path))
    for rel, want in fr["sha256"].items():
        rel = os.path.expanduser(rel)
        p = rel if os.path.isabs(rel) else os.path.join(ROOT, rel)
        if sha(p) != want:
            raise SystemExit(f"FREEZE mismatch: {rel}")
    return fr


def prompts():
    import wsp001_g06_greedy as G  # frozen, unchanged
    return G.prompts(PROTOCOL)


def run(freeze_path, larql, base, edited, out_dir):
    fr = check_freeze(freeze_path)
    if sha(larql) != fr["larql_sha256"]:
        raise SystemExit("larql binary differs from the frozen one")
    os.makedirs(out_dir, exist_ok=True)
    for arm, container in (("base", base), ("edited", edited)):
        idx = sha(os.path.join(container, "index.json"))
        if idx != fr["containers"][arm]:
            raise SystemExit(f"{arm} container differs from the frozen identity")
        out = os.path.join(out_dir, f"production_{arm}.json")
        if os.path.exists(out):
            raise SystemExit(f"{out} exists")
        rec = {"arm": arm, "container": container, "container_index_sha256": idx, "larql_sha256": sha(larql),
               "backend": "production", "new_tokens": NEW_TOKENS, "greedy": {}, "seconds": {}}
        for sid, ids in prompts():
            t = time.time()
            p = subprocess.run([larql, "vindex3", "exec", container, "--backend", "production", "--tokens",
                                ",".join(map(str, ids)), "--generate", str(NEW_TOKENS)], capture_output=True, text=True)
            m = re.search(r"^generated ids: (.*)$", p.stdout, re.M)
            if p.returncode != 0 or not m:
                raise SystemExit(f"{arm} {sid}: exec failed ({p.returncode}): {p.stderr[-300:]}")
            rec["greedy"][sid] = [int(x) for x in m.group(1).replace(",", " ").split()]
            rec["seconds"][sid] = round(time.time() - t, 1)
            print(f"production {arm} {sid} {rec['seconds'][sid]}s", flush=True)
        json.dump(rec, open(out, "w"), indent=1)


def compare(freeze_path, out_dir):
    fr = check_freeze(freeze_path)
    import wsp001_c1_metrics as M  # frozen, unchanged
    tau = json.load(open(C1_RESULTS))["tau"]
    rep = {"tau": tau, "arms": {}, "inputs": {}}
    streams = {}
    for arm, ref_key in ARMS.items():
        ref = json.load(open(os.path.expanduser(fr["references"][ref_key])))
        prod_p = os.path.join(out_dir, f"production_{arm}.json")
        prod = json.load(open(prod_p))
        rep["inputs"][arm] = {"production": prod_p, "production_sha256": sha(prod_p)}
        rows = {}
        for sid, _ in prompts():
            r = ref["greedy"][sid]
            g = M.greedy_agreement([x["id"] for x in r], prod["greedy"][sid], [x["margin"] for x in r])
            g["parity_rule_pass"] = len(prod["greedy"][sid]) == len(r) == NEW_TOKENS and (
                g["first_divergence"] is None or g["ref_margin_at_divergence"] < tau)
            rows[sid] = g
            streams[(arm, sid)] = prod["greedy"][sid]
        rep["arms"][arm] = rows
    all_pass = all(g["parity_rule_pass"] for rows in rep["arms"].values() for g in rows.values())
    rep["verdict"] = "PARITY-CLASS" if all_pass else "EXPLORATORY-CLASS"
    rep["edit_visible"] = any(streams[("base", sid)] != streams[("edited", sid)] for sid, _ in prompts())
    out = os.path.join(out_dir, "pq1_results.json")
    json.dump(rep, open(out, "w"), indent=1)
    for arm, rows in rep["arms"].items():
        for sid, g in rows.items():
            print(arm, sid, json.dumps({k: g.get(k) for k in ("first_divergence", "ref_margin_at_divergence", "parity_rule_pass")}))
    print("PQ-1:", rep["verdict"], "| edit visible:", rep["edit_visible"])


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    {"run": run, "compare": compare}[mode](*args)
