"""EXT-FFN-1 Q4 / G15: read the gate run and recompute the gate values by an independent route.

Independent route for N4: numpy float64 dot products of the operand file's keys with the `a(h)` rows the
LOCAL observer captured (path B), compared with what the provider logged from its own `a(h)` (path F).
Usage: analyze_q4.py RUN_ROOT OUT.json
"""
import json, pathlib, sys, collections
import numpy as np

root = pathlib.Path(sys.argv[1]); EPS = 1e-6
ops = json.load(open(root / "q4-operands/operands.json"))
keys = {i["id"]: np.fromfile(root / "q4-operands" / i["k"]["file"], "<f4").astype(np.float64) for i in ops["items"]}
items = {i["id"]: i for i in ops["items"]}
def gate(it, x):
    s, r, m = it["shape"], it["rho"], it["m"]
    if s == "L": return m * x
    if s == "T": return m / (1 - r) * (x - r) if x > r else 0.0
    return m * x if x > r else 0.0

tot = collections.Counter(); cells = 0; steps = 0; logit_sha = {}; cap_sha = {}; maxdiff = 0.0
n4 = {"rows": 0, "max_abs_x_diff": 0.0, "max_rel_x_diff": 0.0, "fired_set_mismatch": 0, "gate_value_max_abs_diff": 0.0,
      "near_threshold": [], "fired": collections.Counter(), "not_fired": collections.Counter()}
xs = collections.defaultdict(list)
for sh in range(4):
    d = root / f"q4-shard{sh}"
    man = json.load(open(d / "manifest.json")); assert man["status"] == "complete"
    width = man["width"]
    for l in open(d / "records.jsonl"):
        r = json.loads(l); cells += 1; steps += r["n"]
        logit_sha[r["id"]] = r["step_logit_sha256"]; cap_sha[r["id"]] = r["capture_sha256"]
        for k, v in r["steps_differing_from_local"].items(): tot["steps_differ/" + k] += v
        for arm, m in r["mapping"].items():
            for k, v in m.items(): tot[f"mapping/{arm}/{k}"] += v
        for k, v in r["zero_items"].items(): tot["zero_items/" + k] += v
        tot["provider_calls"] += r["provider_calls"]["log_off"]; tot["provider_calls_expected"] += r["provider_calls"]["expected"]
        maxdiff = max(maxdiff, r["max_abs_logit_difference_zero_items"])
    a = np.memmap(d / "a_rows.f32", "<f4", "r").reshape(-1, width)
    idx = {}
    for l in open(d / "a_rows.index.jsonl"):
        j = json.loads(l); idx[(j["cell"], j["position"], j["layer"])] = j["row"]
    for l in open(d / "firing.jsonl"):
        f = json.loads(l); it = items[f["item"]]
        row = a[idx[(f["cell"], f["position"], f["layer"])]].astype(np.float64)
        x = float(np.dot(keys[f["item"]], row)); g = gate(it, x)
        n4["rows"] += 1
        n4["max_abs_x_diff"] = max(n4["max_abs_x_diff"], abs(x - f["x"]))
        n4["max_rel_x_diff"] = max(n4["max_rel_x_diff"], abs(x - f["x"]) / max(abs(x), 1e-300))
        n4["gate_value_max_abs_diff"] = max(n4["gate_value_max_abs_diff"], abs(g - f["g"]))
        if (g != 0) != (f["g"] != 0): n4["fired_set_mismatch"] += 1
        (n4["fired"] if f["g"] != 0 else n4["not_fired"])[f["item"]] += 1
        if it["shape"] != "L" and abs(x - it["rho"]) < EPS: n4["near_threshold"].append(f)
        xs[f["item"]].append(x)
n4["fired"] = dict(n4["fired"]); n4["not_fired"] = dict(n4["not_fired"])
n4["x_summary"] = {k: {"min": min(v), "median": float(np.median(v)), "max": max(v)} for k, v in xs.items()}

# Cross-build: main-branch build against the research-branch runner's Q2 records.
old = {}
for l in open(root / "q2-rerun-a.jsonl"):
    r = json.loads(l); old[r["id"]] = r["step_logit_sha256"][: r["n"]]
cross = sum(1 for c in logit_sha for a_, b_ in zip(logit_sha[c], old[c]) if a_ != b_)
cross_n = sum(len(old[c]) for c in logit_sha)

# Repeat: shard 0 in a second process.
rep = {"cells": 0, "capture_differs": 0, "logits_differ": 0}
for l in open(root / "q4-repeat0/records.jsonl"):
    r = json.loads(l); rep["cells"] += 1
    rep["capture_differs"] += cap_sha[r["id"]] != r["capture_sha256"]
    rep["logits_differ"] += logit_sha[r["id"]] != r["step_logit_sha256"]

out = {"cells": cells, "token_steps": steps, "totals": dict(sorted(tot.items())), "max_abs_logit_difference_zero_items": maxdiff,
       "n4_independent": n4, "cross_build": {"steps": cross_n, "differing": cross}, "repeat": rep,
       "runner_sha256": json.load(open(root / "q4-shard0/manifest.json"))["executable_sha256"],
       "env": json.load(open(root / "q4-shard0/manifest.json"))["env"]}
json.dump(out, open(sys.argv[2], "w"), indent=1); print(json.dumps(out, indent=1))
