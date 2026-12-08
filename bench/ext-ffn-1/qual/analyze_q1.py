#!/usr/bin/env python3
"""EXT-FFN-1 Q1/Q2 analysis: baseline margins of candidate non-target prompts, and run-to-run identity.

Reads only the natural-run records of the qualification bank. No fact, edit or operand exists.
"""
import collections
import json
import os
import sys
from pathlib import Path

import numpy as np

OUT = Path(os.path.expanduser("~/chris-models/ext-ffn-1-qual"))
THRESHOLDS = (0.25, 0.5, 1.0, 2.0)
NEEDED = 50


def load(name):
    return {r["id"]: r for r in map(json.loads, open(OUT / name))}


plans = {}
for k in range(4):
    for c in json.loads((OUT / f"q1-shard{k}.json").read_text())["cells"]:
        plans[c["id"]] = c["meta"]
q1 = {}
for k in range(4):
    q1.update(load(f"q1-shard{k}.jsonl"))
assert set(q1) == set(plans), "missing cells"
margin = {i: r["readout"]["top_k_logits"][0] - r["readout"]["top_k_logits"][1] for i, r in q1.items()}
report = {"cells": len(q1), "classes": {}}
print(f"cells {len(q1)}")
print(f"{'class':8} {'n':>4} {'min':>6} {'q10':>6} {'q25':>6} {'median':>6} {'q75':>6} {'max':>6} | "
      + " ".join(f"<{t:<4}" for t in THRESHOLDS) + " | prompts needed for 50 under 0.5")
groups = collections.defaultdict(list)
for i, m in margin.items():
    groups[plans[i]["class"]].append(m)
    groups["all"].append(m)
for name in ("known", "fict", "open", "text", "all"):
    v = np.array(groups[name])
    share = {t: float((v < t).mean()) for t in THRESHOLDS}
    need = int(np.ceil(NEEDED / share[0.5])) if share[0.5] else None
    report["classes"][name] = {"n": len(v), "quantiles": [round(float(x), 3) for x in np.quantile(v, [0, .1, .25, .5, .75, 1])],
                               "share_below": {str(t): round(s, 3) for t, s in share.items()},
                               "prompts_for_50_below_0.5": need}
    q = np.quantile(v, [0, .1, .25, .5, .75, 1])
    print(f"{name:8} {len(v):4d} " + " ".join(f"{x:6.2f}" for x in q) + " | "
          + " ".join(f"{share[t]:5.2f}" for t in THRESHOLDS) + f" | {need}")
by_rel = collections.defaultdict(list)
for i, m in margin.items():
    if plans[i]["class"] in ("known", "fict"):
        by_rel[(plans[i]["class"], plans[i]["relation"])].append(m)
print("\nmedian margin by class and relation:")
for key in sorted(by_rel):
    print(f"  {key[0]:6} {key[1]:9} n={len(by_rel[key]):2d} median={np.median(by_rel[key]):5.2f} "
          f"below 0.5: {np.mean(np.array(by_rel[key]) < 0.5):.2f}")
report["by_relation"] = {f"{a}/{b}": round(float(np.median(v)), 3) for (a, b), v in by_rel.items()}

if len(sys.argv) > 1:
    print("\nQ2 determinism: step-logit hashes of re-runs against the first run")
    report["q2"] = {}
    for name in sys.argv[1:]:
        rerun = load(name)
        steps = sum(len(r["step_logit_sha256"]) for r in rerun.values())
        same = sum(a == b for i, r in rerun.items() for a, b in zip(r["step_logit_sha256"], q1[i]["step_logit_sha256"]))
        cells_same = sum(r["step_logit_sha256"] == q1[i]["step_logit_sha256"] for i, r in rerun.items())
        report["q2"][name] = {"cells": len(rerun), "cells_identical": cells_same, "steps": steps, "steps_identical": same}
        print(f"  {name}: {cells_same}/{len(rerun)} cells bit-identical; {same}/{steps} steps")
Path(__file__).with_name("q1_q2_report.json").write_text(json.dumps(report, indent=1))
