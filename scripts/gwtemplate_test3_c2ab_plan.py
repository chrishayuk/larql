"""Test 3 amendment C2AB-1: plan and vector-store builder (development only, L1 only).

    gwtemplate_test3_c2ab_plan.py OUT_DIR

It builds the inventory of `docs/gw-template-factorial-test3-c2ab-amendment.md` §2:
236 development cells × (ID, C2, C2A, C2B) at L1 = 944 arms. Vectors come from
the qualified extended builder (`gwtemplate_test3_candidates_c2ab.py`), which
delegates ID and C2 to v1, over the qualified Stage 1b capture. There are four
shards, one per (relation, phrasing). OUT_DIR must not exist.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_test3_candidates as v1  # noqa: E402
import gwtemplate_test3_candidates_c2ab as c2ab  # noqa: E402

GF = ROOT / "output/gw-template-factorial"
STAGE1B = GF / "test3-capture-01"
T2 = GF / "test2-02"
TOP_K = 64
SHARDS = [(r, p) for r in v1.RELATIONS for p in ("P2", "P3")]
ARMS = ("C2", "C2A", "C2B")


def shard_name(rel, ph):
    return f"{'capital' if rel == 'capital' else 'currency'}-{ph}"


def build(out: Path) -> dict:
    out.mkdir(parents=False)
    t0 = time.time()
    cap_plan = json.loads((STAGE1B / "capture-plan.json").read_text())
    t2 = json.loads((T2 / "plan.json").read_text())
    cap = v1.Capture.load(STAGE1B / "capture", cap_plan)
    dev = sorted({r["country"] for r in cap_plan["runs"].values()})
    fit, val = v1.split(dev)
    fa, fb = v1.halves(fit)
    b = c2ab.Builder(cap, fit)
    layers = cap_plan["layers"]
    hidden = next(iter(cap._w.values())).shape[2]
    cset = next(iter(t2["candidate_sets"]))
    shards = []
    for rel, ph in SHARDS:
        st = v1.Store(hidden)
        targets = []
        runs = sorted(r for r in cap_plan["runs"] if r.startswith(f"{rel}|{ph}|"))
        for rid in runs:
            _, _, Y = rid.split("|")
            win = cap_plan["runs"][rid]["window"]

            def add(v, rec):
                return {f"{l}|{win[j]}": st.add(v[l, j], rec, l, j, win[j], cap, source_slot=j)
                        for l in range(layers) for j in range(len(win))}

            v, rec = b.reference("ID", Y, rel, ph)
            arms = [{"name": "ID-window-L1", "from_layer": 1, "target_span": win, "identity": True, "vectors": add(v, rec)}]
            for kind in ARMS:
                v, rec = b.candidate(kind, Y, rel, ph)
                arms.append({"name": f"{kind}-window-L1", "from_layer": 1, "target_span": win, "vectors": add(v, rec)})
            targets.append({"id": f"c2ab|{rid}", "run": rid, "candidate_set": cset, "relation": rel, "phrasing": ph,
                            "country": Y, "population": "fit" if Y in fit else "validation",
                            "halves": [fa, fb], "arms": arms})
        name = shard_name(rel, ph)
        store_file = out / f"store-{name}.f32"
        store_sha = st.write(store_file)
        (out / f"index-{name}.json").write_text(json.dumps(st.index, sort_keys=True) + "\n")
        plan = {"schema": "larql.gwtemplate.test3-derived-plan.v1", "container": cap_plan["container"],
                "tokenizer_sha256": cap_plan["tokenizer_sha256"], "layers": layers, "top_k": TOP_K,
                "kv_dump": False, "holdout": cap_plan["holdout"], "candidate_sets": t2["candidate_sets"],
                "vector_store": {"file": str(store_file), "sha256": store_sha, "hidden": hidden,
                                 "index": {k: {kk: e[kk] for kk in ("offset", "sha256", "recipe_sha256")}
                                           for k, e in st.index.items()}},
                "runs": {r: {k: cap_plan["runs"][r][k] for k in ("country", "tokens", "window", "window_ids",
                                                                   "expected_step_logit_sha256")} for r in runs},
                "targets": targets}
        (out / f"plan-{name}.json").write_text(json.dumps(plan) + "\n")
        shards.append({"name": name, "relation": rel, "phrasing": ph, "plan": f"plan-{name}.json",
                       "index": f"index-{name}.json", "store": store_file.name, "store_sha256": store_sha,
                       "vectors": len(st.index), "targets": len(targets),
                       "arms": sum(len(t["arms"]) for t in targets), "output": f"out-{name}.jsonl"})
        print(f"built {name}: {len(targets)} targets, {len(st.index)} vectors", flush=True)
    return {"shards": shards, "population": {"development": dev, "fit": fit, "validation": val, "fit_halves": [fa, fb]},
            "build_seconds": time.time() - t0, "hidden": hidden, "layers": layers}


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    print(json.dumps(build(Path(sys.argv[1])), indent=1)[:2000])
