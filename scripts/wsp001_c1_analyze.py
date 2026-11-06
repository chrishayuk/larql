"""Derive the WSP-001 C-1 tolerances from set A and validate them on set B, by the frozen rule.

    python scripts/wsp001_c1_analyze.py <protocol.json> <runs dir> <out results.json>

Reads only completed runs. A configuration whose run is missing or failed is listed by name and
excluded from the floor; it is never replaced by another measurement.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wsp001_c1_metrics as M  # noqa: E402

PLANE_NAMES = ["embedding"] + [f"L{i}" for i in range(24)] + ["final_norm"]
GATED_PLANE = ("rel_rms", "one_minus_cos", "max_abs_over_rms")
GATED_LOGITS = ("rel_rms", "one_minus_cos", "max_abs_over_rms", "kl_ref_cand")
REPORTED = ("rms_err", "max_abs", "elem_rel_max", "elem_rel_p99")


def done(runs, cid):
    return os.path.exists(os.path.join(runs, cid, "run.json"))


def plane_table(runs, ref, cand, seqs):
    """{plane: {metric: per-position array concatenated over seqs}}"""
    acc = {p: {} for p in PLANE_NAMES}
    for s in seqs:
        a = np.load(os.path.join(runs, ref, f"{s}.hidden.npy"), mmap_mode="r")
        b = np.load(os.path.join(runs, cand, f"{s}.hidden.npy"), mmap_mode="r")
        for i, p in enumerate(PLANE_NAMES):
            m = M.plane_metrics(a[i], b[i])
            for k, v in m.items():
                acc[p].setdefault(k, []).append(v)
    return {p: {k: np.concatenate(v) for k, v in d.items()} for p, d in acc.items()}


def logit_table(runs, ref, cand, seqs):
    acc = {}
    for s in seqs:
        f = os.path.join(runs, cand, f"{s}.logit_metrics_vs_{ref}.npz")
        if os.path.exists(f):
            m = dict(np.load(f))
        else:  # both full logits stored (R0 vs Y)
            m = M.logit_metrics(np.load(os.path.join(runs, ref, f"{s}.logits.npy"), mmap_mode="r"),
                                np.load(os.path.join(runs, cand, f"{s}.logits.npy"), mmap_mode="r"))
        for k, v in m.items():
            acc.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in acc.items()}


def worst(tables, plane, metric):
    return max(float(np.max(t[plane][metric])) for t in tables.values())


def depth_slope(table):
    p99 = np.array([np.quantile(table[f"L{i}"]["rel_rms"], 0.99) for i in range(24)])
    ok = p99 > 0
    if ok.sum() < 2:
        return {"p99_rel_rms_by_layer": p99.tolist(), "log10_slope_per_layer": None}
    slope = np.polyfit(np.arange(24)[ok], np.log10(p99[ok]), 1)[0]
    return {"p99_rel_rms_by_layer": p99.tolist(), "log10_slope_per_layer": float(slope)}


def main(protocol_path, runs, out):
    proto = json.load(open(protocol_path))
    rule = proto["tolerance_rule"]
    k = rule["k"]
    cos_cap = 1e-4
    seqs = {n: [s["id"] for s in proto["sets"][n]] for n in ("A", "B")}
    floors = [c["id"] for c in proto["configs"] if c["role"] == "floor"]
    present = [c for c in floors if done(runs, c)]
    missing = [c for c in floors if not done(runs, c)]
    if not done(runs, "R0"):
        raise SystemExit("R0 has not run")

    planes = {n: {c: plane_table(runs, "R0", c, seqs[n]) for c in present} for n in ("A", "B")}
    logits = {n: {c: logit_table(runs, "R0", c, seqs[n]) for c in present} for n in ("A", "B")}

    # ---- floor and tolerances from A
    floor, tol = {}, {}
    for p in PLANE_NAMES:
        floor[p] = {m: worst(planes["A"], p, m) for m in GATED_PLANE + REPORTED}
        tol[p] = {m: k * floor[p][m] for m in GATED_PLANE}
    floor["logits"] = {m: max(float(np.max(t[m])) for t in logits["A"].values()) for m in GATED_LOGITS + REPORTED}
    tol["logits"] = {m: k * floor["logits"][m] for m in GATED_LOGITS}
    tol["logits"]["one_minus_cos"] = min(tol["logits"]["one_minus_cos"], cos_cap)
    tau = 2.0 * k * floor["logits"]["max_abs"]

    # ---- validation on B (and the same checks on A, as calibration self-consistency)
    def check(n):
        misses = []
        for c in present:
            for p in PLANE_NAMES:
                for m in GATED_PLANE:
                    v = float(np.max(planes[n][c][p][m]))
                    if v > tol[p][m]:
                        misses.append({"config": c, "plane": p, "metric": m, "value": v, "tolerance": tol[p][m]})
            for m in GATED_LOGITS:
                v = float(np.max(logits[n][c][m]))
                if v > tol["logits"][m]:
                    misses.append({"config": c, "plane": "logits", "metric": m, "value": v, "tolerance": tol["logits"][m]})
            t = logits[n][c]
            bad = (~t["top1_agree"]) & (t["ref_margin"] >= tau)
            if bad.any():
                misses.append({"config": c, "plane": "logits", "metric": "top1_rule", "positions": int(bad.sum()),
                               "max_margin_of_violation": float(t["ref_margin"][bad].max()), "tau": tau})
        return misses

    def greedy_check(n):
        r0 = json.load(open(os.path.join(runs, "R0", "run.json")))["greedy"]
        res, misses = {}, []
        for c in present:
            g = json.load(open(os.path.join(runs, c, "run.json")))["greedy"]
            for sid in (s for s in seqs[n] if s in r0):
                ref = r0[sid]
                a = M.greedy_agreement([x["id"] for x in ref], [x["id"] for x in g[sid]], [x["margin"] for x in ref])
                res[f"{c}:{sid}"] = a
                if a["first_divergence"] is not None and a["ref_margin_at_divergence"] >= tau:
                    misses.append({"config": c, "prompt": sid, **a, "tau": tau})
        return res, misses

    greedy_A, greedy_miss_A = greedy_check("A")
    greedy_B, greedy_miss_B = greedy_check("B")
    miss_A, miss_B = check("A"), check("B")

    # ---- depth and yardstick (reporting only)
    depth = {n: {c: depth_slope(planes[n][c]) for c in present} for n in ("A", "B")}
    yard = {}
    if done(runs, "Y"):
        for c in ["R0"] + present:
            pt = plane_table(runs, "Y", c, seqs["A"])
            lt = logit_table(runs, "Y", c, seqs["A"])
            yard[c] = {"final_norm_rel_rms_max": float(pt["final_norm"]["rel_rms"].max()),
                       "L23_rel_rms_p99": float(np.quantile(pt["L23"]["rel_rms"], 0.99)),
                       "logits_rel_rms_max": float(lt["rel_rms"].max()), "logits_max_abs_max": float(lt["max_abs"].max()),
                       "logits_kl_max": float(lt["kl_ref_cand"].max()), "top1_agree_fraction": float(lt["top1_agree"].mean()),
                       "depth": depth_slope(pt)}

    per_config = {n: {c: {"logits": {m: M.summarise(logits[n][c][m]) for m in GATED_LOGITS + REPORTED + ("top1_agree", "top5_jaccard")},
                          "final_norm": {m: M.summarise(planes[n][c]["final_norm"][m]) for m in GATED_PLANE + REPORTED},
                          "embedding_max_abs": float(planes[n][c]["embedding"]["max_abs"].max())}
                      for c in present} for n in ("A", "B")}

    result = {
        "protocol_sha256_note": "see FREEZE.json",
        "floor_configs_present": present, "floor_configs_missing": missing,
        "k": k, "floor_A": floor, "tolerance": tol, "tau": tau,
        "validation_B": {"pass": not miss_B and not greedy_miss_B, "misses": miss_B, "greedy_misses": greedy_miss_B},
        "self_check_A": {"pass": not miss_A and not greedy_miss_A, "misses": miss_A, "greedy_misses": greedy_miss_A},
        "greedy": {"A": greedy_A, "B": greedy_B},
        "depth": depth, "yardstick_A": yard, "per_config": per_config,
    }
    json.dump(result, open(out, "w"), indent=1)
    print(json.dumps({"present": present, "missing": missing, "tau": tau,
                      "logits_tol": tol["logits"], "validation_B_pass": result["validation_B"]["pass"],
                      "B_misses": len(miss_B), "B_greedy_misses": len(greedy_miss_B)}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
