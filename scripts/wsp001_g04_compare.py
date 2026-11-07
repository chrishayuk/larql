"""WSP-001 G0.4 verdict: LARQL (P / TF / G arms) against R0, with C-1's tolerances unchanged.

    python scripts/wsp001_g04_compare.py <protocol.json> <c1 results.json> <R0 run dir> <larql out dir> <preconditions.json> <out g04_results.json>

Never reads the H-bf16 diagnostic arm.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wsp001_c1_metrics as M  # noqa: E402  (frozen, unchanged)

LAYER_PLANES = ["embedding"] + [f"L{i}" for i in range(24)]
GATED_PLANE = ("rel_rms", "one_minus_cos", "max_abs_over_rms")
GATED_LOGITS = ("rel_rms", "one_minus_cos", "max_abs_over_rms", "kl_ref_cand")
CHUNK = 64


def read_f32(path, rows, cols):
    a = np.fromfile(path, dtype="<f4")
    if a.size != rows * cols:
        raise SystemExit(f"{path}: {a.size} values, expected {rows}x{cols}")
    return a.reshape(rows, cols)


def logit_metrics_chunked(ref, cand):
    acc = {}
    for i in range(0, ref.shape[0], CHUNK):
        for k, v in M.logit_metrics(ref[i:i + CHUNK], cand[i:i + CHUNK]).items():
            acc.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in acc.items()}


def cat(dicts):
    out = {}
    for d in dicts:
        for k, v in d.items():
            out.setdefault(k, []).append(np.atleast_1d(v))
    return {k: np.concatenate(v) for k, v in out.items()}


def main(protocol_path, c1_results, r0_dir, lq, pre_path, out):
    proto = json.load(open(protocol_path))
    c1 = json.load(open(c1_results))
    T, tau = c1["tolerance"], c1["tau"]
    pre = json.load(open(pre_path))
    if not all(pre["checks"].values()):
        raise SystemExit(f"precondition failed: {pre['checks']}")
    r0_greedy = json.load(open(os.path.join(r0_dir, "run.json")))["greedy"]
    lq_greedy = json.load(open(os.path.join(lq, "greedy.json")))

    result = {"tolerance_source": c1_results, "tau": tau, "preconditions": pre, "sets": {}}
    verdict = True
    for n in ("A", "B"):
        planes = {p: [] for p in LAYER_PLANES + ["final_norm_last"]}
        P_logits, TF_logits, first_over, misses, greedy = [], [], {}, [], {}
        for s in proto["sets"][n]:
            sid, ids = s["id"], [int(x) for x in s["ids"]]
            Tn = len(ids)
            pdir = os.path.join(lq, sid, "P")
            man = json.load(open(os.path.join(pdir, "layer_dump.json")))
            if man["token_ids"] != ids:
                raise SystemExit(f"{sid}: manifest token ids differ from protocol")
            r0h = np.load(os.path.join(r0_dir, f"{sid}.hidden.npy"), mmap_mode="r")
            r0l = np.load(os.path.join(r0_dir, f"{sid}.logits.npy"), mmap_mode="r")
            D, V = r0h.shape[2], r0l.shape[1]
            first_over[sid] = None
            for i, p in enumerate(LAYER_PLANES):
                lp = read_f32(os.path.join(pdir, f"layer_{i:03d}.f32"), Tn, D)
                m = M.plane_metrics(r0h[i], lp)
                planes[p].append(m)
                if first_over[sid] is None and float(np.max(m["rel_rms"])) > T[p]["rel_rms"]:
                    first_over[sid] = p
            fn = read_f32(os.path.join(pdir, "final_norm.f32"), 1, D)
            planes["final_norm_last"].append(M.plane_metrics(r0h[25][-1:], fn))
            P_logits.append(M.logit_metrics(r0l[-1:], read_f32(os.path.join(pdir, "logits.f32"), 1, V)))
            tf = np.memmap(os.path.join(lq, f"{sid}.tf_logits.f32"), dtype="<f4", mode="r", shape=(Tn, V))
            TF_logits.append(logit_metrics_chunked(r0l, tf))
            if sid in r0_greedy:
                ref = r0_greedy[sid]
                greedy[sid] = M.greedy_agreement([x["id"] for x in ref], lq_greedy[sid], [x["margin"] for x in ref])
                g = greedy[sid]
                if g["first_divergence"] is not None and g["ref_margin_at_divergence"] >= tau:
                    misses.append({"check": "greedy", "prompt": sid, **g})
            print(f"{n} {sid} first plane over rel_rms T: {first_over[sid]}", flush=True)

        tables = {p: cat(v) for p, v in planes.items()}
        tol_of = lambda p: T["final_norm"] if p == "final_norm_last" else T[p]  # noqa: E731
        for p, t in tables.items():
            for m in GATED_PLANE:
                v = float(np.max(t[m]))
                if v > tol_of(p)[m]:
                    misses.append({"check": "plane", "plane": p, "metric": m, "value": v, "tolerance": tol_of(p)[m]})
        for arm, lt in (("P_last", cat(P_logits)), ("TF_all", cat(TF_logits))):
            for m in GATED_LOGITS:
                v = float(np.max(lt[m]))
                if v > T["logits"][m]:
                    misses.append({"check": "logits", "arm": arm, "metric": m, "value": v, "tolerance": T["logits"][m]})
            bad = (~lt["top1_agree"].astype(bool)) & (lt["ref_margin"] >= tau)
            if bad.any():
                misses.append({"check": "top1", "arm": arm, "positions": int(bad.sum()),
                               "max_margin_of_violation": float(lt["ref_margin"][bad].max()), "tau": tau})
            tables[f"logits_{arm}"] = lt

        depth = {p: {"p50": float(np.quantile(tables[p]["rel_rms"], 0.5)), "p99": float(np.quantile(tables[p]["rel_rms"], 0.99)),
                     "max": float(np.max(tables[p]["rel_rms"])), "T": tol_of(p)["rel_rms"]} for p in LAYER_PLANES + ["final_norm_last"]}
        usage = {p: {m: float(np.max(tables[p][m])) / tol_of(p)[m] if tol_of(p)[m] > 0 else (0.0 if float(np.max(tables[p][m])) == 0 else float("inf"))
                     for m in GATED_PLANE} for p in LAYER_PLANES + ["final_norm_last"]}
        logit_summ = {arm: {m: M.summarise(tables[f"logits_{arm}"][m]) for m in GATED_LOGITS + ("max_abs", "top1_agree")}
                      for arm in ("P_last", "TF_all")}
        ok = not misses
        verdict &= ok
        result["sets"][n] = {"pass": ok, "misses": misses, "first_plane_over_rel_rms_T": first_over, "depth_rel_rms": depth,
                             "usage_max_over_T": usage, "logits": logit_summ, "greedy": greedy}
    result["verdict"] = "PASS" if verdict else "FAIL"
    json.dump(result, open(out, "w"), indent=1, default=float)
    print(json.dumps({"verdict": result["verdict"], **{n: {"pass": r["pass"], "misses": len(r["misses"])} for n, r in result["sets"].items()}}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:7])
