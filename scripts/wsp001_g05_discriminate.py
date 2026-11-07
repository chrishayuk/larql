"""WSP-001 G0.5 verdict: is LARQL's disagreement with R0 small next to the p50c edit's effect?

    python scripts/wsp001_g05_discriminate.py <protocol.json> <c1 results.json> <R0-base dir> <R0-edited dir>
                                              <larql G0.4 out dir> <identity.json> <out g05_results.json>

Rule: docs/wsp-001-stage2.md G0.5 (fixed 2026-11-05, near-zero rule 2026-11-06), applied over every
position of C-1 sets A and B together. Per-set and per-kind figures are reported, never gated.

  numerator   = max over positions of rel_rms(LARQL-base vs R0-base)
  denominator = median over positions of rel_rms(R0-edited vs R0-base)
  plane PASS  : numerator <= 0.1 * denominator
  logits also : max KL(R0-base || LARQL-base) <= 0.1 * median KL(R0-base || R0-edited)
  INDISTINGUISHABLE : denominator <= the plane's C-1 rel_rms tolerance (checked first; fails the gate)
  EXECUTION_ERROR   : measurable denominator, a condition above fails

Numerator sources (LARQL G0.4 outputs, unchanged):
  L15, L19     : prefill dump, every position
  final_norm   : prefill dump, LAST position only (G0.4's declared dump-surface limitation)
  logits       : max over both the teacher-forced arm (every position) and the prefill arm (last position)
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wsp001_c1_metrics as M  # noqa: E402  (frozen, unchanged)

RATIO = 0.1
PLANES = {"L15": 16, "L19": 20, "final_norm": 25}  # index into the [26, T, D] hidden stack
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)
CHUNK = 64


def dist(v):
    v = np.asarray(v, dtype=np.float64)
    d = {f"p{int(q * 100)}": float(np.quantile(v, q)) for q in QUANTILES}
    d["max"], d["n"] = float(v.max()), int(v.size)
    return d


def read_f32(path, rows, cols):
    a = np.fromfile(path, dtype="<f4")
    if a.size != rows * cols:
        raise SystemExit(f"{path}: {a.size} values, expected {rows}x{cols}")
    return a.reshape(rows, cols)


def logits_chunked(ref, cand):
    acc = {}
    for i in range(0, ref.shape[0], CHUNK):
        for k, v in M.logit_metrics(ref[i:i + CHUNK], cand[i:i + CHUNK]).items():
            acc.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in acc.items()}


def main(protocol_path, c1_results, r0_base, r0_edit, lq, identity_path, out):
    proto = json.load(open(protocol_path))
    T = json.load(open(c1_results))["tolerance"]
    ident = json.load(open(identity_path))
    if not all(ident["checks"].values()):
        raise SystemExit(f"identity precondition failed: {ident['checks']}")
    edit_run = json.load(open(os.path.join(r0_edit, "run.json")))
    base_run = json.load(open(os.path.join(r0_base, "run.json")))
    if edit_run["config"] != base_run["config"]:
        raise SystemExit("R0-edited was not run under R0's configuration")

    # rows[(plane, quantity)] = list of (set, kind, per-position array)
    rows = {}

    def add(plane, qty, s, v):
        rows.setdefault((plane, qty), []).append((s["set"], s["kind"], np.atleast_1d(np.asarray(v, dtype=np.float64))))

    top1_flip = []
    for n in ("A", "B"):
        for s in proto["sets"][n]:
            sid, Tn = s["id"], s["length"]
            hb = np.load(os.path.join(r0_base, f"{sid}.hidden.npy"), mmap_mode="r")
            he = np.load(os.path.join(r0_edit, f"{sid}.hidden.npy"), mmap_mode="r")
            lb = np.load(os.path.join(r0_base, f"{sid}.logits.npy"), mmap_mode="r")
            le = np.load(os.path.join(r0_edit, f"{sid}.logits.npy"), mmap_mode="r")
            D, V = hb.shape[2], lb.shape[1]
            pdir = os.path.join(lq, sid, "P")
            for p, i in PLANES.items():
                add(p, "edit", s, M.plane_metrics(hb[i], he[i])["rel_rms"])
                if p == "final_norm":
                    cand, ref = read_f32(os.path.join(pdir, "final_norm.f32"), 1, D), hb[i][-1:]
                else:
                    cand, ref = read_f32(os.path.join(pdir, f"layer_{i:03d}.f32"), Tn, D), hb[i]
                add(p, "larql", s, M.plane_metrics(ref, cand)["rel_rms"])
            em = logits_chunked(lb, le)
            add("logits", "edit", s, em["rel_rms"])
            add("logits_kl", "edit", s, em["kl_ref_cand"])
            top1_flip.append((s["set"], s["kind"], ~em["top1_agree"].astype(bool)))
            tf = np.memmap(os.path.join(lq, f"{sid}.tf_logits.f32"), dtype="<f4", mode="r", shape=(Tn, V))
            lt = logits_chunked(lb, tf)
            lp = M.logit_metrics(lb[-1:], read_f32(os.path.join(pdir, "logits.f32"), 1, V))
            add("logits", "larql", s, np.concatenate([lt["rel_rms"], lp["rel_rms"]]))
            add("logits_kl", "larql", s, np.concatenate([lt["kl_ref_cand"], lp["kl_ref_cand"]]))
            print(f"{sid} done", flush=True)

    def pooled(plane, qty, sel=lambda st, k: True):
        return np.concatenate([v for st, k, v in rows[(plane, qty)] if sel(st, k)])

    kinds = sorted({s["kind"] for n in ("A", "B") for s in proto["sets"][n]})
    planes_out, verdict = {}, True
    for p in ("L15", "L19", "final_norm", "logits"):
        num, den = float(pooled(p, "larql").max()), float(np.median(pooled(p, "edit")))
        tol = T[p]["rel_rms"]
        res = {"numerator_max_larql_rel_rms": num, "denominator_median_edit_rel_rms": den,
               "ratio": num / den if den > 0 else float("inf"), "c1_rel_rms_tolerance": tol,
               "numerator_over_c1_tolerance": num / tol, "denominator_over_c1_tolerance": den / tol}
        conds = [res["ratio"] <= RATIO]
        if p == "logits":
            knum, kden = float(pooled("logits_kl", "larql").max()), float(np.median(pooled("logits_kl", "edit")))
            res["kl"] = {"numerator_max_kl_base_larql": knum, "denominator_median_kl_base_edited": kden,
                         "ratio": knum / kden if kden > 0 else float("inf"), "c1_kl_tolerance": T["logits"]["kl_ref_cand"]}
            conds.append(res["kl"]["ratio"] <= RATIO)
        if den <= tol:
            res["outcome"] = "INDISTINGUISHABLE"
        elif all(conds):
            res["outcome"] = "PASS"
        else:
            res["outcome"] = "EXECUTION_ERROR"
        verdict &= res["outcome"] == "PASS"
        qtys = [("rel_rms", p)] + ([("kl", "logits_kl")] if p == "logits" else [])
        res["reporting"] = {
            m: {"edit": {"all": dist(pooled(key, "edit")),
                         **{f"set_{n}": dist(pooled(key, "edit", lambda st, k, n=n: st == n)) for n in ("A", "B")},
                         **{f"kind_{k}": dist(pooled(key, "edit", lambda st, kk, k=k: kk == k)) for k in kinds}},
                "larql_vs_R0": {"all": dist(pooled(key, "larql")),
                                **{f"set_{n}": dist(pooled(key, "larql", lambda st, k, n=n: st == n)) for n in ("A", "B")},
                                **{f"kind_{k}": dist(pooled(key, "larql", lambda st, kk, k=k: kk == k)) for k in kinds}}}
            for m, key in qtys}
        planes_out[p] = res

    flips = {"all": float(np.concatenate([v for _, _, v in top1_flip]).mean()),
             **{f"kind_{k}": float(np.concatenate([v for _, kk, v in top1_flip if kk == k]).mean()) for k in kinds}}
    result = {"rule": "docs/wsp-001-stage2.md G0.5", "ratio_threshold": RATIO, "identity": ident["checks"],
              "r0_edited_observed": {k: edit_run["observed"][k] for k in ("param_dtypes", "attn_implementation", "prefill_kernels",
                                                                            "weights_exact", "torch_threads")},
              "planes": planes_out, "informational_edit_top1_flip_rate": flips,
              "verdict": "PASS" if verdict else "FAIL"}
    json.dump(result, open(out, "w"), indent=1)
    print(json.dumps({"verdict": result["verdict"], **{p: {k: r[k] for k in ("outcome", "numerator_max_larql_rel_rms",
                      "denominator_median_edit_rel_rms", "ratio")} | ({"kl_ratio": r["kl"]["ratio"]} if "kl" in r else {})
                      for p, r in planes_out.items()}}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:8])
