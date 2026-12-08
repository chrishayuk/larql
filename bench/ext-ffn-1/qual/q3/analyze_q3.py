"""Reduce q3_raw.json to q3_report.json. Readouts as fixed in Q3-rules.md."""
import json, os, statistics as st
import torch

OUT = os.path.expanduser("~/chris-models/ext-ffn-1-qual/q3")
HERE = os.path.dirname(os.path.abspath(__file__))
raw = json.load(open(os.path.join(OUT, "q3_raw.json")))
facts = {f["index"]: f for f in raw["facts"]}
res = raw["results"]
mean = lambda xs: sum(xs) / len(xs) if xs else None

conv = []
for level in (1.0, 3.0, 5.0):
    rs = [r for r in res if r["level"] == level]
    conv.append({
        "level": level, "runs": len(rs), "converged": sum(r["converged"] for r in rs),
        "installed": sum(r["installed"] for r in rs),
        "steps_median": st.median(r["steps"] for r in rs), "steps_max": max(r["steps"] for r in rs),
        "v_norm_rel_median": st.median(r["v_norm_rel"] for r in rs),
        "v_norm_rel_range": [min(r["v_norm_rel"] for r in rs), max(r["v_norm_rel"] for r in rs)],
    })

gain = []
for level in (1.0, 3.0, 5.0):
    row = {"level": level}
    for key in ("first", "cont"):
        L, E = [], []
        for r in res:
            if r["level"] == level and r["seed"] == 1:
                L.append(mean(r["recall"][key]))
                E.append(mean(facts[r["fact"]]["empty"][key]))
        row[key] = {"recall_L": mean(L), "recall_empty": mean(E), "gain": mean(L) - mean(E),
                    "per_fact_L": L}
    gain.append(row)

seeds = []
for f in facts:
    for level in (1.0, 3.0, 5.0):
        a = next(r for r in res if r["fact"] == f and r["level"] == level and r["seed"] == 1)
        b = next(r for r in res if r["fact"] == f and r["level"] == level and r["seed"] == 2)
        va = torch.load(os.path.join(OUT, f"v_f{f}_m{int(level)}_s1.pt"))
        vb = torch.load(os.path.join(OUT, f"v_f{f}_m{int(level)}_s2.pt"))
        seeds.append({"fact": f, "level": level,
                      "cosine": float(torch.nn.functional.cosine_similarity(va, vb, dim=0)),
                      "norm_ratio": float(vb.norm() / va.norm()),
                      "recall_first_diff": mean(b["recall"]["first"]) - mean(a["recall"]["first"]),
                      "recall_cont_diff": mean(b["recall"]["cont"]) - mean(a["recall"]["cont"]),
                      "paraphrases_first_disagree": sum(x != y for x, y in zip(a["recall"]["first"], b["recall"]["first"]))})
seed_summary = {
    "cosine_median": st.median(s["cosine"] for s in seeds),
    "cosine_range": [min(s["cosine"] for s in seeds), max(s["cosine"] for s in seeds)],
    "max_abs_recall_first_diff": max(abs(s["recall_first_diff"]) for s in seeds),
    "mean_abs_recall_first_diff": mean([abs(s["recall_first_diff"]) for s in seeds]),
    "max_abs_recall_cont_diff": max(abs(s["recall_cont_diff"]) for s in seeds),
    "mean_abs_recall_cont_diff": mean([abs(s["recall_cont_diff"]) for s in seeds]),
}
san = raw["log"]["sanity"]
sanity = {"n": len(san), "greedy_agree": sum(s["ref_next"] == s["larql_next"] for s in san),
          "max_abs_gap_diff": max(abs(s["ref_gap"] - s["larql_gap"]) for s in san),
          "max_abs_top1_logit_diff": max(abs(s["ref_top1_logit"] - s["larql_top1_logit"]) for s in san)}
facts_out = [{k: f[k] for k in ("index", "subject", "relation", "target", "target_prob_unedited", "gap_unedited",
                                "x_at_insertion", "fnorm", "subject_last")}
             | {"x_max_other_position": max(abs(x) for i, x in enumerate(f["x_all_positions"][0] if isinstance(f["x_all_positions"][0], list) else f["x_all_positions"]) if i != f["subject_last"]),
                "empty_recall_first": mean(f["empty"]["first"]), "empty_recall_cont": mean(f["empty"]["cont"])}
             for f in raw["facts"]]
rep = {"scope": "EXT-FFN-1 Q3: arm L optimiser convergence in the f32 PyTorch reference. Not installation in LARQL (N7 not run). Gain is a planning input only.",
       "log": {k: v for k, v in raw["log"].items() if k != "sanity"}, "facts": facts_out,
       "convergence": conv, "gain_seed1": gain, "seed_stability": seed_summary, "seed_pairs": seeds,
       "sanity_vs_larql_bf16": sanity, "sanity_rows": san,
       "runs": [{k: r[k] for k in ("fact", "level", "seed", "converged", "steps", "final_gap", "v_norm_rel",
                                    "installed", "gap_at", "max_abs_gap_error_after_50", "seconds")}
                | {"recall_first": mean(r["recall"]["first"]), "recall_cont": mean(r["recall"]["cont"])} for r in res]}
json.dump(rep, open(os.path.join(HERE, "q3_report.json"), "w"), indent=1)
print(json.dumps({k: rep[k] for k in ("convergence", "gain_seed1", "seed_stability", "sanity_vs_larql_bf16", "facts")}, indent=1))
