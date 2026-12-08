"""WSP-001 C-1 supplementary report: which floor configuration dominates each tolerance.

    python scripts/wsp001_c1_dominance.py <protocol.json> <runs dir> <out dominance.json>

POST-FREEZE REPORTING ADDITION (requested 2026-11-05 after the freeze). It does not change the frozen
rule, the tolerances, or the validation verdict; it imports the frozen analyzer's functions unchanged
and only reports:

  - for each (plane, gated metric), the set-A worst value per floor config and the config that sets F;
  - the dominance ratio F / (second-largest config's worst value): how much one config inflates T;
  - leave-one-out T: what T would be without each config. INFORMATIONAL ONLY: adopting any of these
    would be a revised rule, which by the protocol must be labelled and validated on set C.
"""
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wsp001_c1_analyze as A  # noqa: E402  (frozen module, imported unchanged)


def main(protocol_path, runs, out):
    proto = json.load(open(protocol_path))
    k = proto["tolerance_rule"]["k"]
    seqs = [s["id"] for s in proto["sets"]["A"]]
    present = [c["id"] for c in proto["configs"] if c["role"] == "floor" and A.done(runs, c["id"])]
    planes = {c: A.plane_table(runs, "R0", c, seqs) for c in present}
    logits = {c: A.logit_table(runs, "R0", c, seqs) for c in present}

    rows = []
    for p in A.PLANE_NAMES + ["logits"]:
        metrics = A.GATED_LOGITS + ("max_abs",) if p == "logits" else A.GATED_PLANE
        for m in metrics:
            per = {c: float(np.max(logits[c][m] if p == "logits" else planes[c][p][m])) for c in present}
            ranked = sorted(per.items(), key=lambda kv: -kv[1])
            top, second = ranked[0], ranked[1] if len(ranked) > 1 else (None, 0.0)
            rows.append({
                "plane": p, "metric": m, "F": top[1], "T_frozen": k * top[1], "dominant": top[0],
                "second": second[0], "dominance_ratio": (top[1] / second[1]) if second[1] > 0 else None,
                "worst_by_config": per,
                "T_leave_one_out_INFORMATIONAL": {c: k * max(v for cc, v in per.items() if cc != c) for c in present},
            })
    summary = {
        "dominant_counts": dict(Counter(r["dominant"] for r in rows)),
        "rows_with_dominance_ratio_over_3": [
            {"plane": r["plane"], "metric": r["metric"], "dominant": r["dominant"], "ratio": r["dominance_ratio"]}
            for r in rows if r["dominance_ratio"] and r["dominance_ratio"] > 3],
        "note": "Frozen tolerances are unchanged. Leave-one-out values are not adopted; any adoption is a revised rule validated on set C.",
    }
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
