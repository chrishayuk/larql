#!/usr/bin/env python3
"""EXT-FFN-1 pre-freeze check: the r5 label rule under candidate non-inferiority margins.

Model-free. Every rate is a planning ASSUMPTION (see verdict_sim.py); no bank exists and no model
has been run. Differences are T minus L per fact; intervals are fact-level bootstrap, 95% two-sided,
so each non-inferiority reading is one-sided at 2.5%.
"""
import itertools
import json
from pathlib import Path

import numpy as np

from verdict_sim import BOOT, RECALL_BASE, SEED, SIMS, intervals, rates

RECALL_MARGINS = (0.025, 0.05, 0.075, 0.10, 0.125)
LEAK_MARGINS = (0.01, 0.025)
LEAK_BASE = 0.05
LABELS = ("T_DOMINATES", "T_ONE_ENDPOINT", "TRADEOFF", "L_ONE_ENDPOINT", "L_DOMINATES",
          "EQUIVALENT", "NO_DIFFERENCE")


def draw(rng, facts, k, m, recall_shift, leak_cut, paired):
    p_l = rates(rng, RECALL_BASE, (SIMS, facts))
    q_l = rates(rng, LEAK_BASE, (SIMS, facts))
    p_t = np.clip(p_l + recall_shift, 0, 1)
    q_t = q_l * (1 - leak_cut)
    u_r = rng.random((SIMS, facts, k), dtype=np.float32)
    u_q = rng.random((SIMS, facts, m), dtype=np.float32)
    v_r = u_r if paired else rng.random((SIMS, facts, k), dtype=np.float32)
    v_q = u_q if paired else rng.random((SIMS, facts, m), dtype=np.float32)
    d_recall = (v_r < p_t[..., None]).mean(2) - (u_r < p_l[..., None]).mean(2)
    d_leak = (v_q < q_t[..., None]).mean(2) - (u_q < q_l[..., None]).mean(2)
    idx = rng.integers(0, facts, size=(BOOT, facts))
    return intervals(d_recall.astype(np.float32), idx) + intervals(d_leak.astype(np.float32), idx)


def label(r_lo, r_hi, l_lo, l_hi, dr, dq):
    t_recall, l_recall = r_lo > 0, r_hi < 0           # detected better on recall
    t_leak, l_leak = l_hi < 0, l_lo > 0               # detected better on leakage
    t_recall_ni, l_recall_ni = r_lo > -dr, r_hi < dr
    t_leak_ni, l_leak_ni = l_hi < dq, l_lo > -dq
    trade = (t_leak & l_recall) | (t_recall & l_leak)
    t_dom = ((t_leak & t_recall_ni) | (t_recall & t_leak_ni)) & ~trade
    l_dom = ((l_leak & l_recall_ni) | (l_recall & l_leak_ni)) & ~trade
    t_one = (t_leak | t_recall) & ~trade & ~t_dom
    l_one = (l_leak | l_recall) & ~trade & ~l_dom
    none = ~(t_leak | t_recall | l_leak | l_recall)
    equiv = none & t_recall_ni & l_recall_ni & t_leak_ni & l_leak_ni
    out = np.full(r_lo.shape, 6)
    for code, mask in ((5, equiv), (4, l_dom), (3, l_one), (2, trade), (1, t_one), (0, t_dom)):
        out[mask] = code
    return out


def main():
    rng = np.random.default_rng(SEED + 1)
    scenarios = {
        "null: no difference": (0.0, 0.0),
        "leak halved, recall same": (0.0, 0.5),
        "leak halved, recall -0.05": (-0.05, 0.5),
        "leak halved, recall -0.10": (-0.10, 0.5),
        "leak halved, recall -0.15": (-0.15, 0.5),
        "recall +0.10, leak same": (0.10, 0.0),
    }
    rows = []
    for (name, (shift, cut)), facts, k, paired in itertools.product(
            scenarios.items(), (32, 64), (8, 16), (True, False)):
        ci = draw(rng, facts, k, 50, shift, cut, paired)
        half_width = float(np.mean((ci[1] - ci[0]) / 2))
        for dr, dq in itertools.product(RECALL_MARGINS, LEAK_MARGINS):
            lab = label(*ci, dr, dq)
            row = {n: round(float(np.mean(lab == i)), 3) for i, n in enumerate(LABELS)}
            row.update(scenario=name, facts=facts, k=k, m=50, paired=paired, recall_margin=dr,
                       leak_margin=dq, recall_ni_shown=round(float(np.mean(ci[0] > -dr)), 3),
                       recall_ci_half_width=round(half_width, 4))
            rows.append(row)
    Path(__file__).with_name("ni_sim.json").write_text(json.dumps(
        {"assumptions": {"sims": SIMS, "bootstrap": BOOT, "recall_base": RECALL_BASE,
                         "leak_base": LEAK_BASE, "m": 50}, "rows": rows}, indent=1))

    def show(title, scenario, dq, cols):
        print(f"\n{title}")
        print(f"{'facts':>5} {'K':>3} {'pair':>5} {'halfW':>6} | " + " ".join(f"{d:>7.3f}" for d in RECALL_MARGINS))
        for facts, k, paired in itertools.product((32, 64), (8, 16), (True, False)):
            sel = [r for r in rows if r["scenario"] == scenario and r["facts"] == facts and r["k"] == k
                   and r["paired"] == paired and r["leak_margin"] == dq]
            vals = " ".join(f"{sum(r[c] for c in cols):7.3f}" for r in sel)
            print(f"{facts:5d} {k:3d} {str(paired):>5} {sel[0]['recall_ci_half_width']:6.3f} | {vals}")

    show("POWER: T_DOMINATES when leak is halved and recall is truly the same, by recall margin",
         "leak halved, recall same", 0.01, ("T_DOMINATES",))
    for loss in ("0.05", "0.10", "0.15"):
        show(f"T_DOMINATES when leak is halved and recall truly falls {loss}, by recall margin",
             f"leak halved, recall -{loss}", 0.01, ("T_DOMINATES",))
    show("TRADEOFF detected when leak is halved and recall truly falls 0.15",
         "leak halved, recall -0.15", 0.01, ("TRADEOFF",))
    show("NULL: any T-favouring label (T_DOMINATES or one endpoint)", "null: no difference", 0.01,
         ("T_DOMINATES", "T_ONE_ENDPOINT"))
    show("NULL: EQUIVALENT shown (leak margin 0.025)", "null: no difference", 0.025, ("EQUIVALENT",))
    for dq in LEAK_MARGINS:
        show(f"T_DOMINATES when recall is +0.10 and leak truly the same (leak margin {dq})",
             "recall +0.10, leak same", dq, ("T_DOMINATES",))


if __name__ == "__main__":
    main()
