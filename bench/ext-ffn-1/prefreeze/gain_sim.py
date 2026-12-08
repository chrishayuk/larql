#!/usr/bin/env python3
"""EXT-FFN-1 pre-freeze check: the r7 margins, which depend on the retained gain, and the
complete two-of-three verdict at the harmful boundaries. Also what a joint sign-flip estimates.

Model-free; every rate is a planning ASSUMPTION. Margins per budget b, from the true rates:
  recall  dr_b = min(0.05, 0.10 * (R_L,b - R_empty)),   R_empty assumed 0
  leakage dq_b = min(0.01, 0.20 * (Q_L,b - Q_null)),    Q_null assumed NULL_FLOOR
The real margins are estimated on 16 development facts; that estimation noise is not simulated.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from corr_sim import BUDGET_LEAK_SCALE, BUDGET_RECALL_SHIFT, LEAK_BASE, M, MAJORITY, interval, latent
from ni_sim import label
from verdict_sim import SEED, rates

SIMS = 1000
BOOT = 300
NULL_FLOOR = 0.01
GAINS = (0.2, 0.3, 0.4, 0.5, 0.6)
FLIP_SIMS, FLIPS = 200, 200


def margins(gain):
    dr = [min(0.05, 0.10 * (gain + s)) for s in BUDGET_RECALL_SHIFT]
    dq = [min(0.01, 0.20 * (LEAK_BASE * s - NULL_FLOOR)) for s in BUDGET_LEAK_SCALE]
    return dr, dq


def diffs(rng, sims, base, add_t, mul_t, n, arm_corr, budget_corr, budget_add, budget_mul):
    shape = base.shape + (n,)
    g_l = rng.standard_normal(shape, dtype=np.float32)
    g_t = rng.standard_normal(shape, dtype=np.float32)
    out = []
    for b in range(3):
        p_l = np.clip(base * budget_mul[b] + budget_add[b], 1e-6, 1 - 1e-6)
        p_t = np.clip(p_l * mul_t + add_t[b], 1e-6, 1 - 1e-6)
        z_l = latent(rng, shape, g_l, budget_corr)
        z_t = arm_corr * z_l + np.sqrt(1 - arm_corr ** 2) * latent(rng, shape, g_t, budget_corr)
        out.append((z_t < ndtri(p_t)[..., None]).mean(2) - (z_l < ndtri(p_l)[..., None]).mean(2))
    return np.stack(out).astype(np.float32)


def verdict(d_r, d_q, idx, dr, dq):
    labels = []
    for b in range(3):
        labels.append(label(*interval(d_r[b], idx), *interval(d_q[b], idx), dr[b], dq[b]))
    labels = np.stack(labels)
    t_dom = labels == 0
    return t_dom, (t_dom.sum(0) >= MAJORITY) & ~np.isin(labels, (2, 3, 4)).any(0)


def draw(rng, sims, facts, k, gain, arm_corr, budget_corr, scenario):
    dr, dq = margins(gain)
    recall_add, leak_add, leak_mul = (0, 0, 0), (0, 0, 0), 1.0
    if scenario == "leak halved, recall same":
        leak_mul = 0.5
    elif scenario == "recall at -margin, leak halved":
        recall_add, leak_mul = tuple(-x for x in dr), 0.5
    elif scenario == "leak at +margin, recall +0.10":
        recall_add, leak_add = (0.10,) * 3, tuple(dq)
    p = rates(rng, gain, (sims, facts))
    q = rates(rng, LEAK_BASE, (sims, facts))
    d_r = diffs(rng, sims, p, recall_add, 1.0, k, arm_corr, budget_corr, BUDGET_RECALL_SHIFT, (1, 1, 1))
    d_q = diffs(rng, sims, q, leak_add, leak_mul, M, arm_corr, budget_corr, (0, 0, 0), BUDGET_LEAK_SCALE)
    return d_r, d_q, dr, dq


def cell(rng, facts, k, gain, arm_corr, budget_corr, scenario):
    d_r, d_q, dr, dq = draw(rng, SIMS, facts, k, gain, arm_corr, budget_corr, scenario)
    idx = rng.integers(0, facts, size=(BOOT, facts))
    t_dom, overall = verdict(d_r, d_q, idx, dr, dq)
    lo, hi = interval(d_r[1], idx)
    return {"scenario": scenario, "facts": facts, "k": k, "gain": gain, "arm_corr": arm_corr,
            "budget_corr": budget_corr, "recall_margin_mid": round(dr[1], 3),
            "leak_margins": [round(x, 4) for x in dq], "half_width_mid": round(float(np.mean(hi - lo) / 2), 4),
            "per_budget": [round(float(x), 3) for x in t_dom.mean(1)],
            "overall": round(float(overall.mean()), 4)}


def sign_flip(rng, facts, k, gain, arm_corr, budget_corr, scenario):
    """Mean of the per-dataset sign-flip estimate of the verdict's rate, beside the true rate."""
    d_r, d_q, dr, dq = draw(rng, FLIP_SIMS, facts, k, gain, arm_corr, budget_corr, scenario)
    idx = rng.integers(0, facts, size=(BOOT, facts))
    truth = verdict(d_r, d_q, idx, dr, dq)[1].mean()
    est = []
    for s in range(FLIP_SIMS):
        signs = rng.choice(np.float32([-1, 1]), size=(FLIPS, facts))      # one sign per fact, all budgets
        est.append(verdict(d_r[:, s][:, None, :] * signs, d_q[:, s][:, None, :] * signs, idx, dr, dq)[1].mean())
    return {"scenario": scenario, "facts": facts, "k": k, "gain": gain, "arm_corr": arm_corr,
            "budget_corr": budget_corr, "true_rate": round(float(truth), 4),
            "sign_flip_estimate": round(float(np.mean(est)), 4)}


def main():
    rng = np.random.default_rng(SEED + 7)
    out = {"power": [], "boundary": [], "sign_flip": []}
    print("POWER  leak halved, recall same; K=16; budget corr 0.5")
    for gain, facts, arm in itertools.product(GAINS, (64, 128, 256), (0.3, 0.6, 0.9)):
        row = cell(rng, facts, 16, gain, arm, 0.5, "leak halved, recall same")
        out["power"].append(row)
        print(f"gain={gain:.1f} dr={row['recall_margin_mid']:.3f} F={facts:3d} arm={arm:.1f} "
              f"halfW={row['half_width_mid']:.3f} perB={row['per_budget']} overall={row['overall']:.3f}", flush=True)
    print("\nBOUNDARY  complete verdict; K=16")
    for scenario, gain, facts, arm, bud in itertools.product(
            ("null", "recall at -margin, leak halved", "leak at +margin, recall +0.10"),
            (0.3, 0.6), (64, 128), (0.3, 0.9), (0.5, 0.9)):
        row = cell(rng, facts, 16, gain, arm, bud, scenario)
        out["boundary"].append(row)
        print(f"{scenario:32} gain={gain:.1f} F={facts:3d} arm={arm:.1f} bud={bud:.1f} "
              f"perB={row['per_budget']} overall={row['overall']:.4f}", flush=True)
    print("\nSIGN-FLIP  what a joint equality-null sign-flip estimates; F=64 K=16 gain 0.6")
    for scenario, arm, bud in itertools.product(
            ("null", "recall at -margin, leak halved", "leak at +margin, recall +0.10"), (0.3, 0.9), (0.5, 0.9)):
        row = sign_flip(rng, 64, 16, 0.6, arm, bud, scenario)
        out["sign_flip"].append(row)
        print(f"{scenario:32} arm={arm:.1f} bud={bud:.1f} true={row['true_rate']:.4f} "
              f"sign-flip={row['sign_flip_estimate']:.4f}", flush=True)
    Path(__file__).with_name("gain_sim.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    sys.exit(main())
