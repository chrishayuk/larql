#!/usr/bin/env python3
"""EXT-FFN-1 pre-freeze check: the r6 rule under intermediate arm and budget correlations.

Model-free. Every rate is a planning ASSUMPTION; no bank exists and no model has been run.
Per prompt, each arm's outcome is a thresholded latent normal. ARM_CORR couples the two arms on the
same prompt; BUDGET_CORR couples the same prompt across the three leakage budgets. Facts keep one
underlying rate across arms and budgets. Margins are the owner's r6 values.
"""
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtri

from ni_sim import label
from verdict_sim import RECALL_BASE, SEED, rates

SIMS = 1000
BOOT = 300
LEVEL_TAIL = 2.5
RECALL_MARGIN = min(0.05, 0.10 * RECALL_BASE)   # retained-effect 10%, capped; empty arm assumed at 0
LEAK_MARGIN = 0.01
LEAK_BASE = 0.05
M = 50
BUDGET_LEAK_SCALE = (0.5, 1.0, 2.0)
BUDGET_RECALL_SHIFT = (-0.1, 0.0, 0.1)
MAJORITY = 2
ARM_CORRS = (0.0, 0.3, 0.6, 0.9)
BUDGET_CORRS = (0.5, 0.9)
FACTS = (32, 64, 128)
KS = (8, 16)
SCENARIOS = {"null": (0.0, 0.0), "leak halved, recall same": (0.0, 0.5),
             "leak halved, recall -0.05": (-0.05, 0.5)}


def latent(rng, shape, shared, corr):
    return np.sqrt(corr) * shared + np.sqrt(1 - corr) * rng.standard_normal(shape, dtype=np.float32)


def arm_diffs(rng, base, shift_t, scale_t, n, arm_corr, budget_corr, budget_shift, budget_scale):
    """Per-fact T minus L rate differences at each budget: array [budgets, SIMS, facts]."""
    shape = base.shape + (n,)
    g_l = rng.standard_normal(shape, dtype=np.float32)
    g_t = rng.standard_normal(shape, dtype=np.float32)
    out = []
    for shift, scale in zip(budget_shift, budget_scale):
        p_l = np.clip(base * scale + shift, 1e-6, 1 - 1e-6)
        p_t = np.clip(p_l * scale_t + shift_t, 1e-6, 1 - 1e-6)
        z_l = latent(rng, shape, g_l, budget_corr)
        z_t = arm_corr * z_l + np.sqrt(1 - arm_corr ** 2) * latent(rng, shape, g_t, budget_corr)
        hit_l = z_l < ndtri(p_l)[..., None]
        hit_t = z_t < ndtri(p_t)[..., None]
        out.append(hit_t.mean(2) - hit_l.mean(2))
    return np.stack(out).astype(np.float32)


def interval(diffs, idx):
    means = diffs[:, idx].mean(axis=2)
    return np.percentile(means, LEVEL_TAIL, axis=1), np.percentile(means, 100 - LEVEL_TAIL, axis=1)


def cell(rng, facts, k, arm_corr, budget_corr, recall_shift, leak_cut):
    p = rates(rng, RECALL_BASE, (SIMS, facts))
    q = rates(rng, LEAK_BASE, (SIMS, facts))
    d_r = arm_diffs(rng, p, recall_shift, 1.0, k, arm_corr, budget_corr, BUDGET_RECALL_SHIFT, (1, 1, 1))
    d_q = arm_diffs(rng, q, 0.0, 1 - leak_cut, M, arm_corr, budget_corr, (0, 0, 0), BUDGET_LEAK_SCALE)
    idx = rng.integers(0, facts, size=(BOOT, facts))
    labels, half = [], []
    for b in range(len(BUDGET_LEAK_SCALE)):
        r_lo, r_hi = interval(d_r[b], idx)
        l_lo, l_hi = interval(d_q[b], idx)
        labels.append(label(r_lo, r_hi, l_lo, l_hi, RECALL_MARGIN, LEAK_MARGIN))
        half.append(float(np.mean(r_hi - r_lo) / 2))
    labels = np.stack(labels)
    t_dom = labels == 0
    blocked = np.isin(labels, (2, 3, 4)).any(0)
    return {"per_budget_t_dominates": [round(float(x), 3) for x in t_dom.mean(1)],
            "per_budget_t_any": [round(float(x), 3) for x in np.isin(labels, (0, 1)).mean(1)],
            "overall_t_dominates": round(float(((t_dom.sum(0) >= MAJORITY) & ~blocked).mean()), 4),
            "all_three": round(float(t_dom.all(0).mean()), 4),
            "recall_half_width_mid": round(half[1], 4)}


def main():
    only = int(sys.argv[1])             # one fact count per process, so the grid can run in parallel
    rng = np.random.default_rng(SEED + 2 + only)
    rows = []
    for (name, (shift, cut)), facts, k, arm_corr, budget_corr in itertools.product(
            SCENARIOS.items(), (only,), KS, ARM_CORRS, BUDGET_CORRS):
        row = cell(rng, facts, k, arm_corr, budget_corr, shift, cut)
        row.update(scenario=name, facts=facts, k=k, arm_corr=arm_corr, budget_corr=budget_corr)
        rows.append(row)
        print(f"{name:26} F={facts:3d} K={k:2d} arm={arm_corr:.1f} bud={budget_corr:.1f} "
              f"halfW={row['recall_half_width_mid']:.3f} perB={row['per_budget_t_dominates']} "
              f"anyT={row['per_budget_t_any']} overall={row['overall_t_dominates']:.3f} "
              f"all3={row['all_three']:.3f}", flush=True)
    Path(__file__).with_name(f"corr_sim_{only}.json").write_text(json.dumps(
        {"assumptions": {"sims": SIMS, "bootstrap": BOOT, "recall_base": RECALL_BASE,
                         "leak_base": LEAK_BASE, "m": M, "recall_margin": RECALL_MARGIN,
                         "leak_margin": LEAK_MARGIN, "budget_leak_scale": BUDGET_LEAK_SCALE,
                         "budget_recall_shift": BUDGET_RECALL_SHIFT}, "rows": rows}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
