#!/usr/bin/env python3
"""EXT-FFN-1 pre-freeze checks: how the draft r3 section 9.4 rule behaves at the provisional sizes.

Model-free. Every rate below is a planning ASSUMPTION, not a measurement: no fact bank exists and
no model has been run. Per fact, recall is a rate over K held-out paraphrase prompts and leakage
is a rate over M lowest-margin non-target prompts. Facts differ (beta-distributed rates).
"""
import itertools
import json
from pathlib import Path

import numpy as np

SEED = 20261121
SIMS = 1000
BOOT = 1000
CHUNK = 100
LEVEL = 0.95
HETEROGENEITY = 4.0         # beta concentration: lower means facts differ more
RECALL_BASE = 0.6
BUDGETS = 3
MAJORITY = 2

LABELS = ("T_DOMINATES", "L_FAVOURED", "TRADEOFF_ONLY", "NEITHER")


def rates(rng, mean, shape):
    return rng.beta(mean * HETEROGENEITY, (1 - mean) * HETEROGENEITY, size=shape)


def intervals(diffs, idx):
    lo, hi = [], []
    tail = (1 - LEVEL) / 2 * 100
    for start in range(0, diffs.shape[0], CHUNK):
        means = diffs[start:start + CHUNK][:, idx].mean(axis=2)
        lo.append(np.percentile(means, tail, axis=1))
        hi.append(np.percentile(means, 100 - tail, axis=1))
    return np.concatenate(lo), np.concatenate(hi)


def simulate(rng, facts, k, m, leak_base, recall_shift, leak_cut, paired):
    """Return one label per simulated experiment (single budget)."""
    p_l = rates(rng, RECALL_BASE, (SIMS, facts))
    q_l = rates(rng, leak_base, (SIMS, facts))
    p_t = np.clip(p_l + recall_shift, 0, 1)
    q_t = q_l * (1 - leak_cut)
    u_r = rng.random((SIMS, facts, k), dtype=np.float32)
    u_q = rng.random((SIMS, facts, m), dtype=np.float32)
    v_r = u_r if paired else rng.random((SIMS, facts, k), dtype=np.float32)
    v_q = u_q if paired else rng.random((SIMS, facts, m), dtype=np.float32)
    d_recall = (v_r < p_t[..., None]).mean(2) - (u_r < p_l[..., None]).mean(2)
    d_leak = (v_q < q_t[..., None]).mean(2) - (u_q < q_l[..., None]).mean(2)
    idx = rng.integers(0, facts, size=(BOOT, facts))
    r_lo, r_hi = intervals(d_recall.astype(np.float32), idx)
    l_lo, l_hi = intervals(d_leak.astype(np.float32), idx)
    recall_up, recall_down = r_lo > 0, r_hi < 0
    leak_up, leak_down = l_lo > 0, l_hi < 0
    t_wins = (recall_up & ~leak_up) | (leak_down & ~recall_down)
    l_wins = (recall_down & ~leak_down) | (leak_up & ~recall_up)
    trade = (recall_up & leak_up) | (recall_down & leak_down)
    label = np.full(SIMS, 3)
    label[trade] = 2
    label[l_wins & ~t_wins] = 1
    label[t_wins & ~l_wins] = 0
    return label, float(np.mean(recall_up | recall_down)), float(np.mean(leak_up | leak_down))


def shares(label):
    return {name: round(float(np.mean(label == i)), 3) for i, name in enumerate(LABELS)}


def main():
    rng = np.random.default_rng(SEED)
    out = {"assumptions": {"sims": SIMS, "bootstrap": BOOT, "recall_base": RECALL_BASE,
                           "heterogeneity": HETEROGENEITY, "level": LEVEL}, "null": [], "power": []}

    print("NULL: two arms with the same rates, differing only by chance per fact (unpaired draws)")
    print(f"{'facts':>5} {'K':>3} {'M':>4} {'leak':>5} | " + " ".join(f"{n[:11]:>12}" for n in LABELS)
          + " | overall T (>=2 of 3 budgets, none L-favoured)")
    for facts, k, m, leak in itertools.product((32,), (4, 8), (20, 50), (0.05, 0.15)):
        per_budget = [simulate(rng, facts, k, m, leak, 0.0, 0.0, False)[0] for _ in range(BUDGETS)]
        stacked = np.stack(per_budget)
        overall = ((stacked == 0).sum(0) >= MAJORITY) & ~(stacked == 1).any(0)
        row = shares(per_budget[0])
        row.update(facts=facts, k=k, m=m, leak_base=leak, overall_t=round(float(overall.mean()), 4))
        out["null"].append(row)
        print(f"{facts:5d} {k:3d} {m:4d} {leak:5.2f} | " + " ".join(f"{row[n]:12.3f}" for n in LABELS)
              + f" | {row['overall_t']:.4f}")

    scenarios = {
        "H1 leak halved, recall kept": (0.0, 0.5),
        "H1 leak cut 90%, recall kept": (0.0, 0.9),
        "H2 leak halved, recall -0.15": (-0.15, 0.5),
        "recall +0.10, leak same": (0.10, 0.0),
    }
    for paired in (True, False):
        print(f"\nPOWER, arms {'paired on the same prompts' if paired else 'unpaired'}: share of each label")
        print(f"{'scenario':30} {'facts':>5} {'K':>3} {'M':>4} {'leak':>5} | "
              + " ".join(f"{n[:11]:>12}" for n in LABELS) + " | recall CI excl 0, leak CI excl 0")
        for (name, (shift, cut)), facts, (k, m), leak in itertools.product(
                scenarios.items(), (16, 32, 64), ((4, 20), (8, 50)), (0.05, 0.15)):
            label, r_sig, l_sig = simulate(rng, facts, k, m, leak, shift, cut, paired)
            row = shares(label)
            row.update(scenario=name, paired=paired, facts=facts, k=k, m=m, leak_base=leak,
                       recall_detected=round(r_sig, 3), leak_detected=round(l_sig, 3))
            out["power"].append(row)
            print(f"{name:30} {facts:5d} {k:3d} {m:4d} {leak:5.2f} | "
                  + " ".join(f"{row[n]:12.3f}" for n in LABELS) + f" | {r_sig:.2f} {l_sig:.2f}")
    Path(__file__).with_name("verdict_sim.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
