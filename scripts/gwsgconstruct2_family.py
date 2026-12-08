#!/usr/bin/env python3
"""GW-SG-CONSTRUCT-2 rung 0: sample size under the intended full design.

A simulation only: no model run, no cohort outcome. Unlike the first
sample-size table it carries the whole registered family, the two-way
(target-subject and donor-subject) bootstrap, natural-answer attrition with
its propagation through donors, scoring-set losses and the coverage floors.

Behaviour rates are frozen from GW-SG-BRIDGE-1B's published adjudication and
natural accuracy from GW-SG-CONSTRUCT-1's census; both are listed in
ASSUMPTIONS. See docs/gw-sg-construct-2-rung0.md.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

ASSUMPTIONS = {
    # 1B, eligible-row rates (validation, test).
    "rel_R": 0.99,          # 0.979, 1.000
    "own_E": 0.84,          # 0.857, 0.826
    "ent_E": 0.06,          # 0.082, 0.043
    "rel_X": 0.76,          # 0.750, 0.778
    "cross_X": 0.04,        # 0.062, 0.022
    "leak_candidate": 0.03, # assumed: a cached state's construction-subject leak
    "intra_subject_correlation": 0.3,
    # Scoring-set membership, 1B: S-X 109 of 120 rows, S-E 116 of 120.
    "in_S_X": 0.91,
    "in_S_E": 0.97,
    # Natural first-token accuracy: CONSTRUCT-1 census 105 of 120; 1B 112 of 120.
    "natural_accuracy": (0.875, 0.93),
    "rows_per_subject": 4,  # two relations x two templates
    "splits": 2,
    "confidence": 0.95,
    "floors": {"row_fraction": 0.60, "subjects": 10},
    "absolute_bar": 0.20,
}
SUBJECTS = (60, 100, 150, 200, 300)
SHORTFALLS = (0.0, 0.05, 0.10)
MARGINS = (0.10, 0.15)
SIMULATIONS = 300
DRAWS = 1000
SEED = 20261116
# Contrast order within the family.
NAMES = ("C-R", "C-E1", "C-E2", "C-X1", "C-X2", "K-A", "K-L", "K-N")
BRIDGE = ("C-R", "C-E1", "C-E2", "C-X1", "C-X2")


def beta(rng, mean: float, rho: float, shape) -> np.ndarray:
    scale = (1 - rho) / rho
    return rng.beta(mean * scale, (1 - mean) * scale, size=shape)


def simulate(rng, subjects: int, shortfall: float, natural_accuracy: float):
    """Row differences and eligibility for every contrast of one split."""
    a, rows, rho = ASSUMPTIONS, ASSUMPTIONS["rows_per_subject"], \
        ASSUMPTIONS["intra_subject_correlation"]
    shape = (subjects, rows)
    draw = lambda p: rng.random(shape) < p

    correct = rng.random(shape) < beta(rng, natural_accuracy, rho, (subjects, 1))
    # Row layout: (relation, template) = (0,0) (0,1) (1,0) (1,1). The relation
    # donor of a row is the same subject's row for the other relation.
    swap = np.array([2, 3, 0, 1])
    donor = np.roll(np.arange(subjects), -1)   # next subject, cyclically
    eligible = {
        "R": correct & correct[:, swap],
        "E": correct & correct[donor],
        "X": correct & correct[donor][:, swap],
        "P": correct, "K": correct,
    }
    in_x, in_e = draw(a["in_S_X"]), draw(a["in_S_E"])

    rel_r = draw(a["rel_R"])
    own_e = draw(a["own_E"])
    ent_e = ~own_e & draw(a["ent_E"] / (1 - a["own_E"]))
    skill = beta(rng, a["rel_X"], rho, (subjects, 1))
    rel_x = rng.random(shape) < skill
    cross_x = ~rel_x & draw(a["cross_X"] / (1 - a["rel_X"]))
    rel_k = rng.random(shape) < np.clip(skill - shortfall, 0, 1)
    leak_k = ~rel_k & draw(a["leak_candidate"] / (1 - a["rel_X"] + shortfall))
    zero = np.zeros(shape, dtype=bool)

    f = lambda x: x.astype(float)
    # name: (difference, eligible rows, scoring-set rows)
    return {
        "C-R": (f(rel_r) - f(zero), in_x & eligible["R"] & eligible["E"], in_x),
        "C-E1": (f(own_e) - f(zero), in_x & eligible["E"] & eligible["X"], in_x),
        "C-E2": (f(own_e) - f(ent_e), in_e & eligible["E"], in_e),
        "C-X1": (f(rel_x) - f(zero), in_x & eligible["X"] & eligible["E"], in_x),
        "C-X2": (f(rel_x) - f(cross_x), in_x & eligible["X"], in_x),
        "K-A": (f(rel_k) - f(zero), in_x & eligible["K"], in_x),
        "K-L": (f(rel_k) - f(leak_k), in_x & eligible["K"], in_x),
        "K-N": (f(rel_k) - f(rel_x), in_x & eligible["K"] & eligible["X"], in_x),
    }, donor


def bounds(contrasts: dict, donor: np.ndarray, rng, draws: int):
    """Family lower bounds: the less favourable of target- and donor-subject max-t."""
    names = list(contrasts)
    subjects = len(donor)
    target_sums = np.array([(contrasts[n][0] * contrasts[n][1]).sum(axis=1) for n in names])
    target_counts = np.array([contrasts[n][1].sum(axis=1) for n in names], dtype=float)
    points = target_sums.sum(axis=1) / np.maximum(target_counts.sum(axis=1), 1)
    # Regroup the same rows by the subject that donated to them.
    order = np.argsort(donor)
    lower = np.full(len(names), np.inf)
    for sums, counts in ((target_sums, target_counts),
                         (target_sums[:, order], target_counts[:, order])):
        weights = rng.multinomial(subjects, np.full(subjects, 1 / subjects), size=draws)
        denominators = weights @ counts.T
        ok = (denominators > 0).all(axis=1)
        estimates = (weights[ok] @ sums.T) / denominators[ok]
        se = estimates.std(axis=0, ddof=1)
        live = se > 1e-15
        critical = 0.0
        if live.any():
            t = ((estimates[:, live] - points[live]) / se[live]).max(axis=1)
            t.sort()
            critical = max(t[math.ceil(ASSUMPTIONS["confidence"] * len(t)) - 1], 0.0)
        lower = np.minimum(lower, np.where(live, points - critical * se, points))
    return dict(zip(names, lower)), dict(zip(names, points))


def covered(contrasts: dict) -> dict:
    floors = ASSUMPTIONS["floors"]
    out = {}
    for name, (_, eligible, in_set) in contrasts.items():
        fraction = eligible.sum() / max(in_set.sum(), 1)
        out[name] = bool(fraction >= floors["row_fraction"]
                         and (eligible.any(axis=1)).sum() >= floors["subjects"])
    return out


def run(simulations: int = SIMULATIONS, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    bar, table = ASSUMPTIONS["absolute_bar"], []
    for natural in ASSUMPTIONS["natural_accuracy"]:
        for shortfall in SHORTFALLS:
            for subjects in SUBJECTS:
                tally = {"coverage": 0, "bridge": 0, "absolute": 0,
                         **{f"equivalent_m{m}": 0 for m in MARGINS}}
                distance = []
                for _ in range(simulations):
                    ok = dict.fromkeys(tally, True)
                    for _split in range(ASSUMPTIONS["splits"]):
                        contrasts, donor = simulate(rng, subjects, shortfall, natural)
                        cover = covered(contrasts)
                        lower, points = bounds(contrasts, donor, rng, DRAWS)
                        distance.append(points["K-N"] - lower["K-N"])
                        ok["coverage"] &= all(cover.values())
                        ok["bridge"] &= (all(cover[n] for n in BRIDGE)
                                         and lower["C-R"] > bar and lower["C-E1"] > bar
                                         and lower["C-E2"] > 0 and lower["C-X1"] > bar
                                         and lower["C-X2"] > 0)
                        absolute = (cover["K-A"] and cover["K-L"]
                                    and lower["K-A"] > bar and lower["K-L"] > 0)
                        ok["absolute"] &= absolute
                        for m in MARGINS:
                            ok[f"equivalent_m{m}"] &= (absolute and cover["K-N"]
                                                       and lower["K-N"] > -m)
                    for key in tally:
                        tally[key] += ok[key]
                table.append({
                    "natural_accuracy": natural, "true_shortfall": shortfall,
                    "subjects_per_split": subjects,
                    "probability": {k: v / simulations for k, v in tally.items()},
                    "mean_bound_distance_K-N": float(np.mean(distance)),
                })
    return {"schema": "larql.gwsgconstruct2.family.v1", "assumptions": ASSUMPTIONS,
            "contrasts": {
                "C-R..C-X2": "GW-SG-BRIDGE-1B's five, on the copied-carrier arms",
                "K-A": "rel(candidate) - rel(permuted), bar 0.20: the absolute-effect gate",
                "K-L": "rel(candidate) - leak(candidate), bar 0",
                "K-N": "rel(candidate) - rel(copied foreign carrier), bar -margin",
            },
            "simulations": simulations, "bootstrap_draws": DRAWS, "seed": seed,
            "table": table}


def main(argv: list[str]) -> int:
    if len(argv) != 1:
        print("usage: OUTPUT", file=sys.stderr)
        return 2
    result = run()
    with open(argv[0], "x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, sort_keys=True, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
