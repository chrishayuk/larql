#!/usr/bin/env python3
"""GW-SG-CONSTRUCT-2 sample size: how many subjects per split does a gate need?

A simulation only. It extends GW-SG-CONSTRUCT-1's precision analysis over the
number of subjects per split, under the same assumptions frozen from
GW-SG-BRIDGE-1B's published adjudication. No model run, no cohort outcome.
See docs/gw-sg-construct-2.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from gwsgconstruct1_precision import ASSUMPTIONS, lower_bound, subject_rates  # noqa: E402

SUBJECTS = (15, 30, 60, 100, 150, 200, 300)
CORRELATIONS = (0.0, 0.3)
# Non-inferiority against the copied-carrier oracle: (margin, true shortfall).
NON_INFERIORITY = ((0.05, 0.0), (0.10, 0.0), (0.10, 0.05), (0.10, 0.10), (0.15, 0.0))
# A fixed absolute bar on the candidate's own rate: (bar, true rate).
ABSOLUTE = ((0.50, 0.60), (0.50, 0.70), (0.50, 0.76), (0.60, 0.70), (0.60, 0.76))
POWER = 0.90
SIMULATIONS = 600
SEED = 20261115


def split(rng, subjects: int, rho: float, rate: float, shortfall: float):
    """Oracle and candidate outcomes, independent given the subject."""
    shape = (subjects, ASSUMPTIONS["rows_per_subject"])
    p = subject_rates(rng, rate, rho, (subjects, 1))
    oracle = rng.random(shape) < p
    candidate = rng.random(shape) < np.clip(p - shortfall, 0, 1)
    eligible = rng.random(shape) < ASSUMPTIONS["eligible_fraction"]
    return oracle.astype(float), candidate.astype(float), eligible


def pass_probability(rng, subjects: int, rho: float, gate, simulations: int) -> float:
    kind, a, b = gate
    passes = 0
    for _ in range(simulations):
        ok = True
        for _split in range(ASSUMPTIONS["splits"]):
            if kind == "non_inferiority":
                oracle, candidate, eligible = split(
                    rng, subjects, rho, ASSUMPTIONS["oracle_rate"], b)
                ok &= lower_bound(candidate - oracle, eligible, rng) > -a
            else:
                _, candidate, eligible = split(rng, subjects, rho, b, 0.0)
                ok &= lower_bound(candidate, eligible, rng) > a
        passes += ok
    return passes / simulations


def run(simulations: int = SIMULATIONS, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    gates = ([("non_inferiority", m, s) for m, s in NON_INFERIORITY]
             + [("absolute_bar", bar, rate) for bar, rate in ABSOLUTE])
    table = []
    for gate in gates:
        for rho in CORRELATIONS:
            row = {str(n): pass_probability(rng, n, rho, gate, simulations) for n in SUBJECTS}
            needed = next((n for n in SUBJECTS if row[str(n)] >= POWER), None)
            key = (("margin", "true_shortfall") if gate[0] == "non_inferiority"
                   else ("bar", "true_rate"))
            table.append({"gate": gate[0], key[0]: gate[1], key[1]: gate[2],
                          "intra_subject_correlation": rho,
                          "pass_probability_by_subjects": row,
                          "smallest_grid_size_reaching_power": needed})
    return {"schema": "larql.gwsgconstruct2.samplesize.v1", "assumptions": ASSUMPTIONS,
            "subjects_grid": list(SUBJECTS), "power": POWER, "simulations": simulations,
            "seed": seed, "table": table,
            "simplifications": [
                "candidate and oracle outcomes independent given the subject (the hard case)",
                "one contrast per split, unadjusted; target-subject bootstrap only",
                "four rows per subject and 80% eligibility, independent across rows",
            ]}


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
