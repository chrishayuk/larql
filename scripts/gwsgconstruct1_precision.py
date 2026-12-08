#!/usr/bin/env python3
"""GW-SG-CONSTRUCT-1 prospective precision: how often would a margin pass?

A simulation of the planned confirmation design. It uses no model run and no
outcome from the confirmation cohort. Its assumptions are frozen from
GW-SG-BRIDGE-1B's published adjudication and are listed in ASSUMPTIONS.

It reports, for each candidate non-inferiority margin and each true shortfall
of the candidate against the single-foreign-donor oracle, the probability that
the candidate passes on both splits. It does not choose a margin.
See docs/gw-sg-construct-1-precision.md.
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np

ASSUMPTIONS = {
    # Published 1B values (validation, test): rel(X) 0.750 / 0.778.
    "oracle_rate": 0.76,
    # 1B bootstrap SE of rel(X)-rel(E) was 0.062 to 0.082 on about 45 rows,
    # against a binomial 0.063: intra-subject correlation between 0 and ~0.3.
    "intra_subject_correlation": (0.0, 0.3),
    # 1B: 43 to 46 eligible of 54 to 55 scoring rows.
    "eligible_fraction": 0.80,
    "subjects_per_split": 15,
    "rows_per_subject": 4,
    "splits": 2,
    "confidence": 0.95,
    # The control contrast rel(candidate) - rel(P), with rel(P) = 0 as in 1B.
    "control_bar": 0.20,
}
SHORTFALLS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
MARGINS = (0.05, 0.10, 0.15, 0.20, 0.25)
# How candidate and oracle outcomes relate on the same row.
COUPLINGS = ("independent_given_subject", "nested")
SIMULATIONS = 2000
DRAWS = 1000
SEED = 20261114


def subject_rates(rng, mean: float, rho: float, shape) -> np.ndarray:
    """Per-subject success probabilities with the given mean and correlation."""
    if rho <= 0:
        return np.full(shape, mean)
    scale = (1 - rho) / rho
    return rng.beta(mean * scale, (1 - mean) * scale, size=shape)


def simulate_split(rng, shortfall: float, rho: float, coupling: str):
    """One split: per-row oracle and candidate outcomes and an eligibility mask."""
    a = ASSUMPTIONS
    shape = (a["subjects_per_split"], a["rows_per_subject"])
    p = subject_rates(rng, a["oracle_rate"], rho, (shape[0], 1))
    oracle = rng.random(shape) < p
    if coupling == "nested":
        # The candidate succeeds only where the oracle does, less often.
        keep = 1 - shortfall / a["oracle_rate"]
        candidate = oracle & (rng.random(shape) < keep)
    else:
        candidate = rng.random(shape) < np.clip(p - shortfall, 0, 1)
    eligible = rng.random(shape) < a["eligible_fraction"]
    return oracle, candidate, eligible


def lower_bound(values: np.ndarray, eligible: np.ndarray, rng) -> float:
    """One-sided cluster-bootstrap lower bound of a ratio-of-sums row mean."""
    sums = (values * eligible).sum(axis=1)
    counts = eligible.sum(axis=1)
    if counts.sum() == 0:
        return float("-inf")
    point = sums.sum() / counts.sum()
    n = len(sums)
    weights = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    denominators = weights @ counts
    ok = denominators > 0
    draws = (weights[ok] @ sums) / denominators[ok]
    se = draws.std(ddof=1)
    if se <= 1e-15:
        return float(point)
    t = np.sort((draws - point) / se)
    critical = max(t[math.ceil(ASSUMPTIONS["confidence"] * len(t)) - 1], 0.0)
    return float(point - critical * se)


def run(simulations: int = SIMULATIONS, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    table = []
    for coupling in COUPLINGS:
        for rho in ASSUMPTIONS["intra_subject_correlation"]:
            for shortfall in SHORTFALLS:
                passes = {m: 0 for m in MARGINS}
                control = 0
                widths = []
                for _ in range(simulations):
                    bounds, control_ok = [], True
                    for _split in range(ASSUMPTIONS["splits"]):
                        oracle, candidate, eligible = simulate_split(
                            rng, shortfall, rho, coupling)
                        diff = candidate.astype(float) - oracle.astype(float)
                        bound = lower_bound(diff, eligible, rng)
                        bounds.append(bound)
                        point = (diff * eligible).sum() / max(eligible.sum(), 1)
                        widths.append(point - bound)
                        control_ok &= (lower_bound(candidate.astype(float), eligible, rng)
                                       > ASSUMPTIONS["control_bar"])
                    control += control_ok
                    for m in MARGINS:
                        passes[m] += min(bounds) > -m
                table.append({
                    "coupling": coupling, "intra_subject_correlation": rho,
                    "true_shortfall": shortfall,
                    "pass_probability_by_margin": {str(m): passes[m] / simulations
                                                   for m in MARGINS},
                    "control_pass_probability": control / simulations,
                    "mean_bound_distance": float(np.mean(widths)),
                })
    return {"schema": "larql.gwsgconstruct1.precision.v1", "assumptions": ASSUMPTIONS,
            "simulations": simulations, "bootstrap_draws": DRAWS, "seed": seed,
            "simplifications": [
                "one contrast per split, unadjusted; the registered family would widen bounds",
                "target-subject bootstrap only; the donor-subject bound can only be lower",
                "eligibility is independent across rows",
            ],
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
