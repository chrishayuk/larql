#!/usr/bin/env python3
"""GW-BREADCRUMB-2 (final pre-freeze revision): model-free calibration of the
W-in primary, its factors, readiness, the confirmation-cohort envelope, and
individual and joint power.

No model and no model output. Synthetic per-target values on cohort
structures from the confirmation assignment rules. There is no development
step in the decision path: development results are descriptive only.

    python3 -I scripts/gwbreadcrumb2_calibration.py INVENTORY OUT

Registered estimator (`gwbreadcrumb2_bound.p_value_country`): one country
namespace, multiple membership over every role a row touches (roles [A, B]
for weakening D_rel, [A, B, B2] for direction Dir), t on the role-aware
degrees of freedom (smallest per-role country count − 1).

Admitted structures: only cohorts the protocol would analyse (primary
floors 120 targets / 35 target countries / 30 B/B2 countries), natural and
mechanically constructed near the 120-target floor.

Factor rule: for each kind, the largest factor on FACTOR_GRID whose worst
in-estimand rejection rate over all admitted structures is at most
TOLERANCE_RATIO × 0.05. None passing: STOP.
"""
from __future__ import annotations

import collections
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwbreadcrumb2_bound as bound  # noqa: E402
import gwbreadcrumb2_feasibility as feas  # noqa: E402

SEED = 20261115
THIN_SEED = 20261116
R = 20_000
ALPHA = 0.05
TOLERANCE_RATIO = 1.2
FACTOR_GRID = bound.FACTOR_GRID
STRUCTURE_DRAWS = 60
RATES = (0.10, 0.15, 0.20)
TARGET_CAPS = (120, 140, 160)        # constructed: assignment with a smaller cap
THINNING = (0.35, 0.45, 0.55)        # constructed: eligible set thinned per region
CONSTRUCTED_BELOW = 175              # constructed cohorts kept only if n < this
ROW_NOISES = ("normal", "t3", "right_skew", "left_skew")
COUNTRY_DISTS = ("normal", "left_skew")
FIXED_CONTINENT_DRAWS = 3
# Variance shares of the per-target value: (target role, donor roles,
# cross-role country effect, continent). A share is not a correlation
# between rows.
DEPENDENCE = {
    "none": (0, 0, 0, 0),
    "target_0.1": (0.1, 0, 0, 0),
    "target_0.3": (0.3, 0, 0, 0),
    "donor_0.3": (0, 0.3, 0, 0),
    "cross_role_0.15": (0, 0, 0.15, 0),
    "cross_role_0.3": (0, 0, 0.3, 0),
    "all_fixed_continent": (0.1, 0.1, 0.15, 0.1),
    "continent_random": (0.1, 0.1, 0.15, 0.1),
}
OUTSIDE_ESTIMAND = ("continent_random",)


# ── generation ────────────────────────────────────────────────────────────

def skewed(rng, shape, kind):
    """Mean 0, variance 1. "left_skew": 10% at a large negative value."""
    if kind == "normal":
        return rng.standard_normal(shape)
    if kind == "t3":
        return rng.standard_t(3, shape) / math.sqrt(3.0)
    big = rng.random(shape) < 0.10
    x = (np.where(big, 4.0, 0.0) + 0.3 * rng.standard_normal(shape) - 0.4) / math.sqrt(1.53)
    return x if kind == "right_skew" else -x


def generate(s, rng, row_noise, country_dist, dep, stat, reps=R, fixed=None):
    """Per-target values, mean 0 and variance 1. `stat` "D" touches roles A
    and B; "Dir" touches A, B and B2, a country's donor effect entering both
    donor roles with the same sign. Country effects are drawn from
    `country_dist`; the continent effect is normal, fixed (centred on the
    cohort) or resampled."""
    c = s["codes"]
    it, ib, ib2 = c["t"], c["b"], c["b2"]
    rt, rd, rx, rc = dep
    out = skewed(rng, (reps, len(it)), row_noise) * math.sqrt(1 - rt - rd - rx - rc)
    donor = (lambda e: e[:, ib]) if stat == "D" else \
        (lambda e: (e[:, ib] + e[:, ib2]) / math.sqrt(2))
    effect = lambda: skewed(rng, (reps, s["countries"]), country_dist)
    if rt:
        out += math.sqrt(rt) * effect()[:, it]
    if rd:
        out += math.sqrt(rd) * donor(effect())
    if rx:
        w = effect()
        out += math.sqrt(rx / 2) * (w[:, it] + donor(w))
    if rc:
        k = (np.broadcast_to(fixed, (reps, s["continents"])) if fixed is not None
             else rng.standard_normal((reps, s["continents"])))
        ct, cb, cb2 = c["ct"], c["cb"], c["cb2"]
        dk = (lambda e: e[:, cb]) if stat == "D" else \
            (lambda e: (e[:, cb] + e[:, cb2]) / math.sqrt(2))
        shift = math.sqrt(rc / 2) * (k[:, ct] + dk(k))
        if fixed is not None:
            shift = shift - shift.mean(axis=1, keepdims=True)
        out += shift
    return out


# ── estimator, vectorised ─────────────────────────────────────────────────

class Fast:
    """`gwbreadcrumb2_bound`'s country-membership variance and role-aware df,
    vectorised over replicates; checked against the module."""

    def __init__(self, role_codes):
        touched = sorted(set(np.concatenate(role_codes).tolist()))
        remap = {c: i for i, c in enumerate(touched)}
        self.index = [np.array([remap[x] for x in r]) for r in role_codes]
        self.groups = len(touched)
        self.n = len(role_codes[0])
        self.df = min(len(set(r.tolist())) for r in role_codes) - 1

    def variance(self, values):
        reps = values.shape[0]
        cen = values - values.mean(axis=1, keepdims=True)
        sums = np.zeros((reps, self.groups))
        for idx in self.index:
            flat = (np.arange(reps)[:, None] * self.groups + idx[None, :]).ravel()
            sums += np.bincount(flat, weights=cen.ravel(),
                                minlength=reps * self.groups).reshape(reps, self.groups)
        g = self.groups
        return g / (g - 1) * (sums ** 2).sum(axis=1) / self.n ** 2


def p_values(values, fast: Fast, delta=0.0):
    stat = (values.mean(axis=1) - delta) / np.sqrt(fast.variance(values))
    grid, cumulative = bound._t_table(fast.df)
    upper = 1 - np.interp(np.abs(stat), grid, cumulative)
    return np.where(stat >= 0, upper, 1 - upper)


def estimators(s):
    c = s["codes"]
    return {"D": Fast([c["t"], c["b"]]), "Dir": Fast([c["t"], c["b"], c["b2"]])}


def check_fast(s, rng):
    t, b, b2 = s["labels"]
    est = estimators(s)
    x = rng.standard_normal((3, s["n"]))
    for stat, roles in (("D", [t, b]), ("Dir", [t, b, b2])):
        got = p_values(x, est[stat])
        for i in range(3):
            ref = bound.p_value_country(x[i], roles, 0.0)
            if not math.isclose(ref, got[i], rel_tol=1e-6, abs_tol=1e-9):
                raise AssertionError("the vectorised p-value differs from the module's")


# ── structures ────────────────────────────────────────────────────────────

def permitted(out: dict) -> bool:
    n_min, c_min, b_min = feas.FLOORS
    return (out["targets"] >= n_min and out["target_countries"] >= c_min
            and out["b_countries"] >= b_min)


def describe(cohort, continent):
    t = [r["target_country"] for r in cohort]
    b = [r["b_country"] for r in cohort]
    b2 = [r["b2_country"] for r in cohort]
    countries = sorted(set(t) | set(b) | set(b2))
    ci = {c: i for i, c in enumerate(countries)}
    conts = sorted({continent.get(c, "?") for c in countries})
    ki = {c: i for i, c in enumerate(conts)}
    conc = feas.concentration(cohort)
    return {
        "n": len(cohort), "labels": (t, b, b2), "countries": len(countries),
        "continents": len(conts), "target_countries": len(set(t)),
        "target_fraction": conc["target"], "donor_fraction": conc["donor"],
        "codes": {"t": np.array([ci[x] for x in t]), "b": np.array([ci[x] for x in b]),
                  "b2": np.array([ci[x] for x in b2]),
                  "ct": np.array([ki[continent.get(x, "?")] for x in t]),
                  "cb": np.array([ki[continent.get(x, "?")] for x in b]),
                  "cb2": np.array([ki[continent.get(x, "?")] for x in b2])},
    }


def extremes(cohorts: list, prefix: str) -> dict:
    """The fixed set of extremes of a list of permitted cohorts."""
    if not cohorts:
        return {}
    tc = lambda c: len({r["target_country"] for r in c})
    frac = lambda c, k: feas.concentration(c)[k][0] / len(c)
    hhi = lambda c: sum((v / len(c)) ** 2 for v in
                        collections.Counter(r["target_country"] for r in c).values())
    by_n = sorted(cohorts, key=lambda c: (len(c), tc(c)))
    out = {f"{prefix}_fewest_targets": by_n[0],
           f"{prefix}_fewest_target_countries": min(cohorts, key=lambda c: (tc(c), len(c))),
           f"{prefix}_most_target_concentrated": max(cohorts, key=hhi),
           f"{prefix}_most_donor_concentrated": max(cohorts, key=lambda c: frac(c, "donor"))}
    if prefix == "natural":
        out["natural_median"] = by_n[len(by_n) // 2]
    return out


def structures(entities, continent):
    """Natural and constructed admitted structures, mechanically, from the
    seeds. Identical cohorts are kept once (the first name in sorted order)."""
    regions = feas.capped(entities, 20)
    prepared = feas.rankings(regions)
    rng = np.random.default_rng(SEED)
    thin_rng = np.random.default_rng(THIN_SEED)
    scale = 1 / feas.ICC - 1
    natural, constructed = [], []
    for rate in RATES:
        for _ in range(STRUCTURE_DRAWS):
            prop, eligible = {}, set()
            for r in regions:
                if r["country_code"] not in prop:
                    prop[r["country_code"]] = rng.beta(rate * scale, (1 - rate) * scale)
                if rng.random() < prop[r["country_code"]]:
                    eligible.add(r["code"])
            p = feas.assign(regions, eligible, prepared, target_cap=feas.TARGET_CAP,
                            require_b2=True)
            if permitted(p):
                natural.append(p["cohort"])
            for cap in TARGET_CAPS:
                q = feas.assign(regions, eligible, prepared, target_cap=cap, require_b2=True)
                if permitted(q) and q["targets"] < CONSTRUCTED_BELOW:
                    constructed.append(q["cohort"])
            ordered = sorted(eligible)
            for keep in THINNING:
                draws = thin_rng.random(len(ordered))
                thinned = {c for c, u in zip(ordered, draws) if u < keep}
                q = feas.assign(regions, thinned, prepared, target_cap=feas.TARGET_CAP,
                                require_b2=True)
                if permitted(q) and q["targets"] < CONSTRUCTED_BELOW:
                    constructed.append(q["cohort"])
    chosen = {**extremes(natural, "natural"), **extremes(constructed, "constructed")}
    seen, out = {}, {}
    for name in sorted(chosen):
        key = tuple(r["target"] for r in chosen[name])
        if key in seen:
            continue
        seen[key] = name
        out[name] = describe(chosen[name], continent)
    return out, {"natural_permitted": len(natural), "constructed_permitted": len(constructed),
                 "duplicates_dropped": len(chosen) - len(out)}


# ── factors, readiness, envelope ──────────────────────────────────────────

def size_cases(found, rng) -> dict:
    out = {}
    for name, s in found.items():
        check_fast(s, rng)
        est = estimators(s)
        for stat in ("D", "Dir"):
            for row_noise in ROW_NOISES:
                for dep_name, dep in DEPENDENCE.items():
                    dists = ("normal",) if dep_name == "none" else COUNTRY_DISTS
                    draws = FIXED_CONTINENT_DRAWS if dep_name == "all_fixed_continent" else 1
                    for dist in dists:
                        for d in range(draws):
                            fixed = (rng.standard_normal(s["continents"])
                                     if dep_name == "all_fixed_continent" else None)
                            x = generate(s, rng, row_noise, dist, dep, stat, fixed=fixed)
                            p = p_values(x, est[stat])
                            key = f"{name}|{stat}|{row_noise}|{dist}|{dep_name}" + \
                                (f"#{d}" if draws > 1 else "")
                            out[key] = {"outside_estimand": dep_name in OUTSIDE_ESTIMAND,
                                        "rates": {str(f): float((p <= f * ALPHA).mean())
                                                  for f in FACTOR_GRID}}
    return out


def choose(size: dict) -> dict:
    out = {}
    for stat, kind in (("D", "weakening"), ("Dir", "direction")):
        rows = [v for k, v in size.items() if k.split("|")[1] == stat
                and not v["outside_estimand"]]
        chosen = None
        for f in FACTOR_GRID:
            worst = max(r["rates"][str(f)] for r in rows)
            if worst <= TOLERANCE_RATIO * ALPHA:
                chosen = {"factor": f, "worst_rate": worst}
                break
        out[kind] = chosen or {"factor": None, "worst_rate": None}
    return out


def readiness(chosen: dict) -> dict:
    ok = all(v["factor"] is not None for v in chosen.values())
    return {"primary": bound.PRIMARY_READY if ok else bound.STOP,
            "primary_factors": ({k: {"1.0": v["factor"]} for k, v in chosen.items()}
                                if ok else None)}


def envelope(found) -> dict:
    """The largest target and donor fractions over the admitted structures,
    as exact [numerator, denominator]."""
    def largest(key):
        return max((s[key] for s in found.values()), key=lambda f: f[0] / f[1])
    return {"target": largest("target_fraction"), "donor": largest("donor_fraction")}


# ── power ─────────────────────────────────────────────────────────────────

def power(found, factors, rng) -> dict:
    """Individual and joint power of the primary sequence (both statements
    holding), with the two statistics' per-target values correlated at rho.
    Normal rows; target-role and cross-role country shares 0.1 each."""
    f = bound.parse_primary_factors(factors)
    # The median natural cohort and the admitted structure with the fewest
    # targets (ties: fewest target countries), whatever its name after
    # duplicates are dropped.
    smallest = min(found, key=lambda k: (found[k]["n"], found[k]["target_countries"], k))
    out = {}
    for label, name in (("median", "natural_median"), ("smallest", smallest)):
        s = found[name]
        est = estimators(s)
        for rho in (0.0, 0.3, 0.6):
            for sd in (0.3, 0.4, 0.5):
                for sr in (0.3, 0.4, 0.5):
                    xd = generate(s, rng, "normal", "normal", (0.1, 0, 0.1, 0), "D", reps=4_000)
                    xr0 = generate(s, rng, "normal", "normal", (0.1, 0, 0.1, 0), "Dir", reps=4_000)
                    xr = rho * xd + math.sqrt(1 - rho ** 2) * xr0
                    a = p_values(xd + sd, est["D"]) <= f["weakening"] * ALPHA
                    b = p_values(xr + sr, est["Dir"]) <= f["direction"] * ALPHA
                    out[f"{label}:{name}|rho={rho}|D+{sd}sd|Dir+{sr}sd"] = {
                        "weakening": float(a.mean()), "direction": float(b.mean()),
                        "joint": float((a & b).mean())}
    return out


# ── main ──────────────────────────────────────────────────────────────────

def main(argv):
    inventory = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    continent = {e["country_code"]: e["continent"] for e in inventory["entities"]}
    found, counts = structures(inventory["entities"], continent)
    rng = np.random.default_rng(SEED)
    size = size_cases(found, rng)
    chosen = choose(size)
    ready = readiness(chosen)
    report = {
        "schema": "larql.gwbreadcrumb2.calibration.v4", "model_execution": "none",
        "seeds": {"structures": SEED, "thinning": THIN_SEED}, "replicates": R,
        "alpha": ALPHA, "tolerance_ratio": TOLERANCE_RATIO, "factor_grid": FACTOR_GRID,
        "construction": {"target_caps": TARGET_CAPS, "thinning": THINNING,
                         "constructed_below": CONSTRUCTED_BELOW, "rates": RATES,
                         "draws_per_rate": STRUCTURE_DRAWS, **counts},
        "structures": {k: {x: v[x] for x in ("n", "target_countries", "countries",
                                             "continents", "target_fraction",
                                             "donor_fraction")}
                       for k, v in found.items()},
        "chosen": chosen, "readiness": ready, "envelope": envelope(found), "size": size}
    if ready["primary_factors"] is not None:
        report["power"] = power(found, ready["primary_factors"], rng)
    with open(argv[1], "x", encoding="utf-8") as handle:
        handle.write(json.dumps(report, indent=1, sort_keys=True, default=str) + "\n")
    print(json.dumps({k: report[k] for k in ("readiness", "chosen", "envelope", "construction",
                                             "structures")}, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
