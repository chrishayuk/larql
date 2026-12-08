#!/usr/bin/env python3
"""GW-BREADCRUMB-1: eligibility, donor assignment, scoring and the decision rule.

Pure functions, no model. The rules here are the ones the protocol text
states; the runner and the admission script use them unchanged. See
docs/gw-breadcrumb-1-protocol.md.
"""
from __future__ import annotations

import collections
import hashlib
import json

import numpy as np

import gwbreadcrumb1_bound as bound

RANK_SEED = "larql-gwbreadcrumb1-donor-rank-v1"
PREFIX = (5628, 528)             # " located", " in"
HORIZON = 12                     # tokens after " in" in which the country must be named
PRIMARY_LAYER, SECONDARY_LAYER, DESCRIPTIVE_LAYER = 26, 23, 20
ARMS = ("N", "I-in", "I-0", "T-in", "K-in", "T-0", "K-0")
OUTCOMES = ("target", "donor", "other_country", "none")
DELTA = 0.20
K_FLOOR = 0.70
N_MIN, C_MIN, B_COUNTRIES_MIN = 80, 35, 30
B_REUSE = 3
B_COUNTRY_SHARE = 0.10


def rank(first: str, second: str = "") -> str:
    """The fixed order: of targets (one code) and of a target's candidates (two)."""
    return hashlib.sha256(json.dumps([RANK_SEED, first, second]).encode()).hexdigest()


def path_length(continuation: list[int], own: set[int], candidates: set[int]) -> int | None:
    """k when a baseline continuation makes its region eligible, else None.

    Eligible: it begins with the prefix; the first candidate country token in
    the HORIZON tokens after " in" is the region's own; and that token comes
    at least one token after " in". k is the number of tokens between.
    """
    if tuple(continuation[:len(PREFIX)]) != PREFIX:
        return None
    after = continuation[len(PREFIX):len(PREFIX) + HORIZON]
    for k, token in enumerate(after):
        if token in candidates:
            return k if token in own and k >= 1 else None
    return None


def assign(regions: list[dict], eligible: set[str]) -> dict:
    """Donors B and C for every target, by rule.

    `regions`: code, country, length (prompt tokens), stratum, tokens (the
    country's accepted first tokens). Targets are eligible fresh regions.
    """
    pool = [r for r in regions if r["code"] in eligible]
    by_length = collections.defaultdict(list)
    for r in pool:
        by_length[r["length"]].append(r)
    excluded = collections.Counter()
    candidates = []
    for a in sorted((r for r in pool if r["stratum"] == "fresh"), key=lambda r: rank(r["code"])):
        ranked = sorted((c for c in by_length[a["length"]] if c["code"] != a["code"]),
                        key=lambda c: rank(a["code"], c["code"]))
        same = [c for c in ranked if c["country"] == a["country"]]
        if not same:
            excluded["no_same_country_donor"] += 1
            continue
        candidates.append((a, ranked, same[0]))
    # Fixed before any B is assigned; used for assignment, feasibility and sealing.
    cap = int(B_COUNTRY_SHARE * len(candidates))
    used, used_country, cohort = collections.Counter(), collections.Counter(), []
    for a, ranked, c in candidates:
        chosen = next((b for b in ranked
                       if b["country"] != a["country"]
                       and not set(b["tokens"]) & set(a["tokens"])
                       and used[b["code"]] < B_REUSE
                       and used_country[b["country"]] < cap), None)
        if chosen is None:
            excluded["no_other_country_donor"] += 1
            continue
        used[chosen["code"]] += 1
        used_country[chosen["country"]] += 1
        cohort.append({"target": a["code"], "target_country": a["country"],
                       "b": chosen["code"], "b_country": chosen["country"],
                       "b_stratum": chosen["stratum"], "c": c["code"],
                       "c_stratum": c["stratum"]})
    counts = {"candidate_targets": len(candidates), "b_country_cap": cap,
              "targets": len(cohort),
              "target_countries": len({row["target_country"] for row in cohort}),
              "b_donors": len(used), "b_countries": len(used_country),
              "largest_b_country_rows": max(used_country.values(), default=0),
              "largest_b_reuse": max(used.values(), default=0)}
    feasible = (counts["targets"] >= N_MIN and counts["target_countries"] >= C_MIN
                and counts["b_countries"] >= B_COUNTRIES_MIN)
    return {"cohort": cohort, "excluded": dict(sorted(excluded.items())),
            "counts": counts, "feasible": feasible}


def classify(token: int, target: set[int], donor: set[int], candidates: set[int]) -> str:
    """The four outcomes. Target and donor token sets never overlap, by assignment."""
    if target & donor:
        raise ValueError("target and donor countries share a token")
    if token in target:
        return "target"
    if token in donor:
        return "donor"
    return "other_country" if token in candidates else "none"


def decide(rows: list[dict]) -> dict:
    """The registered statements at one layer.

    `rows`: one per target, with `target_country`, `b_country` and, for each
    of T-in, K-in, T-0, K-0, the primary outcome. A statement whose gate
    fails is not read: `holds` is None, whatever its bound.
    """
    for row in rows:
        if any(row[arm] not in OUTCOMES for arm in ("T-in", "K-in", "T-0", "K-0")):
            raise ValueError("an outcome is not one of the four categories")
    first = [row["target_country"] for row in rows]
    second = [row["b_country"] for row in rows]
    donor = {arm: np.array([float(row[arm] == "donor") for row in rows])
             for arm in ("T-in", "K-in", "T-0", "K-0")}
    kept = {arm: float(np.mean([row[arm] == "target" for row in rows]))
            for arm in ("K-in", "K-0")}
    gates = {"G1-in": kept["K-in"] >= K_FLOOR, "G1-0": kept["K-0"] >= K_FLOOR}
    s_in, s_0 = donor["T-in"] - donor["K-in"], donor["T-0"] - donor["K-0"]
    quantities = {"S-in": (s_in, ("G1-in",)), "S-0": (s_0, ("G1-0",)),
                  "P": (s_in - s_0, ("G1-in", "G1-0")),
                  "P'": (s_0 - s_in, ("G1-in", "G1-0"))}
    out = {"G1-in": {"target_share": kept["K-in"], "holds": bool(gates["G1-in"])},
           "G1-0": {"target_share": kept["K-0"], "holds": bool(gates["G1-0"])}}
    for name, (values, needs) in quantities.items():
        lower = bound.two_way_bound(values, first, second)
        read = all(gates[g] for g in needs)
        out[name] = {"contrast": float(values.mean()), "lower": lower, "gates": list(needs),
                     "holds": bool(lower > DELTA) if read else None}
    return out
