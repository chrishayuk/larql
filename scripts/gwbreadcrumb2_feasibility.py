#!/usr/bin/env python3
"""GW-BREADCRUMB-2: model-free feasibility of the admin2 confirmation inventory.

From the inventory built by scripts/gwbreadcrumb2_population.py and nothing
else: no model run, no model output. For each per-country cap it reports the
capped set, equal-length donor availability (B, C, C2), and the cohort the
assignment rule would give under simulated eligibility at the predeclared
rates, as GW-BREADCRUMB-1's cohort simulation did.

    python3 -I scripts/gwbreadcrumb2_feasibility.py INVENTORY OUT
"""
from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

CAP_SEED = "larql-gwbreadcrumb2-admin2-cap-v1"
RANK_SEED = "larql-gwbreadcrumb2-donor-rank-v1"
CAPS = (10, 20, 40)
TARGET_SEED = "larql-gwbreadcrumb2-target-balance-v1"
TARGET_CAP = 200
FLOORS = (120, 35, 30)            # targets, target countries, B countries (proposed)
RATES = (0.2, 0.3, 0.4)
ICC = 0.30                         # between-country correlation, as GW-BREADCRUMB-1
DRAWS = 300
SIM_SEED = 20261115
B_REUSE = 3
B_COUNTRY_SHARE = 0.10
SECONDS_PER_BASELINE_RUN = 2.0     # measured in qualification


def sha_key(*parts: str) -> str:
    return hashlib.sha256(json.dumps(list(parts)).encode()).hexdigest()


def capped(entities: list[dict], cap: int) -> list[dict]:
    """At most `cap` regions per country, the first by a fixed hash order."""
    by_country = collections.defaultdict(list)
    for e in entities:
        by_country[e["country_code"]].append(e)
    out = []
    for cc in sorted(by_country):
        out += sorted(by_country[cc], key=lambda e: sha_key(CAP_SEED, e["code"]))[:cap]
    return out


def rank(a: str, b: str = "") -> str:
    return sha_key(RANK_SEED, a, b)


SUBJECT_START = 4                 # after <bos> The country of


def subject_disjoint(a: dict, c: dict) -> bool:
    """No subject position carries the same token in both prompts. Required
    of the subject-arm donors only (owner's decision, 2026-11-15). Prompts
    are of equal length."""
    ids_a, ids_c = a["token_ids"], c["token_ids"]
    return all(ids_a[p] != ids_c[p] for p in range(SUBJECT_START, len(ids_a) - 1))


def rankings(regions: list[dict]) -> tuple[list[dict], dict]:
    """Every region's target order, and each region's equal-length candidates
    ranked by the donor rule. Computed once; eligibility only filters it."""
    by_length = collections.defaultdict(list)
    for r in regions:
        by_length[r["length"]].append(r)
    ranked = {}
    for a in regions:
        full = sorted((c for c in by_length[a["length"]] if c["code"] != a["code"]),
                      key=lambda c: rank(a["code"], c["code"]))
        ranked[a["code"]] = ([c for c in full if c["country_code"] == a["country_code"]],
                             [c for c in full if c["country_code"] != a["country_code"]
                              and not set(c["accepted"]) & set(a["accepted"])])
    order = sorted(regions, key=lambda r: rank(r["code"]))
    return order, ranked


def balanced(candidates: list, limit: int) -> list:
    """At most `limit` targets, country-balanced: countries in a fixed hash
    order, each country's targets in rank order, one per country per round."""
    by_country = collections.defaultdict(list)
    for item in candidates:                      # already in target rank order
        by_country[item[0]["country_code"]].append(item)
    countries = sorted(by_country, key=lambda cc: sha_key(TARGET_SEED, cc))
    out, depth = [], 0
    while len(out) < limit and any(len(by_country[cc]) > depth for cc in countries):
        for cc in countries:
            if len(by_country[cc]) > depth and len(out) < limit:
                out.append(by_country[cc][depth])
        depth += 1
    return out


def assign(regions: list[dict], eligible: set[str], prepared=None,
           target_cap: int | None = None, require_b2: bool = False) -> dict:
    """B, C and C2 for every eligible region, by GW-BREADCRUMB-1's rule with C2.

    `regions`: code, country_code, length, accepted. Every eligible region is a
    candidate target; donors are eligible regions of the same level. A second
    foreign donor B2 (another country, token-disjoint from A and B) is looked
    for and counted; it is not required.
    """
    order, all_ranked = prepared or rankings(regions)
    excluded = collections.Counter()
    candidates = []
    for a in order:
        if a["code"] not in eligible:
            continue
        same_all, foreign = all_ranked[a["code"]]
        same = [c for c in same_all if c["code"] in eligible][:2]
        if len(same) < 2:
            excluded["fewer_than_two_same_country_donors"] += 1
            continue
        candidates.append((a, foreign, same))
    if target_cap is not None:
        candidates = balanced(candidates, target_cap)
    cap = int(B_COUNTRY_SHARE * len(candidates))
    used, used_country, cohort, with_b2 = collections.Counter(), collections.Counter(), [], 0
    for a, foreign, same in candidates:
        # `foreign` is already other-country and token-disjoint from A.
        chosen = next((b for b in foreign
                       if b["code"] in eligible
                       and used[b["code"]] < B_REUSE
                       and used_country[b["country_code"]] < cap), None)
        if chosen is None:
            excluded["no_other_country_donor"] += 1
            continue
        second = next((b2 for b2 in foreign
                       if b2["code"] in eligible
                       and b2["country_code"] != chosen["country_code"]
                       and not set(b2["accepted"]) & set(chosen["accepted"])
                       and used[b2["code"]] < B_REUSE
                       and used_country[b2["country_code"]] < cap), None)
        with_b2 += second is not None
        if require_b2 and second is None:
            excluded["no_second_other_country_donor"] += 1
            continue
        for donor in (chosen, second) if second is not None else (chosen,):
            used[donor["code"]] += 1
            used_country[donor["country_code"]] += 1
        cohort.append({"target": a["code"], "target_country": a["country_code"],
                       "b": chosen["code"], "b_country": chosen["country_code"],
                       "b2": second["code"] if second else None,
                       "b2_country": second["country_code"] if second else None,
                       "c": same[0]["code"], "c2": same[1]["code"]})
    targets = collections.Counter(row["target_country"] for row in cohort)
    return {"cohort": cohort, "candidate_targets": len(candidates), "b_country_cap": cap,
            "targets_with_a_b2": with_b2,
            "targets": len(cohort), "target_countries": len(targets),
            # Countries supplying B or B2, counted together, as the caps are.
            "b_countries": len(used_country),
            "b_role_countries": len({row["b_country"] for row in cohort}),
            "largest_b_country_share": max(used_country.values(), default=0) / max(len(cohort), 1),
            "largest_target_country_share": max(targets.values(), default=0) / max(len(cohort), 1),
            "excluded": dict(excluded)}


def assign_secondary(regions: list[dict], eligible: set[str], primary: dict,
                     prepared=None) -> dict:
    """Subject-arm donors for the primary cohort's targets, in its order.

    For each primary target: C_s, the first ranked eligible same-country
    donor sharing no subject token at the same position; B_s and B2_s, as
    B and B2 but also subject-disjoint from A, under their own caps (reuse
    3, counted together; one country at most 10% of the primary cohort).
    A target lacking any of them has its subject arms marked unavailable,
    by reason. It stays in the primary cohort.
    """
    order, all_ranked = prepared or rankings(regions)
    by_code = {r["code"]: r for r in regions}
    cap = int(B_COUNTRY_SHARE * len(primary["cohort"]))
    used, used_country = collections.Counter(), collections.Counter()
    cohort, unavailable = [], collections.Counter()
    for row in primary["cohort"]:
        a = by_code[row["target"]]
        same_all, foreign = all_ranked[a["code"]]
        c_s = next((c for c in same_all
                    if c["code"] in eligible and subject_disjoint(a, c)), None)
        if c_s is None:
            unavailable["no_subject_disjoint_same_country_donor"] += 1
            continue
        b_s = next((b for b in foreign
                    if b["code"] in eligible and subject_disjoint(a, b)
                    and used[b["code"]] < B_REUSE and used_country[b["country_code"]] < cap),
                   None)
        if b_s is None:
            unavailable["no_subject_disjoint_other_country_donor"] += 1
            continue
        b2_s = next((b for b in foreign
                     if b["code"] in eligible and subject_disjoint(a, b)
                     and b["country_code"] != b_s["country_code"]
                     and not set(b["accepted"]) & set(b_s["accepted"])
                     and used[b["code"]] < B_REUSE and used_country[b["country_code"]] < cap),
                    None)
        if b2_s is None:
            unavailable["no_subject_disjoint_second_other_country_donor"] += 1
            continue
        for donor in (b_s, b2_s):
            used[donor["code"]] += 1
            used_country[donor["country_code"]] += 1
        cohort.append({"target": a["code"], "target_country": a["country_code"],
                       "b_s": b_s["code"], "b_s_country": b_s["country_code"],
                       "b2_s": b2_s["code"], "b2_s_country": b2_s["country_code"],
                       "c_s": c_s["code"]})
    targets = collections.Counter(row["target_country"] for row in cohort)
    return {"cohort": cohort, "targets": len(cohort), "target_countries": len(targets),
            "b_countries": len(used_country), "b_country_cap": cap,
            "share_of_primary": len(cohort) / max(len(primary["cohort"]), 1),
            "unavailable": dict(unavailable)}


DEVELOPMENT_SOURCES = ("bench/gw-sg-construct-2/population.json",
                       "bench/gw-answer-path-1/pool.json")


def development_regions(root: Path | None = None) -> list[dict]:
    """The development inventory (r7): every region of the GW-SG-CONSTRUCT-2
    inventory and the GW-ANSWER-PATH-1 pool, with its `country|canonical`
    prompt. A country's accepted tokens are the union over its regions, as
    GW-BREADCRUMB-1 built them."""
    root = root or Path(__file__).resolve().parent.parent
    out, seen = [], set()
    for path in DEVELOPMENT_SOURCES:
        for e in json.loads((root / path).read_text(encoding="utf-8"))["entities"]:
            if e["code"] in seen:
                raise ValueError(f"a region is in two development sources: {e['code']}")
            seen.add(e["code"])
            cell = e["cells"]["country|canonical"]
            out.append({"code": e["code"], "country_code": e["country_code"],
                        "token_ids": cell["token_ids"], "length": len(cell["token_ids"]),
                        "accepted": list(cell["accepted"])})
    by_country = collections.defaultdict(set)
    for r in out:
        by_country[r["country_code"]] |= set(r["accepted"])
    for r in out:
        r["accepted"] = sorted(by_country[r["country_code"]])
    return sorted(out, key=lambda r: r["code"])


def development_cohort(regions: list[dict], eligible: set[str]) -> dict:
    """The development cohort (r7), by the confirmation rules without the
    200-target cap: every eligible region with B, B2, C and C2 is a primary
    target; the subject-arm donors follow for those targets. A target
    without subject-arm donors stays in the primary cohort; its subject arms
    are marked unavailable. Eligibility (rules 1–4) comes from the
    development baselines at stage 5 and is passed in."""
    prepared = rankings(regions)
    primary = assign(regions, eligible, prepared, target_cap=None, require_b2=True)
    secondary = assign_secondary(regions, eligible, primary, prepared)
    with_subject = {row["target"] for row in secondary["cohort"]}
    return {"primary": primary, "secondary": secondary,
            "subject_arms": {row["target"]: row["target"] in with_subject
                             for row in primary["cohort"]}}


def concentration(cohort: list[dict]) -> dict:
    """The two envelope metrics of a primary cohort, as exact fractions
    (numerator, n):

    - target: the largest number of rows sharing one target country;
    - donor: the largest number of rows in which one country appears as B or
      B2 (a row counts once per country, even where that country is both).
    """
    n = len(cohort)
    targets = collections.Counter(r["target_country"] for r in cohort)
    donors = collections.Counter()
    for r in cohort:
        for c in {r["b_country"], r["b2_country"]}:
            donors[c] += 1
    return {"n": n, "target": [max(targets.values()), n], "donor": [max(donors.values()), n]}


def load_envelope(calibration_path, expected_sha256: str) -> dict:
    """The frozen envelope, read from the calibration output's `envelope`
    field, never retyped. Refuses (ValueError) unless the file's sha256
    equals `expected_sha256` ("sha256:<hex>"), and unless the field holds a
    [numerator, denominator] of positive integers for both metrics."""
    data = Path(calibration_path).read_bytes()
    got = "sha256:" + hashlib.sha256(data).hexdigest()
    if got != expected_sha256:
        raise ValueError(f"calibration output hash {got} is not the frozen {expected_sha256}")
    env = json.loads(data)["envelope"]
    for key in ("target", "donor"):
        frac = env.get(key)
        if not (isinstance(frac, list) and len(frac) == 2
                and all(isinstance(x, int) and not isinstance(x, bool) and x > 0 for x in frac)
                and frac[0] <= frac[1]):
            raise ValueError(f"envelope {key} is not a valid fraction: {frac!r}")
    return {"target": env["target"], "donor": env["donor"]}


def envelope_check(cohort: list[dict], envelope: dict) -> dict:
    """The frozen confirmation envelope. `envelope` holds the largest
    target and donor fractions over the admitted calibration structures, as
    [numerator, denominator]. The cohort passes only if each of its fractions
    is at most the envelope's, compared exactly (a/b ≤ c/d as a·d ≤ c·b),
    with no tolerance. A cohort that fails is not analysed: the experiment
    closes as infeasible."""
    got = concentration(cohort)
    ok = {}
    for key in ("target", "donor"):
        (a, b), (c, d) = got[key], envelope[key]
        ok[key] = a * d <= c * b
    return {"pass": all(ok.values()), "within": ok, "cohort": got, "envelope": envelope}


def availability(regions: list[dict]) -> dict:
    """Per region, before any eligibility: equal-length donors of each kind."""
    by_length = collections.defaultdict(list)
    for r in regions:
        by_length[r["length"]].append(r)
    two_same, any_b = 0, 0
    for a in regions:
        others = [c for c in by_length[a["length"]] if c["code"] != a["code"]]
        two_same += sum(c["country_code"] == a["country_code"] for c in others) >= 2
        any_b += any(c["country_code"] != a["country_code"]
                     and not set(c["accepted"]) & set(a["accepted"]) for c in others)
    return {"regions": len(regions), "with_two_same_country_equal_length": two_same,
            "with_a_different_country_equal_length": any_b}


def simulate(regions: list[dict], rate: float, rng, prepared=None, secondary=False,
             **rule) -> dict:
    scale = 1 / ICC - 1
    rows = []
    prepared = prepared or rankings(regions)
    for _ in range(DRAWS):
        propensity, eligible = {}, set()
        for r in regions:
            if r["country_code"] not in propensity:
                propensity[r["country_code"]] = rng.beta(rate * scale, (1 - rate) * scale)
            if rng.random() < propensity[r["country_code"]]:
                eligible.add(r["code"])
        out = assign(regions, eligible, prepared, **rule)
        if secondary:
            sec = assign_secondary(regions, eligible, out, prepared)
            out.update({f"secondary_{k}": sec[k] for k in
                        ("targets", "target_countries", "b_countries", "share_of_primary")})
        rows.append(out)
    keys = ("targets", "target_countries", "b_countries", "largest_b_country_share",
            "largest_target_country_share", "targets_with_a_b2")
    if secondary:
        keys += ("secondary_targets", "secondary_target_countries", "secondary_b_countries",
                 "secondary_share_of_primary")
    table = {k: np.array([r[k] for r in rows], float) for k in keys}
    summary = {k: {"median": float(np.median(v)), "p5": float(np.percentile(v, 5)),
                   "p95": float(np.percentile(v, 95))} for k, v in table.items()}
    summary["share_of_draws_meeting"] = {
        f"targets>={n},countries>={c},b_countries>={b}": float(np.mean(
            (table["targets"] >= n) & (table["target_countries"] >= c)
            & (table["b_countries"] >= b)))
        for n, c, b in ((80, 35, 30), FLOORS, (150, 50, 40))}
    return summary


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: INVENTORY OUT", file=sys.stderr)
        return 2
    inventory_path = Path(argv[0])
    body = json.loads(inventory_path.read_text(encoding="utf-8"))
    entities = body["entities"]
    rng = np.random.default_rng(SIM_SEED)
    out = {"schema": "larql.gwbreadcrumb2.feasibility.v1", "model_execution": "none",
           "inventory_sha256": "sha256:" + hashlib.sha256(inventory_path.read_bytes()).hexdigest(),
           "rules": {"cap_seed": CAP_SEED, "rank_seed": RANK_SEED, "icc": ICC, "draws": DRAWS,
                     "sim_seed": SIM_SEED, "b_reuse": B_REUSE,
                     "b_country_share": B_COUNTRY_SHARE},
           "inventory": {"regions": len(entities),
                         "countries": len({e["country_code"] for e in entities})},
           "caps": {}}
    for cap in CAPS:
        regions = capped(entities, cap)
        out["caps"][str(cap)] = {
            "countries": len({r["country_code"] for r in regions}),
            "countries_with_at_least_3": sum(
                v >= 3 for v in collections.Counter(r["country_code"] for r in regions).values()),
            "stage_b_hours": round(len(regions) * SECONDS_PER_BASELINE_RUN / 3600, 2),
            "availability": availability(regions),
            "simulated": {str(rate): simulate(regions, rate, rng) for rate in RATES},
        }
    # The owner's rule (2026-11-15): 20 per country; primary (W-in) donors
    # B, B2, C and C2 all required, without a subject-token rule; at most
    # TARGET_CAP targets, country-balanced, chosen before any foreign donor
    # is assigned. Subject-arm donors (C_s, B_s, B2_s) subject-disjoint and
    # assigned separately; their absence never removes a primary target.
    regions = capped(entities, 20)
    prepared = rankings(regions)
    out["decided"] = {
        "cap_per_country": 20, "target_cap": TARGET_CAP,
        "primary_requires": ["B", "B2", "C", "C2"],
        "secondary_requires": ["C_s", "B_s", "B2_s"], "secondary_rule": "subject-disjoint",
        "target_seed": TARGET_SEED, "proposed_floors": dict(zip(
            ("targets", "target_countries", "b_countries"), FLOORS)),
        "simulated": {str(rate): simulate(regions, rate, rng, prepared, secondary=True,
                                          target_cap=TARGET_CAP, require_b2=True)
                      for rate in (0.1, 0.15) + RATES},
    }
    with open(argv[1], "x", encoding="utf-8") as handle:
        handle.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
