#!/usr/bin/env python3
"""GW-BREADCRUMB-1: calibration and power of the registered bound, by simulation.

No model run. Uses the real populations (which regions exist, their
countries and prompt lengths) and the protocol's donor-assignment rule with
simulated eligibility, then simulates per-target donor-naming outcomes with
effects correlated within target country, donor country and donor. Reports
how often each candidate bound exceeds the margin. Used by
docs/gw-breadcrumb-1-protocol.md.

Run from the worktree root: python3 -I -B scripts/gwbreadcrumb1_power.py
(calibration and power; its donor assignment uses a random order in place of
the hash rank), or with the argument `cohort` (the exact assignment rule of
scripts/gwbreadcrumb1.py under simulated eligibility).
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwanswerpath1 as path1  # noqa: E402
import gwbreadcrumb1 as design  # noqa: E402
import gwbreadcrumb1_bound as bound  # noqa: E402

ROOT = path1.ROOT
DELTA = 0.20
B_REUSE = 3
B_COUNTRY_SHARE = 0.10
N_MIN, C_MIN, B_COUNTRIES_MIN = 80, 35, 30
K_RATE = 0.03
ELIGIBILITY, ELIGIBILITY_ICC = 0.41, 0.30
DRAWS = 2000
ASSIGNMENTS, OUTCOMES = 50, 12             # 600 trials per row
KEY = "country|canonical"


def populations() -> list[dict]:
    """Every region that can be a target or a donor: stratum, country, prompt length."""
    shards = collections.defaultdict(set)
    for path in sorted((ROOT / "bench/gw-sg-construct-2").glob("census-protocol-*.json")):
        shard = int(path.stem.rsplit("-", 1)[1])
        for row in json.loads(path.read_text())["rows"]:
            shards[row["edge_id"].split("|")[0]].add(shard)
    ran = set(range(11))                                  # shards 0-10 ran
    out = []
    inventory = json.loads((ROOT / "bench/gw-sg-construct-2/population.json").read_text())
    for e in inventory["entities"]:
        out.append({"code": e["code"], "country": e["country_code"],
                    "length": len(e["cells"][KEY]["token_ids"]),
                    "tokens": e["cells"][KEY]["accepted"],
                    "stratum": "exposed" if shards[e["code"]] & ran else "fresh"})
    for e in json.loads((ROOT / path1.POOL).read_text())["entities"]:
        out.append({"code": e["code"], "country": e["country_code"],
                    "length": len(e["cells"][KEY]["token_ids"]),
                    "tokens": e["cells"][KEY]["accepted"], "stratum": "pool"})
    by_country = collections.defaultdict(set)             # a country's tokens, over its regions
    for r in out:
        by_country[r["country"]] |= set(r["tokens"])
    for r in out:
        r["tokens"] = sorted(by_country[r["country"]])
    return out


def cohort(regions: list[dict], draws: int = 300, seed: int = 4) -> None:
    """The exact assignment rule on the real populations, eligibility simulated."""
    rng = np.random.default_rng(seed)
    scale = 1 / ELIGIBILITY_ICC - 1
    names = ("targets", "target_countries", "b_donors", "b_countries",
             "largest_b_country_share_of_rows", "largest_b_reuse", "without_a_b_donor")
    for eligibility in (ELIGIBILITY, 0.32):
        rows, feasible, capped = [], 0, 0
        for _ in range(draws):
            propensity, eligible = {}, set()
            for r in regions:
                if r["country"] not in propensity:
                    propensity[r["country"]] = rng.beta(eligibility * scale,
                                                        (1 - eligibility) * scale)
                if rng.random() < propensity[r["country"]]:
                    eligible.add(r["code"])
            out = design.assign(regions, eligible)
            c = out["counts"]
            feasible += out["feasible"]
            capped += c["largest_b_country_rows"] >= c["b_country_cap"]
            rows.append((c["targets"], c["target_countries"], c["b_donors"], c["b_countries"],
                         c["largest_b_country_rows"] / max(c["targets"], 1),
                         c["largest_b_reuse"],
                         out["excluded"].get("no_other_country_donor", 0)))
        table = np.array(rows, float)
        print(f"eligibility {eligibility}: {draws} draws; feasible {feasible / draws:.2f}; "
              f"country cap reached in {capped / draws:.2f} of draws")
        for i, name in enumerate(names):
            print(f"   {name:32s} median {np.median(table[:, i]):.2f}  "
                  f"5th {np.percentile(table[:, i], 5):.2f}  "
                  f"95th {np.percentile(table[:, i], 95):.2f}")


def assign(rng, regions: list[dict], eligibility: float) -> list[tuple[str, str, str]]:
    """(target country, B country, B code) per target, by the protocol's rule."""
    scale = 1 / ELIGIBILITY_ICC - 1
    propensity = {}
    eligible = []
    for r in regions:
        if r["country"] not in propensity:
            propensity[r["country"]] = rng.beta(eligibility * scale, (1 - eligibility) * scale)
        if rng.random() < propensity[r["country"]]:
            eligible.append(r)
    by_length = collections.defaultdict(list)
    for r in eligible:
        by_length[r["length"]].append(r)
    # A target needs a same-country, same-length partner; the cap's denominator is fixed here.
    targets = [r for r in eligible if r["stratum"] == "fresh" and any(
        c["country"] == r["country"] and c["code"] != r["code"] for c in by_length[r["length"]])]
    cap = int(B_COUNTRY_SHARE * len(targets))
    used, used_country, out = collections.Counter(), collections.Counter(), []
    for index in rng.permutation(len(targets)):           # stands in for the hash order
        a = targets[index]
        candidates = by_length[a["length"]]
        for j in rng.permutation(len(candidates)):        # stands in for the per-target rank
            b = candidates[j]
            if (b["country"] != a["country"] and used[b["code"]] < B_REUSE
                    and used_country[b["country"]] < cap):
                used[b["code"]] += 1
                used_country[b["country"]] += 1
                out.append((a["country"], b["country"], b["code"]))
                break
    return out


def intercept(rate: float, spread: tuple, rng) -> float:
    """The logit intercept at which the population mean rate is exactly `rate`."""
    noise = sum(rng.normal(0, sd, 200_000) for sd in spread) if any(spread) else np.zeros(1)
    low, high = -12.0, 12.0
    for _ in range(60):
        mid = (low + high) / 2
        if (1 / (1 + np.exp(-(mid + noise)))).mean() < rate:
            low = mid
        else:
            high = mid
    return (low + high) / 2


def rates(regions, eligibility, t_in, t_0, spread, seed=3) -> dict:
    """How often each bound exceeds the margin for S-in, P and P', and how
    often the cohort is feasible. Infeasible cohorts close the experiment and
    are not analysed."""
    rng = np.random.default_rng(seed)
    base_in, base_0 = intercept(t_in, spread, rng), intercept(t_0, spread, rng)
    tally, sizes, feasible, trials = collections.Counter(), [], 0, 0
    for _ in range(ASSIGNMENTS):
        rows = assign(rng, regions, eligibility)
        n = len(rows)
        target, donor_country, donor = (list(x) for x in zip(*rows))
        shape = (n, len(set(target)), len(set(donor_country)), len(set(donor)))
        sizes.append(shape)
        if n < N_MIN or shape[1] < C_MIN or shape[2] < B_COUNTRIES_MIN:
            continue
        feasible += 1
        for _ in range(OUTCOMES):
            trials += 1
            effect = np.zeros(n)
            for labels, sd in zip((target, donor_country, donor), spread):
                draw = {label: rng.normal(0, sd) for label in set(labels)}
                effect += np.array([draw[label] for label in labels])
            bernoulli = lambda p: (rng.random(n) < p).astype(float)
            s_in = bernoulli(1 / (1 + np.exp(-(base_in + effect)))) - bernoulli(K_RATE)
            s_0 = bernoulli(1 / (1 + np.exp(-(base_0 + effect)))) - bernoulli(K_RATE)
            for name, values in (("S-in", s_in), ("P", s_in - s_0), ("P'", s_0 - s_in)):
                tally[name, "two_way"] += bound.two_way_bound(
                    values, target, donor_country) > DELTA
                tally[name, "target_only"] += bound.one_way_bootstrap(
                    values, target, rng) > DELTA
    return {"sizes": np.median(np.array(sizes), axis=0).astype(int).tolist(),
            "feasible": round(feasible / ASSIGNMENTS, 2), "trials": trials,
            **{f"{name} {method}": round(count / max(trials, 1), 3)
               for (name, method), count in sorted(tally.items())}}


def main() -> int:
    bound.DRAWS = DRAWS
    regions = populations()
    if sys.argv[1:] == ["cohort"]:
        cohort(regions)
        return 0
    print(collections.Counter(r["stratum"] for r in regions))
    print(f"{ASSIGNMENTS} assignments x {OUTCOMES} outcome draws per row; "
          "Monte Carlo error about +-0.01 near 0.05")
    print("sizes = median [targets, target countries, B countries, B donors]", flush=True)
    patterns = (("none", (0, 0, 0)), ("target country 0.85", (.85, 0, 0)),
                ("donor country 0.85", (0, .85, 0)), ("donor 0.85", (0, 0, .85)),
                ("all three 0.7", (.7, .7, .7)), ("donor country 1.4", (0, 1.4, 0)),
                ("target 1.1 + donor country 1.1", (1.1, 1.1, 0)))
    show = lambda r, name: {k[len(name) + 1:]: v for k, v in r.items()
                            if k.startswith(name + " ")}
    print("\n== boundary false-positive rates (spreads are on the logit scale)")
    for label, spread in patterns:
        s_in = rates(regions, ELIGIBILITY, DELTA + K_RATE, K_RATE, spread)   # S-in = DELTA
        p = rates(regions, ELIGIBILITY, 0.33, 0.13, spread)                  # P = DELTA
        q = rates(regions, ELIGIBILITY, 0.13, 0.33, spread)                  # P' = DELTA
        print(f"{label:32s} sizes {s_in['sizes']} feasible {s_in['feasible']}")
        print("    S-in", show(s_in, "S-in"), " P", show(p, "P"), " P'", show(q, "P'"),
              flush=True)
    print("\n== power, all three 0.7 on the logit scale, two-way bound")
    for eligibility in (ELIGIBILITY, 0.32):
        for t_in, t_0 in ((.6, .1), (.5, .1), (.4, .05), (.35, .05), (.3, .05), (.5, .3)):
            r = rates(regions, eligibility, t_in, t_0, (.7, .7, .7))
            print(f"eligibility {eligibility} T-in {t_in} T-0 {t_0}: sizes {r['sizes']} "
                  f"feasible {r['feasible']}  S-in {r['S-in two_way']}  P {r['P two_way']}  "
                  f"P' {r[chr(80) + chr(39) + ' two_way']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
