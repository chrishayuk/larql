#!/usr/bin/env python3
"""GW-BREADCRUMB-2: the registered bound, p-value and primary decision.

**Registered (final pre-freeze revision):**

- `bound_country` / `p_value_country`: one country namespace, each row
  belonging by multiple membership to every country it touches in any role
  (roles [A, B] for weakening, [A, B, B2] for direction), t on `role_df`
  degrees of freedom (the smallest per-role country count, minus one).
  Validity is shown only for the calibrated cases, not in general.
- `decide_primary(...)`: the W-in fixed sequence (gate, weakening,
  direction). It fails closed: it refuses unless given a valid frozen
  primary factor record and a runner qualification record.

There is no confirmatory secondary family. W-subject, W-sclamp and W-comb
are exploratory and descriptive only (sixth review, owner's decision).

**Kept for reference, not registered:**

- `bound`, `p_value`: r5's two-way form, using GW-BREADCRUMB-1's variance
  (`gwbreadcrumb1_bound`, imported unchanged; that file is frozen);
- `bound_membership`, `p_value_membership`: r5's crossover form;
- `wild_p_value`: a rejected bootstrap.

numpy only. See docs/gw-breadcrumb-2-protocol.md ("Inference").
"""
from __future__ import annotations

import functools
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwbreadcrumb1_bound as b1  # noqa: E402

ALPHA = 0.05
KINDS = ("weakening", "direction")
# The registered W-in decision rule (protocol "Inference", "Gates"). The
# thresholds are the owner's substantive effect sizes; the gate floors are
# the same-country control.
DELTA_REL = 0.25          # S-in: mean D_rel above this
DELTA_DIR = 0.5           # S-in-dir: mean Dir above this, nats
K_FLOOR = 0.70            # G-in: target share under W-in-K at least this
RETAINED_FLOOR = 0.75     # G-in: median M(W-in-K)/M(N) at least this
# Readiness of the W-in primary, from the frozen model-free calibration.
PRIMARY_READY, STOP = "PRIMARY_READY", "STOP"
# The factors a frozen record may carry: the calibration grid.
FACTOR_GRID = tuple(round(1.0 - 0.05 * i, 2) for i in range(11))   # 1.00 … 0.50


def parse_primary_factors(record) -> dict:
    """The frozen primary factor record, validated. Accepts {"weakening": f,
    "direction": f} or the calibration's {"weakening": {"1.0": f}, ...}.
    Refuses (ValueError) anything missing, extra, off the grid or not a
    number: no default is ever substituted."""
    if not isinstance(record, dict) or set(record) != set(KINDS):
        raise ValueError("a primary factor record needs exactly 'weakening' and 'direction'")
    out = {}
    for kind in KINDS:
        value = record[kind]
        if isinstance(value, dict):
            if set(map(lambda k: round(float(k), 6), value)) != {1.0}:
                raise ValueError(f"{kind}: the primary record holds weight 1 only")
            value = next(iter(value.values()))
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{kind}: factor is not a number")
        value = float(value)
        if round(value, 2) not in FACTOR_GRID or abs(value - round(value, 2)) > 1e-12:
            raise ValueError(f"{kind}: factor {value} is not on the calibration grid")
        out[kind] = value
    return out


@functools.lru_cache(maxsize=None)
def _t_table(df: int):
    """The t distribution's CDF on a grid, as GW-BREADCRUMB-1 integrates it."""
    if df < 1:
        raise ValueError("a t distribution needs at least one degree of freedom")
    norm = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)
    grid = np.linspace(0.0, 400.0, 4_000_001)
    density = norm * (1 + grid ** 2 / df) ** (-(df + 1) / 2)
    cumulative = 0.5 + np.concatenate(
        [[0.0], np.cumsum((density[1:] + density[:-1]) / 2 * np.diff(grid))])
    return grid, cumulative


def t_quantile(df: int, level: float) -> float:
    """The (1 − level) quantile of t, for 0 < level < 0.5."""
    if not 0 < level < 0.5:
        raise ValueError("a one-sided level must be in (0, 0.5)")
    grid, cumulative = _t_table(df)
    return float(np.interp(1 - level, cumulative, grid))


def t_upper_tail(df: int, statistic: float) -> float:
    grid, cumulative = _t_table(df)
    upper = 1 - float(np.interp(abs(statistic), grid, cumulative))
    return upper if statistic >= 0 else 1 - upper


def _moments(values, first, second):
    values = np.asarray(values, dtype=float)
    if not (len(values) == len(first) == len(second)):
        raise ValueError("values and labels differ in length")
    variance, groups = b1.two_way_variance(values, first, second)
    return float(values.mean()), math.sqrt(variance), groups - 1


def membership_variance(values, memberships) -> tuple[float, int]:
    """Cluster-robust variance of the mean when a row may belong to several
    clusters: its centred score is added to every cluster it belongs to
    (multiple membership). With one cluster per row it is
    `gwbreadcrumb1_bound.cluster_variance`."""
    values = np.asarray(values, dtype=float)
    names = sorted({g for groups in memberships for g in groups})
    if len(names) < 2:
        raise ValueError("a cluster-robust variance needs at least two clusters")
    lookup = {g: i for i, g in enumerate(names)}
    sums = np.zeros(len(names))
    centred = values - values.mean()
    for value, groups in zip(centred, memberships):
        for g in set(groups):
            sums[lookup[g]] += value
    groups = len(names)
    return float(groups / (groups - 1) * (sums ** 2).sum() / len(values) ** 2), groups


def two_way_membership_variance(values, first, second_sets) -> tuple[float, int]:
    """GW-BREADCRUMB-1's floored two-way variance, with the second clustering
    by multiple membership: `second_sets[i]` holds row i's donor countries
    (B's and B2's, for the crossover). The intersection clustering is the
    set of (first, second) cells a row belongs to."""
    v1, g1 = membership_variance(values, [[x] for x in first])
    v2, g2 = membership_variance(values, second_sets)
    v12, _ = membership_variance(values, [[(a, b) for b in set(bs)]
                                          for a, bs in zip(first, second_sets)])
    return max(v1 + v2 - v12, v1, v2), min(g1, g2)


def _moments_membership(values, first, second_sets):
    values = np.asarray(values, dtype=float)
    if not (len(values) == len(first) == len(second_sets)):
        raise ValueError("values and labels differ in length")
    variance, groups = two_way_membership_variance(values, first, second_sets)
    return float(values.mean()), math.sqrt(variance), groups - 1


def bound_membership(values, first, second_sets, level: float = ALPHA) -> float:
    mean, se, df = _moments_membership(values, first, second_sets)
    return mean - t_quantile(df, level) * se


def p_value_membership(values, first, second_sets, delta: float) -> float:
    mean, se, df = _moments_membership(values, first, second_sets)
    if se <= 0:
        return 0.0 if mean > delta else 1.0
    return t_upper_tail(df, (mean - delta) / se)


WEBB = np.array([-math.sqrt(1.5), -1.0, -math.sqrt(0.5),
                 math.sqrt(0.5), 1.0, math.sqrt(1.5)])
WILD_DRAWS = 9_999
WILD_SEED = 20261115


def wild_statistics(values, first, second, delta: float, weights) -> tuple[float, np.ndarray]:
    """REJECTED METHOD, kept for the record. The observed t and its
    restricted wild-cluster bootstrap replicates.

    Null imposed: x*_i = delta + w_g(i) (x_i − delta), with one weight per
    `first` cluster per draw (`weights`: draws × clusters). Each replicate is
    studentised with r5's floored two-way variance, not the registered r7
    variance."""
    values = np.asarray(values, dtype=float)
    index, groups = b1._index(first)
    if weights.shape[1] != groups:
        raise ValueError("one weight per first-clustering cluster per draw")
    mean, se, _ = _moments(values, first, second)
    observed = (mean - delta) / se if se > 0 else (math.inf if mean > delta else -math.inf)
    star = delta + weights[:, index] * (values - delta)[None, :]
    stats = np.empty(len(weights))
    for d, row in enumerate(star):
        m, s, _ = _moments(row, first, second)
        stats[d] = (m - delta) / s if s > 0 else 0.0
    return observed, stats


def wild_p_value(values, first, second, delta: float, draws: int = WILD_DRAWS,
                 seed: int = WILD_SEED) -> float:
    """REJECTED METHOD, kept for the record; not used by any registered
    statement. A restricted wild cluster bootstrap-t (Webb six-point weights
    on target-country clusters, `draws` draws from `seed`;
    p = (1 + #{t* ≥ t}) / (draws + 1)). It failed the model-free calibration
    in r5 (up to 0.074 under left skew, 0.068 under donor-country
    dependence)."""
    _, groups = b1._index(first)
    rng = np.random.default_rng(seed)
    weights = rng.choice(WEBB, size=(draws, groups))
    observed, stats = wild_statistics(values, first, second, delta, weights)
    return float((1 + np.sum(stats >= observed)) / (draws + 1))


def role_df(roles) -> int:
    """Role-aware degrees of freedom (r7): the smallest number of distinct
    countries in any one role, minus one. Donor-only countries do not add
    degrees of freedom to a statistic whose target role has few clusters."""
    return min(len(set(r)) for r in roles) - 1


def _moments_country(values, roles):
    values = np.asarray(values, dtype=float)
    if any(len(r) != len(values) for r in roles):
        raise ValueError("values and role labels differ in length")
    memberships = [list(m) for m in zip(*roles)]
    variance, _ = membership_variance(values, memberships)
    return float(values.mean()), math.sqrt(variance), role_df(roles)


def readable(roles) -> bool:
    """A statement is read only if every role it touches has at least two
    distinct countries (r7)."""
    return all(len(set(r)) >= 2 for r in roles)


def bound_country(values, roles, level: float = ALPHA) -> float:
    """The registered bound: one country namespace, each row belonging to
    every country it touches in any role. `roles`: per-role label lists,
    [A, B] for weakening, [A, B, B2] for direction. t on `role_df` degrees of
    freedom."""
    mean, se, df = _moments_country(values, roles)
    return mean - t_quantile(df, level) * se


def p_value_country(values, roles, delta: float) -> float | None:
    """The registered one-sided p-value of "mean > delta". None when a role
    has fewer than two distinct countries: such a statement is not read."""
    if not readable(roles):
        return None
    mean, se, df = _moments_country(values, roles)
    if se <= 0:
        return 0.0 if mean > delta else 1.0
    return t_upper_tail(df, (mean - delta) / se)


def bound(values, first, second, level: float = ALPHA) -> float:
    mean, se, df = _moments(values, first, second)
    return mean - t_quantile(df, level) * se


def p_value(values, first, second, delta: float) -> float:
    mean, se, df = _moments(values, first, second)
    if se <= 0:
        return 0.0 if mean > delta else 1.0
    return t_upper_tail(df, (mean - delta) / se)


def primary_inputs(rows: list[dict]) -> dict:
    """The W-in decision's inputs from per-target rows, with the frozen
    scoring code. Each row: `gwbreadcrumb2_score.per_target` output for W-in
    (D_rel, Dir, outcome, retained_K) plus target_country, b_country and
    b2_country.

    - p_in: `p_value_country` of mean D_rel > DELTA_REL, roles [A, B];
    - p_dir: `p_value_country` of mean Dir > DELTA_DIR, roles [A, B, B2];
    - gate_in: `gwbreadcrumb2_score.gate` at K_FLOOR and RETAINED_FLOOR.
    """
    import gwbreadcrumb2_score as score

    if not rows:
        raise ValueError("no rows")
    d = [r["D_rel"] for r in rows]
    g = [r["Dir"] for r in rows]
    return {"p_in": p_value_country(d, score.roles(rows, "weakening"), DELTA_REL),
            "p_dir": p_value_country(g, score.roles(rows, "direction"), DELTA_DIR),
            "gate_in": bool(score.gate(rows, K_FLOOR, RETAINED_FLOOR)),
            "n": len(rows)}


def decide_primary(p_in, p_dir, gate_in: bool, factors, runner) -> dict:
    """The registered W-in decision: a fixed sequence at family-wise ALPHA.

    1. G-in must hold, or nothing is read.
    2. S-in: weakening p-value at most factor_weakening × ALPHA.
    3. S-in-dir, only if S-in holds: direction p-value at most
       factor_direction × ALPHA.

    Fails closed. It raises unless `factors` is a valid frozen primary
    record (`parse_primary_factors`) and `runner` is a qualification record
    {"status": "qualified", "runner_sha256": "sha256:..."}. A p-value of
    None (a role with fewer than two countries) is not read. It never
    substitutes a default factor."""
    f = parse_primary_factors(factors)
    if not (isinstance(runner, dict) and runner.get("status") == "qualified"
            and isinstance(runner.get("runner_sha256"), str)
            and runner["runner_sha256"].startswith("sha256:")
            and len(runner["runner_sha256"]) == len("sha256:") + 64):
        raise ValueError("the runner is not qualified: no decision is made")
    if not isinstance(gate_in, bool):
        raise ValueError("the gate must be a boolean")
    s_in = bool(gate_in and p_in is not None and p_in <= f["weakening"] * ALPHA)
    s_dir = bool(s_in and p_dir is not None and p_dir <= f["direction"] * ALPHA)
    return {"G-in": gate_in, "S-in": s_in, "S-in-dir": s_dir,
            "levels": {"weakening": f["weakening"] * ALPHA,
                       "direction": f["direction"] * ALPHA},
            "runner_sha256": runner["runner_sha256"]}
