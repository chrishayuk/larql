"""GW-SG-BRIDGE-1 answer classification, eligibility, contrasts and gates.

Implements the frozen form in docs/gw-sg-bridge-1b.md. Inputs are population
records (gwsgbridge1_population.build) and, per arm, the greedy continuation
token ids of every target row. This module never selects or fits anything.
"""
from __future__ import annotations

import math

import numpy as np

SEED = 14112026
DRAWS = 10_000
DELTA = 0.20
DEGENERATE_SE = 1e-15
ROW_FLOOR = 0.60
SUBJECT_FLOOR = 10
RELATION_SUBJECT_FLOOR = 8
CONTROL_CEILING = 0.10
CONFIDENCE = 0.95
HELD_OUT = ("validation", "test")
DONOR_ARMS = ("R", "E", "X")
CONTROL_ARMS = ("P", "Z")

# name, scoring set, (arm, label) minuend, (arm, label) subtrahend, bar
CONTRASTS = (
    ("C-R", "S-X", ("R", "rel"), ("E", "rel"), DELTA),
    ("C-E1", "S-X", ("E", "own"), ("X", "own"), DELTA),
    ("C-E2", "S-E", ("E", "own"), ("E", "ent"), 0.0),
    ("C-X1", "S-X", ("X", "rel"), ("E", "rel"), DELTA),
    ("C-X2", "S-X", ("X", "rel"), ("X", "cross"), 0.0),
)
GATES = {"G-R": ("C-R",), "G-E": ("C-E1", "C-E2"), "G-X": ("C-X1", "C-X2")}
CONTROL = ("G1", "S-X", ("P", "rel"), ("P", "cross"))
# Reported, never gating: each transfer arm against the permuted carrier.
PERMUTED_CONTRASTS = (
    ("rel(R)-rel(P)", "S-R", ("R", "rel"), ("P", "rel")),
    ("own(E)-own(P)", "S-E", ("E", "own"), ("P", "own")),
    ("rel(X)-rel(P)", "S-X", ("X", "rel"), ("P", "rel")),
)
# Worst first. A fail of either kind is a definite non-pass, so it outranks
# a missing verdict: a conjunctive gate with a failed member cannot pass.
VERDICT_ORDER = ("invalid_control", "fail", "underpowered_fail", "insufficient_coverage", "pass")
# Bootstrap streams within a split.
TARGET_STREAM, DONOR_STREAM, CONTROL_STREAM = 0, 1, 2

PARAMETERS = {
    "seed": SEED, "draws": DRAWS, "delta": DELTA, "degenerate_se": DEGENERATE_SE,
    "row_floor": ROW_FLOOR, "subject_floor": SUBJECT_FLOOR,
    "relation_subject_floor": RELATION_SUBJECT_FLOOR, "control_ceiling": CONTROL_CEILING,
    "confidence": CONFIDENCE, "held_out": list(HELD_OUT),
    "contrasts": [[n, s, list(a), list(b), bar] for n, s, a, b, bar in CONTRASTS],
    "gates": {gate: list(members) for gate, members in GATES.items()},
    "control": [CONTROL[0], CONTROL[1], list(CONTROL[2]), list(CONTROL[3])],
    "verdict_order": list(VERDICT_ORDER),
}


def matches(continuation, candidate) -> bool:
    """The candidate's token sequence is an exact prefix of the continuation."""
    candidate = tuple(candidate)
    return tuple(continuation[: len(candidate)]) == candidate


def eligibility(records: list[dict], natural: dict[str, list[int]]) -> dict[str, dict[str, bool]]:
    """Per row, per arm, from natural continuations only."""
    own = {r["edge_id"]: matches(natural[r["edge_id"]], r["candidates"]["own"]) for r in records}
    table = {}
    for record in records:
        target_ok = own[record["edge_id"]]
        entry = {arm: target_ok for arm in CONTROL_ARMS}
        for arm in DONOR_ARMS:
            entry[arm] = target_ok and own[record["donors"][arm]]
        table[record["edge_id"]] = entry
    return table


def _rows(records, eligible, outcomes, split, scoring_set, left, right):
    """Shared eligible rows of one contrast: differences and their keys."""
    diffs, subjects, donors, relations = [], [], [], []
    for record in records:
        edge = record["edge_id"]
        if record["split"] != split or not record["sets"][scoring_set]:
            continue
        if not (eligible[edge][left[0]] and eligible[edge][right[0]]):
            continue
        a = matches(outcomes[left[0]][edge], record["candidates"][left[1]])
        b = matches(outcomes[right[0]][edge], record["candidates"][right[1]])
        diffs.append(float(a) - float(b))
        subjects.append(record["subject"])
        donors.append(record["donor_subject"])
        relations.append(record["relation"])
    return np.array(diffs), subjects, donors, relations


def coverage(records, split, scoring_set, subjects, relations) -> dict:
    in_set = [r for r in records if r["split"] == split and r["sets"][scoring_set]]
    by_relation: dict[str, set] = {}
    for subject, relation in zip(subjects, relations):
        by_relation.setdefault(relation, set()).add(subject)
    all_relations = sorted({r["relation"] for r in records if r["split"] == split})
    per_relation = {rel: len(by_relation.get(rel, ())) for rel in all_relations}
    row_fraction = len(subjects) / len(in_set) if in_set else 0.0
    return {
        "set_rows": len(in_set),
        "eligible_rows": len(subjects),
        "row_fraction": row_fraction,
        "subjects": len(set(subjects)),
        "subjects_by_relation": per_relation,
        "sufficient": bool(
            row_fraction >= ROW_FLOOR
            and len(set(subjects)) >= SUBJECT_FLOOR
            and all(count >= RELATION_SUBJECT_FLOOR for count in per_relation.values())
        ),
    }


def _nearest_rank(values: np.ndarray, q: float) -> float:
    ordered = np.sort(values)
    return float(ordered[max(math.ceil(q * len(ordered)), 1) - 1])


def _draws(series: list[tuple[np.ndarray, list]], universe: list[str],
           rng: np.random.Generator, draws: int):
    """Cluster bootstrap of several row series over one cluster universe.

    Each series is (row differences, row cluster keys). A draw resamples the
    whole universe with replacement, including clusters that contribute no
    row, and recomputes every series as a ratio of sums. A draw in which any
    series has no row is redrawn and counted.
    """
    index = {key: i for i, key in enumerate(universe)}
    sums = np.zeros((len(series), len(universe)))
    counts = np.zeros((len(series), len(universe)))
    for s, (diffs, keys) in enumerate(series):
        for diff, key in zip(diffs, keys):
            sums[s, index[key]] += diff
            counts[s, index[key]] += 1
    out, redraws, filled = np.empty((draws, len(series))), 0, 0
    while filled < draws:
        weights = np.bincount(rng.integers(0, len(universe), len(universe)),
                              minlength=len(universe))
        denominators = counts @ weights
        if np.any(denominators == 0):
            redraws += 1
            if redraws > 100 * draws:
                raise ValueError("bootstrap cannot find a draw with rows in every contrast")
            continue
        out[filled] = (sums @ weights) / denominators
        filled += 1
    return out, redraws


def _lower_bounds(points: np.ndarray, samples: np.ndarray):
    """Studentized one-sided max-statistic lower bounds over one family."""
    se = samples.std(axis=0, ddof=1)
    live = se > DEGENERATE_SE
    critical = 0.0
    if live.any():
        t = (samples[:, live] - points[live]) / se[live]
        critical = max(_nearest_rank(t.max(axis=1), CONFIDENCE), 0.0)
    return np.where(live, points - critical * se, points), se, ~live, critical


def _stream(seed: int, split: str, stream: int) -> np.random.Generator:
    return np.random.default_rng([seed, HELD_OUT.index(split), stream])


def worst(verdicts) -> str:
    return min(verdicts, key=VERDICT_ORDER.index)


def adjudicate(records, eligible, outcomes, split: str, seed: int = SEED,
               draws: int = DRAWS) -> dict:
    """Every contrast, the control check and the three gates for one split."""
    if split not in HELD_OUT:
        raise ValueError(f"only held-out splits are adjudicated: {split}")
    universe = sorted({r["subject"] for r in records if r["split"] == split})
    rows = [_rows(records, eligible, outcomes, split, s, left, right)
            for _, s, left, right, _ in CONTRASTS]
    cover = [coverage(records, split, c[1], r[1], r[3]) for c, r in zip(CONTRASTS, rows)]
    live = [i for i, r in enumerate(rows) if len(r[0])]

    points = np.array([rows[i][0].mean() for i in live])
    lower = np.full(len(live), np.inf)
    degenerate = np.zeros(len(live), dtype=bool)
    detail = []
    for stream, which, name in ((TARGET_STREAM, 1, "target_subject"),
                                (DONOR_STREAM, 2, "donor_subject")):
        if not live:
            break
        samples, redraws = _draws([(rows[i][0], rows[i][which]) for i in live],
                                  universe, _stream(seed, split, stream), draws)
        bound, se, flat, critical = _lower_bounds(points, samples)
        lower = np.minimum(lower, bound)
        degenerate |= flat
        detail.append({"clusters": name, "redraws": redraws, "critical": critical,
                       "se": se.tolist(), "lower": bound.tolist()})

    contrasts = {}
    for i, (name, scoring_set, left, right, bar) in enumerate(CONTRASTS):
        entry = {"set": scoring_set, "bar": bar, "coverage": cover[i]}
        if i in live:
            k = live.index(i)
            point, bound = float(points[k]), float(lower[k])
            relations = sorted(set(rows[i][3]))
            entry.update({
                "point": point, "lower": bound, "degenerate": bool(degenerate[k]),
                "by_relation": {rel: float(np.mean([d for d, r in zip(rows[i][0], rows[i][3])
                                                    if r == rel])) for rel in relations},
            })
            if not cover[i]["sufficient"]:
                entry["verdict"] = "insufficient_coverage"
            elif bound > bar:
                entry["verdict"] = "pass"
            elif point > bar:
                entry["verdict"] = "underpowered_fail"
            else:
                entry["verdict"] = "fail"
        else:
            entry["verdict"] = "insufficient_coverage"
        contrasts[name] = entry

    _, c_set, c_left, c_right = CONTROL
    c_diffs, c_subjects, _, c_relations = _rows(
        records, eligible, outcomes, split, c_set, c_left, c_right)
    control = {"coverage": coverage(records, split, c_set, c_subjects, c_relations)}
    if len(c_diffs) == 0:
        control.update({"valid": False, "reason": "no eligible rows"})
    else:
        c_samples, c_redraws = _draws([(c_diffs, c_subjects)], universe,
                                      _stream(seed, split, CONTROL_STREAM), draws)
        upper = _nearest_rank(c_samples[:, 0], CONFIDENCE)
        control.update({"point": float(c_diffs.mean()), "upper": upper,
                        "redraws": c_redraws, "valid": bool(upper <= CONTROL_CEILING)})

    gates = {gate: "invalid_control" if not control["valid"]
             else worst(contrasts[m]["verdict"] for m in members)
             for gate, members in GATES.items()}
    return {"split": split, "contrasts": contrasts, "control": control,
            "gates": gates, "bootstrap": detail}


def summarize(by_split: dict[str, dict]) -> dict[str, str]:
    """A gate passes only if it passes on validation and on test."""
    return {gate: worst(by_split[s]["gates"][gate] for s in HELD_OUT) for gate in GATES}


def secondary(records, eligible, outcomes, split: str) -> dict:
    """Descriptive only: label rates on S-X and the permuted-control contrasts."""
    rates = {}
    for arm in DONOR_ARMS + CONTROL_ARMS:
        kept = [r for r in records if r["split"] == split and r["sets"]["S-X"]
                and eligible[r["edge_id"]][arm]]
        rates[arm] = {"rows": len(kept)}
        for label in ("own", "rel", "ent", "cross"):
            hits = sum(matches(outcomes[arm][r["edge_id"]], r["candidates"][label]) for r in kept)
            rates[arm][label] = hits / len(kept) if kept else None
    permuted = {}
    for name, scoring_set, left, right in PERMUTED_CONTRASTS:
        diffs, _, _, _ = _rows(records, eligible, outcomes, split, scoring_set, left, right)
        permuted[name] = {"rows": len(diffs), "point": float(diffs.mean()) if len(diffs) else None}
    return {"split": split, "rates_on_S-X": rates, "permuted_control": permuted}
