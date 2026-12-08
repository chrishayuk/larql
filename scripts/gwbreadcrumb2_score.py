#!/usr/bin/env python3
"""GW-BREADCRUMB-2: scoring, from answer-position records to the registered
per-target quantities. Pure functions, no model. Frozen with the decision
procedure (protocol stage 3).

An arm's record, as the runner writes it at the answer position:
    candidate_logits: logits of the frozen candidate tokens, in their order
    log_normalizer:   logsumexp of the logits over the full vocabulary
    next:             the greedy next token over the full vocabulary

Log-probabilities are `logit − log_normalizer`, in nats. A margin within one
run does not need the normalizer; a difference between runs does.

See docs/gw-breadcrumb-2-protocol.md ("Readout", "Eligibility", "Gates").
"""
from __future__ import annotations

import statistics

OUTCOMES = ("target", "donor", "other_country", "none")


def best(record: dict, candidates: list[int], tokens: set[int]) -> float:
    """The largest log-probability among `tokens` (a country's accepted
    tokens, all of which are candidates)."""
    if not tokens or not tokens <= set(candidates):
        raise ValueError("a country's tokens must be non-empty candidate tokens")
    logits = record["candidate_logits"]
    if len(logits) != len(candidates):
        raise ValueError("candidate logits and candidate tokens differ in length")
    return max(l for l, c in zip(logits, candidates) if c in tokens) - record["log_normalizer"]


def gap(record: dict, candidates: list[int], own: set[int]) -> float:
    """Eligibility rule 4: A's best token over the best candidate token that
    is not one of A's. Countries sharing a first token with A (" United",
    " South", ...) therefore never count against it."""
    others = set(candidates) - own
    return best(record, candidates, own) - best(record, candidates, others)


GAP_MIN = 1.0      # eligibility rule 4, nats


def eligible(continuation: list[int], own: set[int], candidates: list[int],
             answer_record: dict | None, gap_min: float = GAP_MIN) -> dict:
    """Eligibility rules 1–4 from a region's own stage-B baseline.

    Rules 1–3 are GW-BREADCRUMB-1's, by its frozen `path_length`: the
    continuation begins " located in"; the first candidate country token
    within 12 tokens after " in" is the region's own; and it comes at least
    one token after " in" (k ≥ 1). Rule 4: at the answer position (the
    natural run's record there), A's best accepted token exceeds the best
    candidate token not among A's by at least `gap_min` nats (`gap`).
    Rule 4 is read only if rules 1–3 hold."""
    import gwbreadcrumb1 as design

    k = design.path_length(continuation, own, set(candidates))
    if k is None:
        return {"eligible": False, "k": None, "gap": None, "failed": "rules_1_to_3"}
    if answer_record is None:
        raise ValueError("rule 4 needs the natural answer-position record")
    g = gap(answer_record, candidates, own)
    return {"eligible": g >= gap_min, "k": k, "gap": g,
            "failed": None if g >= gap_min else "rule_4_gap"}


def classify(token: int, target: set[int], donor: set[int], candidates: list[int]) -> str:
    """As GW-BREADCRUMB-1: target and donor tokens never overlap, by assignment."""
    if target & donor:
        raise ValueError("target and donor countries share a token")
    if token in target:
        return "target"
    if token in donor:
        return "donor"
    return "other_country" if token in set(candidates) else "none"


def per_target(arms: dict, candidates: list[int], tokens: dict) -> dict:
    """Every registered per-target quantity for one W-arm X.

    `arms`: records keyed "N", "T", "T2", "K" and, at W-in, "K2".
    `tokens`: accepted-token sets keyed "A", "B", "B2".
    """
    A, B, B2 = tokens["A"], tokens["B"], tokens["B2"]
    if A & B or A & B2 or B & B2:
        raise ValueError("A, B and B2 must be token-disjoint")
    t = {k: best(r, candidates, A) for k, r in arms.items()}
    b = {k: best(r, candidates, B) for k, r in arms.items()}
    b2 = {k: best(r, candidates, B2) for k, r in arms.items()}
    M = {k: t[k] - b[k] for k in arms}
    if M["N"] <= 0:
        raise ValueError("the natural margin must be positive (eligibility guarantees it)")
    out = {
        "M_N": M["N"],
        "D": M["K"] - M["T"],
        "D_rel": (M["K"] - M["T"]) / M["N"],
        "Tgt": t["K"] - t["T"],
        "Don": b["T"] - b["K"],
        "Dir": 0.5 * (b["T"] - b["T2"]) + 0.5 * (b2["T2"] - b2["T"]),
        "Dmg": t["K"] - 0.5 * (t["T"] + t["T2"]),
        "Dmg_rel": (t["K"] - 0.5 * (t["T"] + t["T2"])) / M["N"],
        "retained_K": M["K"] / M["N"],
        "target_loss_K": t["N"] - t["K"],
        # Behavioural outcome of each arm, against that arm's own foreign
        # donor: T and the controls against B, T2 against B2. "K_vs_B2" is
        # the same-country control against B2, the floor for R2.
        "outcome": {k: classify(r["next"], A, B2 if k == "T2" else B, candidates)
                    for k, r in arms.items()},
        "K_vs_B2": classify(arms["K"]["next"], A, B2, candidates),
    }
    if "K2" in arms:
        out["Neg"] = (M["K"] - M["K2"]) / M["N"]
        out["Neg_abs"] = M["K"] - M["K2"]
    return out


def redirection(rows: list[dict]) -> dict:
    """Behavioural redirection, reported beside every directed reading and
    never decided on: how often the greedy answer itself becomes the donor's
    country. R(T) − R(K) for B; R2(T2) − R2(K) for B2."""
    n = len(rows)
    share = lambda f: sum(f(r) for r in rows) / n
    r_t = share(lambda r: r["outcome"]["T"] == "donor")
    r_k = share(lambda r: r["outcome"]["K"] == "donor")
    r2_t2 = share(lambda r: r["outcome"]["T2"] == "donor")
    r2_k = share(lambda r: r["K_vs_B2"] == "donor")
    return {"R_T": r_t, "R_K": r_k, "R_T_minus_R_K": r_t - r_k,
            "R2_T2": r2_t2, "R2_K": r2_k, "R2_T2_minus_R2_K": r2_t2 - r2_k}


def memberships(target_country: str, b_country: str, b2_country: str | None, kind: str):
    """The countries a row touches, for the registered country-membership
    variance: {A, B} for weakening, {A, B, B2} for direction."""
    if kind == "weakening":
        return sorted({target_country, b_country})
    if kind == "direction":
        if b2_country is None:
            raise ValueError("a direction row needs its B2 country")
        return sorted({target_country, b_country, b2_country})
    raise ValueError(kind)


def variance_shares(rows: list[dict], value_key: str, donor_keys: tuple[str, ...]) -> dict:
    """Descriptive only, never a gate (owner's decision): method-of-moments
    pair correlations of a per-target statistic by relation between two
    rows, from development rows.

    - "target": the two rows share their target country;
    - "donor": they share a country in a donor role (any of `donor_keys`)
      and not their target country;
    - "cross_role": one row's target country is a donor country of the
      other, and they share no target country.

    Each estimate is the mean of c_i·c_j over such pairs divided by the
    mean of c_i², c the centred values. It may be negative and is reported
    as it comes. With no such pair it is None and marked non-identifiable.
    Under the calibration's model, for weakening (one donor role) the
    "target" and "donor" correlations estimate the target-role and
    donor-role variance shares, and "cross_role" estimates half the
    cross-role share."""
    import itertools

    values = [r[value_key] for r in rows]
    mean = sum(values) / len(values)
    c = [v - mean for v in values]
    total = sum(x * x for x in c) / len(c)
    sums = {"target": [0.0, 0], "donor": [0.0, 0], "cross_role": [0.0, 0]}
    for i, j in itertools.combinations(range(len(rows)), 2):
        a, b = rows[i], rows[j]
        da = {a[k] for k in donor_keys}
        db = {b[k] for k in donor_keys}
        if a["target_country"] == b["target_country"]:
            rel = "target"
        elif da & db:
            rel = "donor"
        elif a["target_country"] in db or b["target_country"] in da:
            rel = "cross_role"
        else:
            continue
        sums[rel][0] += c[i] * c[j]
        sums[rel][1] += 1
    out = {}
    for rel, (s, n) in sums.items():
        if n == 0 or total <= 0:
            out[rel] = {"estimate": None, "pairs": n, "identifiable": False}
        else:
            out[rel] = {"estimate": s / n / total, "pairs": n, "identifiable": True}
    return out


def roles(rows: list[dict], kind: str) -> list[list[str]]:
    """Per-role country labels for the registered bound (r7):
    [A, B] for weakening, [A, B, B2] for direction. For the negative control
    `Neg` (C against C2, both A's country): [A, B], the same as weakening."""
    a = [r["target_country"] for r in rows]
    b = [r["b_country"] for r in rows]
    if kind in ("weakening", "negative_control"):
        return [a, b]
    if kind == "direction":
        if any(r.get("b2_country") is None for r in rows):
            raise ValueError("a direction row needs its B2 country")
        return [a, b, [r["b2_country"] for r in rows]]
    raise ValueError(kind)


def median(values: list[float]) -> float:
    """The protocol's median: the mean of the middle two for an even count."""
    return float(statistics.median(values))


def gate(rows: list[dict], k_floor: float = 0.70, retained_floor: float = 0.75) -> bool:
    """G-X: target share under X-K ≥ k_floor and median retained margin
    M(X-K)/M(N) ≥ retained_floor."""
    share = sum(r["outcome"]["K"] == "target" for r in rows) / len(rows)
    return share >= k_floor and median([r["retained_K"] for r in rows]) >= retained_floor
