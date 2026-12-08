"""GW-COMPRESS-1 CP3b: analysis of the position-subset single-layer screen (exploratory, development only).

Per-arm metrics are the unchanged Test 3 Stage 2 `per_arm` (outcome order,
switch margin, gains, KL to the separable reference = the model's natural
readout on the same country's currency question, B3 excess). Arm names are
`{kind}-{SET}-L{l}`: `tag` is the position set and `layer` the carrier layer.

**Aliases.** P2 LAST is P2 REL (the same single position). It is executed
once. The LAST groups use the P2 REL records relabelled (`alias_of: REL`);
no group ever contains the same record twice, and REL-vs-LAST is not
reported for P2.

**Bootstrap.** One numpy generator (seed 20261118), 10,000 cluster resamples
over target countries, consumed in this fixed order:
1. groups: kind (C2, S) -> set (REL, LAST, LAST2, FULL, CTRL) -> layer (3..7)
   -> phrasing (P2+P3, P2, P3); within a group the outcome shares in
   `s2.OUTCOMES` order, then m_switch, gain_rY, gain_rpY, kl_ref, b3_mean,
   b3_wmean, then the B3 max;
2. contrasts: kind -> layer -> pair (CONTRASTS order) -> phrasing; within a
   contrast the paired switch difference, then the paired margin difference.

**Screen reading** (descriptive, not a compression gate): a (kind, set,
layer) "switches" when the pooled r'(Y) share's lower 95% bound is >= 0.80
and each phrasing's share is >= 0.60 (Stage 2 switching thresholds).

**REL vs CTRL is not a pure position effect**: the injected vectors differ
too (each set injects the constructed vector of its own slot).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwcompress_cp3b_positions as pos  # noqa: E402
import gwtemplate_test3_stage2_analyze as s2  # noqa: E402

KINDS = ("C2", "S")
SETS = pos.SETS
LAYERS = (3, 4, 5, 6, 7)
PHRASINGS = (s2.POOLED, "P2", "P3")
METRICS = ("m_switch", "gain_rY", "gain_rpY", "kl_ref", "b3_mean", "b3_wmean")
CONTRASTS = (("REL", "CTRL"), ("REL", "LAST2"), ("REL", "FULL"), ("LAST", "FULL"), ("LAST2", "FULL"), ("CTRL", "FULL"))
ORDER_NOTE = "groups kind>set>layer>phrasing (shares, METRICS, b3_max); then contrasts kind>layer>pair>phrasing (switch, margin)"


def with_aliases(arms: list[dict]) -> list[dict]:
    """Add relabelled copies for aliased sets (P2 LAST <- P2 REL)."""
    out = list(arms)
    for a in arms:
        for alias, src in pos.ALIASES[a["phrasing"]].items():
            if a["tag"] == src:
                out.append(dict(a, tag=alias, alias_of=src))
    return out


def _sel(arms, kind, tag, L, ph):
    return [a for a in arms if a["kind"] == kind and a["tag"] == tag and a["layer"] == L and (ph == s2.POOLED or a["phrasing"] == ph)]


def summarise(arms: list[dict], rng) -> dict:
    groups = {}
    for kind in KINDS:
        for tag in SETS:
            for L in LAYERS:
                for ph in PHRASINGS:
                    G = _sel(arms, kind, tag, L, ph)
                    if not G:
                        continue
                    g = {"n": len(G), "alias_records": sum(1 for a in G if a.get("alias_of")),
                         "shares": {o: s2.boot_mean(s2._clusters(G, lambda a, o=o: float(a["outcome"] == o)), rng)
                                    for o in s2.OUTCOMES}}
                    for f in METRICS:
                        g[f] = s2.boot_mean(s2._clusters(G, lambda a, f=f: a[f]), rng)
                    g["b3_max"] = s2.boot_b3_max(G, rng)
                    groups[f"{kind}|{tag}|L{L}|{ph}"] = g
    return groups


def paired(arms: list[dict], kind: str, L: int, A: str, B: str, ph: str) -> list[dict]:
    """Cell-matched (target, phrasing) differences A - B."""
    a = {(x["target"], x["phrasing"]): x for x in _sel(arms, kind, A, L, ph)}
    b = {(x["target"], x["phrasing"]): x for x in _sel(arms, kind, B, L, ph)}
    out = []
    for k in sorted(a.keys() & b.keys()):
        if a[k].get("alias_of") == B or b[k].get("alias_of") == A:
            continue  # the same record on both sides (P2 REL vs P2 LAST)
        out.append({"target": k[0], "phrasing": k[1],
                    "d_switch": float(a[k]["outcome"] == "r'(Y)") - float(b[k]["outcome"] == "r'(Y)"),
                    "d_margin": a[k]["m_switch"] - b[k]["m_switch"]})
    return out


def contrasts(arms: list[dict], rng) -> dict:
    out = {}
    for kind in KINDS:
        for L in LAYERS:
            for A, B in CONTRASTS:
                for ph in PHRASINGS:
                    D = paired(arms, kind, L, A, B, ph)
                    if not D:
                        continue
                    out[f"{kind}|L{L}|{A}-{B}|{ph}"] = {
                        "cells": len(D),
                        "d_switch": s2.boot_mean(s2._clusters(D, lambda d: d["d_switch"]), rng),
                        "d_margin": s2.boot_mean(s2._clusters(D, lambda d: d["d_margin"]), rng)}
    return out


def screen(groups: dict) -> dict:
    out = {}
    for kind in KINDS:
        for tag in SETS:
            for L in LAYERS:
                g = groups.get(f"{kind}|{tag}|L{L}|{s2.POOLED}")
                if g is None:
                    continue
                sw = g["shares"]["r'(Y)"]
                p2 = groups[f"{kind}|{tag}|L{L}|P2"]["shares"]["r'(Y)"]["mean"]
                p3 = groups[f"{kind}|{tag}|L{L}|P3"]["shares"]["r'(Y)"]["mean"]
                ok = sw["ci95"] is not None and sw["ci95"][0] >= s2.GATE_A_LOWER and p2 >= s2.GATE_A_PHRASING and p3 >= s2.GATE_A_PHRASING
                out[f"{kind}|{tag}|L{L}"] = {
                    "pooled_share": sw["mean"], "pooled_ci95": sw["ci95"], "P2": p2, "P3": p3,
                    "m_switch": g["m_switch"]["mean"], "m_switch_P2": groups[f"{kind}|{tag}|L{L}|P2"]["m_switch"]["mean"],
                    "m_switch_P3": groups[f"{kind}|{tag}|L{L}|P3"]["m_switch"]["mean"], "kl_ref": g["kl_ref"]["mean"],
                    "b3_mean_descriptive": g["b3_mean"]["mean"], "b3_max_descriptive": g["b3_max"]["max"],
                    "other_country_top1": g["shares"]["other_country_r'"]["mean"],
                    "P2_alias_of_REL": tag == "LAST",
                    "reading": "switches (screen)" if ok else "does not meet the switching screen"}
    return out


def report(arms: list[dict]) -> dict:
    rng = np.random.default_rng(s2.SEED)
    full = with_aliases(arms)
    groups = summarise(full, rng)
    con = contrasts(full, rng)
    return {"schema": "larql.gwcompress.cp3b-report.v1",
            "status": "exploratory position-subset screen on development-validation countries; not confirmation; "
                      "B3 descriptive only (no maximum-class guard frozen); REL vs CTRL also differs in injected vector",
            "screen": screen(groups), "contrasts": con, "groups": groups, "per_arm": arms,
            "unique_interventions": len(arms), "aliases": pos.ALIASES,
            "constants": {"bootstrap": s2.BOOT, "seed": s2.SEED, "screen_lower": s2.GATE_A_LOWER,
                          "screen_phrasing": s2.GATE_A_PHRASING, "layers": list(LAYERS), "order": ORDER_NOTE}}
