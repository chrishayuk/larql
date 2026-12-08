"""GW-COMPRESS-1 CP3a: analysis of the single-layer screen (exploratory, development only).

Per-arm metrics are the unchanged Test 3 Stage 2 `per_arm`: outcome order,
switch margin, gains, KL to the separable reference (the model's natural
readout on the same country's currency question), B3 excess. Arm names are
`{kind}-carrier-L{l}`, so the per-arm `layer` field is the **carrier layer l**
of the single-layer clamp, not a start layer.

Grouping: kind in (C2, C1, S) → carrier layer in LAYERS → phrasing in
(P2+P3, P2, P3). One numpy generator (seed 20261118), 10,000 cluster
resamples over targets, consumed in that fixed order: outcome shares in
`s2.OUTCOMES` order, then m_switch, gain_rY, gain_rpY, kl_ref, b3_mean,
b3_wmean, above_band_changed_fraction, then the B3 max.

Screen reading (descriptive, not a compression gate): a (kind, layer) is
"switches at this single layer" when the pooled r'(Y) share's lower 95%
bound is >= 0.80 and each phrasing's share is >= 0.60 (the Stage 2 switching
thresholds). B3 is descriptive only: no maximum-class guard is frozen.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwtemplate_test3_stage2_analyze as s2  # noqa: E402

KINDS = ("C2", "C1", "S")
LAYERS = (0, 2, 4, 6, 8, 12, 16)
PHRASINGS = (s2.POOLED, "P2", "P3")
METRICS = ("m_switch", "gain_rY", "gain_rpY", "kl_ref", "b3_mean", "b3_wmean", "above_band_changed_fraction")


def attach_propagation(arms: list[dict], rows: list[dict], layers: int) -> None:
    """Add the fraction of above-band span carriers that differ from natural (descriptive)."""
    by = {}
    for r in rows:
        Y = r["run"].split("|")[2]
        for name, a in r["arms"].items():
            kind, _, L = name.split("-")
            if kind == "ID":
                continue
            n_above = (layers - 1 - a["band"][1]) * len(a["target_span"])
            by[(Y, r["run"].split("|")[1], kind, int(L[1:]))] = len(a["above_band_changed"]) / n_above if n_above else None
    for a in arms:
        a["above_band_changed_fraction"] = by[(a["target"], a["phrasing"], a["kind"], a["layer"])]


def summarise(arms: list[dict]) -> dict:
    rng = np.random.default_rng(s2.SEED)
    groups = {}
    for kind in KINDS:
        for L in LAYERS:
            for ph in PHRASINGS:
                G = [a for a in arms if a["kind"] == kind and a["layer"] == L and (ph == s2.POOLED or a["phrasing"] == ph)]
                if not G:
                    continue
                g = {"n": len(G), "shares": {o: s2.boot_mean(s2._clusters(G, lambda a, o=o: float(a["outcome"] == o)), rng)
                                             for o in s2.OUTCOMES}}
                for f in METRICS:
                    g[f] = s2.boot_mean(s2._clusters(G, lambda a, f=f: a[f]), rng)
                g["b3_max"] = s2.boot_b3_max(G, rng)
                groups[f"{kind}|L{L}|{ph}"] = g
    return groups


def screen(groups: dict) -> dict:
    out = {}
    for kind in KINDS:
        for L in LAYERS:
            g = groups.get(f"{kind}|L{L}|{s2.POOLED}")
            if g is None:
                continue
            sw = g["shares"]["r'(Y)"]
            p2 = groups[f"{kind}|L{L}|P2"]["shares"]["r'(Y)"]["mean"]
            p3 = groups[f"{kind}|L{L}|P3"]["shares"]["r'(Y)"]["mean"]
            ok = sw["ci95"] is not None and sw["ci95"][0] >= s2.GATE_A_LOWER and p2 >= s2.GATE_A_PHRASING and p3 >= s2.GATE_A_PHRASING
            out[f"{kind}|L{L}"] = {"pooled_share": sw["mean"], "pooled_ci95": sw["ci95"], "P2": p2, "P3": p3,
                                   "m_switch": g["m_switch"]["mean"], "kl_ref": g["kl_ref"]["mean"],
                                   "b3_mean_descriptive": g["b3_mean"]["mean"], "b3_max_descriptive": g["b3_max"]["max"],
                                   "other_country_top1": g["shares"]["other_country_r'"]["mean"],
                                   "reading": "switches at this single layer (screen)" if ok else "does not meet the switching screen"}
    return out


def full_clamp_reference(s2_report: dict) -> dict:
    """Stage 2 L1 validation groups for C1, C2, S (capital→currency), copied, not recomputed."""
    ref = {}
    for kind in KINDS:
        for ph in PHRASINGS:
            g = s2_report["groups"][f"{kind}|capital|{ph}|L1|validation"]
            ref[f"{kind}|full-L1|{ph}"] = {"share": g["shares"]["r'(Y)"]["mean"], "ci95": g["shares"]["r'(Y)"]["ci95"],
                                           "m_switch": g["m_switch"]["mean"], "kl_ref": g["kl_ref"]["mean"],
                                           "b3_mean": g["b3_mean"]["mean"], "b3_max": g["b3_max"]["max"]}
    return ref
