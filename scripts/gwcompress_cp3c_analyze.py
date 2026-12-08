"""GW-COMPRESS-1 CP3c: analysis of the exhaustive contiguous-span screen at L4 (exploratory, development only).

Per-arm metrics are the unchanged Test 3 Stage 2 `per_arm`. Arm names are
`{kind}-W{i}{j}-L4`; `tag` is the span. Spans are identified by **phrasing
and token string** (window-relative position), never pooled by length.

**Bootstrap.** One numpy generator (seed 20261118), 10,000 cluster resamples
over target countries, consumed in this fixed order:
1. groups: kind (C2, S) -> phrasing (P2, P3) -> span (start, then end);
   within a group the outcome shares in `s2.OUTCOMES` order, then m_switch,
   gain_rY, gain_rpY, kl_ref, b3_mean, b3_wmean, then the B3 max;
2. within-phrasing contrasts: kind -> phrasing -> (every span - FULL, in
   span order; then every one-token extension, longer - shorter, in
   `extension_pairs` order); within a contrast the paired switch difference,
   then the paired margin difference;
3. token-matched contrasts: kind -> (P2 span - P3 span with the same token
   string, in P2 span order), paired by country.

**Screen reading** (descriptive, per kind, phrasing and span): "switches" when
that phrasing's r'(Y) share has a lower 95% bound >= 0.80. A span is
"minimal" when it switches and none of its proper contiguous sub-spans does.
Nothing here is a compression gate; B3 is descriptive only.
"""
from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gwcompress_cp3c_spans as sp  # noqa: E402
import gwtemplate_test3_stage2_analyze as s2  # noqa: E402

KINDS = ("C2", "S")
PHRASINGS = ("P2", "P3")
LAYER = 4
METRICS = ("m_switch", "gain_rY", "gain_rpY", "kl_ref", "b3_mean", "b3_wmean")
ORDER_NOTE = ("groups kind>phrasing>span (shares, METRICS, b3_max); then within-phrasing contrasts "
              "kind>phrasing>(span-FULL, extensions) (switch, margin); then token-matched P2-P3 kind>pair (switch, margin)")


def _sel(arms, kind, ph, tag):
    return [a for a in arms if a["kind"] == kind and a["phrasing"] == ph and a["tag"] == tag and a["layer"] == LAYER]


def _contains(outer: str, inner: str) -> bool:
    (i, j), (k, m) = sp.bounds(outer), sp.bounds(inner)
    return i <= k and m <= j and (i, j) != (k, m)


def summarise(arms, rng, top1) -> dict:
    groups = {}
    for kind in KINDS:
        for ph in PHRASINGS:
            for tag in sp.span_tags(ph):
                G = _sel(arms, kind, ph, tag)
                g = {"n": len(G), "tokens": sp.label(ph, tag), "cp3b_set": sp.CP3B_SET[ph].get(tag),
                     "shares": {o: s2.boot_mean(s2._clusters(G, lambda a, o=o: float(a["outcome"] == o)), rng)
                                for o in s2.OUTCOMES}}
                for f in METRICS:
                    g[f] = s2.boot_mean(s2._clusters(G, lambda a, f=f: a[f]), rng)
                g["b3_max"] = s2.boot_b3_max(G, rng)
                g["top1_tokens"] = Counter(top1.get(f"capital|{ph}|{a['target']}|{kind}-{tag}-L{LAYER}") for a in G).most_common(6)
                groups[f"{kind}|{ph}|{tag}"] = g
    return groups


def paired(A: list[dict], B: list[dict], key) -> list[dict]:
    a, b = {key(x): x for x in A}, {key(x): x for x in B}
    return [{"target": k if isinstance(k, str) else k[0],
             "d_switch": float(a[k]["outcome"] == "r'(Y)") - float(b[k]["outcome"] == "r'(Y)"),
             "d_margin": a[k]["m_switch"] - b[k]["m_switch"]} for k in sorted(a.keys() & b.keys())]


def _boot(D, rng):
    return {"cells": len(D), "d_switch": s2.boot_mean(s2._clusters(D, lambda d: d["d_switch"]), rng),
            "d_margin": s2.boot_mean(s2._clusters(D, lambda d: d["d_margin"]), rng)}


def contrasts(arms, rng) -> dict:
    out = {}
    tgt = lambda a: a["target"]  # noqa: E731
    for kind in KINDS:
        for ph in PHRASINGS:
            full = sp.full_tag(ph)
            for tag in sp.span_tags(ph):
                if tag != full:
                    out[f"{kind}|{ph}|{tag}-FULL"] = _boot(paired(_sel(arms, kind, ph, tag), _sel(arms, kind, ph, full), tgt), rng) | {
                        "label": f"{sp.label(ph, tag)!r} - {sp.label(ph, full)!r}"}
            for longer, shorter, side in sp.extension_pairs(ph):
                out[f"{kind}|{ph}|{longer}-{shorter}"] = _boot(paired(_sel(arms, kind, ph, longer), _sel(arms, kind, ph, shorter), tgt), rng) | {
                    "label": f"{sp.label(ph, longer)!r} - {sp.label(ph, shorter)!r}", "added": side,
                    "added_token": sp.TOKENS[ph][sp.bounds(longer)[0] if side == "left" else sp.bounds(longer)[1]]}
    for kind in KINDS:
        for t2, t3, s in sp.token_matched():
            out[f"{kind}|P2:{t2}-P3:{t3}"] = _boot(paired(_sel(arms, kind, "P2", t2), _sel(arms, kind, "P3", t3), tgt), rng) | {
                "label": f"{s!r}: P2 - P3", "p2_is_full": t2 == sp.full_tag("P2")}
    return out


def screen(groups) -> dict:
    out = {}
    for kind in KINDS:
        for ph in PHRASINGS:
            ok = {}
            for tag in sp.span_tags(ph):
                g = groups[f"{kind}|{ph}|{tag}"]
                sw = g["shares"]["r'(Y)"]
                ok[tag] = sw["ci95"] is not None and sw["ci95"][0] >= s2.GATE_A_LOWER
                out[f"{kind}|{ph}|{tag}"] = {
                    "tokens": g["tokens"], "cp3b_set": g["cp3b_set"], "share": sw["mean"], "ci95": sw["ci95"],
                    "m_switch": g["m_switch"]["mean"], "kl_ref": g["kl_ref"]["mean"],
                    "other_country_top1": g["shares"]["other_country_r'"]["mean"],
                    "b3_mean_descriptive": g["b3_mean"]["mean"], "b3_max_descriptive": g["b3_max"]["max"],
                    "top1_tokens": g["top1_tokens"],
                    "reading": "switches (screen)" if ok[tag] else "does not meet the switching screen"}
            for tag in sp.span_tags(ph):
                out[f"{kind}|{ph}|{tag}"]["minimal"] = ok[tag] and not any(ok[u] for u in sp.span_tags(ph) if _contains(tag, u))
    return out


def report(arms: list[dict], top1: dict) -> dict:
    rng = np.random.default_rng(s2.SEED)
    groups = summarise(arms, rng, top1)
    con = contrasts(arms, rng)
    return {"schema": "larql.gwcompress.cp3c-report.v1",
            "status": "exploratory exhaustive contiguous-span screen at L4 on development-validation countries; "
                      "not confirmation; B3 descriptive only; spans differ in injected vectors as well as positions",
            "screen": screen(groups), "contrasts": con, "groups": groups, "per_arm": arms,
            "unique_interventions": len(arms), "labels": {ph: {t: sp.label(ph, t) for t in sp.span_tags(ph)} for ph in PHRASINGS},
            "constants": {"bootstrap": s2.BOOT, "seed": s2.SEED, "screen_lower": s2.GATE_A_LOWER, "layer": LAYER,
                          "order": ORDER_NOTE}}
