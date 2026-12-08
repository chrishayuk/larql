"""GW-COMPRESS-1 CP3b: position sets, defined relative to the tokenised relation window.

Owner GO 2026-11-20. Gemma 3 4B windows (token ids):

    P2  "For Y, the capital is"       window = [",", " the", " capital"]           ids 236764 506 5279
    P3  "In Y, the capital city is"   window = [",", " the", " capital", " city"]   ids 236764 506 5279 3207

| Set   | P2               | P3                   |
|-------|------------------|----------------------|
| REL   | capital          | capital              |
| LAST  | = REL (alias)    | city                 |
| LAST2 | the capital      | capital city         |
| FULL  | , the capital    | , the capital city   |
| CTRL  | ,                | ,                    |

Positions are found by token identity inside the window, never by absolute
index (the window starts at 3, 4 or 5 depending on the country's tokens).
P2 LAST is the same intervention as P2 REL: it is executed once (as REL)
and reported under both labels, never counted twice.
"""
from __future__ import annotations

COMMA, THE, CAPITAL, CITY = 236764, 506, 5279, 3207
WINDOW_IDS = {"P2": [COMMA, THE, CAPITAL], "P3": [COMMA, THE, CAPITAL, CITY]}
SETS = ("REL", "LAST", "LAST2", "FULL", "CTRL")
ALIASES = {"P2": {"LAST": "REL"}, "P3": {}}


def executed_sets(phrasing: str) -> list[str]:
    """Sets that are executed as distinct arms (aliases excluded)."""
    return [s for s in SETS if s not in ALIASES[phrasing]]


def spans(run: dict, phrasing: str) -> dict[str, list[int]]:
    """Absolute token positions for every set (aliases included), from the run's tokens."""
    w, toks = run["window"], run["tokens"]
    ids = [toks[p] for p in w]
    if ids != WINDOW_IDS[phrasing] or run.get("window_ids", ids) != ids:
        raise ValueError(f"{phrasing} window tokens {ids} differ from {WINDOW_IDS[phrasing]}")
    rel = w[ids.index(CAPITAL)]
    out = {"REL": [rel], "LAST": [w[-1]], "LAST2": w[-2:], "FULL": list(w), "CTRL": [w[ids.index(COMMA)]]}
    for a, b in ALIASES[phrasing].items():
        if out[a] != out[b]:
            raise ValueError(f"{phrasing}: {a} is declared an alias of {b} but the spans differ")
    return out
