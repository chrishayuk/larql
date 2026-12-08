"""GW-COMPRESS-1 CP3c: every contiguous span of the relation window, at one layer.

Owner GO 2026-11-21. A span is named by its window-relative indices
`W{i}{j}` (inclusive). Its tokens identify it, not its length:

    P2 window  [",", " the", " capital"]            6 spans
    P3 window  [",", " the", " capital", " city"]   10 spans

Spans that CP3b already executed at L4 (the replication set):

    P2  W00=CTRL  W22=REL(=LAST)  W12=LAST2  W02=FULL
    P3  W00=CTRL  W22=REL  W33=LAST  W23=LAST2  W03=FULL

Positions come from token identity inside the run's window, never from
absolute indices; the window start depends on the country's tokens.
"""
from __future__ import annotations

import gwcompress_cp3b_positions as pos

TOKENS = {"P2": [",", " the", " capital"], "P3": [",", " the", " capital", " city"]}
CP3B_SET = {"P2": {"W00": "CTRL", "W22": "REL", "W12": "LAST2", "W02": "FULL"},
            "P3": {"W00": "CTRL", "W22": "REL", "W33": "LAST", "W23": "LAST2", "W03": "FULL"}}


def span_tags(phrasing: str) -> list[str]:
    """All contiguous spans, ordered by start then end."""
    n = len(pos.WINDOW_IDS[phrasing])
    return [f"W{i}{j}" for i in range(n) for j in range(i, n)]


def bounds(tag: str) -> tuple[int, int]:
    return int(tag[1]), int(tag[2])


def label(phrasing: str, tag: str) -> str:
    """The span's token string, e.g. ' the capital'."""
    i, j = bounds(tag)
    return "".join(TOKENS[phrasing][i:j + 1])


def full_tag(phrasing: str) -> str:
    return f"W0{len(pos.WINDOW_IDS[phrasing]) - 1}"


def spans(run: dict, phrasing: str) -> dict[str, list[int]]:
    """Absolute positions for every span, after verifying the window's token ids."""
    w, toks = run["window"], run["tokens"]
    if [toks[p] for p in w] != pos.WINDOW_IDS[phrasing]:
        raise ValueError(f"{phrasing}: window tokens differ from {pos.WINDOW_IDS[phrasing]}")
    out = {}
    for t in span_tags(phrasing):
        i, j = bounds(t)
        out[t] = list(w[i:j + 1])
    return out


def extension_pairs(phrasing: str) -> list[tuple[str, str, str]]:
    """(longer, shorter, which side was added) for every one-token extension of a span."""
    n = len(pos.WINDOW_IDS[phrasing])
    out = []
    for t in span_tags(phrasing):
        i, j = bounds(t)
        if i > 0:
            out.append((f"W{i - 1}{j}", t, "left"))
        if j < n - 1:
            out.append((f"W{i}{j + 1}", t, "right"))
    return out


def token_matched() -> list[tuple[str, str, str]]:
    """(P2 tag, P3 tag, token string) for spans with the same tokens in both phrasings."""
    p3 = {label("P3", t): t for t in span_tags("P3")}
    return [(t, p3[label("P2", t)], label("P2", t)) for t in span_tags("P2") if label("P2", t) in p3]
