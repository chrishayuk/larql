"""GW-COMPRESS-1 CP3c: independent plan admission for exhaustive contiguous spans.

It shares no code with the CP3c span builder. Spans are re-derived from the
**decoded window strings**: arm `{kind}-W{i}{j}-L{l}` must cover exactly the
window positions i..j, whose decoded tokens must join to the declared span
string. Record admission reuses `gwcompress_subspan_admit.admit_subspan_records`
unchanged (non-target window carriers natural at and below the layer; before
the span at every layer).

Plan checks:
- the decoded window equals the expected token strings;
- every arm's span equals window[i..j] and its decoded string equals the
  inventory label for that tag;
- each arm carries one vector per span position, at its own layer, and nothing else;
- no two arms in a target share (band, span, vectors);
- the arm-name inventory per target is exactly the declared one, and every
  contiguous span of the decoded window is present for every kind.
"""
from __future__ import annotations

DECODED = {"P2": [",", " the", " capital"], "P3": [",", " the", " capital", " city"]}


def _parse(name: str):
    kind, tag, layer = name.split("-")
    if len(tag) != 3 or tag[0] != "W" or not tag[1:].isdigit():
        raise ValueError(f"not a span tag: {tag}")
    return kind, int(tag[1]), int(tag[2]), int(layer[1:])


def admit_span_plan(plan: dict, decode, inventory: dict[str, list[str]], labels: dict[str, dict[str, str]],
                    kinds: tuple[str, ...]) -> list[str]:
    """inventory: phrasing -> exact arm names; labels: phrasing -> tag -> decoded span string."""
    fails = []
    for t in plan["targets"]:
        run = plan["runs"][t["run"]]
        ph = t["run"].split("|")[1]
        w = run["window"]
        got = [decode([run["tokens"][p]]) for p in w]
        if got != DECODED[ph]:
            fails.append(f"{t['id']}: decoded window {got} != {DECODED[ph]}")
            continue
        names = [a["name"] for a in t["arms"]]
        if sorted(names) != sorted(inventory[ph]):
            fails.append(f"{t['id']}: arm inventory differs ({len(names)} vs {len(inventory[ph])})")
        n = len(w)
        want = {(k, i, j) for k in kinds for i in range(n) for j in range(i, n)}
        have = set()
        seen = {}
        for a in t["arms"]:
            try:
                kind, i, j, L = _parse(a["name"])
            except ValueError as e:
                fails.append(f"{t['id']} {a['name']}: {e}")
                continue
            if not (0 <= i <= j < n):
                fails.append(f"{t['id']} {a['name']}: span indices outside the window")
                continue
            have.add((kind, i, j))
            exp = w[i:j + 1]
            if a["target_span"] != exp:
                fails.append(f"{t['id']} {a['name']}: span {a['target_span']} is not window[{i}..{j}] {exp}")
            s = "".join(decode([run["tokens"][p]]) for p in a["target_span"])
            if s != "".join(DECODED[ph][i:j + 1]) or labels[ph].get(a["name"].split("-")[1]) != s:
                fails.append(f"{t['id']} {a['name']}: decoded span {s!r} does not match its label")
            if (a["from_layer"], a["to_layer"]) != (L + 1, L):
                fails.append(f"{t['id']} {a['name']}: band {a['from_layer']}->{a['to_layer']} is not single layer {L}")
            if sorted(a["vectors"]) != sorted(f"{L}|{p}" for p in exp):
                fails.append(f"{t['id']} {a['name']}: vectors do not cover exactly the span at L{L}")
            key = (a["from_layer"], a["to_layer"], tuple(a["target_span"]), tuple(sorted(a["vectors"].items())))
            if key in seen:
                fails.append(f"{t['id']} {a['name']}: duplicate of {seen[key]}")
            seen[key] = a["name"]
        cand = {x for x in have if x[0] in kinds}
        if cand != want:
            fails.append(f"{t['id']}: spans missing {sorted(want - cand)[:4]}")
    return fails
