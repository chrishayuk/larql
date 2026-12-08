"""GW-TEMPLATE-FACTORIAL test 1: post-hoc continuous comparisons.

POST HOC. Written after test 1 was executed and reported, at the owner's
request (2026-11-16), to look beneath the redirect ceiling. No inference: it
reads only the admitted test 1 report (`per_arm`).

For each relation and each cross cell i->j (i != j), every `x` arm is paired
with the same-template `x` arm j->j for the same target Y and donor index.
Both arms of a pair share the target, the donor, the target phrasing, the
natural reference run and the intended readout, so a difference isolates
where the donor state came from:

- donor_gain   (nats, higher = donor answer more probable);
- target_loss  (nats, higher = target answer suppressed more);
- kl_to_intended (KL of the donor's natural readout in Pj to the arm).

Reported per measure: n, the mean and median difference, and a 95% cluster
bootstrap of the mean over target countries (10,000 resamples, seed
20261116, as the bound analysis). The same-template diagonal values are
reported beside them for scale. Same-entity arms: KL to the target's own
natural readout per i->j.

P1 cells carry the d2 caveat (ordering and absolute position).
"""
from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path

PH = ("P1", "P2", "P3")
MEASURES = ("donor_gain", "target_loss", "kl_to_intended")
BOOT = 10_000
SEED = 20261116


def boot_mean(units: dict, rng: random.Random, boot: int) -> list[float]:
    keys = sorted(units)
    vals = []
    for _ in range(boot):
        flat = [v for _ in keys for v in units[keys[rng.randrange(len(keys))]]]
        vals.append(sum(flat) / len(flat))
    vals.sort()
    return [vals[int(0.025 * boot)], vals[int(0.975 * boot) - 1]]


def summary(units: dict, rng, boot) -> dict:
    flat = [v for u in units.values() for v in u]
    return {"n": len(flat), "mean": statistics.fmean(flat), "median": statistics.median(flat),
            "ci95_mean": boot_mean(units, rng, boot)}


def analyse(per_arm: list[dict], boot: int = BOOT) -> dict:
    rng = random.Random(SEED)
    out = {}
    for rel in sorted({a["relation"] for a in per_arm}):
        x = {(a["target"], a["donor_index"], a["from"], a["to"]): a
             for a in per_arm if a["relation"] == rel and a["kind"] == "x"}
        rep = {"diagonal": {}, "cross_minus_diagonal": {}, "same_entity_kl": {}}
        for j in PH:
            rep["diagonal"][f"{j}->{j}"] = {
                m: {"mean": statistics.fmean(v), "median": statistics.median(v)}
                for m in MEASURES
                for v in [[a[m] for k, a in x.items() if k[2] == j and k[3] == j]]}
        for i in PH:
            for j in PH:
                if i == j:
                    continue
                cell = {}
                for m in MEASURES:
                    us = {}
                    for (y, d, fi, tj), a in x.items():
                        if (fi, tj) == (i, j) and (y, d, j, j) in x:
                            us.setdefault(y, []).append(a[m] - x[(y, d, j, j)][m])
                    cell[m] = summary(us, rng, boot)
                rep["cross_minus_diagonal"][f"{i}->{j} minus {j}->{j}"] = cell
                se = {}
                for a in per_arm:
                    if a["relation"] == rel and a["kind"] == "self" and (a["from"], a["to"]) == (i, j):
                        se.setdefault(a["target"], []).append(a["kl_to_intended"])
                rep["same_entity_kl"][f"{i}->{j}"] = summary(se, rng, boot)
        rep["caveat"] = "P1 cells are confounded by relation-before-subject ordering and absolute position (d2)."
        out[rel] = rep
    return out


def main(argv):
    if len(argv) != 2:
        print("usage: gwtemplate_test1_continuous.py REPORT_JSON OUT_JSON", file=sys.stderr)
        return 2
    import hashlib
    src = Path(argv[0])
    rep = json.loads(src.read_text())
    res = {"schema": "larql.gwtemplate.test1-continuous.v1",
           "status": "POST HOC exploratory analysis of the admitted test 1 report; no inference",
           "report_sha256": "sha256:" + hashlib.sha256(src.read_bytes()).hexdigest(),
           "script_sha256": "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "bootstrap": BOOT, "seed": SEED, "results": analyse(rep["per_arm"])}
    Path(argv[1]).write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
