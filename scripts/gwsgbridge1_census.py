"""GW-SG-BRIDGE-1 natural-only census report: coverage under the frozen rules.

Reads the census (natural continuations only) and reports, per gate contrast,
how many scoring-set rows are eligible. It reads no intervened outcome.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gwsgbridge1_analysis as analysis
import gwsgbridge1_population as population
from gwsgbridge1_preregister import check_manifest


def load_natural(census_dir: str | Path) -> dict[str, list[int]]:
    census_dir = Path(census_dir)
    check_manifest(census_dir, "census", "natural.jsonl")
    natural = {}
    with open(census_dir / "natural.jsonl", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            natural[record["edge_id"]] = record["N"]["continuation"]
    return natural


def report(records: list[dict], natural: dict[str, list[int]]) -> dict:
    executed = [r for r in records if r["edge_id"] in natural]
    eligible = analysis.eligibility(executed, natural)
    out = {"natural_accuracy": {}, "contrasts": {}}
    for split in analysis.HELD_OUT:
        for relation in sorted({r["relation"] for r in executed}):
            rows = [r for r in executed if (r["split"], r["relation"]) == (split, relation)]
            hits = sum(analysis.matches(natural[r["edge_id"]], r["candidates"]["own"]) for r in rows)
            out["natural_accuracy"][f"{split}/{relation}"] = {"rows": len(rows), "correct": hits}
        for name, scoring_set, left, right, _ in analysis.CONTRASTS:
            kept = [r for r in executed
                    if r["split"] == split and r["sets"][scoring_set]
                    and eligible[r["edge_id"]][left[0]] and eligible[r["edge_id"]][right[0]]]
            out["contrasts"][f"{split}/{name}"] = analysis.coverage(
                executed, split, scoring_set,
                [r["subject"] for r in kept], [r["relation"] for r in kept])
    return out


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: VARIANT INPUT CENSUS_DIR", file=sys.stderr)
        return 2
    records = population.build(population.load_rows(argv[1]), variant=argv[0])
    argv = argv[1:]
    print(json.dumps(report(records, load_natural(argv[1])), indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
