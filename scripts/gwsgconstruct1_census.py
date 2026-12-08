#!/usr/bin/env python3
"""GW-SG-CONSTRUCT-1 natural-only feasibility census: protocol and report.

`protocol` lists the unmodified prompts of the frozen confirmation cohort.
`report` scores their natural continuations and says whether the fixed cohort
meets the coverage floors. Nothing here selects subjects: the cohort, split,
donor map, scoring rule and floors are fixed before the census runs.

The qualification criterion, fixed in advance: the cohort qualifies when every
one of GW-SG-BRIDGE-1B's five contrasts, evaluated on the full-donor oracle
arms R, E and X, clears that experiment's three floors on validation and on
test. CONSTRUCT-1's own contrasts use rows eligible for those same arms.
See docs/gw-sg-construct-1-population.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import gwsgbridge1_analysis as analysis  # noqa: E402
from gwsgbridge1_population import LABELS, collide  # noqa: E402
from gwsgbridge1_preregister import file_sha  # noqa: E402

PROTOCOL_SCHEMA = "larql.gwsgconstruct1.census-protocol.v1"
MANIFEST_SCHEMA = "larql.gwsgconstruct1.census-manifest.v1"
RELATIONS = ("capital", "language")
FAMILIES = ("canonical", "question")
EXECUTED = ("validation", "test")
CONTINUATION_TOKENS = 8
OTHER = {"capital": "language", "language": "capital"}


def edge(country_id: str, relation: str, family: str) -> str:
    return f"{country_id}-{relation}-{family}"


def records(population: dict) -> list[dict]:
    """One record per executed row, in the shape GW-SG-BRIDGE-1B's analysis scores."""
    cells = {e["country_id"]: e["cells"] for e in population["eligible_subjects"]}
    split, donor_of = population["split"], population["entity_donor"]
    short = lambda c, r, f: tuple(cells[c][f"{r}-{f}"]["target_token_ids"])
    out = []
    for entry in population["eligible_subjects"]:
        subject = entry["country_id"]
        if split[subject] not in EXECUTED:
            continue
        donor = donor_of[subject]
        for relation in RELATIONS:
            for family in FAMILIES:
                other = OTHER[relation]
                candidates = {
                    "own": short(subject, relation, family),
                    "rel": short(subject, other, family),
                    "ent": short(donor, relation, family),
                    "cross": short(donor, other, family),
                }
                pairs = [(a, b) for i, a in enumerate(LABELS) for b in LABELS[i + 1:]]
                out.append({
                    "edge_id": edge(subject, relation, family),
                    "split": split[subject], "subject": subject, "relation": relation,
                    "family": family, "donor_subject": donor,
                    "token_ids": cells[subject][f"{relation}-{family}"]["token_ids"],
                    "donors": {"R": edge(subject, other, family),
                               "E": edge(donor, relation, family),
                               "X": edge(donor, other, family)},
                    "candidates": candidates,
                    "sets": {
                        "S-R": not collide(candidates["own"], candidates["rel"]),
                        "S-E": not collide(candidates["own"], candidates["ent"]),
                        "S-X": not any(collide(candidates[a], candidates[b]) for a, b in pairs),
                    },
                })
    return out


def protocol(population_path: Path, container: str) -> dict:
    population = json.loads(population_path.read_text(encoding="utf-8"))
    if not population["feasible"]:
        raise ValueError("the population is not feasible; there is nothing to census")
    return {
        "schema": PROTOCOL_SCHEMA,
        "stage": "natural_only_census",
        "container": container,
        "population": {"path": str(population_path), "sha256": file_sha(population_path)},
        "continuation_tokens": CONTINUATION_TOKENS,
        "rows": [{"edge_id": r["edge_id"], "token_ids": r["token_ids"]}
                 for r in records(population)],
    }


def load_natural(census_dir: Path, population_path: Path) -> dict[str, list[int]]:
    manifest = json.loads((census_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("status") != "complete":
        raise ValueError("only a complete census admits evidence")
    if manifest.get("interventions") != 0 or manifest.get("observers") != 0:
        raise ValueError("not a natural-only census")
    if manifest.get("population_sha256") != file_sha(population_path):
        raise ValueError("the census was not run on this population")
    if manifest.get("lines_sha256") != file_sha(census_dir / "natural.jsonl"):
        raise ValueError("census rows do not match their manifest")
    with open(census_dir / "natural.jsonl", encoding="utf-8") as handle:
        return {r["edge_id"]: r["continuation"] for r in map(json.loads, handle)}


def report(population: dict, natural: dict[str, list[int]]) -> dict:
    rows = records(population)
    if set(natural) != {r["edge_id"] for r in rows}:
        raise ValueError("the census does not cover exactly the executed rows")
    correct = {r["edge_id"]: analysis.matches(natural[r["edge_id"]], r["candidates"]["own"])
               for r in rows}
    eligible = analysis.eligibility(rows, natural)

    accuracy, collisions = {}, {}
    for split in EXECUTED:
        for relation in RELATIONS:
            for family in FAMILIES:
                cell = [r for r in rows
                        if (r["split"], r["relation"], r["family"]) == (split, relation, family)]
                key = f"{split}/{relation}/{family}"
                accuracy[key] = {"rows": len(cell),
                                 "correct": sum(correct[r["edge_id"]] for r in cell),
                                 "wrong_subjects": sorted(r["subject"] for r in cell
                                                          if not correct[r["edge_id"]])}
                collisions[key] = {name: sum(not r["sets"][name] for r in cell)
                                   for name in ("S-R", "S-E", "S-X")}

    contrasts, qualifies = {}, True
    for split in EXECUTED:
        for name, scoring_set, left, right, _ in analysis.CONTRASTS:
            kept = [r for r in rows
                    if r["split"] == split and r["sets"][scoring_set]
                    and eligible[r["edge_id"]][left[0]] and eligible[r["edge_id"]][right[0]]]
            cover = analysis.coverage(rows, split, scoring_set,
                                      [r["subject"] for r in kept], [r["relation"] for r in kept])
            contrasts[f"{split}/{name}"] = cover
            qualifies = qualifies and cover["sufficient"]
    arms = {f"{split}/{arm}": sum(eligible[r["edge_id"]][arm] for r in rows if r["split"] == split)
            for split in EXECUTED for arm in ("R", "E", "X", "P")}
    return {
        "floors": {"row_fraction": analysis.ROW_FLOOR, "subjects": analysis.SUBJECT_FLOOR,
                   "subjects_per_relation": analysis.RELATION_SUBJECT_FLOOR},
        "natural_accuracy": accuracy,
        "annotation_collisions": collisions,
        "arm_eligible_rows": arms,
        "contrast_coverage": contrasts,
        "qualifies": qualifies,
    }


def main(argv: list[str]) -> int:
    if len(argv) == 4 and argv[0] == "protocol":
        body = protocol(Path(argv[1]), argv[2])
        with open(argv[3], "x", encoding="utf-8") as handle:
            handle.write(json.dumps(body, sort_keys=True) + "\n")
        return 0
    if len(argv) == 4 and argv[0] == "report":
        population_path, census_dir = Path(argv[1]), Path(argv[2])
        population = json.loads(population_path.read_text(encoding="utf-8"))
        result = report(population, load_natural(census_dir, population_path))
        result["population_sha256"] = file_sha(population_path)
        result["census_manifest_sha256"] = file_sha(census_dir / "manifest.json")
        with open(argv[3], "x", encoding="utf-8") as handle:
            handle.write(json.dumps(result, sort_keys=True, indent=1) + "\n")
        print(json.dumps({"qualifies": result["qualifies"]}))
        return 0
    print("usage: protocol POPULATION CONTAINER OUTPUT | report POPULATION CENSUS_DIR OUTPUT",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
