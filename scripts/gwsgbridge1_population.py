"""GW-SG-BRIDGE-1 donor maps, candidate answers and annotation-only scoring sets.

Everything here is derived from the frozen GW-V2 input rows. Nothing reads a
model outcome. See docs/gw-sg-bridge-1b.md.
"""
from __future__ import annotations

import json
from pathlib import Path

# A variant fixes which cells are executed and how relation donors are drawn.
# "1" is the original three-relation protocol, left unsealed after its
# natural-only census; "1b" is the amended two-relation protocol.
VARIANTS = {
    "1": {
        "relation_donor": {"capital": "currency", "currency": "language", "language": "capital"},
        "families": ("alternate", "canonical", "question"),
    },
    "1b": {
        "relation_donor": {"capital": "language", "language": "capital"},
        "families": ("canonical", "question"),
    },
}
ENTITY_CONTROL_KIND = "same_relation_different_subject"
MATCHING_RULES = {
    "continuation": "target_continuation_token_ids",
    "target": "target_token_ids",
}
LABELS = ("own", "rel", "ent", "cross")
SCORING_SETS = ("S-R", "S-E", "S-X")


def load_rows(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def cell(row: dict) -> tuple[str, str, str]:
    """(subject, relation, prompt family): one row per cell in the cohort."""
    edge = row["semantic_edge"]
    return row["subject_id"], edge["relation"], edge["prompt_semantic_family"]


def collide(a: tuple[int, ...], b: tuple[int, ...]) -> bool:
    """Equal, or one a prefix of the other."""
    n = min(len(a), len(b))
    return a[:n] == b[:n]


def _answer(row: dict, rule: str) -> tuple[int, ...]:
    answer = tuple(row["semantic_edge"][MATCHING_RULES[rule]])
    if not answer:
        raise ValueError(f"empty answer annotation: {row['edge_id']}")
    return answer


def _entity_donor(row: dict, by_edge: dict[str, dict]) -> dict:
    controls = [c for c in row["control_ids"] if c["kind"] == ENTITY_CONTROL_KIND]
    if len(controls) != 1:
        raise ValueError(f"expected one entity control: {row['edge_id']}")
    return by_edge[controls[0]["paired_edge_id"]]


def executed(rows: list[dict], variant: str) -> list[dict]:
    """The rows of the variant's relation x prompt-family cells, in input order."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    spec = VARIANTS[variant]
    return [row for row in rows
            if cell(row)[1] in spec["relation_donor"] and cell(row)[2] in spec["families"]]


def build(rows: list[dict], rule: str = "target", variant: str = "1") -> list[dict]:
    """One record per executed target row: donors, candidates and scoring sets.

    Refuses if the frozen maps do not have the properties the protocol relies on.
    """
    if rule not in MATCHING_RULES:
        raise ValueError(f"unknown matching rule: {rule}")
    rows = executed(rows, variant)
    relation_donor = VARIANTS[variant]["relation_donor"]
    by_edge = {row["edge_id"]: row for row in rows}
    by_cell = {cell(row): row for row in rows}
    if len(by_edge) != len(rows) or len(by_cell) != len(rows):
        raise ValueError("edge ids and (subject, relation, family) cells must be unique")

    records, entity_donors = [], set()
    for target in rows:
        subject, relation, family = cell(target)
        donor_relation = relation_donor[relation]
        rel_donor = by_cell[(subject, donor_relation, family)]
        ent_donor = _entity_donor(target, by_edge)
        donor_subject, ent_relation, ent_family = cell(ent_donor)
        if (ent_relation, ent_family) != (relation, family) or donor_subject == subject:
            raise ValueError(f"entity donor leaves its cell: {target['edge_id']}")
        cross_donor = by_cell[(donor_subject, donor_relation, family)]
        donors = {"R": rel_donor, "E": ent_donor, "X": cross_donor}
        for arm, donor in donors.items():
            if donor["split"] != target["split"]:
                raise ValueError(f"{arm} donor crosses split: {target['edge_id']}")
        if rel_donor["prompt"]["token_ids"][-1] != target["prompt"]["token_ids"][-1]:
            raise ValueError(f"relation donor final token differs: {target['edge_id']}")
        if ent_donor["edge_id"] in entity_donors:
            raise ValueError(f"entity donor reused: {ent_donor['edge_id']}")
        entity_donors.add(ent_donor["edge_id"])

        candidates = {
            "own": _answer(target, rule),
            "rel": _answer(rel_donor, rule),
            "ent": _answer(ent_donor, rule),
            "cross": _answer(cross_donor, rule),
        }
        pairs = [(a, b) for i, a in enumerate(LABELS) for b in LABELS[i + 1:]]
        records.append({
            "edge_id": target["edge_id"],
            "split": target["split"],
            "subject": subject,
            "relation": relation,
            "family": family,
            "donor_subject": donor_subject,
            "donors": {arm: donor["edge_id"] for arm, donor in donors.items()},
            "candidates": candidates,
            "sets": {
                "S-R": not collide(candidates["own"], candidates["rel"]),
                "S-E": not collide(candidates["own"], candidates["ent"]),
                "S-X": not any(collide(candidates[a], candidates[b]) for a, b in pairs),
            },
        })
    return records


def set_sizes(records: list[dict]) -> dict[tuple[str, str], dict[str, int]]:
    """Rows per split x relation: total and each scoring set."""
    sizes: dict[tuple[str, str], dict[str, int]] = {}
    for record in records:
        entry = sizes.setdefault(
            (record["split"], record["relation"]), {"n": 0, **{s: 0 for s in SCORING_SETS}}
        )
        entry["n"] += 1
        for name in SCORING_SETS:
            entry[name] += record["sets"][name]
    return sizes
