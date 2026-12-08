#!/usr/bin/env python3
"""GW-SG-OPSITE-1: observation protocol and the frozen site analysis.

`protocol` lists the GW-V2 construction prompts with a role for every token.
`analyze` computes the registered measures and expectations from the
observational run. No intervention is involved anywhere.
See docs/gw-sg-opsite-1.md.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SCHEMA = "larql.gwsgopsite1.protocol.v1"
MANIFEST_SCHEMA = "larql.gwsgopsite1.manifest.v1"
SPLIT = "train"
RELATIONS = ("capital", "language")
FAMILIES = ("canonical", "question")
CUE_WORDS = {
    ("capital", "canonical"): ("capital",),
    ("capital", "question"): ("capital",),
    ("language", "canonical"): ("official", "language"),
    ("language", "question"): ("language", "spoken", "officially"),
}
ACCURACY_BAR = 0.95
# Registered expectations: (id, template, measure, layers searched, layers expected).
EXPECTATIONS = (
    ("E1", "canonical", "cue_attention_head", (4, 8), {"layer": 6, "head": 6}),
    ("E2", "canonical", "separation_step", (0, 12), (6, 8)),
    ("E3", "question", "cue_attention_layer", (12, 23), (16, 20)),
    ("E4", "question", "separation_step", (12, 23), (16, 20)),
)
TOP_HEADS = 5


def file_sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def roles(text: str, offsets: list[tuple[int, int]], subject: str,
          cue_words: tuple[str, ...]) -> list[str]:
    """One role per token, from character offsets of the frozen prompt text."""
    def span(word: str) -> tuple[int, int]:
        start = text.find(word)
        if start < 0 or text.find(word, start + 1) >= 0:
            raise ValueError(f"{word!r} does not occur exactly once in {text!r}")
        return start, start + len(word)

    cue = [span(word) for word in cue_words]
    name = span(subject)
    overlaps = lambda a, b: a[0] < b[1] and b[0] < a[1]
    out = []
    for start, end in offsets:
        token = (start, end)
        if end <= start:
            out.append("other")
        elif any(overlaps(token, c) for c in cue):
            out.append("cue")
        elif overlaps(token, name):
            out.append("subject")
        else:
            out.append("other")
    out[-1] = "final"
    if "cue" not in out or "subject" not in out:
        raise ValueError(f"a role is missing in {text!r}")
    return out


def protocol(input_path: Path, tokenizer_path: Path, container: str) -> dict:
    from tokenizers import Tokenizer

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    rows = []
    with open(input_path, encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            edge = row["semantic_edge"]
            key = (edge["relation"], edge["prompt_semantic_family"])
            if row["split"] != SPLIT or key not in CUE_WORDS:
                continue
            text = row["prompt"]["text"]
            encoded = tokenizer.encode(text, add_special_tokens=True)
            if encoded.ids != row["prompt"]["token_ids"]:
                raise ValueError(f"tokenization differs from the frozen row: {row['edge_id']}")
            rows.append({
                "edge_id": row["edge_id"], "subject_id": row["subject_id"],
                "relation": key[0], "family": key[1],
                "token_ids": encoded.ids,
                "roles": roles(text, encoded.offsets, edge["subject"], CUE_WORDS[key]),
            })
    return {"schema": SCHEMA, "stage": "observation_only", "container": container,
            "split": SPLIT,
            "input": {"path": str(input_path), "sha256": file_sha(input_path)},
            "tokenizer_sha256": file_sha(tokenizer_path), "rows": rows}


def load(protocol_path: Path, run_dir: Path):
    """Rows, per-row head weights and the carrier array of a complete run."""
    body = json.loads(protocol_path.read_text(encoding="utf-8"))
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("status") != "complete":
        raise ValueError("only a complete observation run admits evidence")
    if manifest.get("interventions") != 0:
        raise ValueError("not an observation-only run")
    if manifest.get("protocol_sha256") != file_sha(protocol_path):
        raise ValueError("the run was not made under this protocol")
    if manifest.get("lines_sha256") != file_sha(run_dir / "observations.jsonl") \
            or manifest.get("carriers_sha256") != file_sha(run_dir / "carriers.f32"):
        raise ValueError("observations do not match their manifest")
    rows = body["rows"]
    shape = (len(rows), manifest["layers"], manifest["sites"], manifest["hidden"])
    carriers = np.memmap(run_dir / "carriers.f32", dtype="<f4", mode="r", shape=shape)
    heads = []
    with open(run_dir / "observations.jsonl", encoding="utf-8") as handle:
        for row, line in zip(rows, handle):
            record = json.loads(line)
            if record["edge_id"] != row["edge_id"]:
                raise ValueError("observations are not the protocol's rows in order")
            heads.append(record["heads"])
    return rows, heads, carriers


def role_mass(row: dict, heads: list, layers: int, heads_per_layer: int, role: str) -> np.ndarray:
    """Attention mass from the final position onto one role, per (layer, head)."""
    positions = [i for i, r in enumerate(row["roles"]) if r == role]
    out = np.zeros((layers, heads_per_layer))
    for layer, head, source_start, weights in heads:
        out[layer, head] = sum(weights[p - source_start] for p in positions
                               if 0 <= p - source_start < len(weights))
    return out


def separation(x: np.ndarray, labels: np.ndarray) -> float:
    """Centroid distance over RMS distance of points to their own centroid."""
    a, b = x[labels == 0], x[labels == 1]
    ca, cb = a.mean(axis=0), b.mean(axis=0)
    within = np.concatenate([a - ca, b - cb])
    rms = float(np.sqrt((within ** 2).sum(axis=1).mean()))
    return float(np.linalg.norm(ca - cb) / rms) if rms > 0 else float("inf")


def loso_accuracy(x: np.ndarray, labels: np.ndarray, subjects: np.ndarray) -> float:
    """Leave-one-subject-out nearest-centroid accuracy."""
    correct = 0
    for subject in np.unique(subjects):
        held = subjects == subject
        centroids = [x[~held & (labels == k)].mean(axis=0) for k in (0, 1)]
        for point, label in zip(x[held], labels[held]):
            distances = [np.linalg.norm(point - c) for c in centroids]
            correct += int(np.argmin(distances) == label)
    return correct / len(x)


def analyze_template(rows, heads, carriers, family: str) -> dict:
    index = [i for i, r in enumerate(rows) if r["family"] == family]
    labels = np.array([RELATIONS.index(rows[i]["relation"]) for i in index])
    subjects = np.array([rows[i]["subject_id"] for i in index])
    layers, sites = carriers.shape[1], carriers.shape[2]
    heads_per_layer = len(heads[index[0]]) // layers

    attention = {}
    for role in ("cue", "subject"):
        attention[role] = {}
        for k, relation in enumerate(RELATIONS):
            chosen = [i for i in index if rows[i]["relation"] == relation]
            attention[role][relation] = np.mean(
                [role_mass(rows[i], heads[i], layers, heads_per_layer, role) for i in chosen],
                axis=0)

    x = np.asarray(carriers[index], dtype=np.float64)
    sep = np.array([[separation(x[:, l, s], labels) for s in range(sites)]
                    for l in range(layers)])
    acc = np.array([[loso_accuracy(x[:, l, s], labels, subjects) for s in range(sites)]
                    for l in range(layers)])
    after_layer = sep[:, sites - 1]
    layer_step = np.diff(np.concatenate([[0.0], after_layer]))
    return {"attention": attention, "separation": sep, "accuracy": acc,
            "layer_step": layer_step, "heads_per_layer": heads_per_layer}


def best_in(values: np.ndarray, lo: int, hi: int) -> int:
    """Index of the largest value among layers lo..hi inclusive."""
    return lo + int(np.argmax(values[lo:hi + 1]))


def expectations(by_template: dict) -> list[dict]:
    out = []
    for name, family, measure, (lo, hi), expected in EXPECTATIONS:
        result = by_template[family]
        if measure == "cue_attention_head":
            observed = {}
            for relation in RELATIONS:
                grid = result["attention"]["cue"][relation][lo:hi + 1]
                layer, head = np.unravel_index(int(np.argmax(grid)), grid.shape)
                observed[relation] = {"layer": lo + int(layer), "head": int(head),
                                      "mass": float(grid[layer, head])}
            consistent = all(o["layer"] == expected["layer"] and o["head"] == expected["head"]
                             for o in observed.values())
        elif measure == "cue_attention_layer":
            observed = {}
            for relation in RELATIONS:
                per_layer = result["attention"]["cue"][relation].max(axis=1)
                layer = best_in(per_layer, lo, hi)
                observed[relation] = {"layer": layer, "mass": float(per_layer[layer])}
            consistent = all(expected[0] <= o["layer"] <= expected[1] for o in observed.values())
        else:
            layer = best_in(result["layer_step"], lo, hi)
            observed = {"layer": layer, "step": float(result["layer_step"][layer])}
            consistent = expected[0] <= layer <= expected[1]
        out.append({"id": name, "template": family, "measure": measure,
                    "searched_layers": [lo, hi], "expected": expected, "observed": observed,
                    "verdict": "consistent" if consistent else "different"})
    return out


def first_stable(accuracy: np.ndarray) -> int | None:
    """First layer from which accuracy after the FFN write stays at the bar."""
    ok = accuracy[:, -1] >= ACCURACY_BAR
    for layer in range(len(ok)):
        if ok[layer:].all():
            return layer
    return None


def top_heads(grid: np.ndarray) -> list[dict]:
    flat = np.argsort(grid, axis=None)[::-1][:TOP_HEADS]
    return [{"layer": int(l), "head": int(h), "mass": float(grid[l, h])}
            for l, h in (np.unravel_index(i, grid.shape) for i in flat)]


def analyze(rows, heads, carriers) -> dict:
    by_template = {family: analyze_template(rows, heads, carriers, family)
                   for family in FAMILIES}
    report = {"schema": "larql.gwsgopsite1.report.v1", "subjects": len({r["subject_id"]
              for r in rows}), "rows": len(rows), "expectations": expectations(by_template),
              "templates": {}}
    for family, result in by_template.items():
        report["templates"][family] = {
            "first_layer_accuracy_stays_at_bar": first_stable(result["accuracy"]),
            "top_cue_heads": {r: top_heads(result["attention"]["cue"][r]) for r in RELATIONS},
            "cue_attention_best_head_by_layer": {
                r: result["attention"]["cue"][r].max(axis=1).tolist() for r in RELATIONS},
            "subject_attention_best_head_by_layer": {
                r: result["attention"]["subject"][r].max(axis=1).tolist() for r in RELATIONS},
            "separation_after_attention": result["separation"][:, 0].tolist(),
            "separation_after_ffn": result["separation"][:, -1].tolist(),
            "accuracy_after_attention": result["accuracy"][:, 0].tolist(),
            "accuracy_after_ffn": result["accuracy"][:, -1].tolist(),
            "layer_step": result["layer_step"].tolist(),
        }
    return report


def main(argv: list[str]) -> int:
    if len(argv) == 5 and argv[0] == "protocol":
        body = protocol(Path(argv[1]), Path(argv[2]), argv[3])
        with open(argv[4], "x", encoding="utf-8") as handle:
            handle.write(json.dumps(body, sort_keys=True) + "\n")
        print(json.dumps({"rows": len(body["rows"])}))
        return 0
    if len(argv) == 4 and argv[0] == "analyze":
        protocol_path, run_dir = Path(argv[1]), Path(argv[2])
        report = analyze(*load(protocol_path, run_dir))
        report["protocol_sha256"] = file_sha(protocol_path)
        report["run_manifest_sha256"] = file_sha(run_dir / "manifest.json")
        with open(argv[3], "x", encoding="utf-8") as handle:
            handle.write(json.dumps(report, sort_keys=True, indent=1) + "\n")
        print(json.dumps({e["id"]: e["verdict"] for e in report["expectations"]}))
        return 0
    print("usage: protocol INPUT TOKENIZER CONTAINER OUTPUT | analyze PROTOCOL RUN_DIR OUTPUT",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
