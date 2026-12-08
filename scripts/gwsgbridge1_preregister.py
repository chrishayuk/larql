"""GW-SG-BRIDGE-1/1B protocol builder: `draft` before the census, `seal` before replay.

A draft protocol authorises natural-only execution (the census). Only a sealed
protocol authorises interventions. The seal binds the protocol document, the
analysis parameters and scripts, the per-row scoring sets, the donor maps, the
container identity, the runner executable and the census. See
docs/gw-sg-bridge-1b.md. Paths in a protocol are relative to the repository root, which
is where every command is run from.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from pathlib import Path

import numpy

import gwsgbridge1_analysis as analysis
import gwsgbridge1_population as population

SCHEMA = "larql.gwsgbridge1.protocol.v1"
MANIFEST_SCHEMA = "larql.gwsgbridge1.manifest.v1"
HIDDEN = 2560
PERMUTATION_SEED = 20261114
MATCHING_RULE = "target"
CONTINUATION_TOKENS = 8
ADDRESS = {"layer": 23, "site": "ffn"}
READ = {"layer": 24, "head": 1}
SPLITS = ("validation", "test")
SCRIPTS = ("gwsgbridge1_population.py", "gwsgbridge1_analysis.py",
           "gwsgbridge1_preregister.py", "gwsgbridge1_report.py")
CONTAINER_FILES = ("index.json", "system_graph.json")
# Fields a draft carries as null, and the two the seal adds beside them.
DRAFT_NULLS = ("executable_sha256", "plan_sha256", "natural_census", "document",
               "parameters", "scripts", "records", "container_identity")
SEAL_FIELDS = DRAFT_NULLS + ("draft_sha256", "numpy_version")
# Protocol 1 was closed unsealed at its coverage check; only 1B may be sealed.
SEALABLE = ("1b",)
# The one draft each sealable variant registers, by the hash of its bytes. It
# pins the frozen input, the container path, the splits, the donor maps and
# every other registered field: a sealed protocol re-derived from any other
# input or path has another digest and is refused.
REGISTERED_DRAFT = {
    "1b": "sha256:0e20927a6517df6e738c47f426279144c6bbed67617d3f32af32ea868d97bd8b",
}
HERE = Path(__file__).resolve().parent


def file_sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return "sha256:" + digest.hexdigest()


def digest(protocol: dict) -> str:
    """The hash of a protocol as `main` writes it."""
    text = json.dumps(protocol, sort_keys=True) + "\n"
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def permutation(seed: int = PERMUTATION_SEED, width: int = HIDDEN) -> list[int]:
    """The frozen coordinate shuffle of the permuted arm; refuses the identity."""
    order = list(range(width))
    random.Random(seed).shuffle(order)
    if order == sorted(order):
        raise ValueError("permutation is the identity")
    return order


def records_for(protocol: dict) -> list[dict]:
    """The executed records, rebuilt from the frozen input the protocol names."""
    rows = population.load_rows(protocol["input"]["path"])
    built = population.build(rows, protocol["matching_rule"], protocol["variant"])
    return [r for r in built if r["split"] in protocol["splits"]]


def _plain(records: list[dict]) -> list[dict]:
    """Records as JSON holds them: tuples become lists."""
    return json.loads(json.dumps(records))


def draft(input_path: str | Path, container: str, variant: str, splits=SPLITS) -> dict:
    rows = population.load_rows(input_path)
    records = population.build(rows, MATCHING_RULE, variant)
    tokens = {row["edge_id"]: row["prompt"]["token_ids"] for row in rows}
    executed = [r for r in records if r["split"] in splits]
    first = sorted({r["candidates"][label][0] for r in executed for label in population.LABELS})
    protocol = {
        "schema": SCHEMA,
        "status": "draft",
        "variant": variant,
        "container": container,
        "input": {"path": str(input_path), "sha256": file_sha(input_path)},
        "matching_rule": MATCHING_RULE,
        "continuation_tokens": CONTINUATION_TOKENS,
        "address": ADDRESS,
        "read": READ,
        "splits": list(splits),
        "permutation": permutation(),
        "candidate_token_ids": first,
        "rows": [{
            "edge_id": r["edge_id"],
            "split": r["split"],
            "token_ids": tokens[r["edge_id"]],
            "donors": r["donors"],
        } for r in executed],
    }
    protocol.update({field: None for field in DRAFT_NULLS})
    return protocol


def check_manifest(directory: str | Path, stage: str, lines: str) -> dict:
    """A run directory admits evidence only when complete and self-consistent."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    if not manifest_path.exists():
        raise ValueError(f"no manifest: the {stage} run did not complete")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != MANIFEST_SCHEMA or manifest.get("stage") != stage:
        raise ValueError(f"not a {stage} manifest")
    if manifest.get("status") != "complete":
        raise ValueError(f"only a complete {stage} run admits evidence")
    if manifest.get("lines_sha256") != file_sha(directory / lines):
        raise ValueError(f"{stage} rows do not match their manifest")
    return manifest


def _census(protocol: dict, census_dir: Path, draft_sha256: str) -> dict:
    """The census must be complete, run on this draft, and cover its rows in order."""
    manifest = check_manifest(census_dir, "census", "natural.jsonl")
    if manifest["protocol_sha256"] != draft_sha256:
        raise ValueError("the census was not run on this draft")
    with open(census_dir / "natural.jsonl", encoding="utf-8") as handle:
        edges = [json.loads(line)["edge_id"] for line in handle if line.strip()]
    if edges != [row["edge_id"] for row in protocol["rows"]]:
        raise ValueError("the census does not cover the executed rows in order")
    return manifest


def _container_identity(protocol: dict) -> dict:
    container = Path(protocol["container"])
    return {name: file_sha(container / name) for name in CONTAINER_FILES}


def _coverage(protocol: dict, census_dir: Path) -> None:
    """Refuse to seal a protocol whose census leaves any contrast without a verdict."""
    records = records_for(protocol)
    natural = {}
    with open(census_dir / "natural.jsonl", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            natural[record["edge_id"]] = record["N"]["continuation"]
    eligible = analysis.eligibility(records, natural)
    for split in analysis.HELD_OUT:
        for name, scoring_set, left, right, _ in analysis.CONTRASTS:
            kept = [r for r in records
                    if r["split"] == split and r["sets"][scoring_set]
                    and eligible[r["edge_id"]][left[0]] and eligible[r["edge_id"]][right[0]]]
            cover = analysis.coverage(records, split, scoring_set,
                                      [r["subject"] for r in kept],
                                      [r["relation"] for r in kept])
            if not cover["sufficient"]:
                raise ValueError(f"census coverage is short for {name} on {split}")


def seal(draft_path: str | Path, executable: str | Path, census_dir: str | Path,
         document: str | Path) -> dict:
    """Bind everything the replay and its adjudication depend on."""
    draft_path, census_dir = Path(draft_path), Path(census_dir)
    protocol = json.loads(draft_path.read_text(encoding="utf-8"))
    validate(protocol)
    if protocol["status"] != "draft":
        raise ValueError("only a draft can be sealed")
    if protocol["variant"] not in SEALABLE:
        raise ValueError(f"variant {protocol['variant']} is not sealable")
    registered = draft(protocol["input"]["path"], protocol["container"],
                       protocol["variant"], tuple(protocol["splits"]))
    if protocol != registered or file_sha(draft_path) != digest(registered):
        raise ValueError("the draft is not its registered derivation")
    if digest(registered) != REGISTERED_DRAFT[protocol["variant"]]:
        raise ValueError("the draft is not the registered draft of its variant")
    manifest = _census(protocol, census_dir, digest(registered))
    _coverage(protocol, census_dir)
    sealed = dict(protocol)
    sealed.update({
        "status": "sealed",
        "draft_sha256": digest(registered),
        "numpy_version": numpy.__version__,
        "executable_sha256": file_sha(executable),
        "plan_sha256": manifest["plan_sha256"],
        "natural_census": {
            "path": str(census_dir / "natural.jsonl"),
            "sha256": manifest["lines_sha256"],
            "manifest_sha256": file_sha(census_dir / "manifest.json"),
        },
        "document": {"path": str(document), "sha256": file_sha(document)},
        "parameters": analysis.PARAMETERS,
        "scripts": {name: file_sha(HERE / name) for name in SCRIPTS},
        "records": _plain(records_for(protocol)),
        "container_identity": _container_identity(protocol),
    })
    verify_seal(sealed)
    return sealed


def validate(protocol: dict) -> None:
    if protocol.get("schema") != SCHEMA:
        raise ValueError("unknown protocol schema")
    if protocol["status"] not in ("draft", "sealed"):
        raise ValueError("unknown protocol status")
    if protocol.get("variant") not in population.VARIANTS:
        raise ValueError("unknown protocol variant")
    if sorted(protocol["permutation"]) != list(range(HIDDEN)):
        raise ValueError("permutation is not a permutation of the hidden width")
    edges = [row["edge_id"] for row in protocol["rows"]]
    if len(set(edges)) != len(edges):
        raise ValueError("duplicate rows")
    for row in protocol["rows"]:
        if not set(row["donors"].values()) <= set(edges):
            raise ValueError(f"donor outside the executed rows: {row['edge_id']}")
    sealed = protocol["status"] == "sealed"
    if any((protocol.get(field) is not None) != sealed for field in SEAL_FIELDS):
        raise ValueError("seal fields must be set exactly when the protocol is sealed")
    if sealed:
        bound = protocol["records"]
        if [r["edge_id"] for r in bound] != edges:
            raise ValueError("sealed records do not match the executed rows")
        if any(r["donors"] != row["donors"] for r, row in zip(bound, protocol["rows"])):
            raise ValueError("sealed records and rows disagree on donors")


def verify_seal(protocol: dict) -> list[dict]:
    """Refuse unless the sealed protocol is its registered derivation and still
    describes the code, data, container and census present.

    Returns the bound records, which are what the adjudication scores against.
    """
    validate(protocol)
    if protocol["status"] != "sealed":
        raise ValueError("adjudication requires a sealed protocol")
    if protocol["variant"] not in SEALABLE:
        raise ValueError(f"variant {protocol['variant']} is not sealable")
    registered = draft(protocol["input"]["path"], protocol["container"],
                       protocol["variant"], tuple(protocol["splits"]))
    for field, value in registered.items():
        if field not in SEAL_FIELDS and field != "status" and protocol[field] != value:
            raise ValueError(f"sealed field departs from its registered derivation: {field}")
    if set(protocol) != set(registered) | set(SEAL_FIELDS):
        raise ValueError("sealed protocol carries unregistered fields")
    if protocol["draft_sha256"] != digest(registered):
        raise ValueError("sealed draft hash is not the registered draft's")
    if digest(registered) != REGISTERED_DRAFT[protocol["variant"]]:
        raise ValueError("the draft is not the registered draft of its variant")
    if protocol["parameters"] != json.loads(json.dumps(analysis.PARAMETERS)):
        raise ValueError("analysis parameters changed since the seal")
    if protocol["numpy_version"] != numpy.__version__:
        raise ValueError("numpy version changed since the seal")
    if set(protocol["scripts"]) != set(SCRIPTS):
        raise ValueError("sealed script list changed")
    for name, sha in protocol["scripts"].items():
        if file_sha(HERE / name) != sha:
            raise ValueError(f"script changed since the seal: {name}")
    if protocol["container_identity"] != _container_identity(protocol):
        raise ValueError("container changed since the seal")
    if file_sha(protocol["document"]["path"]) != protocol["document"]["sha256"]:
        raise ValueError("protocol document changed since the seal")
    census = protocol["natural_census"]
    census_dir = Path(census["path"]).parent
    if Path(census["path"]).name != "natural.jsonl":
        raise ValueError("bound census is not a census row file")
    manifest = _census(protocol, census_dir, protocol["draft_sha256"])
    if manifest["lines_sha256"] != census["sha256"] \
            or file_sha(census_dir / "manifest.json") != census["manifest_sha256"]:
        raise ValueError("bound census changed since the seal")
    if manifest["plan_sha256"] != protocol["plan_sha256"]:
        raise ValueError("sealed plan is not the census plan")
    if _plain(records_for(protocol)) != protocol["records"]:
        raise ValueError("scoring sets or donor maps changed since the seal")
    return protocol["records"]


def main(argv: list[str]) -> int:
    if len(argv) == 5 and argv[0] == "draft":
        protocol = draft(argv[2], argv[3], argv[1])
        validate(protocol)
        Path(argv[4]).write_text(json.dumps(protocol, sort_keys=True) + "\n", encoding="utf-8")
        return 0
    if len(argv) == 6 and argv[0] == "seal":
        sealed = seal(argv[1], argv[2], argv[3], argv[4])
        with open(argv[5], "x", encoding="utf-8") as handle:
            handle.write(json.dumps(sealed, sort_keys=True) + "\n")
        return 0
    if len(argv) == 2 and argv[0] == "validate":
        validate(json.loads(Path(argv[1]).read_text(encoding="utf-8")))
        return 0
    print("usage: draft VARIANT INPUT CONTAINER OUTPUT"
          " | seal DRAFT EXECUTABLE CENSUS_DIR DOCUMENT OUTPUT | validate PROTOCOL",
          file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
