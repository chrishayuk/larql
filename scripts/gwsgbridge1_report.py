"""GW-SG-BRIDGE-1/1B evidence admission and adjudication.

The only path from a replay output to a verdict. It refuses unless the
protocol is sealed and still describes the code and data present, and the
replay output is complete, was produced under that sealed protocol by the
sealed executable, and reproduces the bound census. See docs/gw-sg-bridge-1b.md.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import gwsgbridge1_analysis as analysis
import gwsgbridge1_preregister as preregister

ARMS = ("N", "I") + analysis.DONOR_ARMS + analysis.CONTROL_ARMS
# What a natural run must reproduce from the census, and identity replay from it.
REPRODUCED = ("continuation", "logit_sha256", "carrier_sha256")


def _lines(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def admit(protocol_path: str | Path, replay_dir: str | Path):
    """Check every binding, then return (records, natural, outcomes)."""
    protocol_path, replay_dir = Path(protocol_path), Path(replay_dir)
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    records = preregister.verify_seal(protocol)

    manifest = preregister.check_manifest(replay_dir, "replay", "outcomes.jsonl")
    if manifest["protocol_sha256"] != preregister.file_sha(protocol_path):
        raise ValueError("the replay was not run under this sealed protocol")
    if manifest["executable_sha256"] != protocol["executable_sha256"]:
        raise ValueError("the replay was not run by the sealed executable")
    if manifest["plan_sha256"] != protocol["plan_sha256"]:
        raise ValueError("the replay ran a different plan")

    census = {line["edge_id"]: line["N"]
              for line in _lines(Path(protocol["natural_census"]["path"]))}

    lines = _lines(replay_dir / "outcomes.jsonl")
    edges = [r["edge_id"] for r in records]
    if [line["edge_id"] for line in lines] != edges:
        raise ValueError("replay rows are not the sealed rows in order")
    natural, outcomes = {}, {arm: {} for arm in analysis.DONOR_ARMS + analysis.CONTROL_ARMS}
    for line in lines:
        edge = line["edge_id"]
        if set(line) != {"edge_id", *ARMS}:
            raise ValueError(f"replay row does not carry exactly the registered arms: {edge}")
        if any(line["N"][key] != census[edge][key] for key in REPRODUCED):
            raise ValueError(f"replay natural run departs from the census: {edge}")
        if any(line["I"][key] != line["N"][key] for key in REPRODUCED):
            raise ValueError(f"identity replay is not the natural run: {edge}")
        if line["N"]["firings"] != 0 or any(line[arm]["firings"] != 1 for arm in ARMS[1:]):
            raise ValueError(f"an arm did not fire exactly as registered: {edge}")
        natural[edge] = line["N"]["continuation"]
        for arm in outcomes:
            outcomes[arm][edge] = line[arm]["continuation"]
    return records, natural, outcomes


def report(protocol_path: str | Path, replay_dir: str | Path) -> dict:
    records, natural, outcomes = admit(protocol_path, replay_dir)
    eligible = analysis.eligibility(records, natural)
    by_split = {split: analysis.adjudicate(records, eligible, outcomes, split)
                for split in analysis.HELD_OUT}
    return {
        "schema": "larql.gwsgbridge1.adjudication.v1",
        "protocol_sha256": preregister.file_sha(protocol_path),
        "replay_manifest_sha256": preregister.file_sha(Path(replay_dir) / "manifest.json"),
        "gates": analysis.summarize(by_split),
        "by_split": by_split,
        "secondary": {split: analysis.secondary(records, eligible, outcomes, split)
                      for split in analysis.HELD_OUT},
    }


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print("usage: PROTOCOL REPLAY_DIR OUTPUT", file=sys.stderr)
        return 2
    result = report(argv[0], argv[1])
    with open(argv[2], "x", encoding="utf-8") as handle:
        handle.write(json.dumps(result, sort_keys=True, indent=1) + "\n")
    print(json.dumps(result["gates"], sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
