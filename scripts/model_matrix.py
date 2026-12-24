"""Render the model compatibility table from qualification records.

usage:
  python3 -I scripts/model_matrix.py RECORD_DIR

RECORD_DIR holds the JSON records scripts/model_qualification.py writes. Every
cell comes from a record: a number is the largest absolute log-probability
difference from Hugging Face f32 over the whole vocabulary, "refused" means
LARQL declined by name, and "-" means the claim was not measured.
"""

import json
import sys
from pathlib import Path

ARMS = [
    ("reference", "Reference"),
    ("production", "Production (CPU)"),
    ("metal-device", "Metal (interpreter)"),
    ("metal-lowered-f16", "Metal (lowered f16)"),
]
CLAIMS = [
    ("tokens", "Tokens"),
    ("inspection", "Attention, lens"),
    ("transplant", "Transplant"),
    ("ablation", "Head ablation"),
    ("edge", "Edge patch"),
]
NOT_MEASURED = "-"


def load(path: Path) -> dict:
    # A masked logit is recorded as Infinity, which strict JSON has no word for.
    return json.loads(path.read_text(), parse_constant=lambda _: None)


def parity_cell(stage: dict | None) -> str:
    if not stage:
        return NOT_MEASURED
    if stage["status"] != "PASS":
        return stage["status"].lower()
    worst = stage.get("max_abs_logprob")
    if worst is None:
        return "pass"
    lengths = [int(name[1:]) for name in stage["cases"] if name[1:].isdigit()]
    return f"{worst:.1e} (to {max(lengths)})" if lengths else f"{worst:.1e}"


def row(record: dict) -> list[str]:
    stages = record["stages"]
    parity = stages.get("parity", {})
    return [
        f"`{record['repo']}` @ {record['revision'][:8]}",
        *(parity_cell(parity.get(arm)) for arm, _ in ARMS),
        *(stages.get(name, {}).get("status", NOT_MEASURED).lower() for name, _ in CLAIMS),
    ]


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    records = [load(p) for p in sorted(Path(sys.argv[1]).glob("*.json"))]
    if not records:
        print(f"no records in {sys.argv[1]}", file=sys.stderr)
        return 1
    header = ["Checkpoint", *(t for _, t in ARMS), *(t for _, t in CLAIMS)]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for record in sorted(records, key=lambda r: r["repo"].lower()):
        print("| " + " | ".join(row(record)) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
