"""Render the model compatibility table from qualification records.

usage:
  python3 -I scripts/model_matrix.py RECORD_DIR

RECORD_DIR holds the JSON records scripts/model_qualification.py writes. Every
cell comes from a record: a number is the largest absolute log-probability
difference from the Hugging Face forward over the whole vocabulary. "HF f32" is
that forward's own error in f32 against itself in f64, where the record has it;
an engine cannot be expected to beat it by much. "refused" means LARQL declined
by name, and "-" means the claim was not measured.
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
    worst = stage.get("max_abs_logprob")
    if worst is None:
        return stage["status"].lower()
    longest = max(case["positions"] for case in stage["cases"].values())
    over = "" if stage["status"] == "PASS" else ", over its gate"
    return f"{worst:.1e} (to {longest}{over})"


def hf_f32_cell(record: dict) -> str:
    errors = record.get("hf_f32_max_abs_logprob")
    return f"{max(errors.values()):.1e}" if errors else NOT_MEASURED


def row(record: dict) -> list[str]:
    stages = record["stages"]
    parity = stages.get("parity", {})
    return [
        f"`{record['repo']}` @ {record['revision'][:8]}",
        hf_f32_cell(record),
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
    header = ["Checkpoint", "HF f32", *(t for _, t in ARMS), *(t for _, t in CLAIMS)]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for record in sorted(records, key=lambda r: r["repo"].lower()):
        print("| " + " | ".join(row(record)) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
