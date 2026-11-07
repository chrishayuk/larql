"""WSP-001 G0.4 preconditions 1-2 from `vindex3 verify --json` and `vindex3 ops` output.

    python scripts/wsp001_g04_pre.py <verify.json> <ops.txt> <out preconditions.json>

Preconditions 3 (manifest token ids) and 4 (every arm complete) are enforced by the compare script.
"""
import json
import re
import sys

ALLOWED_SEMANTIC_FAILURES = {"plan.admissible", "vision.execution_surface"}
REQUIRED_TARGET = {"target.decoder_stack@BF16+F32", "target.embedding@BF16", "target.final_norm@BF16"}


def main(verify_path, ops_path, out):
    v = json.load(open(verify_path))
    ops = open(ops_path).read()
    target = {p["representation"]: p for p in v["payloads"] if p["representation"].startswith("target.")}
    sem_fail = sorted(s["subject"] for s in v["semantic"] if not s["pass"])
    layers = re.findall(r"^layer\s+(\d+): (\w+)", ops, re.M)
    kinds = "".join("L" if k == "GatedDelta" else "F" if k == "Full" else "?" for _, k in layers)
    checks = {
        "container_coherent": bool(v["container_coherent"]) and not v["container_defects"],
        "target_payloads_present": REQUIRED_TARGET <= set(target),
        "target_payloads_byte_equal": all(p.get("pass", p["source_sha256"] == p["encoded_sha256"]) and p["source_sha256"] == p["encoded_sha256"]
                                          for p in target.values()),
        "semantic_failures_only_out_of_scope": set(sem_fail) <= ALLOWED_SEMANTIC_FAILURES,
        "census_24_LLLF": kinds == "LLLF" * 6,
        "plan_closed": "plan closed: 24 layer(s), every executable operand accounted" in ops,
    }
    json.dump({"checks": checks, "semantic_failures": sem_fail, "census": kinds,
               "target_payload_sha256": {k: p["encoded_sha256"] for k, p in target.items()}}, open(out, "w"), indent=1)
    print(json.dumps(checks, indent=1))
    if not all(checks.values()):
        raise SystemExit("precondition FAILED")


if __name__ == "__main__":
    main(*sys.argv[1:4])
