"""GW-TEMPLATE-FACTORIAL: the natural-baseline execution, gated and bound.

    gwtemplate_baseline_run.py bind OUT_DIR
        Fails closed unless every gate passes:
        - the executable's qualification record is `qualified`;
        - that record binds the current executable and its source;
        - the deterministic population plan rebuilds byte-identically to the
          plan the qualification checked;
        - the cohort and analysis tests pass.
        It then writes OUT_DIR/binding.json and OUT_DIR/plan.json, the hashes
        of everything the execution and analysis depend on. No inference.

    gwtemplate_baseline_run.py execute OUT_DIR
        Re-verifies every hash in binding.json and fails closed on any
        difference. It then runs the bound executable on the bound plan
        (natural inference only), independently admits every record against
        the bound plan and executable, and applies the bound analysis. It
        writes integrity.json and report.json.

The OUT_DIR names its own process group in OUT_DIR.pgid so peers can
pause it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwtemplate_baseline_analyze as analysis  # noqa: E402
import gwtemplate_baseline_plan as tplan  # noqa: E402
import gwtemplate_baseline_qualify as q  # noqa: E402

sha = q.sha
QUAL = ROOT / "output/gw-template-factorial/baseline-qual-01/qualification.json"
BOUND_FILES = {
    "executable": "target/release/examples/gwtemplate_baseline",
    "executable_source": "crates/larql-demos/examples/inference/gwtemplate_baseline.rs",
    "design_r4": "docs/gw-template-factorial-design.md",
    "cohort_rule": "scripts/gwtemplate_cohort.py",
    "cohort_tests": "scripts/test_gwtemplate_cohort.py",
    "analysis": "scripts/gwtemplate_baseline_analyze.py",
    "analysis_tests": "scripts/test_gwtemplate_baseline_analyze.py",
    "plan_builder": "scripts/gwtemplate_baseline_plan.py",
    "feasibility_module": "scripts/gwtemplate_feasibility.py",
    "qualification_harness": "scripts/gwtemplate_baseline_qualify.py",
    "orchestrator": "scripts/gwtemplate_baseline_run.py",
    "binding_audit_tests": "scripts/test_gwtemplate_baseline_run.py",
    "qualification_record": str(QUAL.relative_to(ROOT)),
}
TESTS = ("scripts/test_gwtemplate_cohort.py", "scripts/test_gwtemplate_baseline_analyze.py",
         "scripts/test_gwtemplate_baseline_run.py")


def fail(msg: str):
    raise SystemExit(f"FAIL CLOSED: {msg}")


def file_hashes(root: Path = ROOT) -> dict:
    return {k: {"path": v, "sha256": sha(root / v)} for k, v in BOUND_FILES.items()}


def bind(out: Path) -> int:
    out.mkdir(parents=False)
    if not QUAL.exists():
        fail("no qualification record")
    rec = json.loads(QUAL.read_text())
    gates = {
        "qualification_status": rec.get("status") == "qualified",
        "qualification_executable": rec.get("executable_sha256") == sha(q.EXE),
        "qualification_executable_source": rec.get("executable_source_sha256") == sha(q.EXE_SRC),
        "qualification_harness": rec.get("harness_sha256") == sha(ROOT / BOUND_FILES["qualification_harness"]),
        "qualification_design_files_unchanged": rec["design_files"]["after"] == {f: sha(ROOT / f) for f in q.DESIGN_FILES},
    }
    plan = tplan.population()
    plan_path = out / "plan.json"
    plan_path.write_text(json.dumps(plan, indent=1) + "\n")
    gates["plan_equals_qualified_population"] = sha(plan_path) == rec["plans"]["population"]["plan_sha256"]
    gates["plan_cells"] = len(plan["cells"]) == 2952
    chk = q.run(["--check", plan_path])
    gates["plan_check"] = chk.returncode == 0
    for t in TESTS:
        gates[f"tests {t}"] = subprocess.run([sys.executable, str(ROOT / t)], capture_output=True,
                                             cwd=ROOT).returncode == 0
    if not all(gates.values()):
        (out / "binding-refused.json").write_text(json.dumps(gates, indent=1) + "\n")
        fail(f"gates {[k for k, v in gates.items() if not v]}")
    binding = {
        "schema": "larql.gwtemplate.baseline-binding.v1",
        "status": "bound before inference; natural inference only; no transplant, switching or fitting",
        "population": {"countries": len({c["country"] for c in plan["cells"]}),
                       "relations": list(dict.fromkeys(c["relation_name"] for c in plan["cells"])),
                       "phrasings": list(analysis.PHRASINGS), "cells": len(plan["cells"]),
                       "continuation_tokens": plan["continuation_tokens"], "top_k": plan["top_k"],
                       "candidate_set_sizes": {k: len(v) for k, v in plan["candidate_sets"].items()}},
        "plan_sha256": sha(plan_path),
        "tokenizer_sha256": plan["tokenizer_sha256"],
        "sources": plan["sources"],
        "files": file_hashes(),
        "analysis_constants": {"gap_nats": analysis.GAP_NATS, "fallback_order": list(analysis.cohort.FALLBACK_ORDER),
                               "min_countries": analysis.cohort.MIN_COUNTRIES,
                               "min_classes": analysis.cohort.MIN_CLASSES,
                               "min_donors": analysis.cohort.MIN_DONORS},
        "gates": gates,
    }
    (out / "binding.json").write_text(json.dumps(binding, indent=1, sort_keys=True) + "\n")
    print(f"bound: plan {binding['plan_sha256']}, binding {sha(out / 'binding.json')}")
    return 0


def binding_differences(out: Path, root: Path = ROOT) -> list[str]:
    """Every bound item whose bytes differ from the binding (a missing file
    counts as different). Empty means the binding holds."""
    b = json.loads((out / "binding.json").read_text())
    diffs = []
    for k, v in b["files"].items():
        p = root / v["path"]
        if not p.exists() or sha(p) != v["sha256"]:
            diffs.append(k)
    if not (out / "plan.json").exists() or sha(out / "plan.json") != b["plan_sha256"]:
        diffs.append("plan")
    return diffs


def new_run_dir(out: Path) -> Path:
    """The run directory, created fresh. An existing one (a completed or a
    partial earlier execution) refuses: an execution never overwrites or
    resumes."""
    run = out / "run"
    if run.exists():
        fail("an execution already exists in this directory; an execution never overwrites or resumes")
    run.mkdir()
    return run


def execute(out: Path) -> int:
    b = json.loads((out / "binding.json").read_text())
    plan_path = out / "plan.json"
    diffs = binding_differences(out)
    if diffs:
        fail(f"bound files changed: {diffs}")
    new_run_dir(out)
    o = out / "run" / "baseline-out.jsonl"
    print(f"executing {b['population']['cells']} cells (pgid {os.getpgid(0)})", flush=True)
    with open(out / "run" / "stderr.txt", "w") as err:
        proc = subprocess.run([str(q.EXE), plan_path, o], stdout=subprocess.DEVNULL, stderr=err, cwd=ROOT)
    if proc.returncode != 0:
        fail("the executable refused or failed; see run/stderr.txt")
    m = json.loads(Path(f"{o}.manifest.json").read_text())
    if m.get("executable_sha256") != b["files"]["executable"]["sha256"]:
        fail("the manifest names a different executable")
    rows = q.admit(plan_path, o)
    plan = json.loads(plan_path.read_text())
    topk_bad = q.topk_consistent(plan, rows)
    after = [k for k, v in b["files"].items() if sha(ROOT / v["path"]) != v["sha256"]]
    integrity = {"admitted": len(rows), "top_k_inconsistent": topk_bad, "bound_files_changed_after": after,
                 "output_sha256": sha(o), "manifest_sha256": sha(f"{o}.manifest.json"),
                 "binding_sha256": sha(out / "binding.json"),
                 "result": "PASSED" if not topk_bad and not after else "FAILED"}
    (out / "integrity.json").write_text(json.dumps(integrity, indent=1, sort_keys=True) + "\n")
    print(f"integrity: {integrity['result']}", flush=True)
    if integrity["result"] != "PASSED":
        return 1
    tok = tplan.tokenizer()
    countries = {c["iso"]: c for c in tplan.feas.countries()}
    rep = analysis.analyse(plan, rows, countries, lambda ids: tok.decode(ids, skip_special_tokens=False))
    rep["status"] = "NATURAL BASELINE; no intervention; eligibility and cohort by the bound rules"
    rep["integrity_sha256"] = sha(out / "integrity.json")
    (out / "report.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"matrix": rep["eligibility_matrix"], "decision": rep["decision"]}, indent=1), flush=True)
    return 0


def main(argv):
    if len(argv) != 2 or argv[0] not in ("bind", "execute"):
        print(__doc__, file=sys.stderr)
        return 2
    return (bind if argv[0] == "bind" else execute)(Path(argv[1]))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
