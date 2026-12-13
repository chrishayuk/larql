#!/usr/bin/env python3
"""Check that each `make larql-<crate>-ci` runs every gate its CI workflow runs.

The two are written by hand in different files, so one can gain a step the
other lacks. This compares kinds of gate (format, lint, test, coverage policy),
not exact commands: CI may add platforms and feature shapes a laptop cannot run.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Both sides are judged by the commands they end up running, with `make`
# targets expanded, so a gate reached through another target still counts.
GATES = {
    "format": r"cargo fmt -p {crate} -- --check",
    "lint": r"cargo clippy -p {crate} .*-D warnings",
    "test": r"cargo test -p {crate}(\s|$)",
    "coverage policy": r"check_coverage_policy\.py \S+ crates/{crate}/coverage-policy\.json",
}
MAKE_TARGET = re.compile(r"^\s*(?:run:|-)?\s*make ([a-z][a-z0-9-]*)", re.MULTILINE)


def expand(target: str, root: Path = ROOT) -> str:
    """The commands `make target` would run, sub-makes included."""
    result = subprocess.run(
        ["make", "-n", target], cwd=root, capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise SystemExit(f"make -n {target} failed: {result.stderr.strip()}")
    return result.stdout


def gates_in(commands: str, crate: str) -> set[str]:
    return {
        name
        for name, pattern in GATES.items()
        if re.search(pattern.format(crate=re.escape(crate)), commands, re.MULTILINE)
    }


def missing_gates(crate: str, workflow: str, expand_target=expand) -> set[str]:
    """Gates `workflow` runs for `crate` that the crate's local target does not."""
    remote = workflow + "".join(expand_target(t) for t in MAKE_TARGET.findall(workflow))
    return gates_in(remote, crate) - gates_in(expand_target(f"{crate}-ci"), crate)


def main() -> int:
    makefile = (ROOT / "Makefile").read_text(encoding="utf-8")
    crates = re.findall(r"^(larql-[a-z-]+)-ci:", makefile, re.MULTILINE)
    checked = failed = 0
    for crate in crates:
        workflow = ROOT / ".github" / "workflows" / f"{crate}.yml"
        if not workflow.exists():
            continue
        checked += 1
        for gate in sorted(missing_gates(crate, workflow.read_text(encoding="utf-8"))):
            failed += 1
            print(f"make {crate}-ci has no {gate} step, and {workflow.name} runs one")
    if not checked:
        print("no crate has both a local gate and a workflow; the check found nothing to compare")
        return 1
    if failed:
        return 1
    print(f"local gates cover CI for {checked} crates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
