#!/usr/bin/env python3
"""Run the documented examples (README, getting started) against a larql binary, each one checked on its own.

The manifest (scripts/doc_examples.json) declares, for each example:
- where it is documented;
- the model it needs, with a pinned revision;
- the backend configuration;
- the argv to run;
- the expected results.

Each example runs in its own process. An LQL example runs with `--json`, so every statement has its own record,
and a statement that fails is a failure of the example even when later statements succeed.
Expectations are checked against the JSON data at full precision where it carries the number, or against the
printed line otherwise, with an explicit tolerance. One failure never hides another: every example and every
expectation is evaluated and reported.

    python3 scripts/doc_examples.py --larql target/release/larql --workdir <dir> [--only ID ...] [--report out.jsonl]

The model-backed examples download weights. This is a release instrument, not a CI test; the checking logic is
unit-tested in scripts/test_doc_examples.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

MANIFEST = Path(__file__).with_name("doc_examples.json")
DEFAULT_TIMEOUT_S = 900
ENCODED_CACHE_ENV = "LARQL_ENCODED_CACHE"  # where `larql` keeps encoded snapshots; default below
DEFAULT_ENCODED_CACHE = Path.home() / ".cache" / "larql" / "encoded"
UNDECLARED_COMMIT = "commit undeclared"


def snapshot_dir(model: dict) -> Path:
    """The encoded snapshot a pinned model resolves to: `models--<org>--<name>/snapshots/<revision>`.
    An example that names it in its argv attests its model identity by what it ran, not by another example."""
    org, name = model["hf_repo"].split("/", 1)
    root = Path(os.environ.get(ENCODED_CACHE_ENV, DEFAULT_ENCODED_CACHE))
    return root / f"models--{org}--{name}" / "snapshots" / model["revision"]


def json_path(value, path: str):
    """Follow a dotted path with integer list indices (`runs.0.top.0.logprob`)."""
    for part in path.split("."):
        if isinstance(value, list):
            value = value[int(part)]
        elif isinstance(value, dict):
            value = value[part]
        else:
            raise KeyError(path)
    return value


def records_of(stdout: str) -> list[dict]:
    """The JSON records `larql lql --json` prints, one per line; non-JSON lines are not records."""
    out = []
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            out.append(json.loads(line))
    return out


def text_of(record: dict) -> str:
    return "\n".join(record.get("lines") or [])


def check_expectation(exp: dict, records: list[dict], stdout: str) -> tuple[bool, str]:
    """Evaluate one expectation. Returns (passed, description)."""
    where = exp.get("statement")
    if where is not None:
        if where >= len(records):
            return False, f"statement {where}: no record (only {len(records)})"
        rec = records[where]
        text = text_of(rec)
    else:
        rec, text = None, stdout
    label = f"statement {where}" if where is not None else "output"
    if "path" in exp:
        if rec is None or rec.get("data") is None:
            return False, f"{label}: no data for path {exp['path']}"
        try:
            got = json_path(rec["data"], exp["path"])
        except (KeyError, IndexError, ValueError):
            return False, f"{label}: path {exp['path']} absent"
        return compare(exp, got, f"{label} {exp['path']}")
    if "regex" in exp:
        m = re.search(exp["regex"], text, re.M)
        if not m:
            return False, f"{label}: /{exp['regex']}/ not found"
        if "value" not in exp:
            return True, f"{label}: /{exp['regex']}/ found"
        return compare(exp, m.group(1), f"{label} /{exp['regex']}/")
    if "contains" in exp:
        ok = exp["contains"] in text
        return ok, f"{label}: {'contains' if ok else 'missing'} {exp['contains']!r}"
    return False, f"unknown expectation {exp}"


def compare(exp: dict, got, label: str) -> tuple[bool, str]:
    want = exp["value"]
    if isinstance(want, (int, float)) and not isinstance(want, bool):
        try:
            g = float(got)
        except (TypeError, ValueError):
            return False, f"{label}: {got!r} is not a number"
        tol = exp.get("tol", 0.0)
        ok = abs(g - want) <= tol
        return ok, f"{label}: {g} vs {want} ±{tol}"
    ok = got == want
    return ok, f"{label}: {got!r} vs {want!r}"


def evaluate(example: dict, returncode: int, stdout: str) -> dict:
    """Judge one finished example. Every check is reported; the example passes only if all pass."""
    checks = []
    records = records_of(stdout) if example.get("lql_json") else []
    checks.append((returncode == 0, f"exit status {returncode}"))
    if example.get("lql_json"):
        n_expected = example.get("statements")
        if n_expected is not None:
            checks.append((len(records) == n_expected, f"{len(records)} records, {n_expected} statements"))
        for i, rec in enumerate(records):
            ok = rec.get("ok") is True
            checks.append((ok, f"statement {i} ok" if ok else f"statement {i} FAILED: {rec.get('error')}"))
    model = example.get("model") or {}
    # Identity and configuration lines: a JSON run carries them inside its records' printed lines.
    said = "\n".join(text_of(r) for r in records) if example.get("lql_json") else stdout
    if model.get("pinned_path") is not None:
        checks.append((model["pinned_path"], "model pinned by path to its revision's snapshot"
                       if model["pinned_path"] else "pinned snapshot is not on this machine"))
    if model.get("container_preexisted"):
        checks.append((False, f"{model['container']} existed before this example wrote it: its digest would not be "
                              f"this run's output (use a fresh --workdir)"))
    if model.get("container_sha256") is not None:
        got = model.get("container_actual")
        checks.append((got == model["container_sha256"], f"{model['container']} index.json sha256 {got} vs pinned"))
    if example.get("backend_regex"):
        m = re.search(example["backend_regex"], said, re.M)
        checks.append((m is not None, f"backend /{example['backend_regex']}/ {'reported' if m else 'NOT reported'}"))
    else:
        checks.append((False, "no backend check declared"))
    if not model.get("identity_regex") and model.get("pinned_path") is None and model.get("container_sha256") is None:
        checks.append((False, "no model identity check declared"))
    if model.get("identity_regex"):
        m = re.search(model["identity_regex"], said)
        got = m.group(1) if m else None
        checks.append((got == model.get("revision"), f"model revision {got} vs pinned {model.get('revision')}"))
    for exp in example.get("expect", []):
        checks.append(check_expectation(exp, records, stdout))
    return {"id": example["id"], "passed": all(ok for ok, _ in checks),
            "checks": [{"ok": ok, "what": what} for ok, what in checks]}


def writes_container(argv: list, container: str) -> bool:
    """True when the example's command writes the container (it is the value of --output)."""
    return any(a == "--output" and i + 1 < len(argv) and argv[i + 1] == container for i, a in enumerate(argv))


def container_digest(path: Path):
    idx = path / "index.json"
    return hashlib.sha256(idx.read_bytes()).hexdigest() if idx.is_file() else None


def run_example(example: dict, larql: str, workdir: Path) -> dict:
    example = dict(example, model=dict(example.get("model") or {}))
    argv = []
    for a in example["argv"]:
        if a == "{larql}":
            a = larql
        elif a == "{model_path}":
            snap = snapshot_dir(example["model"])
            example["model"]["pinned_path"] = snap.is_dir()
            a = str(snap)
        argv.append(a)
    container = example["model"].get("container")
    if container and writes_container(example["argv"], container):
        example["model"]["container_preexisted"] = (workdir / container).exists()
    env = dict(os.environ, **example.get("env", {}))
    try:
        p = subprocess.run(argv, cwd=workdir, env=env, capture_output=True, text=True,
                           timeout=example.get("timeout_s", DEFAULT_TIMEOUT_S))
        rc, out, err = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc, out, err = -1, e.stdout or "", f"timed out after {e.timeout}s"
    if container:  # digest what the run produced or read, so it is hashed after the command, never before
        example["model"]["container_actual"] = container_digest(workdir / container)
    (workdir / "logs").mkdir(exist_ok=True)
    (workdir / "logs" / f"{example['id']}.out").write_text(out)
    (workdir / "logs" / f"{example['id']}.err").write_text(err if isinstance(err, str) else err.decode())
    out = out if isinstance(out, str) else out.decode()
    err = err if isinstance(err, str) else err.decode()
    # A JSON example is judged on its records (stdout); any other example on everything it printed, since
    # some commands report on stderr.
    result = evaluate(example, rc, out if example.get("lql_json") else out + "\n" + err)
    result.update(doc=example.get("doc"), backend=example.get("backend"), model=example.get("model", {}).get("ref"))
    return result


def binary_problem(version: str, commit: str | None, allow_undeclared: bool) -> str | None:
    """Why this binary cannot be qualified, or None. Its version line must declare the commit it was built from."""
    if UNDECLARED_COMMIT in version and not allow_undeclared:
        return "the binary does not declare its build commit (build with LARQL_BUILD_COMMIT set)"
    if commit and f"commit {commit}" not in version:
        m = re.search(r"commit ([0-9a-f]+)", version)
        if not (m and m.group(1).startswith(commit) or (m and commit.startswith(m.group(1)))):
            return f"the binary declares a different commit than {commit}"
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--larql", required=True)
    ap.add_argument("--workdir", required=True, type=Path)
    ap.add_argument("--manifest", type=Path, default=MANIFEST)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--report", type=Path)
    ap.add_argument("--commit", help="the build commit the binary must declare (full or prefix)")
    ap.add_argument("--allow-undeclared-commit", action="store_true",
                    help="development only: accept a binary that does not declare its commit")
    a = ap.parse_args(argv)
    examples = json.loads(a.manifest.read_text())["examples"]
    if a.only:
        examples = [e for e in examples if e["id"] in a.only]
    if not examples:
        print("no examples selected: a qualification run must check at least one")
        return 1
    a.workdir.mkdir(parents=True, exist_ok=True)
    version = subprocess.run([a.larql, "--version"], capture_output=True, text=True).stdout.strip()
    problem = binary_problem(version, a.commit, a.allow_undeclared_commit)
    if problem:
        print(f"{version}: {problem}")
        return 1
    results = []
    for ex in examples:
        r = run_example(ex, a.larql, a.workdir)
        results.append(r)
        print(f"{'PASS' if r['passed'] else 'FAIL'}  {r['id']}")
        for c in r["checks"]:
            if not c["ok"]:
                print(f"      x {c['what']}")
    failed = [r["id"] for r in results if not r["passed"]]
    print(f"\n{version}: {len(results) - len(failed)}/{len(results)} examples passed" +
          (f"; failed: {', '.join(failed)}" if failed else ""))
    if a.report:
        with a.report.open("w") as f:
            f.write(json.dumps({"larql": version}) + "\n")
            for r in results:
                f.write(json.dumps(r) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
