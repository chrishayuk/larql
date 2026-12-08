"""GW-BREADCRUMB-2: archive the stage-0 v2 (runner/spot-checker) requalification evidence.

Model-free. Same procedure as gwbreadcrumb2_stage0_archive.py: a
deterministic tar.gz of the qualification directory, the executable and its
source, Cargo.toml, the harness and this script, with a sha256 list; unpacked
into a fresh directory and checked file by file; the stage-2/3 bindings and
the stage-0 executables re-checked. Reads no outcome.

Usage: gwbreadcrumb2_baseline_archive.py OUT_DIR
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gwbreadcrumb2_baseline_qualify as bq  # noqa: E402
import gwbreadcrumb2_dev as dev  # noqa: E402
import gwbreadcrumb2_stage0 as stage0  # noqa: E402

QUAL = ROOT / "output/gw-breadcrumb-2/stage0-v2-01"
EXTRA = [
    "target/release/examples/gwbreadcrumb2_runner_v2",
    "target/release/examples/gwbreadcrumb2_spotcheck_v2",
    "crates/larql-demos/examples/inference/gwbreadcrumb2_runner_v2.rs",
    "crates/larql-demos/examples/inference/gwbreadcrumb2_spotcheck_v2.rs",
    "scripts/gwbreadcrumb2_stage0_v2.py",
    "scripts/gwbreadcrumb2_dev.py",
    "crates/larql-demos/Cargo.toml",
    "output/gw-breadcrumb-2/dev-01/cohort.json",
    "output/gw-breadcrumb-2/dev-01/eligibility.jsonl",
    "output/gw-breadcrumb-2/dev-01/eligibility-summary.json",
    "scripts/gwbreadcrumb2_stage0_v2_archive.py",
    "output/gw-breadcrumb-2/stage0-v2-01.log",
]


def h(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main(argv: list[str]) -> int:
    out = Path(argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    names = sorted(str(p.relative_to(ROOT)) for p in QUAL.rglob("*") if p.is_file()) + EXTRA
    data = {n: (ROOT / n).read_bytes() for n in names}
    sums = "".join(f"{h(data[n])}  {n}\n" for n in names).encode()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for n in names + ["SHA256SUMS"]:
            b = sums if n == "SHA256SUMS" else data[n]
            info = tarfile.TarInfo(n)
            info.size, info.mtime, info.mode, info.uid, info.gid = len(b), 0, 0o644, 0, 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(b))
    gz = gzip.compress(buf.getvalue(), mtime=0)
    archive = out / "stage0-v2-evidence.tar.gz"
    archive.write_bytes(gz)
    (out / "stage0-v2-evidence.SHA256SUMS").write_bytes(sums)
    with tempfile.TemporaryDirectory() as d:
        with tarfile.open(archive) as tar:
            tar.extractall(d, filter="data")
        u = Path(d)
        listed = [l.split("  ", 1) for l in (u / "SHA256SUMS").read_text().splitlines()]
        bad = [n for s, n in listed if h((u / n).read_bytes()) != s]
        found = sorted(str(p.relative_to(u)) for p in u.rglob("*") if p.is_file())
        extra = sorted(set(found) - {n for _, n in listed} - {"SHA256SUMS"})
    q = json.loads((QUAL / "qualification.json").read_text())
    bindings, executables = stage0.check_bindings(), dev.verify()
    report = {
        "schema": "larql.gwbreadcrumb2.stage0_v2_archive.v1",
        "evidence_status": "QUALIFICATION EVIDENCE ONLY - not development or confirmation results",
        "archive_sha256": "sha256:" + h(gz), "checksum_list_sha256": "sha256:" + h(sums),
        "files": len(names), "unpack_mismatches": bad, "unpack_unlisted": extra,
        "qualification_sha256": "sha256:" + h(data[str((QUAL / "qualification.json").relative_to(ROOT))]),
        "qualification_status": q["status"],
        "runner_binary_matches_record": "sha256:" + h(data[EXTRA[0]]) == q["runner_sha256"] and "sha256:" + h(data[EXTRA[1]]) == q["spotcheck_sha256"],
        "bindings": bindings, "stage0_executables": executables,
    }
    report["ok"] = (not bad and not extra and report["runner_binary_matches_record"]
                    and all(bindings.values()) and all(executables.values()))
    (out / "archive-report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
