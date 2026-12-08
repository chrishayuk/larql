"""GW-BREADCRUMB-2: archive the development run (DEVELOPMENT evidence).

Model-free. A deterministic tar.gz of the whole run directory (plan, seal,
seal evidence, runner output and manifest, live run log, integrity record,
spot check, report), the orchestrator, the pipeline module, Cargo.toml and
this script, with a sha256 list. It is split into parts under the registry's
upload limit; the parts are re-joined, unpacked into a fresh directory and
checked file by file. Bindings are re-checked.

Usage: gwbreadcrumb2_dev_archive.py RUN_DIR OUT_DIR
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
import gwbreadcrumb2_dev_run as devrun  # noqa: E402

PART = 18 * 1024 * 1024
EXTRA = [
    "scripts/gwbreadcrumb2_dev_run.py",
    "scripts/gwbreadcrumb2_pipeline.py",
    "scripts/gwbreadcrumb2_dev_archive.py",
    "crates/larql-demos/Cargo.toml",
]


def h(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main(argv):
    run_dir, out = (ROOT / argv[1]).resolve(), (ROOT / argv[2]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    logs = sorted(str(p.relative_to(ROOT)) for p in run_dir.parent.glob(f"{run_dir.name}*.log"))
    names = sorted(str(p.relative_to(ROOT)) for p in run_dir.rglob("*") if p.is_file()) + logs + EXTRA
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
    parts = []
    for i in range(0, len(gz), PART):
        p = out / f"dev-evidence.tar.gz.part{len(parts):02d}"
        p.write_bytes(gz[i:i + PART])
        parts.append({"file": p.name, "sha256": "sha256:" + h(gz[i:i + PART]), "bytes": len(gz[i:i + PART])})
    (out / "dev-evidence.SHA256SUMS").write_bytes(sums)
    joined = b"".join((out / p["file"]).read_bytes() for p in parts)
    with tempfile.TemporaryDirectory() as d:
        with tarfile.open(fileobj=io.BytesIO(joined), mode="r:gz") as tar:
            tar.extractall(d, filter="data")
        u = Path(d)
        listed = [l.split("  ", 1) for l in (u / "SHA256SUMS").read_text().splitlines()]
        bad = [n for s, n in listed if h((u / n).read_bytes()) != s]
        found = sorted(str(p.relative_to(u)) for p in u.rglob("*") if p.is_file())
        extra = sorted(set(found) - {n for _, n in listed} - {"SHA256SUMS"})
    checks = devrun.verify()
    report = {
        "schema": "larql.gwbreadcrumb2.dev_archive.v1",
        "evidence_status": "DEVELOPMENT EVIDENCE (descriptive) - not qualification, not confirmation",
        "archive_sha256": "sha256:" + h(gz), "rejoined_equals_archive": h(joined) == h(gz),
        "parts": parts, "checksum_list_sha256": "sha256:" + h(sums), "files": len(names),
        "unpack_mismatches": bad, "unpack_unlisted": extra, "bindings": checks,
    }
    report["ok"] = (not bad and not extra and report["rejoined_equals_archive"] and all(checks.values()))
    (out / "archive-report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "bindings"}, indent=1))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
