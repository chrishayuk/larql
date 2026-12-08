"""GW-BREADCRUMB-2: archive the seal/admission qualification evidence (attempts 01, 02, 03).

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
import gwbreadcrumb2_seal_qualify as sq  # noqa: E402
import gwbreadcrumb2_stage0 as stage0  # noqa: E402

QUAL = ROOT / "output/gw-breadcrumb-2/seal-qual-03"
ATTEMPTS = [ROOT / "output/gw-breadcrumb-2/seal-qual-01", ROOT / "output/gw-breadcrumb-2/seal-qual-02"]
EXTRA = [
    "target/release/examples/gwbreadcrumb2_seal",
    "crates/larql-demos/examples/inference/gwbreadcrumb2_seal.rs",
    "crates/larql-demos/Cargo.toml",
    "scripts/gwbreadcrumb2_pipeline.py",
    "scripts/gwbreadcrumb2_seal_qualify.py",
    "scripts/gwbreadcrumb2_seal_archive.py",
    "output/gw-breadcrumb-2/seal-qual-01.log",
    "output/gw-breadcrumb-2/seal-qual-02.log",
    "output/gw-breadcrumb-2/seal-qual-03.log",
]


def h(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def main(argv: list[str]) -> int:
    out = Path(argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    names = sorted(str(p.relative_to(ROOT)) for d in [*ATTEMPTS, QUAL] for p in d.rglob("*") if p.is_file()) + EXTRA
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
    archive = out / "seal-qual-evidence.tar.gz"
    archive.write_bytes(gz)
    (out / "seal-qual-evidence.SHA256SUMS").write_bytes(sums)
    with tempfile.TemporaryDirectory() as d:
        with tarfile.open(archive) as tar:
            tar.extractall(d, filter="data")
        u = Path(d)
        listed = [l.split("  ", 1) for l in (u / "SHA256SUMS").read_text().splitlines()]
        bad = [n for s, n in listed if h((u / n).read_bytes()) != s]
        found = sorted(str(p.relative_to(u)) for p in u.rglob("*") if p.is_file())
        extra = sorted(set(found) - {n for _, n in listed} - {"SHA256SUMS"})
    q = json.loads((QUAL / "qualification.json").read_text())
    bindings, executables = stage0.check_bindings(), sq.verify()
    report = {
        "schema": "larql.gwbreadcrumb2.seal_archive.v1",
        "evidence_status": "QUALIFICATION EVIDENCE ONLY - not development or confirmation results",
        "archive_sha256": "sha256:" + h(gz), "checksum_list_sha256": "sha256:" + h(sums),
        "files": len(names), "unpack_mismatches": bad, "unpack_unlisted": extra,
        "qualification_sha256": "sha256:" + h(data[str((QUAL / "qualification.json").relative_to(ROOT))]),
        "qualification_status": q["status"],
        "seal_binary_matches_record": "sha256:" + h(data[EXTRA[0]]) == q["seal_executable_sha256"],
        "bindings": bindings, "stage0_executables": executables,
    }
    report["ok"] = (not bad and not extra and report["seal_binary_matches_record"]
                    and all(bindings.values()) and all(executables.values()))
    (out / "archive-report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
