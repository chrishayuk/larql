"""GW-BREADCRUMB-2 stage 0: archive the qualification evidence.

Model-free. Packs the stage-0 output directory, the executables and their
sources, and the harness into one deterministic tar.gz with a sha256
checksum list; unpacks it into a fresh directory and checks every file
against the list; re-checks the stage-2 and stage-3 bindings. Reads no
outcome and changes no frozen file.

Usage: gwbreadcrumb2_stage0_archive.py OUT_DIR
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
import gwbreadcrumb2_stage0 as stage0  # noqa: E402

STAGE0 = ROOT / "output/gw-breadcrumb-2/stage0-01"
EXTRA = [
    "target/release/examples/gwbreadcrumb2_runner",
    "target/release/examples/gwbreadcrumb2_spotcheck",
    "crates/larql-demos/examples/inference/gwbreadcrumb2_runner.rs",
    "crates/larql-demos/examples/inference/gwbreadcrumb2_spotcheck.rs",
    "crates/larql-demos/Cargo.toml",
    "scripts/gwbreadcrumb2_stage0.py",
    "scripts/gwbreadcrumb2_stage0_archive.py",
]


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def members() -> list[str]:
    files = sorted(str(p.relative_to(ROOT)) for p in STAGE0.rglob("*") if p.is_file())
    return files + EXTRA


def main(argv: list[str]) -> int:
    out = Path(argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    names = members()
    data = {n: (ROOT / n).read_bytes() for n in names}
    sums = "".join(f"{sha_bytes(data[n])}  {n}\n" for n in names).encode()

    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tar:
        for n in names + ["SHA256SUMS"]:
            b = sums if n == "SHA256SUMS" else data[n]
            info = tarfile.TarInfo(n)
            info.size, info.mtime, info.mode = len(b), 0, 0o644
            info.uid = info.gid = 0
            info.uname = info.gname = ""
            tar.addfile(info, io.BytesIO(b))
    gz = gzip.compress(buf.getvalue(), mtime=0)
    archive, sumfile = out / "stage0-evidence.tar.gz", out / "stage0-evidence.SHA256SUMS"
    archive.write_bytes(gz)
    sumfile.write_bytes(sums)

    # Unpack into a fresh directory and check every file against the list.
    with tempfile.TemporaryDirectory() as d:
        with tarfile.open(archive) as tar:
            tar.extractall(d, filter="data")
        unpacked = Path(d)
        listed = [l.split("  ", 1) for l in (unpacked / "SHA256SUMS").read_text().splitlines()]
        bad = [n for h, n in listed if sha_bytes((unpacked / n).read_bytes()) != h]
        found = sorted(str(p.relative_to(unpacked)) for p in unpacked.rglob("*") if p.is_file())
        extra = sorted(set(found) - {n for _, n in listed} - {"SHA256SUMS"})
    bindings = stage0.check_bindings()
    qual = json.loads((STAGE0 / "qualification.json").read_text())
    report = {
        "schema": "larql.gwbreadcrumb2.stage0_archive.v1",
        "archive_sha256": "sha256:" + sha_bytes(gz),
        "checksum_list_sha256": "sha256:" + sha_bytes(sums),
        "files": len(names),
        "unpack_mismatches": bad,
        "unpack_unlisted": extra,
        "qualification_sha256": "sha256:" + sha_bytes(data["output/gw-breadcrumb-2/stage0-01/qualification.json"]),
        "qualification_status": qual["status"],
        "runner_binary_matches_record": "sha256:" + sha_bytes(data[EXTRA[0]]) == qual["runner_sha256"],
        "bindings": bindings,
    }
    ok = (not bad and not extra and report["runner_binary_matches_record"]
          and all(bindings.values()))
    report["ok"] = ok
    (out / "archive-report.json").write_text(json.dumps(report, indent=1, sort_keys=True) + "\n")
    print(json.dumps(report, indent=1, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
