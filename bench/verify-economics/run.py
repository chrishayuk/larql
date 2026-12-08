#!/usr/bin/env python3
"""Run a provenance-recorded replay after a real peer-exclusivity handshake."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import subprocess

from build import HERE, provenance, sha256
from report import render


def power():
    text = subprocess.check_output(["pmset", "-g", "batt"], text=True)
    full_ac = "'AC Power'" in text and bool(re.search(r"\b100%;\s*charged;", text))
    return {"at": datetime.now(timezone.utc).isoformat(), "full_ac": full_ac, "raw": text}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--container", required=True, type=Path)
    parser.add_argument("--tokens", required=True, type=Path)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--exclusive-note", required=True,
                        help="record who confirmed all other sessions will stay off the GPU")
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--format", choices=["nvfp4", "f16", "mxfp4"], default="nvfp4")
    args = parser.parse_args()
    if not args.exclusive_note.strip():
        parser.error("a real peer handshake must be recorded")
    record = json.loads((HERE / ".build/provenance.json").read_text())
    binary = Path(record["binary"])
    if record["binary_sha256"] != sha256(binary) or record["probe_sha256"] != sha256(HERE / "probe.rs"):
        raise SystemExit("binary/probe changed since build; rebuild")
    runtime = Path(record["runtime"]["root"])
    if record["runtime"]["source_sha256"] != provenance(runtime)["source_sha256"]:
        raise SystemExit("runtime changed since build; rebuild")
    # All overrides affect reproducibility; reject ablations and record the rest.
    overrides = {k: v for k, v in os.environ.items() if k.startswith("LARQL_")}
    if any(k.startswith(("LARQL_ABLATE", "LARQL_SKIP")) for k in overrides):
        raise SystemExit("remove ablation overrides before measurement")
    power_samples = [power()]
    if not power_samples[0]["full_ac"]:
        raise SystemExit("measurement requires AC power and a fully charged battery")
    args.output.mkdir(parents=True, exist_ok=False)
    tokens = args.output / "tokens.json"
    tokens.write_bytes(args.tokens.read_bytes())
    container = args.container.resolve()
    command = [str(binary), "--container", str(container), "--tokens", str(tokens.resolve()),
               "--depth", str(args.depth), "--samples", str(args.samples),
               "--rounds", str(args.rounds), "--format", args.format]
    stat = container.stat()
    record.update({"command": command, "exclusive_note": args.exclusive_note,
                   "overrides": overrides, "tokens_sha256": sha256(tokens),
                   "container": {"path": str(container), "size": stat.st_size,
                                 "mtime_ns": stat.st_mtime_ns},
                   "power_samples": power_samples, "exit_code": None,
                   "note": "container stat is not a payload digest; runtime metadata records its declared model"})
    manifest = args.output / "run.json"
    def save():
        manifest.write_text(json.dumps(record, indent=2) + "\n")
    save()
    with (args.output / "stderr.log").open("w") as err, \
            (args.output / "stdout.log").open("w") as raw, \
            (args.output / "measurements.jsonl").open("w") as data:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=err, text=True) as process:
            try:
                for line in process.stdout:
                    raw.write(line)
                    raw.flush()
                    if not line.startswith("{"):
                        continue
                    item = json.loads(line)
                    data.write(line)
                    data.flush()
                    power_samples.append(power())
                    save()
                    print(f"{item['kind']}: depth={args.depth}, rows={item.get('rows', '-')}, "
                          f"round={item.get('round', '-')}", flush=True)
                    if not power_samples[-1]["full_ac"]:
                        process.terminate()
                        raise RuntimeError("power condition changed; run is invalid")
                record["exit_code"] = process.wait()
            except BaseException:
                process.terminate()
                process.wait()
                record["exit_code"] = process.returncode
                raise
            finally:
                save()
    if record["exit_code"] != 0:
        raise SystemExit(f"probe failed ({record['exit_code']}); inspect {args.output / 'stderr.log'}")
    (args.output / "report.md").write_text(render(args.output / "measurements.jsonl"))
    print(args.output / "report.md")


if __name__ == "__main__":
    main()
