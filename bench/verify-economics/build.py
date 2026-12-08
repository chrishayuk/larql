#!/usr/bin/env python3
"""Build the probe against a selected checkout, without editing that checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tomllib

HERE = Path(__file__).resolve().parent


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def provenance(runtime):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(runtime), *args])

    # Include dirty and untracked Rust/MSL/Cargo sources, not previous results.
    paths = git("ls-files", "--cached", "--others", "--exclude-standard", "-z").split(b"\0")
    digest = hashlib.sha256()
    for name in sorted(set(paths)):
        if not name:
            continue
        path = runtime / name.decode()
        if path.is_file() and (path.suffix in {".rs", ".metal"} or path.name in {
            "Cargo.toml", "Cargo.lock", "rust-toolchain.toml"
        }):
            digest.update(name + b"\0" + bytes.fromhex(sha256(path)))
    return {"root": str(runtime), "head": git("rev-parse", "HEAD").decode().strip(),
            "source_sha256": digest.hexdigest(),
            "status": git("status", "--short").decode()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-root", type=Path, required=True,
                        help="checkout with public metal_lowered::LoweredSession and routed VERIFY-N")
    args = parser.parse_args()
    runtime = args.runtime_root.resolve()
    build = HERE / ".build"
    build.mkdir(exist_ok=True)
    deps = []
    for crate in ("larql-inference", "larql-vindex", "larql-compute-metal"):
        path = json.dumps(str(runtime / "crates" / crate))
        features = ', features = ["gpu"]' if crate != "larql-compute-metal" else ""
        deps.append(f'{crate} = {{ path = {path}{features} }}')
    profile = tomllib.loads((runtime / "Cargo.toml").read_text())["profile"]["release"]
    # Reproduce the runtime's release settings; this probe owns its workspace.
    profile_text = "\n".join(f"{key} = {json.dumps(value)}" for key, value in profile.items())
    manifest = f'''[package]
name = "verify-economics"
version = "0.1.0"
edition = "2021"
[workspace]
[[bin]]
name = "verify-economics"
path = {json.dumps(str(HERE / "probe.rs"))}
[dependencies]
{chr(10).join(deps)}
clap = {{ version = "4", features = ["derive"] }}
serde_json = "1"
[profile.release]
{profile_text}
'''
    (build / "Cargo.toml").write_text(manifest)
    shutil.copy2(runtime / "rust-toolchain.toml", build / "rust-toolchain.toml")
    shutil.copy2(runtime / "Cargo.lock", build / "Cargo.lock")
    before = provenance(runtime)
    probe_before = sha256(HERE / "probe.rs")
    subprocess.run(["cargo", "build", "--release", "--offline", "--manifest-path",
                    str(build / "Cargo.toml")], cwd=runtime, check=True)
    after = provenance(runtime)
    if (before["source_sha256"] != after["source_sha256"]
            or probe_before != sha256(HERE / "probe.rs")):
        raise SystemExit("Runtime or probe sources changed during build; rebuild before measuring")
    binary = build / "target/release/verify-economics"
    record = {"runtime": after, "probe_sha256": sha256(HERE / "probe.rs"),
              "binary_sha256": sha256(binary), "binary": str(binary),
              "rustc": subprocess.check_output(["rustc", "--version"], cwd=runtime).decode().strip()}
    (build / "provenance.json").write_text(json.dumps(record, indent=2) + "\n")
    print(binary)


if __name__ == "__main__":
    main()
