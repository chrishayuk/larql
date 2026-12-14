"""Version-line rules of scripts/release-smoke.sh, run against stub archives.

`release-smoke.sh archive` is the step that stands between a tag's build and its publication. v0.6.0 failed it
because the script still wanted `larql <version>` once `larql --version` began to name its commit (#950). These
cases fix what it accepts and what it refuses, so a later edit can neither make it reject a correct release again
nor make it accept a wrong one.

Each case writes a stub `larql` and `larql-server` that print a given `--version` line, packs them the way
release.yml does (`larql-<target>/` in `larql-<target>.tar.gz`), and runs the real script on it.

Run: python3 -I -m unittest discover -s scripts -p test_release_smoke.py
"""
import os
import platform
import shutil
import subprocess
import tarfile
import tempfile
import unittest

SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "release-smoke.sh")
COMMIT = "e6191ca7ee5715602a83c577a9f7ffea57242310"
TAG, VERSION = "v0.6.0", "0.6.0"

# The script's own host_target(), for the hosts it publishes binaries for. Windows archives are .zip with .exe
# stubs, which these shell stubs cannot stand in for.
TARGETS = {("Darwin", "arm64"): "aarch64-apple-darwin", ("Linux", "x86_64"): "x86_64-unknown-linux-gnu"}
TARGET = TARGETS.get((platform.system(), platform.machine()))
OTHER_TARGET = "x86_64-pc-windows-msvc"

STUB = '#!/bin/sh\ncase "$1" in --version) printf "%s\\n" "{line}";; *) exit 0;; esac\n'


def line(commit=COMMIT, target=None, version=VERSION, tail=""):
    return f"larql {version} (commit {commit}, {target or TARGET}){tail}"


@unittest.skipUnless(TARGET and shutil.which("bash"), "release-smoke.sh publishes no Unix binary for this host")
class VersionLine(unittest.TestCase):
    def run_archive(self, larql_line, server_line=f"larql-server {VERSION}", expect_commit=None):
        """Exit status of `release-smoke.sh archive` on a stub archive."""
        with tempfile.TemporaryDirectory() as d:
            pkg = os.path.join(d, "pkg", f"larql-{TARGET}")
            os.makedirs(pkg)
            for name, text in (("larql", larql_line), ("larql-server", server_line)):
                path = os.path.join(pkg, name)
                with open(path, "w") as fh:
                    fh.write(STUB.format(line=text))
                os.chmod(path, 0o755)
            dist = os.path.join(d, "dist")
            os.makedirs(dist)
            with tarfile.open(os.path.join(dist, f"larql-{TARGET}.tar.gz"), "w:gz") as tar:
                tar.add(pkg, arcname=f"larql-{TARGET}")
            env = {k: v for k, v in os.environ.items() if k != "LARQL_SMOKE_EXPECT_COMMIT"}
            if expect_commit is not None:
                env["LARQL_SMOKE_EXPECT_COMMIT"] = expect_commit
            r = subprocess.run(["bash", SCRIPT, "archive", TAG, dist, os.path.join(d, "work")], env=env,
                               capture_output=True, text=True)
            return r.returncode, r.stdout + r.stderr

    def assertAccepted(self, *a, **k):
        code, out = self.run_archive(*a, **k)
        self.assertEqual(code, 0, out)

    def assertRefused(self, *a, **k):
        code, out = self.run_archive(*a, **k)
        self.assertNotEqual(code, 0, out)
        self.assertIn("--version printed", out)

    # Accepted.
    def test_commit_line_with_the_expected_commit(self):
        self.assertAccepted(line(), expect_commit=COMMIT)

    def test_commit_line_without_an_expectation(self):
        self.assertAccepted(line())

    def test_plain_line_without_an_expectation(self):
        self.assertAccepted(f"larql {VERSION}")

    # Refused.
    def test_plain_larql_line_while_a_commit_is_expected(self):
        self.assertRefused(f"larql {VERSION}", expect_commit=COMMIT)

    def test_another_commit(self):
        self.assertRefused(line(commit="0" * 40), expect_commit=COMMIT)

    def test_undeclared_commit(self):
        self.assertRefused(line(commit="undeclared"), expect_commit=COMMIT)

    def test_another_target(self):
        self.assertRefused(line(target=OTHER_TARGET), expect_commit=COMMIT)

    def test_another_target_without_an_expectation(self):
        self.assertRefused(line(target=OTHER_TARGET))

    def test_another_version(self):
        self.assertRefused(line(version="0.5.0"), expect_commit=COMMIT)

    def test_trailing_text(self):
        self.assertRefused(line(tail=" extra"), expect_commit=COMMIT)

    def test_server_reports_another_version(self):
        self.assertRefused(line(), server_line="larql-server 0.5.0", expect_commit=COMMIT)


if __name__ == "__main__":
    unittest.main()
