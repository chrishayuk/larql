"""How a container directory is read (`container_files.file_digests`), as the ledger, pack and residency contracts
read it.

The rule: a regular file is read where it is, and a symlink is refused, except in a Hugging Face snapshot
(`<cache>/models--<org>--<name>/snapshots/<revision>`, beside a real `blobs/`). There a link is followed only straight to
a regular file directly inside that repository's `blobs/`: any other symlink met on the way, a directory component
included, is refused. Every file is opened once and hashed from that descriptor, and everything the verdict reads comes
from the same descriptor, so a link repointed or a file replaced after the digest cannot change what is judged.

Every symlink here is made at test time in a temporary directory: none is committed.
"""

import errno
import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from refcheck import container as C  # noqa: E402

from larql_contract_verifier import cli  # noqa: E402
from larql_contract_verifier.contracts import container_files as CF  # noqa: E402
from larql_contract_verifier.contracts import execution_residency as R  # noqa: E402
from larql_contract_verifier.contracts import q8_0_pack as P  # noqa: E402
from larql_contract_verifier.contracts import weight_patches_v4 as W  # noqa: E402

BASE = os.path.join(ROOT, "conformance", "structured_patch", "base")
COMPILED = os.path.join(ROOT, "conformance", "weight_patches_v4", "low_rank_k2", "compiled")
REPO = "models--larql--fixture"
REVISION = "91c35bfa9cd2c6d1dcad65b46f60a58eabb9cc1f"
SAT, CNE = "satisfied", "could_not_evaluate"
EDITED = "segments/target.decoder_stack.bin"


def hf_snapshot(source: str, cache: str, repo: str = REPO, revision: str = REVISION) -> str:
    """`source` laid out as the Hugging Face cache lays out a download: every file of `<repo>/snapshots/<revision>/`
    a relative symlink to `../../blobs/<sha256>` (one more `../` per directory level). Returns the snapshot."""
    blobs = os.path.join(cache, repo, "blobs")
    snapshot = os.path.join(cache, repo, "snapshots", revision)
    os.makedirs(blobs, exist_ok=True)
    for dirpath, _, filenames in os.walk(source):
        rel_dir = os.path.relpath(dirpath, source)
        os.makedirs(os.path.join(snapshot, rel_dir), exist_ok=True)
        for name in filenames:
            blob = W.sha256_file(os.path.join(dirpath, name))
            shutil.copyfile(os.path.join(dirpath, name), os.path.join(blobs, blob))
            link = os.path.normpath(os.path.join(snapshot, rel_dir, name))
            os.symlink(os.path.relpath(os.path.join(blobs, blob), os.path.dirname(link)), link)
    return snapshot


def count_files(root: str) -> int:
    return sum(len(f) for _, _, f in os.walk(root))


def without_resolution(out: dict) -> dict:
    """An answer with the parts that name where its inputs are removed: the paths given, the measurements and fields
    that say where the files were read, and the code digest."""
    out = dict(out)
    for side in ("base", "container"):
        if side in out:
            out[side] = {k: v for k, v in out[side].items() if k not in ("path", "resolution")}
    out["measurements"] = [m for m in out["measurements"] if m["name"] not in W.FILES_READ.values()]
    return out


def tampered(path: str, dest: str) -> str:
    """A copy of the segment `path` at `dest` with one payload byte changed: its digest no longer matches the index."""
    with open(path, "rb") as f:
        data = bytearray(f.read())
    data[-1] ^= 0xFF
    with open(dest, "wb") as f:
        f.write(data)
    return dest


def ledger(base: str, container: str) -> dict:
    """The ledger contract's own answer, without the command's post-run digest check."""
    return W.evaluate({"base": {"path": base, "sha256": None}, "container": {"path": container, "sha256": None}},
                      base, container)


class Fixture(unittest.TestCase):
    def setUp(self):
        self.work = os.path.realpath(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.work)

    def tree(self, name: str = "c") -> str:
        """A small ordinary container directory: two regular files, one in a subdirectory."""
        root = os.path.join(self.work, name)
        os.makedirs(os.path.join(root, "segments"))
        for rel, data in (("index.json", b"{}"), ("segments/a.bin", b"abc")):
            with open(os.path.join(root, rel), "wb") as f:
                f.write(data)
        return root

    def snapshot(self, source: str | None = None) -> str:
        return hf_snapshot(source or self.tree("src"), os.path.join(self.work, "hub"))

    @property
    def blobs(self) -> str:
        return os.path.join(self.work, "hub", REPO, "blobs")

    def digests(self, root: str) -> CF.ContainerFiles:
        files = CF.file_digests(root)
        self.addCleanup(files.close)
        return files

    def refused(self, root: str, *needles: str) -> str:
        with self.assertRaises(W.CannotEvaluate) as cm:
            CF.file_digests(root)
        reason = str(cm.exception)
        for needle in needles:
            self.assertIn(needle, reason)
        return reason


class OrdinaryContainer(Fixture):
    """Outside a Hugging Face snapshot nothing is followed, as before the snapshot layout was read."""

    def test_regular_files_are_read_where_they_are(self):
        root = self.tree()
        files = self.digests(root)
        self.assertEqual(sorted(files), ["index.json", "segments/a.bin"])
        self.assertEqual(files["segments/a.bin"], (3, W.sha256_file(os.path.join(root, "segments", "a.bin"))))
        self.assertEqual(files.directories, {"segments"})
        self.assertEqual(files.resolution.detail(),
                         {"layout": W.LAYOUT_DIRECTORY, "boundaries": [], "symlinks_followed": 0})
        self.assertEqual(files.resolution.describe(len(files)),
                         "0 of 2 files read through a symlink; no symlink is followed (directory layout)")

    def test_every_symlink_is_refused(self):
        outside = os.path.join(self.work, "outside.bin")
        with open(outside, "wb") as f:
            f.write(b"abc")
        for kind, target in (("inside", "a.bin"), ("outside", outside), ("climbing", "../../outside.bin"),
                             ("directory", "."), ("dangling", "missing.bin")):
            with self.subTest(link=kind):
                root = self.tree(kind)
                link = os.path.join(root, "segments", "b.bin")
                os.symlink(target, link)
                self.assertEqual(self.refused(root), f"{link} is a symlink; this contract reads regular files only")

    def test_a_fifo_is_refused_and_never_opened(self):
        root = self.tree()
        fifo = os.path.join(root, "segments", "fifo")
        os.mkfifo(fifo)
        self.assertEqual(self.refused(root), f"{fifo} is not a regular file; this contract reads regular files only")

    def test_the_pack_contract_refuses_a_link_as_before(self):
        root = os.path.join(self.work, "c")
        shutil.copytree(BASE, root)
        os.symlink("index.json", os.path.join(root, "link.json"))
        out = cli.evaluate_pack(P.CONTRACT, root)
        self.assertEqual(out["status"], CNE)
        self.assertTrue(any("link.json is a symlink" in r for r in out["reasons"]), out["reasons"])


class HuggingFaceLayout(Fixture):
    """The layout `larql pull` leaves: each snapshot file a link into the repository's `blobs/`."""

    def test_a_snapshot_is_read_through_its_blobs(self):
        snapshot = self.snapshot()
        files = self.digests(snapshot)
        self.assertEqual(files, self.digests(os.path.join(self.work, "src")))
        self.assertEqual(files.resolution.layout, W.LAYOUT_HF_SNAPSHOT)
        self.assertEqual(files.resolution.boundaries, (self.blobs,))
        self.assertEqual(sorted(files.resolution.followed), ["index.json", "segments/a.bin"])
        self.assertTrue(all(os.path.dirname(p) == self.blobs for p in files.resolution.followed.values()))
        self.assertEqual(files.resolution.describe(len(files)),
                         f"2 of 2 files read through a symlink; a link is followed only to a file directly inside "
                         f"{self.blobs} (hf_snapshot layout)")

    def test_an_absolute_link_to_a_blob_is_followed(self):
        snapshot = self.snapshot()
        link = os.path.join(snapshot, "index.json")
        blob = os.path.realpath(link)
        os.remove(link)
        os.symlink(blob, link)
        self.assertEqual(self.digests(snapshot).resolution.followed["index.json"], blob)

    def test_a_regular_file_in_a_snapshot_is_read_where_it_is(self):
        snapshot = self.snapshot()
        with open(os.path.join(snapshot, "extra.json"), "wb") as f:
            f.write(b"{}")
        files = self.digests(snapshot)
        self.assertIn("extra.json", files)
        self.assertNotIn("extra.json", files.resolution.followed)

    def assertRefusedLink(self, target: str, *needles: str) -> str:
        snapshot = self.snapshot()
        link = os.path.join(snapshot, "extra")
        os.symlink(target, link)
        return self.refused(snapshot, f"{link} ", *needles)

    def test_a_link_to_another_file_of_the_snapshot_is_refused(self):
        # The boundary is the repository's blobs/, not the snapshot: a snapshot file links to a blob.
        reason = self.assertRefusedLink("segments/a.bin", "passes through another symlink")
        self.assertIn("a snapshot file must link straight to a file in", reason)

    def test_a_link_into_another_snapshot_or_refs_is_refused(self):
        hub = os.path.join(self.work, "hub")
        snapshot = self.snapshot()
        other = hf_snapshot(self.tree("src2"), hub, revision="0" * 40)
        with open(os.path.join(other, "plain.json"), "wb") as f:
            f.write(b"{}")
        link = os.path.join(snapshot, "extra")
        os.symlink(os.path.join(other, "plain.json"), link)
        self.refused(snapshot, "escapes its boundary", f"not a file directly inside {self.blobs} (hf_snapshot layout)")
        os.remove(link)
        os.makedirs(os.path.join(hub, REPO, "refs"))
        with open(os.path.join(hub, REPO, "refs", "main"), "w") as f:
            f.write(REVISION)
        os.symlink("../../refs/main", link)
        self.refused(snapshot, "escapes its boundary")

    def test_a_link_out_of_the_cache_is_refused(self):
        target = os.path.join(self.work, "src", "index.json")
        self.assertRefusedLink(target, "escapes its boundary", f"resolves to {target}")

    def test_a_link_to_a_file_below_blobs_is_refused(self):
        # Directly inside blobs/: the blob's directory is compared with blobs/ itself, by device and inode.
        snapshot = self.snapshot()
        os.makedirs(os.path.join(self.blobs, "sub"))
        with open(os.path.join(self.blobs, "sub", "x"), "wb") as f:
            f.write(b"x")
        os.symlink("../../blobs/sub/x", os.path.join(snapshot, "extra"))
        self.refused(snapshot, "escapes its boundary")

    def test_a_link_to_a_directory_is_refused(self):
        snapshot = self.snapshot()
        os.makedirs(os.path.join(self.blobs, "dir"))
        link = os.path.join(snapshot, "dir.json")
        os.symlink("../../blobs/dir", link)
        self.assertEqual(self.refused(snapshot), f"{link} is a symlink to a directory "
                                                 f"({os.path.join(self.blobs, 'dir')}); this contract reads regular "
                                                 "files only")
        os.remove(link)
        os.symlink("../..", link)
        self.refused(snapshot, "escapes its boundary")
        os.remove(link)
        os.symlink("/", link)
        self.refused(snapshot, "is a symlink to a directory (/)")

    def test_a_dangling_link_is_refused(self):
        link_target = "../../blobs/" + "f" * 64
        reason = self.assertRefusedLink(link_target)
        self.assertTrue(reason.endswith(f"is a dangling symlink: its target {link_target!r} does not exist"), reason)

    def test_a_link_through_a_blob_as_if_it_were_a_directory_is_dangling(self):
        snapshot = self.snapshot()
        blob = os.path.basename(os.readlink(os.path.join(snapshot, "index.json")))
        os.symlink(f"../../blobs/{blob}/x", os.path.join(snapshot, "extra"))
        self.refused(snapshot, "is a dangling symlink")

    def test_a_link_to_a_fifo_in_blobs_is_refused_and_never_opened(self):
        snapshot = self.snapshot()
        os.mkfifo(os.path.join(self.blobs, "fifo"))
        os.symlink("../../blobs/fifo", os.path.join(snapshot, "extra"))
        self.refused(snapshot, "is a symlink to a file that is not a regular file")

    def test_a_blob_that_is_itself_a_link_is_refused(self):
        snapshot = self.snapshot()
        blob = os.path.basename(os.readlink(os.path.join(snapshot, "index.json")))
        os.symlink(blob, os.path.join(self.blobs, "alias"))
        os.symlink("../../blobs/alias", os.path.join(snapshot, "extra"))
        self.refused(snapshot, "passes through another symlink", os.path.join(self.blobs, "alias"))

    def test_a_link_loop_is_refused(self):
        self.assertRefusedLink("extra", "passes through another symlink")

    def test_a_link_that_cannot_be_read_is_a_reason_not_an_exception(self):
        snapshot = self.snapshot()
        with mock.patch.object(CF.os, "readlink", side_effect=OSError(errno.EIO, "I/O error")):
            self.refused(snapshot, "changed while it was read: I/O error")

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root reads a directory it may not list")
    def test_a_directory_that_cannot_be_opened_is_a_reason_not_an_exception(self):
        snapshot = self.snapshot()
        locked = os.path.join(self.work, "hub", REPO, "locked")
        os.makedirs(locked)
        os.chmod(locked, 0)
        self.addCleanup(os.chmod, locked, 0o700)
        blob = os.path.basename(os.readlink(os.path.join(snapshot, "index.json")))
        os.symlink(f"../../locked/../blobs/{blob}", os.path.join(snapshot, "extra"))
        self.refused(snapshot, "cannot be followed")

    def test_a_directory_swapped_for_a_link_during_the_walk_is_refused(self):
        # os.open with O_NOFOLLOW finds a symlink where the look a moment earlier found a directory.
        snapshot = self.snapshot()
        real_open = os.open

        def swapped(name, flags, *args, **kwargs):
            if name == "blobs" and flags & os.O_DIRECTORY and kwargs.get("dir_fd") is not None:
                raise OSError(errno.ENOTDIR, "Not a directory")
            return real_open(name, flags, *args, **kwargs)

        with mock.patch.object(CF.os, "open", side_effect=swapped):
            self.refused(snapshot, "changed while it was read", "was a directory and is no longer one")

    def test_a_snapshot_reached_through_a_symlinked_path_is_still_one(self):
        snapshot = self.snapshot()
        alias = os.path.join(self.work, "alias")
        os.symlink(snapshot, alias)
        files = self.digests(alias)
        self.assertEqual(files.resolution.layout, W.LAYOUT_HF_SNAPSHOT)
        self.assertEqual(files, self.digests(snapshot))

    def assertNotSnapshot(self, snapshot: str) -> None:
        """Not taken for a snapshot: its links are refused, as in any ordinary container."""
        self.assertIsNone(W.hf_snapshot_blobs(os.path.realpath(snapshot)))
        self.refused(snapshot, "is a symlink; this contract reads regular files only")

    def test_a_directory_merely_named_snapshots_is_not_a_snapshot(self):
        snapshot = self.snapshot()
        os.rename(self.blobs, os.path.join(self.work, "hub", REPO, "stuff"))
        self.assertNotSnapshot(snapshot)
        with open(self.blobs, "w") as f:  # a blobs that is a file is no more one
            f.write("")
        self.assertNotSnapshot(snapshot)

    def test_blobs_that_is_a_symlink_does_not_make_a_snapshot(self):
        snapshot = self.snapshot()
        shutil.move(self.blobs, os.path.join(self.work, "real-blobs"))
        os.symlink(os.path.join(self.work, "real-blobs"), self.blobs)
        self.assertNotSnapshot(snapshot)

    def test_a_repository_not_named_as_a_model_repository_is_not_a_snapshot(self):
        self.assertNotSnapshot(hf_snapshot(self.tree("src"), os.path.join(self.work, "hub"), repo="larql--fixture"))

    def test_a_snapshot_one_level_too_deep_is_not_a_snapshot(self):
        self.snapshot()
        self.assertNotSnapshot(os.path.join(self.work, "hub", REPO, "snapshots", REVISION, "segments"))


class DirectoryComponentBypass(Fixture):
    """Finding (a) of the security review: a symlink met as a directory component of a link's target is checked like
    any other. Resolving each hop's directory with `realpath` collapsed such a detour and checked only where it led."""

    def test_the_reported_form_in_an_ordinary_container(self):
        # root/segments/b.bin -> <outside>/dl/a.bin, where <outside>/dl -> root/segments.
        root = self.tree()
        os.makedirs(os.path.join(self.work, "outside"))
        os.symlink(os.path.join(root, "segments"), os.path.join(self.work, "outside", "dl"))
        link = os.path.join(root, "segments", "b.bin")
        os.symlink(os.path.join(self.work, "outside", "dl", "a.bin"), link)
        self.assertEqual(self.refused(root), f"{link} is a symlink; this contract reads regular files only")

    def test_the_reported_form_in_a_snapshot(self):
        # snapshot/x -> <outside>/dl/<blob>, where <outside>/dl -> the repository's blobs/: it ends at a real blob.
        snapshot = self.snapshot()
        blob = os.path.basename(os.readlink(os.path.join(snapshot, "index.json")))
        dl = os.path.join(self.work, "outside", "dl")
        os.makedirs(os.path.dirname(dl))
        os.symlink(self.blobs, dl)
        os.symlink(os.path.join(dl, blob), os.path.join(snapshot, "x"))
        self.refused(snapshot, f"passes through another symlink, {dl}")

    def test_the_outside_directory_link_changing_target_is_refused_either_way(self):
        # Whatever the outside link names, the chain passes through it, so it is refused before it is followed.
        snapshot = self.snapshot()
        blob = os.path.basename(os.readlink(os.path.join(snapshot, "index.json")))
        decoy = os.path.join(self.work, "decoy")
        os.makedirs(decoy)
        with open(os.path.join(decoy, blob), "wb") as f:
            f.write(b"not the blob")
        dl = os.path.join(self.work, "outside", "dl")
        os.makedirs(os.path.dirname(dl))
        os.symlink(os.path.join(dl, blob), os.path.join(snapshot, "x"))
        for target in (self.blobs, decoy, self.blobs):
            with self.subTest(dl=target):
                if os.path.lexists(dl):
                    os.remove(dl)
                os.symlink(target, dl)
                self.refused(snapshot, f"passes through another symlink, {dl}")

    def test_a_relative_detour_and_one_inside_the_repository_are_refused(self):
        snapshot = self.snapshot()
        blob = os.path.basename(os.readlink(os.path.join(snapshot, "index.json")))
        repo = os.path.join(self.work, "hub", REPO)
        os.symlink("blobs", os.path.join(repo, "dl"))
        os.symlink(f"../../dl/{blob}", os.path.join(snapshot, "x"))
        self.refused(snapshot, f"passes through another symlink, {os.path.join(repo, 'dl')}")
        os.remove(os.path.join(snapshot, "x"))
        os.symlink(".", os.path.join(self.blobs, "self"))
        os.symlink(f"../../blobs/self/{blob}", os.path.join(snapshot, "x"))
        self.refused(snapshot, "passes through another symlink", os.path.join(self.blobs, "self"))


class LedgerOnASnapshot(Fixture):
    """`larql-verifier ledger` with the base, the compiled container, or both in the Hugging Face layout."""

    def test_a_snapshot_base_verifies_exactly_as_a_regular_copy_does(self):
        copy = os.path.join(self.work, "copy")
        shutil.copytree(BASE, copy)
        snapshot = self.snapshot(BASE)
        regular = cli.evaluate_ledger(W.CONTRACT, copy, COMPILED)
        linked = cli.evaluate_ledger(W.CONTRACT, snapshot, COMPILED)
        self.assertEqual(regular["status"], SAT, regular["reasons"])
        self.assertEqual(linked["status"], SAT, linked["reasons"])
        self.assertEqual(without_resolution(linked), without_resolution(regular))
        self.assertEqual(linked["base"]["sha256"], regular["base"]["sha256"])
        n = count_files(BASE)
        self.assertEqual(linked["base"]["resolution"],
                         {"layout": W.LAYOUT_HF_SNAPSHOT, "symlinks_followed": n, "boundaries": [self.blobs]})
        self.assertEqual(regular["base"]["resolution"],
                         {"layout": W.LAYOUT_DIRECTORY, "symlinks_followed": 0, "boundaries": []})
        measured = {m["name"]: m["value"] for m in linked["measurements"]}
        self.assertTrue(measured[W.FILES_READ["base"]].startswith(f"{n} of {n} files read through a symlink"))
        self.assertTrue(measured[W.FILES_READ["container"]].startswith("0 of "))

    def test_both_containers_as_snapshots(self):
        hub = os.path.join(self.work, "hub")
        base = hf_snapshot(BASE, hub)
        compiled = hf_snapshot(COMPILED, hub, repo="models--larql--compiled")
        out = cli.evaluate_ledger(W.CONTRACT, base, compiled)
        self.assertEqual(out["status"], SAT, out["reasons"])
        self.assertEqual(without_resolution(out), without_resolution(cli.evaluate_ledger(W.CONTRACT, BASE, COMPILED)))
        self.assertEqual(out["container"]["resolution"]["symlinks_followed"], count_files(COMPILED))

    def test_a_refused_link_is_could_not_evaluate_with_its_reason(self):
        for kind, target, expected in (
                ("escape", os.path.join(BASE, "index.json"), "is a symlink that escapes its boundary"),
                ("dangling", "../../blobs/missing", "is a dangling symlink"),
                ("snapshot-file", "index.json", "is a symlink whose target passes through another symlink"),
                ("loop", "extra", "is a symlink whose target passes through another symlink")):
            with self.subTest(link=kind):
                snapshot = hf_snapshot(BASE, os.path.join(self.work, f"hub-{kind}"))
                link = os.path.join(snapshot, "extra")
                os.symlink(target, link)
                out = cli.evaluate_ledger(W.CONTRACT, snapshot, COMPILED)
                self.assertEqual(out["status"], CNE)
                self.assertEqual(out["verdicts"][W.NUMERICAL]["status"], CNE)
                self.assertEqual(out["verdicts"][W.LEDGER]["status"], CNE)
                self.assertTrue(any(f"{link} {expected}" in r for r in out["reasons"]), out["reasons"])
                self.assertNotIn("resolution", out["base"])


class PackOnASnapshot(Fixture):
    def test_a_snapshot_is_judged_as_its_regular_copy_and_says_where_it_was_read(self):
        snapshot = self.snapshot(BASE)
        linked, regular = cli.evaluate_pack(P.CONTRACT, snapshot), cli.evaluate_pack(P.CONTRACT, BASE)
        self.assertEqual(linked["status"], SAT, linked["reasons"])
        self.assertEqual(linked["container"]["sha256"], regular["container"]["sha256"])
        self.assertEqual(linked["container"]["resolution"]["symlinks_followed"], count_files(BASE))
        self.assertEqual(without_resolution(linked), without_resolution(regular))


class TheBytesJudgedAreTheBytesHashed(Fixture):
    """Finding (b) of the security review: every reader the verdict depends on reads the descriptor that was hashed,
    never the name again. A name retargeted between the digest and the parse changes nothing judged; a file written
    in place while it is held withdraws the verdict."""

    def after_digest(self, module, root: str, change):
        """Patch `module.file_digests` so that `change()` runs right after `root`'s digest is taken."""
        real = CF.file_digests

        def digest_then_change(path):
            files = real(path)
            if os.path.realpath(path) == os.path.realpath(root):
                change()
            return files

        return mock.patch.object(module, "file_digests", side_effect=digest_then_change)

    def test_a_link_retargeted_after_the_digest_is_not_followed_again(self):
        snapshot = self.snapshot(BASE)
        honest = ledger(snapshot, COMPILED)
        self.assertEqual(honest["status"], SAT, honest["reasons"])
        link = os.path.join(snapshot, EDITED)
        bad = tampered(os.path.realpath(link), os.path.join(self.blobs, "0" * 64))

        def retarget():
            os.remove(link)
            os.symlink(os.path.relpath(bad, os.path.dirname(link)), link)

        with self.after_digest(W, snapshot, retarget):
            out = ledger(snapshot, COMPILED)
        # The contract judged the bytes it hashed: the same answer, and the same digest, as before the change.
        self.assertEqual(out["status"], SAT, out["reasons"])
        self.assertEqual(out["base"]["sha256"], honest["base"]["sha256"])
        # The command's post-run check then finds that the snapshot no longer holds those bytes, and withdraws it.
        os.remove(link)
        os.symlink(os.path.relpath(os.path.join(self.blobs, W.sha256_file(os.path.join(BASE, EDITED))),
                                   os.path.dirname(link)), link)
        with self.after_digest(W, snapshot, retarget):
            out = cli.evaluate_ledger(W.CONTRACT, snapshot, COMPILED)
        self.assertEqual(out["status"], CNE)
        self.assertIn("an input changed during the evaluation, or has no digest to hold it to", out["reasons"])

    def test_a_regular_file_replaced_after_the_digest_is_not_read_again(self):
        # The same for an ordinary container, as on main: a rename over the name leaves the descriptor on the old
        # file, so the tampered bytes are never read (they would fail the segment digest). Unlinking the held file
        # moves its status-change time, so the verdict is then withdrawn as well: refused, never judged on other bytes.
        compiled = os.path.join(self.work, "compiled")
        shutil.copytree(COMPILED, compiled)
        path = os.path.join(compiled, EDITED)
        bad = tampered(path, os.path.join(self.work, "bad.bin"))
        with self.after_digest(W, compiled, lambda: os.replace(bad, path)):
            out = ledger(BASE, compiled)
        self.assertEqual(out["status"], CNE)
        self.assertTrue(all(f"{EDITED} under {compiled} changed while it was read" in r for r in out["reasons"]),
                        out["reasons"])
        self.assertEqual(out["container"]["sha256"], ledger(BASE, COMPILED)["container"]["sha256"])

    def test_a_file_written_in_place_and_restored_withdraws_the_verdict(self):
        # The descriptor sees a write to its own file; the post-run check by name would not, once it is restored.
        compiled = os.path.join(self.work, "compiled")
        shutil.copytree(COMPILED, compiled)
        path = os.path.join(compiled, EDITED)
        os.utime(path, ns=(0, 0))  # a modification time any write moves, whatever the clock's granularity

        def write_and_restore():
            with open(path, "r+b") as f:
                original = f.read(1)
                f.seek(0)
                f.write(bytes([original[0] ^ 0xFF]))
                f.seek(0)
                f.write(original)

        for evaluate in (lambda: ledger(BASE, compiled), lambda: cli.evaluate_ledger(W.CONTRACT, BASE, compiled)):
            with self.subTest(evaluate=evaluate), self.after_digest(W, compiled, write_and_restore):
                out = evaluate()
                self.assertEqual(out["status"], CNE)
                self.assertTrue(any(f"{EDITED} under {compiled} changed while it was read" in r
                                    for r in out["reasons"]), out["reasons"])
                self.assertEqual(out["verdicts"][W.NUMERICAL]["offending"], [])
                os.utime(path, ns=(0, 0))

    def test_the_pack_contract_judges_the_hashed_bytes_too(self):
        snapshot = self.snapshot(BASE)
        link = os.path.join(snapshot, "segments", "target.decoder_stack@Q8_0.bin")
        bad = tampered(os.path.realpath(link), os.path.join(self.blobs, "1" * 64))

        def retarget():
            os.remove(link)
            os.symlink(os.path.relpath(bad, os.path.dirname(link)), link)

        out = {"container": {"path": snapshot, "sha256": None}}
        with self.after_digest(P, snapshot, retarget):
            P.evaluate(out, snapshot)
        self.assertEqual(out["status"], SAT, out["reasons"])

    def test_the_pack_and_residency_contracts_withdraw_on_a_write_in_place(self):
        root = os.path.join(self.work, "c")
        shutil.copytree(BASE, root)
        path = os.path.join(root, "index.json")

        def append():
            with open(path, "ab") as f:
                f.write(b" ")

        os.utime(path, ns=(0, 0))
        out = {"container": {"path": root, "sha256": None}}
        with self.after_digest(P, root, append):
            P.evaluate(out, root)
        self.assertEqual(out["status"], CNE)
        self.assertTrue(any("index.json under" in r and "changed while it was read" in r for r in out["reasons"]))
        record = os.path.join(self.work, "record.json")
        with open(record, "w") as f:
            f.write("{}")
        out = {"record": {"path": record, "sha256": None}, "container": {"path": root, "sha256": None}}
        os.utime(path, ns=(0, 0))
        with self.after_digest(R, root, append):
            R.evaluate(out, record, root)
        self.assertEqual(out["status"], CNE)
        self.assertTrue(any("changed while it was read" in r for r in out["reasons"]), out["reasons"])

    def test_a_file_held_open_that_changes_is_named(self):
        root = self.tree()
        files = CF.file_digests(root)
        with open(os.path.join(root, "segments", "a.bin"), "ab") as f:
            f.write(b"d")
        self.assertEqual(files.changed(), ["segments/a.bin"])
        self.assertIn("segments/a.bin under", files.settle())
        self.assertEqual(files.held, {})
        self.assertIsNone(CF.settle(None))
        files = CF.file_digests(root)
        os.close(files.held["index.json"].fd)  # a descriptor that is gone is a change, and closing it is harmless
        self.assertEqual(files.changed(), ["index.json"])
        self.assertIn("index.json under", files.settle())


class HeldFiles(Fixture):
    """`ContainerFiles`, the open descriptors a verdict reads."""

    def test_reads_come_from_the_descriptor(self):
        root = self.tree()
        files = self.digests(root)
        os.remove(os.path.join(root, "index.json"))
        self.assertEqual(files.read("index.json", "index"), b"{}")
        self.assertEqual(files.pread("segments/a.bin", 1, 2, "a"), b"bc")
        self.assertEqual(files.read("./segments//a.bin", "a"), b"abc")

    def test_a_file_not_held_is_missing(self):
        files = self.digests(self.tree())
        with self.assertRaises(C.ContainerError) as cm:
            files.read("segments", "the segment")
        self.assertIn("the segment: file is missing", str(cm.exception))

    def test_a_file_cut_short_is_a_short_read(self):
        root = self.tree()
        files = self.digests(root)
        os.truncate(os.path.join(root, "segments", "a.bin"), 1)
        with self.assertRaises(C.ContainerError) as cm:
            files.read("segments/a.bin", "a")
        self.assertIn("a: short read", str(cm.exception))

    def test_the_descriptor_name_is_the_open_file(self):
        root = self.tree()
        files = self.digests(root)
        path = files.fd_path("segments/a.bin", "a")
        os.replace(os.path.join(root, "index.json"), os.path.join(root, "segments", "a.bin"))
        with open(path, "rb") as f:
            self.assertEqual(f.read(), b"abc")
        with mock.patch.object(CF.os, "stat", side_effect=OSError(errno.ENOENT, "gone")):
            with self.assertRaises(W.CannotEvaluate) as cm:
                files.fd_path("segments/a.bin", "a")
        self.assertIn("does not name open files under /dev/fd", str(cm.exception))

    def test_more_files_than_the_open_file_limit_raises_it_once_or_refuses(self):
        root = self.tree()
        real_open = os.open
        calls = []

        def emfile_once(name, flags, *args, **kwargs):
            if flags == CF.FILE_FLAGS:
                calls.append(name)
                if len(calls) == 1:
                    raise OSError(errno.EMFILE, "Too many open files")
            return real_open(name, flags, *args, **kwargs)

        def failing(err):
            def fail(name, flags, *args, **kwargs):
                if flags == CF.FILE_FLAGS:
                    raise OSError(err, os.strerror(err))
                return real_open(name, flags, *args, **kwargs)
            return fail

        with mock.patch.object(CF.os, "open", side_effect=emfile_once), \
                mock.patch.object(CF.resource, "setrlimit") as setrlimit:
            files = self.digests(root)
        self.assertEqual(len(files), 2)
        setrlimit.assert_called_once()
        with mock.patch.object(CF.os, "open", side_effect=failing(errno.EMFILE)), \
                mock.patch.object(CF.resource, "setrlimit"):
            self.refused(root, "more files than this process may hold open")
        with mock.patch.object(CF.os, "open", side_effect=failing(errno.EACCES)):
            self.refused(root, "index.json cannot be read: Permission denied")
        with mock.patch.object(CF.os, "open", side_effect=failing(errno.ELOOP)):
            self.refused(root, "changed while it was read")

    def test_a_file_that_changes_while_it_is_hashed_is_refused(self):
        root = self.tree()
        moves = iter(range(1000))
        with mock.patch.object(CF, "identity", side_effect=lambda st: next(moves)):
            self.refused(root, "changed while it was hashed")

if __name__ == "__main__":
    unittest.main()
