"""How the ledger, pack and residency contracts read a container directory.

Every file is opened once, through a directory descriptor and with `O_NOFOLLOW`, and hashed from that descriptor.
Everything the verdict reads afterwards (`index.json`, the system graph, the ledger, segment headers and tensors) is
read from the same descriptor, never by opening the name again, so a file swapped or a link repointed after the
digest was taken cannot change what is judged. When the verdict is complete, `ContainerFiles.settle` checks that no
file held changed in place (its size, modification and status-change times), and the answer is withdrawn if one did.

A symlink is followed in one place only: a Hugging Face snapshot (`<cache>/models--<org>--<name>/snapshots/<rev>/`,
beside a real `blobs/`), where each file is a link to `../../blobs/<sha256>`. Such a link must lead straight to a
regular file directly inside that repository's `blobs/`: its target is walked one component at a time, each directory
opened with `O_NOFOLLOW`, and any further symlink met on the way, a directory component included, is refused. In any
other container a symlink is refused, as it always was.

The bytes `refcheck`'s segment reader reads come from the same descriptor through `/dev/fd/<n>`, which names the open
file and not a path (`refcheck/` is a pinned copy and is not changed here).
"""

from __future__ import annotations

import errno
import hashlib
import os
import re
import resource
import stat
from pathlib import PurePosixPath

from refcheck import container as C

CHUNK = 1 << 20
LAYOUT_DIRECTORY = "directory"
LAYOUT_HF_SNAPSHOT = "hf_snapshot"
#: The Hugging Face cache: `<cache>/models--<org>--<name>/snapshots/<revision>/<file>`, each file a symlink to
#: `../../blobs/<sha>`. The repository directory's name is checked as well as its structure, never instead of it.
HF_SNAPSHOTS_DIR = "snapshots"
HF_BLOBS_DIR = "blobs"
HF_REPO_DIR = re.compile(r"models--[^/\\]+")
#: A file is opened without following a final symlink, and without blocking on a FIFO (which is then refused).
FILE_FLAGS = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_NONBLOCK
#: Where an open descriptor has a name of its own (Linux: a link to /proc/self/fd).
FD_DIR = "/dev/fd"
#: Descriptors kept free for everything else when the open-file limit is raised to hold a container's files.
FD_HEADROOM = 64


class CannotEvaluate(Exception):
    """Nothing can be judged (an input can't be read, or the ledger is of an unknown schema)."""


class Resolution:
    """Where a container's files were read from. `layout` is `LAYOUT_DIRECTORY` or `LAYOUT_HF_SNAPSHOT`;
    `boundaries` are the real directories a symlink may resolve into (none for an ordinary container); `followed` is
    `{relative path: the real file it resolved to}` for each symlink followed."""

    def __init__(self, layout: str, boundaries: tuple[str, ...]):
        self.layout, self.boundaries = layout, boundaries
        self.followed: dict[str, str] = {}

    def describe(self, total: int) -> str:
        """The measurement's value: how many of `total` files were reached through a symlink, and where they may be."""
        where = f"a link is followed only to a file directly inside {' or '.join(self.boundaries)}" \
            if self.boundaries else "no symlink is followed"
        return f"{len(self.followed)} of {total} files read through a symlink; {where} ({self.layout} layout)"

    def detail(self) -> dict:
        """The answer's `resolution` field for one container."""
        return {"layout": self.layout, "boundaries": list(self.boundaries), "symlinks_followed": len(self.followed)}


def identity(st: os.stat_result) -> tuple:
    """What changes when a file is replaced or written: the status-change time moves with any write, and no
    unprivileged process can set it back."""
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


class Held:
    """One file of a container, open for the whole evaluation."""

    __slots__ = ("fd", "size", "identity")

    def __init__(self, fd: int, st: os.stat_result):
        self.fd, self.size, self.identity = fd, st.st_size, identity(st)


class ContainerFiles(dict):
    """`{relative path: (size, sha256)}` of a container, with each file still open: everything the verdict reads is
    read from the descriptor that was hashed (`read`, `pread`, `fd_path`). `resolution` says how the files were
    reached, `directories` lists the real directories by relative path. Close with `settle`."""

    def __init__(self, root: str):
        super().__init__()
        self.root = root
        self.resolution: Resolution | None = None
        self.directories: set[str] = set()
        self.held: dict[str, Held] = {}

    def _held(self, rel: str, what: str) -> Held:
        held = self.held.get("/".join(PurePosixPath(rel).parts))
        if held is None:
            raise C.ContainerError(f"{what}: file is missing ({os.path.join(self.root, rel)})")
        return held

    def pread(self, rel: str, offset: int, length: int, what: str) -> bytes:
        held = self._held(rel, what)
        parts, pos, end = [], offset, offset + length
        while pos < end:
            chunk = os.pread(held.fd, min(CHUNK, end - pos), pos)
            if not chunk:
                raise C.ContainerError(f"{what}: short read")
            parts.append(chunk)
            pos += len(chunk)
        return b"".join(parts)

    def read(self, rel: str, what: str) -> bytes:
        """The whole file, as it was hashed."""
        return self.pread(rel, 0, self._held(rel, what).size, what)

    def fd_path(self, rel: str, what: str) -> str:
        """A name for the open file that a reader taking a path can open: `/dev/fd/<n>`, rewound, since on some
        systems opening it shares the descriptor's offset. Refused if the name does not lead to that same file."""
        held = self._held(rel, what)
        path = os.path.join(FD_DIR, str(held.fd))
        try:
            # Not `samestat`: macOS reports the device of /dev itself for /dev/fd/<n>, with the file's inode and times.
            same = identity(os.stat(path))[1:] == identity(os.fstat(held.fd))[1:]
        except OSError:
            same = False
        if not same:
            raise CannotEvaluate(f"this system does not name open files under {FD_DIR}, so {what} cannot be read "
                                 "from the descriptor that was hashed")
        os.lseek(held.fd, 0, os.SEEK_SET)
        return path

    def changed(self) -> list[str]:
        """The files whose size or times are no longer those they had when they were hashed."""
        out = []
        for rel, held in sorted(self.held.items()):
            try:
                if identity(os.fstat(held.fd)) != held.identity:
                    out.append(rel)
            except OSError:
                out.append(rel)
        return out

    def close(self) -> None:
        for held in self.held.values():
            try:
                os.close(held.fd)
            except OSError:  # already closed: `changed` has reported it
                pass
        self.held = {}

    def settle(self) -> str | None:
        """Close every file, and say why the verdict cannot stand if any changed while it was read."""
        try:
            moved = self.changed()
        finally:
            self.close()
        if not moved:
            return None
        return f"{', '.join(moved)} under {self.root} changed while it was read, so the bytes judged may not be the " \
               "bytes hashed"


def settle(*held: ContainerFiles | None) -> str | None:
    """`ContainerFiles.settle` for each container read: the first reason found, after closing them all."""
    reasons = [files.settle() for files in held if files is not None]
    return next((r for r in reasons if r), None)


#: The measurement `report_resolution` adds, by the answer's name for the container it describes.
FILES_READ = {"base": "base: where its files were read", "container": "container: where its files were read"}
CONTAINER_FILES_READ = FILES_READ["container"]


def report_resolution(side: dict, name: str, files) -> list[dict]:
    """Where a container's files were read from, in an answer: `side["resolution"]` (`Resolution.detail`) and the one
    measurement `name` (`Resolution.describe`) to add to the answer's, or none when the files were not read."""
    res = getattr(files, "resolution", None)
    if res is None:
        return []
    side["resolution"] = res.detail()
    return [{"name": name, "value": res.describe(len(files))}]


def is_real_directory(path: str) -> bool:
    """A directory that is not itself a symlink."""
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except OSError:
        return False


def hf_snapshot_blobs(real_root: str) -> str | None:
    """The `blobs/` directory a Hugging Face snapshot's links may resolve into, or None when `real_root` (already a
    real path) is not a snapshot. Decided from the structure, `<repo>/snapshots/<revision>` with a real directory
    `<repo>/blobs` beside `snapshots`, in a repository directory named `models--<org>--<name>`: a directory merely
    named `snapshots` is not one."""
    snapshots = os.path.dirname(real_root)
    repo = os.path.dirname(snapshots)
    if os.path.basename(snapshots) != HF_SNAPSHOTS_DIR or not HF_REPO_DIR.fullmatch(os.path.basename(repo)):
        return None
    blobs = os.path.join(repo, HF_BLOBS_DIR)
    return blobs if is_real_directory(snapshots) and is_real_directory(blobs) else None


def open_at(name: str, flags: int, dir_fd: int) -> int:
    """`os.open` relative to `dir_fd`. When the open-file limit is reached, the soft limit is raised (at most to the
    hard limit) and the open retried, rather than reopening any file by name later; refused if that is not enough."""
    try:
        return os.open(name, flags, dir_fd=dir_fd)
    except OSError as e:
        if e.errno != errno.EMFILE:
            raise
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    wanted = soft * 2 + FD_HEADROOM if hard == resource.RLIM_INFINITY else min(hard, soft * 2 + FD_HEADROOM)
    try:
        resource.setrlimit(resource.RLIMIT_NOFILE, (wanted, hard))
        return os.open(name, flags, dir_fd=dir_fd)
    except (OSError, ValueError):
        raise CannotEvaluate(f"the container has more files than this process may hold open (limit {soft}); "
                             "each is held open so that the bytes judged are the bytes hashed") from None


def hold(files: ContainerFiles, rel: str, fd: int, where: str) -> None:
    """Take ownership of `fd`, refuse it unless it is a regular file, hash it, and keep it open under `rel`."""
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise CannotEvaluate(f"{where} is not a regular file; this contract reads regular files only")
        h, size = hashlib.sha256(), 0
        while chunk := os.pread(fd, CHUNK, size):
            h.update(chunk)
            size += len(chunk)
        if size != st.st_size or identity(os.fstat(fd)) != identity(st):
            raise CannotEvaluate(f"{where} changed while it was hashed")
    except BaseException:
        os.close(fd)
        raise
    files.held[rel] = Held(fd, st)
    files[rel] = (size, h.hexdigest())


def blob_target(p: str, dir_fd: int, dirpath: str, name: str, blobs: str, blobs_id: tuple) -> tuple[int, str]:
    """Open what the snapshot link `name` names: `(descriptor, real path)`. `p` is the link as the caller named it,
    `dir_fd` its directory, opened, and `dirpath` that directory's real path.

    The target is walked one component at a time from the link's own directory (or `/`), each directory opened with
    `O_NOFOLLOW`, so no symlink is passed through unseen. Any symlink met on the way, a directory component or the
    target itself, is refused: a snapshot file must link straight to a file whose directory is the repository's
    `blobs/` (compared by device and inode, not by name). The file is opened only after that check."""
    try:
        target = os.readlink(name, dir_fd=dir_fd)
    except OSError as e:
        raise CannotEvaluate(f"{p} changed while it was read: {e.strerror}") from None
    absolute = target.startswith("/")
    parts = [c for c in target.split("/") if c not in ("", os.curdir)]
    if not parts:
        raise CannotEvaluate(f"{p} is a symlink to a directory ({target}); this contract reads regular files only")
    cur, here = os.open("/" if absolute else os.curdir, DIR_FLAGS, dir_fd=None if absolute else dir_fd), \
        "/" if absolute else dirpath
    try:
        for c in parts[:-1]:
            place, mode = step(p, cur, here, c, blobs)
            try:
                nxt = os.open(c, DIR_FLAGS, dir_fd=cur)
            except OSError as e:
                if e.errno in (errno.ELOOP, errno.ENOTDIR) and mode is not None and stat.S_ISDIR(mode):
                    raise CannotEvaluate(f"{p} changed while it was read: {place} was a directory and is no "
                                         "longer one") from None
                raise
            os.close(cur)
            cur, here = nxt, place
        c = parts[-1]
        place, mode = step(p, cur, here, c, blobs)
        if mode is None or identity(os.fstat(cur))[:2] != blobs_id:
            raise CannotEvaluate(f"{p} is a symlink that escapes its boundary: it resolves to {place}, not a file "
                                 f"directly inside {blobs} ({LAYOUT_HF_SNAPSHOT} layout)")
        if stat.S_ISDIR(mode):
            raise CannotEvaluate(f"{p} is a symlink to a directory ({place}); this contract reads regular files only")
        if not stat.S_ISREG(mode):
            raise CannotEvaluate(f"{p} is a symlink to a file that is not a regular file ({place}); this contract "
                                 "reads regular files only")
        return open_at(c, FILE_FLAGS, cur), place
    except OSError as e:
        if e.errno in (errno.ENOENT, errno.ENOTDIR):
            raise CannotEvaluate(f"{p} is a dangling symlink: its target {target!r} does not exist") from None
        if e.errno == errno.ELOOP:  # O_NOFOLLOW met a symlink that was not there when the target was looked at
            raise CannotEvaluate(f"{p} changed while it was read: its target became a symlink") from None
        raise CannotEvaluate(f"{p} cannot be followed: {e.strerror}") from None
    finally:
        os.close(cur)


def step(p: str, cur: int, here: str, c: str, blobs: str) -> tuple[str, int | None]:
    """Where the component `c` of the link `p`'s target leads from `here` (open as `cur`), and its mode (None for
    `..`). Refused if it is a symlink: a snapshot file must link straight to its blob, through real directories only."""
    if c == os.pardir:
        return os.path.dirname(here), None
    place = os.path.join(here, c)
    mode = os.stat(c, dir_fd=cur, follow_symlinks=False).st_mode
    if stat.S_ISLNK(mode):
        raise CannotEvaluate(f"{p} is a symlink whose target passes through another symlink, {place}: a snapshot "
                             f"file must link straight to a file in {blobs}")
    return place, mode


def file_digests(root: str) -> ContainerFiles:
    """Every file under `root`, opened once and hashed from that descriptor, which stays open for the verdict.

    A regular file is read where it is. A symlink is refused, except in a Hugging Face snapshot (`hf_snapshot_blobs`),
    where it is followed only straight to a regular file in that repository's `blobs/` (`blob_target`). Any entry
    that is neither a regular file, a directory nor a symlink is refused without being read. The walk is `os.fwalk`'s:
    directories are opened relative to their parent and never through a symlink. Raises CannotEvaluate, with every
    file it opened closed again."""
    real_root = os.path.realpath(root)
    files = ContainerFiles(root)
    try:
        blobs = hf_snapshot_blobs(real_root)
        blobs_id = None
        if blobs:
            fd = os.open(blobs, DIR_FLAGS)
            blobs_id = identity(os.fstat(fd))[:2]
            os.close(fd)
            files.resolution = Resolution(LAYOUT_HF_SNAPSHOT, (blobs,))
        else:
            files.resolution = Resolution(LAYOUT_DIRECTORY, ())
        for dirpath, dirnames, filenames, dir_fd in os.fwalk(real_root, follow_symlinks=False):
            dirnames.sort()
            shown = os.path.join(root, os.path.relpath(dirpath, real_root))
            for name in sorted(filenames + dirnames):
                p = os.path.normpath(os.path.join(shown, name))
                rel = os.path.relpath(os.path.join(dirpath, name), real_root).replace(os.sep, "/")
                mode = os.stat(name, dir_fd=dir_fd, follow_symlinks=False).st_mode
                if stat.S_ISDIR(mode):
                    files.directories.add(rel)
                elif stat.S_ISLNK(mode):
                    if not blobs:
                        raise CannotEvaluate(f"{p} is a symlink; this contract reads regular files only")
                    fd, real = blob_target(p, dir_fd, dirpath, name, blobs, blobs_id)
                    hold(files, rel, fd, p)
                    files.resolution.followed[rel] = real
                elif stat.S_ISREG(mode):
                    try:
                        fd = open_at(name, FILE_FLAGS, dir_fd)
                    except OSError as e:
                        changed = e.errno in (errno.ENOENT, errno.ELOOP)  # gone, or now a symlink, since it was seen
                        raise CannotEvaluate(f"{p} {'changed while it was read' if changed else 'cannot be read'}: "
                                             f"{e.strerror}") from None
                    hold(files, rel, fd, p)
                else:
                    raise CannotEvaluate(f"{p} is not a regular file; this contract reads regular files only")
            dirnames[:] = [d for d in dirnames if os.path.relpath(os.path.join(dirpath, d), real_root)
                           .replace(os.sep, "/") in files.directories]
    except BaseException:
        files.close()
        raise
    return files
