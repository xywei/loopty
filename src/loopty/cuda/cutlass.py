"""CUTLASS's headers, by a pinned commit: fetched and checked, or found.

The CUDA target's collectives call CuTe, which is part of CUTLASS. loopty does
not ship CUTLASS: its ``include/`` is 845 files and 27.5 MB, and a copy kept in
loopty would go stale without saying so. Instead loopty names one commit of
CUTLASS, the one its collectives are tested with (:data:`COMMIT`, the v4.9.0
release), and finds the headers in one of two ways:

* ``LOOPTY_CUTLASS_DIR`` names a CUTLASS checkout or an unpacked archive, the
  directory that holds ``include/cute``. Use it on a machine without network
  access, or to try another CUTLASS.
* Otherwise :func:`fetch` downloads GitHub's archive of :data:`COMMIT`, checks
  its SHA-256 against :data:`ARCHIVE_SHA256`, and unpacks ``include/`` and
  ``LICENSE.txt`` into ``$XDG_CACHE_HOME/loopty/cutlass/<commit>/``, a
  directory made for its owner alone. :func:`fetch` takes an archive already
  downloaded too, checked the same way. Nothing is downloaded unless
  :func:`fetch` is called: a build that finds no CUTLASS stops and says how to
  get one. A fetched copy is used only while it is the user's alone and the
  pinned commit's, byte for byte, since its headers are compiled into device
  code; one that was changed, or that others can write, is refused.

Which CUTLASS a build used is part of the build's key
(:mod:`loopty.cuda.build`), and it is read from the headers, not taken on
trust: :func:`checkout` hashes every file under ``include/``, and names the
commit only where it can show it. The headers are the pinned commit's when
their digest is :data:`INCLUDE_SHA256`; a git checkout's commit is what git
says, marked as changed where git sees changes under ``include/``; and an
unpacked archive of some other commit has no commit loopty can show, only its
digest. A CUTLASS named in ``LOOPTY_CUTLASS_DIR`` that is not the pinned one
is used, and said once (:class:`OtherCutlass`).
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import warnings
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "ARCHIVE_SHA256",
    "COMMIT",
    "INCLUDE_SHA256",
    "Checkout",
    "OtherCutlass",
    "checkout",
    "fetch",
    "find",
]

#: The CUTLASS commit loopty's collectives are written for and tested with:
#: the v4.9.0 release.
COMMIT = "0383f97e16189dd5872503395e2f9be7dcf26c3f"

#: The release's name, for messages.
RELEASE = "v4.9.0"

#: The SHA-256 of GitHub's archive of :data:`COMMIT`, as fetched when the pin
#: was made. GitHub does not promise that a generated archive's bytes never
#: change; if they do, :func:`fetch` refuses the archive, and a checkout of
#: the commit in ``LOOPTY_CUTLASS_DIR`` is the way on.
ARCHIVE_SHA256 = "d8aae2b68038c3d5b125c0ffbf7fbe5588b1576f36590c855b748395ef848c29"

#: The digest :func:`include_digest` gives for :data:`COMMIT`'s ``include/``.
INCLUDE_SHA256 = "cf970267ad687fdff3b32040d0e80b2371e3f454db67c583eadab1314de2b846"

#: GitHub's archive of a commit.
ARCHIVE_URL = "https://github.com/NVIDIA/cutlass/archive/{commit}.tar.gz"

#: The environment variable naming a CUTLASS directory.
ENVIRONMENT = "LOOPTY_CUTLASS_DIR"

#: The file :func:`fetch` leaves beside what it unpacked.
_RECORD = "loopty-cutlass.json"


class OtherCutlass(UserWarning):
    """The CUTLASS found is not the commit loopty's collectives are tested with.

    It is used: its headers' digest is in every build's key, so its builds are
    its own. Whether the collectives mean on it what they mean on the pinned
    commit is not known until their device tests are run on it.
    """


@dataclass(frozen=True)
class Checkout:
    """A CUTLASS directory, and what loopty could show about it.

    * ``root``: the directory holding ``include/cute``;
    * ``include_sha256``: the digest of every file under ``include/``
      (:func:`include_digest`);
    * ``commit``: the commit, where it can be shown, else ``None``;
    * ``shown_by``: how: ``"the pinned headers"`` (the digest is
      :data:`INCLUDE_SHA256`), ``"git"`` (git's ``HEAD`` of a checkout), or
      ``None``;
    * ``changed``: git sees changes under ``include/`` from that commit.
    """

    root: Path
    include_sha256: str
    commit: str | None
    shown_by: str | None
    changed: bool = False

    @property
    def include(self) -> Path:
        return self.root / "include"

    @property
    def pinned(self) -> bool:
        """These are the pinned commit's headers, byte for byte."""
        return self.include_sha256 == INCLUDE_SHA256

    def describe(self) -> str:
        """The commit in words, as a build's record and messages give it."""
        if self.commit is None:
            return f"an unknown commit (headers {self.include_sha256[:12]})"
        text = self.commit[:12]
        if self.changed:
            text += " with changes under include/"
        return text

    def key(self) -> str:
        """What a build's key takes from this CUTLASS."""
        return "\0".join((self.include_sha256, self.commit or "", str(self.changed)))


def include_digest(include: Path) -> str:
    """SHA-256 over every file under ``include`` (its path and its bytes), in order."""
    digest = hashlib.sha256()
    for path in sorted(p for p in include.rglob("*") if p.is_file()):
        name = path.relative_to(include).as_posix().encode()
        data = path.read_bytes()
        digest.update(len(name).to_bytes(8, "little") + name)
        digest.update(len(data).to_bytes(8, "little") + data)
    return digest.hexdigest()


def _signature(include: Path) -> tuple[int, int, int]:
    """How many files, their total size and newest change: cheap to read."""
    count = size = newest = 0
    for path in include.rglob("*"):
        status = path.stat()
        count += 1
        size += status.st_size
        newest = max(newest, status.st_mtime_ns)
    return count, size, newest


def checkout(root: str | os.PathLike[str]) -> Checkout:
    """What loopty can show about the CUTLASS at ``root``; refused in words if none."""
    root = Path(root).expanduser().resolve()
    include = root / "include"
    if not (include / "cute" / "tensor.hpp").is_file():
        raise FileNotFoundError(
            f"{root} has no include/cute/tensor.hpp: name the top of a CUTLASS "
            "checkout or unpacked archive, the directory that holds include/cute"
        )
    return _checkout(root, _signature(include))


@functools.cache
def _checkout(root: Path, signature: tuple[int, int, int]) -> Checkout:
    digest = include_digest(root / "include")
    if digest == INCLUDE_SHA256:
        return Checkout(root, digest, COMMIT, "the pinned headers")
    commit, changed = _git_commit(root)
    if commit is not None:
        return Checkout(root, digest, commit, "git", changed)
    return Checkout(root, digest, None, None)


def _git_commit(root: Path) -> tuple[str | None, bool]:
    """``HEAD`` of the git checkout at ``root``, and whether ``include/`` differs."""
    if not (root / ".git").exists() or shutil.which("git") is None:
        return None, False
    try:
        head = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--verify", "HEAD"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--", "include"],
            check=True, capture_output=True, text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None, False
    return head or None, bool(status)


def _fetched_directory() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join("~", ".cache")
    return Path(base).expanduser() / "loopty" / "cutlass" / COMMIT


def _kept_copy() -> Checkout | None:
    """The copy :func:`fetch` kept, if there is one, and it is safe to compile.

    Its headers are compiled into device code, so loopty uses the copy only
    where it is what :func:`fetch` made: the directory, the one above it and
    everything inside are the user's alone (owned by the user, written by no
    one else; the same rule as the build cache's, :mod:`loopty.build_cache`),
    and the headers are the pinned commit's, byte for byte. A copy that is
    not is refused in words, with how to get a good one. ``None`` where
    nothing was fetched.
    """
    from loopty.build_cache import _not_alone

    kept = _fetched_directory()
    if not (kept / "include" / "cute" / "tensor.hpp").is_file():
        return None
    redo = (f"Remove {kept}, then run `python -m loopty.cuda.cutlass` to fetch "
            f"it again (or set {ENVIRONMENT} to a CUTLASS checkout)")
    for where in (kept.parent, kept):
        why = _not_alone(os.stat(where))
        if why is not None:
            raise PermissionError(
                f"the fetched CUTLASS in {kept} is not used: {where} {why}, and "
                f"its headers are compiled into the kernels. {redo}"
            )
    for below, folders, files in os.walk(kept):
        for name in (*folders, *files):
            path = Path(below) / name
            why = _not_alone(os.lstat(path))
            if why is not None:
                raise PermissionError(
                    f"the fetched CUTLASS in {kept} is not used: {path} {why}, "
                    f"and its headers are compiled into the kernels. {redo}"
                )
    found = checkout(kept)
    if not found.pinned:
        raise ValueError(
            f"the fetched CUTLASS in {kept} is not the copy loopty made: its "
            f"headers' digest is {found.include_sha256[:12]}, not the pinned "
            f"{INCLUDE_SHA256[:12]}, so a file in it has changed or been added, "
            f"and its headers are compiled into the kernels. {redo}"
        )
    return found


#: The directories :func:`find` has warned of in this process.
_SAID: set[str] = set()


def find() -> Checkout:
    """The CUTLASS a build uses: ``LOOPTY_CUTLASS_DIR``, or what :func:`fetch` kept.

    Refused in words where there is neither. A CUTLASS named in
    ``LOOPTY_CUTLASS_DIR`` other than the pinned commit is used and said once
    (:class:`OtherCutlass`); a fetched copy is used only if it is the user's
    alone and the pinned commit's, byte for byte (:func:`fetch`).
    """
    named = os.environ.get(ENVIRONMENT, "").strip()
    if named:
        found = checkout(named)
    else:
        found = _kept_copy()
        if found is None:
            raise FileNotFoundError(
                "the CUDA target's collectives call CuTe, which is part of "
                "CUTLASS and is not shipped with loopty. Fetch the CUTLASS "
                f"loopty is tested with ({RELEASE}, commit {COMMIT[:12]}) with "
                "loopty.cuda.cutlass.fetch(), or "
                f"`python -m loopty.cuda.cutlass`, or set {ENVIRONMENT} to a "
                "CUTLASS checkout (the directory that holds include/cute)"
            )
    if not found.pinned and str(found.root) not in _SAID:
        _SAID.add(str(found.root))
        warnings.warn(
            f"the CUTLASS in {found.root} is {found.describe()}, not the "
            f"{RELEASE} release loopty's collectives are tested with "
            f"({COMMIT[:12]}). It is used, and its builds are kept apart from "
            "the pinned one's; run the CUDA device tests to know the "
            "collectives hold on it",
            OtherCutlass,
            stacklevel=2,
        )
    return found


def fetch(archive: str | os.PathLike[str] | None = None) -> Checkout:
    """Download, check and unpack the pinned CUTLASS; return it.

    ``archive`` is a copy of GitHub's archive of :data:`COMMIT` already on
    disk, for a machine that cannot download it; otherwise it is downloaded
    from :data:`ARCHIVE_URL`. Either is checked against
    :data:`ARCHIVE_SHA256` before anything is unpacked, and refused in words
    if it differs. ``include/`` and ``LICENSE.txt`` are unpacked into
    ``$XDG_CACHE_HOME/loopty/cutlass/<commit>/``, made for its owner alone,
    and their digest is checked against :data:`INCLUDE_SHA256`. A copy
    already there is returned if it is still that: the user's alone and the
    pinned headers; otherwise it is refused in words (:func:`find` does the
    same).
    """
    target = _fetched_directory()
    found = _kept_copy()
    if found is not None:
        return found
    target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    staging = Path(tempfile.mkdtemp(dir=target.parent, prefix=f".{COMMIT[:12]}-"))
    try:
        path = staging / "cutlass.tar.gz"
        if archive is None:
            url = ARCHIVE_URL.format(commit=COMMIT)
            with urllib.request.urlopen(url, timeout=120) as response, \
                    path.open("wb") as out:
                shutil.copyfileobj(response, out)
        else:
            shutil.copyfile(archive, path)
        sha = _sha256(path)
        if sha != ARCHIVE_SHA256:
            raise ValueError(
                f"the CUTLASS archive's SHA-256 is {sha}, not the pinned "
                f"{ARCHIVE_SHA256}: it is not the archive loopty was tested "
                "with, so nothing was unpacked. GitHub may have regenerated "
                f"it; a git checkout of commit {COMMIT} named in "
                f"{ENVIRONMENT} works without it"
            )
        unpacked = staging / "cutlass"
        _unpack(path, unpacked)
        path.unlink()
        digest = include_digest(unpacked / "include")
        if digest != INCLUDE_SHA256:
            raise ValueError(
                f"the CUTLASS archive unpacked to headers of digest {digest}, "
                f"not the pinned {INCLUDE_SHA256}; nothing was kept"
            )
        (unpacked / _RECORD).write_text(json.dumps({
            "commit": COMMIT, "archive_sha256": sha, "include_sha256": digest,
        }, indent=1) + "\n")
        _make_private(unpacked)
        try:
            unpacked.rename(target)
        except OSError:
            if not (target / "include" / "cute" / "tensor.hpp").is_file():
                raise  # not another process's copy: a real failure
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    found = _kept_copy()  # another process's copy gets the same check
    assert found is not None
    return found


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _make_private(root: Path) -> None:
    """Make everything under ``root`` its owner's alone, whatever the umask.

    The archive's mode bits for files are cleared of group and world write on
    unpacking, but its directories take the umask's (a group-writable ``775``
    under a umask of ``002``), and :func:`find` refuses a directory others may
    write.
    """
    for below, folders, files in os.walk(root):
        for name in folders:
            (Path(below) / name).chmod(0o700)
        for name in files:
            (Path(below) / name).chmod(0o600)
    root.chmod(0o700)


def _unpack(archive: Path, into: Path) -> None:
    """``include/`` and ``LICENSE.txt`` of GitHub's archive, without its top folder."""
    into.mkdir(mode=0o700)
    with tarfile.open(archive, "r:gz") as tar:
        members = []
        for member in tar.getmembers():
            parts = member.name.split("/", 1)
            if len(parts) != 2:
                continue
            rest = parts[1]
            if not (rest == "LICENSE.txt" or rest.startswith("include/")):
                continue
            if not (member.isfile() or member.isdir()):
                continue
            member.name = rest
            members.append(member)
        tar.extractall(into, members=members, filter="data")


def main() -> None:
    """``python -m loopty.cuda.cutlass [archive]``: fetch the pinned CUTLASS."""
    import sys

    found = fetch(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"CUTLASS {RELEASE} ({found.describe()}) in {found.root}")


if __name__ == "__main__":
    main()
