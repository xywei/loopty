"""Checking a Lean text against the theorems of ``verified/``.

The Lean files are part of the package. They are compiled once for each version of
Lean, into loopty's cache directory.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

__all__ = ["AXIOMS", "Checked", "LeanMissing", "check", "directory", "find_lean"]

#: Lean's own axioms. ``sorryAx`` and ``Lean.ofReduceBool`` are not among them.
AXIOMS = frozenset({"propext", "Classical.choice", "Quot.sound"})

#: The files a statement about a value needs, each after those it imports.
VALUES = (
    "Program", "Value", "Rounding", "Run", "Exact", "Judge", "Standard", "Within",
    "Enclose", "Written",
)


class LeanMissing(RuntimeError):
    """Lean cannot be run here, with the reason."""


@dataclass(frozen=True)
class Checked:
    """What Lean said of a text.

    Attributes:
        accepted: Whether every theorem in it was proved, from :data:`AXIOMS` only.
        said: Lean's messages.
        axioms: The axioms its ``#print axioms`` lines name.
        seconds: How long Lean took, without compiling the theorems.
        version: The version of Lean.
    """

    accepted: bool
    said: str
    axioms: tuple[str, ...]
    seconds: float
    version: str


#: The label of an answer that a clock decided: another machine may give another.
TIMED_OUT = "timed out (machine-dependent)"


def out_of_heartbeats(said: str) -> bool:
    """Whether Lean stopped at its own count of steps, the same on every machine."""
    return "(deterministic) timeout" in said


def directory() -> Path:
    """Where the Lean files are, in an install or in a checkout."""
    here = Path(__file__).resolve()
    for place in (here.parents[1] / "_verified", here.parents[3] / "verified"):
        if place.joinpath("Program.lean").is_file():
            return place
    raise LeanMissing("the Lean files of loopty are not installed")


def find_lean() -> tuple[str, str]:
    """The command and the version of Lean, or :class:`LeanMissing`."""
    found = shutil.which("lean")
    if found is None:
        raise LeanMissing("Lean is not installed")
    if os.environ.get("LANKY_LEAN_DISABLE"):
        raise LeanMissing("LANKY_LEAN_DISABLE is set")
    try:
        said = subprocess.run(
            [found, "--version"], capture_output=True, text=True, timeout=60
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise LeanMissing(f"{found} does not run: {exc}") from exc
    version = re.search(r"version (\S+?),", said.stdout)
    if said.returncode or version is None:
        raise LeanMissing(f"{found} does not run: {said.stderr.strip()}")
    return found, version[1]


def _run(command: list[str], path: Path, cwd: Path, timeout: float) -> tuple[int, str]:
    done = subprocess.run(
        command, cwd=cwd, env={**os.environ, "LEAN_PATH": str(path)},
        capture_output=True, text=True, timeout=timeout,
    )
    return done.returncode, done.stdout + done.stderr


def _compiled(lean: str, version: str, modules: tuple[str, ...]) -> Path:
    """The directory of the compiled files, made once for each version of Lean."""
    from loopty.backends.disk_cache import cache_root

    source = directory()
    digest = hashlib.sha256(version.encode())
    for name in modules:
        digest.update(source.joinpath(f"{name}.lean").read_bytes())
    root = cache_root() or Path(tempfile.gettempdir()) / f"loopty-{os.getuid()}"
    done = root / "lean" / digest.hexdigest()[:24]
    if done.is_dir():
        return done
    done.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    made = Path(tempfile.mkdtemp(dir=done.parent))
    try:
        for name in modules:
            command = [lean, "-o", str(made / f"{name}.olean"), f"{name}.lean"]
            code, said = _run(command, made, source, 600)
            if code:
                raise LeanMissing(
                    f"Lean {version} does not accept loopty's {name}.lean, which is "
                    f"written for Lean 4.29.1: {said.strip()[:300]}"
                )
        try:
            made.rename(done)
        except OSError:  # another process was first
            if not done.is_dir():
                raise
    finally:
        shutil.rmtree(made, ignore_errors=True)
    return done


def check(
    text: str, *, modules: tuple[str, ...] = VALUES, timeout: float = 300
) -> Checked:
    """Give ``text`` to Lean.

    Raises :class:`LeanMissing` where Lean cannot run, and
    :class:`subprocess.TimeoutExpired` after ``timeout`` seconds. Lean stops
    first at its heartbeats, unless the machine is slow (:func:`out_of_heartbeats`).
    """
    lean, version = find_lean()
    path = _compiled(lean, version, modules)
    with tempfile.TemporaryDirectory(prefix="loopty-lean-") as scratch:
        file = Path(scratch) / "Statement.lean"
        file.write_text(text, encoding="utf-8")
        begun = time.perf_counter()
        code, said = _run([lean, str(file)], path, Path(scratch), timeout)
        seconds = time.perf_counter() - begun
    lists = re.findall(r"depends on axioms: \[([^\]]*)\]", said)
    axioms = {name for each in lists for name in re.split(r",\s*", each) if name}
    accepted = not code and axioms <= AXIOMS and "sorry" not in said
    return Checked(accepted, said, tuple(sorted(axioms)), seconds, version)
