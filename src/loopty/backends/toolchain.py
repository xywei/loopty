"""Compiler and library identity for compiled artifact evidence."""

from __future__ import annotations

import contextlib
import functools
import importlib.metadata
import platform as _stdlib_platform
import subprocess
from pathlib import Path

#: The packages whose versions are part of a platform's identity.
_PACKAGES = ("loopty", "loopy", "islpy", "pymbolic", "numpy", "lanky", "codepy")


#: Makes signed integer overflow wrap round, as numpy's does. Without it C leaves
#: the result undefined, and GCC folds ``x + 1 > x`` to true.
WRAP_FLAG = "-fwrapv"

#: Says that a math library call sets no ``errno``.
MATH_ERRNO_FLAG = "-fno-math-errno"

#: The flags every C build of loopty has, whichever way it is started.
C_FLAGS = (WRAP_FLAG, MATH_ERRNO_FLAG)


def compiler_kind(version: str) -> str:
    """``"clang"`` or ``"gcc"`` from a compiler's ``--version`` line; ``"cc"`` else."""
    text = version.lower()
    if "clang" in text:
        return "clang"
    if "gcc" in text or "free software foundation" in text or "(gcc)" in text:
        return "gcc"
    return "cc"


@functools.lru_cache(maxsize=32)
def detect_compiler_kind(cc: str) -> str:
    """Detect ``"clang"``, ``"gcc"``, or ``"cc"`` from executable or ``--version``."""
    base = Path(str(cc)).name.lower()
    if "clang" in base:
        return "clang"
    if "gcc" in base or "g++" in base:
        return "gcc"
    try:
        proc = subprocess.run(
            [cc, "--version"],
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        first = ((proc.stdout or proc.stderr or "").strip().splitlines() or [""])[0]
        return compiler_kind(first)
    except (OSError, subprocess.SubprocessError):
        return "cc"


def compiler_workarounds(cc: str) -> tuple[str, ...]:
    """The flags that keep the compiler that ``cc`` runs from known faults.

    The compiler is tried once, before its first build, and the answer is kept on
    disk (:mod:`loopty.backends.known_faults`).
    """
    from loopty.backends.known_faults import examine_c_compiler, flags_that_avoid

    return flags_that_avoid(examine_c_compiler(cc), cc)


def build_flags(cc: str) -> tuple[str, ...]:
    """What every C build with ``cc`` starts from: the rules and the workarounds."""
    return (*C_FLAGS, *compiler_workarounds(cc))


def libm() -> str:
    """The C library and its version, ``glibc 2.40``."""
    name, version = _stdlib_platform.libc_ver()
    return f"{name} {version}".strip() or "unknown"


def versions() -> dict[str, str]:
    out = {"python": _stdlib_platform.python_version()}
    for name in _PACKAGES:
        with contextlib.suppress(importlib.metadata.PackageNotFoundError):
            out[name] = importlib.metadata.version(name)
    return out
