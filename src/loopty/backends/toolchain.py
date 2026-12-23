"""Compiler and library identity for compiled artifact evidence."""

from __future__ import annotations

import contextlib
import importlib.metadata
import platform as _stdlib_platform
import re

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


#: The name, packager and version a GCC of any name prints first, as in
#: ``cc (Debian 14.2.0-19) 14.2.0``.
_GCC_VERSION = re.compile(r"\S+ \((?!ICC\)).*?\) (\d+)\.\d")


def workaround_flags(version: str) -> tuple[str, ...]:
    """The flags that keep a compiler from miscompiling loopty's C.

    GCC 14, 15 and 16 split a loop whose first two iterations are special, as
    ``if (j == 0) ... else if (j == 1) ... else ...``, and at ``-O3`` can compute
    an iteration wrongly. No GCC without the fault is known after 13, so every
    later one is built without the pass. ``version`` is the first line of the
    compiler's ``--version``.
    """
    gcc = None if compiler_kind(version) == "clang" else _GCC_VERSION.match(version)
    return ("-fno-split-loops",) if gcc and int(gcc[1]) >= 14 else ()


def compiler_workarounds(cc: str) -> tuple[str, ...]:
    """:func:`workaround_flags` of the compiler that ``cc`` runs, asked once."""
    from loopty.backends.disk_cache import compiler_identity

    return workaround_flags(compiler_identity(cc)[1])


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
