"""Compiler and library identity for compiled artifact evidence."""

from __future__ import annotations

import contextlib
import importlib.metadata
import platform as _stdlib_platform

#: The packages whose versions are part of a platform's identity.
_PACKAGES = ("loopty", "loopy", "islpy", "pymbolic", "numpy", "lanky", "codepy")


def compiler_kind(version: str) -> str:
    """``"clang"`` or ``"gcc"`` from a compiler's ``--version`` line; ``"cc"`` else."""
    text = version.lower()
    if "clang" in text:
        return "clang"
    if "gcc" in text or "free software foundation" in text or "(gcc)" in text:
        return "gcc"
    return "cc"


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
