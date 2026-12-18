"""Automated, proof-backed migration from Loopy, OpenCL C, and CUDA C to Loopty.

Provides deterministic lifters (:func:`from_loopy`, :func:`from_opencl`,
:func:`from_cuda`) and a zero-trust verification oracle
(:func:`verify_migration`) producing PR-ready :class:`MigrationCertificate`
reports.

All heavy dependencies (``loopy``, ``islpy``, ``pymbolic``, ``pyopencl``) are
imported strictly lazily when invoked so importing :mod:`loopty` or
:mod:`loopty.migrate` stays lightweight.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "EquivalenceStatus": ("loopty.migrate.types", "EquivalenceStatus"),
    "MigrationCertificate": ("loopty.migrate.types", "MigrationCertificate"),
    "MigrationDraft": ("loopty.migrate.types", "MigrationDraft"),
    "SourceKind": ("loopty.migrate.types", "SourceKind"),
    "from_cuda": ("loopty.migrate.c_lifter", "from_cuda"),
    "from_loopy": ("loopty.migrate.loopy_lifter", "from_loopy"),
    "from_opencl": ("loopty.migrate.c_lifter", "from_opencl"),
    "verify_migration": ("loopty.migrate.verify", "verify_migration"),
}

__all__ = [
    "EquivalenceStatus",
    "MigrationCertificate",
    "MigrationDraft",
    "SourceKind",
    "from_cuda",
    "from_loopy",
    "from_opencl",
    "verify_migration",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    mod = importlib.import_module(module_name)
    value = getattr(mod, attr_name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})


if TYPE_CHECKING:
    from loopty.migrate.c_lifter import from_cuda, from_opencl
    from loopty.migrate.loopy_lifter import from_loopy
    from loopty.migrate.types import (
        EquivalenceStatus,
        MigrationCertificate,
        MigrationDraft,
        SourceKind,
    )
    from loopty.migrate.verify import verify_migration
