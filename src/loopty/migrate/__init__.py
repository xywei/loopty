"""Automated, proof-backed migration to Loopty.

Provides deterministic lifters for:

- **Loopy** (:func:`from_loopy`)
- **OpenCL C & CUDA C** (:func:`from_opencl`, :func:`from_cuda`)
- **NumPy, SciPy, JAX, Numba, & Cython** (:func:`from_numpy`, :func:`from_scipy`,
  :func:`from_jax`, :func:`from_numba`, :func:`from_cython`)
- **Julia** (:func:`from_julia`)

and a zero-trust verification oracle (:func:`verify_migration`) producing
PR-ready :class:`MigrationCertificate` reports.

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
    "from_cython": ("loopty.migrate.python_lifter", "from_cython"),
    "from_jax": ("loopty.migrate.python_lifter", "from_jax"),
    "from_julia": ("loopty.migrate.julia_lifter", "from_julia"),
    "from_loopy": ("loopty.migrate.loopy_lifter", "from_loopy"),
    "from_numba": ("loopty.migrate.python_lifter", "from_numba"),
    "from_numpy": ("loopty.migrate.python_lifter", "from_numpy"),
    "from_opencl": ("loopty.migrate.c_lifter", "from_opencl"),
    "from_scipy": ("loopty.migrate.python_lifter", "from_scipy"),
    "verify_migration": ("loopty.migrate.verify", "verify_migration"),
}

__all__ = [
    "EquivalenceStatus",
    "MigrationCertificate",
    "MigrationDraft",
    "SourceKind",
    "from_cuda",
    "from_cython",
    "from_jax",
    "from_julia",
    "from_loopy",
    "from_numba",
    "from_numpy",
    "from_opencl",
    "from_scipy",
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
    from loopty.migrate.julia_lifter import from_julia
    from loopty.migrate.loopy_lifter import from_loopy
    from loopty.migrate.python_lifter import (
        from_cython,
        from_jax,
        from_numba,
        from_numpy,
        from_scipy,
    )
    from loopty.migrate.types import (
        EquivalenceStatus,
        MigrationCertificate,
        MigrationDraft,
        SourceKind,
    )
    from loopty.migrate.verify import verify_migration
