# SPDX-License-Identifier: MIT
"""Checked small-matrix thread-private LIR linear algebra builders.

When to use / Gotchas:
    - Use for batched small dense solves/inversions/factorizations
      (``k <= ~64``) inside parallel loops — avoids Python/LAPACK call overhead
      and runs thread-safely inside ``#pragma omp parallel for`` with zero heap
      allocations (``AddressSpace.PRIVATE`` stack scratch).
    - Exports: :func:`small_lu_solve`, :func:`small_inv`,
      :func:`small_cholesky_solve`, :func:`small_rrqr_id`, plus statement
      emitters (``emit_small_lu_factor_stmts``, ``emit_small_lu_solve_stmts``,
      ``emit_small_cholesky_solve_stmts``). Supports ``F32``, ``F64``, ``C64``,
      and ``C128``.
    - For large dense matrices (``k > 64``), bind BLAS/LAPACK via
      ``@loopty.foreign`` instead of stack-allocated small-matrix builders.

Example::

    from loopty import LIRSchedule
    from loopty.linalg import small_lu_solve

    knl = small_lu_solve(k=4, dtype="float64", batched=True, parallel=True)
    solve_fn = LIRSchedule(knl).compile(openmp=True)

Evidence:
    ``verify_lir``-checked typed LIR AST (``readback-checked`` on compiled C99;
    numerically verified against NumPy/SciPy reference implementations).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.linalg.cholesky import (
        emit_small_cholesky_solve_stmts as emit_small_cholesky_solve_stmts,
    )
    from loopty.linalg.cholesky import small_cholesky_solve as small_cholesky_solve
    from loopty.linalg.lu import (
        emit_small_lu_factor_stmts as emit_small_lu_factor_stmts,
    )
    from loopty.linalg.lu import (
        emit_small_lu_solve_stmts as emit_small_lu_solve_stmts,
    )
    from loopty.linalg.lu import small_inv as small_inv
    from loopty.linalg.lu import small_lu_solve as small_lu_solve
    from loopty.linalg.rrqr import small_rrqr_id as small_rrqr_id

_EXPORTS: dict[str, str] = {
    "emit_small_cholesky_solve_stmts": "loopty.linalg.cholesky",
    "emit_small_lu_factor_stmts": "loopty.linalg.lu",
    "emit_small_lu_solve_stmts": "loopty.linalg.lu",
    "small_cholesky_solve": "loopty.linalg.cholesky",
    "small_inv": "loopty.linalg.lu",
    "small_lu_solve": "loopty.linalg.lu",
    "small_rrqr_id": "loopty.linalg.rrqr",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is not None:
        mod = importlib.import_module(mod_name)
        val = getattr(mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted({*globals(), *_EXPORTS})
