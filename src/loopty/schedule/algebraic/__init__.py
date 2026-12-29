"""Checked algebraic schedule transforms: symmetric folding.

Provides:
- :func:`fold_symmetric_schedule`: checked even/odd algebraic folding of
  centrosymmetric (and even/odd/alternating/anticentrosymmetric) 1D/ND
  contractions, halving contraction FLOPs per folded axis (2x in 1D, 4x in 2D,
  8x in 3D) with compile-time and runtime symmetry witnesses.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .fold import _fold_symmetric_term as _fold_symmetric_term
from .fold import fold_symmetric_schedule
from .guards import (
    _CENTRO_PARITIES as _CENTRO_PARITIES,
)
from .guards import (
    _VALID_PARITIES as _VALID_PARITIES,
)
from .guards import (
    SymmetricFoldMeta,
    SymmetryGuard,
    SymmetryGuardedCompiled,
    check_matrix_symmetry,
)
from .guards import (
    _symmetrise as _symmetrise,
)
from .matching import (
    _expr_uses_var as _expr_uses_var,
)
from .matching import (
    _flatten_product as _flatten_product,
)
from .matching import (
    _half_extent as _half_extent,
)
from .matching import (
    _make_product as _make_product,
)
from .matching import (
    _match_contractions as _match_contractions,
)
from .matching import (
    _MatchedContraction as _MatchedContraction,
)
from .matching import (
    _mirror_index as _mirror_index,
)
from .matching import (
    _rect_isl_set as _rect_isl_set,
)
from .matching import (
    _replace_var_in_expr as _replace_var_in_expr,
)

if TYPE_CHECKING:
    from loopty.schedule.split_complex import (
        SplitComplexMeta,
        join_complex_outputs,
        split_complex_args,
        split_complex_schedule,
    )

__all__ = [
    "SplitComplexMeta",
    "SymmetricFoldMeta",
    "SymmetryGuard",
    "SymmetryGuardedCompiled",
    "check_matrix_symmetry",
    "fold_symmetric_schedule",
    "join_complex_outputs",
    "split_complex_args",
    "split_complex_schedule",
]


def __getattr__(name: str) -> Any:
    """The names of ``loopty.schedule.split_complex``, which imports numpy."""
    if name in __all__:
        from loopty.schedule import split_complex

        return getattr(split_complex, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
