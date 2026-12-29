"""Compile-time-pruned Geometric / Clifford Algebra ``Cl(p, q, r)`` for Loopty.

Write dimension-independent geometric algebra expressions once (reflections,
rotors, wedge/inner products, duals, rigid PGA motors, Minkowski boosts) and
compile them down to minimal, ``Real``-polymorphic scalar FMAs in Loopty
``@kernel``s with zero multivector array bloat.

Heavy dependencies (``numpy``, ``loopy``, ``islpy``, ``lanky``, ``pymbolic``)
are imported lazily inside functions so importing this module preserves
Loopty's zero-heavy-import startup boundary.
"""

from __future__ import annotations

from .algebra import (
    CliffordAlgebra as CliffordAlgebra,
)
from .algebra import (
    Signature as Signature,
)
from .algebra import (
    _compute_cayley_sign as _compute_cayley_sign,
)
from .lowering import (
    DERIVE_METHODS as DERIVE_METHODS,
)
from .lowering import (
    BladePruningStats as BladePruningStats,
)
from .lowering import (
    LoweredCliffordExpr as LoweredCliffordExpr,
)
from .lowering import (
    _resolve_input_masks as _resolve_input_masks,
)
from .lowering import (
    derive_clifford_kernel as derive_clifford_kernel,
)
from .lowering import (
    lower_clifford_expr as lower_clifford_expr,
)
from .lowering import (
    verify_clifford_identities as verify_clifford_identities,
)
from .multivector import (
    Multivector as Multivector,
)
from .multivector import (
    _conjugate_sign as _conjugate_sign,
)
from .multivector import (
    _involute_sign as _involute_sign,
)
from .multivector import (
    _reverse_sign as _reverse_sign,
)
from .multivector import (
    reflect as reflect,
)
from .multivector import (
    rotate as rotate,
)
from .multivector import (
    rotor_between as rotor_between,
)
from .multivector import (
    rotor_from_plane as rotor_from_plane,
)
from .scalars import (
    _is_exact_neg_one as _is_exact_neg_one,
)
from .scalars import (
    _is_exact_one as _is_exact_one,
)
from .scalars import (
    _is_exact_zero as _is_exact_zero,
)
from .scalars import (
    _is_numeric as _is_numeric,
)
from .scalars import (
    _is_symbolic as _is_symbolic,
)
from .scalars import (
    _scalar_add as _scalar_add,
)
from .scalars import (
    _scalar_cos as _scalar_cos,
)
from .scalars import (
    _scalar_div as _scalar_div,
)
from .scalars import (
    _scalar_mul as _scalar_mul,
)
from .scalars import (
    _scalar_neg as _scalar_neg,
)
from .scalars import (
    _scalar_scale as _scalar_scale,
)
from .scalars import (
    _scalar_sin as _scalar_sin,
)
from .scalars import (
    _scalar_sqrt as _scalar_sqrt,
)
from .scalars import (
    _scalar_sub as _scalar_sub,
)
from .simplify import (
    _as_poly as _as_poly,
)
from .simplify import (
    _count_ops as _count_ops,
)
from .simplify import (
    _expr_key as _expr_key,
)
from .simplify import (
    _extract_cse as _extract_cse,
)
from .simplify import (
    _float_or_int as _float_or_int,
)
from .simplify import (
    _poly_to_expr as _poly_to_expr,
)
from .simplify import (
    _render_python_expr as _render_python_expr,
)
from .simplify import (
    _simplify_expr as _simplify_expr,
)

__all__ = [
    "BladePruningStats",
    "CliffordAlgebra",
    "DERIVE_METHODS",
    "LoweredCliffordExpr",
    "Multivector",
    "Signature",
    "derive_clifford_kernel",
    "lower_clifford_expr",
    "reflect",
    "rotate",
    "rotor_between",
    "rotor_from_plane",
    "verify_clifford_identities",
]
