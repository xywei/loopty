"""Deterministic Python AST lifter: NumPy, SciPy, JAX, Numba, and Cython -> Loopty.

Uses only the Python standard library (:mod:`ast`, :mod:`inspect`, :mod:`re`)
so importing this module pays zero startup cost and requires none of JAX,
Numba, Cython, or SciPy to be installed at lift time.
"""

from __future__ import annotations

from .array_lift import (  # noqa: F401
    _emit_guarded_reduction,
    _eval_int_ast,
    _extract_stencil_slices,
    _get_kw_bool,
    _get_kw_int,
    _lift_array_function,
    _match_reduction_call,
    _parse_einsum_subscripts,
)
from .ast_utils import (  # noqa: F401
    _AST_AUGOPS,
    _AST_BINOPS,
    _AST_CMPOPS,
    _attr_tail,
    _CythonParamInfo,
    _dotted_name,
    _emit_ast_expr,
    _preprocess_cython,
)
from .frontends import (  # noqa: F401
    _extract_python_source,
    _has_loop_or_cuda_body,
    _lift_python_frontend,
    from_cython,
    from_jax,
    from_numba,
    from_numpy,
    from_scipy,
)
from .loop_lift import (  # noqa: F401
    _bound_token,
    _extract_grid_cmp_bounds,
    _is_cuda_grid_call,
    _is_cuda_thread_expr,
    _is_range_call,
    _lift_loop_function,
    _match_py_sum_reduction,
    _shape_ref,
)

__all__ = ["from_cython", "from_jax", "from_numba", "from_numpy", "from_scipy"]
