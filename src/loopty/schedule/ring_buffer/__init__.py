"""ISL-verified ring-buffer storage compaction for Loopty schedules.

Provides :func:`ring_buffer_schedule` (wired onto :meth:`Schedule.ring_buffer`),
which analyzes read-after-write dependence distances along a recurrence or
sliding-window axis using ISL via :mod:`loopty.verify.isl_bridge`, proves no-clobber
safety (``0 REFUTED``), and lowers a temporary buffer into either:

- ``mode="registers"``: explicit shift-register scalar (or tiny fixed-slice)
  temporaries (``buf_r0, buf_r1, ...``) for ``window <= 4`` with zero array
  indexing and zero modulo overhead.
- ``mode="modulo"``: a compacted modulo ring buffer ``buf_ring[k % window, ...]``
  (e.g. reducing ``O(p^3)`` scratch to ``O(p^2)`` or ``O(p)`` to ``O(1)``). ``k``
  counts the steps of the loop, also where the recurrence runs downward, so
  ``unroll(k, window)`` leaves no modulo.

An array of the caller's keeps every value that the loop stores. Its reads in the
loop take the value from the window.

Heavy imports (``islpy``, ``pymbolic``, ``lanky``, ``numpy``) remain strictly
lazy so importing this module preserves Loopty's zero-heavy-import startup
boundary.
"""

from __future__ import annotations

from .analysis import (
    _MAX_REGISTER_SLICE_ELEMS as _MAX_REGISTER_SLICE_ELEMS,
)
from .analysis import (
    _MAX_REGISTER_WINDOW as _MAX_REGISTER_WINDOW,
)
from .analysis import (
    RingBufferAnalysis,
    RingBufferMeta,
    analyze_ring_buffer,
)
from .analysis import (
    _aff_coeff_on_dim as _aff_coeff_on_dim,
)
from .analysis import (
    _cell_text as _cell_text,
)
from .analysis import (
    _check_isl_no_clobber as _check_isl_no_clobber,
)
from .analysis import (
    _collect_reads as _collect_reads,
)
from .analysis import (
    _collect_stmt_reads as _collect_stmt_reads,
)
from .analysis import (
    _domain_dim_extreme_aff as _domain_dim_extreme_aff,
)
from .analysis import (
    _domain_dim_max_aff as _domain_dim_max_aff,
)
from .analysis import (
    _domain_dim_min_aff as _domain_dim_min_aff,
)
from .analysis import (
    _embed_aff_into_space as _embed_aff_into_space,
)
from .analysis import (
    _isl_pw_aff_bounds as _isl_pw_aff_bounds,
)
from .analysis import (
    _lanky_Remainder as _lanky_Remainder,
)
from .analysis import (
    _lanky_Subscript as _lanky_Subscript,
)
from .analysis import (
    _lanky_Var as _lanky_Var,
)
from .analysis import (
    _over_sizes as _over_sizes,
)
from .analysis import (
    _ReadSite as _ReadSite,
)
from .analysis import (
    _resolve_axis_name as _resolve_axis_name,
)
from .analysis import (
    _resolve_buf_name as _resolve_buf_name,
)
from .analysis import (
    _stmt_order_key as _stmt_order_key,
)
from .analysis import (
    _stmt_text as _stmt_text,
)
from .lowering import (
    _extract_outer_domain as _extract_outer_domain,
)
from .lowering import (
    _fresh_name as _fresh_name,
)
from .lowering import (
    _lower_modulo_term as _lower_modulo_term,
)
from .lowering import (
    _lower_registers_term as _lower_registers_term,
)
from .lowering import (
    _rewrite_expr_subscripts as _rewrite_expr_subscripts,
)
from .lowering import (
    _typed_zero as _typed_zero,
)
from .lowering import (
    _with_window_copy as _with_window_copy,
)
from .lowering import (
    _without_settled_guards as _without_settled_guards,
)
from .schedule import ring_buffer_schedule

__all__ = [
    "RingBufferAnalysis",
    "RingBufferMeta",
    "analyze_ring_buffer",
    "ring_buffer_schedule",
]
