# SPDX-License-Identifier: MIT
"""Proof-carrying E-graph algebraic & recurrence optimizer for ``loopty.derive``.

Bridges Loopty's flat-ID hash-consed :class:`~loopty.ir.arena.TermArena`
(Phase 3 IR foundation, RFC #971) and :mod:`lanky.egraph` (proof-carrying
equality saturation) into :mod:`loopty.derive` with target-aware hardware
cost models (:class:`HardwareExprCost` over
:class:`~loopty.backends.protocol.TargetCaps`).

Design invariants:
- **Zero** ``loopy`` imports anywhere in this module (static or dynamic).
- **Zero** eager ``lanky``, ``pymbolic``, ``islpy``, ``numpy``, or ``sympy``
  imports at module import time.
- **Dual-lanky compatibility**: uses full :mod:`lanky.egraph` equality
  saturation and proof replay when installed (``lanky`` main / ``>=0.13``),
  and degrades cleanly to a minimal verified algebraic adapter when running
  against released ``lanky 0.12.x`` without :mod:`lanky.egraph`.
"""

from __future__ import annotations

from .bridge import (  # noqa: F401
    _egraph_expr_to_dialect,
    _fold_binary_egraph,
    _fold_binary_expr,
    _make_expr_node,
    arena_node_to_egraph_expr,
    arena_to_egraph,
    egraph_to_arena,
)
from .cost import (  # noqa: F401
    HardwareExprCost,
)
from .fallback import (  # noqa: F401
    FallbackEGraph,
    FallbackENode,
    FallbackEquivalenceProof,
    FallbackExpr,
    FallbackProofStep,
    FallbackSaturationStats,
    FallbackVerificationResult,
    _load_lanky_egraph,
    _normalize_fallback_const,
    _render_fallback_expr,
    has_lanky_egraph,
)
from .optimize import (  # noqa: F401
    EGraphKernelResult,
    EGraphOptResult,
    _eval_cost_with_model,
    _is_egraph_expr_like,
    _unwrap_kernel_and_term,
    optimize_expr_egraph,
    optimize_kernel_egraph,
)
from .verify_fallback import (  # noqa: F401
    _POLY_CORE_OPS,
    _abstract_opaque_expr,
    _apply_fma_bottom_up,
    _balanced_add_tree,
    _build_estrin_rules,
    _candidate_polynomial_forms,
    _expand_fma_bottom_up,
    _expr_to_exact_poly,
    _flatten_assoc,
    _intern_opaque_atom,
    _is_nonneg_int_const,
    _lower_small_pows,
    _Monomial,
    _optimize_fallback,
    _Poly,
    _poly_add,
    _poly_mul,
    _resolve_rules,
    _safe_ring_cancel_rules,
    _split_term_by_var,
    _sum_list,
    _verify_fallback_proof,
    _verify_lanky_egraph_proof,
    default_rules,
)

__all__ = [
    "EGraphKernelResult",
    "EGraphOptResult",
    "FallbackEGraph",
    "FallbackENode",
    "FallbackEquivalenceProof",
    "FallbackExpr",
    "FallbackProofStep",
    "FallbackSaturationStats",
    "FallbackVerificationResult",
    "HardwareExprCost",
    "arena_node_to_egraph_expr",
    "arena_to_egraph",
    "default_rules",
    "egraph_to_arena",
    "has_lanky_egraph",
    "optimize_expr_egraph",
    "optimize_kernel_egraph",
]
