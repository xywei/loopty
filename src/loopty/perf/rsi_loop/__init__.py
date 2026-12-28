# SPDX-License-Identifier: MIT
"""Tiered RSI Micro-Optimizer Loop (Phase 3C, RFC #971).

Bridges :class:`~loopty.ir.arena.TermArena`,
:class:`~loopty.backends.protocol.BackendRegistry` /
:class:`~loopty.backends.protocol.TargetCaps`,
zero-``loopy`` :mod:`~loopty.ir.lir` lowering & multi-target emission, and
optional :mod:`lanky.egraph` equality saturation into a fast, proof-carrying
4-tier optimization loop:

- **Tier 0 (µs — Flat-Arena Screening)**: Interns candidate algebraic rewrites
  into :class:`~loopty.ir.arena.TermArena`, deduplicates via $O(1)$ ``NodeId``
  hash-consing, scores every unique DAG under a :class:`TargetCaps`-aware
  analytical cost model, and Pareto-prunes to top-$K$ candidates.
- **Tier 1 (ms — Structural Cache & Verifier Gate)**: Lowers surviving
  candidates via :func:`~loopty.ir.lir.lower_term_to_lir`, checks
  :func:`~loopty.ir.lir.verify_lir` +
  :func:`~loopty.backends.lir_emitters.validate_target_compatibility`, and
  caches verified ``(structural_hash, target)`` entries across RSI iterations.
- **Tier 2 (ms — Zero-``loopy`` Compiled C99 Parity & Micro-Bench)**: Emits
  standalone C99 via :func:`~loopty.ir.lir.emit_c`, compiles with host
  ``cc -O2``, verifies numerical parity against reference inputs, and
  benchmarks surviving candidates.
- **Tier 3 (Proof Receipt)**: Attaches a verified
  :class:`lanky.egraph.EquivalenceProof` (checked via
  :func:`lanky.egraph.verify_proof_with_lanky`) when ``lanky.egraph`` is
  available, or a lightweight pure-Python fallback proof certificate verified
  via exact algebra when running against older ``lanky`` releases.

Design invariants:
- **Zero** ``loopy`` imports anywhere in this module.
- **Zero** eager ``islpy``, ``lanky``, ``pymbolic``, ``numpy``, or ``pyopencl``
  imports at module load time.
"""

from __future__ import annotations

from .candidates import (
    _STRATEGY_LEMMAS as _STRATEGY_LEMMAS,
)
from .candidates import (
    _build_estrin as _build_estrin,
)
from .candidates import (
    _const_value as _const_value,
)
from .candidates import (
    _contract_fma_in_arena as _contract_fma_in_arena,
)
from .candidates import (
    _ensure_float_const as _ensure_float_const,
)
from .candidates import (
    _extract_mul_factors as _extract_mul_factors,
)
from .candidates import (
    _flatten_sum_terms as _flatten_sum_terms,
)
from .candidates import (
    _generate_factored_candidates as _generate_factored_candidates,
)
from .candidates import (
    _generate_polynomial_candidates as _generate_polynomial_candidates,
)
from .candidates import (
    _has_float_leaf as _has_float_leaf,
)
from .candidates import (
    _is_const_number as _is_const_number,
)
from .candidates import (
    _is_one_node as _is_one_node,
)
from .candidates import (
    _is_zero_node as _is_zero_node,
)
from .candidates import (
    _make_fma as _make_fma,
)
from .candidates import (
    _node_depends_on as _node_depends_on,
)
from .candidates import (
    _product_of_factors as _product_of_factors,
)
from .candidates import (
    _RawCandidate as _RawCandidate,
)
from .candidates import (
    _rebuild_node as _rebuild_node,
)
from .candidates import (
    _rewrite_pow_strength_reduce as _rewrite_pow_strength_reduce,
)
from .candidates import (
    _sum_nodes as _sum_nodes,
)
from .certification import (
    _arena_to_abstract_lanky_term as _arena_to_abstract_lanky_term,
)
from .certification import (
    _certify_with_egraph as _certify_with_egraph,
)
from .certification import (
    _certify_with_fallback as _certify_with_fallback,
)
from .certification import (
    _eval_arena_exact_rational as _eval_arena_exact_rational,
)
from .certification import (
    _verify_pair_exact_rational as _verify_pair_exact_rational,
)
from .certification import (
    _verify_pair_with_polynomial_oracle as _verify_pair_with_polynomial_oracle,
)
from .egraph import (
    _arena_to_egraph_expr as _arena_to_egraph_expr,
)
from .egraph import (
    _build_egraph_rules as _build_egraph_rules,
)
from .egraph import (
    _egraph_expr_to_arena as _egraph_expr_to_arena,
)
from .egraph import (
    _EGraphSession as _EGraphSession,
)
from .egraph import (
    _run_egraph_generation as _run_egraph_generation,
)
from .models import (
    _COMMUTATIVE_OPS as _COMMUTATIVE_OPS,
)
from .models import (
    FallbackEquivalenceProof,
    FallbackProofStep,
    FallbackProofVerification,
    RSICandidate,
    RSICostModel,
    RSIReport,
    Tier0Metrics,
    Tier1CacheEntry,
    has_lanky_egraph,
    structural_hash_arena,
)
from .models import (
    _canonical_literal_tag as _canonical_literal_tag,
)
from .models import (
    _load_lanky_egraph as _load_lanky_egraph,
)
from .optimizer import TieredRSIOptimizer
from .runtime import (
    _SCALAR_CTYPES as _SCALAR_CTYPES,
)
from .runtime import (
    _SCALAR_NUMPY_DTYPES as _SCALAR_NUMPY_DTYPES,
)
from .runtime import (
    _benchmark_c_kernel as _benchmark_c_kernel,
)
from .runtime import (
    _compile_c99_shared as _compile_c99_shared,
)
from .runtime import (
    _extract_term_and_stmt as _extract_term_and_stmt,
)
from .runtime import (
    _find_c_compiler as _find_c_compiler,
)
from .runtime import (
    _invoke_c_kernel as _invoke_c_kernel,
)
from .runtime import (
    _merge_c99_units as _merge_c99_units,
)
from .runtime import (
    _prepare_tier2_call_args as _prepare_tier2_call_args,
)
from .runtime import (
    _replace_term_stmt_expr as _replace_term_stmt_expr,
)
from .runtime import (
    _resolve_static_shape as _resolve_static_shape,
)
from .runtime import (
    _synthesize_1d_term as _synthesize_1d_term,
)
from .runtime import (
    _term_context_signature as _term_context_signature,
)

__all__ = [
    "FallbackEquivalenceProof",
    "FallbackProofStep",
    "FallbackProofVerification",
    "RSICandidate",
    "RSICostModel",
    "RSIReport",
    "Tier0Metrics",
    "Tier1CacheEntry",
    "TieredRSIOptimizer",
    "has_lanky_egraph",
    "structural_hash_arena",
]
