"""Structured linear algebra and low-rank update derivations (Wave F).

Implements compiler-level mathematical derivations surveyed from *Numerical
Recipes* (3rd Ed., Ch. 2, 9, 10, 11, 13, 20):

- :func:`low_rank_update`: Sherman--Morrison--Woodbury solver
  ``(A + U C V^T)^{-1} b``, with built-in specializations for:
  - ``"cyclic_tridiag"``: $O(N)$ periodic tridiagonal Thomas via rank-1 corner split
  - ``"woodbury"`` / ``"sherman_morrison"``: general rank-$k$ / rank-1 update
  - ``"broyden"`` / ``"broyden_inverse"``: Broyden rank-1 quasi-Newton Jacobian update
  - ``"lbfgs"``: $O(mN)$ L-BFGS two-loop matrix-free inverse-Hessian-vector product
- :func:`levinson_toeplitz`: $O(N^2)$ / $O(N)$-storage Levinson--Durbin symmetric
  and general Toeplitz solvers, plus Björck--Pereyra $O(N^2)$ Vandermonde solvers
  (both dual polynomial-coefficient and primal moment-weight forms).
- :func:`cyclic_reduction`: $O(\\log_2 N)$-depth parallel cyclic-reduction (PCR)
  tridiagonal solver (GPU/SIMD-parallel counterpart to sequential Thomas).
- :func:`householder_reflect`: overflow/underflow-safe Parlett Householder
  reflector $(v, \beta)$ and compact WY block representation $I - W Y^T$.
- :func:`iterative_refine`: mixed-precision linear solve (FP32 partial-pivoting
  LU factor/solve + FP64 residual refinement loop converging to FP64 accuracy in
  2--3 iterations).

Every derivation produces an executable, Native-C-compilable Loopty ``@kernel``,
verifies all ISL obligations (``0 REFUTED``), attaches structured
:class:`TransformEvidence` with Lanky ledger :class:`~lanky.ledger.Fact` records,
and registers a method wrapper in :data:`DERIVE_METHODS` for seamless attachment
to :class:`loopty.derive.Derivation`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from .core import (
    DerivedKernel as DerivedKernel,
)
from .core import (
    K as K,
)
from .core import (
    M as M,
)
from .core import (
    N as N,
)
from .core import (
    P as P,
)
from .core import (
    TransformEvidence as TransformEvidence,
)
from .core import (
    _adapt_derivation_method as _adapt_derivation_method,
)
from .core import (
    _build_evidence as _build_evidence,
)
from .factorizations import (
    _cyclic_reduction_tridiag_kernel as _cyclic_reduction_tridiag_kernel,
)
from .factorizations import (
    _householder_apply_wy_kernel as _householder_apply_wy_kernel,
)
from .factorizations import (
    _householder_compact_wy_kernel as _householder_compact_wy_kernel,
)
from .factorizations import (
    _householder_reflector_kernel as _householder_reflector_kernel,
)
from .factorizations import (
    _make_iterative_refine_kernel as _make_iterative_refine_kernel,
)
from .factorizations import (
    cyclic_reduction as cyclic_reduction,
)
from .factorizations import (
    householder_reflect as householder_reflect,
)
from .factorizations import (
    iterative_refine as iterative_refine,
)
from .solvers import (
    _bjorck_pereyra_dual_kernel as _bjorck_pereyra_dual_kernel,
)
from .solvers import (
    _bjorck_pereyra_primal_kernel as _bjorck_pereyra_primal_kernel,
)
from .solvers import (
    _broyden_inverse_kernel as _broyden_inverse_kernel,
)
from .solvers import (
    _broyden_jacobian_kernel as _broyden_jacobian_kernel,
)
from .solvers import (
    _cyclic_tridiag_thomas_kernel as _cyclic_tridiag_thomas_kernel,
)
from .solvers import (
    _lbfgs_two_loop_kernel as _lbfgs_two_loop_kernel,
)
from .solvers import (
    _levinson_general_kernel as _levinson_general_kernel,
)
from .solvers import (
    _levinson_symmetric_kernel as _levinson_symmetric_kernel,
)
from .solvers import (
    _sherman_morrison_rank1_kernel as _sherman_morrison_rank1_kernel,
)
from .solvers import (
    _woodbury_rank_k_kernel as _woodbury_rank_k_kernel,
)
from .solvers import (
    levinson_toeplitz as levinson_toeplitz,
)
from .solvers import (
    low_rank_update as low_rank_update,
)
from .sparse import (
    PackedSparseBlock as PackedSparseBlock,
)
from .sparse import (
    SparseCompressionError as SparseCompressionError,
)
from .sparse import (
    _make_sparse_matvec_kernel as _make_sparse_matvec_kernel,
)
from .sparse import (
    _packed_values as _packed_values,
)
from .sparse import (
    pack_sparse_verified as pack_sparse_verified,
)
from .sparse import (
    sparse_matvec as sparse_matvec,
)
from .sparse import (
    sparsify_table as sparsify_table,
)

# =========================================================================

DERIVE_METHODS: dict[str, Callable[..., Any]] = {
    "low_rank_update": _adapt_derivation_method(low_rank_update),
    "levinson_toeplitz": _adapt_derivation_method(levinson_toeplitz),
    "cyclic_reduction": _adapt_derivation_method(cyclic_reduction),
    "householder_reflect": _adapt_derivation_method(householder_reflect),
    "iterative_refine": _adapt_derivation_method(iterative_refine),
    "sparse_matvec": _adapt_derivation_method(sparse_matvec),
}

__all__ = [
    "DERIVE_METHODS",
    "DerivedKernel",
    "PackedSparseBlock",
    "SparseCompressionError",
    "TransformEvidence",
    "cyclic_reduction",
    "householder_reflect",
    "iterative_refine",
    "levinson_toeplitz",
    "low_rank_update",
    "pack_sparse_verified",
    "sparse_matvec",
    "sparsify_table",
]
