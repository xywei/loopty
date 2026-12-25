"""Verified dense linear algebra methods (GEMV, GEMM, TRSV, Cholesky, MGS QR).

Every kernel is declared symbolically over ``Fin[...]`` domains with ``0 REFUTED``
ISL obligations, checked C schedule presets, and NumPy parity references.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from loopty.methods.catalog import Method, MethodRegistry, MethodSpec

if TYPE_CHECKING:
    cholesky: Any
    gemm: Any
    gemv: Any
    qr_mgs: Any
    trsv_lower: Any

__all__ = [
    "METHODS",
    "cholesky",
    "gemm",
    "gemv",
    "make_cholesky_kernel",
    "make_gemm_kernel",
    "make_gemv_kernel",
    "make_qr_mgs_kernel",
    "make_trsv_lower_kernel",
    "qr_mgs",
    "register_methods",
    "trsv_lower",
]


@lru_cache(maxsize=1)
def _linalg_kernels() -> dict[str, Any]:
    """Lazily define and cache the dense linear algebra ``@kernel`` specs."""
    from loopty import Arr, Fin, Real, dims, kernel, reduce_sum
    from loopty.math import sqrt

    m, n, k = dims("m n k")

    @kernel
    def gemv(
        A: Arr[Fin[m], Fin[n], Real],
        x: Arr[Fin[n], Real],
        y: Arr[Fin[m], Real],
    ):
        """Dense matrix-vector product ``y[i] = sum_j A[i, j] * x[j]``."""
        for i in y.dom:
            y[i] = reduce_sum(A[i, j] * x[j] for j in A.dom[i])

    @kernel
    def gemm(
        A: Arr[Fin[m], Fin[k], Real],
        B: Arr[Fin[k], Fin[n], Real],
        C: Arr[Fin[m], Fin[n], Real],
    ):
        """Dense matrix-matrix product ``C[i, j] = sum_t A[i, t] * B[t, j]``."""
        for i, j in C.dom:
            C[i, j] = reduce_sum(A[i, t] * B[t, j] for t in A.dom[i])

    @kernel
    def trsv_lower(
        L: Arr[Fin[n], Fin[n], Real],
        b: Arr[Fin[n], Real],
        x: Arr[Fin[n], Real],
    ):
        """Lower-triangular forward substitution solving ``L x = b``."""
        for i in x.dom:
            x[i] = (
                b[i] - reduce_sum(L[i, j] * x[j] for j in Fin[n] if j < i)
            ) / L[i, i]

    @kernel
    def cholesky(
        A: Arr[Fin[n], Fin[n], Real],
        L: Arr[Fin[n], Fin[n], Real],
    ):
        """Cholesky-Banachiewicz factorization ``A = L L^T`` for SPD ``A``."""
        for i in Fin[n]:
            for j in Fin[n]:
                if j < i:
                    L[i, j] = (
                        A[i, j]
                        - reduce_sum(L[i, p] * L[j, p] for p in Fin[n] if p < j)
                    ) / L[j, j]
                else:
                    if j == i:
                        L[i, i] = sqrt(
                            A[i, i]
                            - reduce_sum(L[i, p] * L[i, p] for p in Fin[n] if p < i)
                        )
                    else:
                        L[i, j] = 0.0

    @kernel
    def qr_mgs(
        A: Arr[Fin[m], Fin[n], Real],
        Q: Arr[Fin[m], Fin[n], Real],
        R: Arr[Fin[n], Fin[n], Real],
    ):
        """Reduced Modified Gram-Schmidt QR factorization ``A = Q R``."""
        for i, j in Q.dom:
            Q[i, j] = A[i, j]
        for r, c in R.dom:
            R[r, c] = 0.0
        for j in Fin[n]:
            for i in Fin[n]:
                if i < j:
                    R[i, j] = reduce_sum(Q[row, i] * Q[row, j] for row in Fin[m])
                    for row2 in Fin[m]:
                        Q[row2, j] = Q[row2, j] - R[i, j] * Q[row2, i]
            R[j, j] = sqrt(reduce_sum(Q[row3, j] * Q[row3, j] for row3 in Fin[m]))
            for row4 in Fin[m]:
                Q[row4, j] = Q[row4, j] / R[j, j]

    return {
        "gemv": gemv,
        "gemm": gemm,
        "trsv_lower": trsv_lower,
        "cholesky": cholesky,
        "qr_mgs": qr_mgs,
    }


def make_gemv_kernel() -> Any:
    """Return the cached declarative ``gemv`` ``@kernel``."""
    return _linalg_kernels()["gemv"]


def make_gemm_kernel() -> Any:
    """Return the cached declarative ``gemm`` ``@kernel``."""
    return _linalg_kernels()["gemm"]


def make_trsv_lower_kernel() -> Any:
    """Return the cached declarative ``trsv_lower`` ``@kernel``."""
    return _linalg_kernels()["trsv_lower"]


def make_cholesky_kernel() -> Any:
    """Return the cached declarative ``cholesky`` ``@kernel``."""
    return _linalg_kernels()["cholesky"]


def make_qr_mgs_kernel() -> Any:
    """Return the cached declarative ``qr_mgs`` ``@kernel``."""
    return _linalg_kernels()["qr_mgs"]


def _schedule_gemv(target: str = "c", *, tile_i: int | None = None, **opts: Any) -> Any:
    from loopty import Schedule

    knl = make_gemv_kernel()
    sched = Schedule(knl, target=target, **opts)
    if tile_i is not None and tile_i > 1:
        sched = sched.split(knl.i, tile_i)
    return sched


def _schedule_gemm(
    target: str = "c",
    *,
    tile_i: int = 8,
    tile_j: int = 8,
    **opts: Any,
) -> Any:
    from loopty import Schedule

    knl = make_gemm_kernel()
    sched = Schedule(knl, target=target, **opts)
    if tile_i > 1 and tile_j > 1:
        sched = sched.tile(knl.i, knl.j, tile_i, tile_j)
    return sched


def _schedule_plain(factory: Any) -> Any:
    def _build(target: str = "c", **opts: Any) -> Any:
        from loopty import Schedule

        return Schedule(factory(), target=target, **opts)

    return _build


@lru_cache(maxsize=16)
def _compiled_linalg(name: str, target: str = "c") -> Any:
    return METHODS[name].compile(target=target)


def _run_gemv(A: Any, x: Any, *, target: str = "c") -> Any:
    import numpy as np

    A_arr = np.ascontiguousarray(A, dtype=np.float64)
    x_arr = np.ascontiguousarray(x, dtype=np.float64)
    y_out = np.zeros(A_arr.shape[0], dtype=np.float64)
    _compiled_linalg("gemv", target)(A=A_arr, x=x_arr, y=y_out)
    return y_out


def _ref_gemv(A: Any, x: Any) -> Any:
    import numpy as np

    return np.asarray(A, dtype=np.float64) @ np.asarray(x, dtype=np.float64)


def _run_gemm(A: Any, B: Any, *, target: str = "c") -> Any:
    import numpy as np

    A_arr = np.ascontiguousarray(A, dtype=np.float64)
    B_arr = np.ascontiguousarray(B, dtype=np.float64)
    C_out = np.zeros((A_arr.shape[0], B_arr.shape[1]), dtype=np.float64)
    _compiled_linalg("gemm", target)(A=A_arr, B=B_arr, C=C_out)
    return C_out


def _ref_gemm(A: Any, B: Any) -> Any:
    import numpy as np

    return np.asarray(A, dtype=np.float64) @ np.asarray(B, dtype=np.float64)


def _run_trsv_lower(L: Any, b: Any, *, target: str = "c") -> Any:
    import numpy as np

    L_arr = np.ascontiguousarray(L, dtype=np.float64)
    b_arr = np.ascontiguousarray(b, dtype=np.float64)
    x_out = np.zeros(b_arr.shape[0], dtype=np.float64)
    _compiled_linalg("trsv_lower", target)(L=L_arr, b=b_arr, x=x_out)
    return x_out


def _ref_trsv_lower(L: Any, b: Any) -> Any:
    import numpy as np

    L_arr = np.tril(np.asarray(L, dtype=np.float64))
    return np.linalg.solve(L_arr, np.asarray(b, dtype=np.float64))


def _run_cholesky(A: Any, *, target: str = "c") -> Any:
    import numpy as np

    A_arr = np.ascontiguousarray(A, dtype=np.float64)
    L_out = np.zeros_like(A_arr)
    _compiled_linalg("cholesky", target)(A=A_arr, L=L_out)
    return L_out


def _ref_cholesky(A: Any) -> Any:
    import numpy as np

    return np.linalg.cholesky(np.asarray(A, dtype=np.float64))


def _run_qr_mgs(A: Any, *, target: str = "c") -> tuple[Any, Any]:
    import numpy as np

    A_arr = np.ascontiguousarray(A, dtype=np.float64)
    m, n = A_arr.shape
    Q_out = np.zeros((m, n), dtype=np.float64)
    R_out = np.zeros((n, n), dtype=np.float64)
    _compiled_linalg("qr_mgs", target)(A=A_arr, Q=Q_out, R=R_out)
    return Q_out, R_out


def _ref_qr_mgs(A: Any) -> tuple[Any, Any]:
    """Reference reduced QR with positive diagonal on R (matching MGS signs)."""
    import numpy as np

    Q, R = np.linalg.qr(np.asarray(A, dtype=np.float64), mode="reduced")
    signs = np.where(np.diag(R) < 0.0, -1.0, 1.0)
    return Q * signs[np.newaxis, :], signs[:, np.newaxis] * R


METHODS: dict[str, Method] = {
    "gemv": Method(
        name="gemv",
        domain="linalg",
        summary="Dense matrix-vector product y = A x.",
        kernel=make_gemv_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.distribute",
            preconditions=("A has shape (m, n) and x has shape (n,)",),
            invariants=(
                "y[i] = sum_{j=0}^{n-1} A[i, j] * x[j] for every i in Fin[m]",
            ),
        ),
        reference=_ref_gemv,
        schedule_builder=_schedule_gemv,
        complexity="O(2 m n) flops, O(m n) bytes",
        runner=_run_gemv,
    ),
    "gemm": Method(
        name="gemm",
        domain="linalg",
        summary="Dense matrix-matrix product C = A B with checked 2D tiling preset.",
        kernel=make_gemm_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.sum_exchange",
            preconditions=("A has shape (m, k) and B has shape (k, n)",),
            invariants=(
                "C[i, j] = sum_{t=0}^{k-1} A[i, t] * B[t, j] over Fin[m] x Fin[n]",
            ),
        ),
        reference=_ref_gemm,
        schedule_builder=_schedule_gemm,
        complexity="O(2 m n k) flops, O(m k + k n + m n) bytes",
        runner=_run_gemm,
    ),
    "trsv_lower": Method(
        name="trsv_lower",
        domain="linalg",
        summary="Lower-triangular forward substitution solving L x = b.",
        kernel=make_trsv_lower_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.lower_triangle_covered_once",
            preconditions=(
                "L is lower-triangular (n, n) with nonzero diagonal L[i, i] != 0",
                "b has shape (n,)",
            ),
            invariants=(
                "L x = b to backward stability O(n eps)",
                "strictly sequential row dependence preserved by ISL",
            ),
        ),
        reference=_ref_trsv_lower,
        schedule_builder=_schedule_plain(make_trsv_lower_kernel),
        complexity="O(n^2) flops, O(n^2 / 2) bytes",
        runner=_run_trsv_lower,
    ),
    "cholesky": Method(
        name="cholesky",
        domain="linalg",
        summary="Cholesky-Banachiewicz L L^T factorization for SPD matrices.",
        kernel=make_cholesky_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.lower_triangle_covered_once",
            preconditions=(
                "A is symmetric positive definite (A = A^T, x^T A x > 0 for x != 0)",
            ),
            invariants=(
                "L is lower triangular with strictly positive diagonal",
                "L L^T = A",
            ),
        ),
        reference=_ref_cholesky,
        schedule_builder=_schedule_plain(make_cholesky_kernel),
        complexity="O(n^3 / 3) flops, O(n^2) bytes",
        runner=_run_cholesky,
    ),
    "qr_mgs": Method(
        name="qr_mgs",
        domain="linalg",
        summary="Reduced Modified Gram-Schmidt QR factorization A = Q R.",
        kernel=make_qr_mgs_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.known.orthogonal_preserves_norm",
            lanky_fallbacks=("lanky.known.sum_exchange",),
            preconditions=(
                "A has shape (m, n) with m >= n and full column rank",
            ),
            invariants=(
                "Q^T Q = I_n (orthonormal columns)",
                "R is upper triangular with positive diagonal",
                "Q R = A",
            ),
        ),
        reference=_ref_qr_mgs,
        schedule_builder=_schedule_plain(make_qr_mgs_kernel),
        complexity="O(2 m n^2) flops, O(m n + n^2) bytes",
        runner=_run_qr_mgs,
    ),
}


def register_methods(registry: MethodRegistry) -> None:
    """Register all dense linear algebra methods in ``registry``."""
    for method in METHODS.values():
        registry.register_method(method)


def __getattr__(name: str) -> Any:
    if name in METHODS:
        knl = _linalg_kernels()[name]
        globals()[name] = knl
        return knl
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
