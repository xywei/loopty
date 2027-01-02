# ruff: noqa: F821
# mypy: disable-error-code="type-arg,valid-type"
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportUnboundVariable=false, reportAttributeAccessIssue=false
"""Verified batched small-block linear algebra kernels and checked schedules.

Every kernel uses symbolic ``Dim`` axes, dtype polymorphism over
``T = DType("T", default=Real, kind="floating")`` (pure mathematical ``Real``
by default, lowerable via ``Schedule.precision(...)`` or ``knl[np.float32]`` /
``knl[np.float64]``), body-local ``Arr[...]`` temporaries only (zero ``Scratch``
params), ``0 REFUTED`` obligations under ``IslOracle()``, ``0``
``lint_numerics`` cancellation findings, and lazy ``@lru_cache`` construction
with zero heavy top-level imports.

Primitives:
- ``batched_gemm``: General batched matrix multiply
  ``(B, M, K) @ (B, K, N) -> (B, M, N)``.
- ``batched_matvec``: Batched matrix-vector multiply
  ``(B, M, N) @ (B, N) -> (B, M)``.
- ``batched_cholesky``: Batched SPD Cholesky factorization ``A = L L^T``
  (lower triangular ``L`` with strict upper triangle explicitly zeroed).
- ``batched_trsm_lower``: Batched lower-triangular solve ``L X = B``.
- ``batched_trsm_upper``: Batched upper-triangular solve ``U X = B``.
- ``batched_cholesky_solve``: Fused batched SPD linear solve ``A X = B`` via
  Cholesky factorization and forward/back substitution.
- ``batched_lu_nopivot``: Batched Doolittle LU factorization ``A = L U``
  (unit lower ``L``, upper ``U``) for nonsingular / diagonally dominant blocks.
- ``batched_lu_solve``: Batched linear solve ``A X = B`` via Doolittle LU.
- ``batched_qr_mgs``: Batched Modified Gram-Schmidt QR factorization
  ``A = Q R`` for ``(B, M, N)`` with ``M >= N``.
- ``batched_qr_solve``: Batched linear / least-squares solve
  ``min ||A X - B||_2`` via Modified Gram-Schmidt QR.

Checked schedule factories (supporting ``target="c"``, ``"wasm"``, ``"opencl"``,
``"cuda"``, ``"cuda:sm_80"`` / ``"cuda:sm_90a"`` / ``"cuda:sm_100a"``, and
:class:`loopty.backends.cuda.CudaTarget` instances):
- ``schedule_batched_gemm``
- ``schedule_batched_matvec``
- ``schedule_batched_cholesky``
- ``schedule_batched_trsm_lower``
- ``schedule_batched_trsm_upper``
- ``schedule_batched_cholesky_solve``
- ``schedule_batched_lu_nopivot``
- ``schedule_batched_lu_solve``
- ``schedule_batched_qr_mgs``
- ``schedule_batched_qr_solve``

Multi-stage bundle builder:
- ``batched_linalg_bundle``: Single-``.so`` :class:`loopty.StageBundle`
  combining checked schedules for batched small-block linear algebra.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any, no_type_check

if TYPE_CHECKING:
    batched_cholesky: Any
    batched_cholesky_solve: Any
    batched_gemm: Any
    batched_lu_nopivot: Any
    batched_lu_solve: Any
    batched_matvec: Any
    batched_qr_mgs: Any
    batched_qr_solve: Any
    batched_trsm_lower: Any
    batched_trsm_upper: Any

__all__ = [
    "batched_cholesky",
    "batched_cholesky_solve",
    "batched_gemm",
    "batched_linalg_bundle",
    "batched_lu_nopivot",
    "batched_lu_solve",
    "batched_matvec",
    "batched_qr_mgs",
    "batched_qr_solve",
    "batched_trsm_lower",
    "batched_trsm_upper",
    "schedule_batched_cholesky",
    "schedule_batched_cholesky_solve",
    "schedule_batched_gemm",
    "schedule_batched_lu_nopivot",
    "schedule_batched_lu_solve",
    "schedule_batched_matvec",
    "schedule_batched_qr_mgs",
    "schedule_batched_qr_solve",
    "schedule_batched_trsm_lower",
    "schedule_batched_trsm_upper",
]

_NON_KERNEL_EXPORTS: frozenset[str] = frozenset(
    {
        "batched_linalg_bundle",
        "schedule_batched_cholesky",
        "schedule_batched_cholesky_solve",
        "schedule_batched_gemm",
        "schedule_batched_lu_nopivot",
        "schedule_batched_lu_solve",
        "schedule_batched_matvec",
        "schedule_batched_qr_mgs",
        "schedule_batched_qr_solve",
        "schedule_batched_trsm_lower",
        "schedule_batched_trsm_upper",
    }
)

_LAZY_LINALG_KERNELS: frozenset[str] = frozenset(__all__) - _NON_KERNEL_EXPORTS


def _normalize_schedule_target(target: Any) -> str:
    """Normalize string or ``CudaTarget``-like objects without eager imports."""
    if isinstance(target, str):
        return target
    if getattr(target, "language", None) == "cuda":
        arch = getattr(target, "arch", None)
        if isinstance(arch, str) and arch:
            return f"cuda:{arch}"
        return "cuda"
    return str(target)


def _is_gpu_target(target_name: str) -> bool:
    low = target_name.strip().lower()
    return low == "opencl" or low == "cuda" or low.startswith("cuda:")


def _is_openmp_cpu_target(target_name: str) -> bool:
    low = target_name.strip().lower()
    return low == "c"


@lru_cache(maxsize=1)
@no_type_check
def _linalg_kernels() -> dict[str, Any]:
    """Lazily define and cache the batched linear-algebra ``@kernel`` specs."""
    from loopty import Arr, DType, Fin, Real, dims, kernel, reduce_sum
    from loopty.math import sqrt

    T = DType("T", default=Real, kind="floating")
    nb, m, n, k, nrhs = dims("nb m n k nrhs")

    @kernel
    def batched_gemm(
        a: Arr[Fin[nb], Fin[m], Fin[k], T],
        b: Arr[Fin[nb], Fin[k], Fin[n], T],
        out: Arr[Fin[nb], Fin[m], Fin[n], T],
    ):
        """General batched GEMM ``out[bi, i, j] = sum_p a[bi, i, p] * b[bi, p, j]``."""
        for bi, i, j in out.dom:
            out[bi, i, j] = reduce_sum(
                a[bi, i, p] * b[bi, p, j] for p in a.dom[bi, i]
            )

    @kernel
    def batched_matvec(
        a: Arr[Fin[nb], Fin[m], Fin[n], T],
        x: Arr[Fin[nb], Fin[n], T],
        out: Arr[Fin[nb], Fin[m], T],
    ):
        """Batched matvec ``out[bi, i] = sum_j a[bi, i, j] * x[bi, j]``."""
        for bi, i in out.dom:
            out[bi, i] = reduce_sum(a[bi, i, j] * x[bi, j] for j in x.dom[bi])

    @kernel
    def batched_cholesky(
        a: Arr[Fin[nb], Fin[n], Fin[n], T],
        out: Arr[Fin[nb], Fin[n], Fin[n], T],
    ):
        """Batched SPD Cholesky factorization ``A = L L^T`` into lower ``out``."""
        acc: Arr[Fin[nb], T]
        for bi in out.dom:
            for i in out.dom[bi]:
                for j in out.dom[bi, i]:
                    if j < i:
                        acc[bi] = a[bi, i, j]
                        for p in out.dom[bi, i]:
                            if p < j:
                                acc[bi] = acc[bi] - out[bi, i, p] * out[bi, j, p]
                        out[bi, i, j] = acc[bi] / out[bi, j, j]
                    else:
                        if j == i:
                            acc[bi] = a[bi, i, i]
                            for p2 in out.dom[bi, i]:
                                if p2 < i:
                                    acc[bi] = (
                                        acc[bi] - out[bi, i, p2] * out[bi, i, p2]
                                    )
                            out[bi, i, i] = sqrt(acc[bi])
                        else:
                            out[bi, i, j] = 0.0

    @kernel
    def batched_trsm_lower(
        l_mat: Arr[Fin[nb], Fin[n], Fin[n], T],
        rhs: Arr[Fin[nb], Fin[n], Fin[nrhs], T],
        out: Arr[Fin[nb], Fin[n], Fin[nrhs], T],
    ):
        """Batched lower-triangular forward substitution ``L X = B``."""
        acc: Arr[Fin[nb], T]
        for bi in out.dom:
            for i in out.dom[bi]:
                for r in out.dom[bi, i]:
                    acc[bi] = rhs[bi, i, r]
                    for j in l_mat.dom[bi, i]:
                        if j < i:
                            acc[bi] = acc[bi] - l_mat[bi, i, j] * out[bi, j, r]
                    out[bi, i, r] = acc[bi] / l_mat[bi, i, i]

    @kernel
    def batched_trsm_upper(
        u_mat: Arr[Fin[nb], Fin[n], Fin[n], T],
        rhs: Arr[Fin[nb], Fin[n], Fin[nrhs], T],
        out: Arr[Fin[nb], Fin[n], Fin[nrhs], T],
    ):
        """Batched upper-triangular back substitution ``U X = B``."""
        acc: Arr[Fin[nb], T]
        for bi in out.dom:
            for step in out.dom[bi]:
                i = out.dom[bi].size - 1 - step
                for r in out.dom[bi, i]:
                    acc[bi] = rhs[bi, i, r]
                    for j in u_mat.dom[bi, i]:
                        if j > i:
                            acc[bi] = acc[bi] - u_mat[bi, i, j] * out[bi, j, r]
                    out[bi, i, r] = acc[bi] / u_mat[bi, i, i]

    @kernel
    def batched_cholesky_solve(
        a: Arr[Fin[nb], Fin[n], Fin[n], T],
        rhs: Arr[Fin[nb], Fin[n], Fin[nrhs], T],
        out: Arr[Fin[nb], Fin[n], Fin[nrhs], T],
    ):
        """Fused SPD solve ``A X = B`` via ``A = L L^T``, ``L Y = B``, ``L^T X = Y``."""
        l_mat: Arr[Fin[nb], Fin[n], Fin[n], T]
        y_tmp: Arr[Fin[nb], Fin[n], Fin[nrhs], T]
        acc: Arr[Fin[nb], T]
        for bi in out.dom:
            for i in l_mat.dom[bi]:
                for j in l_mat.dom[bi, i]:
                    if j < i:
                        acc[bi] = a[bi, i, j]
                        for p in l_mat.dom[bi, i]:
                            if p < j:
                                acc[bi] = acc[bi] - l_mat[bi, i, p] * l_mat[bi, j, p]
                        l_mat[bi, i, j] = acc[bi] / l_mat[bi, j, j]
                    else:
                        if j == i:
                            acc[bi] = a[bi, i, i]
                            for p2 in l_mat.dom[bi, i]:
                                if p2 < i:
                                    acc[bi] = (
                                        acc[bi]
                                        - l_mat[bi, i, p2] * l_mat[bi, i, p2]
                                    )
                            l_mat[bi, i, i] = sqrt(acc[bi])
                        else:
                            l_mat[bi, i, j] = 0.0
            for i2 in y_tmp.dom[bi]:
                for r2 in y_tmp.dom[bi, i2]:
                    acc[bi] = rhs[bi, i2, r2]
                    for j2 in l_mat.dom[bi, i2]:
                        if j2 < i2:
                            acc[bi] = acc[bi] - l_mat[bi, i2, j2] * y_tmp[bi, j2, r2]
                    y_tmp[bi, i2, r2] = acc[bi] / l_mat[bi, i2, i2]
            for step in out.dom[bi]:
                i3 = out.dom[bi].size - 1 - step
                for r3 in out.dom[bi, i3]:
                    acc[bi] = y_tmp[bi, i3, r3]
                    for j3 in l_mat.dom[bi, i3]:
                        if j3 > i3:
                            acc[bi] = acc[bi] - l_mat[bi, j3, i3] * out[bi, j3, r3]
                    out[bi, i3, r3] = acc[bi] / l_mat[bi, i3, i3]

    @kernel
    def batched_lu_nopivot(
        a: Arr[Fin[nb], Fin[n], Fin[n], T],
        l_out: Arr[Fin[nb], Fin[n], Fin[n], T],
        u_out: Arr[Fin[nb], Fin[n], Fin[n], T],
    ):
        """Batched Doolittle LU ``A = L U`` (unit lower ``L``, upper ``U``)."""
        acc: Arr[Fin[nb], T]
        for bi in a.dom:
            for k_idx in a.dom[bi]:
                for j in u_out.dom[bi, k_idx]:
                    if j >= k_idx:
                        acc[bi] = a[bi, k_idx, j]
                        for p in a.dom[bi, k_idx]:
                            if p < k_idx:
                                acc[bi] = (
                                    acc[bi] - l_out[bi, k_idx, p] * u_out[bi, p, j]
                                )
                        u_out[bi, k_idx, j] = acc[bi]
                    else:
                        u_out[bi, k_idx, j] = 0.0
                for i in l_out.dom[bi]:
                    if i > k_idx:
                        acc[bi] = a[bi, i, k_idx]
                        for p2 in a.dom[bi, i]:
                            if p2 < k_idx:
                                acc[bi] = (
                                    acc[bi]
                                    - l_out[bi, i, p2] * u_out[bi, p2, k_idx]
                                )
                        l_out[bi, i, k_idx] = acc[bi] / u_out[bi, k_idx, k_idx]
                    else:
                        if i == k_idx:
                            l_out[bi, i, k_idx] = 1.0
                        else:
                            l_out[bi, i, k_idx] = 0.0

    @kernel
    def batched_lu_solve(
        a: Arr[Fin[nb], Fin[n], Fin[n], T],
        rhs: Arr[Fin[nb], Fin[n], Fin[nrhs], T],
        out: Arr[Fin[nb], Fin[n], Fin[nrhs], T],
    ):
        """Batched linear solve ``A X = B`` via Doolittle LU factorization."""
        l_mat: Arr[Fin[nb], Fin[n], Fin[n], T]
        u_mat: Arr[Fin[nb], Fin[n], Fin[n], T]
        y_tmp: Arr[Fin[nb], Fin[n], Fin[nrhs], T]
        acc: Arr[Fin[nb], T]
        for bi in out.dom:
            for k_idx in a.dom[bi]:
                for j in u_mat.dom[bi, k_idx]:
                    if j >= k_idx:
                        acc[bi] = a[bi, k_idx, j]
                        for p in a.dom[bi, k_idx]:
                            if p < k_idx:
                                acc[bi] = (
                                    acc[bi] - l_mat[bi, k_idx, p] * u_mat[bi, p, j]
                                )
                        u_mat[bi, k_idx, j] = acc[bi]
                    else:
                        u_mat[bi, k_idx, j] = 0.0
                for i in l_mat.dom[bi]:
                    if i > k_idx:
                        acc[bi] = a[bi, i, k_idx]
                        for p2 in a.dom[bi, i]:
                            if p2 < k_idx:
                                acc[bi] = (
                                    acc[bi]
                                    - l_mat[bi, i, p2] * u_mat[bi, p2, k_idx]
                                )
                        l_mat[bi, i, k_idx] = acc[bi] / u_mat[bi, k_idx, k_idx]
                    else:
                        if i == k_idx:
                            l_mat[bi, i, k_idx] = 1.0
                        else:
                            l_mat[bi, i, k_idx] = 0.0
            for i2 in y_tmp.dom[bi]:
                for r2 in y_tmp.dom[bi, i2]:
                    acc[bi] = rhs[bi, i2, r2]
                    for j2 in l_mat.dom[bi, i2]:
                        if j2 < i2:
                            acc[bi] = acc[bi] - l_mat[bi, i2, j2] * y_tmp[bi, j2, r2]
                    y_tmp[bi, i2, r2] = acc[bi]
            for step in out.dom[bi]:
                i3 = out.dom[bi].size - 1 - step
                for r3 in out.dom[bi, i3]:
                    acc[bi] = y_tmp[bi, i3, r3]
                    for j3 in u_mat.dom[bi, i3]:
                        if j3 > i3:
                            acc[bi] = acc[bi] - u_mat[bi, i3, j3] * out[bi, j3, r3]
                    out[bi, i3, r3] = acc[bi] / u_mat[bi, i3, i3]

    @kernel
    def batched_qr_mgs(
        a: Arr[Fin[nb], Fin[m], Fin[n], T],
        q_out: Arr[Fin[nb], Fin[m], Fin[n], T],
        r_out: Arr[Fin[nb], Fin[n], Fin[n], T],
    ):
        """Batched MGS QR ``A = Q R`` for ``(B, M, N)``, ``M >= N``."""
        acc: Arr[Fin[nb], T]
        for bi in a.dom:
            for i0, j0 in q_out.dom[bi]:
                q_out[bi, i0, j0] = a[bi, i0, j0]
            for r1, r2 in r_out.dom[bi]:
                r_out[bi, r1, r2] = 0.0
            for col in r_out.dom[bi]:
                acc[bi] = 0.0
                for i1 in q_out.dom[bi]:
                    acc[bi] = acc[bi] + q_out[bi, i1, col] * q_out[bi, i1, col]
                r_out[bi, col, col] = sqrt(acc[bi])
                for i2 in q_out.dom[bi]:
                    q_out[bi, i2, col] = q_out[bi, i2, col] / r_out[bi, col, col]
                for j in r_out.dom[bi, col]:
                    if j > col:
                        acc[bi] = 0.0
                        for i3 in q_out.dom[bi]:
                            acc[bi] = (
                                acc[bi] + q_out[bi, i3, col] * q_out[bi, i3, j]
                            )
                        r_out[bi, col, j] = acc[bi]
                        for i4 in q_out.dom[bi]:
                            q_out[bi, i4, j] = (
                                q_out[bi, i4, j]
                                - r_out[bi, col, j] * q_out[bi, i4, col]
                            )

    @kernel
    def batched_qr_solve(
        a: Arr[Fin[nb], Fin[m], Fin[n], T],
        rhs: Arr[Fin[nb], Fin[m], Fin[nrhs], T],
        out: Arr[Fin[nb], Fin[n], Fin[nrhs], T],
    ):
        """Batched linear/least-squares solve ``min ||A X - B||_2`` via MGS QR."""
        q_mat: Arr[Fin[nb], Fin[m], Fin[n], T]
        r_mat: Arr[Fin[nb], Fin[n], Fin[n], T]
        qtb: Arr[Fin[nb], Fin[n], Fin[nrhs], T]
        acc: Arr[Fin[nb], T]
        for bi in a.dom:
            for i0, j0 in q_mat.dom[bi]:
                q_mat[bi, i0, j0] = a[bi, i0, j0]
            for r1, r2 in r_mat.dom[bi]:
                r_mat[bi, r1, r2] = 0.0
            for col in r_mat.dom[bi]:
                acc[bi] = 0.0
                for i1 in q_mat.dom[bi]:
                    acc[bi] = acc[bi] + q_mat[bi, i1, col] * q_mat[bi, i1, col]
                r_mat[bi, col, col] = sqrt(acc[bi])
                for i2 in q_mat.dom[bi]:
                    q_mat[bi, i2, col] = q_mat[bi, i2, col] / r_mat[bi, col, col]
                for j in r_mat.dom[bi, col]:
                    if j > col:
                        acc[bi] = 0.0
                        for i3 in q_mat.dom[bi]:
                            acc[bi] = (
                                acc[bi] + q_mat[bi, i3, col] * q_mat[bi, i3, j]
                            )
                        r_mat[bi, col, j] = acc[bi]
                        for i4 in q_mat.dom[bi]:
                            q_mat[bi, i4, j] = (
                                q_mat[bi, i4, j]
                                - r_mat[bi, col, j] * q_mat[bi, i4, col]
                            )
            for j5 in qtb.dom[bi]:
                for rr in qtb.dom[bi, j5]:
                    acc[bi] = 0.0
                    for i5 in q_mat.dom[bi]:
                        acc[bi] = acc[bi] + q_mat[bi, i5, j5] * rhs[bi, i5, rr]
                    qtb[bi, j5, rr] = acc[bi]
            for step in out.dom[bi]:
                i6 = out.dom[bi].size - 1 - step
                for r6 in out.dom[bi, i6]:
                    acc[bi] = qtb[bi, i6, r6]
                    for j6 in r_mat.dom[bi, i6]:
                        if j6 > i6:
                            acc[bi] = acc[bi] - r_mat[bi, i6, j6] * out[bi, j6, r6]
                    out[bi, i6, r6] = acc[bi] / r_mat[bi, i6, i6]

    return {
        "batched_cholesky": batched_cholesky,
        "batched_cholesky_solve": batched_cholesky_solve,
        "batched_gemm": batched_gemm,
        "batched_lu_nopivot": batched_lu_nopivot,
        "batched_lu_solve": batched_lu_solve,
        "batched_matvec": batched_matvec,
        "batched_qr_mgs": batched_qr_mgs,
        "batched_qr_solve": batched_qr_solve,
        "batched_trsm_lower": batched_trsm_lower,
        "batched_trsm_upper": batched_trsm_upper,
    }


def _schedule_batch_parallel(
    knl: Any,
    target: Any,
    *,
    parallel_batch: bool = True,
    block_size: int = 64,
) -> Any:
    """Shared checked schedule builder for per-batch factorization/solve kernels."""
    from loopty import Schedule

    tgt = _normalize_schedule_target(target)
    sched = Schedule(knl, target=tgt)
    if _is_gpu_target(tgt):
        return sched.parallel_for(knl.bi, local_size=block_size)
    if parallel_batch and _is_openmp_cpu_target(tgt):
        return sched.parallel(knl.bi)
    return sched


def schedule_batched_gemm(
    kernel: Any = None,
    target: Any = "c",
    *,
    tile_m: int | None = None,
    tile_n: int | None = None,
    parallel_batch: bool = True,
    vector_width: int | None = None,
    local_size: tuple[int, int] = (8, 8),
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``batched_gemm``."""
    from loopty import Schedule

    knl = _linalg_kernels()["batched_gemm"] if kernel is None else kernel
    tgt = _normalize_schedule_target(target)
    sched = Schedule(knl, target=tgt)
    if _is_gpu_target(tgt):
        return sched.parallel_for((knl.bi, knl.j), local_size=local_size)
    if tile_m is not None and tile_n is not None and tile_m > 1 and tile_n > 1:
        sched = sched.tile(knl.i, knl.j, tile_m, tile_n)
        inner_j = knl.j.inner
    else:
        inner_j = knl.j
    if parallel_batch and _is_openmp_cpu_target(tgt):
        sched = sched.parallel(knl.bi)
    if vector_width is not None:
        sched = sched.vectorize(inner_j, vector_width)
    return sched


def schedule_batched_matvec(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel_batch: bool = True,
    vector_width: int | None = None,
    local_size: tuple[int, int] = (1, 64),
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``batched_matvec``."""
    from loopty import Schedule

    knl = _linalg_kernels()["batched_matvec"] if kernel is None else kernel
    tgt = _normalize_schedule_target(target)
    sched = Schedule(knl, target=tgt)
    if _is_gpu_target(tgt):
        return sched.parallel_for((knl.bi, knl.i), local_size=local_size)
    if parallel_batch and _is_openmp_cpu_target(tgt):
        sched = sched.parallel(knl.bi)
    if vector_width is not None:
        sched = sched.vectorize(knl.i, vector_width)
    return sched


def schedule_batched_cholesky(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel_batch: bool = True,
    block_size: int = 64,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``batched_cholesky``."""
    knl = _linalg_kernels()["batched_cholesky"] if kernel is None else kernel
    return _schedule_batch_parallel(
        knl, target, parallel_batch=parallel_batch, block_size=block_size
    )


def schedule_batched_trsm_lower(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel_batch: bool = True,
    block_size: int = 64,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``batched_trsm_lower``."""
    knl = _linalg_kernels()["batched_trsm_lower"] if kernel is None else kernel
    return _schedule_batch_parallel(
        knl, target, parallel_batch=parallel_batch, block_size=block_size
    )


def schedule_batched_trsm_upper(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel_batch: bool = True,
    block_size: int = 64,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``batched_trsm_upper``."""
    knl = _linalg_kernels()["batched_trsm_upper"] if kernel is None else kernel
    return _schedule_batch_parallel(
        knl, target, parallel_batch=parallel_batch, block_size=block_size
    )


def schedule_batched_cholesky_solve(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel_batch: bool = True,
    block_size: int = 64,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``batched_cholesky_solve``."""
    knl = _linalg_kernels()["batched_cholesky_solve"] if kernel is None else kernel
    return _schedule_batch_parallel(
        knl, target, parallel_batch=parallel_batch, block_size=block_size
    )


def schedule_batched_lu_nopivot(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel_batch: bool = True,
    block_size: int = 64,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``batched_lu_nopivot``."""
    knl = _linalg_kernels()["batched_lu_nopivot"] if kernel is None else kernel
    return _schedule_batch_parallel(
        knl, target, parallel_batch=parallel_batch, block_size=block_size
    )


def schedule_batched_lu_solve(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel_batch: bool = True,
    block_size: int = 64,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``batched_lu_solve``."""
    knl = _linalg_kernels()["batched_lu_solve"] if kernel is None else kernel
    return _schedule_batch_parallel(
        knl, target, parallel_batch=parallel_batch, block_size=block_size
    )


def schedule_batched_qr_mgs(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel_batch: bool = True,
    block_size: int = 64,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``batched_qr_mgs``."""
    knl = _linalg_kernels()["batched_qr_mgs"] if kernel is None else kernel
    return _schedule_batch_parallel(
        knl, target, parallel_batch=parallel_batch, block_size=block_size
    )


def schedule_batched_qr_solve(
    kernel: Any = None,
    target: Any = "c",
    *,
    parallel_batch: bool = True,
    block_size: int = 64,
) -> Any:
    """Build a checked CPU/GPU ``Schedule`` for ``batched_qr_solve``."""
    knl = _linalg_kernels()["batched_qr_solve"] if kernel is None else kernel
    return _schedule_batch_parallel(
        knl, target, parallel_batch=parallel_batch, block_size=block_size
    )


_BUNDLE_SCHEDULE_MAP: dict[str, str] = {
    "batched_gemm": "schedule_batched_gemm",
    "batched_matvec": "schedule_batched_matvec",
    "batched_cholesky": "schedule_batched_cholesky",
    "batched_trsm_lower": "schedule_batched_trsm_lower",
    "batched_trsm_upper": "schedule_batched_trsm_upper",
    "batched_cholesky_solve": "schedule_batched_cholesky_solve",
    "batched_lu_nopivot": "schedule_batched_lu_nopivot",
    "batched_lu_solve": "schedule_batched_lu_solve",
    "batched_qr_mgs": "schedule_batched_qr_mgs",
    "batched_qr_solve": "schedule_batched_qr_solve",
}


def batched_linalg_bundle(
    *,
    dtype: Any = None,
    target: Any = "c",
    stages: tuple[str, ...] | list[str] | None = None,
    parallel_batch: bool = True,
    name: str = "batched_linalg",
    openmp: bool = True,
    check_cancellation: bool = True,
    **bundle_kwargs: Any,
) -> Any:
    """Build a single-``.so`` :class:`loopty.StageBundle` of batched linalg stages.

    Parameters
    ----------
    dtype:
        Element floating-point dtype (``np.float64`` by default, or
        ``np.float32`` / ``"float32"`` / ``"float64"``).
    target:
        Target backend (``"c"`` default, or ``"wasm"``, ``"opencl"``, ``"cuda"``).
    stages:
        Optional subset of stage names to include (defaults to all 10 kernels).
    parallel_batch:
        Enable OpenMP parallelization across the batch axis ``bi`` on CPU.
    name:
        Valid C identifier for the compiled :class:`~loopty.StageBundle`.
    openmp:
        Pass ``openmp=True`` to :class:`~loopty.StageBundle`.
    check_cancellation:
        Run compile-time ``lint_numerics`` cancellation checks on bundle build.
    """
    import numpy as np

    from loopty import StageBundle

    resolved_dtype = np.float64 if dtype is None else np.dtype(dtype).type
    kernels = _linalg_kernels()
    selected = tuple(_BUNDLE_SCHEDULE_MAP) if stages is None else tuple(stages)
    unknown = [s for s in selected if s not in _BUNDLE_SCHEDULE_MAP]
    if unknown:
        raise ValueError(
            f"unknown batched_linalg_bundle stage(s) {unknown!r}; "
            f"expected subset of {sorted(_BUNDLE_SCHEDULE_MAP)}"
        )
    stage_schedules: dict[str, Any] = {}
    for stage_name in selected:
        factory = globals()[_BUNDLE_SCHEDULE_MAP[stage_name]]
        knl = kernels[stage_name][resolved_dtype]
        stage_schedules[stage_name] = factory(
            knl, target=target, parallel_batch=parallel_batch
        )
    return StageBundle(
        stage_schedules,
        name=name,
        openmp=openmp,
        check_cancellation=check_cancellation,
        **bundle_kwargs,
    )


def __getattr__(name: str) -> Any:
    if name in _LAZY_LINALG_KERNELS:
        return _linalg_kernels()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
