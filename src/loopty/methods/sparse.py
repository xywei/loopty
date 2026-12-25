"""Verified sparse linear algebra methods (CSR SpMV over ragged ``Arr``).

Uses Loopty's dependent ragged fiber type ``Arr[Fin[n], Fin[cnt], ...]`` so
column indirection bounds ``col[r, j] in Fin[m]`` are discharged by type.
"""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from loopty.methods.catalog import Method, MethodRegistry, MethodSpec

if TYPE_CHECKING:
    spmv_csr: Any

__all__ = [
    "METHODS",
    "csr_from_dense",
    "dense_from_csr",
    "make_spmv_csr_kernel",
    "register_methods",
    "spmv_csr",
]


@lru_cache(maxsize=1)
def make_spmv_csr_kernel() -> Any:
    """Lazily define and cache the ragged-fiber CSR ``spmv_csr`` ``@kernel``."""
    from loopty import Arr, Fin, Nat, Real, dims, kernel, reduce_sum

    n, m = dims("n m")

    @kernel
    def spmv_csr(
        cnt: Arr[Fin[n], Nat],
        col: Arr[Fin[n], Fin[cnt], Fin[m]],  # noqa: F821
        val: Arr[Fin[n], Fin[cnt], Real],  # noqa: F821
        x: Arr[Fin[m], Real],
        y: Arr[Fin[n], Real],
    ):
        """Sparse matrix-vector product ``y[r] = sum_j val[r, j] * x[col[r, j]]``."""
        for r in y.dom:
            y[r] = reduce_sum(val[r, j] * x[col[r, j]] for j in val.dom[r])

    return spmv_csr


def csr_from_dense(matrix: Any, *, tol: float = 0.0) -> dict[str, Any]:
    """Convert a 2D dense matrix into Loopty ragged CSR arrays ``(cnt, col, val)``."""
    import numpy as np

    from loopty import Arr

    dense = np.asarray(matrix, dtype=np.float64)
    if dense.ndim != 2:
        raise ValueError(f"Expected 2D matrix, got shape {dense.shape}")
    rows, _cols = dense.shape
    counts: list[int] = []
    columns: list[int] = []
    values: list[float] = []
    for r in range(rows):
        nz = np.flatnonzero(np.abs(dense[r]) > tol)
        counts.append(int(len(nz)))
        columns.extend(int(c) for c in nz)
        values.extend(float(dense[r, c]) for c in nz)
    cnt_np = np.array(counts, dtype=np.int64)
    offsets_np = np.zeros(rows + 1, dtype=np.int32)
    np.cumsum(cnt_np, out=offsets_np[1:])
    return {
        "cnt": Arr.from_numpy(cnt_np),
        "col": Arr(np.array(columns, dtype=np.int64), offsets_np),
        "val": Arr(np.array(values, dtype=np.float64), offsets_np),
    }


def dense_from_csr(cnt: Any, col: Any, val: Any, ncols: int) -> Any:
    """Reconstruct a dense 2D NumPy array from Loopty ragged CSR arrays."""
    import numpy as np

    counts = cnt.numpy() if hasattr(cnt, "numpy") else np.asarray(cnt)
    offsets = val.offsets
    columns = col.numpy() if hasattr(col, "numpy") else np.asarray(col)
    values = val.numpy() if hasattr(val, "numpy") else np.asarray(val)
    out = np.zeros((len(counts), ncols), dtype=np.float64)
    for row in range(len(counts)):
        for pos in range(offsets[row], offsets[row + 1]):
            out[row, columns[pos]] += values[pos]
    return out


def _schedule_spmv_csr(
    target: str = "c",
    *,
    split_j: int | None = None,
    **opts: Any,
) -> Any:
    from loopty import Schedule

    knl = make_spmv_csr_kernel()
    sched = Schedule(knl, target=target, **opts)
    if split_j is not None and split_j > 1:
        sched = sched.split(knl.j, split_j).realize(knl.y, tree=True)
    return sched


@lru_cache(maxsize=8)
def _compiled_spmv_csr(target: str = "c") -> Any:
    return METHODS["spmv_csr"].compile(target=target)


def _run_spmv_csr(
    cnt: Any,
    col: Any,
    val: Any,
    x: Any,
    *,
    target: str = "c",
) -> Any:
    import numpy as np

    from loopty import Arr, Rows

    compiled = _compiled_spmv_csr(target)
    cnt_np = np.ascontiguousarray(
        cnt.numpy() if isinstance(cnt, Arr) else cnt, dtype=np.int64
    )
    col_off_dtype = compiled.offsets_dtypes.get("col", np.dtype(np.int32))
    val_off_dtype = compiled.offsets_dtypes.get("val", np.dtype(np.int32))
    col_arg = (
        Rows(
            np.ascontiguousarray(col.numpy(), dtype=np.int64),
            offsets=np.ascontiguousarray(col.offsets, dtype=col_off_dtype),
        )
        if isinstance(col, Arr)
        else col
    )
    val_arg = (
        Rows(
            np.ascontiguousarray(val.numpy(), dtype=np.float64),
            offsets=np.ascontiguousarray(val.offsets, dtype=val_off_dtype),
        )
        if isinstance(val, Arr)
        else val
    )
    x_np = np.ascontiguousarray(
        x.numpy() if isinstance(x, Arr) else x, dtype=np.float64
    )
    y_out = np.zeros(len(cnt_np), dtype=np.float64)
    compiled(cnt=cnt_np, col=col_arg, val=val_arg, x=x_np, y=y_out)
    return y_out


def _ref_spmv_csr(cnt: Any, col: Any, val: Any, x: Any) -> Any:
    import numpy as np

    x_np = x.numpy() if hasattr(x, "numpy") else np.asarray(x, dtype=np.float64)
    return dense_from_csr(cnt, col, val, ncols=len(x_np)) @ x_np


METHODS: dict[str, Method] = {
    "spmv_csr": Method(
        name="spmv_csr",
        domain="sparse",
        summary="CSR sparse matrix-vector product over dependent ragged Arr fibers.",
        kernel=make_spmv_csr_kernel,
        spec=MethodSpec(
            lanky_ref="lanky.hpc.csr_range_in_bounds",
            lanky_fallbacks=("lanky.known.rows_covered_once",),
            preconditions=(
                "cnt[r] >= 0 is the row non-zero count for each row r in Fin[n]",
                "col[r, j] in Fin[m] for every ragged entry (r, j)",
            ),
            invariants=(
                "y[r] = sum_{j=0}^{cnt[r]-1} val[r, j] * x[col[r, j]]",
                "column indirection in-bounds obligation discharged by Fin[m] type",
            ),
        ),
        reference=_ref_spmv_csr,
        schedule_builder=_schedule_spmv_csr,
        complexity="O(2 nnz) flops, O(nnz + n + m) bytes",
        runner=_run_spmv_csr,
    ),
}


def register_methods(registry: MethodRegistry) -> None:
    """Register all sparse linear algebra methods in ``registry``."""
    for method in METHODS.values():
        registry.register_method(method)


def __getattr__(name: str) -> Any:
    if name == "spmv_csr":
        knl = make_spmv_csr_kernel()
        globals()[name] = knl
        return knl
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
