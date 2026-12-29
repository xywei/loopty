# ruff: noqa: F821
"""Verified sparse block packing, sparse matvec, and table sparsification."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from loopty import Arr, Fin, Real, kernel, reduce_sum
from loopty.derive._core import DerivationRefusal, SoundnessTier
from loopty.math import where

from .core import (
    DerivedKernel,
    _build_evidence,
)

# =========================================================================


class SparseCompressionError(  # pyright: ignore[reportUnsafeMultipleInheritance]
    DerivationRefusal, ValueError
):
    """Structured refusal raised when sparse packing would drop modes or breach tol."""

    def __init__(
        self,
        message: str,
        *,
        dropped_columns: tuple[int, ...] = (),
        dropped_rows: tuple[int, ...] = (),
        col_norms: np.ndarray | None = None,
        min_col_norm: float = 0.0,
        max_col_norm: float = 0.0,
        dynamic_range: float = 1.0,
        max_col_rel_err: float = 0.0,
        tol: float = 0.0,
        mode: str = "relative",
        fact: Any = None,
    ) -> None:
        DerivationRefusal.__init__(self, message, fact=fact)
        self.dropped_columns = dropped_columns
        self.dropped_rows = dropped_rows
        self.col_norms = col_norms
        self.min_col_norm = min_col_norm
        self.max_col_norm = max_col_norm
        self.dynamic_range = dynamic_range
        self.max_col_rel_err = max_col_rel_err
        self.tol = tol
        self.mode = mode


@dataclass(frozen=True)
class PackedSparseBlock:
    """Row-packed sparse representation of a 2D linear operator, checked by entry.

    Stores nonzeros in padded ELLPACK form ``(val, col, nnz_per_row)`` with
    the errors that were measured and dead-mode guards.
    """

    val: np.ndarray
    col: np.ndarray
    nnz_per_row: np.ndarray
    nnz_total: int
    shape: tuple[int, int]
    mode: Literal["structural", "relative", "row_relative", "frobenius"]
    tol: float
    max_col_rel_err: float
    max_row_rel_err: float
    frobenius_rel_err: float
    dropped_columns: tuple[int, ...]
    dropped_rows: tuple[int, ...]
    min_col_norm: float
    max_col_norm: float
    column_dynamic_range: float
    tier: SoundnessTier
    certificate: Any

    @property
    def max_nnz_per_row(self) -> int:
        return int(self.val.shape[1])

    @property
    def density(self) -> float:
        total = self.shape[0] * self.shape[1]
        return self.nnz_total / total if total > 0 else 0.0

    @property
    def compression_ratio(self) -> float:
        total = self.shape[0] * self.shape[1]
        return total / max(self.nnz_total, 1)

    def to_dense(self) -> np.ndarray:
        """Reconstruct the dense matrix ``A_hat`` represented by this sparse block."""
        n_rows, n_cols = self.shape
        out = np.zeros((n_rows, n_cols), dtype=self.val.dtype)
        for i in range(n_rows):
            cnt = int(self.nnz_per_row[i])
            if cnt > 0:
                out[i, self.col[i, :cnt]] = self.val[i, :cnt]
        return out

    def matvec(self, x: Any) -> np.ndarray:
        """Compute ``A_hat @ x`` directly from ``(val, col, nnz_per_row)``."""
        x_arr = np.asarray(x)
        n_rows, n_cols = self.shape
        if x_arr.shape[0] != n_cols:
            raise ValueError(
                f"matvec input leading dimension {x_arr.shape[0]} != n_cols={n_cols}"
            )
        out_dtype = np.result_type(self.val.dtype, x_arr.dtype)
        out = np.zeros((n_rows, *x_arr.shape[1:]), dtype=out_dtype)
        if self.val.shape[1] == 0:
            return out
        # Padded entries have val == 0 and valid col == 0, so a masked sum is exact.
        mask = np.arange(self.val.shape[1])[None, :] < self.nnz_per_row[:, None]
        weights = np.where(mask, self.val, 0)
        gathered = x_arr[self.col]
        if x_arr.ndim == 1:
            return np.asarray(np.sum(weights * gathered, axis=1), dtype=out_dtype)
        expand = (slice(None), slice(None), *(None,) * (x_arr.ndim - 1))
        return np.asarray(
            np.sum(weights[expand] * gathered, axis=1), dtype=out_dtype
        )

    def summary(self) -> str:
        n_rows, n_cols = self.shape
        return (
            f"PackedSparseBlock(shape=({n_rows}, {n_cols}), mode={self.mode!r}, "
            f"tier={self.tier.value}, nnz={self.nnz_total}/{n_rows * n_cols} "
            f"({self.density * 100.0:.1f}%), max_nnz_per_row={self.max_nnz_per_row}, "
            f"max_col_rel_err={self.max_col_rel_err:.3e}, "
            f"frobenius_rel_err={self.frobenius_rel_err:.3e}, "
            f"dropped_columns={len(self.dropped_columns)}, "
            f"col_dyn_range={self.column_dynamic_range:.3e})"
        )


def pack_sparse_verified(
    matrix: Any,
    *,
    tol: float = 1e-14,
    mode: Literal["structural", "relative", "row_relative", "frobenius"] = "relative",
    structural_mask: Any = None,
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    name: str = "operator",
) -> PackedSparseBlock:
    """Compress a 2D dense operator into a checked sparse block.

    Modes
    -----
    - ``"relative"`` (DEFAULT, ``SoundnessTier.BOUNDED_APPROX``):
      drops smallest entries in each column ``j`` only while the column's
      relative L2 error satisfies ``||A[:, j] - A_hat[:, j]||_2 <= tol * ||A[:, j]||_2``
      (preserving small-norm high-degree columns such as ``1/p!``).
    - ``"structural"`` (``SoundnessTier.EXACT``):
      retains every entry where ``structural_mask`` is ``True`` (or ``A != 0.0``),
      with zero numeric dropping.
    - ``"row_relative"`` (``SoundnessTier.BOUNDED_APPROX``):
      drops smallest entries per row ``i`` while
      ``||A[i, :] - A_hat[i, :]||_2 <= tol * ||A[i, :]||_2``.
    - ``"frobenius"`` (``SoundnessTier.BOUNDED_APPROX``):
      drops smallest entries globally while ``||A - A_hat||_F <= tol * ||A||_F``.

    Raises :class:`SparseCompressionError` (subclass of both
    :class:`~loopty.derive.DerivationRefusal` and :class:`ValueError`) whenever
    ``allow_dropped_columns=False`` and any nonzero column would be zeroed out,
    or whenever the requested relative error bound cannot be satisfied.
    """
    from lanky.ledger import Fact, Status

    from loopty.derive.accuracy import _unwrap_matrix_2d
    from loopty.verify.precision import _safe_l2_norm

    if mode not in ("structural", "relative", "row_relative", "frobenius"):
        raise ValueError(
            f"unknown mode {mode!r}; expected one of 'structural', 'relative', "
            "'row_relative', 'frobenius'"
        )
    if (
        isinstance(tol, bool)
        or not isinstance(tol, int | float)
        or not math.isfinite(float(tol))
        or float(tol) < 0.0
    ):
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")
    tol_f = float(tol)

    arr = _unwrap_matrix_2d(matrix, label=name)

    n_rows, n_cols = int(arr.shape[0]), int(arr.shape[1])
    work = np.asarray(
        arr, dtype=np.complex128 if np.iscomplexobj(arr) else np.float64
    )

    smask: np.ndarray | None = None
    if structural_mask is not None:
        smask = np.asarray(structural_mask, dtype=bool)
        if smask.shape != (n_rows, n_cols):
            raise ValueError(
                f"structural_mask shape {smask.shape} does not match matrix "
                f"shape {(n_rows, n_cols)}"
            )

    col_norms_raw = _safe_l2_norm(work, axis=0)
    row_norms_raw = _safe_l2_norm(work, axis=1)
    assert isinstance(col_norms_raw, np.ndarray)
    assert isinstance(row_norms_raw, np.ndarray)
    col_norms = col_norms_raw
    row_norms = row_norms_raw
    frob_norm = float(_safe_l2_norm(work))

    col_has_nz = (
        np.any(work != 0, axis=0) if n_rows > 0 else np.zeros(n_cols, dtype=bool)
    )
    row_has_nz = (
        np.any(work != 0, axis=1) if n_cols > 0 else np.zeros(n_rows, dtype=bool)
    )

    nz_cols = col_norms[np.isfinite(col_norms) & (col_norms > 0.0)]
    min_col_norm = float(np.min(nz_cols)) if nz_cols.size > 0 else 0.0
    max_col_norm = float(np.max(nz_cols)) if nz_cols.size > 0 else 0.0
    col_dyn = max_col_norm / min_col_norm if min_col_norm > 0.0 else 1.0

    base_nz = arr != 0
    keep = np.zeros((n_rows, n_cols), dtype=bool)

    def _prune_slice_l2(
        slice_work: np.ndarray,
        slice_cand: np.ndarray,
        slice_norm: float,
    ) -> np.ndarray:
        """Greedy L2-optimal pruning in power-of-two scaled coordinates."""
        kept = slice_cand.copy()
        if tol_f == 0.0 or slice_norm == 0.0 or not np.any(slice_cand):
            return kept
        abs_s = np.abs(slice_work)
        mx = float(np.max(abs_s))
        if mx == 0.0 or not math.isfinite(mx):
            return kept
        _, exp_s = math.frexp(mx)
        scaled_abs = np.ldexp(abs_s, -exp_s)
        scaled_sq = scaled_abs * scaled_abs
        scaled_norm = float(math.sqrt(float(np.sum(scaled_sq))))
        pre_dropped_sq = float(np.sum(scaled_sq[~slice_cand]))
        budget_sq = (tol_f * scaled_norm) ** 2
        rem_sq = budget_sq - pre_dropped_sq
        if rem_sq <= 0.0:
            return kept
        cand_idx = np.flatnonzero(slice_cand)
        order = cand_idx[np.argsort(scaled_sq[cand_idx], kind="mergesort")]
        acc_sq = 0.0
        dropped_here: list[int] = []
        for idx in order:
            e = float(scaled_sq[idx])
            if acc_sq + e <= rem_sq:
                kept[idx] = False
                acc_sq += e
                dropped_here.append(int(idx))
            else:
                break
        while dropped_here:
            actual_err = float(math.sqrt(float(np.sum(scaled_sq[~kept]))))
            if actual_err <= tol_f * scaled_norm:
                break
            kept[dropped_here.pop()] = True
        return kept

    if mode == "structural":
        keep = smask.copy() if smask is not None else base_nz.copy()
    else:
        cand = (base_nz & smask) if smask is not None else base_nz.copy()
        keep = cand.copy()
        if mode == "relative":
            for j in range(n_cols):
                if not col_has_nz[j]:
                    keep[:, j] = False
                    continue
                keep[:, j] = _prune_slice_l2(
                    work[:, j], cand[:, j], float(col_norms[j])
                )
        elif mode == "row_relative":
            for i in range(n_rows):
                if not row_has_nz[i]:
                    keep[i, :] = False
                    continue
                keep[i, :] = _prune_slice_l2(
                    work[i, :], cand[i, :], float(row_norms[i])
                )
        elif mode == "frobenius":
            if frob_norm > 0.0 and tol_f > 0.0:
                keep = _prune_slice_l2(
                    work.ravel(), cand.ravel(), frob_norm
                ).reshape((n_rows, n_cols))

    hat = np.where(keep, work, 0.0)
    hat_col_has_nz = (
        np.any(hat != 0, axis=0) if n_rows > 0 else np.zeros(n_cols, dtype=bool)
    )
    hat_row_has_nz = (
        np.any(hat != 0, axis=1) if n_cols > 0 else np.zeros(n_rows, dtype=bool)
    )

    dropped_columns = tuple(
        int(j) for j in range(n_cols) if col_has_nz[j] and not hat_col_has_nz[j]
    )
    dropped_rows = tuple(
        int(i) for i in range(n_rows) if row_has_nz[i] and not hat_row_has_nz[i]
    )

    diff = work - hat
    diff_col_norms_raw = _safe_l2_norm(diff, axis=0)
    diff_row_norms_raw = _safe_l2_norm(diff, axis=1)
    assert isinstance(diff_col_norms_raw, np.ndarray)
    assert isinstance(diff_row_norms_raw, np.ndarray)
    diff_col_norms = diff_col_norms_raw
    diff_row_norms = diff_row_norms_raw
    nz_col_mask = col_has_nz & (col_norms > 0.0)
    nz_row_mask = row_has_nz & (row_norms > 0.0)
    max_col_rel_err = (
        float(np.max(diff_col_norms[nz_col_mask] / col_norms[nz_col_mask]))
        if np.any(nz_col_mask)
        else 0.0
    )
    max_row_rel_err = (
        float(np.max(diff_row_norms[nz_row_mask] / row_norms[nz_row_mask]))
        if np.any(nz_row_mask)
        else 0.0
    )
    diff_frob = float(_safe_l2_norm(diff))
    frobenius_rel_err = diff_frob / frob_norm if frob_norm > 0.0 else 0.0

    def _refuse(message: str) -> None:
        raise SparseCompressionError(
            message,
            dropped_columns=dropped_columns,
            dropped_rows=dropped_rows,
            col_norms=col_norms,
            min_col_norm=min_col_norm,
            max_col_norm=max_col_norm,
            dynamic_range=col_dyn,
            max_col_rel_err=max_col_rel_err,
            tol=tol_f,
            mode=mode,
        )

    # Hard Refusals
    if mode == "structural" and smask is not None:
        omitted_nz = base_nz & ~smask
        omitted_count = int(np.count_nonzero(omitted_nz))
        if omitted_count > 0:
            worst_omitted = float(np.max(np.abs(work[omitted_nz])))
            _refuse(
                f"pack_sparse_verified({name!r}, mode='structural') refused: "
                f"structural_mask omits {omitted_count} nonzero entry/entries "
                f"(max omitted |A|={worst_omitted:.3e}, "
                f"max_col_rel_err={max_col_rel_err:.3e}). Structural mode is "
                f"EXACT and cannot drop nonzeros; widen structural_mask or use "
                f"mode='relative' with an explicit tol."
            )

    if dropped_columns and not allow_dropped_columns:
        col_details = ", ".join(
            f"col {j} (norm={col_norms[j]:.3e})" for j in dropped_columns[:8]
        )
        more = (
            f", ... (+{len(dropped_columns) - 8} more)"
            if len(dropped_columns) > 8
            else ""
        )
        _refuse(
            f"pack_sparse_verified({name!r}, mode={mode!r}, tol={tol_f:.3e}) "
            f"refused: {len(dropped_columns)} nonzero column(s) would be silently "
            f"dropped [{col_details}{more}]. Matrix column-norm dynamic range is "
            f"{col_dyn:.3e} (min_col_norm={min_col_norm:.3e}, "
            f"max_col_norm={max_col_norm:.3e}). Fix: equilibrate columns first "
            f"(equilibrate_operator / equilibrate_operator_pair), or pack with "
            f"mode='relative' or mode='structural' (or set "
            f"allow_dropped_columns=True to explicitly waive)."
        )

    if dropped_rows and not allow_dropped_rows:
        row_details = ", ".join(
            f"row {i} (norm={row_norms[i]:.3e})" for i in dropped_rows[:8]
        )
        more = (
            f", ... (+{len(dropped_rows) - 8} more)" if len(dropped_rows) > 8 else ""
        )
        _refuse(
            f"pack_sparse_verified({name!r}, mode={mode!r}, tol={tol_f:.3e}) "
            f"refused: {len(dropped_rows)} nonzero row(s) would be silently "
            f"dropped [{row_details}{more}]. Fix: equilibrate rows, or use "
            f"mode='row_relative' or mode='structural'."
        )

    tol_slack = tol_f * (1.0 + 1e-12)
    if mode == "relative" and not (max_col_rel_err <= tol_slack):
        _refuse(
            f"pack_sparse_verified({name!r}, mode='relative', tol={tol_f:.3e}) "
            f"refused: achieved max_col_rel_err={max_col_rel_err:.3e} > tol "
            f"(column dynamic_range={col_dyn:.3e}, min_col_norm={min_col_norm:.3e}, "
            f"max_col_norm={max_col_norm:.3e}); check structural_mask or "
            f"equilibrate columns."
        )
    if mode == "row_relative" and not (max_row_rel_err <= tol_slack):
        _refuse(
            f"pack_sparse_verified({name!r}, mode='row_relative', tol={tol_f:.3e}) "
            f"refused: achieved max_row_rel_err={max_row_rel_err:.3e} > tol."
        )
    if mode == "frobenius" and not (frobenius_rel_err <= tol_slack):
        _refuse(
            f"pack_sparse_verified({name!r}, mode='frobenius', tol={tol_f:.3e}) "
            f"refused: achieved frobenius_rel_err={frobenius_rel_err:.3e} > tol."
        )

    nnz_per_row = np.sum(keep, axis=1, dtype=np.int32)
    nnz_total = int(np.sum(nnz_per_row))
    max_nnz = int(np.max(nnz_per_row)) if n_rows > 0 else 0
    val = np.zeros((n_rows, max_nnz), dtype=arr.dtype)
    col = np.zeros((n_rows, max_nnz), dtype=np.int32)
    for i in range(n_rows):
        cols_i = np.flatnonzero(keep[i])
        cnt = int(cols_i.size)
        if cnt > 0:
            col[i, :cnt] = cols_i.astype(np.int32)
            val[i, :cnt] = arr[i, cols_i]

    tier = (
        SoundnessTier.EXACT
        if mode == "structural"
        else SoundnessTier.BOUNDED_APPROX
    )
    cert = Fact(
        id=f"derive:pack_sparse_verified:{name}:{mode}",
        kind="sparse-pack",
        statement=(
            (
                f"every nonzero entry of {name!r} is kept"
                if tier is SoundnessTier.EXACT
                else f"what is left of {name!r} is within tol={tol_f:.3e} of it by the "
                f"norm of mode {mode!r}, computed in floating point"
            )
            + f" (shape={(n_rows, n_cols)}, nnz={nnz_total}, "
            f"max_col_rel_err={max_col_rel_err:.3e}, "
            f"frobenius_rel_err={frobenius_rel_err:.3e}, "
            f"dropped_columns={len(dropped_columns)})"
        ),
        status=Status.DECIDED if tier is SoundnessTier.EXACT else Status.TESTED,
        decided_by="comparison of the entries",
        provenance={
            "mode": mode,
            "tol": tol_f,
            "shape": (n_rows, n_cols),
            "nnz_total": nnz_total,
            "max_nnz_per_row": max_nnz,
            "max_col_rel_err": max_col_rel_err,
            "max_row_rel_err": max_row_rel_err,
            "frobenius_rel_err": frobenius_rel_err,
            "dropped_columns": dropped_columns,
            "dropped_rows": dropped_rows,
            "column_dynamic_range": col_dyn,
        },
        owner=name,
    )
    return PackedSparseBlock(
        val=val,
        col=col,
        nnz_per_row=np.asarray(nnz_per_row, dtype=np.int32),
        nnz_total=nnz_total,
        shape=(n_rows, n_cols),
        mode=mode,
        tol=tol_f,
        max_col_rel_err=max_col_rel_err,
        max_row_rel_err=max_row_rel_err,
        frobenius_rel_err=frobenius_rel_err,
        dropped_columns=dropped_columns,
        dropped_rows=dropped_rows,
        min_col_norm=min_col_norm,
        max_col_norm=max_col_norm,
        column_dynamic_range=col_dyn,
        tier=tier,
        certificate=cert,
    )


def _make_sparse_matvec_kernel(packed: PackedSparseBlock) -> Any:
    """Build an ISL-verified ELLPACK sparse matvec kernel from ``packed``."""
    from loopty import Complex, table

    n_rows, n_cols = packed.shape
    max_nnz = packed.max_nnz_per_row
    is_cpx = np.iscomplexobj(packed.val)
    elem_sort = Complex if is_cpx else Real
    tbl_dtype = np.complex128 if is_cpx else np.float64
    zero_val = complex(0.0, 0.0) if is_cpx else 0.0

    if max_nnz == 0:

        def sparse_matvec_zero_kernel(x, y):
            for i in Fin.loop(n_rows):
                y[i] = zero_val

        sparse_matvec_zero_kernel.__annotations__ = {
            "x": Arr[Fin[n_cols], elem_sort],
            "y": Arr[Fin[n_rows], elem_sort],
        }
        return kernel(sparse_matvec_zero_kernel)

    VAL = table(np.asarray(packed.val, dtype=tbl_dtype), dtype=tbl_dtype)
    COL = table(packed.col, dtype=np.int32, sort=Fin[n_cols])
    NNZ = table(packed.nnz_per_row, dtype=np.int32)

    def sparse_matvec_kernel(x, y):
        for i in Fin.loop(n_rows):
            y[i] = reduce_sum(
                where(k < NNZ[i], VAL[i, k] * x[COL[i, k]], zero_val)
                for k in Fin.loop(max_nnz)
            )

    sparse_matvec_kernel.__annotations__ = {
        "x": Arr[Fin[n_cols], elem_sort],
        "y": Arr[Fin[n_rows], elem_sort],
    }
    return kernel(sparse_matvec_kernel)


def _packed_values(
    name: str,
    old: Any,
    new: Any,
    packed: PackedSparseBlock,
) -> Any:
    """What a comparison says of the numbers a kernel over packed rows computes.

    Without an ``old`` kernel only the entries were compared, and it is assumed.
    """
    from loopty.derive.accuracy import _ENTRIES_ONLY, _values_fact

    dropped = max(packed.max_col_rel_err, packed.frobenius_rel_err)
    return _values_fact(
        name,
        old,
        new,
        f"{new.name} multiplies by the entries that are kept",
        {"mode": packed.mode},
        {"term": None, "where": new.where or "<derive>", "owner": new.name},
        slack=dropped * packed.shape[1],
        not_compared=_ENTRIES_ONLY if old is None else "",
    )


def sparse_matvec(
    target: Any = None,
    *,
    matrix: Any,
    tol: float = 1e-14,
    mode: Literal["structural", "relative", "row_relative", "frobenius"] = "relative",
    structural_mask: Any = None,
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    name: str = "sparse_matvec",
) -> DerivedKernel:
    """Derive an ISL-checked ELLPACK sparse matrix-vector ``@kernel``.

    Compresses ``matrix`` via :func:`pack_sparse_verified`, binds the column
    index table with ``sort=Fin[n_cols]`` so ``IslOracle`` statically proves
    every indirect ``x[COL[i, k]]`` read is in bounds (``0 REFUTED``), and
    attaches the measured error to :class:`TransformEvidence`.

    Refuses a kernel as ``target``: the product would replace all it computes.
    """
    source = getattr(target, "term", None)
    if source is not None:
        raise DerivationRefusal(
            f"sparse_matvec makes a kernel of its own and would drop what "
            f"{source.name!r} computes. Write sparse_matvec(matrix=...) without it, "
            f"or embed the matrix as a loopty.table W in the kernel and write "
            f"derive(k).approximate('W', tol, method='sparsify')"
        )
    packed = pack_sparse_verified(
        matrix,
        tol=tol,
        mode=mode,
        structural_mask=structural_mask,
        allow_dropped_columns=allow_dropped_columns,
        allow_dropped_rows=allow_dropped_rows,
        name=name,
    )
    kern = _make_sparse_matvec_kernel(packed)
    tier_str = "Exact" if packed.tier is SoundnessTier.EXACT else "BoundedApprox"
    if packed.tier is SoundnessTier.EXACT:
        bound: float = 0.0
    elif mode == "relative":
        bound = packed.max_col_rel_err
    elif mode == "row_relative":
        bound = packed.max_row_rel_err
    else:
        bound = packed.frobenius_rel_err

    meta = {
        "mode": mode,
        "tol": packed.tol,
        "error_mode": "rel",
        "nnz_total": packed.nnz_total,
        "max_nnz_per_row": packed.max_nnz_per_row,
        "max_col_rel_err": packed.max_col_rel_err,
        "max_row_rel_err": packed.max_row_rel_err,
        "frobenius_rel_err": packed.frobenius_rel_err,
        "dropped_columns": packed.dropped_columns,
        "dropped_rows": packed.dropped_rows,
        "column_dynamic_range": packed.column_dynamic_range,
        "packed_sparse": packed,
        "source_kernel": getattr(getattr(target, "term", None), "name", None),
    }
    ev = _build_evidence(
        kern,
        name="sparse_matvec",
        tier=tier_str,
        statement=packed.certificate.statement,
        max_error_bound=bound,
        summary=packed.summary(),
        metadata=meta,
        claims=(
            packed.certificate,
            _packed_values("sparse_matvec", None, kern.term, packed),
        ),
    )
    return DerivedKernel(
        kernel=kern,
        evidence=ev,
        auxiliary={"packed": packed, "packed_sparse": packed},
    )


def sparsify_table(
    kernel_or_term: Any,
    target: Any = None,
    *,
    tol: float = 1e-14,
    mode: Literal["structural", "relative", "row_relative", "frobenius"] = "relative",
    structural_mask: Any = None,
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    name: str | None = None,
) -> DerivedKernel:
    """Sparsify a 2D constant :class:`~loopty.ir.table.Table` in-place in a kernel.

    Rewrites each ``reduce_sum`` over ``0 <= j < n_cols`` whose terms have
    ``W[row_expr, j]`` as a factor into a sum over the ELLPACK tables
    ``(W_val, W_col, W_nnz)``. The terms that stay keep their order and their
    arithmetic, and so does everything around the sum.
    Refuses with :class:`~loopty.derive.DerivationRefusal` whenever ``W`` cannot
    be safely rewritten without changing the kernel's semantics.
    """
    import dataclasses

    import islpy as isl
    from lanky.terms import Comparison, Var, render, structurally_equal

    from loopty.derive.accuracy import (
        _all_term_names,
        _fresh_name,
        _rebuild_children,
        _rebuild_term,
        _refuse_reads_left,
        _resolve_target_name,
        _resolve_term,
    )
    from loopty.ir.expr import (
        ADD_TYPES,
        EXPR_NODE_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.table import Table, table
    from loopty.ir.term import Binder, Reduction
    from loopty.ir.trace import _nodes
    from loopty.schedule.helpers import IllegalCast
    from loopty.schedule.rewrites import derived, made_kernel
    from loopty.verify.isl_bridge import find_dim_by_name

    term, origin = _resolve_term(kernel_or_term)
    target_name = _resolve_target_name(target)

    candidates: list[tuple[str, Table]] = [
        (tname, tval)
        for tname, tval in term.tables
        if isinstance(tval, Table)
        and tval.ndim == 2
        and tval.dtype.kind in ("f", "c")
    ]
    if target_name is not None:
        matched = [(n_, v_) for n_, v_ in candidates if n_ == target_name]
        if not matched:
            raise DerivationRefusal(
                f"sparsify_table() found no 2D floating constant table named "
                f"{target_name!r} in {term.name!r} (available: "
                f"{[n_ for n_, _ in candidates]})"
            )
        tbl_name, tbl_obj = matched[0]
    elif len(candidates) == 1:
        tbl_name, tbl_obj = candidates[0]
    elif len(candidates) == 0:
        raise DerivationRefusal(
            f"sparsify_table() found no 2D floating constant table in "
            f"{term.name!r}; embed the operator as a loopty.table or call "
            f"standalone sparse_matvec(matrix=...)"
        )
    else:
        raise DerivationRefusal(
            f"sparsify_table() found multiple 2D constant tables in "
            f"{term.name!r}: {[n_ for n_, _ in candidates]}; pass "
            f"`target=<table_name>`"
        )

    packed = pack_sparse_verified(
        tbl_obj.values,
        tol=tol,
        mode=mode,
        structural_mask=structural_mask,
        allow_dropped_columns=allow_dropped_columns,
        allow_dropped_rows=allow_dropped_rows,
        name=name or tbl_name,
    )
    n_rows, n_cols = packed.shape
    # One unused slot where every entry is 0, so that the kernel still reads x.
    width = max(packed.max_nnz_per_row, 1)

    used_names = _all_term_names(term)
    val_name = _fresh_name(used_names, f"{tbl_name}_val")
    used_names.add(val_name)
    col_name = _fresh_name(used_names, f"{tbl_name}_col")
    used_names.add(col_name)
    nnz_name = _fresh_name(used_names, f"{tbl_name}_nnz")
    used_names.add(nnz_name)

    zero_lit: Any = (
        complex(0.0, 0.0)
        if tbl_obj.dtype.kind == "c"
        else (np.float32(0.0) if tbl_obj.dtype == np.float32 else 0.0)
    )

    def _mentions_var(node: Any, var_name: str) -> bool:
        if isinstance(node, VAR_TYPES):
            return node.name == var_name
        if isinstance(node, Reduction):
            if var_name in node.inames:
                return False
            return _mentions_var(node.body, var_name) or (
                node.clause is not None and _mentions_var(node.clause, var_name)
            )
        if isinstance(node, tuple | list):
            return any(_mentions_var(item, var_name) for item in node)
        if isinstance(node, SUBSCRIPT_TYPES):
            return _mentions_var(node.aggregate, var_name) or _mentions_var(
                node.index, var_name
            )
        if isinstance(node, EXPR_NODE_TYPES):
            from lanky.terms import init_args

            return any(_mentions_var(arg, var_name) for arg in init_args(node))
        return False

    def _refused(why: str) -> DerivationRefusal:
        return DerivationRefusal(
            f"cannot use a sparse {tbl_name!r} in {term.name!r}: {why}. The step "
            f"rewrites reduce_sum({tbl_name}[i, j] * ... for j in Fin[n]) with "
            f"n = {n_cols}, the columns of {tbl_name!r}. Write the reads that way, "
            f"or leave the table dense"
        )

    def _reads(node: Any) -> list[Any]:
        return [
            sub
            for sub in _nodes(node)
            if isinstance(sub, SUBSCRIPT_TYPES)
            and isinstance(sub.aggregate, VAR_TYPES)
            and sub.aggregate.name == tbl_name
        ]

    def _zero_with(node: Any, read: Any) -> bool:
        """Whether ``node`` is 0 where ``read`` is, if all else is finite."""
        if isinstance(node, PRODUCT_TYPES):
            return any(_zero_with(child, read) for child in node.children)
        if isinstance(node, ADD_TYPES):
            return all(_zero_with(child, read) for child in node.children)
        if isinstance(node, QUOTIENT_TYPES):
            return _zero_with(node.numerator, read)
        return structurally_equal(node, read)

    extra_binders: list[Binder] = []
    rewrote_count = 0

    def _rewrite_reduction(red: Reduction, reads: list[Any], stmt_where: str) -> Any:
        nonlocal rewrote_count
        read = reads[0]
        row_expr, column = read.index
        what, j_name = render(read), column.name
        if not all(structurally_equal(other, read) for other in reads):
            raise _refused("one sum reads several of its cells")
        if red.op != "sum":
            raise _refused(f"{what} is read by a reduction with {red.op!r}")
        if (
            red.clause is not None
            or red.loop_domain is not None
            or red.outer is not None
            or red.unnarrowed
        ):
            raise _refused(f"the sum over {j_name} or a loop around it has conditions")
        if len(red.inames) != 1:
            raise _refused(f"the sum over {j_name} runs over other indices as well")
        if _mentions_var(row_expr, j_name):
            raise _refused(f"the row in {what} depends on {j_name}")
        if any(isinstance(node, Reduction) for node in _nodes(red.body)):
            raise _refused(f"the sum over {j_name} holds another reduction")
        if not _zero_with(red.body, read):
            raise _refused(f"a term of the sum is not 0 where {what} is 0")

        j_pos = find_dim_by_name(red.domain, isl.dim_type.set, j_name)
        outer_dom = red.domain.project_out(isl.dim_type.set, j_pos, 1)

        def _over(name: str, count: int) -> Any:
            dom = outer_dom.insert_dims(isl.dim_type.set, j_pos, 1)
            dom = dom.set_dim_name(isl.dim_type.set, j_pos, name)
            ctx = dom.get_ctx()
            dom = dom.lower_bound_val(
                isl.dim_type.set, j_pos, isl.Val.int_from_si(ctx, 0)
            )
            return dom.upper_bound_val(
                isl.dim_type.set, j_pos, isl.Val.int_from_si(ctx, count - 1)
            )

        if not red.domain.is_equal(_over(j_name, n_cols)):
            raise _refused(f"{j_name} does not run over every column at every point")

        rewrote_count += 1
        k_name = _fresh_name(used_names, f"{j_name}_sp")
        used_names.add(k_name)
        extra_binders.append(Binder(name=k_name, binder=k_name, where=stmt_where))
        k_var = Var(k_name)
        from lanky.ir import Subscript

        from loopty.ir.expr import Select

        col_read = Subscript(Var(col_name), (row_expr, k_var))
        val_read = Subscript(Var(val_name), (row_expr, k_var))

        def _packed(node: Any) -> Any:
            if structurally_equal(node, read):
                return val_read
            if isinstance(node, VAR_TYPES) and node.name == j_name:
                return col_read
            return _rebuild_children(node, _packed)

        stored = Comparison(k_var, "<", Subscript(Var(nnz_name), row_expr))
        return dataclasses.replace(
            red,
            inames=(k_name,),
            domain=_over(k_name, width),
            body=Select(stored, _packed(red.body), zero_lit),
        )

    def _rewrite_expr(node: Any, stmt_where: str) -> Any:
        reads = _reads(node)
        if not reads:
            return node
        if isinstance(node, Reduction):
            for read in reads:
                column = read.index[1]
                if isinstance(column, VAR_TYPES) and column.name in node.inames:
                    return _rewrite_reduction(node, [read, *reads], stmt_where)
        if structurally_equal(node, reads[0]):
            raise _refused(f"{render(node)} is read outside a sum over its column")
        return _rebuild_children(node, lambda ch: _rewrite_expr(ch, stmt_where))

    new_stmts = [
        dataclasses.replace(
            st,
            expr=_rewrite_expr(st.expr, st.where),
            lets=tuple(_rewrite_expr(let, st.where) for let in st.lets),
        )
        for st in term.stmts
    ]

    fill = ((0, 0), (0, width - packed.max_nnz_per_row))
    extra_tables: list[tuple[str, Table]] = [
        (val_name, table(np.pad(packed.val, fill), dtype=tbl_obj.dtype)),
        (
            col_name,
            table(np.pad(packed.col, fill), dtype=np.int32, sort=Fin[n_cols]),
        ),
        (nnz_name, table(packed.nnz_per_row, dtype=np.int32)),
    ]
    new_tables = [
        *(pair_t for pair_t in term.tables if pair_t[0] != tbl_name),
        *extra_tables,
    ]
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_sparsified",
        stmts=new_stmts,
        extra_binders=extra_binders,
        tables=new_tables,
    )
    _refuse_reads_left(new_term, tbl_name, "sparsify_table")
    if rewrote_count == 0:
        raise _refused("no statement reads it")
    try:
        derived(new_term, origin if origin is not None else term, by="sparsify_table")
    except IllegalCast as exc:
        raise DerivationRefusal(str(exc), fact=exc.fact) from exc

    origin_qual = getattr(
        origin, "qualname", getattr(origin, "__name__", term.name)
    )
    new_kern = made_kernel(
        new_term,
        origin if origin is not None else term,
        qualname=f"{origin_qual}.sparsify_table({tbl_name})",
        where=getattr(origin, "where", new_term.where),
        module=getattr(origin, "module", ""),
    )

    tier_str = "Exact" if packed.tier is SoundnessTier.EXACT else "BoundedApprox"
    if packed.tier is SoundnessTier.EXACT:
        bound: float = 0.0
    elif mode == "relative":
        bound = packed.max_col_rel_err
    elif mode == "row_relative":
        bound = packed.max_row_rel_err
    else:
        bound = packed.frobenius_rel_err

    meta = {
        "mode": mode,
        "table": tbl_name,
        "tol": packed.tol,
        "error_mode": "rel",
        "nnz_total": packed.nnz_total,
        "max_nnz_per_row": packed.max_nnz_per_row,
        "max_col_rel_err": packed.max_col_rel_err,
        "max_row_rel_err": packed.max_row_rel_err,
        "frobenius_rel_err": packed.frobenius_rel_err,
        "dropped_columns": packed.dropped_columns,
        "dropped_rows": packed.dropped_rows,
        "column_dynamic_range": packed.column_dynamic_range,
        "packed_sparse": packed,
        "source_kernel": term.name,
    }
    ev = _build_evidence(
        new_kern,
        name=f"sparsify_table({tbl_name})",
        tier=tier_str,
        statement=packed.certificate.statement,
        max_error_bound=bound,
        summary=packed.summary(),
        metadata=meta,
        claims=(
            packed.certificate,
            _packed_values(f"sparsify_table({tbl_name})", term, new_kern.term, packed),
        ),
    )
    return DerivedKernel(
        kernel=new_kern,
        evidence=ev,
        auxiliary={"packed": packed, "packed_sparse": packed},
    )
