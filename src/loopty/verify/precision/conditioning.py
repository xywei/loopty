"""Operator conditioning, dynamic-range, and sparse-packing numerical audits.

Zero heavy top-level imports (preserves Loopty's lazy import boundary)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .higham import _make_exact_fact
from .spec import (
    PRECISION_SPECS,
    PrecisionSpec,
    _check_pos_finite,
    _json_float,
    get_precision_spec,
)

_MAX_SVD_DIM: int = 2048


@dataclass(frozen=True)
class ConditioningReport:
    """Structured numerical-conditioning, dynamic-range, and dead-mode audit report.

    Returned by :func:`check_conditioning` and :func:`check_sparse_pack`.
    """

    name: str
    ok: bool
    warnings: tuple[str, ...]
    errors: tuple[str, ...]
    dynamic_range: float
    min_col_norm: float
    max_col_norm: float
    dead_columns: tuple[int, ...]
    dead_rows: tuple[int, ...]
    cond_2: float | None
    subnormal_risk: bool
    underflow_count: int
    recommended_equilibration: tuple[np.ndarray, np.ndarray] | None
    shape: tuple[int, ...] = ()
    dtype: str = "fp64"
    row_dynamic_range: float = 1.0
    min_row_norm: float = 0.0
    max_row_norm: float = 0.0
    entry_dynamic_range: float = 1.0
    subnormal_count: int = 0
    overflow_count: int = 0
    max_col_rel_err: float | None = None
    frobenius_rel_err: float | None = None
    facts: tuple[Any, ...] = ()
    per_table: Mapping[str, ConditioningReport] = field(default_factory=dict)

    def summary(self) -> str:
        """Render a concise human-readable conditioning audit summary."""
        status = "OK" if self.ok else "FAIL"
        lines = [
            f"ConditioningReport({self.name!r}): {status} "
            f"(shape={self.shape}, dtype={self.dtype})",
            f"  dynamic_range={self.dynamic_range:.3e} "
            f"(col_norms=[{self.min_col_norm:.3e}, {self.max_col_norm:.3e}])",
        ]
        if self.cond_2 is not None:
            lines.append(f"  cond_2={self.cond_2:.3e}")
        if self.dead_columns:
            lines.append(f"  dead_columns={list(self.dead_columns)}")
        if self.dead_rows:
            lines.append(f"  dead_rows={list(self.dead_rows)}")
        if self.max_col_rel_err is not None:
            frob_s = (
                f", frobenius_rel_err={self.frobenius_rel_err:.3e}"
                if self.frobenius_rel_err is not None
                else ""
            )
            lines.append(f"  max_col_rel_err={self.max_col_rel_err:.3e}{frob_s}")
        if self.subnormal_risk or self.underflow_count or self.overflow_count:
            lines.append(
                f"  range_hazards: subnormal_risk={self.subnormal_risk}, "
                f"subnormal_count={self.subnormal_count}, "
                f"underflow_count={self.underflow_count}, "
                f"overflow_count={self.overflow_count}"
            )
        if self.recommended_equilibration is not None:
            lines.append(
                "  recommended_equilibration: available (radix-2 row/col scales)"
            )
        for err in self.errors:
            lines.append(f"  ERROR: {err}")
        for warn in self.warnings:
            lines.append(f"  WARN: {warn}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """Neutral JSON-serializable summary."""
        return {
            "name": self.name,
            "ok": self.ok,
            "warnings": list(self.warnings),
            "errors": list(self.errors),
            "shape": list(self.shape),
            "dtype": self.dtype,
            "dynamic_range": _json_float(self.dynamic_range),
            "row_dynamic_range": _json_float(self.row_dynamic_range),
            "entry_dynamic_range": _json_float(self.entry_dynamic_range),
            "min_col_norm": _json_float(self.min_col_norm),
            "max_col_norm": _json_float(self.max_col_norm),
            "min_row_norm": _json_float(self.min_row_norm),
            "max_row_norm": _json_float(self.max_row_norm),
            "dead_columns": list(self.dead_columns),
            "dead_rows": list(self.dead_rows),
            "cond_2": None if self.cond_2 is None else _json_float(self.cond_2),
            "subnormal_risk": self.subnormal_risk,
            "subnormal_count": self.subnormal_count,
            "underflow_count": self.underflow_count,
            "overflow_count": self.overflow_count,
            "max_col_rel_err": (
                None
                if self.max_col_rel_err is None
                else _json_float(self.max_col_rel_err)
            ),
            "frobenius_rel_err": (
                None
                if self.frobenius_rel_err is None
                else _json_float(self.frobenius_rel_err)
            ),
            "has_recommended_equilibration": (
                self.recommended_equilibration is not None
            ),
            "per_table": {k: v.to_dict() for k, v in self.per_table.items()},
        }


def _safe_l2_norm(
    arr: np.ndarray, *, axis: int | None = None
) -> np.ndarray | float:
    """Compute L2 norm without intermediate squaring overflow or underflow.

    Scales each slice by an exact power of two derived from its maximum entry
    magnitude before squaring, then rescales by that power of two.
    """
    abs_a = np.abs(arr)
    if axis is None:
        if abs_a.size == 0:
            return 0.0
        mx = float(np.max(abs_a))
        if mx == 0.0:
            return 0.0
        if not math.isfinite(mx):
            return (
                math.nan
                if bool(np.any(np.isnan(abs_a)))
                else math.inf
            )
        _, exp = math.frexp(mx)
        scaled = np.ldexp(abs_a, -exp)
        return float(math.ldexp(float(np.sqrt(np.sum(scaled * scaled))), exp))

    if arr.shape[axis] == 0:
        out_shape = tuple(s for i, s in enumerate(arr.shape) if i != axis)
        return np.zeros(out_shape, dtype=np.float64)
    mx_arr = np.max(abs_a, axis=axis)
    out = np.zeros(mx_arr.shape, dtype=np.float64)
    nonfin = ~np.isfinite(mx_arr)
    if np.any(nonfin):
        has_nan = np.any(np.isnan(abs_a), axis=axis)
        out[nonfin] = np.where(has_nan[nonfin], math.nan, math.inf)
    nz = np.isfinite(mx_arr) & (mx_arr > 0.0)
    if np.any(nz):
        _, exp_nz = np.frexp(mx_arr[nz])
        full_exp = np.zeros(mx_arr.shape, dtype=np.int64)
        full_exp[nz] = exp_nz
        scaled = np.ldexp(abs_a, -np.expand_dims(full_exp, axis=axis))
        sq_sum = np.sum(scaled * scaled, axis=axis)
        out[nz] = np.ldexp(np.sqrt(sq_sum[nz]), exp_nz)
    return out


def _safe_axis_norms(
    arr: np.ndarray,
    *,
    axis: int,
    norm: Literal["l2", "linf", "l1"] = "l2",
) -> np.ndarray:
    """Overflow/underflow-safe vector norms along ``axis``."""
    if norm == "l2":
        res = _safe_l2_norm(arr, axis=axis)
        assert isinstance(res, np.ndarray)
        return res
    if norm == "linf":
        if arr.shape[axis] == 0:
            out_shape = tuple(s for i, s in enumerate(arr.shape) if i != axis)
            return np.zeros(out_shape, dtype=np.float64)
        return np.asarray(np.max(np.abs(arr), axis=axis), dtype=np.float64)
    if norm == "l1":
        if arr.shape[axis] == 0:
            out_shape = tuple(s for i, s in enumerate(arr.shape) if i != axis)
            return np.zeros(out_shape, dtype=np.float64)
        abs_a = np.abs(arr)
        mx_arr = np.max(abs_a, axis=axis)
        out = np.zeros(mx_arr.shape, dtype=np.float64)
        nonfin = ~np.isfinite(mx_arr)
        if np.any(nonfin):
            has_nan = np.any(np.isnan(abs_a), axis=axis)
            out[nonfin] = np.where(has_nan[nonfin], math.nan, math.inf)
        nz = np.isfinite(mx_arr) & (mx_arr > 0.0)
        if np.any(nz):
            _, exp_nz = np.frexp(mx_arr[nz])
            full_exp = np.zeros(mx_arr.shape, dtype=np.int64)
            full_exp[nz] = exp_nz
            scaled = np.ldexp(abs_a, -np.expand_dims(full_exp, axis=axis))
            s_sum = np.sum(scaled, axis=axis)
            out[nz] = np.ldexp(s_sum[nz], exp_nz)
        return out
    raise ValueError(f"unknown norm {norm!r}; expected 'l2', 'linf', or 'l1'")


def _dtype_normal_exp_bounds(dtype: np.dtype[Any]) -> tuple[int, int]:
    """Return ``(min_normal_exp, max_finite_exp)`` in base 2 for a float dtype."""
    real_dt = np.real(np.zeros(1, dtype=dtype)).dtype
    if real_dt.kind != "f":
        real_dt = np.dtype(np.float64)
    info = np.finfo(real_dt)
    min_exp = int(math.floor(math.log2(float(info.tiny))))
    max_exp = int(math.floor(math.log2(float(info.max))))
    return min_exp, max_exp


def _slice_safe_shift_bounds(
    slice_arr: np.ndarray,
    *,
    min_norm_exp: int,
    max_norm_exp: int,
) -> tuple[int, int]:
    """Return ``(k_min, k_max)`` such that ``ldexp(slice_arr, k)`` is 0-ULP exact.

    Every nonzero entry stays finite and loses no mantissa bits (no overflow and
    no new subnormal rounding; entries already subnormal cannot shift right).
    """
    abs_s = np.abs(slice_arr).ravel()
    nz = abs_s[np.isfinite(abs_s) & (abs_s > 0.0)]
    if nz.size == 0:
        return (min_norm_exp, max_norm_exp)
    mn = float(np.min(nz))
    mx = float(np.max(nz))
    lo_e = int(math.floor(math.log2(mn)))
    hi_e = int(math.ceil(math.log2(mx)))
    k_min = 0 if lo_e < min_norm_exp else (min_norm_exp - lo_e)
    k_max = max(0, max_norm_exp - hi_e)
    if k_min > k_max:
        return (0, 0)
    return (k_min, k_max)


def _ldexp_any(arr: np.ndarray, exp: Any) -> np.ndarray:
    """Apply exact power-of-two scaling ``arr * 2**exp`` for real or complex arrays."""
    if np.iscomplexobj(arr):
        re = np.ldexp(np.real(arr), exp)
        im = np.ldexp(np.imag(arr), exp)
        return (re + 1j * im).astype(arr.dtype, copy=False)
    return np.ldexp(arr, exp).astype(arr.dtype, copy=False)


def _radix2_ruiz_exponents(
    arr: np.ndarray,
    *,
    norm: Literal["l2", "linf", "l1"] = "l2",
    max_iters: int = 6,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute safe power-of-2 multiplicative shift exponents ``(r_exp, c_exp)``.

    Applying ``ldexp(ldexp(arr, r_exp[:, None]), c_exp[None, :])`` balances row
    and column norms while keeping every entry finite and 0-ULP exact in
    ``arr.dtype``.
    """
    m, n = int(arr.shape[0]), int(arr.shape[1])
    r_exp = np.zeros(m, dtype=np.int64)
    c_exp = np.zeros(n, dtype=np.int64)
    if m == 0 or n == 0:
        return r_exp, c_exp

    min_norm_exp, max_norm_exp = _dtype_normal_exp_bounds(arr.dtype)
    work = np.array(arr, copy=True)

    for _ in range(max_iters):
        changed = False
        col_norms = _safe_axis_norms(work, axis=0, norm=norm)
        for j in range(n):
            cn = float(col_norms[j])
            if not math.isfinite(cn) or cn <= 0.0:
                continue
            desired = -int(round(math.log2(cn)))
            if desired == 0:
                continue
            k_min, k_max = _slice_safe_shift_bounds(
                work[:, j], min_norm_exp=min_norm_exp, max_norm_exp=max_norm_exp
            )
            step = max(k_min, min(k_max, desired))
            # Also keep total scale exponent representable in float64.
            new_c = max(-1000, min(1000, int(c_exp[j]) + step))
            step = new_c - int(c_exp[j])
            if step != 0:
                c_exp[j] = new_c
                work[:, j] = _ldexp_any(work[:, j], step)
                changed = True

        row_norms = _safe_axis_norms(work, axis=1, norm=norm)
        for i in range(m):
            rn = float(row_norms[i])
            if not math.isfinite(rn) or rn <= 0.0:
                continue
            desired = -int(round(math.log2(rn)))
            if desired == 0:
                continue
            k_min, k_max = _slice_safe_shift_bounds(
                work[i, :], min_norm_exp=min_norm_exp, max_norm_exp=max_norm_exp
            )
            step = max(k_min, min(k_max, desired))
            new_r = max(-1000, min(1000, int(r_exp[i]) + step))
            step = new_r - int(r_exp[i])
            if step != 0:
                r_exp[i] = new_r
                work[i, :] = _ldexp_any(work[i, :], step)
                changed = True

        if not changed:
            break
    return r_exp, c_exp


def _recommend_radix2_equilibration(
    arr: np.ndarray, *, max_iters: int = 6
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact power-of-2 multiplicative scales ``(r, c)`` for a 2D array.

    Applying ``diag(r) @ arr @ diag(c)`` balances column and row L2 norms with
    exponent-only scaling that preserves normal mantissa bits.
    """
    r_exp, c_exp = _radix2_ruiz_exponents(arr, norm="l2", max_iters=max_iters)
    return np.ldexp(1.0, r_exp), np.ldexp(1.0, c_exp)


def _spec_for_array(arr: np.ndarray, dtype: Any | None) -> PrecisionSpec:
    """Resolve the :class:`PrecisionSpec` for ``arr`` (or explicit ``dtype``)."""
    if dtype is not None:
        return get_precision_spec(dtype)
    if arr.dtype.kind in ("f", "c"):
        real_dt = np.real(np.zeros(1, dtype=arr.dtype)).dtype
        try:
            return get_precision_spec(real_dt)
        except ValueError:
            return PRECISION_SPECS["fp64"]
    return PRECISION_SPECS["fp64"]


def _unwrap_array(obj: Any) -> np.ndarray:
    """Convert a Table, Arr, or array-like into a NumPy ndarray."""
    if hasattr(obj, "values") and isinstance(obj.values, np.ndarray):
        return obj.values
    if hasattr(obj, "numpy") and callable(obj.numpy):
        return np.asarray(obj.numpy())
    return np.asarray(obj)


def _extract_tables_from_ir(obj: Any) -> dict[str, np.ndarray] | None:
    """Extract named floating/complex constant tables from a Term/Kernel/Derivation."""
    term = None
    if type(obj).__name__ == "Term" and hasattr(obj, "tables"):
        term = obj
    elif hasattr(obj, "term") and hasattr(obj.term, "tables"):
        term = obj.term
    elif hasattr(obj, "_term") and hasattr(obj._term, "tables"):
        term = obj._term
    if term is None:
        return None
    out: dict[str, np.ndarray] = {}
    for tbl_name, tbl_val in term.tables:
        arr = _unwrap_array(tbl_val)
        if arr.dtype.kind in ("f", "c"):
            out[str(tbl_name)] = arr
    return out


def _audit_single_array(
    raw: Any,
    *,
    name: str,
    dynamic_range_warn: float,
    dynamic_range_fail: float | None,
    check_dead_columns: bool,
    check_dead_rows: bool,
    compute_svd_cond: bool,
    dtype: Any | None,
) -> ConditioningReport:
    arr = _unwrap_array(raw)
    if arr.ndim == 0:
        arr = arr.reshape((1,))
    if arr.dtype.kind not in ("f", "c", "i", "u"):
        raise TypeError(
            f"check_conditioning expects numeric array data for {name!r}, "
            f"got dtype {arr.dtype}"
        )

    spec = _spec_for_array(arr, dtype)
    work = np.asarray(
        arr, dtype=np.complex128 if np.iscomplexobj(arr) else np.float64
    )
    warnings_list: list[str] = []
    errors_list: list[str] = []

    finite_mask = np.isfinite(work)
    nonfinite_count = int(np.size(work) - np.count_nonzero(finite_mask))
    if nonfinite_count > 0:
        errors_list.append(
            f"{name}: contains {nonfinite_count} non-finite (NaN/Inf) entries"
        )

    abs_vals = np.abs(work[finite_mask]) if nonfinite_count else np.abs(work).ravel()
    nz_vals = abs_vals[abs_vals > 0.0]

    overflow_count = int(np.count_nonzero(nz_vals > spec.max_val)) + nonfinite_count
    underflow_count = int(np.count_nonzero(nz_vals < spec.min_subnormal))
    subnormal_count = int(
        np.count_nonzero((nz_vals >= spec.min_subnormal) & (nz_vals < spec.min_normal))
    )
    subnormal_risk = bool(subnormal_count > 0 or underflow_count > 0)

    if nz_vals.size > 0:
        max_abs = float(np.max(nz_vals))
        min_abs = float(np.min(nz_vals))
        entry_dyn = max_abs / min_abs if min_abs > 0.0 else math.inf
    else:
        entry_dyn = 1.0

    if overflow_count > nonfinite_count:
        errors_list.append(
            f"{name}: {overflow_count - nonfinite_count} nonzero entries exceed "
            f"{spec.name} max finite value ({spec.max_val:.3e})"
        )
    if underflow_count > 0:
        errors_list.append(
            f"{name}: {underflow_count} nonzero entries underflow below "
            f"{spec.name} min subnormal ({spec.min_subnormal:.3e}) and flush to zero"
        )
    if subnormal_count > 0:
        warnings_list.append(
            f"{name}: {subnormal_count} nonzero entries fall in the {spec.name} "
            f"subnormal range [{spec.min_subnormal:.3e}, {spec.min_normal:.3e})"
        )

    dead_columns: tuple[int, ...] = ()
    dead_rows: tuple[int, ...] = ()
    min_col_norm = 0.0
    max_col_norm = 0.0
    min_row_norm = 0.0
    max_row_norm = 0.0
    col_dyn = 1.0
    row_dyn = 1.0
    cond_2: float | None = None
    rec_eq: tuple[np.ndarray, np.ndarray] | None = None

    if work.ndim == 2:
        shape_2d: tuple[int, ...] = tuple(int(dim) for dim in work.shape)
        n_rows, n_cols = shape_2d[0], shape_2d[1]
        if n_rows > 0 and n_cols > 0:
            col_norms_raw = _safe_l2_norm(work, axis=0)
            row_norms_raw = _safe_l2_norm(work, axis=1)
            assert isinstance(col_norms_raw, np.ndarray)
            assert isinstance(row_norms_raw, np.ndarray)
            col_norms = col_norms_raw
            row_norms = row_norms_raw
            col_has_nz = np.any(work != 0, axis=0)
            row_has_nz = np.any(work != 0, axis=1)
            dead_columns = tuple(int(j) for j in range(n_cols) if not col_has_nz[j])
            dead_rows = tuple(int(i) for i in range(n_rows) if not row_has_nz[i])
        else:
            col_norms = np.zeros(n_cols, dtype=np.float64)
            row_norms = np.zeros(n_rows, dtype=np.float64)

        nz_cols = col_norms[np.isfinite(col_norms) & (col_norms > 0.0)]
        nz_rows = row_norms[np.isfinite(row_norms) & (row_norms > 0.0)]
        if nz_cols.size > 0:
            min_col_norm = float(np.min(nz_cols))
            max_col_norm = float(np.max(nz_cols))
            col_dyn = (
                max_col_norm / min_col_norm if min_col_norm > 0.0 else math.inf
            )
        if nz_rows.size > 0:
            min_row_norm = float(np.min(nz_rows))
            max_row_norm = float(np.max(nz_rows))
            row_dyn = (
                max_row_norm / min_row_norm if min_row_norm > 0.0 else math.inf
            )

        if dead_columns:
            msg_dc = (
                f"{name}: detected {len(dead_columns)} dead (all-zero) column(s) "
                f"at indices {list(dead_columns[:16])}"
                + ("..." if len(dead_columns) > 16 else "")
            )
            if check_dead_columns:
                errors_list.append(msg_dc)
            else:
                warnings_list.append(msg_dc)
        if dead_rows:
            msg_dr = (
                f"{name}: detected {len(dead_rows)} dead (all-zero) row(s) "
                f"at indices {list(dead_rows[:16])}"
                + ("..." if len(dead_rows) > 16 else "")
            )
            if check_dead_rows:
                errors_list.append(msg_dr)

        dynamic_range = col_dyn
        if dynamic_range_fail is not None and dynamic_range > dynamic_range_fail:
            errors_list.append(
                f"{name}: column-norm dynamic range {dynamic_range:.3e} "
                f"(min={min_col_norm:.3e}, max={max_col_norm:.3e}) exceeds "
                f"fail threshold {dynamic_range_fail:.3e}; equilibrate columns "
                f"or use relative/structural sparse packing"
            )
        elif dynamic_range > dynamic_range_warn:
            warnings_list.append(
                f"{name}: column-norm dynamic range {dynamic_range:.3e} "
                f"(min={min_col_norm:.3e}, max={max_col_norm:.3e}) exceeds "
                f"warn threshold {dynamic_range_warn:.3e}"
            )

        if dynamic_range_fail is not None and row_dyn > dynamic_range_fail:
            errors_list.append(
                f"{name}: row-norm dynamic range {row_dyn:.3e} "
                f"(min={min_row_norm:.3e}, max={max_row_norm:.3e}) exceeds "
                f"fail threshold {dynamic_range_fail:.3e}; consider row equilibration"
            )
        elif row_dyn > dynamic_range_warn:
            warnings_list.append(
                f"{name}: row-norm dynamic range {row_dyn:.3e} "
                f"(min={min_row_norm:.3e}, max={max_row_norm:.3e}) exceeds "
                f"warn threshold {dynamic_range_warn:.3e}"
            )

        if (
            compute_svd_cond
            and nonfinite_count == 0
            and n_rows > 0
            and n_cols > 0
            and max(n_rows, n_cols) <= _MAX_SVD_DIM
        ):
            svals = np.linalg.svd(work, compute_uv=False)
            if svals.size > 0:
                if svals[0] == 0.0 or svals[-1] == 0.0:
                    cond_2 = math.inf
                else:
                    cond_2 = float(svals[0] / svals[-1])
                if cond_2 > dynamic_range_warn:
                    warnings_list.append(
                        f"{name}: 2-norm condition number cond_2={cond_2:.3e} "
                        f"exceeds warn threshold {dynamic_range_warn:.3e}"
                    )

        if (
            nonfinite_count == 0
            and n_rows > 0
            and n_cols > 0
            and (
                col_dyn > dynamic_range_warn
                or row_dyn > dynamic_range_warn
                or subnormal_risk
            )
        ):
            rec_eq = _recommend_radix2_equilibration(work)
    else:
        dynamic_range = entry_dyn
        if nz_vals.size > 0:
            min_col_norm = float(np.min(nz_vals))
            max_col_norm = float(np.max(nz_vals))
        if dynamic_range_fail is not None and dynamic_range > dynamic_range_fail:
            errors_list.append(
                f"{name}: entry dynamic range {dynamic_range:.3e} exceeds "
                f"fail threshold {dynamic_range_fail:.3e}"
            )
        elif dynamic_range > dynamic_range_warn:
            warnings_list.append(
                f"{name}: entry dynamic range {dynamic_range:.3e} exceeds "
                f"warn threshold {dynamic_range_warn:.3e}"
            )

    ok = len(errors_list) == 0
    stmt = (
        f"operator {name!r} (shape={tuple(arr.shape)}, dtype={spec.name}) "
        f"conditioning check {'PASSED' if ok else 'FAILED'}: "
        f"dynamic_range={dynamic_range:.3e}, dead_cols={len(dead_columns)}, "
        f"underflow={underflow_count}"
    )
    fact = _make_exact_fact(
        kind="operator-conditioning",
        owner=name,
        detail=f"{name}:{spec.name}:{tuple(arr.shape)}",
        statement=stmt,
        passed=ok,
        provenance={
            "shape": tuple(arr.shape),
            "dtype": spec.name,
            "dynamic_range": dynamic_range,
            "row_dynamic_range": row_dyn,
            "min_col_norm": min_col_norm,
            "max_col_norm": max_col_norm,
            "dead_columns": dead_columns,
            "dead_rows": dead_rows,
            "cond_2": cond_2,
            "subnormal_risk": subnormal_risk,
            "underflow_count": underflow_count,
            "overflow_count": overflow_count,
        },
    )
    return ConditioningReport(
        name=name,
        ok=ok,
        warnings=tuple(warnings_list),
        errors=tuple(errors_list),
        dynamic_range=dynamic_range,
        min_col_norm=min_col_norm,
        max_col_norm=max_col_norm,
        dead_columns=dead_columns,
        dead_rows=dead_rows,
        cond_2=cond_2,
        subnormal_risk=subnormal_risk,
        underflow_count=underflow_count,
        recommended_equilibration=rec_eq,
        shape=tuple(arr.shape),
        dtype=spec.name,
        row_dynamic_range=row_dyn,
        min_row_norm=min_row_norm,
        max_row_norm=max_row_norm,
        entry_dynamic_range=entry_dyn,
        subnormal_count=subnormal_count,
        overflow_count=overflow_count,
        facts=(fact,),
    )


def check_conditioning(
    matrix_or_tables: Any,
    *,
    name: str = "operator",
    dynamic_range_warn: float = 1e8,
    dynamic_range_fail: float | None = None,
    check_dead_columns: bool = False,
    check_dead_rows: bool = False,
    compute_svd_cond: bool = True,
    dtype: Any | None = None,
) -> ConditioningReport:
    """Audit operator conditioning, dynamic range, dead modes, and range hazards.

    Accepts a NumPy array, :class:`~loopty.ir.table.Table`, mapping of named
    tables, or a Loopty ``Derivation`` / ``Kernel`` / ``Schedule`` / ``Term``
    (auditing all floating/complex constant tables attached to its IR).

    When ``dtype`` is ``None`` (default), each array or table is judged in its
    own floating-point format (e.g. ``fp32`` for a ``float32`` table).
    Non-finite values, overflow, and flush-to-zero underflow always fail
    (``ok=False``); dynamic range exceeding ``dynamic_range_warn`` and dead
    columns/rows are reported as warnings unless ``dynamic_range_fail`` or
    ``check_dead_columns`` / ``check_dead_rows`` is enabled.
    """
    _check_pos_finite(dynamic_range_warn, "dynamic_range_warn")
    if dynamic_range_fail is not None:
        _check_pos_finite(dynamic_range_fail, "dynamic_range_fail")
    explicit_spec = get_precision_spec(dtype) if dtype is not None else None

    tables_map: Mapping[str, Any] | None = None
    if isinstance(matrix_or_tables, Mapping):
        tables_map = matrix_or_tables
    else:
        extracted = _extract_tables_from_ir(matrix_or_tables)
        if extracted is not None:
            tables_map = extracted

    if tables_map is not None:
        if not tables_map:
            empty_dtype = explicit_spec.name if explicit_spec is not None else "fp64"
            fact = _make_exact_fact(
                kind="operator-conditioning",
                owner=name,
                detail=f"{name}:empty",
                statement=f"operator {name!r} has no floating constant tables to audit",
                passed=True,
                provenance={"table_count": 0},
            )
            return ConditioningReport(
                name=name,
                ok=True,
                warnings=(),
                errors=(),
                dynamic_range=1.0,
                min_col_norm=0.0,
                max_col_norm=0.0,
                dead_columns=(),
                dead_rows=(),
                cond_2=None,
                subnormal_risk=False,
                underflow_count=0,
                recommended_equilibration=None,
                dtype=empty_dtype,
                facts=(fact,),
                per_table={},
            )
        per_table: dict[str, ConditioningReport] = {}
        all_warnings: list[str] = []
        all_errors: list[str] = []
        all_facts: list[Any] = []
        worst_dyn = 1.0
        worst_row_dyn = 1.0
        worst_entry_dyn = 1.0
        min_cn_vals: list[float] = []
        max_cn = 0.0
        conds: list[float] = []
        sub_risk = False
        sub_count = 0
        uf_count = 0
        of_count = 0
        first_rec_eq: tuple[np.ndarray, np.ndarray] | None = None
        seen_dtypes: list[str] = []
        for tbl_name, tbl_val in tables_map.items():
            sub = _audit_single_array(
                tbl_val,
                name=str(tbl_name),
                dynamic_range_warn=dynamic_range_warn,
                dynamic_range_fail=dynamic_range_fail,
                check_dead_columns=check_dead_columns,
                check_dead_rows=check_dead_rows,
                compute_svd_cond=compute_svd_cond,
                dtype=dtype,
            )
            per_table[str(tbl_name)] = sub
            seen_dtypes.append(sub.dtype)
            all_warnings.extend(sub.warnings)
            all_errors.extend(sub.errors)
            all_facts.extend(sub.facts)
            worst_dyn = max(worst_dyn, sub.dynamic_range)
            worst_row_dyn = max(worst_row_dyn, sub.row_dynamic_range)
            worst_entry_dyn = max(worst_entry_dyn, sub.entry_dynamic_range)
            if sub.min_col_norm > 0.0:
                min_cn_vals.append(sub.min_col_norm)
            max_cn = max(max_cn, sub.max_col_norm)
            if sub.cond_2 is not None:
                conds.append(sub.cond_2)
            sub_risk = sub_risk or sub.subnormal_risk
            sub_count += sub.subnormal_count
            uf_count += sub.underflow_count
            of_count += sub.overflow_count
            if first_rec_eq is None and sub.recommended_equilibration is not None:
                first_rec_eq = sub.recommended_equilibration

        agg_dtype = (
            explicit_spec.name
            if explicit_spec is not None
            else (seen_dtypes[0] if len(set(seen_dtypes)) == 1 else "mixed")
        )
        return ConditioningReport(
            name=name,
            ok=len(all_errors) == 0,
            warnings=tuple(all_warnings),
            errors=tuple(all_errors),
            dynamic_range=worst_dyn,
            min_col_norm=min(min_cn_vals) if min_cn_vals else 0.0,
            max_col_norm=max_cn,
            dead_columns=tuple(
                col for sub in per_table.values() for col in sub.dead_columns
            ),
            dead_rows=tuple(
                row for sub in per_table.values() for row in sub.dead_rows
            ),
            cond_2=max(conds) if conds else None,
            subnormal_risk=sub_risk,
            underflow_count=uf_count,
            recommended_equilibration=first_rec_eq,
            dtype=agg_dtype,
            row_dynamic_range=worst_row_dyn,
            entry_dynamic_range=worst_entry_dyn,
            subnormal_count=sub_count,
            overflow_count=of_count,
            facts=tuple(all_facts),
            per_table=per_table,
        )

    return _audit_single_array(
        matrix_or_tables,
        name=name,
        dynamic_range_warn=dynamic_range_warn,
        dynamic_range_fail=dynamic_range_fail,
        check_dead_columns=check_dead_columns,
        check_dead_rows=check_dead_rows,
        compute_svd_cond=compute_svd_cond,
        dtype=dtype,
    )


def check_sparse_pack(
    dense: Any,
    val: Any,
    col: Any,
    *,
    nnz_per_row: Any = None,
    tol: float = 1e-14,
    name: str = "sparse_operator",
    allow_dropped_columns: bool = False,
    allow_dropped_rows: bool = True,
    dynamic_range_warn: float = 1e8,
    dtype: Any | None = None,
) -> ConditioningReport:
    """Verify a sparse-packed ``(val, col)`` table against its dense reference.

    Catches non-finite values, out-of-bounds column indices (including padded
    entries when ``nnz_per_row`` is omitted), silent mode truncation (dropped
    columns/rows), and per-column relative error exceeding ``tol``.
    """
    if (
        isinstance(tol, bool)
        or not isinstance(tol, int | float)
        or not math.isfinite(float(tol))
        or float(tol) < 0.0
    ):
        raise ValueError(f"tol must be finite and >= 0, got {tol!r}")
    tol_f = float(tol)

    dense_arr = _unwrap_array(dense)
    if dense_arr.ndim != 2:
        raise ValueError(
            f"check_sparse_pack expects a 2D dense matrix, got shape {dense_arr.shape}"
        )
    spec = _spec_for_array(dense_arr, dtype)
    dense_work = np.asarray(
        dense_arr, dtype=np.complex128 if np.iscomplexobj(dense_arr) else np.float64
    )
    n_rows, n_cols = int(dense_work.shape[0]), int(dense_work.shape[1])

    val_arr = _unwrap_array(val)
    col_arr = _unwrap_array(col)
    if col_arr.dtype.kind not in "iu" and col_arr.size:
        raise TypeError(f"col must hold integers, got {col_arr.dtype}")

    errors_list: list[str] = []
    warnings_list: list[str] = []

    dense_nonfin = int(np.size(dense_work) - np.count_nonzero(np.isfinite(dense_work)))
    if dense_nonfin > 0:
        errors_list.append(
            f"{name}: dense reference contains {dense_nonfin} non-finite "
            f"(NaN/Inf) entries"
        )

    hat = np.zeros_like(dense_work)
    if val_arr.ndim == 2 and col_arr.ndim == 2:
        if val_arr.shape != col_arr.shape:
            raise ValueError(
                f"val shape {val_arr.shape} does not match col shape {col_arr.shape}"
            )
        if val_arr.shape[0] != n_rows:
            raise ValueError(
                f"val row count {val_arr.shape[0]} does not match dense row count "
                f"{n_rows}"
            )
        max_nnz = int(val_arr.shape[1])
        if nnz_per_row is not None:
            nnz_arr = np.asarray(nnz_per_row, dtype=np.int64)
            if nnz_arr.shape != (n_rows,):
                raise ValueError(
                    f"nnz_per_row shape {nnz_arr.shape} != ({n_rows},)"
                )
            if np.any(nnz_arr < 0) or np.any(nnz_arr > max_nnz):
                raise ValueError(
                    f"nnz_per_row entries must lie in [0, {max_nnz}]"
                )
            mask = np.arange(max_nnz)[None, :] < nnz_arr[:, None]
        else:
            mask = np.ones((n_rows, max_nnz), dtype=bool)
        r_idx, k_idx = np.nonzero(mask)
        c_idx = np.asarray(col_arr[r_idx, k_idx], dtype=np.int64)
        v_flat = val_arr[r_idx, k_idx]
        val_nonfin = int(v_flat.size - np.count_nonzero(np.isfinite(v_flat)))
        if val_nonfin > 0:
            errors_list.append(
                f"{name}: sparse pack values contain {val_nonfin} non-finite "
                f"(NaN/Inf) entries"
            )
        oob = (c_idx < 0) | (c_idx >= n_cols)
        if np.any(oob):
            bad_cols = c_idx[oob][:8].tolist()
            errors_list.append(
                f"{name}: sparse pack contains out-of-bounds column indices "
                f"{bad_cols} for n_cols={n_cols}"
            )
        valid = (~oob) & np.isfinite(v_flat)
        if np.any(valid):
            np.add.at(hat, (r_idx[valid], c_idx[valid]), v_flat[valid])
    elif val_arr.ndim == 1 and col_arr.ndim == 1 and nnz_per_row is not None:
        nnz_arr = np.asarray(nnz_per_row, dtype=np.int64)
        if nnz_arr.shape != (n_rows,) or int(np.sum(nnz_arr)) != val_arr.size:
            raise ValueError(
                "1D sparse pack requires nnz_per_row of shape (n_rows,) summing "
                "to len(val)"
            )
        if col_arr.size != val_arr.size:
            raise ValueError(
                f"val length {val_arr.size} != col length {col_arr.size}"
            )
        val_nonfin = int(val_arr.size - np.count_nonzero(np.isfinite(val_arr)))
        if val_nonfin > 0:
            errors_list.append(
                f"{name}: sparse pack values contain {val_nonfin} non-finite "
                f"(NaN/Inf) entries"
            )
        r_idx = np.repeat(np.arange(n_rows, dtype=np.int64), nnz_arr)
        c_idx = np.asarray(col_arr, dtype=np.int64)
        oob = (c_idx < 0) | (c_idx >= n_cols)
        if np.any(oob):
            errors_list.append(
                f"{name}: sparse pack contains out-of-bounds column indices "
                f"{c_idx[oob][:8].tolist()} for n_cols={n_cols}"
            )
        valid = (~oob) & np.isfinite(val_arr)
        if np.any(valid):
            np.add.at(hat, (r_idx[valid], c_idx[valid]), val_arr[valid])
    else:
        raise ValueError(
            "check_sparse_pack expects 2D (n_rows, max_nnz) val/col arrays "
            "(or 1D val/col with nnz_per_row)"
        )

    col_norms_raw = _safe_l2_norm(dense_work, axis=0)
    row_norms_raw = _safe_l2_norm(dense_work, axis=1)
    assert isinstance(col_norms_raw, np.ndarray)
    assert isinstance(row_norms_raw, np.ndarray)
    col_norms = col_norms_raw
    row_norms = row_norms_raw

    col_has_nz = (
        np.any(dense_work != 0, axis=0)
        if n_rows > 0
        else np.zeros(n_cols, dtype=bool)
    )
    row_has_nz = (
        np.any(dense_work != 0, axis=1)
        if n_cols > 0
        else np.zeros(n_rows, dtype=bool)
    )
    hat_col_has_nz = (
        np.any(hat != 0, axis=0) if n_rows > 0 else np.zeros(n_cols, dtype=bool)
    )
    hat_row_has_nz = (
        np.any(hat != 0, axis=1) if n_cols > 0 else np.zeros(n_rows, dtype=bool)
    )

    nz_cols = col_norms[np.isfinite(col_norms) & (col_norms > 0.0)]
    nz_rows = row_norms[np.isfinite(row_norms) & (row_norms > 0.0)]
    min_col_norm = float(np.min(nz_cols)) if nz_cols.size > 0 else 0.0
    max_col_norm = float(np.max(nz_cols)) if nz_cols.size > 0 else 0.0
    col_dyn = max_col_norm / min_col_norm if min_col_norm > 0.0 else 1.0
    min_row_norm = float(np.min(nz_rows)) if nz_rows.size > 0 else 0.0
    max_row_norm = float(np.max(nz_rows)) if nz_rows.size > 0 else 0.0
    row_dyn = max_row_norm / min_row_norm if min_row_norm > 0.0 else 1.0

    dropped_cols = tuple(
        int(j) for j in range(n_cols) if col_has_nz[j] and not hat_col_has_nz[j]
    )
    dropped_rows = tuple(
        int(i) for i in range(n_rows) if row_has_nz[i] and not hat_row_has_nz[i]
    )

    diff = dense_work - hat
    diff_col_norms_raw = _safe_l2_norm(diff, axis=0)
    assert isinstance(diff_col_norms_raw, np.ndarray)
    diff_col_norms = diff_col_norms_raw

    col_rel_errs = np.zeros(n_cols, dtype=np.float64)
    for j in range(n_cols):
        if col_has_nz[j]:
            cn = float(col_norms[j])
            dn = float(diff_col_norms[j])
            if not math.isfinite(cn) or not math.isfinite(dn):
                col_rel_errs[j] = math.nan
            elif cn > 0.0:
                col_rel_errs[j] = dn / cn
            else:
                col_rel_errs[j] = 0.0 if dn == 0.0 else math.inf
        elif hat_col_has_nz[j]:
            col_rel_errs[j] = math.inf

    if n_cols > 0:
        max_col_rel_err = (
            math.nan
            if bool(np.any(np.isnan(col_rel_errs)))
            else float(np.max(col_rel_errs))
        )
    else:
        max_col_rel_err = 0.0

    frob_norm = float(_safe_l2_norm(dense_work))
    diff_frob = float(_safe_l2_norm(diff))
    if not math.isfinite(frob_norm) or not math.isfinite(diff_frob):
        frobenius_rel_err = math.nan
    elif frob_norm > 0.0:
        frobenius_rel_err = diff_frob / frob_norm
    else:
        frobenius_rel_err = 0.0 if diff_frob == 0.0 else math.inf

    if dropped_cols and not allow_dropped_columns:
        sample_info = ", ".join(
            f"col {j} (norm={col_norms[j]:.3e})" for j in dropped_cols[:8]
        )
        more = (
            f", ... (+{len(dropped_cols) - 8} more)" if len(dropped_cols) > 8 else ""
        )
        errors_list.append(
            f"{name}: sparse pack silently dropped {len(dropped_cols)} nonzero "
            f"column(s): [{sample_info}{more}]; column dynamic_range={col_dyn:.3e} "
            f"(min={min_col_norm:.3e}, max={max_col_norm:.3e}). Use "
            f"pack_sparse_verified(..., mode='relative'|'structural') or "
            f"column equilibration."
        )
    if dropped_rows and not allow_dropped_rows:
        errors_list.append(
            f"{name}: sparse pack dropped {len(dropped_rows)} nonzero row(s): "
            f"{list(dropped_rows[:16])}"
        )

    tol_slack = tol_f * (1.0 + 1e-12)
    bad_rel_cols = tuple(
        int(j)
        for j in range(n_cols)
        if (col_has_nz[j] or hat_col_has_nz[j])
        and not (allow_dropped_columns and j in dropped_cols)
        and not (col_rel_errs[j] <= tol_slack)
    )
    if bad_rel_cols:
        errors_list.append(
            f"{name}: {len(bad_rel_cols)} column(s) exceed relative error budget "
            f"tol={tol_f:.3e} (max_col_rel_err={max_col_rel_err:.3e}, "
            f"cols={list(bad_rel_cols[:12])})"
        )

    if col_dyn > dynamic_range_warn:
        warnings_list.append(
            f"{name}: dense operator column dynamic_range={col_dyn:.3e} "
            f"(min={min_col_norm:.3e}, max={max_col_norm:.3e}) exceeds "
            f"warn threshold {dynamic_range_warn:.3e}; consider equilibration"
        )

    fin_dense = dense_work[np.isfinite(dense_work)]
    abs_vals = np.abs(fin_dense).ravel()
    nz_vals = abs_vals[abs_vals > 0.0]
    underflow_count = int(np.count_nonzero(nz_vals < spec.min_subnormal))
    subnormal_count = int(
        np.count_nonzero((nz_vals >= spec.min_subnormal) & (nz_vals < spec.min_normal))
    )
    overflow_count = int(np.count_nonzero(nz_vals > spec.max_val)) + dense_nonfin
    subnormal_risk = bool(subnormal_count > 0 or underflow_count > 0)
    entry_dyn = (
        float(np.max(nz_vals) / np.min(nz_vals)) if nz_vals.size > 0 else 1.0
    )

    rec_eq: tuple[np.ndarray, np.ndarray] | None = None
    if (
        n_rows > 0
        and n_cols > 0
        and dense_nonfin == 0
        and (
            col_dyn > dynamic_range_warn
            or row_dyn > dynamic_range_warn
            or subnormal_risk
        )
    ):
        rec_eq = _recommend_radix2_equilibration(dense_work)

    cond_2: float | None = None
    if (
        n_rows > 0
        and n_cols > 0
        and max(n_rows, n_cols) <= _MAX_SVD_DIM
        and dense_nonfin == 0
    ):
        svals = np.linalg.svd(dense_work, compute_uv=False)
        if svals.size > 0:
            cond_2 = (
                math.inf
                if svals[0] == 0.0 or svals[-1] == 0.0
                else float(svals[0] / svals[-1])
            )

    all_dead_cols = (
        tuple(int(j) for j in range(n_cols) if not hat_col_has_nz[j])
        if n_rows > 0
        else ()
    )
    all_dead_rows = (
        tuple(int(i) for i in range(n_rows) if not hat_row_has_nz[i])
        if n_cols > 0
        else ()
    )
    ok = len(errors_list) == 0
    fact = _make_exact_fact(
        kind="sparse-pack-audit",
        owner=name,
        detail=f"{name}:tol={tol_f:.3e}",
        statement=(
            f"sparse pack of {name!r} (shape={(n_rows, n_cols)}) "
            f"{'PASSED' if ok else 'FAILED'}: max_col_rel_err={max_col_rel_err:.3e}, "
            f"dropped_columns={len(dropped_cols)}, tol={tol_f:.3e}"
        ),
        passed=ok,
        provenance={
            "shape": (n_rows, n_cols),
            "tol": tol_f,
            "max_col_rel_err": max_col_rel_err,
            "frobenius_rel_err": frobenius_rel_err,
            "dropped_columns": dropped_cols,
            "dropped_rows": dropped_rows,
            "dynamic_range": col_dyn,
        },
    )
    return ConditioningReport(
        name=name,
        ok=ok,
        warnings=tuple(warnings_list),
        errors=tuple(errors_list),
        dynamic_range=col_dyn,
        min_col_norm=min_col_norm,
        max_col_norm=max_col_norm,
        dead_columns=dropped_cols if dropped_cols else all_dead_cols,
        dead_rows=dropped_rows if dropped_rows else all_dead_rows,
        cond_2=cond_2,
        subnormal_risk=subnormal_risk,
        underflow_count=underflow_count,
        recommended_equilibration=rec_eq,
        shape=(n_rows, n_cols),
        dtype=spec.name,
        row_dynamic_range=row_dyn,
        min_row_norm=min_row_norm,
        max_row_norm=max_row_norm,
        entry_dynamic_range=entry_dyn,
        subnormal_count=subnormal_count,
        overflow_count=overflow_count,
        max_col_rel_err=max_col_rel_err,
        frobenius_rel_err=frobenius_rel_err,
        facts=(fact,),
    )
