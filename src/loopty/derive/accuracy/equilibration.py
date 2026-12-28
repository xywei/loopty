"""Diagonal scale equilibration for operators, pairs, and kernels."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .types import (
    _ENTRIES_ONLY,
    DerivationError,
    DerivedResult,
    _all_term_names,
    _fresh_name,
    _make_mul,
    _make_sub,
    _rebuild_children,
    _rebuild_term,
    _resolve_lanky_known_refs,
    _resolve_target_name,
    _resolve_term,
    _verify_and_wrap,
)

# ---------------------------------------------------------------------------
# Diagonal Scale Equilibration (EXACT, 0-ULP when radix2=True)
# ---------------------------------------------------------------------------


def _ulp_distance_real(a: np.ndarray, b: np.ndarray) -> int:
    """Maximum integer IEEE-754 ULP distance between two finite real float arrays."""
    a_arr = np.ascontiguousarray(a)
    b_arr = np.ascontiguousarray(b, dtype=a_arr.dtype)
    if a_arr.size == 0:
        return 0
    if a_arr.dtype == np.float64:
        ia = a_arr.view(np.int64)
        ib = b_arr.view(np.int64)
        sign_bit = np.int64(-1 << 63)
        oa = np.where(ia < 0, sign_bit - ia, ia)
        ob = np.where(ib < 0, sign_bit - ib, ib)
        # Signed-zero equivalence: -0.0 and +0.0 are 0 ULP apart.
        diff = np.where((a_arr == 0.0) & (b_arr == 0.0), 0, np.abs(oa - ob))
        return int(np.max(diff))
    if a_arr.dtype == np.float32:
        ia32 = a_arr.view(np.int32).astype(np.int64)
        ib32 = b_arr.view(np.int32).astype(np.int64)
        sign_bit32 = np.int64(0x80000000)
        oa32 = np.where(ia32 < 0, -sign_bit32 - ia32, ia32)
        ob32 = np.where(ib32 < 0, -sign_bit32 - ib32, ib32)
        diff32 = np.where((a_arr == 0.0) & (b_arr == 0.0), 0, np.abs(oa32 - ob32))
        return int(np.max(diff32))
    return 0 if np.array_equal(a_arr, b_arr) else 1


def _max_ulp_distance(a: np.ndarray, b: np.ndarray) -> int:
    """Maximum ULP distance for real or complex floating arrays."""
    if np.iscomplexobj(a) or np.iscomplexobj(b):
        return max(
            _ulp_distance_real(np.real(a), np.real(b)),
            _ulp_distance_real(np.imag(a), np.imag(b)),
        )
    return _ulp_distance_real(a, b)


def _nonzero_dynamic_range(norms: np.ndarray) -> float:
    nz = norms[np.isfinite(norms) & (norms > 0.0)]
    if nz.size <= 1:
        return 1.0
    mn = float(np.min(nz))
    mx = float(np.max(nz))
    return mx / mn if mn > 0.0 else math.inf


def _unwrap_matrix_2d(obj: Any, *, label: str) -> np.ndarray:
    """``obj`` as a finite matrix of floats, with every entry as it was."""
    if hasattr(obj, "values") and isinstance(obj.values, np.ndarray):
        raw = obj.values
    elif hasattr(obj, "numpy") and callable(obj.numpy):
        raw = np.asarray(obj.numpy())
    else:
        raw = np.asarray(obj)
    if raw.ndim != 2:
        raise ValueError(f"{label} must be a 2D array, got shape {raw.shape}")
    if raw.dtype.kind not in "iubfc":
        raise TypeError(f"{label} must have numeric dtype, got {raw.dtype}")
    if not np.all(np.isfinite(raw)):
        raise ValueError(f"{label} contains non-finite (NaN/Inf) entries")
    double = np.complex128 if raw.dtype.kind == "c" else np.float64
    if raw.dtype.kind in "fc" and raw.dtype.itemsize <= np.dtype(double).itemsize:
        return raw
    with np.errstate(over="ignore", under="ignore"):
        arr = raw.astype(double)
    lost = (
        arr.astype(raw.dtype) != raw
        if raw.dtype.kind in "fc"
        else np.frompyfunc(lambda a, b: int(a) != int(b), 2, 1)(arr, raw).astype(bool)
    )
    if np.any(lost):
        at = np.argwhere(lost)[0].tolist()
        raise ValueError(
            f"{label} has entries that double precision does not hold, the first at "
            f"{at} = {raw[tuple(at)]}; round it yourself, with .astype"
        )
    return arr


def _divided(
    arr: np.ndarray, rows: np.ndarray, cols: np.ndarray, *, label: str
) -> np.ndarray:
    """``arr[i, j] / (rows[i] * cols[j])``, each part within two roundings.

    Mantissas and exponents are kept apart, so that nothing on the way overflows
    or loses digits. A result outside the normal range is refused.
    """
    from loopty.derive._core import DerivationRefusal

    row_m, row_e = np.frexp(rows.astype(np.float64))
    col_m, col_e = np.frexp(cols.astype(np.float64))
    mantissa = row_m[:, None] * col_m[None, :]
    exponent = row_e.astype(np.int64)[:, None] + col_e.astype(np.int64)[None, :]
    info = np.finfo(arr.dtype)
    unscaled = (rows[:, None] == 1) & (cols[None, :] == 1)

    def part(values: np.ndarray) -> np.ndarray:
        value_m, value_e = np.frexp(values.astype(np.float64))
        with np.errstate(over="ignore", under="ignore"):
            out = np.ldexp(value_m / mantissa, value_e - exponent).astype(values.dtype)
        out = np.where(unscaled, values, out)
        size = np.abs(out)
        if np.any((values != 0) & ~unscaled & ~((size >= info.tiny) & (size < np.inf))):
            raise DerivationRefusal(
                f"{label!r} has entries too far apart to be scaled without leaving "
                "the normal range; use radix2=True, which scales as far as it is exact"
            )
        return out

    if arr.dtype.kind != "c":
        return part(arr)
    scaled = np.empty_like(arr)
    scaled.real, scaled.imag = part(arr.real), part(arr.imag)
    return scaled


def _refuse_reads_left(term: Any, table: str, step: str) -> None:
    """Refuse ``term`` where it still reads ``table``, and say in what."""
    from loopty.derive._core import DerivationRefusal
    from loopty.ir.expr import VAR_TYPES
    from loopty.ir.trace import _nodes

    for st in term.stmts:
        for where, parts in (
            ("a condition", (st.guard, *(pair[0] for pair in st.path))),
            ("an index that is written", st.assignee.indices),
            ("a statement", (st.expr, *st.lets)),
        ):
            if any(
                isinstance(node, VAR_TYPES) and node.name == table
                for part in parts
                if part is not None
                for node in _nodes(part)
            ):
                raise DerivationRefusal(
                    f"{step}({table!r}) refused: {term.name!r} still reads {table!r} "
                    f"in {where}, which the step does not rewrite. Read a second "
                    "table with the same values there"
                )


@dataclass(frozen=True)
class EquilibratedOperator:
    """Diagonal scale equilibration of a single 2D operator ``A``.

    Satisfies the algebraic identity:
    - ``axis='col'``: ``A == scaled @ diag(scale)``, ``scaled == A @ diag(inv_scale)``
    - ``axis='row'``: ``A == diag(scale) @ scaled``, ``scaled == diag(inv_scale) @ A``
    - ``axis='both'``: ``A == diag(row_scale) @ scaled @ diag(col_scale)``

    When ``radix2=True``, every scale factor is a power of two clamped to keep
    every nonzero entry finite and normal, so scaling modifies only the
    IEEE-754 exponent field (**0 ULP** entry error, compared entry by entry).
    Power-of-two scaling does not change rounding in ``fp64`` when nothing
    overflows or underflows; it buys exponent-range safety (e.g. for ``fp32`` /
    ``fp16`` storage) and protection against downstream absolute thresholds.
    """

    scaled: np.ndarray
    scale: np.ndarray
    inv_scale: np.ndarray
    row_scale: np.ndarray | None
    col_scale: np.ndarray | None
    axis: Literal["col", "row", "both"]
    radix2: bool
    norm: Literal["l2", "linf", "l1"]
    original_dynamic_range: float
    equilibrated_dynamic_range: float
    max_reconstruction_rel_err: float
    max_reconstruction_ulp: int
    tier: Any
    certificate: Any
    #: Each entry of ``A`` is the product of its scales and its entry of
    #: ``scaled`` within this relative error, for each real and imaginary part.
    error_bound: float = 0.0

    def reconstruct(self) -> np.ndarray:
        """Reconstruct ``A`` from ``scaled`` and the diagonal scale factor(s)."""
        if self.axis == "col":
            return (self.scaled * self.scale[None, :]).astype(
                self.scaled.dtype, copy=False
            )
        if self.axis == "row":
            return (self.scale[:, None] * self.scaled).astype(
                self.scaled.dtype, copy=False
            )
        assert self.row_scale is not None and self.col_scale is not None
        return (
            (self.row_scale[:, None] * self.scaled) * self.col_scale[None, :]
        ).astype(self.scaled.dtype, copy=False)

    def summary(self) -> str:
        return (
            f"EquilibratedOperator(shape={self.scaled.shape}, axis={self.axis!r}, "
            f"radix2={self.radix2}, tier={self.tier.value}, "
            f"dynamic_range: {self.original_dynamic_range:.3e} -> "
            f"{self.equilibrated_dynamic_range:.3e}, "
            f"max_reconstruction_ulp={self.max_reconstruction_ulp})"
        )


@dataclass(frozen=True)
class EquilibratedOperatorPair:
    """Diagonal scale rebalancing of a composed operator pair ``B @ A``.

    Computes ``B_scaled = B @ diag(scale)`` and ``A_scaled = diag(inv_scale) @ A``
    so that ``B_scaled @ A_scaled == B @ A`` algebraically while minimizing
    ``max(dynamic_range(B_scaled), dynamic_range(A_scaled))`` via
    geometric-mean equilibration ``scale_j = sqrt(||A_{j,:}|| / ||B_{:,j}||)``.
    When ``radix2=True``, exponents are rounded to powers of two and clamped to
    each operand's normal range so entry scaling is **0 ULP**, compared entry by entry.
    """

    B_scaled: np.ndarray
    A_scaled: np.ndarray
    scale: np.ndarray
    inv_scale: np.ndarray
    radix2: bool
    norm: Literal["l2", "linf", "l1"]
    original_B_dynamic_range: float
    original_A_dynamic_range: float
    equilibrated_B_dynamic_range: float
    equilibrated_A_dynamic_range: float
    max_pair_dynamic_range_before: float
    max_pair_dynamic_range_after: float
    max_composition_rel_err: float
    max_scaling_ulp: int
    tier: Any
    certificate: Any
    #: Each term ``B[i, j] * A[j, k]`` is ``B_scaled[i, j] * A_scaled[j, k]`` within
    #: this relative error, for real matrices and for each part of complex ones.
    error_bound: float = 0.0

    def summary(self) -> str:
        return (
            f"EquilibratedOperatorPair(B={self.B_scaled.shape}, "
            f"A={self.A_scaled.shape}, radix2={self.radix2}, "
            f"tier={self.tier.value}, "
            f"B_dyn: {self.original_B_dynamic_range:.3e} -> "
            f"{self.equilibrated_B_dynamic_range:.3e}, "
            f"A_dyn: {self.original_A_dynamic_range:.3e} -> "
            f"{self.equilibrated_A_dynamic_range:.3e}, "
            f"max_scaling_ulp={self.max_scaling_ulp})"
        )


def equilibrate_operator(
    matrix: Any,
    *,
    axis: Literal["col", "row", "both"] = "col",
    radix2: bool = True,
    norm: Literal["l2", "linf", "l1"] = "l2",
    max_iters: int = 6,
    name: str = "operator",
) -> EquilibratedOperator:
    """Compute a checked diagonal scale equilibration of a 2D operator ``A``.

    Parameters
    ----------
    matrix:
        2D array-like or :class:`~loopty.ir.table.Table`.
    axis:
        ``"col"`` (default): ``A = A_scaled @ diag(s)``;
        ``"row"``: ``A = diag(s) @ A_scaled``;
        ``"both"``: Ruiz-style ``A = diag(r) @ A_scaled @ diag(c)``.
    radix2:
        If ``True`` (default), round all scale factors to powers of two clamped
        to keep every entry finite and normal, and verify 0-ULP round-trip
        reconstruction (``SoundnessTier.EXACT``). If ``False``, uses continuous
        norm scaling and returns ``SoundnessTier.BOUNDED_APPROX`` with the
        measured round-trip error.
    norm:
        Vector norm used to measure column/row magnitudes (``"l2"``, ``"linf"``,
        or ``"l1"``).
    """
    from lanky.ledger import Fact, Status

    from loopty.derive._core import DerivationRefusal, SoundnessTier
    from loopty.verify.precision import (
        _dtype_normal_exp_bounds,
        _ldexp_any,
        _radix2_ruiz_exponents,
        _safe_axis_norms,
        _safe_l2_norm,
        _slice_safe_shift_bounds,
    )

    if axis not in ("col", "row", "both"):
        raise ValueError(f"unknown axis {axis!r}; expected 'col', 'row', or 'both'")
    arr = _unwrap_matrix_2d(matrix, label=name)
    m, n = int(arr.shape[0]), int(arr.shape[1])
    real_dtype = np.real(arr).dtype if np.iscomplexobj(arr) else arr.dtype
    min_norm_exp, max_norm_exp = _dtype_normal_exp_bounds(arr.dtype)
    scale_cap = min(abs(min_norm_exp) - 2, max_norm_exp - 2, 1000)

    exp_span: int | None = None
    if axis == "col":
        norms = _safe_axis_norms(arr, axis=0, norm=norm)
        orig_dyn = _nonzero_dynamic_range(norms)
        if radix2:
            shift_exp = np.zeros(n, dtype=np.int64)
            for j in range(n):
                cn = float(norms[j])
                if not math.isfinite(cn) or cn <= 0.0:
                    continue
                desired = -int(round(math.log2(cn)))
                k_min, k_max = _slice_safe_shift_bounds(
                    arr[:, j],
                    min_norm_exp=min_norm_exp,
                    max_norm_exp=max_norm_exp,
                )
                lo = max(k_min, -scale_cap)
                hi = min(k_max, scale_cap)
                shift_exp[j] = max(lo, min(hi, desired)) if lo <= hi else 0
            exp_span = int(np.max(shift_exp) - np.min(shift_exp)) if n > 0 else 0
            scaled = _ldexp_any(arr, shift_exp[None, :])
            s_typed = np.ldexp(1.0, -shift_exp).astype(real_dtype)
            inv_s_typed = np.ldexp(1.0, shift_exp).astype(real_dtype)
        else:
            s_arr = np.ones(n, dtype=np.float64)
            inv_arr = np.ones(n, dtype=np.float64)
            scaled = np.array(arr, copy=True)
            for j in range(n):
                cn = float(norms[j])
                if not math.isfinite(cn) or cn <= 0.0:
                    continue
                k_min, k_max = _slice_safe_shift_bounds(
                    arr[:, j],
                    min_norm_exp=min_norm_exp,
                    max_norm_exp=max_norm_exp,
                )
                lo_e = max(k_min, -scale_cap) + 1
                hi_e = min(k_max, scale_cap) - 1
                desired_log2 = -math.log2(cn)
                if lo_e <= hi_e:
                    clamped = max(float(lo_e), min(float(hi_e), desired_log2))
                else:
                    clamped = 0.0
                inv_val = math.pow(2.0, clamped)
                s_val = math.pow(2.0, -clamped)
                s_arr[j] = s_val
                inv_arr[j] = inv_val
                scaled[:, j] = (arr[:, j] * inv_val).astype(arr.dtype, copy=False)
            s_typed = s_arr.astype(real_dtype)
            inv_s_typed = inv_arr.astype(real_dtype)
        eq_dyn = _nonzero_dynamic_range(_safe_axis_norms(scaled, axis=0, norm=norm))
        row_scale: np.ndarray | None = None
        col_scale: np.ndarray | None = s_typed
        scale_out = s_typed
        inv_scale_out = inv_s_typed
    elif axis == "row":
        norms = _safe_axis_norms(arr, axis=1, norm=norm)
        orig_dyn = _nonzero_dynamic_range(norms)
        if radix2:
            shift_exp = np.zeros(m, dtype=np.int64)
            for i in range(m):
                rn = float(norms[i])
                if not math.isfinite(rn) or rn <= 0.0:
                    continue
                desired = -int(round(math.log2(rn)))
                k_min, k_max = _slice_safe_shift_bounds(
                    arr[i, :],
                    min_norm_exp=min_norm_exp,
                    max_norm_exp=max_norm_exp,
                )
                lo = max(k_min, -scale_cap)
                hi = min(k_max, scale_cap)
                shift_exp[i] = max(lo, min(hi, desired)) if lo <= hi else 0
            exp_span = int(np.max(shift_exp) - np.min(shift_exp)) if m > 0 else 0
            scaled = _ldexp_any(arr, shift_exp[:, None])
            s_typed = np.ldexp(1.0, -shift_exp).astype(real_dtype)
            inv_s_typed = np.ldexp(1.0, shift_exp).astype(real_dtype)
        else:
            s_arr = np.ones(m, dtype=np.float64)
            inv_arr = np.ones(m, dtype=np.float64)
            scaled = np.array(arr, copy=True)
            for i in range(m):
                rn = float(norms[i])
                if not math.isfinite(rn) or rn <= 0.0:
                    continue
                k_min, k_max = _slice_safe_shift_bounds(
                    arr[i, :],
                    min_norm_exp=min_norm_exp,
                    max_norm_exp=max_norm_exp,
                )
                lo_e = max(k_min, -scale_cap) + 1
                hi_e = min(k_max, scale_cap) - 1
                desired_log2 = -math.log2(rn)
                if lo_e <= hi_e:
                    clamped = max(float(lo_e), min(float(hi_e), desired_log2))
                else:
                    clamped = 0.0
                inv_val = math.pow(2.0, clamped)
                s_val = math.pow(2.0, -clamped)
                s_arr[i] = s_val
                inv_arr[i] = inv_val
                scaled[i, :] = (arr[i, :] * inv_val).astype(arr.dtype, copy=False)
            s_typed = s_arr.astype(real_dtype)
            inv_s_typed = inv_arr.astype(real_dtype)
        eq_dyn = _nonzero_dynamic_range(_safe_axis_norms(scaled, axis=1, norm=norm))
        row_scale = s_typed
        col_scale = None
        scale_out = s_typed
        inv_scale_out = inv_s_typed
    else:
        orig_dyn = max(
            _nonzero_dynamic_range(_safe_axis_norms(arr, axis=0, norm=norm)),
            _nonzero_dynamic_range(_safe_axis_norms(arr, axis=1, norm=norm)),
        )
        if radix2:
            r_shift, c_shift = _radix2_ruiz_exponents(
                arr, norm=norm, max_iters=max_iters
            )
            r_shift = np.clip(r_shift, -scale_cap, scale_cap)
            c_shift = np.clip(c_shift, -scale_cap, scale_cap)
            both_exps = np.concatenate((r_shift, c_shift))
            exp_span = (
                int(np.max(both_exps) - np.min(both_exps)) if both_exps.size > 0 else 0
            )
            scaled = _ldexp_any(_ldexp_any(arr, r_shift[:, None]), c_shift[None, :])
            r_s = np.ldexp(1.0, -r_shift).astype(real_dtype)
            c_s = np.ldexp(1.0, -c_shift).astype(real_dtype)
            inv_c = np.ldexp(1.0, c_shift).astype(real_dtype)
        else:
            work = np.array(arr, copy=True)
            r_s_f = np.ones(m, dtype=np.float64)
            c_s_f = np.ones(n, dtype=np.float64)
            for _ in range(max_iters):
                col_norms_iter = _safe_axis_norms(work, axis=0, norm=norm)
                for j in range(n):
                    val_c = float(col_norms_iter[j])
                    if not math.isfinite(val_c) or val_c <= 0.0:
                        continue
                    k_min, k_max = _slice_safe_shift_bounds(
                        work[:, j],
                        min_norm_exp=min_norm_exp,
                        max_norm_exp=max_norm_exp,
                    )
                    lo_e, hi_e = k_min + 1, k_max - 1
                    if lo_e <= hi_e:
                        shift = max(float(lo_e), min(float(hi_e), -math.log2(val_c)))
                        fac = math.pow(2.0, shift)
                        cand_c = c_s_f[j] / fac
                        if (
                            math.isfinite(cand_c)
                            and abs(math.log2(cand_c)) <= scale_cap
                        ):
                            work[:, j] = (work[:, j] * fac).astype(
                                arr.dtype, copy=False
                            )
                            c_s_f[j] = cand_c
                row_norms_iter = _safe_axis_norms(work, axis=1, norm=norm)
                for i in range(m):
                    val_r = float(row_norms_iter[i])
                    if not math.isfinite(val_r) or val_r <= 0.0:
                        continue
                    k_min, k_max = _slice_safe_shift_bounds(
                        work[i, :],
                        min_norm_exp=min_norm_exp,
                        max_norm_exp=max_norm_exp,
                    )
                    lo_e, hi_e = k_min + 1, k_max - 1
                    if lo_e <= hi_e:
                        shift = max(float(lo_e), min(float(hi_e), -math.log2(val_r)))
                        fac = math.pow(2.0, shift)
                        cand_r = r_s_f[i] / fac
                        if (
                            math.isfinite(cand_r)
                            and abs(math.log2(cand_r)) <= scale_cap
                        ):
                            work[i, :] = (work[i, :] * fac).astype(
                                arr.dtype, copy=False
                            )
                            r_s_f[i] = cand_r
            scaled = work.astype(arr.dtype, copy=False)
            r_s = r_s_f.astype(real_dtype)
            c_s = c_s_f.astype(real_dtype)
            inv_c = (1.0 / c_s_f).astype(real_dtype)
        eq_dyn = max(
            _nonzero_dynamic_range(_safe_axis_norms(scaled, axis=0, norm=norm)),
            _nonzero_dynamic_range(_safe_axis_norms(scaled, axis=1, norm=norm)),
        )
        row_scale = r_s
        col_scale = c_s
        scale_out = c_s
        inv_scale_out = inv_c

    error_bound = 0.0
    if not radix2:
        # From the scales as they are stored: two roundings, whatever the search did.
        scaled = _divided(
            arr,
            np.ones(m) if row_scale is None else row_scale,
            np.ones(n) if col_scale is None else col_scale,
            label=name,
        )
        error_bound = 2.0 * float(np.finfo(real_dtype).eps)

    if not np.all(np.isfinite(scaled)):
        raise DerivationRefusal(
            f"equilibrate_operator({name!r}) produced non-finite scaled entries"
        )

    if axis == "col":
        recon = (scaled * scale_out[None, :]).astype(arr.dtype, copy=False)
    elif axis == "row":
        recon = (scale_out[:, None] * scaled).astype(arr.dtype, copy=False)
    else:
        assert row_scale is not None and col_scale is not None
        recon = ((row_scale[:, None] * scaled) * col_scale[None, :]).astype(
            arr.dtype, copy=False
        )

    if not np.all(np.isfinite(recon)):
        raise DerivationRefusal(
            f"equilibrate_operator({name!r}) failed finite round-trip reconstruction"
        )

    frob = float(_safe_l2_norm(arr))
    diff_frob = float(_safe_l2_norm(arr - recon))
    rel_err = (
        diff_frob / frob
        if frob > 0.0
        else (0.0 if diff_frob == 0.0 else math.inf)
    )
    max_ulp = _max_ulp_distance(arr, recon)

    if radix2 and (max_ulp != 0 or rel_err != 0.0):
        raise DerivationRefusal(
            f"equilibrate_operator({name!r}, radix2=True) failed exact 0-ULP "
            f"round-trip verification (max_reconstruction_ulp={max_ulp}, "
            f"rel_err={rel_err:.3e})"
        )

    prov_single: dict[str, Any] = {
        "axis": axis,
        "radix2": radix2,
        "norm": norm,
        "original_dynamic_range": orig_dyn,
        "equilibrated_dynamic_range": eq_dyn,
        "max_reconstruction_rel_err": rel_err,
        "max_reconstruction_ulp": max_ulp,
        "error_bound": error_bound,
    }
    if radix2:
        ref_names = [
            "power_of_two_keeps_digits",
            "power_of_two_moves_range",
            "radix2_diagonal_norm_bound",
        ]
        if axis == "both":
            ref_names.append("radix2_similarity_condition_bound")
        known_refs, known_fact_ids = _resolve_lanky_known_refs(*ref_names)
        prov_single["lanky_known_refs"] = known_refs
        if known_fact_ids:
            prov_single["lanky_known_fact_ids"] = known_fact_ids
        if exp_span is not None:
            prov_single["exponent_span"] = exp_span
            prov_single["condition_factor_bound_log2"] = (
                2 * exp_span if axis == "both" else exp_span
            )
        tier = SoundnessTier.EXACT
        cert = Fact(
            id=f"derive:equilibrate_operator:{name}:{axis}",
            kind="derive.exact",
            statement=(
                f"every entry of {name!r} equals the floating-point product of its "
                f"powers of two and its scaled entry (axis={axis!r}, "
                f"dynamic_range {orig_dyn:.3e} -> {eq_dyn:.3e})"
            ),
            status=Status.DECIDED,
            decided_by="comparison of the entries",
            provenance=prov_single,
            owner=name,
        )
    else:
        tier = SoundnessTier.BOUNDED_APPROX
        cert = Fact(
            id=f"derive:equilibrate_operator:{name}:{axis}",
            kind="equilibrate-approx",
            statement=(
                f"the entries of {name!r} and the products of their scales and scaled "
                f"entries differ by a relative {rel_err:.3e} in norm, compared in "
                f"floating point (axis={axis!r}, dynamic_range {orig_dyn:.3e} -> "
                f"{eq_dyn:.3e}). The bound {error_bound:.3e} on each entry counts two "
                "roundings and is not proved here"
            ),
            status=Status.TESTED,
            decided_by="comparison of the entries",
            provenance=prov_single,
            owner=name,
        )
    return EquilibratedOperator(
        scaled=scaled,
        scale=scale_out,
        inv_scale=inv_scale_out,
        row_scale=row_scale,
        col_scale=col_scale,
        axis=axis,
        radix2=radix2,
        norm=norm,
        original_dynamic_range=orig_dyn,
        equilibrated_dynamic_range=eq_dyn,
        max_reconstruction_rel_err=rel_err,
        max_reconstruction_ulp=max_ulp,
        tier=tier,
        certificate=cert,
        error_bound=error_bound,
    )


def equilibrate_operator_pair(
    B: Any,
    A: Any,
    *,
    radix2: bool = True,
    norm: Literal["l2", "linf", "l1"] = "l2",
    name: str = "operator_pair",
) -> EquilibratedOperatorPair:
    """Checked diagonal scale equilibration for a composed pair ``B @ A``.

    Computes ``d_j = sqrt(||A_{j,:}|| / ||B_{:,j}||)`` (rounded to nearest power
    of two and clamped to keep every entry of both ``B`` and ``A`` finite and
    normal when ``radix2=True``) and returns ``B_scaled = B @ diag(d)``,
    ``A_scaled = diag(1/d) @ A`` satisfying ``B_scaled @ A_scaled == B @ A``.
    """
    from lanky.ledger import Fact, Status

    from loopty.derive._core import DerivationRefusal, SoundnessTier
    from loopty.verify.precision import (
        _dtype_normal_exp_bounds,
        _ldexp_any,
        _safe_axis_norms,
        _safe_l2_norm,
        _slice_safe_shift_bounds,
    )

    B_arr = _unwrap_matrix_2d(B, label=f"{name}.B")
    A_arr = _unwrap_matrix_2d(A, label=f"{name}.A")
    if B_arr.shape[1] != A_arr.shape[0]:
        raise ValueError(
            f"incompatible shapes for B @ A: B has shape {B_arr.shape} and "
            f"A has shape {A_arr.shape}"
        )
    k = int(B_arr.shape[1])
    b_min_exp, b_max_exp = _dtype_normal_exp_bounds(B_arr.dtype)
    a_min_exp, a_max_exp = _dtype_normal_exp_bounds(A_arr.dtype)
    # Keep scale / inv_scale in float64 unless both inputs are float32 and within range.
    scale_cap = 1000

    b_norms = _safe_axis_norms(B_arr, axis=0, norm=norm)
    a_norms = _safe_axis_norms(A_arr, axis=1, norm=norm)
    orig_b_dyn = _nonzero_dynamic_range(b_norms)
    orig_a_dyn = _nonzero_dynamic_range(a_norms)

    both_nz = (a_norms > 0.0) & (b_norms > 0.0)
    if np.any(both_nz):
        ref_log2 = float(
            np.median(0.5 * (np.log2(a_norms[both_nz]) + np.log2(b_norms[both_nz])))
        )
    else:
        ref_log2 = 0.0

    desired_log2 = np.zeros(k, dtype=np.float64)
    for j in range(k):
        an = float(a_norms[j])
        bn = float(b_norms[j])
        if an > 0.0 and bn > 0.0:
            desired_log2[j] = 0.5 * (math.log2(an) - math.log2(bn))
        elif an > 0.0:
            desired_log2[j] = math.log2(an) - ref_log2
        elif bn > 0.0:
            desired_log2[j] = ref_log2 - math.log2(bn)

    pair_exp_span: int | None = None
    if radix2:
        exp = np.zeros(k, dtype=np.int64)
        for j in range(k):
            kb_min, kb_max = _slice_safe_shift_bounds(
                B_arr[:, j], min_norm_exp=b_min_exp, max_norm_exp=b_max_exp
            )
            ka_min, ka_max = _slice_safe_shift_bounds(
                A_arr[j, :], min_norm_exp=a_min_exp, max_norm_exp=a_max_exp
            )
            # B[:, j] shifts by +e, A[j, :] shifts by -e.
            lo = max(kb_min, -ka_max, -scale_cap)
            hi = min(kb_max, -ka_min, scale_cap)
            des = int(round(float(desired_log2[j])))
            exp[j] = max(lo, min(hi, des)) if lo <= hi else 0
        pair_exp_span = int(np.max(exp) - np.min(exp)) if k > 0 else 0
        d = np.ldexp(1.0, exp)
        inv_d = np.ldexp(1.0, -exp)
        B_scaled = _ldexp_any(B_arr, exp[None, :])
        A_scaled = _ldexp_any(A_arr, -exp[:, None])
        B_rt = _ldexp_any(B_scaled, -exp[None, :])
        A_rt = _ldexp_any(A_scaled, exp[:, None])
    else:
        d = np.ones(k, dtype=np.float64)
        inv_d = np.ones(k, dtype=np.float64)
        for j in range(k):
            kb_min, kb_max = _slice_safe_shift_bounds(
                B_arr[:, j], min_norm_exp=b_min_exp, max_norm_exp=b_max_exp
            )
            ka_min, ka_max = _slice_safe_shift_bounds(
                A_arr[j, :], min_norm_exp=a_min_exp, max_norm_exp=a_max_exp
            )
            lo_e = max(kb_min, -ka_max, -scale_cap) + 1
            hi_e = min(kb_max, -ka_min, scale_cap) - 1
            clamped = (
                max(float(lo_e), min(float(hi_e), float(desired_log2[j])))
                if lo_e <= hi_e
                else 0.0
            )
            d_val = math.pow(2.0, clamped)
            inv_val = math.pow(2.0, -clamped)
            d[j] = d_val
            inv_d[j] = inv_val
        B_scaled = _divided(B_arr, np.ones(B_arr.shape[0]), inv_d, label=f"{name}.B")
        A_scaled = _divided(
            A_arr, d, np.ones(A_arr.shape[1]), label=f"{name}.A"
        )
        B_rt = (B_scaled * inv_d[None, :]).astype(B_arr.dtype, copy=False)
        A_rt = (A_scaled * d[:, None]).astype(A_arr.dtype, copy=False)

    if not (np.all(np.isfinite(B_scaled)) and np.all(np.isfinite(A_scaled))):
        raise DerivationRefusal(
            f"equilibrate_operator_pair({name!r}) produced non-finite scaled entries"
        )
    if not (np.all(np.isfinite(B_rt)) and np.all(np.isfinite(A_rt))):
        raise DerivationRefusal(
            f"equilibrate_operator_pair({name!r}) failed finite round-trip check"
        )

    eq_b_dyn = _nonzero_dynamic_range(_safe_axis_norms(B_scaled, axis=0, norm=norm))
    eq_a_dyn = _nonzero_dynamic_range(_safe_axis_norms(A_scaled, axis=1, norm=norm))

    prod_dt = (
        np.complex128
        if np.iscomplexobj(B_arr) or np.iscomplexobj(A_arr)
        else np.float64
    )
    orig_prod = B_arr.astype(prod_dt) @ A_arr.astype(prod_dt)
    eq_prod = B_scaled.astype(orig_prod.dtype) @ A_scaled.astype(orig_prod.dtype)
    if np.all(np.isfinite(orig_prod)) and np.all(np.isfinite(eq_prod)):
        prod_norm = float(_safe_l2_norm(orig_prod))
        diff_prod = float(_safe_l2_norm(orig_prod - eq_prod))
        comp_rel_err = (
            diff_prod / prod_norm
            if prod_norm > 0.0
            else (0.0 if diff_prod == 0.0 else math.inf)
        )
    else:
        # Original B @ A may overflow intermediate sums while B_scaled @ A_scaled is
        # finite; fall back to entry round-trip error.
        b_frob = float(_safe_l2_norm(B_arr))
        a_frob = float(_safe_l2_norm(A_arr))
        b_err = float(_safe_l2_norm(B_arr - B_rt)) / b_frob if b_frob > 0.0 else 0.0
        a_err = float(_safe_l2_norm(A_arr - A_rt)) / a_frob if a_frob > 0.0 else 0.0
        comp_rel_err = max(b_err, a_err)

    ulp_b = _max_ulp_distance(B_arr, B_rt)
    ulp_a = _max_ulp_distance(A_arr, A_rt)
    max_ulp = max(ulp_b, ulp_a)

    # Two roundings in each matrix, and one in d against 1 / inv_d.
    error_bound = (
        0.0
        if radix2
        else 2.0
        * sum(float(np.finfo(matrix.dtype).eps) for matrix in (B_arr, A_arr))
        + 4.0 * 2.0**-52
    )
    if radix2 and max_ulp != 0:
        raise DerivationRefusal(
            f"equilibrate_operator_pair({name!r}, radix2=True) failed exact 0-ULP "
            f"round-trip verification (max_scaling_ulp={max_ulp})"
        )

    prov_pair: dict[str, Any] = {
        "B_shape": B_arr.shape,
        "A_shape": A_arr.shape,
        "radix2": radix2,
        "norm": norm,
        "original_B_dynamic_range": orig_b_dyn,
        "original_A_dynamic_range": orig_a_dyn,
        "equilibrated_B_dynamic_range": eq_b_dyn,
        "equilibrated_A_dynamic_range": eq_a_dyn,
        "max_composition_rel_err": comp_rel_err,
        "max_scaling_ulp": max_ulp,
        "error_bound": error_bound,
    }
    if radix2:
        known_refs, known_fact_ids = _resolve_lanky_known_refs(
            "radix2_similarity_condition_bound",
            "radix2_diagonal_norm_bound",
            "power_of_two_keeps_digits",
            "power_of_two_moves_range",
        )
        prov_pair["lanky_known_refs"] = known_refs
        if known_fact_ids:
            prov_pair["lanky_known_fact_ids"] = known_fact_ids
        if pair_exp_span is not None:
            prov_pair["exponent_span"] = pair_exp_span
            prov_pair["condition_factor_bound_log2"] = 2 * pair_exp_span
        tier = SoundnessTier.EXACT
        cert = Fact(
            id=f"derive:equilibrate_operator_pair:{name}",
            kind="derive.exact",
            statement=(
                f"every entry of both matrices of {name!r} (B @ A) equals the "
                "floating-point product of its power of two and its scaled entry "
                f"(max_dyn {max(orig_b_dyn, orig_a_dyn):.3e} -> "
                f"{max(eq_b_dyn, eq_a_dyn):.3e})"
            ),
            status=Status.DECIDED,
            decided_by="comparison of the entries",
            provenance=prov_pair,
            owner=name,
        )
    else:
        tier = SoundnessTier.BOUNDED_APPROX
        cert = Fact(
            id=f"derive:equilibrate_operator_pair:{name}",
            kind="equilibrate-approx",
            statement=(
                f"{name!r} (B @ A) and its scaled pair differ by a relative "
                f"{comp_rel_err:.3e}, compared in floating point (max_dyn "
                f"{max(orig_b_dyn, orig_a_dyn):.3e} -> "
                f"{max(eq_b_dyn, eq_a_dyn):.3e}). The bound {error_bound:.3e} on each "
                "term B[i, j] * A[j, k] counts the roundings and is not proved here"
            ),
            status=Status.TESTED,
            decided_by="comparison of the entries",
            provenance=prov_pair,
            owner=name,
        )
    return EquilibratedOperatorPair(
        B_scaled=B_scaled,
        A_scaled=A_scaled,
        scale=d,
        inv_scale=inv_d,
        radix2=radix2,
        norm=norm,
        original_B_dynamic_range=orig_b_dyn,
        original_A_dynamic_range=orig_a_dyn,
        equilibrated_B_dynamic_range=eq_b_dyn,
        equilibrated_A_dynamic_range=eq_a_dyn,
        max_pair_dynamic_range_before=max(orig_b_dyn, orig_a_dyn),
        max_pair_dynamic_range_after=max(eq_b_dyn, eq_a_dyn),
        max_composition_rel_err=comp_rel_err,
        max_scaling_ulp=max_ulp,
        tier=tier,
        certificate=cert,
        error_bound=error_bound,
    )


def _make_equilibrated_pair_kernel(eq: EquilibratedOperatorPair) -> Any:
    """Build an ISL-verified two-stage equilibrated kernel ``B_eq @ (A_eq @ x)``."""
    from loopty import Arr, Complex, Fin, Real, kernel, local, reduce_sum, table

    m, k = eq.B_scaled.shape
    _, n = eq.A_scaled.shape
    is_cpx = np.iscomplexobj(eq.B_scaled) or np.iscomplexobj(eq.A_scaled)
    elem_sort = Complex if is_cpx else Real
    tbl_dtype = np.complex128 if is_cpx else np.float64

    A_EQ = table(np.asarray(eq.A_scaled, dtype=tbl_dtype), dtype=tbl_dtype)
    B_EQ = table(np.asarray(eq.B_scaled, dtype=tbl_dtype), dtype=tbl_dtype)

    def equilibrated_operator_pair(x, y):
        tmp = local(Fin[k], elem_sort)
        for j in Fin.loop(k):
            tmp[j] = reduce_sum(A_EQ[j, c] * x[c] for c in Fin.loop(n))
        for i in Fin.loop(m):
            y[i] = reduce_sum(B_EQ[i, j] * tmp[j] for j in Fin.loop(k))

    equilibrated_operator_pair.__annotations__ = {
        "x": Arr[Fin[n], elem_sort],
        "y": Arr[Fin[m], elem_sort],
    }
    return kernel(equilibrated_operator_pair)


def _make_equilibrated_single_kernel(eq: EquilibratedOperator) -> Any:
    """Build an ISL-verified equilibrated matvec kernel for a single operator ``A``."""
    from loopty import Arr, Complex, Fin, Real, kernel, local, reduce_sum, table

    m, n = eq.scaled.shape
    is_cpx = np.iscomplexobj(eq.scaled)
    elem_sort = Complex if is_cpx else Real
    tbl_dtype = np.complex128 if is_cpx else np.float64

    A_EQ = table(np.asarray(eq.scaled, dtype=tbl_dtype), dtype=tbl_dtype)
    if eq.axis == "col":
        S_COL = table(np.asarray(eq.scale, dtype=np.float64), dtype=np.float64)

        def equilibrated_col_matvec(x, y):
            xs = local(Fin[n], elem_sort)
            for j in Fin.loop(n):
                xs[j] = S_COL[j] * x[j]
            for i in Fin.loop(m):
                y[i] = reduce_sum(A_EQ[i, j] * xs[j] for j in Fin.loop(n))

        equilibrated_col_matvec.__annotations__ = {
            "x": Arr[Fin[n], elem_sort],
            "y": Arr[Fin[m], elem_sort],
        }
        return kernel(equilibrated_col_matvec)

    if eq.axis == "row":
        S_ROW = table(np.asarray(eq.scale, dtype=np.float64), dtype=np.float64)

        def equilibrated_row_matvec(x, y):
            for i in Fin.loop(m):
                y[i] = S_ROW[i] * reduce_sum(A_EQ[i, j] * x[j] for j in Fin.loop(n))

        equilibrated_row_matvec.__annotations__ = {
            "x": Arr[Fin[n], elem_sort],
            "y": Arr[Fin[m], elem_sort],
        }
        return kernel(equilibrated_row_matvec)

    assert eq.row_scale is not None and eq.col_scale is not None
    row_tbl = table(np.asarray(eq.row_scale, dtype=np.float64), dtype=np.float64)
    col_tbl = table(np.asarray(eq.col_scale, dtype=np.float64), dtype=np.float64)

    def equilibrated_both_matvec(x, y):
        xs = local(Fin[n], elem_sort)
        for j in Fin.loop(n):
            xs[j] = col_tbl[j] * x[j]
        for i in Fin.loop(m):
            y[i] = row_tbl[i] * reduce_sum(A_EQ[i, j] * xs[j] for j in Fin.loop(n))

    equilibrated_both_matvec.__annotations__ = {
        "x": Arr[Fin[n], elem_sort],
        "y": Arr[Fin[m], elem_sort],
    }
    return kernel(equilibrated_both_matvec)


def equilibrate(
    kernel_or_term: Any = None,
    *,
    target: Any = None,
    matrix: Any = None,
    pair: tuple[Any, Any] | None = None,
    B: Any = None,
    A: Any = None,
    axis: Literal["col", "row", "both"] = "col",
    radix2: bool = True,
    norm: Literal["l2", "linf", "l1"] = "l2",
    name: str | None = None,
) -> DerivedResult:
    """Derive a diagonally equilibrated Loopty kernel.

    Supports three modes:
    1. **In-place table equilibration** (when ``kernel_or_term`` is given):
       rewrites the reads of a 2D floating constant :class:`~loopty.ir.table.Table`
       ``W`` in-place using ``W_eq`` and exact diagonal scale table(s),
       preserving all surrounding expressions and the kernel's exact signature.
    2. **Standalone two-stage operator pair synthesis**
       (``kernel_or_term=None`` with ``pair=(B, A)`` or ``B=..., A=...``):
       equilibrates ``B @ A = (B @ diag(d)) @ (diag(1/d) @ A)`` via
       :func:`equilibrate_operator_pair` and emits a two-stage kernel.
    3. **Standalone single operator synthesis**
       (``kernel_or_term=None`` with ``matrix=A``):
       equilibrates ``A`` via :func:`equilibrate_operator` and emits a
       equilibrated matvec kernel.

    Refuses if both ``kernel_or_term`` and an external ``matrix`` / ``pair``
    are supplied, since replacing an existing kernel with an unrelated matrix
    kernel would silently discard the input kernel's computation.
    """
    from loopty.derive._core import DerivationRefusal, SoundnessTier

    if pair is not None:
        B_mat, A_mat = pair
    elif B is not None and A is not None:
        B_mat, A_mat = B, A
    else:
        B_mat, A_mat = None, None

    if kernel_or_term is not None and (
        matrix is not None or (B_mat is not None and A_mat is not None)
    ):
        raise DerivationRefusal(
            "equilibrate() refuses to replace an existing kernel with an external "
            "`matrix` or `pair` (that would discard the kernel's body). Either "
            "embed the operator as a loopty.table inside the kernel and omit "
            "`matrix`/`pair`, or call standalone equilibrate(matrix=...) / "
            "equilibrate(pair=(B, A)) with kernel_or_term=None."
        )

    if B_mat is not None and A_mat is not None:
        label = name or _resolve_target_name(target) or "operator_pair"
        eq_pair = equilibrate_operator_pair(
            B_mat, A_mat, radix2=radix2, norm=norm, name=label
        )
        knl = _make_equilibrated_pair_kernel(eq_pair)
        is_exact = eq_pair.tier is SoundnessTier.EXACT
        higham = {
            "mode": "pair",
            "radix2": radix2,
            "norm": norm,
            "error_mode": "rel",
            "original_B_dynamic_range": eq_pair.original_B_dynamic_range,
            "original_A_dynamic_range": eq_pair.original_A_dynamic_range,
            "equilibrated_B_dynamic_range": eq_pair.equilibrated_B_dynamic_range,
            "equilibrated_A_dynamic_range": eq_pair.equilibrated_A_dynamic_range,
            "max_pair_dynamic_range_before": eq_pair.max_pair_dynamic_range_before,
            "max_pair_dynamic_range_after": eq_pair.max_pair_dynamic_range_after,
            "max_composition_rel_err": eq_pair.max_composition_rel_err,
            "max_scaling_ulp": eq_pair.max_scaling_ulp,
            "equilibrated": eq_pair,
        }
        return _verify_and_wrap(
            knl.term,
            None,
            name="equilibrate",
            tier="exact" if is_exact else "bounded_approx",
            max_error_bound=eq_pair.error_bound,
            higham_report=higham,
            statement=(
                f"{knl.term.name} multiplies by the scaled entries and their scales"
            ),
            claims=(eq_pair.certificate,),
            not_compared=_ENTRIES_ONLY,
            provenance=dict(eq_pair.certificate.provenance),
            notes=eq_pair.summary(),
            same_loops=False,
            lanky_known_refs=eq_pair.certificate.provenance.get(
                "lanky_known_refs", ()
            ),
        )

    if matrix is not None:
        label = name or _resolve_target_name(target) or "operator"
        eq_single = equilibrate_operator(
            matrix, axis=axis, radix2=radix2, norm=norm, name=label
        )
        knl = _make_equilibrated_single_kernel(eq_single)
        is_exact = eq_single.tier is SoundnessTier.EXACT
        higham = {
            "mode": "single",
            "axis": axis,
            "radix2": radix2,
            "norm": norm,
            "error_mode": "rel",
            "original_dynamic_range": eq_single.original_dynamic_range,
            "equilibrated_dynamic_range": eq_single.equilibrated_dynamic_range,
            "max_reconstruction_rel_err": eq_single.max_reconstruction_rel_err,
            "max_reconstruction_ulp": eq_single.max_reconstruction_ulp,
            "equilibrated": eq_single,
        }
        return _verify_and_wrap(
            knl.term,
            None,
            name="equilibrate",
            tier="exact" if is_exact else "bounded_approx",
            max_error_bound=eq_single.error_bound,
            higham_report=higham,
            statement=(
                f"{knl.term.name} multiplies by the scaled entries and their scales"
            ),
            claims=(eq_single.certificate,),
            not_compared=_ENTRIES_ONLY,
            provenance=dict(eq_single.certificate.provenance),
            notes=eq_single.summary(),
            same_loops=False,
            lanky_known_refs=eq_single.certificate.provenance.get(
                "lanky_known_refs", ()
            ),
        )

    # In-place table equilibration on kernel_or_term
    if kernel_or_term is None:
        raise DerivationError(
            "equilibrate() requires a kernel with a 2D constant Table, "
            "`matrix=A`, or `pair=(B, A)`"
        )
    from loopty.ir.expr import (
        PRODUCT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.table import Table, table

    term, origin = _resolve_term(kernel_or_term)
    target_name = _resolve_target_name(target)

    candidates: list[tuple[str, Any]] = [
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
                f"equilibrate() found no 2D floating constant table named "
                f"{target_name!r} in {term.name!r} (available: "
                f"{[n_ for n_, _ in candidates]})"
            )
        tbl_name, tbl_obj = matched[0]
    elif len(candidates) == 1:
        tbl_name, tbl_obj = candidates[0]
    elif len(candidates) == 0:
        raise DerivationRefusal(
            f"equilibrate() found no 2D floating constant table in {term.name!r}; "
            "embed the operator as a loopty.table or call standalone "
            "equilibrate(matrix=...) / equilibrate(pair=(B, A))"
        )
    else:
        raise DerivationRefusal(
            f"equilibrate() found multiple 2D constant tables in {term.name!r}: "
            f"{[n_ for n_, _ in candidates]}; pass `target=<table_name>`"
        )

    eq_tbl = equilibrate_operator(
        tbl_obj.values,
        axis=axis,
        radix2=radix2,
        norm=norm,
        name=name or tbl_name,
    )
    used_names = _all_term_names(term)
    eq_tbl_name = _fresh_name(used_names, f"{tbl_name}_eq")
    used_names.add(eq_tbl_name)

    real_dtype = tbl_obj.dtype.type(0).real.dtype
    extra_tables: list[tuple[str, Table]] = [
        (eq_tbl_name, table(eq_tbl.scaled, dtype=tbl_obj.dtype))
    ]
    row_s_name: str | None = None
    col_s_name: str | None = None
    if eq_tbl.row_scale is not None:
        row_s_name = _fresh_name(used_names, f"{tbl_name}_row_scale")
        used_names.add(row_s_name)
        extra_tables.append(
            (row_s_name, table(eq_tbl.row_scale, dtype=real_dtype))
        )
    if eq_tbl.col_scale is not None:
        col_s_name = _fresh_name(used_names, f"{tbl_name}_col_scale")
        used_names.add(col_s_name)
        extra_tables.append(
            (col_s_name, table(eq_tbl.col_scale, dtype=real_dtype))
        )

    def _is_target_table_read(node: Any) -> bool:
        return (
            isinstance(node, SUBSCRIPT_TYPES)
            and isinstance(node.aggregate, VAR_TYPES)
            and node.aggregate.name == tbl_name
            and isinstance(node.index, tuple)
            and len(node.index) == 2
        )

    rewrote_reads = 0

    def _rewrite_expr(node: Any) -> Any:
        nonlocal rewrote_reads
        if _is_target_table_read(node):
            rewrote_reads += 1
            idx0, idx1 = node.index
            res_expr: Any = _make_sub(eq_tbl_name, (idx0, idx1))
            if col_s_name is not None:
                res_expr = _make_mul(res_expr, _make_sub(col_s_name, idx1))
            if row_s_name is not None:
                res_expr = _make_mul(_make_sub(row_s_name, idx0), res_expr)
            return res_expr
        if isinstance(node, PRODUCT_TYPES):
            tbl_pos = next(
                (i for i, ch in enumerate(node.children) if _is_target_table_read(ch)),
                None,
            )
            if tbl_pos is not None and len(node.children) == 2:
                rewrote_reads += 1
                other = _rewrite_expr(node.children[1 - tbl_pos])
                tbl_child = node.children[tbl_pos]
                assert isinstance(tbl_child, SUBSCRIPT_TYPES)
                assert isinstance(tbl_child.index, tuple) and len(tbl_child.index) == 2
                idx0, idx1 = tbl_child.index
                eq_read = _make_sub(eq_tbl_name, (idx0, idx1))
                scaled_other = (
                    _make_mul(_make_sub(col_s_name, idx1), other)
                    if col_s_name is not None
                    else other
                )
                prod = _make_mul(eq_read, scaled_other)
                if row_s_name is not None:
                    prod = _make_mul(_make_sub(row_s_name, idx0), prod)
                return prod
        return _rebuild_children(node, _rewrite_expr)

    new_stmts = [
        dataclasses.replace(
            st,
            expr=_rewrite_expr(st.expr),
            lets=tuple(_rewrite_expr(let) for let in st.lets),
        )
        for st in term.stmts
    ]
    if rewrote_reads == 0:
        raise DerivationRefusal(
            f"equilibrate({tbl_name!r}) found no 2D subscript reads of table "
            f"{tbl_name!r} in {term.name!r}"
        )
    new_tables = [
        *(pair_t for pair_t in term.tables if pair_t[0] != tbl_name),
        *extra_tables,
    ]
    new_term = _rebuild_term(
        term,
        name=f"{term.name}_equilibrated",
        stmts=new_stmts,
        tables=new_tables,
    )
    _refuse_reads_left(new_term, tbl_name, "equilibrate")
    is_exact = eq_tbl.tier is SoundnessTier.EXACT
    higham = {
        "mode": "table_rewrite",
        "table": tbl_name,
        "equilibrated_table": eq_tbl_name,
        "axis": axis,
        "radix2": radix2,
        "norm": norm,
        "error_mode": "rel",
        "original_dynamic_range": eq_tbl.original_dynamic_range,
        "equilibrated_dynamic_range": eq_tbl.equilibrated_dynamic_range,
        "max_reconstruction_rel_err": eq_tbl.max_reconstruction_rel_err,
        "max_reconstruction_ulp": eq_tbl.max_reconstruction_ulp,
        "equilibrated": eq_tbl,
    }
    return _verify_and_wrap(
        new_term,
        origin,
        name=f"equilibrate({tbl_name})",
        tier="exact" if is_exact else "bounded_approx",
        max_error_bound=eq_tbl.error_bound,
        higham_report=higham,
        statement=(
            f"{new_term.name} reads the scaled table and its scales, and computes "
            f"what {term.name} does"
        ),
        claims=(eq_tbl.certificate,),
        provenance=dict(eq_tbl.certificate.provenance),
        notes=eq_tbl.summary(),
        same_loops=False,
        lanky_known_refs=eq_tbl.certificate.provenance.get("lanky_known_refs", ()),
    )
