"""Microbenchmarking, roofline analysis, and interleaved schedule comparison.

Provides:
- :func:`bench` / :class:`BenchResult` / :class:`RooflineEstimate`
- :func:`compare_schedules` / :class:`CompareReport` / :class:`CompareEntry`
"""

from __future__ import annotations

import inspect as pyinspect
import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "BenchResult",
    "CompareEntry",
    "CompareReport",
    "RooflineEstimate",
    "bench",
    "compare_schedules",
]


# {{{ Roofline estimation (FLOPs & compulsory memory traffic from Term AST)


@dataclass(frozen=True)
class RooflineEstimate:
    """Analytical FLOP count, compulsory memory bytes, and achieved roofline rates."""

    flops: int
    bytes_moved: int
    arithmetic_intensity: float
    achieved_gflops: float
    achieved_gb_s: float
    time_basis: str = "host_median"

    def __str__(self) -> str:
        return (
            f"Roofline ({self.time_basis}): "
            f"{self.flops:,} FLOPs, {self.bytes_moved:,} B, "
            f"AI={self.arithmetic_intensity:.3f} FLOP/B -> "
            f"{self.achieved_gflops:.2f} GFLOP/s, {self.achieved_gb_s:.2f} GB/s"
        )


def _extract_ragged_row_counts(
    term: Any,
    supplied: Mapping[str, Any],
    queue: Any = None,
) -> dict[str, np.ndarray]:
    """Map counts-family name -> host 1D int64 array of row lengths."""
    from loopty.arr import Arr
    from loopty.compiled import Rows, on_a_device
    from loopty.contract import counts_family
    from loopty.term import ArrType

    counts_map: dict[str, np.ndarray] = {}

    def _to_host_1d(arr: Any) -> np.ndarray:
        if on_a_device(arr):
            return np.asarray(arr.get(queue=queue), dtype=np.int64).reshape(-1)
        return np.asarray(arr, dtype=np.int64).reshape(-1)

    for name, typ in term.params:
        if not isinstance(typ, ArrType) or name not in supplied:
            continue
        val = supplied[name]
        if any(typ.ragged):
            fam = counts_family(typ)
            if fam is not None and fam not in counts_map:
                if isinstance(val, Rows):
                    offs = _to_host_1d(val.offsets)
                    counts_map[fam] = np.diff(offs)
                elif isinstance(val, Arr) and val.is_ragged:
                    counts_map[fam] = np.diff(np.asarray(val.offsets, dtype=np.int64))
    # Also check direct counts parameters
    for name, val in supplied.items():
        if name not in counts_map and (
            isinstance(val, np.ndarray) or on_a_device(val) or isinstance(val, Arr)
        ):
            arr_obj = val.numpy() if isinstance(val, Arr) else val
            if hasattr(arr_obj, "ndim") and arr_obj.ndim == 1:
                dt = np.dtype(arr_obj.dtype)
                if dt.kind in "iu":
                    counts_map[name] = _to_host_1d(arr_obj)
    return counts_map


def _build_ragged_param_map(
    term: Any,
    counts_map: Mapping[str, np.ndarray],
) -> dict[str, tuple[str, np.ndarray]]:
    """Map isl ragged bound parameter name -> ``(owner_iname, row_counts)``."""
    import pymbolic.primitives as prim

    from loopty.term import count_param_names

    result: dict[str, tuple[str, np.ndarray]] = {}
    for param_name, expr in getattr(term, "reflected", ()):
        if isinstance(expr, prim.Subscript):
            agg = getattr(expr.aggregate, "name", None)
            idx = expr.index
            iname = getattr(idx, "name", None)
            if agg in counts_map and isinstance(iname, str):
                result[param_name] = (iname, counts_map[agg])
    # Fallback patterns from count_param_names
    for fam, row_counts in counts_map.items():
        for stmt in term.stmts:
            for iname in stmt.inames:
                for cand in count_param_names(fam, iname):
                    result.setdefault(cand, (iname, row_counts))
    return result


def _isl_set_cardinality_concrete(s: Any) -> int:
    """Exact integer point count of a parameter-free bounded ``isl.Set``."""
    import islpy as isl

    if s.is_empty():
        return 0
    ndims = s.dim(isl.dim_type.set)
    if ndims == 0:
        return 1
    ctx = s.get_ctx()
    lows: list[int] = []
    highs: list[int] = []
    box = isl.Set.universe(s.get_space())
    for d in range(ndims):
        lo_val = s.dim_min_val(d)
        hi_val = s.dim_max_val(d)
        if not (lo_val.is_int() and hi_val.is_int()):
            return 0
        lo = int(lo_val.to_python())
        hi = int(hi_val.to_python())
        if hi < lo:
            return 0
        lows.append(lo)
        highs.append(hi)
        box = box.lower_bound_val(isl.dim_type.set, d, isl.Val.int_from_si(ctx, lo))
        box = box.upper_bound_val(isl.dim_type.set, d, isl.Val.int_from_si(ctx, hi))
    if s.is_equal(box):
        return math.prod(hi - lo + 1 for lo, hi in zip(lows, highs, strict=True))
    # Non-box bounded set (e.g. triangular): exact isl count_val
    try:
        cv = s.count_val()
        if cv.is_int():
            return int(cv.to_python())
    except Exception:  # noqa: BLE001
        pass
    # Conservative fallback: bounding box volume
    return math.prod(hi - lo + 1 for lo, hi in zip(lows, highs, strict=True))


def _domain_cardinality(
    domain: Any,
    sizes: Mapping[str, int],
    ragged_params: Mapping[str, tuple[str, np.ndarray]],
) -> int:
    """Count integer iteration points of ``domain`` at concrete sizes & row lengths."""
    import islpy as isl

    s = domain
    ctx = s.get_ctx()
    # Fix all known scalar/size parameters first
    param_names = list(s.get_var_names(isl.dim_type.param))
    unresolved_ragged: list[tuple[int, str, str, np.ndarray]] = []
    for p_idx, pname in enumerate(param_names):
        if pname in sizes:
            s = s.fix_val(
                isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, int(sizes[pname]))
            )
        elif pname in ragged_params:
            owner_iname, row_counts = ragged_params[pname]
            unresolved_ragged.append((p_idx, pname, owner_iname, row_counts))

    if not unresolved_ragged:
        # Project away remaining params if any (shouldn't happen for concrete calls)
        if s.dim(isl.dim_type.param) > 0:
            s = s.project_out(isl.dim_type.param, 0, s.dim(isl.dim_type.param))
        return _isl_set_cardinality_concrete(s)

    # Handle ragged bound parameter(s)
    p_idx, _pname, owner_iname, row_counts = unresolved_ragged[0]
    set_names = list(s.get_var_names(isl.dim_type.set))
    if owner_iname in set_names:
        r_dim = set_names.index(owner_iname)
        nrows = len(row_counts)
        if nrows == 0:
            return 0
        # Fast path: check if owner_iname is independent of other dims once fixed
        # Test whether fixing r=0 vs r=nrows-1 gives identical slice at a probe length
        probe_len = int(row_counts[0])
        s_at_0 = s.fix_val(
            isl.dim_type.set, r_dim, isl.Val.int_from_si(ctx, 0)
        ).fix_val(isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, probe_len))
        s_at_last = s.fix_val(
            isl.dim_type.set, r_dim, isl.Val.int_from_si(ctx, nrows - 1)
        ).fix_val(isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, probe_len))

        n_params_0 = s_at_0.dim(isl.dim_type.param)
        n_params_last = s_at_last.dim(isl.dim_type.param)
        if (
            len(unresolved_ragged) == 1
            and _isl_set_cardinality_concrete(
                s_at_0.project_out(isl.dim_type.param, 0, n_params_0)
            )
            == _isl_set_cardinality_concrete(
                s_at_last.project_out(isl.dim_type.param, 0, n_params_last)
            )
        ):
            total = 0
            for length, freq in Counter(int(x) for x in row_counts).items():
                sliced = s.fix_val(
                    isl.dim_type.set, r_dim, isl.Val.int_from_si(ctx, 0)
                ).fix_val(isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, length))
                if sliced.dim(isl.dim_type.param) > 0:
                    sliced = sliced.project_out(
                        isl.dim_type.param, 0, sliced.dim(isl.dim_type.param)
                    )
                total += freq * _isl_set_cardinality_concrete(sliced)
            return total

        # General row-by-row fallback
        total = 0
        for r_val, length in enumerate(row_counts):
            sliced = s.fix_val(
                isl.dim_type.set, r_dim, isl.Val.int_from_si(ctx, r_val)
            ).fix_val(isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, int(length)))
            if len(unresolved_ragged) > 1:
                total += _domain_cardinality(sliced, sizes, ragged_params)
            else:
                if sliced.dim(isl.dim_type.param) > 0:
                    sliced = sliced.project_out(
                        isl.dim_type.param, 0, sliced.dim(isl.dim_type.param)
                    )
                total += _isl_set_cardinality_concrete(sliced)
        return total

    # Ragged param without owner iname in set dims: average/sum over unique counts
    total = 0
    for length, freq in Counter(int(x) for x in row_counts).items():
        sliced = s.fix_val(isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, length))
        if sliced.dim(isl.dim_type.param) > 0:
            sliced = sliced.project_out(
                isl.dim_type.param, 0, sliced.dim(isl.dim_type.param)
            )
        total += freq * _isl_set_cardinality_concrete(sliced)
    return total


def _is_complex_dtype(dt: Any) -> bool:
    if dt is None:
        return False
    try:
        return np.dtype(dt).kind == "c"
    except Exception:  # noqa: BLE001
        return getattr(dt, "name", "") in ("Complex", "complex64", "complex128")


def _is_float_or_complex_dtype(dt: Any) -> bool:
    if dt is None:
        return False
    try:
        return np.dtype(dt).kind in "fc"
    except Exception:  # noqa: BLE001
        return getattr(dt, "name", "") in (
            "Real",
            "Complex",
            "float32",
            "float64",
            "complex64",
            "complex128",
        )


def _expr_flops(
    expr: Any,
    outer_count: int,
    sizes: Mapping[str, int],
    ragged_params: Mapping[str, tuple[str, np.ndarray]],
    dtypes: Mapping[str, np.dtype],
) -> tuple[int, bool, bool]:
    """Return ``(total_flops, is_complex, is_inexact)`` for ``expr``.

    Counts standard floating-point operations:
    - Real ``+``/``-`` = 1, ``*`` = 1, ``/`` = 1
    - Complex ``+``/``-`` = 2 (complex+complex), ``*`` = 6 (complex*complex),
      2 (complex*real), ``/`` = 11
    """
    import pymbolic.primitives as prim
    from lanky.terms import Add, Product

    from loopty.term import Access, ExplicitProduct, Reduction
    from loopty.trace import Masked

    if expr is None or isinstance(expr, (int, np.integer, bool)):
        return 0, False, False
    if isinstance(expr, (float, np.floating)):
        return 0, False, True
    if isinstance(expr, (complex, np.complexfloating)):
        return 0, True, True

    if isinstance(expr, Access):
        dt = dtypes.get(expr.array)
        return 0, _is_complex_dtype(dt), _is_float_or_complex_dtype(dt)

    if isinstance(expr, prim.Subscript):
        agg = getattr(expr.aggregate, "name", None)
        dt = dtypes.get(agg) if agg is not None else None
        return 0, _is_complex_dtype(dt), _is_float_or_complex_dtype(dt)

    if isinstance(expr, prim.Variable):
        dt = dtypes.get(expr.name)
        return 0, _is_complex_dtype(dt), _is_float_or_complex_dtype(dt)

    if isinstance(expr, Reduction):
        red_count = _domain_cardinality(expr.domain, sizes, ragged_params)
        body_flops, body_cplx, body_inexact = _expr_flops(
            expr.body, red_count, sizes, ragged_params, dtypes
        )
        # Accumulation step per reduction element
        if body_inexact:
            acc_cost = 2 if body_cplx else 1
            acc_flops = red_count * acc_cost
        else:
            acc_flops = 0
        return body_flops + acc_flops, body_cplx, body_inexact

    if isinstance(expr, (prim.Sum, Add)):
        child_results = [
            _expr_flops(c, outer_count, sizes, ragged_params, dtypes)
            for c in expr.children
        ]
        total = sum(r[0] for r in child_results)
        any_inexact = any(r[2] for r in child_results)
        if not any_inexact or len(child_results) <= 1:
            return total, any(r[1] for r in child_results), any_inexact
        cur_cplx = child_results[0][1]
        op_flops = 0
        for _, c_cplx, _ in child_results[1:]:
            if cur_cplx and c_cplx:
                op_flops += 2
            else:
                op_flops += 1
            cur_cplx = cur_cplx or c_cplx
        return total + outer_count * op_flops, cur_cplx, True

    if isinstance(expr, (prim.Product, Product)):
        children = list(expr.children)
        # Ignore unary negation (-1 * x) represented as plain Product((-1, x))
        if (
            not isinstance(expr, ExplicitProduct)
            and len(children) >= 2
            and isinstance(children[0], (int, np.integer))
            and not isinstance(children[0], bool)
            and int(children[0]) in (-1, 1)
        ):
            children = children[1:]
        child_results = [
            _expr_flops(c, outer_count, sizes, ragged_params, dtypes)
            for c in children
        ]
        total = sum(r[0] for r in child_results)
        any_inexact = any(r[2] for r in child_results)
        if not any_inexact or len(child_results) <= 1:
            return total, any(r[1] for r in child_results), any_inexact
        cur_cplx = child_results[0][1]
        op_flops = 0
        for _, c_cplx, _ in child_results[1:]:
            if cur_cplx and c_cplx:
                op_flops += 6
            elif cur_cplx or c_cplx:
                op_flops += 2
            else:
                op_flops += 1
            cur_cplx = cur_cplx or c_cplx
        return total + outer_count * op_flops, cur_cplx, True

    if isinstance(expr, prim.Quotient):
        nf, nc, _ni = _expr_flops(
            expr.numerator, outer_count, sizes, ragged_params, dtypes
        )
        df, dc, _di = _expr_flops(
            expr.denominator, outer_count, sizes, ragged_params, dtypes
        )
        is_cplx = nc or dc
        op_cost = 11 if is_cplx else 1
        return nf + df + outer_count * op_cost, is_cplx, True

    if isinstance(expr, prim.Power):
        bf, bc, bi = _expr_flops(expr.base, outer_count, sizes, ragged_params, dtypes)
        ef, ec, ei = _expr_flops(
            expr.exponent, outer_count, sizes, ragged_params, dtypes
        )
        is_cplx = bc or ec
        is_inexact = bi or ei
        if isinstance(expr.exponent, (int, np.integer)) and int(expr.exponent) >= 2:
            exp_i = int(expr.exponent)
            mults = exp_i - 1 if exp_i <= 4 else int(math.ceil(math.log2(exp_i)))
            op_cost = (6 if is_cplx else 1) * mults if is_inexact else 0
        else:
            op_cost = 1 if is_inexact else 0
        return bf + ef + outer_count * op_cost, is_cplx, is_inexact

    if isinstance(expr, Masked):
        return _expr_flops(expr.then, outer_count, sizes, ragged_params, dtypes)

    if isinstance(expr, prim.If):
        tf, tc, ti = _expr_flops(expr.then, outer_count, sizes, ragged_params, dtypes)
        ef, ec, ei = _expr_flops(expr.else_, outer_count, sizes, ragged_params, dtypes)
        return max(tf, ef), tc or ec, ti or ei

    if isinstance(expr, prim.Call):
        fn_name = getattr(expr.function, "name", str(expr.function))
        arg_results = [
            _expr_flops(p, outer_count, sizes, ragged_params, dtypes)
            for p in expr.parameters
        ]
        total = sum(r[0] for r in arg_results)
        any_cplx = any(r[1] for r in arg_results)
        any_inexact = any(r[2] for r in arg_results)
        base_fn = fn_name.rsplit(".", 1)[-1].lower()
        if base_fn in ("real", "imag"):
            return total, False, any_inexact
        if base_fn == "conj":
            return total, any_cplx, any_inexact
        if base_fn == "abs":
            # |z| = sqrt(re^2 + im^2) -> 4 FLOPs for complex, 0/1 for real
            cost = 4 if any_cplx else 0
            return total + outer_count * cost, False, any_inexact
        # Standard math intrinsic (sqrt, exp, sin, cos, log, etc.)
        cost = 1 if any_inexact else 0
        return total + outer_count * cost, any_cplx, any_inexact

    # Generic fallback for any wrapper/compound node with children
    children_attr = getattr(expr, "children", None)
    if isinstance(children_attr, tuple):
        res = [
            _expr_flops(c, outer_count, sizes, ragged_params, dtypes)
            for c in children_attr
        ]
        return (
            sum(r[0] for r in res),
            any(r[1] for r in res),
            any(r[2] for r in res),
        )
    return 0, False, False


def _collect_read_arrays(expr: Any, out: set[str]) -> None:
    """Collect all array names read in ``expr`` (subscripts and reductions)."""
    import pymbolic.primitives as prim

    from loopty.term import Access, Reduction

    if expr is None or isinstance(expr, (int, float, complex, bool, str, np.generic)):
        return
    if isinstance(expr, Access):
        out.add(expr.array)
        for idx in expr.indices:
            _collect_read_arrays(idx, out)
        return
    if isinstance(expr, prim.Subscript):
        agg = getattr(expr.aggregate, "name", None)
        if isinstance(agg, str):
            out.add(agg)
        _collect_read_arrays(expr.index, out)
        return
    if isinstance(expr, Reduction):
        _collect_read_arrays(expr.body, out)
        if expr.clause is not None:
            _collect_read_arrays(expr.clause, out)
        return
    if isinstance(expr, prim.If):
        _collect_read_arrays(expr.condition, out)
        _collect_read_arrays(expr.then, out)
        _collect_read_arrays(expr.else_, out)
        return
    if isinstance(expr, prim.Call):
        for p in expr.parameters:
            _collect_read_arrays(p, out)
        return
    if isinstance(expr, prim.Quotient):
        _collect_read_arrays(expr.numerator, out)
        _collect_read_arrays(expr.denominator, out)
        return
    if isinstance(expr, prim.Power):
        _collect_read_arrays(expr.base, out)
        _collect_read_arrays(expr.exponent, out)
        return
    if isinstance(
        expr,
        (
            prim.Comparison,
            prim.FloorDiv,
            prim.Remainder,
            prim.LeftShift,
            prim.RightShift,
        ),
    ):
        _collect_read_arrays(expr.left, out)
        _collect_read_arrays(expr.right, out)
        return
    if isinstance(expr, (prim.LogicalNot, prim.BitwiseNot)):
        _collect_read_arrays(expr.child, out)
        return
    if isinstance(expr, tuple):
        for c in expr:
            _collect_read_arrays(c, out)
        return
    children = getattr(expr, "children", None)
    if isinstance(children, tuple):
        for c in children:
            _collect_read_arrays(c, out)


def _array_nbytes(value: Any, *, include_offsets: bool = True) -> int:
    """Byte size of a host or device array or :class:`Rows`."""
    from loopty.arr import Arr
    from loopty.compiled import Rows

    if isinstance(value, Rows):
        total = int(value.values.size) * np.dtype(value.values.dtype).itemsize
        if include_offsets:
            total += int(value.offsets.size) * np.dtype(value.offsets.dtype).itemsize
        return total
    if isinstance(value, Arr):
        total = int(value.numpy().size) * np.dtype(value.numpy().dtype).itemsize
        if include_offsets and value.is_ragged:
            total += int(value.offsets.size) * np.dtype(value.offsets.dtype).itemsize
        return total
    if hasattr(value, "size") and hasattr(value, "dtype"):
        return int(value.size) * np.dtype(value.dtype).itemsize
    return 0


def _estimate_roofline(
    term: Any,
    supplied: Mapping[str, Any],
    sizes: Mapping[str, int],
    *,
    time_ms: float,
    time_basis: str,
    queue: Any = None,
) -> RooflineEstimate:
    """Compute exact FLOP count and compulsory memory traffic for ``term``."""
    from loopty.arr import Arr
    from loopty.compiled import Rows
    from loopty.term import ArrType

    # Concrete dtypes map for arrays & scalars
    dtypes: dict[str, np.dtype] = {}
    for name, val in supplied.items():
        if isinstance(val, Rows):
            dtypes[name] = np.dtype(val.values.dtype)
        elif isinstance(val, Arr):
            dtypes[name] = np.dtype(val.numpy().dtype)
        elif hasattr(val, "dtype"):
            dtypes[name] = np.dtype(val.dtype)
        elif isinstance(val, complex):
            dtypes[name] = np.dtype(np.complex128)
        elif isinstance(val, float):
            dtypes[name] = np.dtype(np.float64)
        elif isinstance(val, (int, bool)):
            dtypes[name] = np.dtype(np.int64)
    # Include internal temporary dtypes
    for tname, ttype in getattr(term, "temporaries", ()):
        if isinstance(ttype, ArrType) and tname not in dtypes:
            dt = ttype.dtype
            if getattr(dt, "name", "") == "Complex":
                dtypes[tname] = np.dtype(np.complex128)
            elif getattr(dt, "name", "") == "Real":
                dtypes[tname] = np.dtype(np.float64)
            else:
                try:
                    dtypes[tname] = np.dtype(dt)
                except Exception:  # noqa: BLE001
                    pass

    counts_map = _extract_ragged_row_counts(term, supplied, queue=queue)
    ragged_params = _build_ragged_param_map(term, counts_map)

    total_flops = 0
    read_arrays: set[str] = set()
    written_arrays: set[str] = set()

    for stmt in term.stmts:
        outer_count = _domain_cardinality(stmt.domain, sizes, ragged_params)
        stmt_flops, _cplx, _inex = _expr_flops(
            stmt.expr, outer_count, sizes, ragged_params, dtypes
        )
        total_flops += stmt_flops
        written_arrays.add(stmt.assignee.array)
        for idx in stmt.assignee.indices:
            _collect_read_arrays(idx, read_arrays)
        _collect_read_arrays(stmt.expr, read_arrays)
        if stmt.guard is not None:
            _collect_read_arrays(stmt.guard, read_arrays)

    # Compulsory memory bytes for external parameter arrays
    param_names = {name for name, typ in term.params if isinstance(typ, ArrType)}
    # Include counts arrays referenced by ragged parameters
    for name in list(read_arrays | written_arrays):
        typ = dict(term.params).get(name)
        if isinstance(typ, ArrType) and any(typ.ragged):
            from loopty.contract import counts_family

            fam = counts_family(typ)
            if fam is not None and fam in param_names:
                read_arrays.add(fam)

    bytes_moved = 0
    for name in param_names:
        if name not in supplied:
            continue
        val = supplied[name]
        is_read = name in read_arrays
        is_written = name in written_arrays
        if is_read and is_written:
            # Read-modify-write: read values + offsets, write values
            bytes_moved += _array_nbytes(val, include_offsets=True)
            bytes_moved += _array_nbytes(val, include_offsets=False)
        elif is_read:
            bytes_moved += _array_nbytes(val, include_offsets=True)
        elif is_written:
            # Writing a ragged array still reads its offsets
            bytes_moved += _array_nbytes(val, include_offsets=True)

    ai = (total_flops / bytes_moved) if bytes_moved > 0 else 0.0
    time_s = time_ms * 1e-3
    if time_s > 0.0:
        gflops = total_flops / (time_s * 1e9)
        gb_s = bytes_moved / (time_s * 1e9)
    else:
        gflops = 0.0
        gb_s = 0.0

    return RooflineEstimate(
        flops=int(total_flops),
        bytes_moved=int(bytes_moved),
        arithmetic_intensity=ai,
        achieved_gflops=gflops,
        achieved_gb_s=gb_s,
        time_basis=time_basis,
    )


# }}}


# {{{ Microbenchmarker


@dataclass(frozen=True)
class BenchResult:
    """Microbenchmarking measurements and analytical roofline estimate."""

    kernel_name: str
    target: str
    device_name: str | None
    warmup: int
    repeat: int
    host_times_ms: tuple[float, ...]
    device_times_ms: tuple[float, ...] | None
    host_median_ms: float
    host_min_ms: float
    host_p95_ms: float
    device_median_ms: float | None
    device_min_ms: float | None
    device_p95_ms: float | None
    launch_overhead_pct: float | None
    contract_check_in_loop: bool
    contract_checked_args: tuple[str, ...]
    contract_check_ms: float
    roofline: RooflineEstimate | None = None

    def __str__(self) -> str:
        dev_str = f", device={self.device_name}" if self.device_name else ""
        lines = [
            f"BenchResult({self.kernel_name}, target={self.target}{dev_str}, "
            f"warmup={self.warmup}, repeat={self.repeat})"
        ]
        lines.append(
            f"  Host wall:   median={self.host_median_ms:.3f} ms, "
            f"min={self.host_min_ms:.3f} ms, p95={self.host_p95_ms:.3f} ms"
        )
        if self.device_median_ms is not None:
            ovh = (
                f", launch overhead={self.launch_overhead_pct:.1f}%"
                if self.launch_overhead_pct is not None
                else ""
            )
            lines.append(
                f"  Device time: median={self.device_median_ms:.3f} ms, "
                f"min={self.device_min_ms:.3f} ms, p95={self.device_p95_ms:.3f} ms{ovh}"
            )
        if self.roofline is not None:
            lines.append(f"  {self.roofline}")
        if self.contract_check_in_loop:
            args_str = ", ".join(self.contract_checked_args)
            hint = ", ".join(repr(a) for a in self.contract_checked_args)
            lines.append(
                f"  WARNING: CallContract value checks ran inside the timed loop "
                f"for ({args_str}; {self.contract_check_ms:.3f} ms total). "
                f"Use .checking_once({hint}) for accurate steady-state timings."
            )
        return "\n".join(lines)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _ensure_profiling_queue(queue: Any) -> tuple[Any, bool]:
    """Return ``(prof_queue, created_new)`` with OpenCL profiling enabled."""
    import pyopencl as cl

    props = getattr(queue, "properties", 0)
    if bool(props & cl.command_queue_properties.PROFILING_ENABLE):
        return queue, False
    pq = cl.CommandQueue(
        queue.context,
        device=queue.device,
        properties=cl.command_queue_properties.PROFILING_ENABLE,
    )
    return pq, True


def _snapshot_buffer(value: Any, *, target: str, queue: Any = None) -> Any:
    """Create a snapshot copy of an output buffer for reset_outputs."""
    from loopty.arr import Arr
    from loopty.compiled import Rows, on_a_device

    if target == "opencl":
        import pyopencl.array as cla

        if isinstance(value, Rows):
            return cla.to_device(queue, value.values.get(queue=queue).copy())
        if on_a_device(value):
            return cla.to_device(queue, value.get(queue=queue).copy())
    if isinstance(value, Rows):
        return np.array(value.values, copy=True)
    if isinstance(value, Arr):
        return np.array(value.numpy(), copy=True)
    if isinstance(value, np.ndarray):
        return value.copy()
    return None


def _restore_buffer(
    target_buf: Any, snap: Any, *, target: str, queue: Any = None
) -> None:
    """Restore ``target_buf`` from ``snap`` (excluded from benchmark timing)."""
    from loopty.arr import Arr
    from loopty.compiled import Rows, on_a_device

    if snap is None:
        return
    if target == "opencl":
        import pyopencl as cl

        dst = target_buf.values if isinstance(target_buf, Rows) else target_buf
        if on_a_device(dst) and dst.size > 0:
            cl.enqueue_copy(queue, dst.data, snap.data).wait()
        return
    if isinstance(target_buf, Rows):
        target_buf.values[...] = snap
    elif isinstance(target_buf, Arr):
        target_buf.numpy()[...] = snap
    elif isinstance(target_buf, np.ndarray):
        target_buf[...] = snap


def _prepare_runnable(
    obj: Any,
    args: tuple[Any, ...],
    kwargs: Mapping[str, Any],
    queue: Any,
) -> tuple[Any, dict[str, Any], dict[str, Any], str, Any, Any, Any]:
    """Resolve schedule/compiled + bind arguments + prepare profiling queue & inputs.

    Returns ``(compiled, call_args, const_vals, target, prof_queue, term, lowering)``.
    """
    from loopty.compiled import (
        AdaptiveCompiled,
        Compiled,
        PolymorphicCompiled,
        _bind_positional_args,
        _positional_names,
    )
    from loopty.executor import process_queue
    from loopty.kernel import Kernel, Program
    from loopty.launches import LaunchPlan, _MultiPhaseCompiled
    from loopty.schedule import Schedule
    from loopty.tools.inspect_tools import _copy_for_compiled, _infer_queue_from_args

    if isinstance(obj, (Kernel, Program)):
        obj = Schedule(obj, target="opencl" if queue is not None else "c")
    elif isinstance(obj, LaunchPlan):
        sched = obj._checked_schedule()
        if sched.target == "opencl":
            q_init = queue if queue is not None else process_queue()
            obj = obj.compiled(q_init)
        else:
            obj = sched.compiled()

    if isinstance(obj, Schedule):
        target = obj.target
        source = obj.source
        is_generic = getattr(source, "is_generic", False)
        pos_names = (
            _positional_names(source)
            if is_generic
            else tuple(name for name, _ in obj.term.params)
        )
        display_name = source.qualname if is_generic else obj.term.name
    elif isinstance(obj, PolymorphicCompiled):
        target = obj.target
        source = obj._source
        is_generic = True
        pos_names = obj._pos_names
        display_name = source.qualname
    elif isinstance(obj, (Compiled, AdaptiveCompiled, _MultiPhaseCompiled)):
        target = obj.target
        source = getattr(obj, "_source", None) or getattr(obj, "_schedule", obj)
        is_generic = False
        plan = getattr(obj, "_plan", None) or getattr(obj, "_arg_plan", None)
        pos_names = (
            tuple(plan.names)
            if plan is not None
            else tuple(name for name, _ in obj._term.params)
        )
        display_name = obj._term.name
    else:
        raise TypeError(
            f"bench expects a Schedule, Compiled, LaunchPlan, or Kernel, "
            f"got {type(obj).__name__}"
        )

    bound = _bind_positional_args(pos_names, args, kwargs, display_name)
    runtime_args = dict(bound)
    const_vals: dict[str, Any] = {}
    spec_sched: Schedule | None = None

    if is_generic:
        from loopty.specialize import infer_type_bindings

        unbound_consts = source.unbound_const_params
        unbound_types = source.unbound_type_params
        for cname, (spec, default) in unbound_consts.items():
            if cname in runtime_args:
                const_vals[cname] = spec.check(runtime_args.pop(cname), cname)
            elif default is not pyinspect.Parameter.empty:
                const_vals[cname] = default
            else:
                raise TypeError(f"{source.qualname} requires Const argument {cname}")
        type_bindings = infer_type_bindings(
            unbound_types, source._param_dtypes, runtime_args
        )
        base_sched = obj if isinstance(obj, Schedule) else obj._schedule
        spec_sched = base_sched.specialize(type_bindings, **const_vals)

    # Queue resolution & profiling queue setup
    prof_queue = None
    if target == "opencl":
        base_q = queue
        if base_q is None:
            base_q = getattr(obj, "queue", None)
        if base_q is None:
            base_q = _infer_queue_from_args(runtime_args)
        if base_q is None:
            base_q = process_queue()
        base_q.finish()
        prof_queue, _created = _ensure_profiling_queue(base_q)

    # Compile if Schedule
    if isinstance(obj, Schedule):
        run_sched = spec_sched if spec_sched is not None else obj
        compiled = (
            run_sched.compiled(prof_queue)
            if target == "opencl"
            else run_sched.compiled()
        )
        term = compiled._term
        lowering = compiled._lowering
    elif isinstance(obj, PolymorphicCompiled):
        assert spec_sched is not None
        compiled = obj
        term = spec_sched.term
        lowering = spec_sched.lowering
    else:
        compiled = obj
        term = obj._term
        lowering = obj._lowering

    # Upload host arrays if target == opencl and host arrays were passed;
    # align ragged Arr offset dtypes on C compiled calls when needed.
    from loopty.arr import Arr
    from loopty.compiled import Rows, on_a_device

    offsets_dtypes = getattr(compiled, "offsets_dtypes", {})
    call_args: dict[str, Any] = {}
    for k, v in runtime_args.items():
        if target == "opencl":
            arr_obj = v.values if isinstance(v, Rows) else v
            if not on_a_device(arr_obj) and (
                isinstance(v, (np.ndarray, Rows)) or hasattr(v, "numpy")
            ):
                call_args[k] = _copy_for_compiled(v, target="opencl", queue=prof_queue)
            else:
                call_args[k] = v
        elif isinstance(v, Arr) and v.is_ragged:
            want_off = offsets_dtypes.get(k)
            if want_off is not None and np.dtype(v.offsets.dtype) != want_off:
                call_args[k] = Rows(
                    v.numpy(), offsets=np.asarray(v.offsets, dtype=want_off)
                )
            else:
                call_args[k] = v
        else:
            call_args[k] = v

    return compiled, call_args, const_vals, target, prof_queue, term, lowering


def _run_one_timed(
    compiled: Any,
    call_args: Mapping[str, Any],
    const_vals: Mapping[str, Any],
    *,
    target: str,
    prof_queue: Any,
) -> tuple[float, float | None, float, tuple[str, ...]]:
    """Run one timed iteration under LaunchTracer.

    Returns ``(host_ms, device_ms, contract_check_ms, checked_args)``.
    """
    from loopty.tools.launch_trace import trace_launches

    with trace_launches(prof_queue, profile=(target == "opencl")) as tr:
        t0 = time.perf_counter()
        if target == "opencl":
            compiled(queue=prof_queue, **call_args, **const_vals)
            ev = compiled.last_event
            if ev is not None:
                ev.wait()
            else:
                prof_queue.finish()
        else:
            compiled(**call_args, **const_vals)
        t1 = time.perf_counter()

    host_ms = (t1 - t0) * 1e3
    recs = tr.records
    dev_vals = [r.device_ms for r in recs if r.device_ms is not None]
    device_ms = sum(dev_vals) if dev_vals else None
    contract_ms = sum(r.contract_check_ms for r in recs)
    checked_args = tuple(sorted({a for r in recs for a in r.checked_args}))
    return host_ms, device_ms, contract_ms, checked_args


def _build_bench_result(
    *,
    term: Any,
    target: str,
    prof_queue: Any,
    call_args: Mapping[str, Any],
    warmup: int,
    repeat: int,
    host_times: Sequence[float],
    device_times: Sequence[float] | None,
    contract_ms_total: float,
    checked_args: Sequence[str],
) -> BenchResult:
    from loopty.contract import resolve_sizes

    host_med = statistics.median(host_times)
    host_min = min(host_times)
    host_p95 = _percentile(host_times, 95.0)

    if device_times:
        dev_med: float | None = statistics.median(device_times)
        dev_min: float | None = min(device_times)
        dev_p95: float | None = _percentile(device_times, 95.0)
        overhead_pct: float | None = (
            max(0.0, 100.0 * (host_med - dev_med) / host_med)
            if host_med > 0.0
            else 0.0
        )
        time_for_roofline = dev_med
        time_basis = "device_median"
    else:
        dev_med = None
        dev_min = None
        dev_p95 = None
        overhead_pct = None
        time_for_roofline = host_med
        time_basis = "host_median"

    device_name = (
        prof_queue.device.name.strip()
        if prof_queue is not None and hasattr(prof_queue, "device")
        else None
    )

    roofline: RooflineEstimate | None = None
    try:
        sizes = resolve_sizes(dict(term.params), call_args)
        roofline = _estimate_roofline(
            term,
            call_args,
            sizes,
            time_ms=time_for_roofline,
            time_basis=time_basis,
            queue=prof_queue,
        )
    except Exception:  # noqa: BLE001
        roofline = None

    unique_checked = tuple(sorted(set(checked_args)))
    return BenchResult(
        kernel_name=term.name,
        target=target,
        device_name=device_name,
        warmup=warmup,
        repeat=repeat,
        host_times_ms=tuple(host_times),
        device_times_ms=tuple(device_times) if device_times else None,
        host_median_ms=host_med,
        host_min_ms=host_min,
        host_p95_ms=host_p95,
        device_median_ms=dev_med,
        device_min_ms=dev_min,
        device_p95_ms=dev_p95,
        launch_overhead_pct=overhead_pct,
        contract_check_in_loop=bool(unique_checked),
        contract_checked_args=unique_checked,
        contract_check_ms=contract_ms_total,
        roofline=roofline,
    )


def bench(
    sched_or_compiled: Any,
    *args: Any,
    queue: Any = None,
    warmup: int = 5,
    repeat: int = 20,
    reset_outputs: bool = True,
    **kwargs: Any,
) -> BenchResult:
    """Microbenchmark a loopty schedule or compiled kernel on C or OpenCL.

    Measures host wall time and (on OpenCL) device kernel time via a profiling
    queue, estimates roofline FLOPs/bytes/AI/GFLOP/s/GB/s from the ``Term`` IR,
    and flags if any ``CallContract`` value checks ran inside the timed loop.
    """
    if repeat < 1:
        raise ValueError(f"repeat must be >= 1, got {repeat}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    compiled, call_args, const_vals, target, prof_queue, term, lowering = (
        _prepare_runnable(sched_or_compiled, args, kwargs, queue)
    )

    snapshots: dict[str, Any] = {}
    if reset_outputs:
        for out_name in lowering.results:
            if out_name in call_args:
                snapshots[out_name] = _snapshot_buffer(
                    call_args[out_name], target=target, queue=prof_queue
                )

    def _reset() -> None:
        if not reset_outputs:
            return
        for out_name, snap in snapshots.items():
            _restore_buffer(call_args[out_name], snap, target=target, queue=prof_queue)
        if target == "opencl" and prof_queue is not None:
            prof_queue.finish()

    # Warmup iterations
    for _ in range(warmup):
        _reset()
        if target == "opencl":
            compiled(queue=prof_queue, **call_args, **const_vals)
            ev = compiled.last_event
            if ev is not None:
                ev.wait()
            else:
                prof_queue.finish()
        else:
            compiled(**call_args, **const_vals)

    # Timed iterations
    host_times: list[float] = []
    device_times: list[float] = []
    contract_ms_total = 0.0
    checked_args_seen: list[str] = []

    for _ in range(repeat):
        _reset()
        h_ms, d_ms, c_ms, c_args = _run_one_timed(
            compiled, call_args, const_vals, target=target, prof_queue=prof_queue
        )
        host_times.append(h_ms)
        if d_ms is not None:
            device_times.append(d_ms)
        contract_ms_total += c_ms
        checked_args_seen.extend(c_args)

    return _build_bench_result(
        term=term,
        target=target,
        prof_queue=prof_queue,
        call_args=call_args,
        warmup=warmup,
        repeat=repeat,
        host_times=host_times,
        device_times=device_times if len(device_times) == repeat else None,
        contract_ms_total=contract_ms_total,
        checked_args=checked_args_seen,
    )


# }}}


# {{{ Interleaved schedule comparator


@dataclass(frozen=True)
class CompareEntry:
    """One schedule's benchmark & parity entry inside :class:`CompareReport`."""

    name: str
    result: BenchResult
    speedup: float
    parity_ok: bool | None
    max_abs_err: float | None


@dataclass(frozen=True)
class CompareReport:
    """Comparison report produced by :func:`compare_schedules`."""

    entries: tuple[CompareEntry, ...]
    baseline_name: str
    verified: bool

    @property
    def results(self) -> dict[str, BenchResult]:
        return {e.name: e.result for e in self.entries}

    @property
    def all_verified(self) -> bool:
        return all(e.parity_ok is not False for e in self.entries)

    def _rows(self) -> tuple[tuple[str, ...], list[tuple[str, ...]]]:
        has_dev = any(e.result.device_median_ms is not None for e in self.entries)
        headers: list[str] = ["Schedule"]
        if has_dev:
            headers.append("Dev med (ms)")
        headers.extend(["Host med (ms)", "Speedup", "GFLOP/s", "GB/s", "AI"])
        if self.verified:
            headers.append("Parity")

        rows: list[tuple[str, ...]] = []
        for idx, e in enumerate(self.entries):
            r = e.result
            cols: list[str] = [e.name]
            if has_dev:
                cols.append(
                    f"{r.device_median_ms:.3f}"
                    if r.device_median_ms is not None
                    else "n/a"
                )
            cols.append(f"{r.host_median_ms:.3f}")
            cols.append("1.00x" if idx == 0 else f"{e.speedup:.2f}x")
            if r.roofline is not None:
                cols.append(f"{r.roofline.achieved_gflops:.2f}")
                cols.append(f"{r.roofline.achieved_gb_s:.2f}")
                cols.append(f"{r.roofline.arithmetic_intensity:.3f}")
            else:
                cols.extend(["n/a", "n/a", "n/a"])
            if self.verified:
                if idx == 0:
                    cols.append("baseline")
                elif e.parity_ok:
                    err_s = f"{e.max_abs_err:.1e}" if e.max_abs_err is not None else "0"
                    cols.append(f"PASS ({err_s})")
                else:
                    err_s = f"{e.max_abs_err:.1e}" if e.max_abs_err is not None else "?"
                    cols.append(f"FAIL ({err_s})")
            rows.append(tuple(cols))
        return tuple(headers), rows

    def to_markdown(self) -> str:
        """Render the comparison as a GitHub-Flavored Markdown table."""
        headers, rows = self._rows()
        sep = ["---"] + ["---:" for _ in headers[1:]]
        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(sep) + " |",
            *("| " + " | ".join(row) + " |" for row in rows),
        ]
        return "\n".join(lines)

    def to_json(self) -> str:
        """Serialize the comparison report to valid JSON."""
        payload = {
            "baseline": self.baseline_name,
            "verified": self.verified,
            "all_verified": self.all_verified,
            "entries": [
                {
                    "name": e.name,
                    "kernel_name": e.result.kernel_name,
                    "target": e.result.target,
                    "device_name": e.result.device_name,
                    "host_median_ms": e.result.host_median_ms,
                    "host_min_ms": e.result.host_min_ms,
                    "host_p95_ms": e.result.host_p95_ms,
                    "device_median_ms": e.result.device_median_ms,
                    "device_min_ms": e.result.device_min_ms,
                    "device_p95_ms": e.result.device_p95_ms,
                    "launch_overhead_pct": e.result.launch_overhead_pct,
                    "speedup": e.speedup,
                    "parity_ok": e.parity_ok,
                    "max_abs_err": e.max_abs_err,
                    "contract_check_in_loop": e.result.contract_check_in_loop,
                    "roofline": (
                        {
                            "flops": e.result.roofline.flops,
                            "bytes_moved": e.result.roofline.bytes_moved,
                            "arithmetic_intensity": (
                                e.result.roofline.arithmetic_intensity
                            ),
                            "achieved_gflops": e.result.roofline.achieved_gflops,
                            "achieved_gb_s": e.result.roofline.achieved_gb_s,
                            "time_basis": e.result.roofline.time_basis,
                        }
                        if e.result.roofline is not None
                        else None
                    ),
                }
                for e in self.entries
            ],
        }
        return json.dumps(payload, indent=2)

    def __str__(self) -> str:
        headers, rows = self._rows()
        widths = [
            max(len(headers[i]), *(len(row[i]) for row in rows))
            for i in range(len(headers))
        ]

        def _fmt(vals: tuple[str, ...]) -> str:
            parts = [vals[0].ljust(widths[0])]
            for i in range(1, len(vals)):
                parts.append(vals[i].rjust(widths[i]))
            return "  ".join(parts)

        lines = [
            _fmt(headers),
            "  ".join("-" * w for w in widths),
            *(_fmt(row) for row in rows),
        ]
        return "\n".join(lines)


def compare_schedules(
    named_schedules: Mapping[str, Any] | Sequence[tuple[str, Any]],
    inputs: Mapping[str, Any] | Sequence[Any],
    *,
    queue: Any = None,
    warmup: int = 3,
    repeat: int = 15,
    verify: bool = True,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> CompareReport:
    """Benchmark multiple schedules in interleaved rounds and optionally verify parity.

    Interleaving rounds reduces thermal/clock drift across candidates. When
    ``verify=True``, every candidate's outputs are compared against the first
    schedule's outputs at ``(rtol, atol)``.
    """
    from loopty.tools.inspect_tools import (
        _copy_for_compiled,
        _extract_host_output,
        compare_arrays,
    )

    if isinstance(named_schedules, Mapping):
        items = list(named_schedules.items())
    else:
        items = list(named_schedules)
    if not items:
        raise ValueError("compare_schedules requires at least one named schedule")
    if repeat < 1:
        raise ValueError(f"repeat must be >= 1, got {repeat}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    if isinstance(inputs, Mapping):
        in_args: tuple[Any, ...] = ()
        in_kwargs: dict[str, Any] = dict(inputs)
    else:
        in_args = tuple(inputs)
        in_kwargs = {}

    prepared: list[dict[str, Any]] = []
    for name, sched in items:
        compiled, call_args, const_vals, target, prof_queue, term, lowering = (
            _prepare_runnable(sched, in_args, in_kwargs, queue)
        )
        # Isolated per-schedule working copies so candidates never interfere
        work_args = {
            k: _copy_for_compiled(v, target=target, queue=prof_queue)
            for k, v in call_args.items()
        }
        snapshots = {
            out_name: _snapshot_buffer(
                work_args[out_name], target=target, queue=prof_queue
            )
            for out_name in lowering.results
            if out_name in work_args
        }
        prepared.append(
            {
                "name": name,
                "compiled": compiled,
                "work_args": work_args,
                "const_vals": const_vals,
                "target": target,
                "prof_queue": prof_queue,
                "term": term,
                "lowering": lowering,
                "snapshots": snapshots,
                "host_times": [],
                "device_times": [],
                "contract_ms": 0.0,
                "checked_args": [],
            }
        )

    def _reset_entry(p: dict[str, Any]) -> None:
        for out_name, snap in p["snapshots"].items():
            _restore_buffer(
                p["work_args"][out_name],
                snap,
                target=p["target"],
                queue=p["prof_queue"],
            )
        if p["target"] == "opencl" and p["prof_queue"] is not None:
            p["prof_queue"].finish()

    # Interleaved warmup rounds
    for _ in range(warmup):
        for p in prepared:
            _reset_entry(p)
            if p["target"] == "opencl":
                p["compiled"](
                    queue=p["prof_queue"], **p["work_args"], **p["const_vals"]
                )
                ev = p["compiled"].last_event
                if ev is not None:
                    ev.wait()
                else:
                    p["prof_queue"].finish()
            else:
                p["compiled"](**p["work_args"], **p["const_vals"])

    # Interleaved timed rounds with cyclic rotation
    n_cand = len(prepared)
    for r_idx in range(repeat):
        order = prepared[r_idx % n_cand :] + prepared[: r_idx % n_cand]
        for p in order:
            _reset_entry(p)
            h_ms, d_ms, c_ms, c_args = _run_one_timed(
                p["compiled"],
                p["work_args"],
                p["const_vals"],
                target=p["target"],
                prof_queue=p["prof_queue"],
            )
            p["host_times"].append(h_ms)
            if d_ms is not None:
                p["device_times"].append(d_ms)
            p["contract_ms"] += c_ms
            p["checked_args"].extend(c_args)

    # Extract host outputs for parity verification (last run used clean snapshot)
    baseline_outputs: dict[str, np.ndarray] = {}
    if verify:
        base = prepared[0]
        for out_name in base["lowering"].results:
            baseline_outputs[out_name] = _extract_host_output(
                base["work_args"][out_name], queue=base["prof_queue"]
            )

    bench_results: list[BenchResult] = []
    for p in prepared:
        dev_list = p["device_times"] if len(p["device_times"]) == repeat else None
        bench_results.append(
            _build_bench_result(
                term=p["term"],
                target=p["target"],
                prof_queue=p["prof_queue"],
                call_args=p["work_args"],
                warmup=warmup,
                repeat=repeat,
                host_times=p["host_times"],
                device_times=dev_list,
                contract_ms_total=p["contract_ms"],
                checked_args=p["checked_args"],
            )
        )

    base_res = bench_results[0]
    entries: list[CompareEntry] = []
    for idx, (p, res) in enumerate(zip(prepared, bench_results, strict=True)):
        if (
            base_res.device_median_ms is not None
            and res.device_median_ms is not None
            and res.device_median_ms > 0.0
        ):
            speedup = base_res.device_median_ms / res.device_median_ms
        elif res.host_median_ms > 0.0:
            speedup = base_res.host_median_ms / res.host_median_ms
        else:
            speedup = 1.0

        parity_ok: bool | None = None
        max_abs_err: float | None = None
        if verify:
            if idx == 0:
                parity_ok = True
                max_abs_err = 0.0
            else:
                all_ok = True
                worst_err = 0.0
                for out_name, want_arr in baseline_outputs.items():
                    got_arr = _extract_host_output(
                        p["work_args"][out_name], queue=p["prof_queue"]
                    )
                    op = compare_arrays(
                        out_name, got_arr, want_arr, rtol=rtol, atol=atol
                    )
                    all_ok = all_ok and op.ok
                    if math.isnan(op.max_abs_err) or op.max_abs_err > worst_err:
                        worst_err = op.max_abs_err
                parity_ok = all_ok
                max_abs_err = worst_err

        entries.append(
            CompareEntry(
                name=p["name"],
                result=res,
                speedup=speedup,
                parity_ok=parity_ok,
                max_abs_err=max_abs_err,
            )
        )

    return CompareReport(
        entries=tuple(entries),
        baseline_name=prepared[0]["name"],
        verified=verify,
    )


# }}}
