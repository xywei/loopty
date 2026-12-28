"""Microbenchmarking, roofline analysis, and interleaved schedule comparison."""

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

from loopty.backends.protocol import get_target_caps
from loopty.perf.roofline import (
    _dtype_itemsize_and_kind,
    _isl_set_cardinality,
    _walk_expr,
)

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
    term: Any, supplied: Mapping[str, Any], queue: Any = None
) -> dict[str, np.ndarray]:
    """Map counts-family name -> host 1D int64 array of row lengths."""
    from loopty.backends.compiled import Rows, on_a_device
    from loopty.ir.arr import Arr
    from loopty.ir.contract import counts_family
    from loopty.ir.term import ArrType

    counts_map: dict[str, np.ndarray] = {}

    def _to_host_1d(arr: Any) -> np.ndarray:
        raw = arr.get(queue=queue) if on_a_device(arr) else arr
        return np.asarray(raw, dtype=np.int64).reshape(-1)

    for name, typ in term.params:
        if isinstance(typ, ArrType) and name in supplied and any(typ.ragged):
            fam = counts_family(typ)
            val = supplied[name]
            if fam is not None and fam not in counts_map:
                if isinstance(val, Rows):
                    counts_map[fam] = np.diff(_to_host_1d(val.offsets))
                elif isinstance(val, Arr) and val.is_ragged:
                    counts_map[fam] = np.diff(np.asarray(val.offsets, dtype=np.int64))
    for name, val in supplied.items():
        if name not in counts_map and (
            isinstance(val, np.ndarray | Arr) or on_a_device(val)
        ):
            arr_obj = val.numpy() if isinstance(val, Arr) else val
            if (
                getattr(arr_obj, "ndim", 0) == 1
                and np.dtype(arr_obj.dtype).kind in "iu"
            ):
                counts_map[name] = _to_host_1d(arr_obj)
    return counts_map


def _build_ragged_param_map(
    term: Any, counts_map: Mapping[str, np.ndarray]
) -> dict[str, tuple[str, np.ndarray]]:
    from loopty.ir.expr import SUBSCRIPT_TYPES
    from loopty.ir.term import count_param_names

    result: dict[str, tuple[str, np.ndarray]] = {}
    for param_name, expr in getattr(term, "reflected", ()):
        if isinstance(expr, SUBSCRIPT_TYPES):
            agg = getattr(expr.aggregate, "name", None)
            iname = getattr(expr.index, "name", None)
            if agg in counts_map and isinstance(iname, str):
                result[param_name] = (iname, counts_map[agg])
    for fam, row_counts in counts_map.items():
        for stmt in term.stmts:
            for iname in stmt.inames:
                for cand in count_param_names(fam, iname):
                    result.setdefault(cand, (iname, row_counts))
    return result


def _card_project_params(s: Any) -> int:
    import islpy as isl

    n_p = s.dim(isl.dim_type.param)
    if n_p > 0:
        s = s.project_out(isl.dim_type.param, 0, n_p)
    return _isl_set_cardinality(s)


def _domain_cardinality(
    domain: Any,
    sizes: Mapping[str, int],
    ragged_params: Mapping[str, tuple[str, np.ndarray]],
) -> int:
    """Count integer iteration points of ``domain`` at concrete sizes & row lengths."""
    import islpy as isl

    s = domain
    ctx = s.get_ctx()
    unresolved: list[tuple[int, str, str, np.ndarray]] = []
    for p_idx, pname in enumerate(list(s.get_var_names(isl.dim_type.param))):
        if pname in sizes:
            s = s.fix_val(
                isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, int(sizes[pname]))
            )
        elif pname in ragged_params:
            owner_iname, row_counts = ragged_params[pname]
            unresolved.append((p_idx, pname, owner_iname, row_counts))

    if not unresolved:
        return _card_project_params(s)

    p_idx, _pname, owner_iname, row_counts = unresolved[0]
    set_names = list(s.get_var_names(isl.dim_type.set))
    if owner_iname not in set_names:
        return sum(
            freq
            * _card_project_params(
                s.fix_val(isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, length))
            )
            for length, freq in Counter(int(x) for x in row_counts).items()
        )

    r_dim = set_names.index(owner_iname)
    nrows = len(row_counts)
    if nrows == 0:
        return 0
    probe_len = int(row_counts[0])
    s0 = s.fix_val(isl.dim_type.set, r_dim, isl.Val.int_from_si(ctx, 0)).fix_val(
        isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, probe_len)
    )
    s_last = s.fix_val(
        isl.dim_type.set, r_dim, isl.Val.int_from_si(ctx, nrows - 1)
    ).fix_val(isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, probe_len))
    if len(unresolved) == 1 and _card_project_params(s0) == _card_project_params(
        s_last
    ):
        return sum(
            freq
            * _card_project_params(
                s.fix_val(isl.dim_type.set, r_dim, isl.Val.int_from_si(ctx, 0)).fix_val(
                    isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, length)
                )
            )
            for length, freq in Counter(int(x) for x in row_counts).items()
        )

    total = 0
    for r_val, length in enumerate(row_counts):
        sliced = s.fix_val(
            isl.dim_type.set, r_dim, isl.Val.int_from_si(ctx, r_val)
        ).fix_val(isl.dim_type.param, p_idx, isl.Val.int_from_si(ctx, int(length)))
        total += (
            _domain_cardinality(sliced, sizes, ragged_params)
            if len(unresolved) > 1
            else _card_project_params(sliced)
        )
    return total


def _dtype_flags(dt: Any) -> tuple[bool, bool]:
    """Return ``(is_complex, is_inexact)`` for a NumPy dtype or Loopty Sort."""
    if dt is None:
        return False, False
    _sz, kind = _dtype_itemsize_and_kind(dt)
    return kind == "c", kind in "fc"


def _expr_flops(
    expr: Any,
    outer_count: int,
    sizes: Mapping[str, int],
    ragged_params: Mapping[str, tuple[str, np.ndarray]],
    dtypes: Mapping[str, np.dtype],
) -> tuple[int, bool, bool]:
    """Return ``(total_flops, is_complex, is_inexact)`` for ``expr``."""
    from lanky.terms import Add, Product

    from loopty.ir.expr import (
        ADD_TYPES,
        CALL_TYPES,
        IF_TYPES,
        POWER_TYPES,
        PRODUCT_TYPES,
        QUOTIENT_TYPES,
        SUBSCRIPT_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.term import Access, ExplicitProduct, Reduction
    from loopty.ir.trace import Masked

    if expr is None or isinstance(expr, int | np.integer | bool):
        return 0, False, False
    if isinstance(expr, float | np.floating):
        return 0, False, True
    if isinstance(expr, complex | np.complexfloating):
        return 0, True, True
    if isinstance(expr, Access):
        return 0, *_dtype_flags(dtypes.get(expr.array))
    if isinstance(expr, SUBSCRIPT_TYPES):
        agg = getattr(expr.aggregate, "name", None)
        return 0, *_dtype_flags(dtypes.get(agg) if agg is not None else None)
    if isinstance(expr, VAR_TYPES):
        return 0, *_dtype_flags(dtypes.get(expr.name))
    if isinstance(expr, Reduction):
        red_count = _domain_cardinality(expr.domain, sizes, ragged_params)
        bf, bc, bi = _expr_flops(expr.body, red_count, sizes, ragged_params, dtypes)
        return bf + (red_count * (2 if bc else 1) if bi else 0), bc, bi
    if isinstance(expr, ADD_TYPES | Add | PRODUCT_TYPES | Product):
        is_mul = isinstance(expr, PRODUCT_TYPES | Product)
        children = list(expr.children)
        if (
            is_mul
            and not isinstance(expr, ExplicitProduct)
            and len(children) >= 2
            and isinstance(children[0], int | np.integer)
            and not isinstance(children[0], bool)
            and int(children[0]) in (-1, 1)
        ):
            children = children[1:]
        res = [
            _expr_flops(c, outer_count, sizes, ragged_params, dtypes) for c in children
        ]
        total, any_inex = sum(r[0] for r in res), any(r[2] for r in res)
        if not any_inex or len(res) <= 1:
            return total, any(r[1] for r in res), any_inex
        cur_c, ops = res[0][1], 0
        for _, cc, _ in res[1:]:
            if is_mul:
                ops += 6 if (cur_c and cc) else (2 if (cur_c or cc) else 1)
            else:
                ops += 2 if (cur_c and cc) else 1
            cur_c = cur_c or cc
        return total + outer_count * ops, cur_c, True
    if isinstance(expr, QUOTIENT_TYPES):
        nf, nc, _ = _expr_flops(
            expr.numerator, outer_count, sizes, ragged_params, dtypes
        )
        df, dc, _ = _expr_flops(
            expr.denominator, outer_count, sizes, ragged_params, dtypes
        )
        is_c = nc or dc
        return nf + df + outer_count * (11 if is_c else 1), is_c, True
    if isinstance(expr, POWER_TYPES):
        bf, bc, bi = _expr_flops(expr.base, outer_count, sizes, ragged_params, dtypes)
        ef, ec, ei = _expr_flops(
            expr.exponent, outer_count, sizes, ragged_params, dtypes
        )
        is_c, is_i = bc or ec, bi or ei
        if isinstance(expr.exponent, int | np.integer) and int(expr.exponent) >= 2:
            exp_i = int(expr.exponent)
            mults = exp_i - 1 if exp_i <= 4 else int(math.ceil(math.log2(exp_i)))
            cost = (6 if is_c else 1) * mults if is_i else 0
        else:
            cost = 1 if is_i else 0
        return bf + ef + outer_count * cost, is_c, is_i
    if isinstance(expr, Masked):
        return _expr_flops(expr.then, outer_count, sizes, ragged_params, dtypes)
    if isinstance(expr, IF_TYPES):
        tf, tc, ti = _expr_flops(expr.then, outer_count, sizes, ragged_params, dtypes)
        ef, ec, ei = _expr_flops(expr.else_, outer_count, sizes, ragged_params, dtypes)
        return max(tf, ef), tc or ec, ti or ei
    if isinstance(expr, CALL_TYPES):
        base_fn = (
            getattr(expr.function, "name", str(expr.function))
            .rsplit(".", 1)[-1]
            .lower()
        )
        res = [
            _expr_flops(p, outer_count, sizes, ragged_params, dtypes)
            for p in expr.parameters
        ]
        total, any_c, any_i = (
            sum(r[0] for r in res),
            any(r[1] for r in res),
            any(r[2] for r in res),
        )
        if base_fn in ("real", "imag"):
            return total, False, any_i
        if base_fn == "conj":
            return total, any_c, any_i
        if base_fn == "abs":
            return total + outer_count * (4 if any_c else 0), False, any_i
        return total + outer_count * (1 if any_i else 0), any_c, any_i
    if isinstance(children := getattr(expr, "children", None), tuple):
        res = [
            _expr_flops(c, outer_count, sizes, ragged_params, dtypes) for c in children
        ]
        return sum(r[0] for r in res), any(r[1] for r in res), any(r[2] for r in res)
    return 0, False, False


def _collect_read_arrays(expr: Any, out: set[str]) -> None:
    """Collect all array names read in ``expr`` (Access, Subscripts, and Reductions)."""
    for node in _walk_expr(expr, include_aggregate=False):
        cls = type(node).__name__
        if cls == "Access":
            out.add(node.array)
            for idx in node.indices:
                _collect_read_arrays(idx, out)
        elif cls == "Subscript":
            if isinstance(agg := getattr(node.aggregate, "name", None), str):
                out.add(agg)
        elif cls == "Reduction" and getattr(node, "clause", None) is not None:
            _collect_read_arrays(node.clause, out)


def _array_nbytes(value: Any, *, include_offsets: bool = True) -> int:
    from loopty.backends.compiled import Rows
    from loopty.ir.arr import Arr

    if isinstance(value, Rows):
        total = int(value.values.size) * np.dtype(value.values.dtype).itemsize
        return total + (
            int(value.offsets.size) * np.dtype(value.offsets.dtype).itemsize
            if include_offsets
            else 0
        )
    if isinstance(value, Arr):
        total = int(value.numpy().size) * np.dtype(value.numpy().dtype).itemsize
        return total + (
            int(value.offsets.size) * np.dtype(value.offsets.dtype).itemsize
            if (include_offsets and value.is_ragged)
            else 0
        )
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
    from loopty.backends.compiled import Rows
    from loopty.ir.arr import Arr
    from loopty.ir.contract import counts_family
    from loopty.ir.term import ArrType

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
        elif isinstance(val, int | bool):
            dtypes[name] = np.dtype(np.int64)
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

    ragged_params = _build_ragged_param_map(
        term, _extract_ragged_row_counts(term, supplied, queue=queue)
    )
    total_flops = 0
    read_arrays: set[str] = set()
    written_arrays: set[str] = set()

    for stmt in term.stmts:
        outer_count = _domain_cardinality(stmt.domain, sizes, ragged_params)
        total_flops += _expr_flops(
            stmt.expr, outer_count, sizes, ragged_params, dtypes
        )[0]
        written_arrays.add(stmt.assignee.array)
        for root in (*stmt.assignee.indices, stmt.expr, stmt.guard):
            if root is not None:
                _collect_read_arrays(root, read_arrays)

    param_map = dict(term.params)
    param_names = {n for n, t in term.params if isinstance(t, ArrType)}
    for name in list(read_arrays | written_arrays):
        typ = param_map.get(name)
        if isinstance(typ, ArrType) and any(typ.ragged):
            if (fam := counts_family(typ)) is not None and fam in param_names:
                read_arrays.add(fam)

    bytes_moved = 0
    for name in param_names:
        if name not in supplied:
            continue
        is_r, is_w = name in read_arrays, name in written_arrays
        if is_r and is_w:
            bytes_moved += _array_nbytes(
                supplied[name], include_offsets=True
            ) + _array_nbytes(supplied[name], include_offsets=False)
        elif is_r or is_w:
            bytes_moved += _array_nbytes(supplied[name], include_offsets=True)

    time_s = time_ms * 1e-3
    return RooflineEstimate(
        flops=int(total_flops),
        bytes_moved=int(bytes_moved),
        arithmetic_intensity=(total_flops / bytes_moved) if bytes_moved > 0 else 0.0,
        achieved_gflops=(total_flops / (time_s * 1e9)) if time_s > 0.0 else 0.0,
        achieved_gb_s=(bytes_moved / (time_s * 1e9)) if time_s > 0.0 else 0.0,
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
        dev_s = f", device={self.device_name}" if self.device_name else ""
        lines = [
            f"BenchResult({self.kernel_name}, target={self.target}{dev_s}, "
            f"warmup={self.warmup}, repeat={self.repeat})",
            f"  Host wall:   median={self.host_median_ms:.3f} ms, "
            f"min={self.host_min_ms:.3f} ms, p95={self.host_p95_ms:.3f} ms",
        ]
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
            args_s = ", ".join(self.contract_checked_args)
            hint = ", ".join(repr(a) for a in self.contract_checked_args)
            lines.append(
                f"  WARNING: CallContract value checks ran inside the timed loop "
                f"for ({args_s}; {self.contract_check_ms:.3f} ms total). "
                f"Use .checking_once({hint}) for accurate steady-state timings."
            )
        return "\n".join(lines)


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (pct / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(rank))
    hi = min(len(ordered) - 1, lo + 1)
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _ensure_profiling_queue(queue: Any) -> tuple[Any, bool]:
    import pyopencl as cl

    if bool(
        getattr(queue, "properties", 0) & cl.command_queue_properties.PROFILING_ENABLE
    ):
        return queue, False
    return (
        cl.CommandQueue(
            queue.context,
            device=queue.device,
            properties=cl.command_queue_properties.PROFILING_ENABLE,
        ),
        True,
    )


def _snapshot_buffer(value: Any, *, target: str, queue: Any = None) -> Any:
    from loopty.backends.compiled import Rows, on_a_device
    from loopty.ir.arr import Arr

    if get_target_caps(target).requires_queue:
        import pyopencl.array as cla

        inner = value.values if isinstance(value, Rows) else value
        if on_a_device(inner):
            return cla.to_device(queue, inner.get(queue=queue).copy())
    if isinstance(value, Rows):
        return np.array(value.values, copy=True)
    if isinstance(value, Arr):
        return np.array(value.numpy(), copy=True)
    return value.copy() if isinstance(value, np.ndarray) else None


def _restore_buffer(
    target_buf: Any, snap: Any, *, target: str, queue: Any = None
) -> None:
    from loopty.backends.compiled import Rows, on_a_device
    from loopty.ir.arr import Arr

    if snap is None:
        return
    if get_target_caps(target).requires_queue:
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


def _run_compiled(
    compiled: Any,
    call_args: Mapping[str, Any],
    const_vals: Mapping[str, Any],
    *,
    target: str,
    prof_queue: Any,
) -> None:
    if get_target_caps(target).requires_queue:
        compiled(queue=prof_queue, **call_args, **const_vals)
        if (ev := compiled.last_event) is not None:
            ev.wait()
        else:
            prof_queue.finish()
    else:
        compiled(**call_args, **const_vals)


def _prepare_runnable(
    obj: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any], queue: Any
) -> tuple[Any, dict[str, Any], dict[str, Any], str, Any, Any, Any]:
    from loopty.backends.compiled import (
        AdaptiveCompiled,
        Compiled,
        PolymorphicCompiled,
        Rows,
        _bind_positional_args,
        _positional_names,
        on_a_device,
    )
    from loopty.backends.executor import process_queue
    from loopty.ir.arr import Arr
    from loopty.ir.kernel import Kernel
    from loopty.perf.tools.inspect_tools import (
        _copy_for_compiled,
        _infer_queue_from_args,
    )
    from loopty.pipeline.launches import LaunchPlan, _MultiPhaseCompiled
    from loopty.schedule import Schedule

    if isinstance(obj, Kernel):
        obj = Schedule(obj, target="opencl" if queue is not None else "c")
    elif isinstance(obj, LaunchPlan):
        sched = obj._checked_schedule()
        obj = (
            obj.compiled(queue if queue is not None else process_queue())
            if get_target_caps(sched.target).requires_queue
            else sched.compiled()
        )

    if isinstance(obj, Schedule):
        target, source = obj.target, obj.source
        is_generic = getattr(source, "is_generic", False)
        pos_names = (
            _positional_names(source)
            if is_generic
            else tuple(n for n, _ in obj.term.params)
        )
        display_name = source.qualname if is_generic else obj.term.name
    elif isinstance(obj, PolymorphicCompiled):
        target, source, is_generic, pos_names, display_name = (
            obj.target,
            obj._source,
            True,
            obj._pos_names,
            obj._source.qualname,
        )
    elif isinstance(obj, Compiled | AdaptiveCompiled | _MultiPhaseCompiled):
        target = obj.target
        source = getattr(obj, "_source", None) or getattr(obj, "_schedule", obj)
        is_generic = False
        plan = getattr(obj, "_plan", None) or getattr(obj, "_arg_plan", None)
        pos_names = (
            tuple(plan.names)
            if plan is not None
            else tuple(n for n, _ in obj._term.params)
        )
        display_name = obj._term.name
    else:
        raise TypeError(
            f"bench expects a Schedule, Compiled, LaunchPlan, or Kernel, "
            f"got {type(obj).__name__}"
        )

    runtime_args = dict(_bind_positional_args(pos_names, args, kwargs, display_name))
    const_vals: dict[str, Any] = {}
    spec_sched: Schedule | None = None

    if is_generic:
        from loopty.ir.specialize import infer_type_bindings

        for cname, (spec, default) in source.unbound_const_params.items():
            if cname in runtime_args:
                const_vals[cname] = spec.check(runtime_args.pop(cname), cname)
            elif default is not pyinspect.Parameter.empty:
                const_vals[cname] = default
            else:
                raise TypeError(f"{source.qualname} requires Const argument {cname}")
        type_bindings = infer_type_bindings(
            source.unbound_type_params, source._param_dtypes, runtime_args
        )
        spec_sched = (obj if isinstance(obj, Schedule) else obj._schedule).specialize(
            type_bindings, **const_vals
        )

    needs_queue = get_target_caps(target).requires_queue
    prof_queue = None
    if needs_queue:
        base_q = (
            queue
            or getattr(obj, "queue", None)
            or _infer_queue_from_args(runtime_args)
            or process_queue()
        )
        base_q.finish()
        prof_queue, _ = _ensure_profiling_queue(base_q)

    if isinstance(obj, Schedule):
        run_sched = spec_sched if spec_sched is not None else obj
        compiled = (
            run_sched.compiled(prof_queue) if needs_queue else run_sched.compiled()
        )
        term, lowering = compiled._term, compiled._lowering
    elif isinstance(obj, PolymorphicCompiled):
        assert spec_sched is not None
        compiled, term, lowering = obj, spec_sched.term, spec_sched.lowering
    else:
        compiled, term, lowering = obj, obj._term, obj._lowering

    offsets_dtypes = getattr(compiled, "offsets_dtypes", {})
    call_args: dict[str, Any] = {}
    for k, v in runtime_args.items():
        if needs_queue:
            arr_obj = v.values if isinstance(v, Rows) else v
            call_args[k] = (
                _copy_for_compiled(v, target=target, queue=prof_queue)
                if not on_a_device(arr_obj)
                and (isinstance(v, np.ndarray | Rows) or hasattr(v, "numpy"))
                else v
            )
        elif (
            isinstance(v, Arr)
            and v.is_ragged
            and (want_off := offsets_dtypes.get(k)) is not None
            and np.dtype(v.offsets.dtype) != want_off
        ):
            call_args[k] = Rows(
                v.numpy(), offsets=np.asarray(v.offsets, dtype=want_off)
            )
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
    from loopty.perf.tools.launch_trace import trace_launches

    with trace_launches(
        prof_queue, profile=get_target_caps(target).requires_queue
    ) as tr:
        t0 = time.perf_counter()
        _run_compiled(
            compiled, call_args, const_vals, target=target, prof_queue=prof_queue
        )
        t1 = time.perf_counter()

    recs = tr.records
    dev_vals = [r.device_ms for r in recs if r.device_ms is not None]
    return (
        (t1 - t0) * 1e3,
        sum(dev_vals) if dev_vals else None,
        sum(r.contract_check_ms for r in recs),
        tuple(sorted({a for r in recs for a in r.checked_args})),
    )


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
    from loopty.ir.contract import resolve_sizes

    host_med, host_min, host_p95 = (
        statistics.median(host_times),
        min(host_times),
        _percentile(host_times, 95.0),
    )
    if device_times:
        dev_med: float | None = statistics.median(device_times)
        dev_min: float | None = min(device_times)
        dev_p95: float | None = _percentile(device_times, 95.0)
        overhead_pct: float | None = (
            max(0.0, 100.0 * (host_med - dev_med) / host_med) if host_med > 0.0 else 0.0
        )
        t_rf, t_basis = dev_med, "device_median"
    else:
        dev_med = dev_min = dev_p95 = overhead_pct = None
        t_rf, t_basis = host_med, "host_median"

    device_name = (
        prof_queue.device.name.strip()
        if (prof_queue is not None and hasattr(prof_queue, "device"))
        else None
    )
    roofline: RooflineEstimate | None = None
    try:
        roofline = _estimate_roofline(
            term,
            call_args,
            resolve_sizes(dict(term.params), call_args),
            time_ms=t_rf,
            time_basis=t_basis,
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
    """Microbenchmark a loopty schedule or compiled kernel on C or OpenCL."""
    if repeat < 1:
        raise ValueError(f"repeat must be >= 1, got {repeat}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    compiled, call_args, const_vals, target, prof_queue, term, lowering = (
        _prepare_runnable(sched_or_compiled, args, kwargs, queue)
    )
    snapshots = (
        {
            o: _snapshot_buffer(call_args[o], target=target, queue=prof_queue)
            for o in lowering.results
            if o in call_args
        }
        if reset_outputs
        else {}
    )

    def _reset() -> None:
        if not snapshots:
            return
        for out_name, snap in snapshots.items():
            _restore_buffer(call_args[out_name], snap, target=target, queue=prof_queue)
        if get_target_caps(target).requires_queue and prof_queue is not None:
            prof_queue.finish()

    for _ in range(warmup):
        _reset()
        _run_compiled(
            compiled, call_args, const_vals, target=target, prof_queue=prof_queue
        )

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
        headers = [
            "Schedule",
            *(["Dev med (ms)"] if has_dev else []),
            "Host med (ms)",
            "Speedup",
            "GFLOP/s",
            "GB/s",
            "AI",
            *(["Parity"] if self.verified else []),
        ]
        rows: list[tuple[str, ...]] = []
        for idx, e in enumerate(self.entries):
            r = e.result
            cols = [e.name]
            if has_dev:
                cols.append(
                    f"{r.device_median_ms:.3f}"
                    if r.device_median_ms is not None
                    else "n/a"
                )
            cols.extend(
                [
                    f"{r.host_median_ms:.3f}",
                    "1.00x" if idx == 0 else f"{e.speedup:.2f}x",
                ]
            )
            cols.extend(
                [
                    f"{r.roofline.achieved_gflops:.2f}",
                    f"{r.roofline.achieved_gb_s:.2f}",
                    f"{r.roofline.arithmetic_intensity:.3f}",
                ]
                if r.roofline is not None
                else ["n/a", "n/a", "n/a"]
            )
            if self.verified:
                if idx == 0:
                    cols.append("baseline")
                else:
                    err_s = (
                        f"{e.max_abs_err:.1e}"
                        if e.max_abs_err is not None
                        else ("0" if e.parity_ok else "?")
                    )
                    cols.append(f"{'PASS' if e.parity_ok else 'FAIL'} ({err_s})")
            rows.append(tuple(cols))
        return tuple(headers), rows

    def to_markdown(self) -> str:
        headers, rows = self._rows()
        sep = ["---", *("---:" for _ in headers[1:])]
        return "\n".join(
            [
                "| " + " | ".join(headers) + " |",
                "| " + " | ".join(sep) + " |",
                *("| " + " | ".join(row) + " |" for row in rows),
            ]
        )

    def to_json(self) -> str:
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
            return "  ".join(
                [
                    vals[0].ljust(widths[0]),
                    *(vals[i].rjust(widths[i]) for i in range(1, len(vals))),
                ]
            )

        return "\n".join(
            [
                _fmt(headers),
                "  ".join("-" * w for w in widths),
                *(_fmt(row) for row in rows),
            ]
        )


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
    """Benchmark schedules in interleaved rounds and optionally verify parity."""
    from loopty.perf.tools.inspect_tools import (
        _copy_for_compiled,
        _extract_host_output,
        compare_arrays,
    )

    items = (
        list(named_schedules.items())
        if isinstance(named_schedules, Mapping)
        else list(named_schedules)
    )
    if not items:
        raise ValueError("compare_schedules requires at least one named schedule")
    if repeat < 1:
        raise ValueError(f"repeat must be >= 1, got {repeat}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    in_args: tuple[Any, ...] = () if isinstance(inputs, Mapping) else tuple(inputs)
    in_kwargs: dict[str, Any] = dict(inputs) if isinstance(inputs, Mapping) else {}

    prepared: list[dict[str, Any]] = []
    for name, sched in items:
        compiled, call_args, const_vals, target, prof_queue, term, lowering = (
            _prepare_runnable(sched, in_args, in_kwargs, queue)
        )
        work_args = {
            k: _copy_for_compiled(v, target=target, queue=prof_queue)
            for k, v in call_args.items()
        }
        snapshots = {
            o: _snapshot_buffer(work_args[o], target=target, queue=prof_queue)
            for o in lowering.results
            if o in work_args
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
        if get_target_caps(p["target"]).requires_queue and p["prof_queue"] is not None:
            p["prof_queue"].finish()

    for _ in range(warmup):
        for p in prepared:
            _reset_entry(p)
            _run_compiled(
                p["compiled"],
                p["work_args"],
                p["const_vals"],
                target=p["target"],
                prof_queue=p["prof_queue"],
            )

    n_cand = len(prepared)
    for r_idx in range(repeat):
        for p in prepared[r_idx % n_cand :] + prepared[: r_idx % n_cand]:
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

    baseline_outputs = (
        {
            o: _extract_host_output(
                prepared[0]["work_args"][o], queue=prepared[0]["prof_queue"]
            )
            for o in prepared[0]["lowering"].results
        }
        if verify
        else {}
    )

    bench_results = [
        _build_bench_result(
            term=p["term"],
            target=p["target"],
            prof_queue=p["prof_queue"],
            call_args=p["work_args"],
            warmup=warmup,
            repeat=repeat,
            host_times=p["host_times"],
            device_times=p["device_times"]
            if len(p["device_times"]) == repeat
            else None,
            contract_ms_total=p["contract_ms"],
            checked_args=p["checked_args"],
        )
        for p in prepared
    ]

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
        max_err: float | None = None
        if verify:
            if idx == 0:
                parity_ok, max_err = True, 0.0
            else:
                all_ok, worst = True, 0.0
                for out_name, ref_arr in baseline_outputs.items():
                    if out_name not in p["work_args"]:
                        all_ok, worst = False, float("inf")
                        continue
                    pr = compare_arrays(
                        out_name,
                        _extract_host_output(
                            p["work_args"][out_name], queue=p["prof_queue"]
                        ),
                        ref_arr,
                        rtol=rtol,
                        atol=atol,
                    )
                    worst = max(worst, pr.max_abs_err)
                    if not pr.ok:
                        all_ok = False
                parity_ok, max_err = all_ok, worst

        entries.append(
            CompareEntry(
                name=p["name"],
                result=res,
                speedup=speedup,
                parity_ok=parity_ok,
                max_abs_err=max_err,
            )
        )

    return CompareReport(
        entries=tuple(entries), baseline_name=prepared[0]["name"], verified=verify
    )


# }}}
