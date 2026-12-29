"""Symbolic stride, coalescing, FLOP, register, barrier, and Wasm analysis helpers."""

from __future__ import annotations

import math
import re
from collections.abc import (
    Iterable,
    Mapping,
)
from typing import Any

import numpy as np

from loopty.perf.roofline import _TRANSCENDENTALS as _TRANSCENDENTAL_FUNCS
from loopty.perf.roofline import (
    _count_expr_flops_generic,
    _dtype_itemsize_and_kind,
    _isl_dim_extents,
    _walk_expr,
)
from loopty.perf.roofline import _eval_symbolic_int as _eval_int_expr
from loopty.perf.roofline import _expr_vars_generic as _expr_vars

from .profiles import (
    DeviceProfile,
    PerfDiagnostic,
)


def _extract_iname_extents(sub: Any, hints: Mapping[str, int]) -> dict[str, int]:
    from loopty.verify.named import as_isl_set

    extents: dict[str, int] = {}
    for dom in getattr(sub, "domains", ()):
        try:
            for name, ext in _isl_dim_extents(as_isl_set(dom), hints).items():
                extents.setdefault(name, ext)
        except Exception:  # noqa: BLE001
            continue
    return extents


def _dtype_itemsize(dtype_obj: Any) -> int | None:
    if dtype_obj is None:
        return None
    try:
        return int(np.dtype(getattr(dtype_obj, "numpy_dtype", dtype_obj)).itemsize)
    except Exception:  # noqa: BLE001
        return None


def _dtype_is_inexact(dtype_obj: Any) -> bool:
    return True if dtype_obj is None else _dtype_itemsize_and_kind(dtype_obj)[1] in "fc"


def _eval_shape_elems(shape: Any, hints: Mapping[str, int], lp_auto: Any) -> int | None:
    if shape is None or shape == () or shape is lp_auto:
        return 1
    if not isinstance(shape, tuple):
        return None
    dims = [_eval_int_expr(d, hints) for d in shape]
    if not all(d is not None and d >= 0 for d in dims):
        return None
    return math.prod(d for d in dims if d is not None) if dims else 1


def _contains_subscript_with_vars(expr: Any, target_vars: set[str]) -> bool:
    for node in _walk_expr(expr, include_aggregate=False):
        if type(node).__name__ == "Subscript":
            idx = node.index
            if any(
                _expr_vars(it) & target_vars
                for it in (idx if isinstance(idx, tuple) else (idx,))
            ):
                return True
    return False


def _affine_stride(expr: Any, var_name: str) -> tuple[bool, int | None]:
    """Compute linear coefficient of ``var_name`` in ``expr``."""
    from loopty.ir.expr import (
        ADD_TYPES,
        PRODUCT_TYPES,
        REMAINDER_TYPES,
        VAR_TYPES,
    )

    if isinstance(expr, int | float | np.number | bool):
        return True, 0
    if isinstance(expr, VAR_TYPES):
        return (True, 1) if expr.name == var_name else (True, 0)
    if isinstance(expr, ADD_TYPES):
        total = 0
        for child in expr.children:
            ok, c = _affine_stride(child, var_name)
            if not ok or c is None:
                return False, None
            total += c
        return True, total
    if isinstance(expr, PRODUCT_TYPES):
        dep_coeff: int | None = None
        const_scale = 1
        has_sym = False
        for child in expr.children:
            if var_name in _expr_vars(child):
                if dep_coeff is not None:
                    return False, None
                ok, c = _affine_stride(child, var_name)
                if not ok or c is None:
                    return False, None
                dep_coeff = c
            elif isinstance(child, int | np.integer) and not isinstance(child, bool):
                const_scale *= int(child)
            else:
                has_sym = True
        if dep_coeff is None:
            return True, 0
        return (False, None) if has_sym else (True, dep_coeff * const_scale)
    if isinstance(expr, REMAINDER_TYPES):
        return (
            (False, None)
            if var_name in _expr_vars(expr.denominator)
            else _affine_stride(expr.numerator, var_name)
        )
    return (True, 0) if var_name not in _expr_vars(expr) else (False, None)


def _unit_stride_axis(arg: Any, ndim: int) -> int:
    if ndim <= 1:
        return 0
    dim_tags = getattr(arg, "dim_tags", None)
    if dim_tags is not None and len(dim_tags) == ndim:
        if type(dim_tags[-1]).__name__ == "VectorArrayDimTag" and ndim >= 2:
            return ndim - 2
        for axis, tag in enumerate(dim_tags):
            stride = getattr(tag, "stride", None)
            if isinstance(stride, int | np.integer) and int(stride) == 1:
                return axis
        for axis, tag in enumerate(dim_tags):
            if getattr(tag, "layout_nesting_level", None) == 0:
                return axis
    return ndim - 1


def _collect_subscripts(expr: Any) -> list[Any]:
    return [
        n
        for n in _walk_expr(expr, include_aggregate=False)
        if type(n).__name__ == "Subscript"
    ]


def _check_subscript_stride(
    sub_node: Any,
    arrays: Mapping[str, Any],
    target_vars: set[str],
    label: str,
) -> tuple[bool, bool, str | None]:
    """Check whether ``sub_node`` has contiguous access along ``target_vars``."""
    from loopty.ir.expr import VAR_TYPES

    if not target_vars or not isinstance(sub_node.aggregate, VAR_TYPES):
        return False, True, None
    arr_name = sub_node.aggregate.name
    arg = arrays.get(arr_name)
    if arg is None:
        return False, True, None

    raw_idx = sub_node.index
    idx_tuple = raw_idx if isinstance(raw_idx, tuple) else (raw_idx,)
    unit_axis = _unit_stride_axis(arg, len(idx_tuple))
    used_axes = [ax for ax, e in enumerate(idx_tuple) if _expr_vars(e) & target_vars]
    if not used_axes:
        return False, True, None
    if any(
        _contains_subscript_with_vars(idx_tuple[ax], target_vars) for ax in used_axes
    ):
        return (label != "l.0"), True, None

    non_unit = [ax for ax in used_axes if ax != unit_axis]
    if non_unit:
        return (
            True,
            False,
            f"{arr_name}[...] has {label} on non-innermost axis {non_unit[0]} "
            f"(unit-stride axis is {unit_axis})",
        )

    unit_expr = idx_tuple[unit_axis]
    active = [v for v in sorted(target_vars) if v in _expr_vars(unit_expr)]
    if len(active) != 1:
        return (
            True,
            False,
            f"{arr_name}[...] combines multiple {label} inames on axis {unit_axis}",
        )
    ok, coeff = _affine_stride(unit_expr, active[0])
    if ok and coeff is not None and abs(coeff) == 1:
        return True, True, None
    stride_desc = (
        f"stride {abs(coeff)} > 1"
        if (ok and coeff is not None and abs(coeff) > 1)
        else (
            f"stride {abs(coeff)}"
            if (ok and coeff is not None)
            else "non-unit symbolic stride"
        )
    )
    return True, False, f"{arr_name}[...] has {label} {stride_desc} on axis {unit_axis}"


def _classify_global_subscript(
    sub_node: Any, global_arrays: Mapping[str, Any], l0_inames: set[str]
) -> tuple[str | None, str | None]:
    dep, unit_ok, detail = _check_subscript_stride(
        sub_node, global_arrays, l0_inames, "l.0"
    )
    if not dep:
        return None, None
    return ("coalesced", None) if unit_ok else ("strided", detail)


def _check_unit_stride_along(
    sub_node: Any, arrays: Mapping[str, Any], var_name: str
) -> tuple[bool, bool, str | None]:
    return _check_subscript_stride(sub_node, arrays, {var_name}, var_name)


def _count_expr_flops(expr: Any, iname_extents: Mapping[str, int]) -> float | None:
    def _trip(red: Any) -> int | None:
        trip = 1
        for iname in red.inames:
            ext = iname_extents.get(iname)
            if ext is None:
                return None
            trip *= ext
        return trip

    return _count_expr_flops_generic(
        expr, outer_card=1, reduction_trip=_trip, count_floor_div=False
    )


def _collect_reduction_nodes(expr: Any) -> list[Any]:
    return [n for n in _walk_expr(expr) if hasattr(n, "inames") and hasattr(n, "expr")]


def _tile_registers(
    sub: Any,
    dtypes: Mapping[str, Any],
    global_arrays: Mapping[str, Any],
    unrolled: Mapping[str, int],
) -> int:
    """Registers of 32 bits that the sums of an unrolled tile keep alive at once.

    A sum keeps one running value for each copy of its statement. Each element that
    the copies read is loaded once and kept: ``a[i, r]`` of a ``4 x 8`` tile is 4
    values, not 32. A ``float64`` takes two registers and a ``complex128`` takes four.
    The statements of one loop nest are alive together, those of different nests are
    not.
    """
    import loopy as lp

    def words(dtype: Any) -> int:
        return max(1, math.ceil((_dtype_itemsize(dtype) or 4) / 4))

    def copies(names: Iterable[str]) -> int:
        return math.prod(unrolled[n] for n in set(names) if n in unrolled)

    running: dict[frozenset[str], int] = {}
    loaded: dict[frozenset[str], dict[str, int]] = {}
    for insn in sub.instructions:
        if not isinstance(insn, lp.Assignment):
            continue
        sums = _collect_reduction_nodes(insn.expression)
        if not sums:
            continue
        nest = frozenset(insn.within_inames)
        width = words(dtypes.get(getattr(insn, "assignee_name", "")))
        inner = {id(n) for s in sums for n in _collect_reduction_nodes(s.expr)}
        outermost = sum(id(s) not in inner for s in sums)
        running[nest] = running.get(nest, 0) + outermost * width * copies(nest)
        # Two sums over the same range name its index differently and read the same.
        summed = [name for s in sums for name in s.inames if name not in unrolled]
        reads = loaded.setdefault(nest, {})
        for node in _collect_subscripts(insn.expression):
            name = getattr(node.aggregate, "name", "")
            if name in global_arrays:
                key = re.sub(
                    r"\w+", lambda w: "_" if w[0] in summed else w[0], str(node)
                )
                reads[key] = words(dtypes.get(name)) * copies(
                    _expr_vars(node.index)
                )
    return max((running[n] + sum(loaded[n].values()) for n in running), default=0)


def _collect_transcendental_calls(expr: Any) -> list[str]:
    found: list[str] = []
    for node in _walk_expr(expr):
        if type(node).__name__ == "Call":
            raw = getattr(node.function, "name", "")
            base = (
                raw[:-1]
                if raw.endswith("f") and raw[:-1] in _TRANSCENDENTAL_FUNCS
                else raw
            )
            if base in _TRANSCENDENTAL_FUNCS and base not in found:
                found.append(base)
    return found


def _expr_is_dot_or_mac(expr: Any) -> bool:
    sub_arrays: set[str] = set()
    for node in _walk_expr(expr, descend_subscripts=False):
        cls = type(node).__name__
        if cls == "Product" or (
            cls == "Call" and getattr(node.function, "name", "") in ("fma", "mad")
        ):
            return True
        if cls == "Subscript" and isinstance(
            agg := getattr(node.aggregate, "name", None), str
        ):
            sub_arrays.add(agg)
    return len(sub_arrays) >= 2


def _infer_tunit_exactness(t_unit: Any, explicit: str | None) -> str:
    if explicit is not None:
        return explicit
    entry = getattr(t_unit, "default_entrypoint", None)
    if entry is None:
        return "approx"
    opts = tuple(getattr(getattr(entry, "options", None), "build_options", ()) or ())
    pre_text = "\n".join(
        str(p[1])
        for p in (getattr(entry, "preambles", ()) or ())
        if isinstance(p, tuple) and len(p) >= 2
    )
    if (
        "-ffp-contract=off" in opts
        or "-fno-fast-math" in opts
        or "FP_CONTRACT OFF" in pre_text
    ):
        return "exact"
    if "-ffast-math" in opts:
        return "approx"
    return (
        "reassoc"
        if ("-ffp-contract=fast" in opts or "FP_CONTRACT ON" in pre_text)
        else "approx"
    )


def _analyze_wasm_subkernels(
    t_unit: Any,
    subs: list[Any],
    *,
    profile: DeviceProfile,
    hints: Mapping[str, int],
    exactness: str | None,
    max_memory_mb: float | None,
) -> tuple[int, float | None, int, int, int, list[PerfDiagnostic]]:
    """Run Wasm SIMD128 / Relaxed-SIMD static analysis across ``subs``."""
    import loopy as lp
    from loopy.kernel.data import IlpBaseTag, UnrollTag, VectorizeTag

    from loopty.backends.lower import HostLanes
    from loopty.ir.expr import VAR_TYPES

    eff_exactness = _infer_tunit_exactness(t_unit, exactness)
    mem_budget_mb = float(
        max_memory_mb
        if max_memory_mb is not None
        else (
            profile.default_memory_budget_mb
            if profile.default_memory_budget_mb is not None
            else 128.0
        )
    )

    est_v128 = v128_private_peak = v128_body_peak = vec_loops = unvec_red_count = (
        scalar_trans_count
    ) = 0
    unvec_red_high = resolved_any_array = False
    unvec_red_details: list[str] = []
    scalar_trans_ops: list[str] = []
    seen_arg_footprints: dict[str, int] = {}
    temp_footprints: list[tuple[str, int]] = []

    for sub in subs:
        iname_extents = _extract_iname_extents(sub, hints)
        arrays: dict[str, Any] = {}
        for arg in sub.args:
            if isinstance(arg, lp.ArrayArg):
                arrays[arg.name] = arg
                if arg.name not in seen_arg_footprints:
                    shape = getattr(arg, "shape", None)
                    itemsize = _dtype_itemsize(getattr(arg, "dtype", None))
                    if isinstance(shape, tuple) and shape and itemsize is not None:
                        n_el = _eval_shape_elems(shape, hints, lp.auto)
                        if n_el is not None:
                            seen_arg_footprints[arg.name] = n_el * itemsize
                            resolved_any_array = True

        sub_private_v128 = 0
        for tv_name, tv in sub.temporary_variables.items():
            arrays[tv_name] = tv
            n_elems = _eval_shape_elems(getattr(tv, "shape", ()), hints, lp.auto)
            itemsize = _dtype_itemsize(getattr(tv, "dtype", None))
            if n_elems is not None and itemsize is not None:
                nbytes = n_elems * itemsize
                temp_footprints.append((tv_name, nbytes))
                if n_elems > 1:
                    resolved_any_array = True
                if getattr(tv, "address_space", None) in (
                    lp.AddressSpace.PRIVATE,
                    lp.auto,
                ):
                    sub_private_v128 += (
                        1 if n_elems == 1 else max(1, math.ceil(nbytes / 16))
                    )

        vec_inames: set[str] = set()
        unr_extents: dict[str, int] = {}
        explicit_vec_widths: dict[str, int] = {}
        for name, iname in sub.inames.items():
            tags = iname.tags
            if any(isinstance(t, VectorizeTag | HostLanes) for t in tags):
                vec_inames.add(name)
            if any(isinstance(t, VectorizeTag) for t in tags):
                if (ext := iname_extents.get(name)) is not None and ext > 0:
                    explicit_vec_widths[name] = ext
            if any(isinstance(t, UnrollTag | IlpBaseTag) for t in tags):
                unr_extents[name] = max(1, iname_extents.get(name, 2))
        vec_loops += len(vec_inames)

        sub_max_body_v128 = 0
        for insn in sub.instructions:
            if not isinstance(insn, lp.Assignment):
                continue
            red_nodes = _collect_reduction_nodes(insn.expression)
            all_red_inames = {n for rn in red_nodes for n in rn.inames}
            assignee_subs = _collect_subscripts(insn.assignee)
            expr_subs = _collect_subscripts(insn.expression)

            loop_carried: tuple[str, ...] = ()
            if not red_nodes and assignee_subs:
                target_arr = getattr(insn, "assignee_name", None)
                a_vars = set().union(*(_expr_vars(s.index) for s in assignee_subs))
                if any(
                    isinstance(s.aggregate, VAR_TYPES)
                    and s.aggregate.name == target_arr
                    for s in expr_subs
                ):
                    extra = [
                        ln
                        for ln in sorted(insn.within_inames)
                        if ln not in a_vars and iname_extents.get(ln, 8) >= 4
                    ]
                    if extra:
                        loop_carried = tuple(extra)

            active_inames = set(insn.within_inames) | all_red_inames
            has_vec = bool(active_inames & vec_inames)
            unr_prod = 1
            for ln in active_inames:
                if ln in unr_extents:
                    unr_prod *= unr_extents[ln]
                if ln in explicit_vec_widths:
                    arr_obj = arrays.get(getattr(insn, "assignee_name", ""))
                    lanes = max(
                        1, 16 // (_dtype_itemsize(getattr(arr_obj, "dtype", None)) or 4)
                    )
                    if explicit_vec_widths[ln] > lanes:
                        unr_prod *= math.ceil(explicit_vec_widths[ln] / lanes)

            n_reads = len(
                {
                    s.aggregate.name
                    for s in expr_subs
                    if isinstance(s.aggregate, VAR_TYPES)
                    and s.aggregate.name in arrays
                }
            )
            n_red = len(red_nodes) + (1 if loop_carried else 0)
            v_extra = 1 if has_vec else 0
            body_v128 = (
                (n_red * unr_prod) + n_reads + v_extra
                if n_red > 0
                else (
                    unr_prod + n_reads + v_extra
                    if unr_prod > 1
                    else max(2, n_reads + v_extra)
                )
            )
            sub_max_body_v128 = max(sub_max_body_v128, body_v128)

            red_checks = [(tuple(rn.inames), rn.expr) for rn in red_nodes]
            if loop_carried:
                red_checks.append((loop_carried, insn.expression))
            for r_inames, r_expr in red_checks:
                known_trips = [
                    iname_extents[ln] for ln in r_inames if ln in iname_extents
                ]
                if len(known_trips) == len(r_inames) and math.prod(known_trips) < 4:
                    continue
                r_subs = _collect_subscripts(r_expr)
                vec_r = [ln for ln in r_inames if ln in vec_inames]
                is_dot = _expr_is_dot_or_mac(r_expr)
                if vec_r:
                    strided = [
                        d
                        for vname in vec_r
                        for snode in r_subs
                        if (res := _check_unit_stride_along(snode, arrays, vname))[0]
                        and not res[1]
                        and (d := res[2])
                    ]
                    if strided:
                        unvec_red_count += 1
                        unvec_red_high = True
                        if len(unvec_red_details) < 4:
                            unvec_red_details.append(
                                f"reduction over {', '.join(r_inames)} has "
                                f"non-contiguous access: {strided[0]}"
                            )
                else:
                    outer_vec = [ln for ln in insn.within_inames if ln in vec_inames]
                    outer_clean = any(
                        any(
                            _check_unit_stride_along(s, arrays, ov)[0]
                            for s in (*r_subs, *assignee_subs)
                        )
                        and all(
                            _check_unit_stride_along(s, arrays, ov)[1]
                            for s in (*r_subs, *assignee_subs)
                        )
                        for ov in outer_vec
                    )
                    if not outer_clean:
                        unvec_red_count += 1
                        if is_dot or bool(outer_vec):
                            unvec_red_high = True
                        if len(unvec_red_details) < 4:
                            kind_r = "dot/MAC" if is_dot else "scalar"
                            unvec_red_details.append(
                                f"{kind_r} reduction over ({', '.join(r_inames)}) "
                                f"in {insn.id} lacks .vectorize()/.simd()"
                            )

            if has_vec and eff_exactness == "exact":
                for fn_name in _collect_transcendental_calls(insn.expression):
                    scalar_trans_count += 1
                    if fn_name not in scalar_trans_ops:
                        scalar_trans_ops.append(fn_name)

        sub_v128 = sub_private_v128 + sub_max_body_v128
        if sub_v128 > est_v128:
            est_v128, v128_private_peak, v128_body_peak = (
                sub_v128,
                sub_private_v128,
                sub_max_body_v128,
            )

    total_bytes = sum(seen_arg_footprints.values()) + sum(
        nb for _, nb in temp_footprints
    )
    est_mem_mb = total_bytes / (1024.0 * 1024.0) if resolved_any_array else None
    diags: list[PerfDiagnostic] = []

    if unvec_red_count > 0:
        diags.append(
            PerfDiagnostic(
                "UNVECTORIZED_INNER_REDUCTION",
                "high" if unvec_red_high else "medium",
                f"{unvec_red_count} inner reduction/dot loop(s) not vectorized "
                "with contiguous SIMD128 access",
                f"{'; '.join(unvec_red_details[:3])}. Unvectorized inner reductions "
                "fail to lower to Wasm v128 dot/FMA lanes and can run 3x+ slower.",
                "Vectorize the contiguous innermost reduction axis with "
                ".vectorize(loop, 4) or .simd(loop) (or pack/transpose weights so "
                "the reduction axis is unit-stride).",
            )
        )
    v128_limit = profile.v128_regs or 16
    if est_v128 > v128_limit:
        diags.append(
            PerfDiagnostic(
                "V128_REGISTER_SPILL",
                "high",
                f"Estimated {est_v128} live v128 registers exceeds "
                f"{v128_limit}-register Wasm/V8 xmm file",
                f"Estimated {est_v128} live v128 vectors "
                f"(private_scratch={v128_private_peak}, "
                f"unroll/tile_body={v128_body_peak}) exceeds the {v128_limit} "
                "architectural xmm/v128 registers on V8 x86-64, causing stack spills.",
                f"Reduce unroll factor (e.g. <= 4 rows), shrink private accumulator "
                f"scratch arrays, or narrow inner tile widths so live v128 <= "
                f"{v128_limit}.",
            )
        )
    if est_mem_mb is not None and est_mem_mb > mem_budget_mb:
        top = sorted(
            [*seen_arg_footprints.items(), *temp_footprints],
            key=lambda kv: kv[1],
            reverse=True,
        )[:4]
        breakdown = ", ".join(
            f"{name}={nb / (1024.0 * 1024.0):.1f} MB" for name, nb in top
        )
        diags.append(
            PerfDiagnostic(
                "WASM_LINEAR_MEM_EXCEEDED",
                "high",
                f"Estimated Wasm linear memory ({est_mem_mb:.1f} MB) exceeds "
                f"{mem_budget_mb:.1f} MB budget",
                f"Static argument + scratch working set is {est_mem_mb:.2f} MB "
                f"({breakdown}), exceeding the {mem_budget_mb:.1f} MB isolate "
                f"limit on {profile.name}.",
                "Tile or stream large tensors in smaller slabs, quantize weights "
                f"(e.g. int8/fp16), or shrink scratch buffers to fit within "
                f"{mem_budget_mb:.0f} MB.",
            )
        )
    if scalar_trans_count > 0:
        ops_s = ", ".join(scalar_trans_ops)
        diags.append(
            PerfDiagnostic(
                "SCALAR_TRANSCENDENTAL_IN_HOT_LOOP",
                "medium",
                f"Scalar transcendental ({ops_s}) under exactness='exact' inside "
                "a vectorized inner loop",
                f"Found {ops_s} in a vectorized loop under strict IEEE 'exact' mode, "
                "preventing branchless f32x4 minimax SIMD lowering.",
                "Use exactness='approx' (e.g. Real/float32 or fast-math lowering) "
                "to enable vectorizable branchless minimax f32x4 transcendentals.",
            )
        )

    return est_v128, est_mem_mb, vec_loops, unvec_red_count, scalar_trans_count, diags


def _analyze_barriers(
    sub: Any, *, wg_size: int | None, iname_extents: Mapping[str, int]
) -> tuple[int, int, int | None]:
    """Return ``(barrier_count, barriers_in_loop, max_enclosing_loop_trip)``."""
    import loopy as lp
    from loopy.kernel.data import GroupInameTag, LocalInameTag, UnrollTag

    def _is_seq(name: str) -> bool:
        iname = sub.inames.get(name)
        return iname is None or not any(
            isinstance(t, GroupInameTag | LocalInameTag | UnrollTag) for t in iname.tags
        )

    barrier_count = barriers_in_loop = 0
    max_loop_trip: int | None = None

    def _record_barrier(enclosing: Iterable[str]) -> None:
        nonlocal barrier_count, barriers_in_loop, max_loop_trip
        barrier_count += 1
        seq_loops = [ln for ln in enclosing if _is_seq(ln)]
        if seq_loops:
            barriers_in_loop += 1
            trips = [iname_extents[ln] for ln in seq_loops if ln in iname_extents]
            if trips:
                p = math.prod(trips)
                max_loop_trip = p if max_loop_trip is None else max(max_loop_trip, p)

    linearization = getattr(sub, "linearization", None)
    if linearization is not None:
        loop_stack: list[str] = []
        for item in linearization:
            cls = type(item).__name__
            if cls == "EnterLoop":
                loop_stack.append(item.iname)
            elif cls == "LeaveLoop" and loop_stack:
                loop_stack.pop()
            elif cls == "Barrier":
                _record_barrier(loop_stack)
        return barrier_count, barriers_in_loop, max_loop_trip

    for insn in sub.instructions:
        if isinstance(insn, lp.BarrierInstruction):
            _record_barrier(insn.within_inames)

    local_vars = {
        n
        for n, tv in sub.temporary_variables.items()
        if getattr(tv, "address_space", None) == lp.AddressSpace.LOCAL
    }
    if local_vars and (wg_size is None or wg_size > 1):
        insn_by_id = {insn.id: insn for insn in sub.instructions}
        synced: set[str] = set()
        for insn in sub.instructions:
            if isinstance(insn, lp.BarrierInstruction):
                continue
            r_loc = set(insn.read_dependency_names()) & local_vars
            w_loc = set(insn.write_dependency_names()) & local_vars
            if not (r_loc or w_loc):
                continue
            for dep_id in getattr(insn, "depends_on", frozenset()) or frozenset():
                src = insn_by_id.get(dep_id)
                if src is None or src.id == insn.id:
                    continue
                src_w = set(src.write_dependency_names()) & local_vars
                src_r = set(src.read_dependency_names()) & local_vars
                if (src_w & (r_loc | w_loc)) or (src_r & w_loc):
                    if insn.id not in synced:
                        synced.add(insn.id)
                        _record_barrier(insn.within_inames & src.within_inames)
                    break

    return barrier_count, barriers_in_loop, max_loop_trip
