"""GEMM recognition and public ``apply_panel_pack`` entry point."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import loopy as lp
import numpy as np
import pymbolic.primitives as prim
from lanky.ledger import Fact

from loopty.ir.expr import (
    PRODUCT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

from .codegen import _build_blis_packed_tu, _c_dim_expr, _default_micro_tile
from .verify import (
    _VALID_OMP_SCHEDULES,
    PanelPackSpec,
    _check_positive_int,
    _GemmSpec,
    verify_panel_packing_isl,
)

if TYPE_CHECKING:
    from loopty.schedule import Schedule


def _detect_gemm_structure(schedule: Schedule) -> _GemmSpec | None:
    """Recognize a dense 2D GEMM ``C[i, j] = sum_k A[...] * B[...]`` kernel."""
    from loopy.library.reduction import SumReductionOperation
    from loopy.symbolic import Reduction as LpReduction

    from loopty.schedule.helpers import runs_over

    term = schedule.term
    if len(term.stmts) != 1:
        return None
    schedule._ensure_loopy()
    entry = schedule._kernel.default_entrypoint
    if len(entry.instructions) != 1 or entry.temporary_variables:
        return None
    (insn,) = entry.instructions
    if (
        not isinstance(insn, lp.Assignment)
        or insn.predicates
        or insn.atomicity
        or not isinstance(insn.assignee, SUBSCRIPT_TYPES)
    ):
        return None

    idx_out = insn.assignee.index_tuple
    if len(idx_out) != 2 or not all(isinstance(v, VAR_TYPES) for v in idx_out):
        return None
    i_var, j_var = idx_out[0].name, idx_out[1].name
    if i_var == j_var or insn.within_inames != frozenset({i_var, j_var}):
        return None

    expr = insn.expression
    scale_expr: str | None = None
    if isinstance(expr, PRODUCT_TYPES) and len(expr.children) == 2:
        c0, c1 = expr.children
        is_scalar = (int, float, prim.Variable)
        if isinstance(c0, LpReduction) and isinstance(c1, is_scalar):
            expr, scale_expr = c0, str(c1)
        elif isinstance(c1, LpReduction) and isinstance(c0, is_scalar):
            expr, scale_expr = c1, str(c0)

    if (
        not isinstance(expr, LpReduction)
        or not isinstance(expr.operation, SumReductionOperation)
        or len(expr.inames) != 1
    ):
        return None
    (k_var,) = expr.inames
    if k_var in (i_var, j_var):
        return None

    body = expr.expr
    if not isinstance(body, PRODUCT_TYPES):
        return None
    subs: list[prim.Subscript] = []
    scalars: list[Any] = []
    for ch in body.children:
        if isinstance(ch, SUBSCRIPT_TYPES):
            subs.append(ch)
        elif isinstance(ch, int | float | VAR_TYPES):
            scalars.append(ch)
        else:
            return None
    if len(subs) != 2:
        return None
    if scalars:
        if scale_expr is not None or len(scalars) > 1:
            return None
        scale_expr = str(scalars[0])
    if scale_expr in entry.all_inames():
        return None

    out_name = insn.assignee.aggregate.name
    out_arg = entry.arg_dict.get(out_name)
    out_shape = getattr(out_arg, "shape", None) if out_arg is not None else None
    if out_arg is None or not out_shape or len(out_shape) != 2:
        return None
    elem_dtype = np.dtype(out_arg.dtype.numpy_dtype)
    if elem_dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
        return None

    a_sub: tuple[str, bool] | None = None
    b_sub: tuple[str, bool] | None = None
    for sub in subs:
        aname = sub.aggregate.name
        if aname == out_name or aname not in entry.arg_dict:
            return None
        a_arg = entry.arg_dict[aname]
        a_shp = getattr(a_arg, "shape", None)
        if (
            not a_shp
            or len(a_shp) != 2
            or np.dtype(a_arg.dtype.numpy_dtype) != elem_dtype
        ):
            return None
        t_idx = sub.index_tuple
        if len(t_idx) != 2 or not all(isinstance(v, VAR_TYPES) for v in t_idx):
            return None
        ax0, ax1 = t_idx[0].name, t_idx[1].name
        if (ax0, ax1) == (i_var, k_var):
            a_sub = (aname, False)
        elif (ax0, ax1) == (k_var, i_var):
            a_sub = (aname, True)
        elif (ax0, ax1) == (k_var, j_var):
            b_sub = (aname, False)
        elif (ax0, ax1) == (j_var, k_var):
            b_sub = (aname, True)
        else:
            return None

    if a_sub is None or b_sub is None:
        return None

    param_types = dict(term.params)
    for nm in (out_name, a_sub[0], b_sub[0]):
        pt = param_types.get(nm)
        if (
            pt is None
            or any(getattr(pt, "ragged", ()))
            or getattr(pt, "domain", None) is not None
        ):
            return None

    # the nest below runs over whole matrices
    (stmt,) = term.stmts
    from loopty.backends.exprs import _reduction_nesting

    (red,) = (red for red, _enclosing in _reduction_nesting(stmt.expr))
    row, column = (index.name for index in stmt.assignee.indices)
    a_type = param_types[a_sub[0]]
    extents = dict(zip((row, column), param_types[out_name].axes, strict=True))
    extents[red.inames[0]] = a_type.axes[0 if a_sub[1] else 1]
    if not (
        runs_over(term, stmt.domain, stmt.inames, extents)
        and runs_over(term, red.domain, (*stmt.inames, *red.inames), extents)
    ):
        return None

    a_name, a_trans = a_sub
    b_name, b_trans = b_sub
    a_shape = entry.arg_dict[a_name].shape
    b_shape = entry.arg_dict[b_name].shape
    c_shape = out_arg.shape

    m_dim = c_shape[0]
    n_dim = c_shape[1]
    k_dim = a_shape[0] if a_trans else a_shape[1]
    a_m = a_shape[1] if a_trans else a_shape[0]
    b_k = b_shape[1] if b_trans else b_shape[0]
    b_n = b_shape[0] if b_trans else b_shape[1]
    if str(a_m) != str(m_dim) or str(b_n) != str(n_dim) or str(b_k) != str(k_dim):
        return None

    return _GemmSpec(
        out_name=out_name,
        a_name=a_name,
        b_name=b_name,
        a_trans=a_trans,
        b_trans=b_trans,
        i_iname=i_var,
        j_iname=j_var,
        k_iname=k_var,
        m_expr=_c_dim_expr(m_dim),
        k_expr=_c_dim_expr(k_dim),
        n_expr=_c_dim_expr(n_dim),
        elem_dtype=elem_dtype,
        scale_expr=scale_expr,
    )


def _resolve_tile_tuple(
    tile: tuple[int, ...] | Mapping[Any, int] | int | None,
    schedule: Schedule,
    role: str,
    mr_def: int,
    nr_def: int,
    text: str,
) -> tuple[int, int]:
    from loopty.schedule import IllegalCast

    if tile is None:
        if role == "A":
            return (max(mr_def, (384 // mr_def) * mr_def), 256)
        return (256, max(nr_def, (1024 // nr_def) * nr_def))
    if isinstance(tile, Mapping):
        vals = list(tile.values())
        if len(vals) != 2:
            raise IllegalCast(
                f"{text}: mapping tile must specify 2 dimensions, got {tile!r}"
            )
        return (
            _check_positive_int(vals[0], "tile[0]"),
            _check_positive_int(vals[1], "tile[1]"),
        )
    if isinstance(tile, int) and not isinstance(tile, bool):
        t = _check_positive_int(tile, "tile")
        return (t, t)
    if isinstance(tile, Sequence) and len(tile) == 2:
        return (
            _check_positive_int(tile[0], "tile[0]"),
            _check_positive_int(tile[1], "tile[1]"),
        )
    raise IllegalCast(
        f"{text}: tile must be a 2-tuple of positive ints, got {tile!r}"
    )


def _resolve_scope_inames(schedule: Schedule, scope: Any, text: str) -> tuple[str, ...]:
    from loopty.schedule import IllegalCast

    if scope is None:
        return ()
    raw = (
        (scope,)
        if isinstance(scope, str) or not isinstance(scope, Sequence)
        else tuple(scope)
    )
    resolved: list[str] = []
    known = set(schedule._order) | set(schedule._reductions)
    for item in raw:
        if isinstance(item, str):
            if item not in known:
                raise IllegalCast(
                    f"{text}: scope loop {item!r} is not an active loop of {schedule!r}"
                )
            resolved.append(item)
        else:
            try:
                resolved.append(schedule._loop(item, text))
            except (ValueError, TypeError) as exc:
                raise IllegalCast(str(exc)) from exc
    return tuple(resolved)


def _resolve_array_name(schedule: Schedule, handle: Any, text: str) -> str:
    from loopty.schedule import IllegalCast

    if isinstance(handle, str):
        param_names = {n for n, _ in schedule.term.params}
        temp_names = {n for n, _ in schedule.term.temporaries}
        if handle not in param_names and handle not in temp_names:
            raise IllegalCast(
                f"{text}: array {handle!r} is not a parameter or temporary "
                f"of {schedule.term.name}"
            )
        return handle
    try:
        return schedule._array(handle, text)
    except (ValueError, TypeError) as exc:
        raise IllegalCast(str(exc)) from exc


def apply_panel_pack(
    schedule: Schedule,
    handles: tuple[Any, ...],
    *,
    tile: tuple[int, ...] | Mapping[Any, int] | int | None = None,
    micro_tile: tuple[int, ...] | int | None = None,
    scope: Any = None,
    align: int | None = None,
    k_unroll: int | None = None,
    prefetch: bool | None = None,
    omp_schedule: str | None = None,
    simd_width_bits: int | None = None,
    parallel: bool | None = None,
) -> Schedule:
    """Apply ISL-verified BLIS-style panel packing to ``schedule``."""
    from loopty.backends.lower import allows_contraction
    from loopty.ir.trace import accesses_in
    from loopty.schedule import IllegalCast
    from loopty.schedule.helpers import _called_at

    if not handles:
        raise ValueError("pack() names at least one array to pack")

    al = 64 if align is None else _check_positive_int(align, "align")
    ku = 4 if k_unroll is None else _check_positive_int(k_unroll, "k_unroll")
    pf = True if prefetch is None else bool(prefetch)
    omp_sched = "static" if omp_schedule is None else str(omp_schedule).strip().lower()
    if omp_sched not in _VALID_OMP_SCHEDULES:
        raise IllegalCast(
            f"pack(): omp_schedule must be one of {sorted(_VALID_OMP_SCHEDULES)}, "
            f"got {omp_schedule!r}"
        )
    par = True if parallel is None else bool(parallel)

    text = f"pack({', '.join(repr(h) for h in handles)}, tile={tile!r})"
    scope_inames = _resolve_scope_inames(schedule, scope, text)

    if not allows_contraction(schedule.term):
        raise IllegalCast(
            f"{text}: cannot apply BLIS K-blocked panel packing to an exact "
            "(non-reassociative) kernel"
        )

    written = {s.assignee.array for s in schedule.term.stmts}
    schedule._ensure_loopy()
    gemm = _detect_gemm_structure(schedule)
    entry = schedule._kernel.default_entrypoint

    new_specs: list[PanelPackSpec] = list(schedule.__dict__.get("_pack_specs", ()))
    new_facts: list[Fact] = list(schedule.__dict__.get("_pack_facts", ()))

    for handle in handles:
        arr_name = _resolve_array_name(schedule, handle, text)
        if arr_name in written:
            raise IllegalCast(
                f"{text}: cannot pack written output array {arr_name!r}; "
                "only read-only input arrays can be panel-packed"
            )
        arg = entry.arg_dict.get(arr_name)
        arg_shape = getattr(arg, "shape", None) if arg is not None else None
        if arg is None or not arg_shape or len(arg_shape) != 2:
            raise IllegalCast(
                f"{text}: panel packing requires a dense 2D array, got {arr_name!r}"
            )
        if scope_inames:
            readers = [
                s
                for s in schedule.term.stmts
                if any(a.array == arr_name for a in accesses_in(s.expr))
                and all(
                    an in schedule._layout.coords.get(s.id, ())
                    or an in schedule._reductions
                    for an in scope_inames
                )
            ]
            if not readers:
                raise IllegalCast(
                    f"{text}: scope {scope_inames!r} does not enclose "
                    f"any read of {arr_name!r}"
                )

        elem_dtype = np.dtype(arg.dtype.numpy_dtype)
        elem_bytes = elem_dtype.itemsize
        mr_def, nr_def, _ = _default_micro_tile(elem_bytes, simd_width_bits)

        if gemm is not None and arr_name == gemm.a_name:
            role, strip_axis = "A", 0
        elif gemm is not None and arr_name == gemm.b_name:
            role, strip_axis = "B", 1
        else:
            role, strip_axis = "general", 1

        macro = _resolve_tile_tuple(tile, schedule, role, mr_def, nr_def, text)

        mr_hint: int | None = None
        nr_hint: int | None = None
        if micro_tile is not None:
            if isinstance(micro_tile, int) and not isinstance(micro_tile, bool):
                strip_w = _check_positive_int(micro_tile, "micro_tile")
            elif isinstance(micro_tile, Sequence) and len(micro_tile) == 2:
                m0 = _check_positive_int(micro_tile[0], "micro_tile[0]")
                m1 = _check_positive_int(micro_tile[1], "micro_tile[1]")
                mr_hint, nr_hint = m0, m1
                strip_w = m0 if strip_axis == 0 else m1
            else:
                raise IllegalCast(
                    f"{text}: micro_tile must be an int or 2-tuple (MR, NR), "
                    f"got {micro_tile!r}"
                )
            t_span = macro[strip_axis]
            if t_span < strip_w or t_span % strip_w != 0:
                raise IllegalCast(
                    f"{text}: macro tile span {t_span} along axis {strip_axis} "
                    f"must be a positive multiple of micro-strip width {strip_w}"
                )
        else:
            default_sw = mr_def if strip_axis == 0 else nr_def
            t_span = macro[strip_axis]
            if t_span >= default_sw and t_span % default_sw == 0:
                strip_w = default_sw
            else:
                strip_w = max(
                    (
                        d
                        for d in range(1, min(default_sw, t_span) + 1)
                        if t_span % d == 0
                    ),
                    default=1,
                )

        proof = verify_panel_packing_isl(
            schedule.term.name,
            arr_name,
            macro_tile=macro,
            strip_axis=strip_axis,
            strip_width=strip_w,
            elem_bytes=elem_bytes,
            align=al,
        )
        new_facts.extend(proof.facts)

        new_specs = [s for s in new_specs if s.array != arr_name]
        new_specs.append(
            PanelPackSpec(
                array=arr_name,
                role=role,
                macro_tile=macro,
                strip_width=strip_w,
                strip_axis=strip_axis,
                scope=scope_inames,
                align=al,
                k_unroll=ku,
                prefetch=pf,
                omp_schedule=omp_sched,
                simd_width_bits=simd_width_bits,
                parallel=par,
                mr_hint=mr_hint,
                nr_hint=nr_hint,
            )
        )

    out = schedule._clone()
    out._pack_specs = tuple(new_specs)
    out._pack_facts = tuple(new_facts)
    out._steps = (
        *out._steps,
        (
            "pack",
            handles,
            {
                "tile": tile,
                "micro_tile": micro_tile,
                "scope": scope,
                "align": al,
                "k_unroll": ku,
                "prefetch": pf,
                "omp_schedule": omp_sched,
                "simd_width_bits": simd_width_bits,
                "parallel": par,
            },
        ),
    )
    out._steps_at = (*out._steps_at, _called_at())
    out._history = (*out._history, text)

    if gemm is not None and schedule.target in ("c", "c-source"):
        packed_tu = _build_blis_packed_tu(schedule, gemm, tuple(new_specs))
        out._code = packed_tu
        out._code_origin = packed_tu
        out._hoisted = None
        out._unbuildable = None
        out._unbuildable_step = None
        out._buildable_pending = None
    return out
