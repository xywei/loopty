# SPDX-License-Identifier: MIT
"""Shape restoration and access-rank helpers for ``loopy -> LIRTarget`` lowering."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from loopty.ir.lir import (
    LIRAffineRegion,
    LIRAtomic,
    LIRBinary,
    LIRBufferSlice,
    LIRCall,
    LIRCast,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRReturn,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRWhile,
)

__all__ = [
    "buffer_access_ranks",
    "restore_c_contiguous_loopy_arg",
]


def restore_c_contiguous_loopy_arg(
    arg: Any,
    ptyp: Any,
    *,
    sched_layouts: Mapping[str, Any],
    i64_lp: Any,
    existing_arg_names: set[str],
    term_axis_to_lir: Callable[[Any], LIRExpr],
    collect_lir_vars: Callable[[LIRExpr], list[str]],
) -> tuple[Any, list[Any]] | None:
    """Restore known C-contiguous ``shape`` & ``auto`` strides on a loopy ArrayArg.

    Returns ``(updated_arg, extra_value_args)`` when ``arg`` has an unknown or
    incomplete shape (e.g. indirectly indexed ``pw[bs, pre, k, post]`` or an
    assumed-bound slice) and its concrete strides already match row-major C
    order, or ``None`` if ``arg`` needs no change or is non-C-contiguous.
    """
    from loopy.kernel.array import FixedStrideArrayDimTag
    from loopy.kernel.data import ValueArg, auto
    from pymbolic import expand as _pym_expand

    from loopty.backends.lir_target.expr_mapper import is_standard_c_contiguous
    from loopty.ir.expr import loopty_to_pymbolic
    from loopty.ir.term import ArrType

    cur_shape = getattr(arg, "shape", None)
    if not (
        isinstance(ptyp, ArrType)
        and not any(ptyp.ragged)
        and ptyp.domain is None
        and ptyp.layout is None
        and arg.name not in sched_layouts
        and not getattr(arg, "base_storage", None)
        and getattr(arg, "offset", 0) in (0, None, "")
        and len(ptyp.axes) > 0
        and (
            not isinstance(cur_shape, tuple)
            or len(cur_shape) != len(ptyp.axes)
            or any(d is None or d is auto for d in cur_shape)
        )
    ):
        return None

    try:
        pym_shape = tuple(loopty_to_pymbolic(ax) for ax in ptyp.axes)
        dtags = getattr(arg, "dim_tags", None)
        if not (
            isinstance(dtags, tuple)
            and len(dtags) == len(pym_shape)
            and all(isinstance(dt, FixedStrideArrayDimTag) for dt in dtags)
        ):
            return None
        c_strides: list[Any] = []
        running: Any = 1
        for dim, dt in reversed(list(zip(pym_shape, dtags, strict=True))):
            if dt.stride is not auto and _pym_expand(dt.stride - running) != 0:
                return None
            c_strides.append(running)
            running = _pym_expand(running * dim)
        c_strides.reverse()
        new_dtags = tuple(FixedStrideArrayDimTag(stride=s) for s in c_strides)
        cand = arg.copy(shape=pym_shape, dim_tags=new_dtags)
    except Exception:  # noqa: BLE001
        return None

    if not is_standard_c_contiguous(cand):
        return None

    extra_value_args: list[Any] = []
    for ax in ptyp.axes:
        try:
            lir_ax = term_axis_to_lir(ax)
        except Exception:  # noqa: BLE001
            continue
        for vname in collect_lir_vars(lir_ax):
            if vname not in existing_arg_names:
                existing_arg_names.add(vname)
                extra_value_args.append(ValueArg(vname, dtype=i64_lp))
    return cand, extra_value_args


def buffer_access_ranks(kernel: LIRKernel) -> dict[str, set[int]]:
    """Collect the index tuple lengths observed for each buffer in ``kernel.body``."""
    ranks: dict[str, set[int]] = {}

    def walk_expr(expr: LIRExpr) -> None:
        if isinstance(expr, LIRLoad):
            ranks.setdefault(expr.buffer, set()).add(len(expr.indices))
            for ix in expr.indices:
                walk_expr(ix)
        elif isinstance(expr, LIRUnary):
            walk_expr(expr.operand)
        elif isinstance(expr, LIRBinary):
            walk_expr(expr.left)
            walk_expr(expr.right)
        elif isinstance(expr, LIRSelect):
            walk_expr(expr.cond)
            walk_expr(expr.then_val)
            walk_expr(expr.else_val)
        elif isinstance(expr, LIRCall):
            for a in expr.args:
                walk_expr(a)
        elif isinstance(expr, LIRCast):
            walk_expr(expr.expr)

    def walk_stmts(stmts: Sequence[LIRStmt]) -> None:
        for st in stmts:
            if isinstance(st, (LIRStore, LIRAtomic)):
                ranks.setdefault(st.buffer, set()).add(len(st.indices))
                for ix in st.indices:
                    walk_expr(ix)
                walk_expr(st.value)
            elif isinstance(st, LIRLet):
                walk_expr(st.value)
            elif isinstance(st, LIRFor):
                walk_expr(st.start)
                walk_expr(st.stop)
                walk_expr(st.step)
                walk_stmts(st.body)
            elif isinstance(st, LIRWhile):
                walk_expr(st.cond)
                walk_stmts(st.body)
            elif isinstance(st, LIRIf):
                walk_expr(st.cond)
                walk_stmts(st.then_body)
                walk_stmts(st.else_body)
            elif isinstance(st, LIRAffineRegion):
                walk_stmts(st.body)
            elif isinstance(st, LIRKernelCall):
                for a in st.args:
                    if isinstance(a, LIRBufferSlice):
                        walk_expr(a.offset)
                        for ix in a.indices:
                            walk_expr(ix)
                        for ex in a.extent:
                            walk_expr(ex)
                    elif not isinstance(a, str):
                        walk_expr(a)
            elif isinstance(st, LIRReturn) and st.value is not None:
                walk_expr(st.value)

    walk_stmts(kernel.body)
    return ranks
