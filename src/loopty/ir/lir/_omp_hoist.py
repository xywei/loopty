# SPDX-License-Identifier: MIT
"""Loop-invariant heap ``LIRAlloc`` analysis for OpenMP parallel-for hoisting."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from loopty.ir.lir.nodes import (
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRForeignCall,
    LIRIf,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRVar,
    LIRWhile,
)


def _pure_expr_vars(expr: LIRExpr) -> set[str] | None:
    """Return referenced variable names if ``expr`` is pure, else ``None``."""
    if isinstance(expr, LIRConst):
        return set()
    if isinstance(expr, LIRVar):
        return {expr.name}
    if isinstance(expr, LIRUnary):
        return _pure_expr_vars(expr.operand)
    if isinstance(expr, LIRCast):
        return _pure_expr_vars(expr.expr)
    if isinstance(expr, LIRBinary):
        lhs = _pure_expr_vars(expr.left)
        if lhs is None:
            return None
        rhs = _pure_expr_vars(expr.right)
        if rhs is None:
            return None
        return lhs | rhs
    if isinstance(expr, LIRSelect):
        cv = _pure_expr_vars(expr.cond)
        if cv is None:
            return None
        tv = _pure_expr_vars(expr.then_val)
        if tv is None:
            return None
        ev = _pure_expr_vars(expr.else_val)
        if ev is None:
            return None
        return cv | tv | ev
    # LIRLoad, LIRCall, or unknown node: conservatively non-invariant.
    if isinstance(expr, (LIRLoad, LIRCall)):
        return None
    return None


def _collect_body_defs_and_writes(
    stmts: Sequence[LIRStmt],
) -> tuple[set[str], set[str], dict[str, int]]:
    """Collect names defined/mutated anywhere in ``stmts`` and alloc name counts."""
    defined: set[str] = set()
    mutated: set[str] = set()
    alloc_counts: dict[str, int] = {}

    def walk(seq: Sequence[LIRStmt]) -> None:
        for st in seq:
            if isinstance(st, LIRAlloc):
                defined.add(st.name)
                alloc_counts[st.name] = alloc_counts.get(st.name, 0) + 1
            elif isinstance(st, LIRLet):
                defined.add(st.name)
            elif isinstance(st, LIRStore):
                mutated.add(st.buffer)
            elif isinstance(st, LIRAtomic):
                mutated.add(st.buffer)
                if st.result_var is not None:
                    defined.add(st.result_var)
            elif isinstance(st, LIRKernelCall):
                if st.result is not None:
                    defined.add(st.result)
                for a in st.args:
                    if isinstance(a, str):
                        mutated.add(a)
            elif isinstance(st, LIRForeignCall):
                if st.result is not None:
                    defined.add(st.result)
                for a in st.args:
                    if isinstance(a, str):
                        mutated.add(a)
            elif isinstance(st, LIRFor):
                defined.add(st.var)
                walk(st.body)
            elif isinstance(st, LIRIf):
                walk(st.then_body)
                walk(st.else_body)
            elif isinstance(st, LIRWhile):
                walk(st.body)
            elif isinstance(st, LIRAffineRegion):
                walk(st.body)

    walk(stmts)
    return defined, mutated, alloc_counts


def find_hoistable_omp_heap_allocs(
    loop: LIRFor,
    *,
    static_positive_prod: Callable[[Sequence[LIRExpr]], int | None],
    initial_stack_bytes: int,
    stack_threshold_bytes: int,
    stack_cumulative_limit_bytes: int,
) -> list[LIRAlloc]:
    """Find loop-invariant heap buffer ``LIRAlloc``s directly inside ``loop``.

    Such buffers can be allocated once per OpenMP thread inside an enclosing
    ``#pragma omp parallel`` block and freed once after ``#pragma omp for``,
    eliminating per-iteration ``malloc``/``free`` overhead and lock contention
    while preserving per-iteration ``init`` loops and static stack buffers.
    """
    defined, mutated, alloc_counts = _collect_body_defs_and_writes(loop.body)
    forbidden_vars = defined | mutated | {loop.var}
    sim_stack_bytes = initial_stack_bytes
    hoisted: list[LIRAlloc] = []

    def scan_direct(seq: Sequence[LIRStmt]) -> None:
        nonlocal sim_stack_bytes
        for st in seq:
            if isinstance(st, LIRAffineRegion) and st.anchor_kind == "label":
                scan_direct(st.body)
                continue
            if not (isinstance(st, LIRAlloc) and st.is_buffer):
                continue
            static_prod = static_positive_prod(st.shape)
            if static_prod is not None:
                nbytes = static_prod * st.dtype.byte_width
                if (
                    nbytes <= stack_threshold_bytes
                    and sim_stack_bytes + nbytes <= stack_cumulative_limit_bytes
                ):
                    sim_stack_bytes += nbytes
                    continue
            # Heap-allocated buffer: check name uniqueness & loop-invariant shape.
            if alloc_counts.get(st.name, 0) != 1:
                continue
            shape_vars: set[str] = set()
            invariant = True
            for dim_expr in st.shape:
                dv = _pure_expr_vars(dim_expr)
                if dv is None:
                    invariant = False
                    break
                shape_vars |= dv
            if not invariant or (shape_vars & forbidden_vars):
                continue
            hoisted.append(st)

    scan_direct(loop.body)
    return hoisted
