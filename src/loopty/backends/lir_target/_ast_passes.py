"""Post-build LIR AST cleanup passes for :mod:`loopty.backends.lir_target`."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from loopty.ir.lir import (
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBinary,
    LIRBufferSlice,
    LIRCall,
    LIRCast,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRReturn,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRVar,
    LIRWhile,
)


def _collect_referenced_names(stmts: Sequence[LIRStmt]) -> set[str]:
    """Collect all variable and buffer names referenced anywhere in ``stmts``."""
    refs: set[str] = set()

    def walk_e(expr: LIRExpr) -> None:
        if isinstance(expr, LIRVar):
            refs.add(expr.name)
        elif isinstance(expr, LIRLoad):
            refs.add(expr.buffer)
            for ix in expr.indices:
                walk_e(ix)
        elif isinstance(expr, LIRUnary):
            walk_e(expr.operand)
        elif isinstance(expr, LIRBinary):
            walk_e(expr.left)
            walk_e(expr.right)
        elif isinstance(expr, LIRSelect):
            walk_e(expr.cond)
            walk_e(expr.then_val)
            walk_e(expr.else_val)
        elif isinstance(expr, LIRCall):
            for a in expr.args:
                walk_e(a)
        elif isinstance(expr, LIRCast):
            walk_e(expr.expr)

    def walk_s(body: Sequence[LIRStmt]) -> None:
        for st in body:
            if isinstance(st, LIRAlloc):
                for s in st.shape:
                    walk_e(s)
                if st.init is not None:
                    walk_e(st.init)
            elif isinstance(st, LIRLet):
                walk_e(st.value)
            elif isinstance(st, LIRStore):
                refs.add(st.buffer)
                for ix in st.indices:
                    walk_e(ix)
                walk_e(st.value)
            elif isinstance(st, LIRAtomic):
                refs.add(st.buffer)
                for ix in st.indices:
                    walk_e(ix)
                walk_e(st.value)
            elif isinstance(st, LIRFor):
                walk_e(st.start)
                walk_e(st.stop)
                walk_e(st.step)
                walk_s(st.body)
            elif isinstance(st, LIRIf):
                walk_e(st.cond)
                walk_s(st.then_body)
                walk_s(st.else_body)
            elif isinstance(st, LIRWhile):
                walk_e(st.cond)
                if st.max_iters is not None:
                    walk_e(st.max_iters)
                walk_s(st.body)
            elif isinstance(st, LIRKernelCall):
                for a in st.args:
                    if isinstance(a, str):
                        refs.add(a)
                    elif isinstance(a, LIRBufferSlice):
                        refs.add(a.buffer)
                        walk_e(a.offset)
                        for ix in a.indices:
                            walk_e(ix)
                        for ex in a.extent:
                            walk_e(ex)
                    else:
                        walk_e(a)
            elif isinstance(st, LIRAffineRegion):
                refs.update(st.inputs)
                refs.update(st.outputs)
                refs.update(st.params)
                walk_s(st.body)
            elif isinstance(st, LIRReturn):
                if st.value is not None:
                    walk_e(st.value)

    walk_s(stmts)
    return refs


def sink_private_allocs_into_parallel_loops(
    stmts: tuple[LIRStmt, ...],
) -> tuple[LIRStmt, ...]:
    """Sink ``PRIVATE`` ``LIRAlloc``s used only inside a parallel ``LIRFor`` into it.

    In C99 + OpenMP, a local variable declared *before* ``#pragma omp parallel for``
    is shared across threads (a data race); sinking it to the start of the
    parallel loop body makes it thread-private on each worker's stack.
    """
    allocs: list[tuple[int, LIRAlloc]] = []
    for idx, st in enumerate(stmts):
        if isinstance(st, LIRAlloc) and st.address_space is AddressSpace.PRIVATE:
            allocs.append((idx, st))
    if not allocs:
        return stmts

    stmt_refs = [_collect_referenced_names((st,)) for st in stmts]
    sunk_to: dict[int, list[LIRAlloc]] = {}
    sunk_indices: set[int] = set()

    for a_idx, alloc in allocs:
        users = [
            i
            for i, refs in enumerate(stmt_refs)
            if i != a_idx and alloc.name in refs
        ]
        if len(users) != 1:
            continue
        target_idx = users[0]
        target = stmts[target_idx]
        if isinstance(target, LIRFor) and target.parallel:
            sunk_to.setdefault(target_idx, []).append(alloc)
            sunk_indices.add(a_idx)

    if not sunk_indices:
        return stmts

    out: list[LIRStmt] = []
    for idx, st in enumerate(stmts):
        if idx in sunk_indices:
            continue
        if idx in sunk_to:
            assert isinstance(st, LIRFor)
            out.append(replace(st, body=(*sunk_to[idx], *st.body)))
        else:
            out.append(st)
    return tuple(out)


def _expr_contains_call(expr: LIRExpr) -> bool:
    if isinstance(expr, LIRCall):
        return True
    if isinstance(expr, LIRUnary):
        return _expr_contains_call(expr.operand)
    if isinstance(expr, LIRBinary):
        return _expr_contains_call(expr.left) or _expr_contains_call(expr.right)
    if isinstance(expr, LIRSelect):
        return (
            _expr_contains_call(expr.cond)
            or _expr_contains_call(expr.then_val)
            or _expr_contains_call(expr.else_val)
        )
    if isinstance(expr, LIRLoad):
        return any(_expr_contains_call(ix) for ix in expr.indices)
    if isinstance(expr, LIRCast):
        return _expr_contains_call(expr.expr)
    return False


def prune_unused_pure_lets(stmts: tuple[LIRStmt, ...]) -> tuple[LIRStmt, ...]:
    """Remove dead pure ``LIRLet`` bindings (e.g. unit-trip loopy iname lets)."""
    rewritten: list[LIRStmt] = []
    for st in stmts:
        if isinstance(st, LIRFor):
            rewritten.append(replace(st, body=prune_unused_pure_lets(st.body)))
        elif isinstance(st, LIRIf):
            rewritten.append(
                replace(
                    st,
                    then_body=prune_unused_pure_lets(st.then_body),
                    else_body=(
                        prune_unused_pure_lets(st.else_body) if st.else_body else ()
                    ),
                )
            )
        elif isinstance(st, LIRWhile):
            rewritten.append(replace(st, body=prune_unused_pure_lets(st.body)))
        elif isinstance(st, LIRAffineRegion):
            rewritten.append(replace(st, body=prune_unused_pure_lets(st.body)))
        else:
            rewritten.append(st)

    live_after: set[str] = set()
    kept_rev: list[LIRStmt] = []
    for st in reversed(rewritten):
        if (
            isinstance(st, LIRLet)
            and st.name != "__return__"
            and st.name not in live_after
            and not _expr_contains_call(st.value)
        ):
            continue
        kept_rev.append(st)
        live_after.update(_collect_referenced_names((st,)))
    kept_rev.reverse()
    return tuple(kept_rev)
