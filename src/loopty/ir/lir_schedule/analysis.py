# SPDX-License-Identifier: MIT
"""Scope, effect, substitution, address-space rewrite, path, and affine-form helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace

from loopty.ir.lir import (
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
    LIRBinary,
    LIRBufferSlice,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRForeignCall,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    LIRWhile,
    _eval_const_int,
)

from .types import LIRTransformError, _BlockEffects, _BufSpec


def _collect_expr_info(
    expr: LIRExpr,
    vars_read: set[str],
    bufs_read: set[str],
    loads: list[LIRLoad],
) -> None:
    if isinstance(expr, LIRVar):
        vars_read.add(expr.name)
    elif isinstance(expr, LIRUnary):
        _collect_expr_info(expr.operand, vars_read, bufs_read, loads)
    elif isinstance(expr, LIRBinary):
        _collect_expr_info(expr.left, vars_read, bufs_read, loads)
        _collect_expr_info(expr.right, vars_read, bufs_read, loads)
    elif isinstance(expr, LIRSelect):
        _collect_expr_info(expr.cond, vars_read, bufs_read, loads)
        _collect_expr_info(expr.then_val, vars_read, bufs_read, loads)
        _collect_expr_info(expr.else_val, vars_read, bufs_read, loads)
    elif isinstance(expr, LIRLoad):
        loads.append(expr)
        bufs_read.add(expr.buffer)
        for idx in expr.indices:
            _collect_expr_info(idx, vars_read, bufs_read, loads)
    elif isinstance(expr, LIRCall):
        for arg in expr.args:
            _collect_expr_info(arg, vars_read, bufs_read, loads)
    elif isinstance(expr, LIRCast):
        _collect_expr_info(expr.expr, vars_read, bufs_read, loads)


def _expr_contains_load_or_div(expr: LIRExpr) -> bool:
    """Return True if ``expr`` performs memory loads or division/modulo."""
    if isinstance(expr, LIRLoad):
        return True
    if isinstance(expr, LIRBinary):
        if expr.op in ("/", "//", "%"):
            return True
        return _expr_contains_load_or_div(expr.left) or _expr_contains_load_or_div(
            expr.right
        )
    if isinstance(expr, LIRUnary):
        return _expr_contains_load_or_div(expr.operand)
    if isinstance(expr, LIRSelect):
        return (
            _expr_contains_load_or_div(expr.cond)
            or _expr_contains_load_or_div(expr.then_val)
            or _expr_contains_load_or_div(expr.else_val)
        )
    if isinstance(expr, LIRCall):
        return any(_expr_contains_load_or_div(a) for a in expr.args)
    if isinstance(expr, LIRCast):
        return _expr_contains_load_or_div(expr.expr)
    return False


def _expr_vars_and_bufs(expr: LIRExpr) -> tuple[set[str], set[str]]:
    vs: set[str] = set()
    bs: set[str] = set()
    _collect_expr_info(expr, vs, bs, [])
    return vs, bs


def _analyze_effects(stmts: Sequence[LIRStmt]) -> _BlockEffects:
    """Compute sound read/write/local-def effects for a sequence of LIRStmts."""
    vars_read: set[str] = set()
    vars_defined: set[str] = set()
    bufs_read: set[str] = set()
    bufs_written: set[str] = set()
    outer_scalar_writes: set[str] = set()
    local_bufs: set[str] = set()
    local_scalar_allocs: set[str] = set()
    loads: list[LIRLoad] = []
    stores: list[LIRStore] = []
    atomics: list[LIRAtomic] = []
    calls: list[LIRKernelCall] = []
    foreign_calls: list[LIRForeignCall] = []
    has_barrier = False
    has_while = False
    loop_vars: list[str] = []

    def _walk(
        block: Sequence[LIRStmt],
        bound_vars: set[str],
        bound_bufs: set[str],
        bound_scalars: set[str],
        *,
        is_top: bool,
    ) -> None:
        nonlocal has_barrier, has_while
        lvars = set(bound_vars)
        lbufs = set(bound_bufs)
        lscalars = set(bound_scalars)

        for stmt in block:
            if isinstance(stmt, LIRAlloc):
                ev: set[str] = set()
                eb: set[str] = set()
                el: list[LIRLoad] = []
                for dim in stmt.shape:
                    _collect_expr_info(dim, ev, eb, el)
                if stmt.init is not None:
                    _collect_expr_info(stmt.init, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                lbufs.add(stmt.name)
                if stmt.is_buffer:
                    if is_top:
                        local_bufs.add(stmt.name)
                else:
                    lvars.add(stmt.name)
                    lscalars.add(stmt.name)
                    if is_top:
                        local_scalar_allocs.add(stmt.name)
                        vars_defined.add(stmt.name)

            elif isinstance(stmt, LIRLet):
                ev, eb, el = set(), set(), []
                _collect_expr_info(stmt.value, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                lvars.add(stmt.name)
                if is_top:
                    vars_defined.add(stmt.name)

            elif isinstance(stmt, LIRStore):
                ev, eb, el = set(), set(), []
                for idx in stmt.indices:
                    _collect_expr_info(idx, ev, eb, el)
                _collect_expr_info(stmt.value, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                if not stmt.indices:
                    if stmt.buffer not in lscalars:
                        outer_scalar_writes.add(stmt.buffer)
                        if stmt.op is not None:
                            vars_read.add(stmt.buffer)
                        stores.append(stmt)
                else:
                    if stmt.buffer not in lbufs:
                        bufs_written.add(stmt.buffer)
                        if stmt.op is not None:
                            bufs_read.add(stmt.buffer)
                        stores.append(stmt)

            elif isinstance(stmt, LIRAtomic):
                ev, eb, el = set(), set(), []
                for idx in stmt.indices:
                    _collect_expr_info(idx, ev, eb, el)
                _collect_expr_info(stmt.value, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                if stmt.buffer not in lbufs:
                    bufs_written.add(stmt.buffer)
                    bufs_read.add(stmt.buffer)
                    atomics.append(stmt)
                if stmt.result_var is not None:
                    lvars.add(stmt.result_var)
                    if is_top:
                        vars_defined.add(stmt.result_var)

            elif isinstance(stmt, LIRFor):
                if stmt.var not in loop_vars:
                    loop_vars.append(stmt.var)
                ev, eb, el = set(), set(), []
                _collect_expr_info(stmt.start, ev, eb, el)
                _collect_expr_info(stmt.stop, ev, eb, el)
                _collect_expr_info(stmt.step, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                _walk(
                    stmt.body,
                    lvars | {stmt.var},
                    lbufs,
                    lscalars,
                    is_top=False,
                )

            elif isinstance(stmt, LIRWhile):
                has_while = True
                ev, eb, el = set(), set(), []
                _collect_expr_info(stmt.cond, ev, eb, el)
                if stmt.max_iters is not None:
                    _collect_expr_info(stmt.max_iters, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                _walk(stmt.body, lvars, lbufs, lscalars, is_top=False)

            elif isinstance(stmt, LIRIf):
                ev, eb, el = set(), set(), []
                _collect_expr_info(stmt.cond, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                _walk(stmt.then_body, lvars, lbufs, lscalars, is_top=False)
                if stmt.else_body:
                    _walk(stmt.else_body, lvars, lbufs, lscalars, is_top=False)

            elif isinstance(stmt, LIRKernelCall):
                calls.append(stmt)
                ev, eb, el = set(), set(), []
                for arg in stmt.args:
                    if isinstance(arg, str):
                        if arg not in lbufs and arg not in lvars:
                            bufs_read.add(arg)
                            bufs_written.add(arg)
                    else:
                        _collect_expr_info(arg, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                if stmt.result is not None:
                    lvars.add(stmt.result)
                    if is_top:
                        vars_defined.add(stmt.result)

            elif isinstance(stmt, LIRForeignCall):
                foreign_calls.append(stmt)
                ev, eb, el = set(), set(), []
                for fparam, arg in zip(stmt.spec.params, stmt.args, strict=False):
                    if fparam.is_buffer:
                        bname: str | None = None
                        if isinstance(arg, str):
                            bname = arg
                        elif isinstance(arg, LIRBufferSlice):
                            bname = arg.buffer
                            _collect_expr_info(arg.offset, ev, eb, el)
                            for ix in arg.indices:
                                _collect_expr_info(ix, ev, eb, el)
                            for ex in arg.extent:
                                _collect_expr_info(ex, ev, eb, el)
                        if bname is not None and bname not in lbufs:
                            if fparam.is_read:
                                bufs_read.add(bname)
                            if fparam.is_written:
                                bufs_written.add(bname)
                    elif not isinstance(arg, (str, bytes, LIRBufferSlice)):
                        _collect_expr_info(arg, ev, eb, el)
                vars_read.update(ev - lvars)
                bufs_read.update(eb - lbufs)
                loads.extend(ld for ld in el if ld.buffer not in lbufs)
                if stmt.result is not None:
                    lvars.add(stmt.result)
                    if is_top:
                        vars_defined.add(stmt.result)

            elif isinstance(stmt, LIRAffineRegion):
                _walk(
                    stmt.body,
                    lvars,
                    lbufs,
                    lscalars,
                    is_top=(stmt.anchor_kind == "label" and is_top),
                )

            elif isinstance(stmt, LIRBarrier):
                has_barrier = True

    _walk(stmts, set(), set(), set(), is_top=True)
    return _BlockEffects(
        vars_read=vars_read,
        vars_defined=vars_defined,
        bufs_read=bufs_read,
        bufs_written=bufs_written,
        outer_scalar_writes=outer_scalar_writes,
        local_bufs=local_bufs,
        local_scalar_allocs=local_scalar_allocs,
        loads=loads,
        stores=stores,
        atomics=atomics,
        calls=calls,
        has_barrier=has_barrier,
        has_while=has_while,
        loop_vars=loop_vars,
        foreign_calls=foreign_calls,
    )


def _subst_expr(expr: LIRExpr, subst: Mapping[str, LIRExpr]) -> LIRExpr:
    if isinstance(expr, LIRConst):
        return expr
    if isinstance(expr, LIRVar):
        return subst.get(expr.name, expr)
    if isinstance(expr, LIRUnary):
        return LIRUnary(expr.op, _subst_expr(expr.operand, subst), expr.dtype)
    if isinstance(expr, LIRBinary):
        return LIRBinary(
            expr.op,
            _subst_expr(expr.left, subst),
            _subst_expr(expr.right, subst),
            expr.dtype,
        )
    if isinstance(expr, LIRSelect):
        return LIRSelect(
            _subst_expr(expr.cond, subst),
            _subst_expr(expr.then_val, subst),
            _subst_expr(expr.else_val, subst),
            expr.dtype,
        )
    if isinstance(expr, LIRLoad):
        return LIRLoad(
            expr.buffer,
            tuple(_subst_expr(i, subst) for i in expr.indices),
            expr.dtype,
            expr.address_space,
        )
    if isinstance(expr, LIRCall):
        return LIRCall(
            expr.func,
            tuple(_subst_expr(a, subst) for a in expr.args),
            expr.dtype,
        )
    if isinstance(expr, LIRCast):
        return LIRCast(_subst_expr(expr.expr, subst), expr.dtype)
    return expr


def _subst_stmts(
    stmts: Sequence[LIRStmt], subst: Mapping[str, LIRExpr]
) -> tuple[LIRStmt, ...]:
    out: list[LIRStmt] = []
    active = dict(subst)
    for s in stmts:
        if isinstance(s, LIRAlloc):
            out.append(
                LIRAlloc(
                    name=s.name,
                    dtype=s.dtype,
                    shape=tuple(_subst_expr(d, active) for d in s.shape),
                    address_space=s.address_space,
                    init=None if s.init is None else _subst_expr(s.init, active),
                )
            )
            active.pop(s.name, None)
        elif isinstance(s, LIRLet):
            out.append(
                LIRLet(
                    name=s.name,
                    value=_subst_expr(s.value, active),
                    dtype=s.dtype,
                )
            )
            active.pop(s.name, None)
        elif isinstance(s, LIRStore):
            out.append(
                LIRStore(
                    buffer=s.buffer,
                    indices=tuple(_subst_expr(i, active) for i in s.indices),
                    value=_subst_expr(s.value, active),
                    address_space=s.address_space,
                    op=s.op,
                )
            )
        elif isinstance(s, LIRAtomic):
            out.append(
                LIRAtomic(
                    op=s.op,
                    buffer=s.buffer,
                    indices=tuple(_subst_expr(i, active) for i in s.indices),
                    value=_subst_expr(s.value, active),
                    address_space=s.address_space,
                    result_var=s.result_var,
                )
            )
            if s.result_var:
                active.pop(s.result_var, None)
        elif isinstance(s, LIRFor):
            inner_active = {k: v for k, v in active.items() if k != s.var}
            out.append(
                LIRFor(
                    var=s.var,
                    start=_subst_expr(s.start, active),
                    stop=_subst_expr(s.stop, active),
                    step=_subst_expr(s.step, active),
                    body=_subst_stmts(s.body, inner_active),
                    parallel=s.parallel,
                    unroll=s.unroll,
                    vector_lanes=s.vector_lanes,
                )
            )
        elif isinstance(s, LIRWhile):
            out.append(
                LIRWhile(
                    cond=_subst_expr(s.cond, active),
                    body=_subst_stmts(s.body, active),
                    max_iters=(
                        None
                        if s.max_iters is None
                        else _subst_expr(s.max_iters, active)
                    ),
                    name=s.name,
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRIf):
            out.append(
                LIRIf(
                    cond=_subst_expr(s.cond, active),
                    then_body=_subst_stmts(s.then_body, active),
                    else_body=_subst_stmts(s.else_body, active),
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRKernelCall):
            new_args = tuple(
                a if isinstance(a, str) else _subst_expr(a, active) for a in s.args
            )
            out.append(
                LIRKernelCall(
                    callee=s.callee,
                    args=new_args,
                    result=s.result,
                    result_dtype=s.result_dtype,
                    is_outlined_region=s.is_outlined_region,
                )
            )
            if s.result:
                active.pop(s.result, None)
        elif isinstance(s, LIRForeignCall):
            new_fargs = []
            for a in s.args:
                if isinstance(a, (str, bytes)):
                    new_fargs.append(a)
                elif isinstance(a, LIRBufferSlice):
                    new_fargs.append(
                        LIRBufferSlice(
                            buffer=a.buffer,
                            offset=_subst_expr(a.offset, active),
                            indices=tuple(_subst_expr(i, active) for i in a.indices),
                            extent=tuple(_subst_expr(e, active) for e in a.extent),
                        )
                    )
                else:
                    new_fargs.append(_subst_expr(a, active))
            out.append(
                LIRForeignCall(
                    spec=s.spec,
                    args=tuple(new_fargs),
                    result=s.result,
                    result_dtype=s.result_dtype,
                    reads=s.reads,
                    writes=s.writes,
                    thread_safe=s.thread_safe,
                    pure=s.pure,
                )
            )
            if s.result:
                active.pop(s.result, None)
        elif isinstance(s, LIRAffineRegion):
            new_body = _subst_stmts(s.body, active)
            # Recompute params if any substituted variable disappeared/appeared.
            new_params = list(s.params)
            for k, repl in active.items():
                if k in new_params:
                    new_params.remove(k)
                    rv, _ = _expr_vars_and_bufs(repl)
                    for nm in sorted(rv):
                        if nm not in new_params:
                            new_params.append(nm)
            out.append(
                LIRAffineRegion(
                    name=s.name,
                    body=new_body,
                    inputs=s.inputs,
                    outputs=s.outputs,
                    params=tuple(new_params),
                )
            )
        else:
            out.append(s)
    return tuple(out)


def _rewrite_addr_spaces_expr(
    expr: LIRExpr,
    spaces: Mapping[str, AddressSpace],
) -> LIRExpr:
    if isinstance(expr, (LIRConst, LIRVar)):
        return expr
    if isinstance(expr, LIRUnary):
        return LIRUnary(
            expr.op, _rewrite_addr_spaces_expr(expr.operand, spaces), expr.dtype
        )
    if isinstance(expr, LIRBinary):
        return LIRBinary(
            expr.op,
            _rewrite_addr_spaces_expr(expr.left, spaces),
            _rewrite_addr_spaces_expr(expr.right, spaces),
            expr.dtype,
        )
    if isinstance(expr, LIRSelect):
        return LIRSelect(
            _rewrite_addr_spaces_expr(expr.cond, spaces),
            _rewrite_addr_spaces_expr(expr.then_val, spaces),
            _rewrite_addr_spaces_expr(expr.else_val, spaces),
            expr.dtype,
        )
    if isinstance(expr, LIRLoad):
        return LIRLoad(
            expr.buffer,
            tuple(_rewrite_addr_spaces_expr(i, spaces) for i in expr.indices),
            expr.dtype,
            spaces.get(expr.buffer, expr.address_space),
        )
    if isinstance(expr, LIRCall):
        return LIRCall(
            expr.func,
            tuple(_rewrite_addr_spaces_expr(a, spaces) for a in expr.args),
            expr.dtype,
        )
    if isinstance(expr, LIRCast):
        return LIRCast(_rewrite_addr_spaces_expr(expr.expr, spaces), expr.dtype)
    return expr


def _rewrite_addr_spaces_stmts(
    stmts: Sequence[LIRStmt],
    spaces: Mapping[str, AddressSpace],
) -> tuple[LIRStmt, ...]:
    out: list[LIRStmt] = []
    for s in stmts:
        if isinstance(s, LIRAlloc):
            out.append(
                LIRAlloc(
                    name=s.name,
                    dtype=s.dtype,
                    shape=tuple(_rewrite_addr_spaces_expr(d, spaces) for d in s.shape),
                    address_space=s.address_space,
                    init=(
                        None
                        if s.init is None
                        else _rewrite_addr_spaces_expr(s.init, spaces)
                    ),
                )
            )
        elif isinstance(s, LIRLet):
            out.append(
                LIRLet(
                    name=s.name,
                    value=_rewrite_addr_spaces_expr(s.value, spaces),
                    dtype=s.dtype,
                )
            )
        elif isinstance(s, LIRStore):
            new_space = (
                spaces.get(s.buffer, s.address_space) if s.indices else s.address_space
            )
            out.append(
                LIRStore(
                    buffer=s.buffer,
                    indices=tuple(
                        _rewrite_addr_spaces_expr(i, spaces) for i in s.indices
                    ),
                    value=_rewrite_addr_spaces_expr(s.value, spaces),
                    address_space=new_space,
                    op=s.op,
                )
            )
        elif isinstance(s, LIRFor):
            out.append(
                LIRFor(
                    var=s.var,
                    start=_rewrite_addr_spaces_expr(s.start, spaces),
                    stop=_rewrite_addr_spaces_expr(s.stop, spaces),
                    step=_rewrite_addr_spaces_expr(s.step, spaces),
                    body=_rewrite_addr_spaces_stmts(s.body, spaces),
                    parallel=s.parallel,
                    unroll=s.unroll,
                    vector_lanes=s.vector_lanes,
                )
            )
        elif isinstance(s, LIRWhile):
            out.append(
                LIRWhile(
                    cond=_rewrite_addr_spaces_expr(s.cond, spaces),
                    body=_rewrite_addr_spaces_stmts(s.body, spaces),
                    max_iters=(
                        None
                        if s.max_iters is None
                        else _rewrite_addr_spaces_expr(s.max_iters, spaces)
                    ),
                    name=s.name,
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRIf):
            out.append(
                LIRIf(
                    cond=_rewrite_addr_spaces_expr(s.cond, spaces),
                    then_body=_rewrite_addr_spaces_stmts(s.then_body, spaces),
                    else_body=_rewrite_addr_spaces_stmts(s.else_body, spaces),
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRForeignCall):
            new_fargs_sp = []
            for a in s.args:
                if isinstance(a, (str, bytes)):
                    new_fargs_sp.append(a)
                elif isinstance(a, LIRBufferSlice):
                    new_fargs_sp.append(
                        LIRBufferSlice(
                            buffer=a.buffer,
                            offset=_rewrite_addr_spaces_expr(a.offset, spaces),
                            indices=tuple(
                                _rewrite_addr_spaces_expr(i, spaces) for i in a.indices
                            ),
                            extent=tuple(
                                _rewrite_addr_spaces_expr(e, spaces) for e in a.extent
                            ),
                        )
                    )
                else:
                    new_fargs_sp.append(_rewrite_addr_spaces_expr(a, spaces))
            out.append(
                LIRForeignCall(
                    spec=s.spec,
                    args=tuple(new_fargs_sp),
                    result=s.result,
                    result_dtype=s.result_dtype,
                    reads=s.reads,
                    writes=s.writes,
                    thread_safe=s.thread_safe,
                    pure=s.pure,
                )
            )
        elif isinstance(s, LIRAffineRegion):
            out.append(
                LIRAffineRegion(
                    name=s.name,
                    body=_rewrite_addr_spaces_stmts(s.body, spaces),
                    inputs=s.inputs,
                    outputs=s.outputs,
                    params=s.params,
                )
            )
        else:
            out.append(s)
    return tuple(out)


def _collect_scope_at_path(
    kernel: LIRKernel,
    path: tuple[int | str, ...],
    stmt_idx: int,
) -> tuple[dict[str, LIRType], dict[str, _BufSpec]]:
    """Reconstruct exact in-scope scalar vars and buffers at ``(path, stmt_idx)``."""
    vars_scope: dict[str, LIRType] = {}
    bufs_scope: dict[str, _BufSpec] = {}
    for p in kernel.params:
        if p.is_buffer:
            bufs_scope[p.name] = _BufSpec(
                name=p.name,
                dtype=p.dtype,
                shape=p.shape,
                address_space=p.address_space,
                readonly=p.readonly or p.address_space is AddressSpace.CONSTANT,
            )
        else:
            vars_scope[p.name] = p.dtype

    def _register_prefix(block: Sequence[LIRStmt], stop: int) -> None:
        for s in block[:stop]:
            if isinstance(s, LIRAlloc):
                bufs_scope[s.name] = _BufSpec(
                    name=s.name,
                    dtype=s.dtype,
                    shape=s.shape,
                    address_space=s.address_space,
                    readonly=False,
                    is_scalar_alloc=not s.is_buffer,
                )
                if not s.is_buffer:
                    vars_scope[s.name] = s.dtype
            elif isinstance(s, LIRLet):
                vars_scope[s.name] = s.resolved_dtype
            elif isinstance(s, LIRAtomic) and s.result_var is not None:
                info = bufs_scope.get(s.buffer)
                vars_scope[s.result_var] = info.dtype if info else s.value.dtype
            elif isinstance(s, LIRKernelCall) and s.result is not None:
                if s.result_dtype is not None:
                    vars_scope[s.result] = s.result_dtype
            elif isinstance(s, LIRForeignCall) and s.result is not None:
                rdt = s.result_dtype or s.spec.return_type
                if rdt is not None:
                    vars_scope[s.result] = rdt

    cur: Sequence[LIRStmt] = kernel.body
    k = 0
    while k < len(path):
        idx = path[k]
        branch = path[k + 1]
        assert isinstance(idx, int) and isinstance(branch, str)
        _register_prefix(cur, idx)
        node = cur[idx]
        if branch == "for":
            assert isinstance(node, LIRFor)
            vars_scope[node.var] = node.start.dtype if node.start.dtype.is_int else I64
            cur = node.body
        elif branch == "while":
            assert isinstance(node, LIRWhile)
            cur = node.body
        elif branch == "then":
            assert isinstance(node, LIRIf)
            cur = node.then_body
        elif branch == "else":
            assert isinstance(node, LIRIf)
            cur = node.else_body
        elif branch == "region":
            assert isinstance(node, LIRAffineRegion)
            cur = node.body
        else:
            raise ValueError(f"Unknown AST branch {branch!r}")
        k += 2

    _register_prefix(cur, stmt_idx)
    return vars_scope, bufs_scope


def _replace_slice_at_path(
    stmts: tuple[LIRStmt, ...],
    path: tuple[int | str, ...],
    stmt_slice: tuple[int, int],
    replacement: Sequence[LIRStmt],
) -> tuple[LIRStmt, ...]:
    """Replace ``stmts[start:stop]`` at ``path`` with zero or more statements."""
    if not path:
        start, stop = stmt_slice
        return (*stmts[:start], *replacement, *stmts[stop:])

    idx = path[0]
    branch = path[1]
    rest = path[2:]
    assert isinstance(idx, int) and isinstance(branch, str)
    node = stmts[idx]

    if branch == "for":
        assert isinstance(node, LIRFor)
        new_node: LIRStmt = replace(
            node, body=_replace_slice_at_path(node.body, rest, stmt_slice, replacement)
        )
    elif branch == "while":
        assert isinstance(node, LIRWhile)
        new_node = replace(
            node, body=_replace_slice_at_path(node.body, rest, stmt_slice, replacement)
        )
    elif branch == "then":
        assert isinstance(node, LIRIf)
        new_node = replace(
            node,
            then_body=_replace_slice_at_path(
                node.then_body, rest, stmt_slice, replacement
            ),
        )
    elif branch == "else":
        assert isinstance(node, LIRIf)
        new_node = replace(
            node,
            else_body=_replace_slice_at_path(
                node.else_body, rest, stmt_slice, replacement
            ),
        )
    elif branch == "region":
        assert isinstance(node, LIRAffineRegion)
        new_node = replace(
            node,
            body=_replace_slice_at_path(node.body, rest, stmt_slice, replacement),
        )
    else:
        raise ValueError(f"Unknown AST branch {branch!r}")

    return (*stmts[:idx], new_node, *stmts[idx + 1 :])


def _collect_all_names(kernel: LIRKernel) -> set[str]:
    names = {p.name for p in kernel.params}

    def _walk(block: Sequence[LIRStmt]) -> None:
        for s in block:
            if isinstance(s, (LIRAlloc, LIRLet)):
                names.add(s.name)
            elif isinstance(s, LIRFor):
                names.add(s.var)
                _walk(s.body)
            elif isinstance(s, LIRWhile):
                if s.name:
                    names.add(s.name)
                _walk(s.body)
            elif isinstance(s, LIRIf):
                _walk(s.then_body)
                _walk(s.else_body)
            elif isinstance(s, LIRAffineRegion):
                names.add(s.name)
                _walk(s.body)
            elif isinstance(s, LIRAtomic) and s.result_var:
                names.add(s.result_var)
            elif isinstance(s, (LIRKernelCall, LIRForeignCall)) and s.result:
                names.add(s.result)

    _walk(kernel.body)
    return names


def _fresh_name(stem: str, used: set[str]) -> str:
    if stem not in used:
        used.add(stem)
        return stem
    k = 0
    while f"{stem}_{k}" in used:
        k += 1
    cand = f"{stem}_{k}"
    used.add(cand)
    return cand


def _find_loops(
    kernel: LIRKernel,
    target: str,
    *,
    allow_while: bool = False,
) -> list[tuple[tuple[int | str, ...], int, LIRFor | LIRWhile, tuple[str, ...]]]:
    """Locate loop(s) matching ``target`` (name or dot-qualified nesting path)."""
    matches: list[
        tuple[tuple[int | str, ...], int, LIRFor | LIRWhile, tuple[str, ...]]
    ] = []
    want_parts = tuple(target.split("."))

    def _walk(
        block: Sequence[LIRStmt],
        path: tuple[int | str, ...],
        enclosing: tuple[str, ...],
    ) -> None:
        for idx, stmt in enumerate(block):
            if isinstance(stmt, LIRFor):
                chain = (*enclosing, stmt.var)
                if (len(want_parts) == 1 and stmt.var == target) or (
                    len(want_parts) > 1 and chain[-len(want_parts) :] == want_parts
                ):
                    matches.append((path, idx, stmt, enclosing))
                _walk(stmt.body, (*path, idx, "for"), chain)
            elif isinstance(stmt, LIRWhile):
                wname = stmt.name or ""
                chain = (*enclosing, wname) if wname else enclosing
                if allow_while and wname:
                    if (len(want_parts) == 1 and wname == target) or (
                        len(want_parts) > 1 and chain[-len(want_parts) :] == want_parts
                    ):
                        matches.append((path, idx, stmt, enclosing))
                _walk(stmt.body, (*path, idx, "while"), chain)
            elif isinstance(stmt, LIRIf):
                _walk(stmt.then_body, (*path, idx, "then"), enclosing)
                if stmt.else_body:
                    _walk(stmt.else_body, (*path, idx, "else"), enclosing)
            elif isinstance(stmt, LIRAffineRegion):
                _walk(stmt.body, (*path, idx, "region"), enclosing)

    _walk(kernel.body, (), ())
    return matches


def _resolve_single_loop(
    kernel: LIRKernel,
    target: str,
    *,
    allow_while: bool = False,
    transform_name: str,
) -> tuple[tuple[int | str, ...], int, LIRFor | LIRWhile]:
    matches = _find_loops(kernel, target, allow_while=allow_while)
    if not matches:
        kind = "LIRFor/LIRWhile" if allow_while else "LIRFor"
        raise LIRTransformError(
            f"{transform_name}: no {kind} loop matching {target!r} found in "
            f"kernel {kernel.name!r}"
        )
    if len(matches) > 1:
        # Prefer loops outside already-explicit regions only if uniquely disambiguated;
        # otherwise refuse loudly with full dot-paths.
        paths_desc = [
            ".".join(
                (*enc, node.var if isinstance(node, LIRFor) else (node.name or ""))
            )
            for _, _, node, enc in matches
        ]
        raise LIRTransformError(
            f"{transform_name}: loop name {target!r} is ambiguous in kernel "
            f"{kernel.name!r}; matches: {paths_desc}. Disambiguate with a "
            f"dot-qualified path such as {paths_desc[0]!r}."
        )
    path, idx, node, _ = matches[0]
    return path, idx, node


# ---------------------------------------------------------------------------
# Affine Injective Form Helper (for parallelize_disjoint)
# ---------------------------------------------------------------------------


def _affine_coeff_in_var(
    expr: LIRExpr,
    var: str,
    invariant_vars: set[str],
) -> tuple[int, bool] | None:
    """Return ``(a, True)`` if ``expr == a * var + c`` with ``c`` invariant.

    Returns ``None`` if ``expr`` contains non-affine ops, loads, or non-invariant vars.
    """
    if isinstance(expr, LIRConst):
        if expr.dtype.is_int and not isinstance(expr.value, bool):
            return (0, True)
        return None
    if isinstance(expr, LIRVar):
        if expr.name == var:
            return (1, True)
        if expr.name in invariant_vars:
            return (0, True)
        return None
    if isinstance(expr, LIRUnary) and expr.op == "-":
        inner = _affine_coeff_in_var(expr.operand, var, invariant_vars)
        return None if inner is None else (-inner[0], True)
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _affine_coeff_in_var(expr.expr, var, invariant_vars)
    if isinstance(expr, LIRBinary) and expr.dtype.is_int:
        if expr.op == "+":
            lc = _affine_coeff_in_var(expr.left, var, invariant_vars)
            rc = _affine_coeff_in_var(expr.right, var, invariant_vars)
            if lc is None or rc is None:
                return None
            return (lc[0] + rc[0], True)
        if expr.op == "-":
            lc = _affine_coeff_in_var(expr.left, var, invariant_vars)
            rc = _affine_coeff_in_var(expr.right, var, invariant_vars)
            if lc is None or rc is None:
                return None
            return (lc[0] - rc[0], True)
        if expr.op == "*":
            lconst = _eval_const_int(expr.left)
            rconst = _eval_const_int(expr.right)
            if lconst is not None:
                rc = _affine_coeff_in_var(expr.right, var, invariant_vars)
                return None if rc is None else (lconst * rc[0], True)
            if rconst is not None:
                lc = _affine_coeff_in_var(expr.left, var, invariant_vars)
                return None if lc is None else (lc[0] * rconst, True)
            return None
    return None


def _expr_linear_form(
    expr: LIRExpr,
    var: str,
    invariant_vars: set[str],
) -> tuple[int, LIRExpr] | None:
    """Return ``(coeff, offset_expr)`` if ``expr == coeff * var + offset_expr``."""
    res = _affine_coeff_in_var(expr, var, invariant_vars)
    if res is None:
        return None
    coeff = res[0]
    offset = _subst_expr(expr, {var: LIRConst(0, I64)})
    return (coeff, offset)


def _normalize_zero_offset(expr: LIRExpr) -> LIRExpr:
    """Simplify trivial ``0 + x``, ``x + 0``, ``x - 0``, ``c * 0`` forms."""
    c = _eval_const_int(expr)
    if c is not None:
        return LIRConst(c, expr.dtype)
    if isinstance(expr, LIRBinary):
        left = _normalize_zero_offset(expr.left)
        right = _normalize_zero_offset(expr.right)
        lc = _eval_const_int(left)
        rc = _eval_const_int(right)
        if expr.op == "+":
            if lc == 0:
                return right
            if rc == 0:
                return left
        elif expr.op == "-":
            if rc == 0:
                return left
        elif expr.op == "*":
            if lc == 0 or rc == 0:
                return LIRConst(0, expr.dtype)
            if lc == 1:
                return right
            if rc == 1:
                return left
        return LIRBinary(expr.op, left, right, expr.dtype)
    return expr

