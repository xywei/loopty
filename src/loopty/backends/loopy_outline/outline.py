# SPDX-License-Identifier: MIT
"""Affine-region outlining into standalone LIR sub-kernels and call sites."""

from __future__ import annotations

from collections.abc import (
    Mapping,
    Sequence,
)

from loopty.ir.lir import (
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    LIRWhile,
    verify_lir,
)

from .discover import find_affine_regions
from .types import (
    AffineRegionCandidate,
    OutlinedLIRProgram,
    OutlinedRegion,
    _BufferSpec,
)


def _collect_scope_at_path(
    lir_kernel: LIRKernel,
    path: tuple[int | str, ...],
    slice_start: int,
) -> tuple[dict[str, LIRType], dict[str, _BufferSpec]]:
    """Reconstruct exact in-scope scalar vars and buffers at ``(path, slice_start)``."""
    vars_scope: dict[str, LIRType] = {}
    bufs_scope: dict[str, _BufferSpec] = {}
    for p in lir_kernel.params:
        if p.is_buffer:
            bufs_scope[p.name] = _BufferSpec(
                name=p.name,
                dtype=p.dtype,
                shape=p.shape,
                address_space=p.address_space,
                readonly=p.readonly or p.address_space is AddressSpace.CONSTANT,
            )
        else:
            vars_scope[p.name] = p.dtype

    def _apply_prefix(block: Sequence[LIRStmt], stop_idx: int) -> None:
        for s in block[:stop_idx]:
            if isinstance(s, LIRAlloc):
                bufs_scope[s.name] = _BufferSpec(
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
                vars_scope[s.result_var] = (
                    info.dtype if info is not None else s.value.dtype
                )
            elif isinstance(s, LIRKernelCall) and s.result is not None:
                if s.result not in vars_scope and s.result_dtype is not None:
                    vars_scope[s.result] = s.result_dtype

    cur_block: Sequence[LIRStmt] = lir_kernel.body
    i = 0
    while i < len(path):
        stmt_idx = path[i]
        branch = path[i + 1]
        assert isinstance(stmt_idx, int) and isinstance(branch, str)
        _apply_prefix(cur_block, stmt_idx)
        node = cur_block[stmt_idx]
        if branch == "for":
            assert isinstance(node, LIRFor)
            vars_scope[node.var] = (
                node.start.dtype if node.start.dtype.is_int else LIRType("i64")
            )
            cur_block = node.body
        elif branch == "while":
            assert isinstance(node, LIRWhile)
            cur_block = node.body
        elif branch == "then":
            assert isinstance(node, LIRIf)
            cur_block = node.then_body
        elif branch == "else":
            assert isinstance(node, LIRIf)
            cur_block = node.else_body
        elif branch == "region":
            assert isinstance(node, LIRAffineRegion)
            cur_block = node.body
        else:
            raise ValueError(f"Unknown AST path branch {branch!r}")
        i += 2

    _apply_prefix(cur_block, slice_start)
    return vars_scope, bufs_scope


def _rewrite_address_spaces_expr(
    expr: LIRExpr,
    buf_spaces: Mapping[str, AddressSpace],
) -> LIRExpr:
    if isinstance(expr, (LIRConst, LIRVar)):
        return expr
    if isinstance(expr, LIRUnary):
        return LIRUnary(
            expr.op,
            _rewrite_address_spaces_expr(expr.operand, buf_spaces),
            expr.dtype,
        )
    if isinstance(expr, LIRBinary):
        return LIRBinary(
            expr.op,
            _rewrite_address_spaces_expr(expr.left, buf_spaces),
            _rewrite_address_spaces_expr(expr.right, buf_spaces),
            expr.dtype,
        )
    if isinstance(expr, LIRSelect):
        return LIRSelect(
            _rewrite_address_spaces_expr(expr.cond, buf_spaces),
            _rewrite_address_spaces_expr(expr.then_val, buf_spaces),
            _rewrite_address_spaces_expr(expr.else_val, buf_spaces),
            expr.dtype,
        )
    if isinstance(expr, LIRLoad):
        new_indices = tuple(
            _rewrite_address_spaces_expr(idx, buf_spaces) for idx in expr.indices
        )
        new_space = buf_spaces.get(expr.buffer, expr.address_space)
        return LIRLoad(expr.buffer, new_indices, expr.dtype, new_space)
    if isinstance(expr, LIRCall):
        return LIRCall(
            expr.func,
            tuple(_rewrite_address_spaces_expr(a, buf_spaces) for a in expr.args),
            expr.dtype,
        )
    if isinstance(expr, LIRCast):
        return LIRCast(
            _rewrite_address_spaces_expr(expr.expr, buf_spaces), expr.dtype
        )
    return expr


def _rewrite_address_spaces_stmts(
    stmts: Sequence[LIRStmt],
    buf_spaces: Mapping[str, AddressSpace],
) -> tuple[LIRStmt, ...]:
    out: list[LIRStmt] = []
    for s in stmts:
        if isinstance(s, LIRAlloc):
            out.append(
                LIRAlloc(
                    name=s.name,
                    dtype=s.dtype,
                    shape=tuple(
                        _rewrite_address_spaces_expr(d, buf_spaces) for d in s.shape
                    ),
                    address_space=s.address_space,
                    init=(
                        None
                        if s.init is None
                        else _rewrite_address_spaces_expr(s.init, buf_spaces)
                    ),
                )
            )
        elif isinstance(s, LIRLet):
            out.append(
                LIRLet(
                    name=s.name,
                    value=_rewrite_address_spaces_expr(s.value, buf_spaces),
                    dtype=s.dtype,
                )
            )
        elif isinstance(s, LIRStore):
            new_space = (
                buf_spaces.get(s.buffer, s.address_space)
                if s.indices
                else s.address_space
            )
            out.append(
                LIRStore(
                    buffer=s.buffer,
                    indices=tuple(
                        _rewrite_address_spaces_expr(idx, buf_spaces)
                        for idx in s.indices
                    ),
                    value=_rewrite_address_spaces_expr(s.value, buf_spaces),
                    address_space=new_space,
                    op=s.op,
                )
            )
        elif isinstance(s, LIRFor):
            out.append(
                LIRFor(
                    var=s.var,
                    start=_rewrite_address_spaces_expr(s.start, buf_spaces),
                    stop=_rewrite_address_spaces_expr(s.stop, buf_spaces),
                    step=_rewrite_address_spaces_expr(s.step, buf_spaces),
                    body=_rewrite_address_spaces_stmts(s.body, buf_spaces),
                    parallel=s.parallel,
                    unroll=s.unroll,
                    vector_lanes=s.vector_lanes,
                )
            )
        elif isinstance(s, LIRIf):
            out.append(
                LIRIf(
                    cond=_rewrite_address_spaces_expr(s.cond, buf_spaces),
                    then_body=_rewrite_address_spaces_stmts(s.then_body, buf_spaces),
                    else_body=_rewrite_address_spaces_stmts(s.else_body, buf_spaces),
                    uniform=s.uniform,
                )
            )
        elif isinstance(s, LIRAffineRegion):
            out.append(
                LIRAffineRegion(
                    name=s.name,
                    body=_rewrite_address_spaces_stmts(s.body, buf_spaces),
                    inputs=s.inputs,
                    outputs=s.outputs,
                    params=s.params,
                )
            )
        else:
            out.append(s)
    return tuple(out)


def _replace_at_path(
    stmts: tuple[LIRStmt, ...],
    path: tuple[int | str, ...],
    stmt_slice: tuple[int, int],
    replacement: LIRStmt,
) -> tuple[LIRStmt, ...]:
    """Replace ``stmts[start:stop]`` at ``path`` with ``replacement``."""
    if not path:
        start, stop = stmt_slice
        return (*stmts[:start], replacement, *stmts[stop:])

    stmt_idx = path[0]
    branch = path[1]
    rest = path[2:]
    assert isinstance(stmt_idx, int) and isinstance(branch, str)
    node = stmts[stmt_idx]

    if branch == "for":
        assert isinstance(node, LIRFor)
        new_node: LIRStmt = LIRFor(
            var=node.var,
            start=node.start,
            stop=node.stop,
            step=node.step,
            body=_replace_at_path(node.body, rest, stmt_slice, replacement),
            parallel=node.parallel,
            unroll=node.unroll,
            vector_lanes=node.vector_lanes,
        )
    elif branch == "while":
        assert isinstance(node, LIRWhile)
        new_node = LIRWhile(
            cond=node.cond,
            body=_replace_at_path(node.body, rest, stmt_slice, replacement),
            max_iters=node.max_iters,
            name=node.name,
            uniform=node.uniform,
        )
    elif branch == "then":
        assert isinstance(node, LIRIf)
        new_node = LIRIf(
            cond=node.cond,
            then_body=_replace_at_path(
                node.then_body, rest, stmt_slice, replacement
            ),
            else_body=node.else_body,
            uniform=node.uniform,
        )
    elif branch == "else":
        assert isinstance(node, LIRIf)
        new_node = LIRIf(
            cond=node.cond,
            then_body=node.then_body,
            else_body=_replace_at_path(
                node.else_body, rest, stmt_slice, replacement
            ),
            uniform=node.uniform,
        )
    elif branch == "region":
        assert isinstance(node, LIRAffineRegion)
        new_node = LIRAffineRegion(
            name=node.name,
            body=_replace_at_path(node.body, rest, stmt_slice, replacement),
            inputs=node.inputs,
            outputs=node.outputs,
            params=node.params,
        )
    else:
        raise ValueError(f"Unknown AST path branch {branch!r}")

    return (*stmts[:stmt_idx], new_node, *stmts[stmt_idx + 1 :])


def outline_affine_region(
    lir_kernel: LIRKernel,
    region_or_selector: AffineRegionCandidate | int | str = 0,
    *,
    name: str | None = None,
) -> OutlinedLIRProgram:
    """Outline a selected affine sub-region into a standalone :class:`LIRKernel`.

    Replaces the selected affine sub-region in ``lir_kernel`` with an
    :class:`LIRKernelCall` (``is_outlined_region=True``) and returns an
    :class:`OutlinedLIRProgram` containing both the rewritten enclosing host
    kernel and the standalone verified affine sub-kernel.
    """
    if isinstance(region_or_selector, AffineRegionCandidate):
        candidate = region_or_selector
    else:
        found = find_affine_regions(lir_kernel)
        if not found:
            raise ValueError(
                f"No outlineable affine regions found in kernel {lir_kernel.name!r}"
            )
        if isinstance(region_or_selector, int):
            if not (0 <= region_or_selector < len(found)):
                raise IndexError(
                    f"Affine region index {region_or_selector} out of range "
                    f"(found {len(found)} region(s))"
                )
            candidate = found[region_or_selector]
        elif isinstance(region_or_selector, str):
            matches = [c for c in found if c.region_id == region_or_selector]
            if not matches:
                avail = [c.region_id for c in found]
                raise KeyError(
                    f"Affine region {region_or_selector!r} not found; "
                    f"available: {avail}"
                )
            candidate = matches[0]
        else:
            raise TypeError(
                "region_or_selector must be an AffineRegionCandidate, int, or str; "
                f"got {type(region_or_selector).__name__}"
            )

    vars_scope, bufs_scope = _collect_scope_at_path(
        lir_kernel, candidate.path, candidate.stmt_slice[0]
    )

    callee_name = (
        name
        if name is not None
        else (
            candidate.region_id
            if candidate.explicit
            else f"{lir_kernel.name}_{candidate.region_id}"
        )
    )

    # Unwrap explicit LIRAffineRegion wrapper inside the outlined sub-kernel.
    sub_body = (
        candidate.stmts[0].body
        if candidate.explicit
        and len(candidate.stmts) == 1
        and isinstance(candidate.stmts[0], LIRAffineRegion)
        else candidate.stmts
    )

    params: list[LIRParam] = []
    call_args: list[LIRExpr | str] = []
    promoted_spaces: dict[str, AddressSpace] = {}

    # Outputs (including read-write buffers) first, then read-only inputs.
    for bname in candidate.outputs:
        bspec = bufs_scope[bname]
        # Buffer parameters of a standalone LIRKernel must live in GLOBAL space.
        if bspec.address_space is AddressSpace.PRIVATE:
            promoted_spaces[bname] = AddressSpace.GLOBAL
            aspace = AddressSpace.GLOBAL
        else:
            aspace = bspec.address_space
        params.append(
            LIRParam(
                name=bname,
                dtype=bspec.dtype,
                shape=bspec.shape,
                address_space=aspace,
                readonly=False,
            )
        )
        call_args.append(bname)

    for bname in candidate.inputs:
        bspec = bufs_scope[bname]
        if bspec.address_space is AddressSpace.PRIVATE:
            promoted_spaces[bname] = AddressSpace.GLOBAL
            aspace = AddressSpace.GLOBAL
        else:
            aspace = bspec.address_space
        params.append(
            LIRParam(
                name=bname,
                dtype=bspec.dtype,
                shape=bspec.shape,
                address_space=aspace,
                readonly=True,
            )
        )
        call_args.append(bname)

    for sname in candidate.scalar_params:
        sty = vars_scope[sname]
        params.append(
            LIRParam(
                name=sname,
                dtype=sty,
                shape=(),
                address_space=AddressSpace.PRIVATE,
            )
        )
        call_args.append(LIRVar(sname, sty))

    if promoted_spaces:
        sub_body = _rewrite_address_spaces_stmts(sub_body, promoted_spaces)

    sub_kernel = LIRKernel(
        name=callee_name,
        params=tuple(params),
        body=tuple(sub_body),
        return_type=None,
    )
    sub_errors = verify_lir(sub_kernel)
    if sub_errors:
        raise ValueError(
            f"Outlined affine sub-kernel {callee_name!r} failed verify_lir: "
            + "; ".join(sub_errors)
        )

    call_stmt = LIRKernelCall(
        callee=callee_name,
        args=tuple(call_args),
        result=None,
        is_outlined_region=True,
    )
    new_host_body = _replace_at_path(
        lir_kernel.body, candidate.path, candidate.stmt_slice, call_stmt
    )
    host_kernel = LIRKernel(
        name=lir_kernel.name,
        params=lir_kernel.params,
        body=new_host_body,
        return_type=lir_kernel.return_type,
    )
    host_errors = verify_lir(host_kernel)
    if host_errors:
        raise ValueError(
            f"Rewritten host kernel {host_kernel.name!r} failed verify_lir: "
            + "; ".join(host_errors)
        )

    outlined = OutlinedRegion(
        name=callee_name,
        kernel=sub_kernel,
        candidate=candidate,
        call_args=tuple(call_args),
        input_buffers=candidate.inputs,
        output_buffers=candidate.outputs,
        scalar_params=candidate.scalar_params,
    )
    return OutlinedLIRProgram(
        host_kernel=host_kernel,
        regions={callee_name: outlined},
        original_kernel=lir_kernel,
    )


def outline_affine_regions(
    lir_kernel: LIRKernel,
    selectors: Sequence[int | str] | None = None,
) -> OutlinedLIRProgram:
    """Outline multiple (or all discovered) affine regions from ``lir_kernel``."""
    cur_host = lir_kernel
    regions: dict[str, OutlinedRegion] = {}

    if selectors is None:
        while True:
            found = find_affine_regions(cur_host)
            if not found:
                break
            prog = outline_affine_region(cur_host, found[0])
            cur_host = prog.host_kernel
            regions.update(prog.regions)
    else:
        # Outline by region_id (resolving integer selectors against initial scan).
        initial = find_affine_regions(lir_kernel)
        target_ids: list[str] = []
        for sel in selectors:
            if isinstance(sel, int):
                target_ids.append(initial[sel].region_id)
            else:
                target_ids.append(sel)
        for rid in target_ids:
            prog = outline_affine_region(cur_host, rid)
            cur_host = prog.host_kernel
            regions.update(prog.regions)

    return OutlinedLIRProgram(
        host_kernel=cur_host,
        regions=regions,
        original_kernel=lir_kernel,
    )
