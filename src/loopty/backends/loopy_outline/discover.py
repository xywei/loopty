# SPDX-License-Identifier: MIT
"""Quasi-affine sub-region discovery and I/O analysis for LIR kernels."""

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
    LIRBarrier,
    LIRBinary,
    LIRCall,
    LIRCast,
    LIRExpr,
    LIRFor,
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
    is_affine_region,
    verify_lir,
)

from .types import (
    AffineRegionCandidate,
    _BufferSpec,
)


def _collect_expr_refs(
    expr: LIRExpr,
    vars_used: set[str],
    bufs_read: set[str],
) -> None:
    if isinstance(expr, LIRVar):
        vars_used.add(expr.name)
    elif isinstance(expr, LIRUnary):
        _collect_expr_refs(expr.operand, vars_used, bufs_read)
    elif isinstance(expr, LIRBinary):
        _collect_expr_refs(expr.left, vars_used, bufs_read)
        _collect_expr_refs(expr.right, vars_used, bufs_read)
    elif isinstance(expr, LIRSelect):
        _collect_expr_refs(expr.cond, vars_used, bufs_read)
        _collect_expr_refs(expr.then_val, vars_used, bufs_read)
        _collect_expr_refs(expr.else_val, vars_used, bufs_read)
    elif isinstance(expr, LIRLoad):
        bufs_read.add(expr.buffer)
        for idx in expr.indices:
            _collect_expr_refs(idx, vars_used, bufs_read)
    elif isinstance(expr, LIRCall):
        for arg in expr.args:
            _collect_expr_refs(arg, vars_used, bufs_read)
    elif isinstance(expr, LIRCast):
        _collect_expr_refs(expr.expr, vars_used, bufs_read)


def _analyze_stmts_io(
    stmts: Sequence[LIRStmt],
) -> tuple[
    set[str],  # live_in_vars (referenced before local definition)
    set[str],  # live_in_bufs_read
    set[str],  # live_in_bufs_written
    set[str],  # live_in_scalar_allocs_written
    set[str],  # locally_defined_names (top-level lets/allocs in stmts)
    list[str],  # loop_vars (in discovery order)
    bool,  # has_loop
]:
    """Compute live-in/live-out buffers, scalars, and local defs for ``stmts``."""
    live_vars: set[str] = set()
    bufs_read: set[str] = set()
    bufs_written: set[str] = set()
    outer_scalar_writes: set[str] = set()
    top_defs: set[str] = set()
    loop_vars: list[str] = []
    has_loop = False

    def _walk(
        block: Sequence[LIRStmt],
        bound_vars: set[str],
        bound_bufs: set[str],
        *,
        is_top: bool,
    ) -> None:
        nonlocal has_loop
        local_vars = set(bound_vars)
        local_bufs = set(bound_bufs)

        for stmt in block:
            if isinstance(stmt, LIRAlloc):
                ev: set[str] = set()
                eb: set[str] = set()
                for dim in stmt.shape:
                    _collect_expr_refs(dim, ev, eb)
                if stmt.init is not None:
                    _collect_expr_refs(stmt.init, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                local_bufs.add(stmt.name)
                if not stmt.is_buffer:
                    local_vars.add(stmt.name)
                if is_top:
                    top_defs.add(stmt.name)

            elif isinstance(stmt, LIRLet):
                ev = set()
                eb = set()
                _collect_expr_refs(stmt.value, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                local_vars.add(stmt.name)
                if is_top:
                    top_defs.add(stmt.name)

            elif isinstance(stmt, LIRStore):
                ev = set()
                eb = set()
                for idx in stmt.indices:
                    _collect_expr_refs(idx, ev, eb)
                _collect_expr_refs(stmt.value, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                if not stmt.indices:
                    if stmt.buffer not in local_bufs:
                        outer_scalar_writes.add(stmt.buffer)
                else:
                    if stmt.buffer not in local_bufs:
                        bufs_written.add(stmt.buffer)
                        if stmt.op is not None:
                            bufs_read.add(stmt.buffer)

            elif isinstance(stmt, LIRAtomic):
                ev = set()
                eb = set()
                for idx in stmt.indices:
                    _collect_expr_refs(idx, ev, eb)
                _collect_expr_refs(stmt.value, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                if stmt.buffer not in local_bufs:
                    bufs_written.add(stmt.buffer)
                    bufs_read.add(stmt.buffer)
                if stmt.result_var is not None:
                    local_vars.add(stmt.result_var)
                    if is_top:
                        top_defs.add(stmt.result_var)

            elif isinstance(stmt, LIRFor):
                has_loop = True
                if stmt.var not in loop_vars:
                    loop_vars.append(stmt.var)
                ev = set()
                eb = set()
                _collect_expr_refs(stmt.start, ev, eb)
                _collect_expr_refs(stmt.stop, ev, eb)
                _collect_expr_refs(stmt.step, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                _walk(stmt.body, local_vars | {stmt.var}, local_bufs, is_top=False)

            elif isinstance(stmt, LIRWhile):
                ev = set()
                eb = set()
                _collect_expr_refs(stmt.cond, ev, eb)
                if stmt.max_iters is not None:
                    _collect_expr_refs(stmt.max_iters, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                _walk(stmt.body, local_vars, local_bufs, is_top=False)

            elif isinstance(stmt, LIRIf):
                ev = set()
                eb = set()
                _collect_expr_refs(stmt.cond, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                _walk(stmt.then_body, local_vars, local_bufs, is_top=False)
                if stmt.else_body:
                    _walk(stmt.else_body, local_vars, local_bufs, is_top=False)

            elif isinstance(stmt, LIRKernelCall):
                ev = set()
                eb = set()
                for arg in stmt.args:
                    if isinstance(arg, str):
                        if arg not in local_bufs and arg not in local_vars:
                            bufs_read.add(arg)
                            bufs_written.add(arg)
                    else:
                        _collect_expr_refs(arg, ev, eb)
                live_vars.update(ev - local_vars)
                bufs_read.update(eb - local_bufs)
                if stmt.result is not None:
                    local_vars.add(stmt.result)
                    if is_top:
                        top_defs.add(stmt.result)

            elif isinstance(stmt, LIRAffineRegion):
                _walk(stmt.body, local_vars, local_bufs, is_top=False)

            elif isinstance(stmt, LIRBarrier):
                continue

    _walk(stmts, set(), set(), is_top=True)
    return (
        live_vars,
        bufs_read,
        bufs_written,
        outer_scalar_writes,
        top_defs,
        loop_vars,
        has_loop,
    )


def _stmts_contain_for(stmts: Sequence[LIRStmt]) -> bool:
    for s in stmts:
        if isinstance(s, LIRFor):
            return True
        if isinstance(s, LIRIf) and (
            _stmts_contain_for(s.then_body) or _stmts_contain_for(s.else_body)
        ):
            return True
        if isinstance(s, LIRAffineRegion) and _stmts_contain_for(s.body):
            return True
    return False


def _stmts_contain_unsupported_loopy_ops(stmts: Sequence[LIRStmt]) -> bool:
    """Return True if ``stmts`` contains ``LIRAtomic`` (unsupported in affine loopy)."""
    for s in stmts:
        if isinstance(s, LIRAtomic):
            return True
        if isinstance(s, LIRFor) and _stmts_contain_unsupported_loopy_ops(s.body):
            return True
        if isinstance(s, LIRIf) and (
            _stmts_contain_unsupported_loopy_ops(s.then_body)
            or _stmts_contain_unsupported_loopy_ops(s.else_body)
        ):
            return True
        if isinstance(s, LIRAffineRegion) and _stmts_contain_unsupported_loopy_ops(
            s.body
        ):
            return True
    return False


def _build_candidate(
    region_id: str,
    path: tuple[int | str, ...],
    stmt_slice: tuple[int, int],
    stmts: tuple[LIRStmt, ...],
    explicit: bool,
    bufs_scope: Mapping[str, _BufferSpec],
    vars_scope: Mapping[str, LIRType],
    *,
    param_order: Sequence[str],
) -> AffineRegionCandidate | None:
    """Validate and package an affine region candidate with live-in/out metadata."""
    inner_stmts = (
        stmts[0].body
        if explicit and len(stmts) == 1 and isinstance(stmts[0], LIRAffineRegion)
        else stmts
    )
    (
        live_vars,
        bufs_read,
        bufs_written,
        outer_scalar_writes,
        _top_defs,
        loop_vars,
        _has_loop,
    ) = _analyze_stmts_io(inner_stmts)

    # Cannot soundly outline a void sub-kernel that mutates an enclosing scalar alloc.
    if outer_scalar_writes:
        return None
    if _stmts_contain_unsupported_loopy_ops(inner_stmts):
        return None

    # Exclude scalar allocs from buffer lists (reads are tracked in live_vars).
    real_bufs_read = {
        b for b in bufs_read if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
    }
    real_bufs_written = {
        b
        for b in bufs_written
        if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
    }
    all_live_bufs = real_bufs_read | real_bufs_written

    # Transitive closure of scalar variables referenced inside live buffer shapes.
    scalar_needed = set(live_vars)
    for bname in all_live_bufs:
        spec = bufs_scope[bname]
        for dim in spec.shape:
            _collect_expr_refs(dim, scalar_needed, set())

    # Deterministic ordering: follow enclosing kernel param order first, then sorted.
    order_rank = {nm: idx for idx, nm in enumerate(param_order)}

    def _sort_key(nm: str) -> tuple[int, str]:
        return (order_rank.get(nm, len(order_rank)), nm)

    outputs = tuple(sorted(real_bufs_written, key=_sort_key))
    inputs = tuple(sorted(real_bufs_read - real_bufs_written, key=_sort_key))
    read_write = tuple(sorted(real_bufs_read & real_bufs_written, key=_sort_key))
    scalars = tuple(
        sorted((s for s in scalar_needed if s in vars_scope), key=_sort_key)
    )

    return AffineRegionCandidate(
        region_id=region_id,
        path=path,
        stmt_slice=stmt_slice,
        stmts=stmts,
        explicit=explicit,
        inputs=inputs,
        outputs=outputs,
        read_write=read_write,
        scalar_params=scalars,
        loop_vars=tuple(loop_vars),
    )


def find_affine_regions(
    lir_kernel: LIRKernel,
    *,
    require_loop: bool = True,
) -> list[AffineRegionCandidate]:
    """Scan ``lir_kernel`` and locate maximal strictly quasi-affine sub-regions.

    Works on arbitrary non-affine LIR kernels containing :class:`LIRWhile`,
    indirect CSR bounds/subscripts (e.g. ``row_ptr[i]``, ``col_idx[p]``),
    data-dependent :class:`LIRIf` branches, or explicit
    :class:`LIRAffineRegion` blocks. Returns maximal outlineable sub-regions
    whose loop bounds, strides, conditions, and buffer subscripts are strictly
    quasi-affine (suitable for :class:`LoopyBackend`).
    """
    errors = verify_lir(lir_kernel)
    if errors:
        raise ValueError(
            f"Cannot scan invalid LIRKernel {lir_kernel.name!r}: "
            + "; ".join(errors)
        )

    top_vars: dict[str, LIRType] = {}
    top_bufs: dict[str, _BufferSpec] = {}
    param_order = tuple(p.name for p in lir_kernel.params)

    for p in lir_kernel.params:
        if p.is_buffer:
            top_bufs[p.name] = _BufferSpec(
                name=p.name,
                dtype=p.dtype,
                shape=p.shape,
                address_space=p.address_space,
                readonly=p.readonly or p.address_space is AddressSpace.CONSTANT,
            )
        else:
            top_vars[p.name] = p.dtype

    candidates: list[AffineRegionCandidate] = []
    auto_counter = 0

    def _next_region_id() -> str:
        nonlocal auto_counter
        rid = f"affine_region_{auto_counter}"
        auto_counter += 1
        return rid

    def _names_used_in_tail(tail: Sequence[LIRStmt]) -> set[str]:
        if not tail:
            return set()
        lv, br, bw, osw, _td, _lvs, _hl = _analyze_stmts_io(tail)
        return lv | br | bw | osw

    def _scan_block(
        stmts: Sequence[LIRStmt],
        path: tuple[int | str, ...],
        vars_scope: dict[str, LIRType],
        bufs_scope: dict[str, _BufferSpec],
    ) -> None:
        local_vars = dict(vars_scope)
        local_bufs = dict(bufs_scope)
        n = len(stmts)
        idx = 0

        def _register_stmt_defs(s: LIRStmt) -> None:
            if isinstance(s, LIRAlloc):
                local_bufs[s.name] = _BufferSpec(
                    name=s.name,
                    dtype=s.dtype,
                    shape=s.shape,
                    address_space=s.address_space,
                    readonly=False,
                    is_scalar_alloc=not s.is_buffer,
                )
                if not s.is_buffer:
                    local_vars[s.name] = s.dtype
            elif isinstance(s, LIRLet):
                local_vars[s.name] = s.resolved_dtype
            elif isinstance(s, LIRAtomic) and s.result_var is not None:
                info = local_bufs.get(s.buffer)
                local_vars[s.result_var] = (
                    info.dtype if info is not None else s.value.dtype
                )
            elif isinstance(s, LIRKernelCall) and s.result is not None:
                if s.result not in local_vars and s.result_dtype is not None:
                    local_vars[s.result] = s.result_dtype

        while idx < n:
            stmt = stmts[idx]
            int_vars = {k for k, v in local_vars.items() if v.is_int}

            # Case 1: Explicit LIRAffineRegion marker.
            if isinstance(stmt, LIRAffineRegion):
                if is_affine_region(stmt.body, affine_vars=int_vars) and (
                    not require_loop or _stmts_contain_for(stmt.body)
                ):
                    cand = _build_candidate(
                        region_id=stmt.name,
                        path=path,
                        stmt_slice=(idx, idx + 1),
                        stmts=(stmt,),
                        explicit=True,
                        bufs_scope=local_bufs,
                        vars_scope=local_vars,
                        param_order=param_order,
                    )
                    if cand is not None:
                        candidates.append(cand)
                        idx += 1
                        continue
                # Explicit region was not wholly outlineable; scan inside it.
                _scan_block(
                    stmt.body, (*path, idx, "region"), local_vars, local_bufs
                )
                idx += 1
                continue

            # Case 2: Try to form a maximal contiguous affine slice starting at idx.
            if isinstance(stmt, (LIRFor, LIRIf)) and is_affine_region(
                (stmt,), affine_vars=int_vars
            ):
                # Extend greedily over subsequent affine loop/if statements
                # as long as the combined slice remains affine & outlineable.
                end = idx + 1
                while end < n:
                    nxt = stmts[end]
                    if isinstance(nxt, (LIRAffineRegion, LIRWhile, LIRKernelCall)):
                        break
                    if not isinstance(nxt, (LIRFor, LIRIf)):
                        break
                    trial = tuple(stmts[idx : end + 1])
                    if not is_affine_region(trial, affine_vars=int_vars):
                        break
                    _, _, _, osw, top_defs, _, _ = _analyze_stmts_io(trial)
                    if osw or not top_defs.isdisjoint(
                        _names_used_in_tail(stmts[end + 1 :])
                    ):
                        break
                    end += 1

                slice_stmts = tuple(stmts[idx:end])
                if not require_loop or _stmts_contain_for(slice_stmts):
                    cand = _build_candidate(
                        region_id=_next_region_id(),
                        path=path,
                        stmt_slice=(idx, end),
                        stmts=slice_stmts,
                        explicit=False,
                        bufs_scope=local_bufs,
                        vars_scope=local_vars,
                        param_order=param_order,
                    )
                    if cand is not None:
                        candidates.append(cand)
                        idx = end
                        continue

            # Case 3: Non-affine (or non-outlineable) structured statement -> recurse!
            if isinstance(stmt, LIRFor):
                body_vars = dict(local_vars)
                body_vars[stmt.var] = (
                    stmt.start.dtype if stmt.start.dtype.is_int else LIRType("i64")
                )
                _scan_block(stmt.body, (*path, idx, "for"), body_vars, local_bufs)
            elif isinstance(stmt, LIRWhile):
                _scan_block(stmt.body, (*path, idx, "while"), local_vars, local_bufs)
            elif isinstance(stmt, LIRIf):
                _scan_block(
                    stmt.then_body, (*path, idx, "then"), local_vars, local_bufs
                )
                if stmt.else_body:
                    _scan_block(
                        stmt.else_body, (*path, idx, "else"), local_vars, local_bufs
                    )
            else:
                _register_stmt_defs(stmt)

            idx += 1

    _scan_block(lir_kernel.body, (), top_vars, top_bufs)
    return candidates
