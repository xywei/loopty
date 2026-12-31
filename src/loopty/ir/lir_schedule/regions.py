# SPDX-License-Identifier: MIT
"""Region wrapping, discovery, liftability checks, and standalone kernel synthesis."""

from __future__ import annotations

import re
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
    LIRBreak,
    LIRCall,
    LIRCast,
    LIRContinue,
    LIRExpr,
    LIRFor,
    LIRForeignCall,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRLoad,
    LIRParam,
    LIRReturn,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRType,
    LIRUnary,
    LIRVar,
    LIRWhile,
    _eval_const_int,
    is_affine_region,
    verify_lir,
)
from loopty.ir.region_lineage import build_semantic_path

from .analysis import (
    _analyze_effects,
    _collect_scope_at_path,
    _expr_vars_and_bufs,
    _rewrite_addr_spaces_stmts,
)
from .types import LIRAffineRegionInfo, LIRLiftError, _BufSpec


def _build_region_wrapper(
    name: str,
    stmts: Sequence[LIRStmt],
    vars_scope: Mapping[str, LIRType],
    bufs_scope: Mapping[str, _BufSpec],
    param_order: Sequence[str],
) -> LIRAffineRegion:
    """Wrap structural-checked affine statements in an explicit ``LIRAffineRegion``."""
    eff = _analyze_effects(stmts)
    real_read = {
        b
        for b in eff.bufs_read
        if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
    }
    real_written = {
        b
        for b in eff.bufs_written
        if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
    }
    scalar_needed = set(eff.vars_read)
    for bname in real_read | real_written:
        for dim in bufs_scope[bname].shape:
            vs, _ = _expr_vars_and_bufs(dim)
            scalar_needed.update(vs)

    order_rank = {nm: idx for idx, nm in enumerate(param_order)}

    def _skey(nm: str) -> tuple[int, str]:
        return (order_rank.get(nm, len(order_rank)), nm)

    outputs = tuple(sorted(real_written, key=_skey))
    inputs = tuple(sorted(real_read - real_written, key=_skey))
    params = tuple(sorted((s for s in scalar_needed if s in vars_scope), key=_skey))
    return LIRAffineRegion(
        name=name,
        body=tuple(stmts),
        inputs=inputs,
        outputs=outputs,
        params=params,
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


def _stmts_contain_explicit_region(stmts: Sequence[LIRStmt]) -> bool:
    for s in stmts:
        if isinstance(s, LIRAffineRegion):
            return True
        if isinstance(s, LIRFor) and _stmts_contain_explicit_region(s.body):
            return True
        if isinstance(s, LIRWhile) and _stmts_contain_explicit_region(s.body):
            return True
        if isinstance(s, LIRIf) and (
            _stmts_contain_explicit_region(s.then_body)
            or _stmts_contain_explicit_region(s.else_body)
        ):
            return True
    return False


def _enclosing_region_at_path(
    kernel: LIRKernel,
    path: tuple[int | str, ...],
    idx: int,
) -> tuple[tuple[int | str, ...], int, LIRAffineRegion] | None:
    """Return the enclosing ``LIRAffineRegion`` if ``(path, idx)`` is its sole body."""
    if len(path) < 2 or path[-1] != "region":
        return None
    parent_idx = path[-2]
    assert isinstance(parent_idx, int)
    parent_block: Sequence[LIRStmt] = kernel.body
    k = 0
    while k < len(path) - 2:
        p_i = path[k]
        p_b = path[k + 1]
        assert isinstance(p_i, int) and isinstance(p_b, str)
        p_node = parent_block[p_i]
        if p_b == "for":
            assert isinstance(p_node, LIRFor)
            parent_block = p_node.body
        elif p_b == "while":
            assert isinstance(p_node, LIRWhile)
            parent_block = p_node.body
        elif p_b == "then":
            assert isinstance(p_node, LIRIf)
            parent_block = p_node.then_body
        elif p_b == "else":
            assert isinstance(p_node, LIRIf)
            parent_block = p_node.else_body
        elif p_b == "region":
            assert isinstance(p_node, LIRAffineRegion)
            parent_block = p_node.body
        k += 2
    enclosing_reg = parent_block[parent_idx]
    if isinstance(enclosing_reg, LIRAffineRegion) and len(enclosing_reg.body) == 1:
        return path[:-2], parent_idx, enclosing_reg
    return None


def _collect_nested_labels(stmts: Sequence[LIRStmt]) -> tuple[str, ...]:
    out: list[str] = []

    def _walk(block: Sequence[LIRStmt]) -> None:
        for s in block:
            if isinstance(s, LIRAffineRegion):
                if s.anchor_kind == "label" and s.name not in out:
                    out.append(s.name)
                _walk(s.body)
            elif isinstance(s, (LIRFor, LIRWhile)):
                _walk(s.body)
            elif isinstance(s, LIRIf):
                _walk(s.then_body)
                if s.else_body:
                    _walk(s.else_body)

    _walk(stmts)
    return tuple(out)


def _discover_regions(
    kernel: LIRKernel,
    *,
    require_loop: bool = True,
    include_non_affine: bool = False,
) -> tuple[LIRAffineRegionInfo, ...]:
    """Discover all explicit ``LIRAffineRegion``s and semantic-addressed islands."""
    top_vars: dict[str, LIRType] = {}
    top_bufs: dict[str, _BufSpec] = {}
    param_order = tuple(p.name for p in kernel.params)
    for p in kernel.params:
        if p.is_buffer:
            top_bufs[p.name] = _BufSpec(
                name=p.name,
                dtype=p.dtype,
                shape=p.shape,
                address_space=p.address_space,
                readonly=p.readonly or p.address_space is AddressSpace.CONSTANT,
            )
        else:
            top_vars[p.name] = p.dtype

    results: list[LIRAffineRegionInfo] = []
    seen_auto_names: dict[str, int] = {}

    def _dedup_auto_name(base: str) -> str:
        cnt = seen_auto_names.get(base, 0) + 1
        seen_auto_names[base] = cnt
        return base if cnt == 1 else f"{base}@{cnt}"

    def _build_info(
        name: str | None,
        explicit: bool,
        path: tuple[int | str, ...],
        stmt_slice: tuple[int, int],
        stmts: tuple[LIRStmt, ...],
        region_node: LIRAffineRegion | None,
        vars_scope: Mapping[str, LIRType],
        bufs_scope: Mapping[str, _BufSpec],
        enclosing_loops: tuple[str, ...],
        *,
        is_affine_flag: bool = True,
        anchor_kind: str = "auto",
        enclosing_regions: tuple[str, ...] = (),
    ) -> LIRAffineRegionInfo | None:
        inner = region_node.body if region_node is not None else stmts
        eff = _analyze_effects(inner)
        if is_affine_flag and (
            eff.outer_scalar_writes or eff.atomics or eff.has_barrier
        ):
            if not include_non_affine:
                return None
            is_affine_flag = False
        real_read = {
            b
            for b in eff.bufs_read
            if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
        }
        real_written = {
            b
            for b in eff.bufs_written
            if b in bufs_scope and not bufs_scope[b].is_scalar_alloc
        }
        scalar_needed = set(eff.vars_read)
        for bname in real_read | real_written:
            for dim in bufs_scope[bname].shape:
                vs, _ = _expr_vars_and_bufs(dim)
                scalar_needed.update(vs)

        rank = {nm: i for i, nm in enumerate(param_order)}

        def _skey(nm: str) -> tuple[int, str]:
            return (rank.get(nm, len(rank)), nm)

        outputs = tuple(sorted(real_written, key=_skey))
        inputs = tuple(sorted(real_read - real_written, key=_skey))
        read_write = tuple(sorted(real_read & real_written, key=_skey))
        params = tuple(sorted((s for s in scalar_needed if s in vars_scope), key=_skey))

        sem_path = build_semantic_path(
            enclosing_loops,
            tuple(eff.loop_vars),
            outputs,
            fallback=name or "region",
        )
        resolved_name = name if name is not None else _dedup_auto_name(sem_path)
        hier_path = (
            "/".join((*enclosing_regions, resolved_name))
            if explicit and enclosing_regions
            else (resolved_name if explicit else "")
        )
        parent_reg = "/".join(enclosing_regions) if enclosing_regions else None
        liftable = is_affine_flag and _can_lift_region_stmts(inner)
        nested_labels = _collect_nested_labels(inner)
        if anchor_kind == "label" and resolved_name not in nested_labels:
            nested_labels = (resolved_name, *nested_labels)

        return LIRAffineRegionInfo(
            name=resolved_name,
            explicit=explicit,
            path=path,
            stmt_slice=stmt_slice,
            inputs=inputs,
            outputs=outputs,
            read_write=read_write,
            params=params,
            loop_vars=tuple(eff.loop_vars),
            liftable=liftable,
            region_node=region_node,
            stmts=stmts,
            is_affine=is_affine_flag,
            semantic_path=sem_path,
            enclosing_loops=enclosing_loops,
            anchor_kind=anchor_kind,
            labels=nested_labels,
            hierarchical_path=hier_path,
            parent_region=parent_reg,
        )

    def _scan(
        block: Sequence[LIRStmt],
        path: tuple[int | str, ...],
        vars_scope: dict[str, LIRType],
        bufs_scope: dict[str, _BufSpec],
        enclosing_loops: tuple[str, ...],
        enclosing_regions: tuple[str, ...] = (),
    ) -> None:
        lvars = dict(vars_scope)
        lbufs = dict(bufs_scope)

        def _reg(s: LIRStmt) -> None:
            if isinstance(s, LIRAlloc):
                lbufs[s.name] = _BufSpec(
                    name=s.name,
                    dtype=s.dtype,
                    shape=s.shape,
                    address_space=s.address_space,
                    readonly=False,
                    is_scalar_alloc=not s.is_buffer,
                )
                if not s.is_buffer:
                    lvars[s.name] = s.dtype
            elif isinstance(s, LIRLet):
                lvars[s.name] = s.resolved_dtype
            elif isinstance(s, LIRAtomic) and s.result_var is not None:
                info = lbufs.get(s.buffer)
                lvars[s.result_var] = info.dtype if info else s.value.dtype
            elif isinstance(s, LIRKernelCall) and s.result is not None:
                if s.result_dtype is not None:
                    lvars[s.result] = s.result_dtype
            elif isinstance(s, LIRForeignCall) and s.result is not None:
                rdt = s.result_dtype or s.spec.return_type
                if rdt is not None:
                    lvars[s.result] = rdt

        for idx, stmt in enumerate(block):
            int_vars = {k for k, v in lvars.items() if v.is_int}
            if isinstance(stmt, LIRAffineRegion):
                is_aff = is_affine_region(stmt.body, affine_vars=int_vars)
                child_regions = (*enclosing_regions, stmt.name)
                if is_aff:
                    info = _build_info(
                        name=stmt.name,
                        explicit=True,
                        path=path,
                        stmt_slice=(idx, idx + 1),
                        stmts=(stmt,),
                        region_node=stmt,
                        vars_scope=lvars,
                        bufs_scope=lbufs,
                        enclosing_loops=enclosing_loops,
                        is_affine_flag=True,
                        anchor_kind=stmt.anchor_kind,
                        enclosing_regions=enclosing_regions,
                    )
                    if info is not None and (info.is_affine or include_non_affine):
                        results.append(info)
                        if stmt.anchor_kind == "label":
                            for inner_s in stmt.body:
                                _reg(inner_s)
                        if _stmts_contain_explicit_region(stmt.body):
                            _scan(
                                stmt.body,
                                (*path, idx, "region"),
                                lvars,
                                lbufs,
                                enclosing_loops,
                                child_regions,
                            )
                        continue
                elif include_non_affine:
                    info = _build_info(
                        name=stmt.name,
                        explicit=True,
                        path=path,
                        stmt_slice=(idx, idx + 1),
                        stmts=(stmt,),
                        region_node=stmt,
                        vars_scope=lvars,
                        bufs_scope=lbufs,
                        enclosing_loops=enclosing_loops,
                        is_affine_flag=False,
                        anchor_kind=stmt.anchor_kind,
                        enclosing_regions=enclosing_regions,
                    )
                    if info is not None:
                        results.append(info)
                    if stmt.anchor_kind == "label":
                        for inner_s in stmt.body:
                            _reg(inner_s)
                    if _stmts_contain_explicit_region(stmt.body):
                        _scan(
                            stmt.body,
                            (*path, idx, "region"),
                            lvars,
                            lbufs,
                            enclosing_loops,
                            child_regions,
                        )
                    continue
                _scan(
                    stmt.body,
                    (*path, idx, "region"),
                    lvars,
                    lbufs,
                    enclosing_loops,
                    child_regions,
                )
                if stmt.anchor_kind == "label":
                    for inner_s in stmt.body:
                        _reg(inner_s)
                continue

            if (
                isinstance(stmt, (LIRFor, LIRIf))
                and not _stmts_contain_explicit_region((stmt,))
                and is_affine_region((stmt,), affine_vars=int_vars)
                and (not require_loop or _stmts_contain_for((stmt,)))
            ):
                info = _build_info(
                    name=None,
                    explicit=False,
                    path=path,
                    stmt_slice=(idx, idx + 1),
                    stmts=(stmt,),
                    region_node=None,
                    vars_scope=lvars,
                    bufs_scope=lbufs,
                    enclosing_loops=enclosing_loops,
                    is_affine_flag=True,
                    anchor_kind="auto",
                    enclosing_regions=enclosing_regions,
                )
                if info is not None and (info.is_affine or include_non_affine):
                    results.append(info)
                    continue

            if isinstance(stmt, LIRFor):
                bvars = dict(lvars)
                bvars[stmt.var] = stmt.start.dtype if stmt.start.dtype.is_int else I64
                before_len = len(results)
                _scan(
                    stmt.body,
                    (*path, idx, "for"),
                    bvars,
                    lbufs,
                    (*enclosing_loops, stmt.var),
                    enclosing_regions,
                )
                if include_non_affine and len(results) == before_len:
                    info = _build_info(
                        name=None,
                        explicit=False,
                        path=path,
                        stmt_slice=(idx, idx + 1),
                        stmts=(stmt,),
                        region_node=None,
                        vars_scope=lvars,
                        bufs_scope=lbufs,
                        enclosing_loops=enclosing_loops,
                        is_affine_flag=False,
                        anchor_kind="auto",
                        enclosing_regions=enclosing_regions,
                    )
                    if info is not None:
                        results.append(info)
            elif isinstance(stmt, LIRWhile):
                wlabel = stmt.name or "while"
                before_len = len(results)
                _scan(
                    stmt.body,
                    (*path, idx, "while"),
                    lvars,
                    lbufs,
                    (*enclosing_loops, wlabel),
                    enclosing_regions,
                )
                if include_non_affine and len(results) == before_len:
                    info = _build_info(
                        name=stmt.name,
                        explicit=stmt.name is not None,
                        path=path,
                        stmt_slice=(idx, idx + 1),
                        stmts=(stmt,),
                        region_node=None,
                        vars_scope=lvars,
                        bufs_scope=lbufs,
                        enclosing_loops=enclosing_loops,
                        is_affine_flag=False,
                        anchor_kind="region" if stmt.name else "auto",
                        enclosing_regions=enclosing_regions,
                    )
                    if info is not None:
                        results.append(info)
            elif isinstance(stmt, LIRIf):
                _scan(
                    stmt.then_body,
                    (*path, idx, "then"),
                    lvars,
                    lbufs,
                    enclosing_loops,
                    enclosing_regions,
                )
                if stmt.else_body:
                    _scan(
                        stmt.else_body,
                        (*path, idx, "else"),
                        lvars,
                        lbufs,
                        enclosing_loops,
                        enclosing_regions,
                    )
            else:
                _reg(stmt)

    _scan(kernel.body, (), top_vars, top_bufs, (), ())
    # When multiple explicit nested regions share the same leaf name (e.g.
    # `up/smoother` and `down/smoother`), disambiguate their canonical `name`
    # to their hierarchical path so `RegionHandle.id` is always unique while
    # querying the bare leaf name raises `AmbiguousRegionError`.
    name_counts: dict[str, int] = {}
    for r in results:
        name_counts[r.name] = name_counts.get(r.name, 0) + 1
    disambiguated: list[LIRAffineRegionInfo] = []
    for r in results:
        if name_counts[r.name] > 1 and r.hierarchical_path:
            disambiguated.append(replace(r, name=r.hierarchical_path))
        else:
            disambiguated.append(r)
    return tuple(disambiguated)


def _can_lift_region_stmts(stmts: Sequence[LIRStmt]) -> bool:
    """Fast structural check (zero loopy/Schedule) for liftability to Term."""
    if not stmts:
        return False

    def _check(block: Sequence[LIRStmt]) -> bool:
        for s in block:
            if isinstance(
                s,
                (
                    LIRWhile,
                    LIRKernelCall,
                    LIRForeignCall,
                    LIRAtomic,
                    LIRBarrier,
                    LIRBreak,
                    LIRContinue,
                    LIRReturn,
                ),
            ):
                return False
            if isinstance(s, LIRFor):
                step = _eval_const_int(s.step)
                if step != 1:
                    return False
                if not _check(s.body):
                    return False
            elif isinstance(s, LIRIf):
                if not _check(s.then_body):
                    return False
                if s.else_body and not _check(s.else_body):
                    return False
            elif isinstance(s, LIRAffineRegion):
                if not _check(s.body):
                    return False
        return True

    return _check(stmts)


def _synthesize_standalone_kernel_from_region(
    region: LIRAffineRegion,
    *,
    enclosing_kernel: LIRKernel | None = None,
    vars_scope: Mapping[str, LIRType] | None = None,
    bufs_scope: Mapping[str, _BufSpec] | None = None,
    name: str | None = None,
) -> tuple[LIRKernel, dict[str, AddressSpace]]:
    """Build a standalone :class:`LIRKernel` from an :class:`LIRAffineRegion`."""
    reg_name = name or region.name
    promoted_spaces: dict[str, AddressSpace] = {}

    if vars_scope is not None and bufs_scope is not None:
        vscope = dict(vars_scope)
        bscope = dict(bufs_scope)
    elif enclosing_kernel is not None:
        # Locate the region inside enclosing_kernel to reconstruct exact scope.
        regions = _discover_regions(enclosing_kernel, require_loop=False)
        matched = [r for r in regions if r.explicit and r.name == region.name]
        if not matched:
            raise LIRLiftError(
                f"LIRAffineRegion {region.name!r} was not found in enclosing "
                f"kernel {enclosing_kernel.name!r}"
            )
        vscope, bscope = _collect_scope_at_path(
            enclosing_kernel, matched[0].path, matched[0].stmt_slice[0]
        )
    else:
        # Best-effort inference for a bare LIRAffineRegion without enclosing kernel.
        vscope, bscope = _infer_bare_region_scope(region)

    eff = _analyze_effects(region.body)
    if eff.outer_scalar_writes:
        raise LIRLiftError(
            f"LIRAffineRegion {reg_name!r} mutates enclosing scalar(s) "
            f"{sorted(eff.outer_scalar_writes)} and cannot be lifted to Schedule; "
            "use optimize_lir() or specialize_region_with_loopy()."
        )

    all_outputs = tuple(
        dict.fromkeys(
            (
                *region.outputs,
                *(
                    b
                    for b in sorted(eff.bufs_written)
                    if b in bscope and not bscope[b].is_scalar_alloc
                ),
            )
        )
    )
    all_inputs = tuple(
        dict.fromkeys(
            b
            for b in (
                *region.inputs,
                *(
                    b
                    for b in sorted(eff.bufs_read)
                    if b in bscope and not bscope[b].is_scalar_alloc
                ),
            )
            if b not in all_outputs
        )
    )
    scalar_needed: list[str] = list(region.params)
    for sv in sorted(eff.vars_read):
        if sv in vscope and sv not in scalar_needed:
            scalar_needed.append(sv)
    for bname in (*all_outputs, *all_inputs):
        if bname not in bscope:
            raise LIRLiftError(
                f"Buffer {bname!r} referenced by LIRAffineRegion {reg_name!r} has "
                "no shape/dtype metadata; pass enclosing_kernel or lift via "
                "LIRSchedule.on_region()."
            )
        for dim in bscope[bname].shape:
            dvars, _ = _expr_vars_and_bufs(dim)
            for dv in sorted(dvars):
                if dv in vscope and dv not in scalar_needed:
                    scalar_needed.append(dv)

    params: list[LIRParam] = []
    for bname in all_outputs:
        spec = bscope[bname]
        if spec.address_space is AddressSpace.PRIVATE:
            promoted_spaces[bname] = AddressSpace.GLOBAL
            aspace = AddressSpace.GLOBAL
        else:
            aspace = spec.address_space
        params.append(
            LIRParam(
                name=bname,
                dtype=spec.dtype,
                shape=spec.shape,
                address_space=aspace,
                readonly=False,
            )
        )
    for bname in all_inputs:
        spec = bscope[bname]
        if spec.address_space is AddressSpace.PRIVATE:
            promoted_spaces[bname] = AddressSpace.GLOBAL
            aspace = AddressSpace.GLOBAL
        else:
            aspace = spec.address_space
        params.append(
            LIRParam(
                name=bname,
                dtype=spec.dtype,
                shape=spec.shape,
                address_space=aspace,
                readonly=True,
            )
        )
    for sname in scalar_needed:
        if sname not in vscope:
            raise LIRLiftError(
                f"Scalar parameter {sname!r} of LIRAffineRegion {reg_name!r} is "
                "not defined in scope."
            )
        params.append(
            LIRParam(
                name=sname,
                dtype=vscope[sname],
                shape=(),
                address_space=AddressSpace.PRIVATE,
            )
        )

    sub_body = (
        _rewrite_addr_spaces_stmts(region.body, promoted_spaces)
        if promoted_spaces
        else region.body
    )
    c_safe_name = re.sub(r"[^A-Za-z0-9_]", "_", reg_name)
    if not c_safe_name or c_safe_name[0].isdigit():
        c_safe_name = f"r_{c_safe_name}"
    sub_kernel = LIRKernel(
        name=c_safe_name,
        params=tuple(params),
        body=tuple(sub_body),
        return_type=None,
    )
    errs = verify_lir(sub_kernel)
    if errs:
        raise LIRLiftError(
            f"Constructed sub-kernel for region {reg_name!r} failed verify_lir: "
            + "; ".join(errs)
        )
    return sub_kernel, promoted_spaces


def _infer_bare_region_scope(
    region: LIRAffineRegion,
) -> tuple[dict[str, LIRType], dict[str, _BufSpec]]:
    """Best-effort dtype/shape inference when lifting a standalone LIRAffineRegion."""
    vars_scope: dict[str, LIRType] = {p: I64 for p in region.params}
    buf_dtypes: dict[str, LIRType] = {}
    buf_ranks: dict[str, int] = {}
    buf_spaces: dict[str, AddressSpace] = {}
    loop_stops: dict[str, LIRExpr] = {}
    buf_axis_hints: dict[tuple[str, int], LIRExpr] = {}

    def _walk_expr(e: LIRExpr) -> None:
        if isinstance(e, LIRVar):
            if e.name not in loop_stops and e.name not in vars_scope:
                vars_scope[e.name] = e.dtype
        elif isinstance(e, LIRLoad) and e.indices:
            buf_dtypes.setdefault(e.buffer, e.dtype)
            buf_ranks.setdefault(e.buffer, len(e.indices))
            buf_spaces.setdefault(e.buffer, e.address_space)
            for ax, idx in enumerate(e.indices):
                _walk_expr(idx)
                if isinstance(idx, LIRVar) and idx.name in loop_stops:
                    buf_axis_hints.setdefault((e.buffer, ax), loop_stops[idx.name])
        elif isinstance(e, LIRUnary):
            _walk_expr(e.operand)
        elif isinstance(e, LIRBinary):
            _walk_expr(e.left)
            _walk_expr(e.right)
        elif isinstance(e, LIRSelect):
            _walk_expr(e.cond)
            _walk_expr(e.then_val)
            _walk_expr(e.else_val)
        elif isinstance(e, LIRCall):
            for a in e.args:
                _walk_expr(a)
        elif isinstance(e, LIRCast):
            _walk_expr(e.expr)

    def _walk_stmts(block: Sequence[LIRStmt], local_vars: set[str]) -> None:
        lvars = set(local_vars)
        for s in block:
            if isinstance(s, LIRFor):
                _walk_expr(s.start)
                _walk_expr(s.stop)
                loop_stops[s.var] = s.stop
                _walk_stmts(s.body, lvars | {s.var})
            elif isinstance(s, LIRLet):
                _walk_expr(s.value)
                lvars.add(s.name)
            elif isinstance(s, LIRAlloc):
                if s.init is not None:
                    _walk_expr(s.init)
                lvars.add(s.name)
            elif isinstance(s, LIRStore):
                _walk_expr(s.value)
                if s.indices:
                    buf_dtypes.setdefault(s.buffer, s.value.dtype)
                    buf_ranks.setdefault(s.buffer, len(s.indices))
                    buf_spaces.setdefault(s.buffer, s.address_space)
                    for ax, idx in enumerate(s.indices):
                        _walk_expr(idx)
                        if isinstance(idx, LIRVar) and idx.name in loop_stops:
                            buf_axis_hints.setdefault(
                                (s.buffer, ax), loop_stops[idx.name]
                            )
            elif isinstance(s, LIRIf):
                _walk_expr(s.cond)
                _walk_stmts(s.then_body, lvars)
                _walk_stmts(s.else_body, lvars)
            elif isinstance(s, LIRAffineRegion):
                _walk_stmts(s.body, lvars)

    _walk_stmts(region.body, set())

    # Remove loop induction variables from vars_scope.
    for lv in loop_stops:
        vars_scope.pop(lv, None)

    bufs_scope: dict[str, _BufSpec] = {}
    all_buf_names = set(region.inputs) | set(region.outputs) | set(buf_dtypes)
    for bname in sorted(all_buf_names):
        if bname not in buf_dtypes or bname not in buf_ranks:
            raise LIRLiftError(
                f"Cannot infer dtype/rank for buffer {bname!r} in bare "
                f"LIRAffineRegion {region.name!r}; pass enclosing_kernel or use "
                "LIRSchedule.on_region()."
            )
        rank = buf_ranks[bname]
        shape: list[LIRExpr] = []
        for ax in range(rank):
            hint = buf_axis_hints.get((bname, ax))
            if hint is None:
                dim_name = f"__dim_{bname}_{ax}"
                vars_scope[dim_name] = I64
                hint = LIRVar(dim_name, I64)
            shape.append(hint)
        bufs_scope[bname] = _BufSpec(
            name=bname,
            dtype=buf_dtypes[bname],
            shape=tuple(shape),
            address_space=buf_spaces.get(bname, AddressSpace.GLOBAL),
            readonly=bname not in region.outputs,
        )
    return vars_scope, bufs_scope
