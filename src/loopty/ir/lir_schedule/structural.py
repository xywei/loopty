# SPDX-License-Identifier: MIT
"""Structural loop-shaping mixin (stage_gather, fission, fuse, chunk_ragged)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Self

from loopty.ir.lir import (
    BOOL,
    I64,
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
    LIRLet,
    LIRLoad,
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRVar,
    LIRWhile,
    _eval_const_int,
    is_affine_expr,
    is_affine_region,
)
from loopty.ir.region_lineage import (
    AFFINE_STATUS,
    NON_AFFINE_STATUS,
    RegionHandle,
    RegionLineageEdge,
)

from ._dep_check import (
    check_split_merge_array_dependences,
    loop_bound_vars_and_bufs,
)
from .analysis import (
    _analyze_effects,
    _collect_all_names,
    _collect_scope_at_path,
    _expr_vars_and_bufs,
    _fresh_name,
    _replace_slice_at_path,
    _subst_expr,
    _subst_stmts,
)
from .regions import (
    _build_region_wrapper,
    _collect_nested_labels,
    _enclosing_region_at_path,
)
from .types import LIRTransformError, LIRTransformRecord, _BufSpec


class _StructuralTransformsMixin:
    """Structural island-shaping loop transforms mixed into :class:`LIRSchedule`."""

    if TYPE_CHECKING:
        _kernel: LIRKernel

        def _next(
            self,
            new_kernel: LIRKernel,
            record: LIRTransformRecord,
            *,
            callees: tuple[LIRKernel, ...] | None = None,
            lineage_edge: RegionLineageEdge | None = None,
        ) -> Self: ...
        def _resolve_loop_or_region(
            self,
            target: str | RegionHandle,
            *,
            allow_while: bool = False,
            transform_name: str,
        ) -> tuple[tuple[int | str, ...], int, LIRFor | LIRWhile, str | None]: ...
        def _semantic_id_for_loop(
            self,
            path: tuple[int | str, ...],
            idx: int,
            loop_node: LIRFor,
            parent_reg_id: str | None,
        ) -> tuple[str, str]: ...

    # -----------------------------------------------------------------------
    # Transform 1: stage_gather
    # -----------------------------------------------------------------------

    def stage_gather(
        self,
        loop: str | RegionHandle,
        array: str,
        *,
        index_expr: LIRExpr | str | None = None,
        into: str | None = None,
        region_name: str | None = None,
    ) -> Self:
        """Stage indirect reads ``array[idx[k], ...]`` into a contiguous scratch buffer.

        Hoists a gather preface loop immediately before the compute loop and
        rewrites the compute loop to read contiguously from the scratch buffer,
        turning previously non-affine compute into a brand-new named
        :class:`~loopty.ir.lir.LIRAffineRegion`.

        Refuses loudly (:class:`LIRTransformError`) if ``array`` or any index
        buffer/scalar used by the gather is mutated inside ``loop``.
        """
        path, idx, loop_node, parent_reg_id = self._resolve_loop_or_region(
            loop, allow_while=False, transform_name="stage_gather"
        )
        assert isinstance(loop_node, LIRFor)
        parent_id, region_stem = self._semantic_id_for_loop(
            path, idx, loop_node, parent_reg_id
        )

        step_val = _eval_const_int(loop_node.step)
        if step_val != 1:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): requires unit loop step 1, "
                f"got {loop_node.step!r}"
            )

        vars_scope, bufs_scope = _collect_scope_at_path(self._kernel, path, idx)
        if array not in bufs_scope or bufs_scope[array].is_scalar_alloc:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): {array!r} is not a buffer in scope"
            )
        arr_spec = bufs_scope[array]

        eff = _analyze_effects(loop_node.body)
        if array in eff.bufs_written:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): refused because {array!r} is "
                f"mutated inside loop {loop_node.var!r}"
            )

        # Collect top-level LIRLet bindings inside loop_node.body so we recognize
        # both direct `x[idx[k]]` and `c = idx[k]; ... x[c]`.
        top_lets: dict[str, LIRLet] = {}
        for s in loop_node.body:
            if isinstance(s, LIRLet):
                top_lets[s.name] = s

        int_scope_vars = {k for k, v in vars_scope.items() if v.is_int}
        affine_vars_in_loop = int_scope_vars | {loop_node.var} | set(eff.loop_vars)

        def _expand_lets(e: LIRExpr) -> LIRExpr:
            cur = e
            for _ in range(len(top_lets) + 1):
                ev, _ = _expr_vars_and_bufs(cur)
                sub = {k: top_lets[k].value for k in ev if k in top_lets}
                if not sub:
                    break
                cur = _subst_expr(cur, sub)
            return cur

        def _is_indirect_index(axis_expr: LIRExpr) -> bool:
            expanded = _expand_lets(axis_expr)
            return not is_affine_expr(
                expanded, affine_vars_in_loop, allow_piecewise=False
            )

        def _matches_user_index(axis_expr: LIRExpr) -> bool:
            if index_expr is None:
                return True
            if isinstance(index_expr, str):
                ev, eb = _expr_vars_and_bufs(axis_expr)
                if index_expr in ev or index_expr in eb:
                    return True
                ev2, eb2 = _expr_vars_and_bufs(_expand_lets(axis_expr))
                return index_expr in ev2 or index_expr in eb2
            return axis_expr == index_expr or _expand_lets(axis_expr) == index_expr

        # Find all loads of `array` inside `loop_node.body`.
        arr_loads = [ld for ld in eff.loads if ld.buffer == array]
        if not arr_loads:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): no loads from buffer "
                f"{array!r} found inside loop {loop_node.var!r}"
            )

        # Identify which axis carries the indirect gather index.
        gather_axis: int | None = None
        gather_raw_index: LIRExpr | None = None
        gather_expanded_index: LIRExpr | None = None
        for ld in arr_loads:
            for ax, ax_expr in enumerate(ld.indices):
                if _is_indirect_index(ax_expr) and _matches_user_index(ax_expr):
                    exp_idx = _expand_lets(ax_expr)
                    if gather_axis is None:
                        gather_axis = ax
                        gather_raw_index = ax_expr
                        gather_expanded_index = exp_idx
                    elif gather_axis != ax or gather_expanded_index != exp_idx:
                        raise LIRTransformError(
                            f"stage_gather({loop!r}, {array!r}): multiple distinct "
                            f"indirect gather indices on {array!r} in "
                            f"{loop_node.var!r}; "
                            "specify index_expr=... explicitly"
                        )
        if (
            gather_axis is None
            or gather_expanded_index is None
            or gather_raw_index is None
        ):
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): no indirect read of {array!r} "
                f"matching index_expr={index_expr!r} in loop {loop_node.var!r}"
            )

        # Check that no buffer/scalar referenced by the gather index is mutated.
        idx_vars, idx_bufs = _expr_vars_and_bufs(gather_expanded_index)
        mutated_idx_bufs = idx_bufs & eff.bufs_written
        if mutated_idx_bufs:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): refused because index buffer(s) "
                f"{sorted(mutated_idx_bufs)} are mutated inside loop {loop_node.var!r}"
            )
        mutated_idx_scalars = idx_vars & eff.outer_scalar_writes
        if mutated_idx_scalars:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): refused because index scalar(s) "
                f"{sorted(mutated_idx_scalars)} are mutated in loop {loop_node.var!r}"
            )
        # Ensure gather index does not depend on inner loop variables.
        enclosing_and_cur = set(vars_scope) | {loop_node.var}
        illegal_idx_vars = idx_vars - enclosing_and_cur
        if illegal_idx_vars:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): gather index depends on inner "
                f"loop/local variable(s) {sorted(illegal_idx_vars)} not invariant "
                f"within one iteration of {loop_node.var!r}"
            )

        used_names = _collect_all_names(self._kernel)
        buf_name = into if into is not None else _fresh_name(f"{array}_buf", used_names)
        if into is not None and into in used_names:
            raise LIRTransformError(
                f"stage_gather({loop!r}, {array!r}): scratch buffer name {into!r} "
                "already exists in kernel"
            )
        used_names.add(buf_name)

        # Determine scratch buffer first-axis extent and relative index expression.
        start_c = _eval_const_int(loop_node.start)
        stop_c = _eval_const_int(loop_node.stop)
        preface_stmts: list[LIRStmt] = []
        loop_var_expr = LIRVar(loop_node.var, I64)

        if start_c is not None and stop_c is not None and stop_c > start_c:
            first_dim: LIRExpr = LIRConst(stop_c - start_c, I64)
            rel_idx: LIRExpr = (
                loop_var_expr
                if start_c == 0
                else LIRBinary("-", loop_var_expr, LIRConst(start_c, I64), I64)
            )
        else:
            len_var_name = _fresh_name(f"__{buf_name}_len", used_names)
            raw_len = (
                loop_node.stop
                if start_c == 0
                else LIRBinary("-", loop_node.stop, loop_node.start, I64)
            )
            safe_len = LIRSelect(
                LIRBinary(">", loop_node.stop, loop_node.start, BOOL),
                raw_len,
                LIRConst(1, I64),
                I64,
            )
            preface_stmts.append(LIRLet(len_var_name, safe_len, I64))
            first_dim = LIRVar(len_var_name, I64)
            vars_scope[len_var_name] = I64
            rel_idx = (
                loop_var_expr
                if start_c == 0
                else LIRBinary("-", loop_var_expr, loop_node.start, I64)
            )

        # Build scratch shape: replace gather_axis with first_dim, keep other axes.
        other_axes = [
            (ax, arr_spec.shape[ax])
            for ax in range(len(arr_spec.shape))
            if ax != gather_axis
        ]
        scratch_shape = (first_dim, *(dim for _, dim in other_axes))
        scratch_alloc = LIRAlloc(
            name=buf_name,
            dtype=arr_spec.dtype,
            shape=scratch_shape,
            address_space=AddressSpace.PRIVATE,
        )
        preface_stmts.append(scratch_alloc)
        bufs_scope[buf_name] = _BufSpec(
            name=buf_name,
            dtype=arr_spec.dtype,
            shape=scratch_shape,
            address_space=AddressSpace.PRIVATE,
            readonly=False,
        )

        # Build the gather preface loop using a fresh induction variable so the
        # compute loop uniquely retains `loop_node.var` for downstream transforms
        # such as `chunk_ragged(loop_node.var, ...)`.
        gather_var = _fresh_name(f"__gather_{loop_node.var}", used_names)
        gather_subst = {loop_node.var: LIRVar(gather_var, I64)}
        gather_rel_idx = _subst_expr(rel_idx, gather_subst)
        gather_src_idx = _subst_expr(gather_expanded_index, gather_subst)

        inner_vars: list[str] = []
        for ax, _ in other_axes:
            inner_vars.append(_fresh_name(f"__g_{ax}", used_names))

        src_indices: list[LIRExpr] = []
        dst_indices: list[LIRExpr] = [gather_rel_idx]
        other_pos = 0
        for ax in range(len(arr_spec.shape)):
            if ax == gather_axis:
                src_indices.append(gather_src_idx)
            else:
                vexpr = LIRVar(inner_vars[other_pos], I64)
                src_indices.append(vexpr)
                dst_indices.append(vexpr)
                other_pos += 1

        gather_innermost: LIRStmt = LIRStore(
            buffer=buf_name,
            indices=tuple(dst_indices),
            value=LIRLoad(
                buffer=array,
                indices=tuple(src_indices),
                dtype=arr_spec.dtype,
                address_space=arr_spec.address_space,
            ),
            address_space=AddressSpace.PRIVATE,
        )
        gather_body: tuple[LIRStmt, ...] = (gather_innermost,)
        for vname, (_, dim_expr) in reversed(
            list(zip(inner_vars, other_axes, strict=True))
        ):
            gather_body = (
                LIRFor(var=vname, start=0, stop=dim_expr, step=1, body=gather_body),
            )
        gather_loop = LIRFor(
            var=gather_var,
            start=loop_node.start,
            stop=loop_node.stop,
            step=loop_node.step,
            body=gather_body,
        )
        preface_stmts.append(gather_loop)

        # Rewrite matching indirect loads of `array` inside loop body to `buf_name`.
        def _rewrite_expr(e: LIRExpr) -> LIRExpr:
            if (
                isinstance(e, LIRLoad)
                and e.buffer == array
                and len(e.indices) == len(arr_spec.shape)
            ):
                if _expand_lets(e.indices[gather_axis]) == gather_expanded_index:
                    new_indices = (
                        rel_idx,
                        *(
                            _rewrite_expr(e.indices[ax])
                            for ax in range(len(e.indices))
                            if ax != gather_axis
                        ),
                    )
                    return LIRLoad(
                        buffer=buf_name,
                        indices=new_indices,
                        dtype=e.dtype,
                        address_space=AddressSpace.PRIVATE,
                    )
            if isinstance(e, LIRUnary):
                return LIRUnary(e.op, _rewrite_expr(e.operand), e.dtype)
            if isinstance(e, LIRBinary):
                return LIRBinary(
                    e.op, _rewrite_expr(e.left), _rewrite_expr(e.right), e.dtype
                )
            if isinstance(e, LIRSelect):
                return LIRSelect(
                    _rewrite_expr(e.cond),
                    _rewrite_expr(e.then_val),
                    _rewrite_expr(e.else_val),
                    e.dtype,
                )
            if isinstance(e, LIRLoad):
                return LIRLoad(
                    e.buffer,
                    tuple(_rewrite_expr(i) for i in e.indices),
                    e.dtype,
                    e.address_space,
                )
            if isinstance(e, LIRCall):
                return LIRCall(e.func, tuple(_rewrite_expr(a) for a in e.args), e.dtype)
            if isinstance(e, LIRCast):
                return LIRCast(_rewrite_expr(e.expr), e.dtype)
            return e

        def _rewrite_stmts(block: Sequence[LIRStmt]) -> tuple[LIRStmt, ...]:
            out: list[LIRStmt] = []
            for s in block:
                if isinstance(s, LIRAlloc):
                    out.append(
                        replace(
                            s,
                            shape=tuple(_rewrite_expr(d) for d in s.shape),
                            init=None if s.init is None else _rewrite_expr(s.init),
                        )
                    )
                elif isinstance(s, LIRLet):
                    out.append(replace(s, value=_rewrite_expr(s.value)))
                elif isinstance(s, LIRStore):
                    out.append(
                        replace(
                            s,
                            indices=tuple(_rewrite_expr(i) for i in s.indices),
                            value=_rewrite_expr(s.value),
                        )
                    )
                elif isinstance(s, LIRAtomic):
                    out.append(
                        replace(
                            s,
                            indices=tuple(_rewrite_expr(i) for i in s.indices),
                            value=_rewrite_expr(s.value),
                        )
                    )
                elif isinstance(s, LIRFor):
                    out.append(
                        replace(
                            s,
                            start=_rewrite_expr(s.start),
                            stop=_rewrite_expr(s.stop),
                            step=_rewrite_expr(s.step),
                            body=_rewrite_stmts(s.body),
                        )
                    )
                elif isinstance(s, LIRWhile):
                    out.append(
                        replace(
                            s,
                            cond=_rewrite_expr(s.cond),
                            body=_rewrite_stmts(s.body),
                            max_iters=(
                                None
                                if s.max_iters is None
                                else _rewrite_expr(s.max_iters)
                            ),
                        )
                    )
                elif isinstance(s, LIRIf):
                    out.append(
                        replace(
                            s,
                            cond=_rewrite_expr(s.cond),
                            then_body=_rewrite_stmts(s.then_body),
                            else_body=_rewrite_stmts(s.else_body),
                        )
                    )
                elif isinstance(s, LIRAffineRegion):
                    out.append(replace(s, body=_rewrite_stmts(s.body)))
                else:
                    out.append(s)
            return tuple(out)

        rewritten_body = list(_rewrite_stmts(loop_node.body))
        # Prune top-level dead LIRLets whose bound var is no longer used.
        pruned_body: list[LIRStmt] = []
        for s_idx, s in enumerate(rewritten_body):
            if isinstance(s, LIRLet):
                tail_eff = _analyze_effects(rewritten_body[s_idx + 1 :])
                if s.name not in tail_eff.vars_read:
                    continue
            pruned_body.append(s)

        compute_loop = replace(loop_node, body=tuple(pruned_body))

        # Check if compute_loop is now a pure affine island -> wrap in LIRAffineRegion!
        post_int_vars = {k for k, v in vars_scope.items() if v.is_int}
        compute_eff = _analyze_effects((compute_loop,))
        gather_id = f"{region_stem}.gather"
        compute_id = (
            region_name
            if region_name is not None
            else f"{region_stem}.compute"
        )
        # Wrap gather_loop in a named non-affine region handle for lineage tracking.
        gather_stmt: LIRStmt = LIRAffineRegion(
            name=gather_id,
            body=(gather_loop,),
            anchor_kind="transform",
        )
        preface_stmts[-1] = gather_stmt

        regions_created: tuple[str, ...] = ()
        compute_stmt: LIRStmt = compute_loop
        compute_is_affine = (
            is_affine_region((compute_loop,), affine_vars=post_int_vars)
            and not compute_eff.outer_scalar_writes
            and not compute_eff.atomics
            and not compute_eff.has_barrier
        )
        if compute_is_affine:
            compute_stmt = _build_region_wrapper(
                compute_id,
                (compute_loop,),
                vars_scope,
                bufs_scope,
                tuple(p.name for p in self._kernel.params),
            )
            regions_created = (compute_id,)
        else:
            compute_stmt = LIRAffineRegion(
                name=compute_id,
                body=(compute_loop,),
                anchor_kind="transform",
            )

        # If loop_node was the sole statement inside an explicit region shell
        # (e.g. `with region("core"):`), unwrap the shell so `core` is cleanly
        # replaced by `(core.gather, core.compute)` in the lineage DAG!
        replace_path = path
        replace_slice = (idx, idx + 1)
        enc = _enclosing_region_at_path(self._kernel, path, idx)
        if enc is not None:
            replace_path, enc_idx, _enc_reg = enc
            replace_slice = (enc_idx, enc_idx + 1)

        new_body = _replace_slice_at_path(
            self._kernel.body,
            replace_path,
            replace_slice,
            (*preface_stmts, compute_stmt),
        )
        new_kernel = replace(self._kernel, body=new_body)
        lineage_edge = RegionLineageEdge(
            transform="stage_gather",
            parents=(parent_id,),
            children=(gather_id, compute_id),
            child_statuses=(
                (gather_id, NON_AFFINE_STATUS),
                (compute_id, AFFINE_STATUS if compute_is_affine else NON_AFFINE_STATUS),
            ),
            details=f"staged gather of {array!r} into {buf_name!r}",
        )
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="stage_gather",
                target=f"{loop}:{array}->{buf_name}",
                evidence="structural-checked",
                details=(
                    f"staged indirect gather of {array!r} into {buf_name!r} "
                    f"for loop {loop_node.var!r}"
                ),
                regions_created=regions_created,
            ),
            lineage_edge=lineage_edge,
        )

    # -----------------------------------------------------------------------
    # Transform 2: fission (supports numeric split_at OR label-based at=...)
    # -----------------------------------------------------------------------

    def fission(
        self,
        loop: str | RegionHandle,
        split_at: int | None = None,
        *,
        at: str | None = None,
        names: tuple[str | None, str | None] | None = None,
    ) -> Self:
        """Split a loop body at ``split_at`` (index) or ``at`` (``# @label:`` anchor).

        Checks lexical def-use crossing, scalar-alloc mutations, barriers, and
        backward/output array dependences across the split point, refusing
        loudly (:class:`LIRTransformError`) when unsafe. Records deterministic
        region lineage ``r -> (r.0, r.1)`` (or explicit ``names``) and classifies
        every piece as ``affine (ISL-ready)`` vs ``non-affine``.
        """
        if split_at is not None and at is not None:
            raise LIRTransformError(
                f"fission({loop!r}): specify either split_at or at=..., not both"
            )
        if split_at is None and at is None:
            raise LIRTransformError(
                f"fission({loop!r}): requires either split_at=<int> or at=<label>"
            )

        path, idx, loop_node, parent_reg_id = self._resolve_loop_or_region(
            loop, allow_while=False, transform_name="fission"
        )
        assert isinstance(loop_node, LIRFor)
        parent_id, region_stem = self._semantic_id_for_loop(
            path, idx, loop_node, parent_reg_id
        )

        body_len = len(loop_node.body)
        if at is not None:
            found_pos: int | None = None
            avail_labels: list[str] = []
            for s_idx, st in enumerate(loop_node.body):
                if isinstance(st, LIRAffineRegion):
                    avail_labels.append(st.name)
                    if st.name == at:
                        found_pos = s_idx
                        break
                    nested = _collect_nested_labels(st.body)
                    avail_labels.extend(nested)
                    if at in nested:
                        found_pos = s_idx
                        break
            if found_pos is None:
                raise LIRTransformError(
                    f"fission({loop!r}, at={at!r}): anchor/label {at!r} not found "
                    f"in loop {loop_node.var!r}; available anchors: {avail_labels}"
                )
            pos = found_pos
            if not (0 < pos < body_len):
                raise LIRTransformError(
                    f"fission({loop!r}, at={at!r}): anchor {at!r} is at index {pos} "
                    f"of {body_len} statements (cannot produce two non-empty halves)"
                )
        else:
            assert split_at is not None
            pos = split_at + body_len if split_at < 0 else split_at
            if not (0 < pos < body_len):
                raise LIRTransformError(
                    f"fission({loop!r}, {split_at}): split_at must satisfy "
                    f"0 < split_at < {body_len}"
                )

        part1 = loop_node.body[:pos]
        part2 = loop_node.body[pos:]

        eff1 = _analyze_effects(part1)
        eff2 = _analyze_effects(part2)

        if eff1.has_barrier or eff2.has_barrier:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): cannot split loop with LIRBarrier"
            )

        # 1. Check lexical variable/local-buffer crossing from part1 -> part2.
        escaping_vars = (eff1.vars_defined | eff1.local_scalar_allocs) & eff2.vars_read
        if escaping_vars:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): statements after split_at read "
                f"loop-local binding(s) {sorted(escaping_vars)} defined before split_at"
            )
        escaping_bufs = eff1.local_bufs & (eff2.bufs_read | eff2.bufs_written)
        if escaping_bufs:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): statements after split_at access "
                f"loop-local buffer(s) {sorted(escaping_bufs)} from before split_at"
            )

        # 2. Check enclosing scalar alloc writes.
        shared_scalars = (
            eff2.outer_scalar_writes & (eff1.vars_read | eff1.outer_scalar_writes)
        ) | (eff1.outer_scalar_writes & eff2.vars_read)
        if shared_scalars:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): refused due to loop-carried "
                f"dependence on scalar allocation(s) {sorted(shared_scalars)}"
            )

        # 3. Check loop bounds not mutated by either half.
        bound_vars, bound_bufs = loop_bound_vars_and_bufs(loop_node)
        mutated_bounds = bound_bufs & (eff1.bufs_written | eff2.bufs_written)
        if mutated_bounds:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): loop bounds read buffer(s) "
                f"{sorted(mutated_bounds)} mutated inside the loop"
            )
        mutated_bound_scalars = bound_vars & (
            eff1.outer_scalar_writes | eff2.outer_scalar_writes
        )
        if mutated_bound_scalars:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): loop bounds read scalar(s) "
                f"{sorted(mutated_bound_scalars)} mutated inside the loop"
            )

        vars_scope, bufs_scope = _collect_scope_at_path(self._kernel, path, idx)
        int_vars = {k for k, v in vars_scope.items() if v.is_int}

        # 4-6. Full cross-iteration array dependence checks across split_at:
        #   - W2 <-> R1 (backward true dependence: part2 writes, later part1 reads)
        #   - W1 <-> W2 (output / WAW dependence across iterations)
        #   - W1 <-> R2 (carried anti-dependence / WAR: part2 reads cell that a
        #     later iteration of part1 overwrites, e.g. a[i]=...; y[i]=a[i+1])
        w2_r1_deps, waw_deps, war_deps = check_split_merge_array_dependences(
            part1,
            part2,
            loop_node,
            invariant_vars=int_vars,
            outer_mutated_scalars=eff1.outer_scalar_writes | eff2.outer_scalar_writes,
        )
        if w2_r1_deps:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): refused due to backward "
                f"dependence on buffer(s) {w2_r1_deps} (written after "
                "split_at and read before split_at across iterations)"
            )
        if waw_deps:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): refused due to output (WAW) "
                f"dependence on buffer(s) {waw_deps} written on both "
                "sides of split_at"
            )
        if war_deps:
            raise LIRTransformError(
                f"fission({loop!r}, {split_at}): refused due to loop-carried "
                f"anti (WAR) dependence on buffer(s) {war_deps} (read after "
                "split_at before a later iteration overwrites it before split_at)"
            )

        param_order = tuple(p.name for p in self._kernel.params)

        name1 = names[0] if names is not None and len(names) >= 1 else None
        name2 = names[1] if names is not None and len(names) >= 2 else None

        loop1 = replace(loop_node, body=part1)
        loop2 = replace(loop_node, body=part2)

        out_stmts: list[LIRStmt] = []
        created: list[str] = []
        child_ids: list[str] = []
        child_statuses: list[tuple[str, str]] = []
        for idx_half, (half_loop, half_name) in enumerate(
            ((loop1, name1), (loop2, name2))
        ):
            heff = _analyze_effects((half_loop,))
            is_aff_half = (
                is_affine_region((half_loop,), affine_vars=int_vars)
                and not heff.outer_scalar_writes
                and not heff.atomics
                and not heff.has_barrier
            )
            default_id = f"{region_stem}.{idx_half}"
            if is_aff_half:
                rname = half_name if half_name is not None else default_id
                out_stmts.append(
                    _build_region_wrapper(
                        rname, (half_loop,), vars_scope, bufs_scope, param_order
                    )
                )
                created.append(rname)
                child_ids.append(rname)
                child_statuses.append((rname, AFFINE_STATUS))
            else:
                rname = half_name if half_name is not None else default_id
                if names is None or half_name is not None:
                    out_stmts.append(
                        LIRAffineRegion(
                            name=rname,
                            body=(half_loop,),
                            anchor_kind="transform",
                        )
                    )
                else:
                    out_stmts.append(half_loop)
                child_ids.append(rname)
                child_statuses.append((rname, NON_AFFINE_STATUS))

        replace_path = path
        replace_slice = (idx, idx + 1)
        enc = _enclosing_region_at_path(self._kernel, path, idx)
        if enc is not None:
            replace_path, enc_idx, _enc_reg = enc
            replace_slice = (enc_idx, enc_idx + 1)

        new_body = _replace_slice_at_path(
            self._kernel.body, replace_path, replace_slice, out_stmts
        )
        new_kernel = replace(self._kernel, body=new_body)
        split_label = f"at={at!r}" if at is not None else f"index {pos}"
        lineage_edge = RegionLineageEdge(
            transform="fission",
            parents=(parent_id,),
            children=tuple(child_ids),
            child_statuses=tuple(child_statuses),
            details=f"split {parent_id!r} at {split_label}",
        )
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="fission",
                target=f"{loop}@{at if at is not None else pos}",
                evidence="structural-checked",
                details=f"split loop {loop_node.var!r} at {split_label}",
                regions_created=tuple(created),
            ),
            lineage_edge=lineage_edge,
        )

    # -----------------------------------------------------------------------
    # Transform 2b: fuse (adjacent sibling loops / regions -> a+b)
    # -----------------------------------------------------------------------

    def fuse(
        self,
        first: str | RegionHandle,
        second: str | RegionHandle,
        *,
        name: str | None = None,
    ) -> Self:
        """Fuse two adjacent sibling loops/regions with identical bounds.

        Checks backward/WAW array dependences across the fused body and records
        the lineage merge edge ``(a, b) -> a+b`` (or explicit ``name``).
        """
        p1, i1, loop1, reg1 = self._resolve_loop_or_region(
            first, allow_while=False, transform_name="fuse"
        )
        p2, i2, loop2, reg2 = self._resolve_loop_or_region(
            second, allow_while=False, transform_name="fuse"
        )
        assert isinstance(loop1, LIRFor) and isinstance(loop2, LIRFor)

        # Normalize to enclosing region wrappers if each loop is wrapped alone.
        enc1 = _enclosing_region_at_path(self._kernel, p1, i1)
        enc2 = _enclosing_region_at_path(self._kernel, p2, i2)
        rp1, ri1 = (enc1[0], enc1[1]) if enc1 is not None else (p1, i1)
        rp2, ri2 = (enc2[0], enc2[1]) if enc2 is not None else (p2, i2)

        if rp1 != rp2 or ri2 != ri1 + 1:
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): loops must be adjacent sibling "
                "statements in the same block"
            )
        if (
            loop1.start != loop2.start
            or loop1.stop != loop2.stop
            or loop1.step != loop2.step
        ):
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): loop bounds do not match "
                f"({loop1.start}..{loop1.stop}:{loop1.step} vs "
                f"{loop2.start}..{loop2.stop}:{loop2.step})"
            )

        body2 = (
            _subst_stmts(loop2.body, {loop2.var: LIRVar(loop1.var, I64)})
            if loop2.var != loop1.var
            else loop2.body
        )
        eff1 = _analyze_effects(loop1.body)
        eff2 = _analyze_effects(body2)
        if eff1.has_barrier or eff2.has_barrier:
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): cannot fuse loops containing LIRBarrier"
            )
        # Check loop bounds not mutated by either loop (fusing evaluates bounds once).
        bound_vars, bound_bufs = loop_bound_vars_and_bufs(loop1)
        mutated_bounds = bound_bufs & (eff1.bufs_written | eff2.bufs_written)
        if mutated_bounds:
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): loop bounds read buffer(s) "
                f"{sorted(mutated_bounds)} mutated inside the loops"
            )
        mutated_bound_scalars = bound_vars & (
            eff1.outer_scalar_writes | eff2.outer_scalar_writes
        )
        if mutated_bound_scalars:
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): loop bounds read scalar(s) "
                f"{sorted(mutated_bound_scalars)} mutated inside the loops"
            )
        # Check enclosing scalar alloc dependences across the two loops.
        shared_scalars = (
            eff1.outer_scalar_writes & (eff2.vars_read | eff2.outer_scalar_writes)
        ) | (eff2.outer_scalar_writes & eff1.vars_read)
        if shared_scalars:
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): refused due to loop-carried "
                f"dependence on scalar allocation(s) {sorted(shared_scalars)}"
            )

        vars_scope, bufs_scope = _collect_scope_at_path(self._kernel, rp1, ri1)
        int_vars = {k for k, v in vars_scope.items() if v.is_int}

        # Check all three fusion-preventing array dependence classes:
        #   - R1 <-> W2 (WAR: loop2 writes before a later loop1 iter reads)
        #   - W1 <-> W2 (WAW: loop1 overwrites after an earlier loop2 write)
        #   - W1 <-> R2 (RAW: loop2 reads before a later loop1 iter writes)
        war_deps, waw_deps, raw_deps = check_split_merge_array_dependences(
            loop1.body,
            body2,
            loop1,
            invariant_vars=int_vars,
            outer_mutated_scalars=eff1.outer_scalar_writes | eff2.outer_scalar_writes,
        )
        if raw_deps:
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): refused due to true (RAW) "
                f"dependence on buffer(s) {raw_deps} (second loop reads a cell "
                "written by a later iteration of the first loop)"
            )
        if war_deps:
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): refused due to anti (WAR) "
                f"dependence on buffer(s) {war_deps} (second loop overwrites a "
                "cell read by a later iteration of the first loop)"
            )
        if waw_deps:
            raise LIRTransformError(
                f"fuse({first!r}, {second!r}): refused due to output (WAW) "
                f"dependence on buffer(s) {waw_deps} (both loops write conflicting "
                "elements across iterations)"
            )

        id1, stem1 = self._semantic_id_for_loop(p1, i1, loop1, reg1)
        id2, stem2 = self._semantic_id_for_loop(p2, i2, loop2, reg2)
        fused_id = name if name is not None else f"{stem1}+{stem2}"

        fused_loop = replace(
            loop1,
            body=(*loop1.body, *body2),
            parallel=loop1.parallel and loop2.parallel,
        )
        feff = _analyze_effects((fused_loop,))
        fused_is_affine = (
            is_affine_region((fused_loop,), affine_vars=int_vars)
            and not feff.outer_scalar_writes
            and not feff.atomics
            and not feff.has_barrier
        )
        param_order = tuple(p.name for p in self._kernel.params)
        if fused_is_affine:
            fused_stmt: LIRStmt = _build_region_wrapper(
                fused_id, (fused_loop,), vars_scope, bufs_scope, param_order
            )
        else:
            fused_stmt = LIRAffineRegion(
                name=fused_id,
                body=(fused_loop,),
                anchor_kind="transform",
            )

        new_body = _replace_slice_at_path(
            self._kernel.body, rp1, (ri1, ri2 + 1), (fused_stmt,)
        )
        new_kernel = replace(self._kernel, body=new_body)
        lineage_edge = RegionLineageEdge(
            transform="fuse",
            parents=(id1, id2),
            children=(fused_id,),
            child_statuses=(
                (fused_id, AFFINE_STATUS if fused_is_affine else NON_AFFINE_STATUS),
            ),
            details=f"fused ({id1!r}, {id2!r}) into {fused_id!r}",
        )
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="fuse",
                target=f"{id1}+{id2}",
                evidence="structural-checked",
                details=f"fused adjacent loops into {fused_id!r}",
                regions_created=(fused_id,) if fused_is_affine else (),
            ),
            lineage_edge=lineage_edge,
        )

    # -----------------------------------------------------------------------
    # Transform 3: chunk_ragged
    # -----------------------------------------------------------------------

    def chunk_ragged(
        self,
        loop: str,
        chunk_size: int,
        *,
        region_name: str | None = None,
        outer_var: str | None = None,
        inner_var: str | None = None,
    ) -> Self:
        """Strip-mine a ragged loop into a fixed-size ``chunk_size`` tile + epilogue.

        Transforms ``for p = start; p < end; p += 1 { body(p) }`` into a
        full-chunk loop ``for p0 = start; p0 < full_end; p0 += chunk_size``
        containing a fixed-shape inner loop ``for dp = 0; dp < chunk_size; dp += 1``
        (wrapped in a named :class:`LIRAffineRegion` whenever strictly affine)
        followed by a clean ragged epilogue ``for p = full_end; p < end; p += 1``.
        """
        if (
            not isinstance(chunk_size, int)
            or isinstance(chunk_size, bool)
            or chunk_size < 2
        ):
            raise LIRTransformError(
                f"chunk_ragged({loop!r}, {chunk_size!r}): chunk_size must be an "
                "integer >= 2"
            )

        path, idx, loop_node, parent_reg_id = self._resolve_loop_or_region(
            loop, allow_while=False, transform_name="chunk_ragged"
        )
        assert isinstance(loop_node, LIRFor)
        parent_id, region_stem = self._semantic_id_for_loop(
            path, idx, loop_node, parent_reg_id
        )

        step_val = _eval_const_int(loop_node.step)
        if step_val != 1:
            raise LIRTransformError(
                f"chunk_ragged({loop!r}, {chunk_size}): requires unit step 1, "
                f"got {loop_node.step!r}"
            )

        eff = _analyze_effects(loop_node.body)
        bound_vars: set[str] = set()
        bound_bufs: set[str] = set()
        for be in (loop_node.start, loop_node.stop):
            bv, bb = _expr_vars_and_bufs(be)
            bound_vars.update(bv)
            bound_bufs.update(bb)
        if bound_bufs & eff.bufs_written:
            raise LIRTransformError(
                f"chunk_ragged({loop!r}, {chunk_size}): loop bounds read buffer(s) "
                f"{sorted(bound_bufs & eff.bufs_written)} mutated in loop body"
            )
        if bound_vars & eff.outer_scalar_writes:
            raise LIRTransformError(
                f"chunk_ragged({loop!r}, {chunk_size}): loop bounds read scalar(s) "
                f"{sorted(bound_vars & eff.outer_scalar_writes)} mutated in loop body"
            )

        vars_scope, bufs_scope = _collect_scope_at_path(self._kernel, path, idx)
        used_names = _collect_all_names(self._kernel)

        p_name = loop_node.var
        p0_name = (
            outer_var
            if outer_var is not None
            else _fresh_name(f"{p_name}_chunk", used_names)
        )
        dp_name = (
            inner_var
            if inner_var is not None
            else _fresh_name(f"d{p_name}", used_names)
        )
        if p0_name == dp_name or p0_name == p_name or dp_name == p_name:
            raise LIRTransformError(
                f"chunk_ragged({loop!r}, {chunk_size}): outer_var={p0_name!r}, "
                f"inner_var={dp_name!r}, and loop var {p_name!r} must be distinct"
            )
        used_names.update({p0_name, dp_name})

        start_let_name = _fresh_name(f"__{p_name}_start", used_names)
        stop_let_name = _fresh_name(f"__{p_name}_stop", used_names)
        len_let_name = _fresh_name(f"__{p_name}_len", used_names)
        full_end_name = _fresh_name(f"__{p_name}_full_end", used_names)

        start_v = LIRVar(start_let_name, I64)
        stop_v = LIRVar(stop_let_name, I64)
        len_v = LIRVar(len_let_name, I64)
        full_end_v = LIRVar(full_end_name, I64)
        cs_c = LIRConst(chunk_size, I64)

        preface: list[LIRStmt] = [
            LIRLet(start_let_name, loop_node.start, I64),
            LIRLet(stop_let_name, loop_node.stop, I64),
            LIRLet(
                len_let_name,
                LIRSelect(
                    LIRBinary(">", stop_v, start_v, BOOL),
                    LIRBinary("-", stop_v, start_v, I64),
                    LIRConst(0, I64),
                    I64,
                ),
                I64,
            ),
            LIRLet(
                full_end_name,
                LIRBinary(
                    "+",
                    start_v,
                    LIRBinary("*", LIRBinary("//", len_v, cs_c, I64), cs_c, I64),
                    I64,
                ),
                I64,
            ),
        ]

        # Substitute p -> p0 + dp inside the fixed-size inner tile.
        p_shifted = LIRBinary("+", LIRVar(p0_name, I64), LIRVar(dp_name, I64), I64)
        inner_body = _subst_stmts(loop_node.body, {p_name: p_shifted})
        inner_loop = LIRFor(
            var=dp_name,
            start=0,
            stop=chunk_size,
            step=1,
            body=inner_body,
        )

        # Wrap inner_loop in LIRAffineRegion if it is strictly quasi-affine!
        inner_vars_scope = dict(vars_scope)
        for nm in (start_let_name, stop_let_name, len_let_name, full_end_name, p0_name):
            inner_vars_scope[nm] = I64
        inner_int_vars = {k for k, v in inner_vars_scope.items() if v.is_int}
        inner_eff = _analyze_effects((inner_loop,))

        regions_created: tuple[str, ...] = ()
        main_id = (
            region_name if region_name is not None else f"{region_stem}.main_tile"
        )
        tail_id = f"{region_stem}.tail"
        tile_is_affine = (
            is_affine_region((inner_loop,), affine_vars=inner_int_vars)
            and not inner_eff.outer_scalar_writes
            and not inner_eff.atomics
            and not inner_eff.has_barrier
        )
        tile_stmt: LIRStmt = inner_loop
        if tile_is_affine:
            tile_stmt = _build_region_wrapper(
                main_id,
                (inner_loop,),
                inner_vars_scope,
                bufs_scope,
                tuple(p.name for p in self._kernel.params),
            )
            regions_created = (main_id,)
        elif region_name is None:
            tile_stmt = LIRAffineRegion(
                name=main_id,
                body=(inner_loop,),
                anchor_kind="transform",
            )

        chunk_loop = LIRFor(
            var=p0_name,
            start=start_v,
            stop=full_end_v,
            step=cs_c,
            body=(tile_stmt,),
            parallel=loop_node.parallel,
        )
        epilogue_loop = LIRFor(
            var=p_name,
            start=full_end_v,
            stop=stop_v,
            step=1,
            body=loop_node.body,
        )
        tail_eff = _analyze_effects((epilogue_loop,))
        tail_is_affine = (
            is_affine_region((epilogue_loop,), affine_vars=inner_int_vars)
            and not tail_eff.outer_scalar_writes
            and not tail_eff.atomics
            and not tail_eff.has_barrier
        )
        epilogue_stmt: LIRStmt = epilogue_loop
        if region_name is None:
            if tail_is_affine:
                epilogue_stmt = _build_region_wrapper(
                    tail_id,
                    (epilogue_loop,),
                    inner_vars_scope,
                    bufs_scope,
                    tuple(p.name for p in self._kernel.params),
                )
                regions_created = (*regions_created, tail_id)
            else:
                epilogue_stmt = LIRAffineRegion(
                    name=tail_id,
                    body=(epilogue_loop,),
                    anchor_kind="transform",
                )

        # If loop_node was the sole statement inside an explicit LIRAffineRegion,
        # unwrap that enclosing region so the chunked loop preface (which uses
        # LIRSelect for empty-row safety) does not leave a stale region shell.
        replace_path = path
        replace_slice = (idx, idx + 1)
        enc = _enclosing_region_at_path(self._kernel, path, idx)
        if enc is not None:
            replace_path, enc_idx, _enc_reg = enc
            replace_slice = (enc_idx, enc_idx + 1)

        new_body = _replace_slice_at_path(
            self._kernel.body,
            replace_path,
            replace_slice,
            (*preface, chunk_loop, epilogue_stmt),
        )
        new_kernel = replace(self._kernel, body=new_body)
        lineage_edge = RegionLineageEdge(
            transform="chunk_ragged",
            parents=(parent_id,),
            children=(main_id, tail_id),
            child_statuses=(
                (main_id, AFFINE_STATUS if tile_is_affine else NON_AFFINE_STATUS),
                (tail_id, AFFINE_STATUS if tail_is_affine else NON_AFFINE_STATUS),
            ),
            details=f"chunked {parent_id!r} with chunk_size={chunk_size}",
        )
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="chunk_ragged",
                target=f"{loop}//{chunk_size}",
                evidence="structural-checked",
                details=(
                    f"chunked ragged loop {p_name!r} with chunk_size={chunk_size} "
                    f"(outer={p0_name!r}, inner={dp_name!r})"
                ),
                regions_created=regions_created,
            ),
            lineage_edge=lineage_edge,
        )
