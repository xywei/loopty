# SPDX-License-Identifier: MIT
"""Multi-layer LIR schedule transforms for Loopty v0.19.0.

Implements the four RFC multi-layer transforms on ``LIRSchedule``:
1. ``apply_schedule_dynamic`` — OpenMP ``schedule(guided|dynamic|worksteal[, chunk])``
   metadata checked via structural disjointness, ``DisjointWriteContract``, or waiver.
2. ``apply_double_buffer`` — expands a staged temporary buffer into a ``stages``-deep
   ping-pong ring buffer ``buf[step % stages, ...]`` with liveness/size verification.
3. ``apply_overlap_comm`` — structures async halo exchange
   (``halo.post`` -> ``interior`` -> ``halo.wait`` [Waitall barrier] -> ``boundary``)
   with static write-slice disjointness and wait-before-boundary-read checks.
4. ``apply_split_roles`` — models warp-group / heterogeneous producer-consumer role
   split with explicit ``barrier_stages``-deep shared barriers and race checks.

Design invariants:
- Layer L0 (``loopty.ir``): zero ``loopy``, ``islpy``, ``numpy``, or higher-layer
  ``loopty`` imports.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

from loopty.ir.lir import (
    I64,
    AddressSpace,
    LIRAffineRegion,
    LIRAlloc,
    LIRAtomic,
    LIRBarrier,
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
    LIRSelect,
    LIRStmt,
    LIRStore,
    LIRUnary,
    LIRVar,
    LIRWhile,
    _eval_const_int,
    is_affine_region,
)
from loopty.ir.region_lineage import (
    AFFINE_STATUS,
    NON_AFFINE_STATUS,
    AmbiguousRegionError,
    RegionHandle,
    RegionLineageEdge,
)

if TYPE_CHECKING:
    from loopty.ir.lir_schedule import DisjointWriteContract, LIRSchedule

__all__ = [
    "VALID_DYNAMIC_POLICIES",
    "apply_double_buffer",
    "apply_overlap_comm",
    "apply_schedule_dynamic",
    "apply_split_roles",
]

VALID_DYNAMIC_POLICIES: frozenset[str] = frozenset({"guided", "dynamic", "worksteal"})


# ---------------------------------------------------------------------------
# Shared Path, Region & Uniformity Helpers
# ---------------------------------------------------------------------------


def _get_block_at_path(
    kernel: LIRKernel, path: tuple[int | str, ...]
) -> tuple[LIRStmt, ...]:
    block: tuple[LIRStmt, ...] = kernel.body
    for k in range(0, len(path), 2):
        p_i, p_b = path[k], path[k + 1]
        assert isinstance(p_i, int) and isinstance(p_b, str)
        node = block[p_i]
        if p_b in ("for", "while", "region"):
            block = node.body  # type: ignore[union-attr]
        elif p_b == "then":
            assert isinstance(node, LIRIf)
            block = node.then_body
        elif p_b == "else":
            assert isinstance(node, LIRIf)
            block = node.else_body
    return block


def _mark_enclosing_whiles_uniform(
    stmts: tuple[LIRStmt, ...], path: tuple[int | str, ...]
) -> tuple[LIRStmt, ...]:
    """Mark enclosing ``LIRWhile`` loops on ``path`` uniform for barriers."""
    if not path:
        return stmts
    idx, branch, rest = path[0], path[1], path[2:]
    assert isinstance(idx, int) and isinstance(branch, str)
    node = stmts[idx]
    out = list(stmts)
    if branch == "for":
        assert isinstance(node, LIRFor)
        out[idx] = replace(node, body=_mark_enclosing_whiles_uniform(node.body, rest))
    elif branch == "while":
        assert isinstance(node, LIRWhile)
        out[idx] = replace(
            node, uniform=True, body=_mark_enclosing_whiles_uniform(node.body, rest)
        )
    elif branch == "then":
        assert isinstance(node, LIRIf)
        out[idx] = replace(
            node, then_body=_mark_enclosing_whiles_uniform(node.then_body, rest)
        )
    elif branch == "else":
        assert isinstance(node, LIRIf)
        out[idx] = replace(
            node, else_body=_mark_enclosing_whiles_uniform(node.else_body, rest)
        )
    elif branch == "region":
        assert isinstance(node, LIRAffineRegion)
        out[idx] = replace(node, body=_mark_enclosing_whiles_uniform(node.body, rest))
    return tuple(out)


def _resolve_region_in_schedule(
    sched: LIRSchedule, target: str | RegionHandle, *, transform_name: str
) -> Any:
    from loopty.ir.lir_schedule import LIRTransformError

    query = (
        (target.hierarchical_path or target.id)
        if isinstance(target, RegionHandle)
        else target
    )
    if sched._lineage.is_stale(query):
        raise sched._lineage.make_stale_error(query)
    all_regs = sched._all_region_infos()
    exact = [
        r
        for r in all_regs
        if r.name == query or (r.hierarchical_path and r.hierarchical_path == query)
    ]
    if len(exact) == 1:
        return exact[0]
    matches = [r for r in all_regs if r.to_handle().matches_name(query)]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise AmbiguousRegionError(
            f"{transform_name}: region query {query!r} matched "
            f"{len(matches)} regions:\n  "
            + "\n  ".join(r.to_handle().summary_line() for r in matches),
            matches=[r.to_handle() for r in matches],
            selector={"name": query},
        )
    avail = [r.hierarchical_path or r.name for r in all_regs]
    raise LIRTransformError(
        f"{transform_name}: region {query!r} not found; active regions: {avail}"
    )


# ---------------------------------------------------------------------------
# Transform 1: schedule_dynamic
# ---------------------------------------------------------------------------


def apply_schedule_dynamic(
    sched: LIRSchedule,
    loop: str | RegionHandle,
    *,
    policy: str = "guided",
    chunk: int | None = None,
    contract: DisjointWriteContract | None = None,
    waive_reason: str | None = None,
) -> LIRSchedule:
    """Attach dynamic/guided/worksteal OpenMP schedule metadata to a loop."""
    from loopty.ir.lir_schedule import (
        DisjointWriteContract,
        LIRTransformError,
        LIRTransformRecord,
        _analyze_effects,
        _collect_scope_at_path,
        _expr_linear_form,
        _normalize_zero_offset,
        _replace_slice_at_path,
    )

    if policy not in VALID_DYNAMIC_POLICIES:
        raise LIRTransformError(
            f"schedule_dynamic({loop!r}): invalid policy {policy!r}; "
            f"expected one of {sorted(VALID_DYNAMIC_POLICIES)}"
        )
    if chunk is not None and (
        isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1
    ):
        raise LIRTransformError(
            f"schedule_dynamic({loop!r}): chunk must be a positive int or None, "
            f"got {chunk!r}"
        )
    if contract is not None and waive_reason is not None:
        raise LIRTransformError(
            f"schedule_dynamic({loop!r}): pass either contract=... or "
            "waive_reason=..., not both"
        )
    if waive_reason is not None and (
        not isinstance(waive_reason, str) or not waive_reason.strip()
    ):
        raise LIRTransformError(
            f"schedule_dynamic({loop!r}): waive_reason must be non-empty"
        )

    path, idx, loop_node, _parent_reg_id = sched._resolve_loop_or_region(
        loop, allow_while=False, transform_name="schedule_dynamic"
    )
    assert isinstance(loop_node, LIRFor)
    iv = loop_node.var
    target_label = (
        loop.hierarchical_path or loop.id if isinstance(loop, RegionHandle) else loop
    )

    vars_scope, bufs_scope = _collect_scope_at_path(sched._kernel, path, idx)
    invariant_vars = set(vars_scope)
    eff = _analyze_effects(loop_node.body)

    if eff.outer_scalar_writes and waive_reason is None:
        raise LIRTransformError(
            f"schedule_dynamic({target_label!r}): refused because loop mutates "
            f"enclosing scalar allocation(s) {sorted(eff.outer_scalar_writes)} "
            "across iterations (data race)"
        )

    unproved: dict[str, str] = {}
    for call in eff.calls:
        for arg in call.args:
            if (
                isinstance(arg, str)
                and arg in bufs_scope
                and not bufs_scope[arg].readonly
            ):
                unproved[arg] = f"mutable buffer {arg!r} passed to call {call.callee!r}"

    proved_axis: dict[str, tuple[int, int, LIRExpr]] = {}
    for st in eff.stores:
        if not st.indices or st.buffer in eff.local_bufs:
            continue
        found: tuple[int, int, LIRExpr] | None = None
        for ax, ix in enumerate(st.indices):
            lf = _expr_linear_form(ix, iv, invariant_vars)
            if lf is not None and lf[0] != 0:
                found = (ax, lf[0], _normalize_zero_offset(lf[1]))
                break
        if found is None:
            unproved[st.buffer] = (
                f"write to {st.buffer!r} uses non-injective/indirect index "
                f"{st.indices!r} with respect to {iv!r}"
            )
        elif st.buffer in proved_axis and proved_axis[st.buffer] != found:
            unproved[st.buffer] = (
                f"multiple writes to {st.buffer!r} disagree on injective axis in {iv!r}"
            )
        else:
            proved_axis[st.buffer] = found

    for ld in eff.loads:
        if ld.buffer in proved_axis and ld.buffer not in unproved:
            ax, coeff, offset = proved_axis[ld.buffer]
            if ax >= len(ld.indices):
                unproved[ld.buffer] = f"read of {ld.buffer!r} has mismatched rank"
                continue
            lf = _expr_linear_form(ld.indices[ax], iv, invariant_vars)
            if lf is None or lf[0] != coeff or _normalize_zero_offset(lf[1]) != offset:
                unproved[ld.buffer] = (
                    f"cross-iteration read-write conflict on {ld.buffer!r}"
                )

    chunk_txt = f", chunk={chunk}" if chunk is not None else ""
    used_contract: DisjointWriteContract | None = None
    used_waiver: str | None = None

    if not unproved and contract is None and waive_reason is None:
        evidence = "structural-checked"
        details = (
            f"scheduled {iv!r} with policy={policy!r}{chunk_txt} "
            f"(write-disjoint on {sorted(proved_axis)})"
        )
    elif contract is not None:
        from loopty.ir.lir_schedule.types import (
            build_disjoint_write_obligation,
            collect_index_symbols,
            verify_contract_witness_for_loop,
        )

        if not isinstance(contract, DisjointWriteContract):
            raise LIRTransformError(
                f"schedule_dynamic({target_label!r}): contract must be a "
                f"DisjointWriteContract, got {type(contract).__name__}"
            )
        if contract.loop_var != iv:
            raise LIRTransformError(
                f"schedule_dynamic({target_label!r}): DisjointWriteContract is for "
                f"loop_var={contract.loop_var!r}, not {iv!r}"
            )
        if contract.buffers:
            uncovered = set(unproved) - set(contract.buffers)
            if uncovered:
                raise LIRTransformError(
                    f"schedule_dynamic({target_label!r}): contract covers "
                    f"{list(contract.buffers)} but leaves unproved {sorted(uncovered)}"
                )
        unproved_index_syms: dict[str, set[str]] = {b: set() for b in unproved}
        unproved_store_indices: dict[str, list[tuple[LIRExpr, ...]]] = {
            b: [] for b in unproved
        }
        for st in eff.stores:
            if st.buffer in unproved_index_syms:
                if st.indices:
                    unproved_store_indices[st.buffer].append(st.indices)
                for ix in st.indices:
                    unproved_index_syms[st.buffer].update(
                        collect_index_symbols(ix, iv)
                    )
        dom_size: LIRExpr = (
            loop_node.stop
            if _eval_const_int(loop_node.start) == 0
            else LIRBinary("-", loop_node.stop, loop_node.start, I64)
        )
        expected_obs: dict[str, object] = {}
        for buf, idx_list in unproved_store_indices.items():
            unique_idx = list(dict.fromkeys(idx_list))
            if len(unique_idx) == 1:
                try:
                    expected_obs[buf] = build_disjoint_write_obligation(
                        iv, buf, unique_idx[0], dom_size
                    )
                except LIRTransformError:
                    pass
        verify_contract_witness_for_loop(
            contract,
            iv,
            unproved,
            unproved_index_syms,
            context=f"schedule_dynamic({target_label!r})",
            expected_obligations=expected_obs,
        )
        evidence, used_contract = contract.evidence, contract
        details = (
            f"scheduled {iv!r} with policy={policy!r}{chunk_txt} under contract: "
            f"{contract.statement}"
        )
    elif waive_reason is not None:
        evidence, used_waiver = "waived", waive_reason
        details = f"scheduled {iv!r} with policy={policy!r}{chunk_txt} via waiver"
    elif loop_node.parallel:
        evidence = "structural-checked"
        details = f"attached policy={policy!r}{chunk_txt} to parallel loop {iv!r}"
    else:
        reasons_txt = "; ".join(f"{b}: {r}" for b, r in sorted(unproved.items()))
        raise LIRTransformError(
            f"schedule_dynamic({target_label!r}): refused because writes are not "
            f"structurally write-disjoint ({reasons_txt}). Supply a "
            "DisjointWriteContract or explicit waive_reason=... to authorize."
        )

    dyn_loop = replace(
        loop_node, parallel=True, schedule_policy=policy, schedule_chunk=chunk
    )
    new_body = _replace_slice_at_path(
        sched._kernel.body, path, (idx, idx + 1), (dyn_loop,)
    )
    return sched._next(
        replace(sched._kernel, body=new_body),
        LIRTransformRecord(
            transform="schedule_dynamic",
            target=target_label,
            evidence=evidence,
            contract=used_contract,
            waiver=used_waiver,
            details=details,
        ),
    )


# ---------------------------------------------------------------------------
# Transform 2: double_buffer
# ---------------------------------------------------------------------------


def _prepend_ring_axis_expr(expr: LIRExpr, buf: str, slot: LIRExpr) -> LIRExpr:
    if isinstance(expr, LIRLoad):
        idx = tuple(_prepend_ring_axis_expr(i, buf, slot) for i in expr.indices)
        return replace(
            expr, indices=(slot, *idx) if expr.buffer == buf and expr.indices else idx
        )
    if isinstance(expr, LIRUnary):
        return replace(expr, operand=_prepend_ring_axis_expr(expr.operand, buf, slot))
    if isinstance(expr, LIRBinary):
        return replace(
            expr,
            left=_prepend_ring_axis_expr(expr.left, buf, slot),
            right=_prepend_ring_axis_expr(expr.right, buf, slot),
        )
    if isinstance(expr, LIRSelect):
        return replace(
            expr,
            cond=_prepend_ring_axis_expr(expr.cond, buf, slot),
            then_val=_prepend_ring_axis_expr(expr.then_val, buf, slot),
            else_val=_prepend_ring_axis_expr(expr.else_val, buf, slot),
        )
    if isinstance(expr, LIRCall):
        return replace(
            expr, args=tuple(_prepend_ring_axis_expr(a, buf, slot) for a in expr.args)
        )
    if isinstance(expr, LIRCast):
        return replace(expr, expr=_prepend_ring_axis_expr(expr.expr, buf, slot))
    return expr


def _prepend_ring_axis_stmts(
    stmts: Sequence[LIRStmt], buf: str, slot: LIRExpr
) -> tuple[LIRStmt, ...]:
    out: list[LIRStmt] = []
    for s in stmts:
        if isinstance(s, LIRAlloc):
            if s.name == buf:
                continue
            out.append(
                replace(
                    s,
                    shape=tuple(_prepend_ring_axis_expr(d, buf, slot) for d in s.shape),
                    init=None
                    if s.init is None
                    else _prepend_ring_axis_expr(s.init, buf, slot),
                )
            )
        elif isinstance(s, LIRLet):
            out.append(replace(s, value=_prepend_ring_axis_expr(s.value, buf, slot)))
        elif isinstance(s, (LIRStore, LIRAtomic)):
            idx = tuple(_prepend_ring_axis_expr(i, buf, slot) for i in s.indices)
            val = _prepend_ring_axis_expr(s.value, buf, slot)
            new_idx = (slot, *idx) if s.buffer == buf and s.indices else idx
            out.append(replace(s, indices=new_idx, value=val))
        elif isinstance(s, LIRFor):
            out.append(
                replace(
                    s,
                    start=_prepend_ring_axis_expr(s.start, buf, slot),
                    stop=_prepend_ring_axis_expr(s.stop, buf, slot),
                    step=_prepend_ring_axis_expr(s.step, buf, slot),
                    body=_prepend_ring_axis_stmts(s.body, buf, slot),
                )
            )
        elif isinstance(s, LIRWhile):
            out.append(
                replace(
                    s,
                    cond=_prepend_ring_axis_expr(s.cond, buf, slot),
                    body=_prepend_ring_axis_stmts(s.body, buf, slot),
                    max_iters=None
                    if s.max_iters is None
                    else _prepend_ring_axis_expr(s.max_iters, buf, slot),
                )
            )
        elif isinstance(s, LIRIf):
            out.append(
                replace(
                    s,
                    cond=_prepend_ring_axis_expr(s.cond, buf, slot),
                    then_body=_prepend_ring_axis_stmts(s.then_body, buf, slot),
                    else_body=_prepend_ring_axis_stmts(s.else_body, buf, slot),
                )
            )
        elif isinstance(s, LIRAffineRegion):
            out.append(replace(s, body=_prepend_ring_axis_stmts(s.body, buf, slot)))
        elif isinstance(s, LIRKernelCall):
            args = tuple(
                a if isinstance(a, str) else _prepend_ring_axis_expr(a, buf, slot)
                for a in s.args
            )
            out.append(replace(s, args=args))
        else:
            out.append(s)
    return tuple(out)


def apply_double_buffer(
    sched: LIRSchedule,
    loop: str | RegionHandle,
    buf: str,
    *,
    stages: int = 2,
) -> LIRSchedule:
    """Transform a staged buffer in ``loop`` into a ``stages``-deep ring buffer."""
    from loopty.ir.lir_schedule import (
        LIRTransformError,
        LIRTransformRecord,
        _analyze_effects,
        _expr_vars_and_bufs,
        _replace_slice_at_path,
    )

    if isinstance(stages, bool) or not isinstance(stages, int) or stages < 2:
        raise LIRTransformError(
            f"double_buffer({loop!r}, {buf!r}): stages must be an integer >= 2, "
            f"got {stages!r}"
        )
    if not isinstance(buf, str) or not buf:
        raise LIRTransformError(
            f"double_buffer({loop!r}): buf must be a non-empty buffer name"
        )
    if buf in {p.name for p in sched._kernel.params}:
        raise LIRTransformError(
            f"double_buffer({loop!r}, {buf!r}): cannot double-buffer kernel "
            f"parameter {buf!r}; expected a staged local LIRAlloc buffer"
        )

    path, idx, loop_node, _parent_reg_id = sched._resolve_loop_or_region(
        loop, allow_while=False, transform_name="double_buffer"
    )
    assert isinstance(loop_node, LIRFor)
    target_label = (
        loop.hierarchical_path or loop.id if isinstance(loop, RegionHandle) else loop
    )

    step_c = _eval_const_int(loop_node.step)
    if step_c is None or step_c < 1:
        raise LIRTransformError(
            f"double_buffer({target_label!r}, {buf!r}): requires positive constant "
            f"loop step, got {loop_node.step!r}"
        )

    enclosing_block = _get_block_at_path(sched._kernel, path)
    alloc_node: LIRAlloc | None = None
    alloc_in_enclosing_idx: int | None = None
    for s in loop_node.body:
        if isinstance(s, LIRAlloc) and s.name == buf:
            alloc_node = s
            break
    if alloc_node is None:
        for pre_i in range(idx - 1, -1, -1):
            s = enclosing_block[pre_i]
            if isinstance(s, LIRAlloc) and s.name == buf:
                alloc_node, alloc_in_enclosing_idx = s, pre_i
                break

    if alloc_node is None:
        raise LIRTransformError(
            f"double_buffer({target_label!r}, {buf!r}): no local LIRAlloc buffer "
            f"named {buf!r} found inside or before loop {loop_node.var!r}"
        )
    if not alloc_node.is_buffer:
        raise LIRTransformError(
            f"double_buffer({target_label!r}, {buf!r}): {buf!r} is a scalar alloc"
        )

    for dim in alloc_node.shape:
        dvars, dbufs = _expr_vars_and_bufs(dim)
        if loop_node.var in dvars or dbufs:
            raise LIRTransformError(
                f"double_buffer({target_label!r}, {buf!r}): buffer shape must be "
                f"loop-invariant and memory-free"
            )
        dc = _eval_const_int(dim)
        if dc is not None and dc <= 0:
            raise LIRTransformError(
                f"double_buffer({target_label!r}, {buf!r}): non-positive extent {dc}"
            )

    body_wo_alloc = tuple(
        s for s in loop_node.body if not (isinstance(s, LIRAlloc) and s.name == buf)
    )
    inner_eff = _analyze_effects(body_wo_alloc)
    if buf not in inner_eff.bufs_written:
        raise LIRTransformError(
            f"double_buffer({target_label!r}, {buf!r}): {buf!r} is not written in loop"
        )
    if buf not in inner_eff.bufs_read:
        raise LIRTransformError(
            f"double_buffer({target_label!r}, {buf!r}): {buf!r} is not read in loop"
        )
    for call in inner_eff.calls:
        if any(isinstance(a, str) and a == buf for a in call.args):
            raise LIRTransformError(
                f"double_buffer({target_label!r}, {buf!r}): {buf!r} passed to callee "
                f"{call.callee!r}; inline callee first"
            )

    if alloc_in_enclosing_idx is not None:
        before_eff = _analyze_effects(enclosing_block[alloc_in_enclosing_idx + 1 : idx])
        if buf in before_eff.bufs_read or buf in before_eff.bufs_written:
            raise LIRTransformError(
                f"double_buffer({target_label!r}, {buf!r}): {buf!r} accessed before "
                f"loop {loop_node.var!r}"
            )
        after_eff = _analyze_effects(enclosing_block[idx + 1 :])
        if buf in after_eff.bufs_read or buf in after_eff.bufs_written:
            raise LIRTransformError(
                f"double_buffer({target_label!r}, {buf!r}): buffer {buf!r} escapes "
                f"loop {loop_node.var!r} (accessed after the loop)"
            )

    lv_expr: LIRExpr = LIRVar(loop_node.var, I64)
    shifted = (
        lv_expr
        if _eval_const_int(loop_node.start) == 0
        else LIRBinary("-", lv_expr, loop_node.start, I64)
    )
    step_idx = (
        shifted if step_c == 1 else LIRBinary("//", shifted, LIRConst(step_c, I64), I64)
    )
    slot_expr = LIRBinary("%", step_idx, LIRConst(stages, I64), I64)

    ring_alloc = replace(alloc_node, shape=(LIRConst(stages, I64), *alloc_node.shape))
    new_loop = replace(
        loop_node, body=_prepend_ring_axis_stmts(loop_node.body, buf, slot_expr)
    )

    if alloc_in_enclosing_idx is not None:
        new_enclosing = list(enclosing_block)
        new_enclosing[alloc_in_enclosing_idx] = ring_alloc
        new_enclosing[idx] = new_loop
        new_body = _replace_slice_at_path(
            sched._kernel.body, path, (0, len(enclosing_block)), tuple(new_enclosing)
        )
    else:
        new_body = _replace_slice_at_path(
            sched._kernel.body, path, (idx, idx + 1), (ring_alloc, new_loop)
        )

    return sched._next(
        replace(sched._kernel, body=new_body),
        LIRTransformRecord(
            transform="double_buffer",
            target=f"{target_label}:{buf}",
            evidence="structural-checked",
            details=(
                f"expanded {buf!r} into {stages}-stage ring buffer "
                f"{buf}[step % {stages}, ...] over {loop_node.var!r}"
            ),
        ),
    )


# ---------------------------------------------------------------------------
# Transform 3: overlap_comm (Static Slice Disjointness + Async Halo Overlap)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _SymBound:
    base: str
    offset: int


@dataclass(frozen=True)
class _Interval:
    lo: _SymBound | None
    hi: _SymBound | None


def _expr_to_sym_bound(expr: LIRExpr) -> _SymBound | None:
    c = _eval_const_int(expr)
    if c is not None:
        return _SymBound("", c)
    if isinstance(expr, LIRVar):
        return _SymBound(expr.name, 0)
    if isinstance(expr, LIRCast) and expr.dtype.is_int:
        return _expr_to_sym_bound(expr.expr)
    if isinstance(expr, LIRBinary) and expr.op in ("+", "-"):
        rc = _eval_const_int(expr.right)
        if rc is not None:
            lb = _expr_to_sym_bound(expr.left)
            if lb is not None:
                return _SymBound(lb.base, lb.offset + (rc if expr.op == "+" else -rc))
        lc = _eval_const_int(expr.left)
        if lc is not None and expr.op == "+":
            rb = _expr_to_sym_bound(expr.right)
            if rb is not None:
                return _SymBound(rb.base, rb.offset + lc)
        lb, rb = _expr_to_sym_bound(expr.left), _expr_to_sym_bound(expr.right)
        if lb is not None and rb is not None and lb.base and rb.base:
            if expr.op == "-":
                return _SymBound(f"({lb.base}-{rb.base})", lb.offset - rb.offset)
            return _SymBound(f"({lb.base}+{rb.base})", lb.offset + rb.offset)
    return None


def _shift_bound(b: _SymBound | None, delta: int) -> _SymBound | None:
    return None if b is None else _SymBound(b.base, b.offset + delta)


def _bound_le(a: _SymBound | None, b: _SymBound | None) -> bool:
    return a is not None and b is not None and a.base == b.base and a.offset <= b.offset


def _intervals_disjoint(a: _Interval, b: _Interval) -> bool:
    return _bound_le(a.hi, b.lo) or _bound_le(b.hi, a.lo)


def _intersect_interval(a: _Interval, b: _Interval) -> _Interval:
    lo = (
        b.lo
        if (b.lo is not None and (a.lo is None or _bound_le(a.lo, b.lo)))
        else a.lo
    )
    hi = (
        b.hi
        if (b.hi is not None and (a.hi is None or _bound_le(b.hi, a.hi)))
        else a.hi
    )
    return _Interval(lo, hi)


def _narrow_env_for_cond(
    cond: LIRExpr, env: Mapping[str, tuple[_Interval, ...]]
) -> list[dict[str, tuple[_Interval, ...]]]:
    if isinstance(cond, LIRBinary) and cond.op == "||":
        return [
            *_narrow_env_for_cond(cond.left, env),
            *_narrow_env_for_cond(cond.right, env),
        ]
    if isinstance(cond, LIRBinary) and cond.op == "&&":
        branches = [dict(env)]
        for sub in (cond.left, cond.right):
            branches = [nb for br in branches for nb in _narrow_env_for_cond(sub, br)]
        return branches
    if isinstance(cond, LIRBinary) and cond.op in ("==", "<", "<=", ">", ">="):
        var_name: str | None = None
        bound: _SymBound | None = None
        op = cond.op
        if isinstance(cond.left, LIRVar):
            var_name, bound = cond.left.name, _expr_to_sym_bound(cond.right)
        elif isinstance(cond.right, LIRVar):
            var_name, bound = cond.right.name, _expr_to_sym_bound(cond.left)
            op = {"==": "==", "<": ">", "<=": ">=", ">": "<", ">=": "<="}[op]
        if var_name is not None and bound is not None:
            if op == "==":
                c_iv = _Interval(bound, _shift_bound(bound, 1))
            elif op == "<":
                c_iv = _Interval(None, bound)
            elif op == "<=":
                c_iv = _Interval(None, _shift_bound(bound, 1))
            elif op == ">":
                c_iv = _Interval(_shift_bound(bound, 1), None)
            else:
                c_iv = _Interval(bound, None)
            out = dict(env)
            prev = out.get(var_name, (_Interval(None, None),))
            out[var_name] = tuple(_intersect_interval(iv, c_iv) for iv in prev)
            return [out]
    return [dict(env)]


def _eval_index_intervals(
    idx_expr: LIRExpr, env: Mapping[str, tuple[_Interval, ...]]
) -> tuple[_Interval, ...]:
    b = _expr_to_sym_bound(idx_expr)
    if b is not None and b.base not in env:
        return (_Interval(b, _shift_bound(b, 1)),)
    if isinstance(idx_expr, LIRVar) and idx_expr.name in env:
        return env[idx_expr.name]
    if isinstance(idx_expr, LIRBinary) and idx_expr.op in ("+", "-"):
        rc = _eval_const_int(idx_expr.right)
        if rc is not None:
            delta = rc if idx_expr.op == "+" else -rc
            return tuple(
                _Interval(_shift_bound(iv.lo, delta), _shift_bound(iv.hi, delta))
                for iv in _eval_index_intervals(idx_expr.left, env)
            )
    return (_Interval(None, None),)


def _collect_store_boxes(
    stmts: Sequence[LIRStmt], buf: str, env: Mapping[str, tuple[_Interval, ...]]
) -> list[tuple[tuple[_Interval, ...], ...]]:
    boxes: list[tuple[tuple[_Interval, ...], ...]] = []
    for s in stmts:
        if isinstance(s, (LIRStore, LIRAtomic)) and s.buffer == buf and s.indices:
            boxes.append(tuple(_eval_index_intervals(ix, env) for ix in s.indices))
        elif isinstance(s, LIRFor):
            lo_b = _expr_to_sym_bound(s.start)
            hi_b = _expr_to_sym_bound(s.stop)
            sub_env = {**env, s.var: (_Interval(lo_b, hi_b),)}
            boxes.extend(_collect_store_boxes(s.body, buf, sub_env))
        elif isinstance(s, (LIRWhile, LIRAffineRegion)):
            boxes.extend(_collect_store_boxes(s.body, buf, env))
        elif isinstance(s, LIRIf):
            for br_env in _narrow_env_for_cond(s.cond, env):
                boxes.extend(_collect_store_boxes(s.then_body, buf, br_env))
            if s.else_body:
                boxes.extend(_collect_store_boxes(s.else_body, buf, env))
    return boxes


def _prove_stores_disjoint_slices(
    stmts_a: Sequence[LIRStmt], stmts_b: Sequence[LIRStmt], buf: str
) -> tuple[bool, str]:
    boxes_a = _collect_store_boxes(stmts_a, buf, {})
    boxes_b = _collect_store_boxes(stmts_b, buf, {})
    if not boxes_a or not boxes_b:
        return True, f"no conflicting writes on {buf!r}"
    for ba in boxes_a:
        for bb in boxes_b:
            if len(ba) != len(bb):
                return False, f"rank mismatch on {buf!r}"
            if not any(
                all(_intervals_disjoint(ia, ib) for ia in ax_a for ib in ax_b)
                for ax_a, ax_b in zip(ba, bb, strict=True)
            ):
                return False, f"overlapping write slices on buffer {buf!r}"
    return True, f"proved write-disjoint slices on {buf!r}"


def apply_overlap_comm(
    sched: LIRSchedule,
    halo_stage: str | RegionHandle,
    interior_region: str | RegionHandle,
    boundary_region: str | RegionHandle,
) -> LIRSchedule:
    """Structure async halo exchange overlapped with local interior compute."""
    from loopty.ir.lir_schedule import (
        LIRTransformError,
        LIRTransformRecord,
        _analyze_effects,
        _replace_slice_at_path,
    )

    halo_info = _resolve_region_in_schedule(
        sched, halo_stage, transform_name="overlap_comm"
    )
    int_info = _resolve_region_in_schedule(
        sched, interior_region, transform_name="overlap_comm"
    )
    bnd_info = _resolve_region_in_schedule(
        sched, boundary_region, transform_name="overlap_comm"
    )
    halo_id = halo_info.hierarchical_path or halo_info.name
    int_id = int_info.hierarchical_path or int_info.name
    bnd_id = bnd_info.hierarchical_path or bnd_info.name

    if len({halo_id, int_id, bnd_id}) != 3:
        raise LIRTransformError(
            f"overlap_comm({halo_id!r}, {int_id!r}, {bnd_id!r}): "
            "must name 3 distinct regions"
        )
    if not (halo_info.path == int_info.path == bnd_info.path):
        raise LIRTransformError(
            f"overlap_comm({halo_id!r}, {int_id!r}, {bnd_id!r}): "
            "all three regions must reside in the same enclosing block"
        )

    halo_stmts = (
        halo_info.region_node.body if halo_info.region_node else halo_info.stmts
    )
    int_stmts = int_info.region_node.body if int_info.region_node else int_info.stmts
    bnd_stmts = bnd_info.region_node.body if bnd_info.region_node else bnd_info.stmts

    halo_eff = _analyze_effects(halo_stmts)
    int_eff = _analyze_effects(int_stmts)
    bnd_eff = _analyze_effects(bnd_stmts)

    if halo_eff.bufs_written & int_eff.bufs_read:
        raise LIRTransformError(
            f"overlap_comm({halo_id!r}, {int_id!r}, {bnd_id!r}): refused because "
            f"interior {int_id!r} reads halo buffer(s) "
            f"{sorted(halo_eff.bufs_written & int_eff.bufs_read)}"
        )
    if halo_eff.bufs_written & int_eff.bufs_written:
        raise LIRTransformError(
            f"overlap_comm({halo_id!r}, {int_id!r}, {bnd_id!r}): refused because "
            f"interior {int_id!r} writes halo buffer(s) "
            f"{sorted(halo_eff.bufs_written & int_eff.bufs_written)}"
        )

    shared_writes = int_eff.bufs_written & bnd_eff.bufs_written
    disjoint_notes: list[str] = []
    for buf in sorted(shared_writes):
        ok, reason = _prove_stores_disjoint_slices(int_stmts, bnd_stmts, buf)
        if not ok:
            raise LIRTransformError(
                f"overlap_comm({halo_id!r}, {int_id!r}, {bnd_id!r}): refused — "
                f"interior {int_id!r} and boundary {bnd_id!r} are not provably "
                f"write-disjoint: {reason}"
            )
        disjoint_notes.append(reason)
    if not shared_writes:
        disjoint_notes.append("disjoint output buffers")

    if bnd_eff.bufs_written & int_eff.bufs_read:
        raise LIRTransformError(
            f"overlap_comm({halo_id!r}, {int_id!r}, {bnd_id!r}): refused because "
            f"interior {int_id!r} reads buffer(s) written by boundary {bnd_id!r}"
        )

    enclosing_block = _get_block_at_path(sched._kernel, halo_info.path)
    slices = sorted([halo_info.stmt_slice, int_info.stmt_slice, bnd_info.stmt_slice])
    min_start, max_end = slices[0][0], slices[-1][1]
    claimed = {i for s0, s1 in slices for i in range(s0, s1)}
    intervening = [
        enclosing_block[i] for i in range(min_start, max_end) if i not in claimed
    ]

    halo_leaf = halo_info.name.rsplit("/", 1)[-1]
    post_name, wait_name = f"{halo_leaf}.post", f"{halo_leaf}.wait"
    halo_post_reg = LIRAffineRegion(
        name=post_name,
        body=halo_stmts,
        inputs=halo_info.inputs,
        outputs=halo_info.outputs,
        params=halo_info.params,
        anchor_kind="transform",
    )
    int_reg = int_info.region_node or LIRAffineRegion(
        name=int_info.name.rsplit("/", 1)[-1],
        body=int_stmts,
        inputs=int_info.inputs,
        outputs=int_info.outputs,
        params=int_info.params,
    )
    halo_wait_reg = LIRAffineRegion(
        name=wait_name,
        body=(LIRBarrier(scope=AddressSpace.GLOBAL),),
        anchor_kind="transform",
    )
    bnd_reg = bnd_info.region_node or LIRAffineRegion(
        name=bnd_info.name.rsplit("/", 1)[-1],
        body=bnd_stmts,
        inputs=bnd_info.inputs,
        outputs=bnd_info.outputs,
        params=bnd_info.params,
    )

    replacement: tuple[LIRStmt, ...] = (
        *intervening,
        halo_post_reg,
        int_reg,
        halo_wait_reg,
        bnd_reg,
    )
    new_body = _replace_slice_at_path(
        sched._kernel.body, halo_info.path, (min_start, max_end), replacement
    )
    new_body = _mark_enclosing_whiles_uniform(new_body, halo_info.path)

    prefix = f"{halo_info.parent_region}/" if halo_info.parent_region else ""
    post_hier, wait_hier = f"{prefix}{post_name}", f"{prefix}{wait_name}"
    post_status = AFFINE_STATUS if is_affine_region(halo_stmts) else NON_AFFINE_STATUS
    lineage_edge = RegionLineageEdge(
        transform="overlap_comm",
        parents=(halo_id,),
        children=(post_hier, wait_hier),
        child_statuses=((post_hier, post_status), (wait_hier, NON_AFFINE_STATUS)),
        details=f"overlapped {halo_id!r} around {int_id!r} before {bnd_id!r}",
    )

    return sched._next(
        replace(sched._kernel, body=new_body),
        LIRTransformRecord(
            transform="overlap_comm",
            target=f"{halo_id}|{int_id}|{bnd_id}",
            evidence="structural-checked",
            details=(
                f"structured async overlap: {post_hier} -> {int_id} -> "
                f"{wait_hier} (Waitall) -> {bnd_id} ({'; '.join(disjoint_notes)})"
            ),
            regions_created=(post_hier, wait_hier),
        ),
        lineage_edge=lineage_edge,
    )


# ---------------------------------------------------------------------------
# Transform 4: split_roles (Warp-Group / Producer-Consumer Role Split)
# ---------------------------------------------------------------------------


def apply_split_roles(
    sched: LIRSchedule,
    loop_or_block: str | RegionHandle,
    *,
    producer: str | RegionHandle,
    consumer: str | RegionHandle,
    barrier_stages: int = 2,
) -> LIRSchedule:
    """Split a loop or block into producer/consumer roles with explicit barriers."""
    from loopty.ir.lir_schedule import (
        LIRTransformError,
        LIRTransformRecord,
        _analyze_effects,
        _replace_slice_at_path,
    )

    if (
        isinstance(barrier_stages, bool)
        or not isinstance(barrier_stages, int)
        or barrier_stages < 1
    ):
        raise LIRTransformError(
            f"split_roles({loop_or_block!r}): barrier_stages must be an int >= 1, "
            f"got {barrier_stages!r}"
        )

    container_label = (
        loop_or_block.hierarchical_path or loop_or_block.id
        if isinstance(loop_or_block, RegionHandle)
        else loop_or_block
    )
    try:
        c_path, c_idx, c_loop, _ = sched._resolve_loop_or_region(
            loop_or_block, allow_while=True, transform_name="split_roles"
        )
        container_body_path: tuple[int | str, ...] = (
            *c_path,
            c_idx,
            "for" if isinstance(c_loop, LIRFor) else "while",
        )
    except LIRTransformError:
        c_reg = _resolve_region_in_schedule(
            sched, loop_or_block, transform_name="split_roles"
        )
        container_body_path = (
            (*c_reg.path, c_reg.stmt_slice[0], "region")
            if c_reg.region_node is not None
            else c_reg.path
        )

    prod_info = _resolve_region_in_schedule(
        sched, producer, transform_name="split_roles"
    )
    cons_info = _resolve_region_in_schedule(
        sched, consumer, transform_name="split_roles"
    )
    prod_id = prod_info.hierarchical_path or prod_info.name
    cons_id = cons_info.hierarchical_path or cons_info.name

    if prod_id == cons_id:
        raise LIRTransformError(
            f"split_roles({container_label!r}): producer and consumer must be distinct"
        )
    if prod_info.path != cons_info.path:
        raise LIRTransformError(
            f"split_roles({container_label!r}): producer {prod_id!r} and consumer "
            f"{cons_id!r} must reside in the same block"
        )
    if prod_info.path[: len(container_body_path)] != container_body_path:
        raise LIRTransformError(
            f"split_roles({container_label!r}): producer and consumer must be nested "
            f"inside {container_label!r}"
        )
    if prod_info.stmt_slice[0] > cons_info.stmt_slice[0]:
        raise LIRTransformError(
            f"split_roles({container_label!r}): producer {prod_id!r} must precede "
            f"consumer {cons_id!r}"
        )

    prod_stmts = (
        prod_info.region_node.body if prod_info.region_node else prod_info.stmts
    )
    cons_stmts = (
        cons_info.region_node.body if cons_info.region_node else cons_info.stmts
    )
    prod_eff, cons_eff = _analyze_effects(prod_stmts), _analyze_effects(cons_stmts)

    if prod_eff.bufs_written & cons_eff.bufs_written:
        raise LIRTransformError(
            f"split_roles({container_label!r}): refused — cross-role write-write race "
            f"on {sorted(prod_eff.bufs_written & cons_eff.bufs_written)}"
        )
    if cons_eff.bufs_written & prod_eff.bufs_read:
        raise LIRTransformError(
            f"split_roles({container_label!r}): refused — reverse cross-role race on "
            f"{sorted(cons_eff.bufs_written & prod_eff.bufs_read)}"
        )
    scalar_race = (
        (prod_eff.outer_scalar_writes & cons_eff.vars_read)
        | (cons_eff.outer_scalar_writes & prod_eff.vars_read)
        | (prod_eff.outer_scalar_writes & cons_eff.outer_scalar_writes)
    )
    if scalar_race:
        raise LIRTransformError(
            f"split_roles({container_label!r}): refused — shared mutable scalar race "
            f"on {sorted(scalar_race)}"
        )

    handoff_bufs = sorted(prod_eff.bufs_written & cons_eff.bufs_read)
    enclosing_block = _get_block_at_path(sched._kernel, prod_info.path)
    min_start, max_end = prod_info.stmt_slice[0], cons_info.stmt_slice[1]
    intervening = enclosing_block[prod_info.stmt_slice[1] : cons_info.stmt_slice[0]]

    prod_leaf = prod_info.name.rsplit("/", 1)[-1]
    cons_leaf = cons_info.name.rsplit("/", 1)[-1]
    prod_role_name, cons_role_name = f"{prod_leaf}.producer", f"{cons_leaf}.consumer"
    sync_name = f"{prod_leaf}_{cons_leaf}.barrier_s{barrier_stages}"

    prod_reg = LIRAffineRegion(
        name=prod_role_name,
        body=prod_stmts,
        inputs=prod_info.inputs,
        outputs=prod_info.outputs,
        params=prod_info.params,
        anchor_kind="transform",
    )
    sync_reg = LIRAffineRegion(
        name=sync_name,
        body=(LIRBarrier(scope=AddressSpace.SHARED),),
        anchor_kind="transform",
    )
    cons_reg = LIRAffineRegion(
        name=cons_role_name,
        body=cons_stmts,
        inputs=cons_info.inputs,
        outputs=cons_info.outputs,
        params=cons_info.params,
        anchor_kind="transform",
    )

    items: list[LIRStmt] = [prod_reg, *intervening, sync_reg, cons_reg]
    if barrier_stages >= 2:
        items.append(
            LIRAffineRegion(
                name=f"{prod_leaf}_{cons_leaf}.release_s{barrier_stages}",
                body=(LIRBarrier(scope=AddressSpace.SHARED),),
                anchor_kind="transform",
            )
        )

    new_body = _replace_slice_at_path(
        sched._kernel.body, prod_info.path, (min_start, max_end), tuple(items)
    )
    new_body = _mark_enclosing_whiles_uniform(new_body, prod_info.path)

    prefix = f"{prod_info.parent_region}/" if prod_info.parent_region else ""
    prod_hier, cons_hier = f"{prefix}{prod_role_name}", f"{prefix}{cons_role_name}"
    p_st = AFFINE_STATUS if prod_info.is_affine else NON_AFFINE_STATUS
    c_st = AFFINE_STATUS if cons_info.is_affine else NON_AFFINE_STATUS

    lineage_edge = RegionLineageEdge(
        transform="split_roles",
        parents=(prod_id, cons_id),
        children=(prod_hier, cons_hier),
        child_statuses=((prod_hier, p_st), (cons_hier, c_st)),
        details=(
            f"role-split {container_label!r} (barrier_stages={barrier_stages}, "
            f"handoff={handoff_bufs})"
        ),
    )
    return sched._next(
        replace(sched._kernel, body=new_body),
        LIRTransformRecord(
            transform="split_roles",
            target=f"{container_label}:{prod_id}->{cons_id}",
            evidence="structural-checked",
            details=(
                f"split roles in {container_label!r}: producer={prod_hier!r}, "
                f"consumer={cons_hier!r}, barrier_stages={barrier_stages}, "
                f"handoff={handoff_bufs}"
            ),
            regions_created=(prod_hier, cons_hier),
        ),
        lineage_edge=lineage_edge,
    )
