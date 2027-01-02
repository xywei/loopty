# SPDX-License-Identifier: MIT
"""Hoisting, parallelization, multi-layer, and pure-LIR optimization transform mixin."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Self

from loopty.ir.foreign import FOREIGN_EVIDENCE_LABEL
from loopty.ir.lir import (
    BOOL,
    I64,
    LIRAlloc,
    LIRAtomic,
    LIRBinary,
    LIRBufferSlice,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRForeignCall,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRStmt,
    LIRVar,
    LIRWhile,
    _eval_const_int,
    optimize_lir,
)
from loopty.ir.region_lineage import RegionHandle, RegionLineageEdge

from .analysis import (
    _analyze_effects,
    _collect_scope_at_path,
    _expr_contains_load_or_div,
    _expr_linear_form,
    _expr_vars_and_bufs,
    _normalize_zero_offset,
    _replace_slice_at_path,
    _resolve_single_loop,
)
from .types import (
    DisjointWriteContract,
    LIRTransformError,
    LIRTransformRecord,
    build_disjoint_write_obligation,
    collect_index_symbols,
    verify_contract_witness_for_loop,
)


def _foreign_call_arg_deps(
    stmt: LIRForeignCall,
) -> tuple[set[str], set[str], set[str]]:
    """Return ``(vars_read, bufs_read, bufs_written)`` for one ``LIRForeignCall``."""
    ev: set[str] = set()
    eb: set[str] = set()
    ew: set[str] = set()
    for fparam, arg in zip(stmt.spec.params, stmt.args, strict=False):
        if fparam.is_buffer:
            bname: str | None = None
            if isinstance(arg, str):
                bname = arg
            elif isinstance(arg, LIRBufferSlice):
                bname = arg.buffer
                ov, ob = _expr_vars_and_bufs(arg.offset)
                ev |= ov
                eb |= ob
                for ix in arg.indices:
                    iv_s, ib_s = _expr_vars_and_bufs(ix)
                    ev |= iv_s
                    eb |= ib_s
                for ex in arg.extent:
                    xv, xb = _expr_vars_and_bufs(ex)
                    ev |= xv
                    eb |= xb
            if bname is not None:
                if fparam.is_read:
                    eb.add(bname)
                if fparam.is_written:
                    ew.add(bname)
        elif not isinstance(arg, (str, bytes, LIRBufferSlice)):
            av, ab = _expr_vars_and_bufs(arg)
            ev |= av
            eb |= ab
    return ev, eb, ew


def _slice_extent_product_const(
    sl: LIRBufferSlice, fparam: object
) -> int | None:
    """Return constant element count of a foreign slice if statically known."""
    extents = sl.extent if sl.extent else getattr(fparam, "shape", ())
    if not extents:
        return None
    prod = 1
    for e in extents:
        v = _eval_const_int(e)
        if v is None or v < 0:
            return None
        prod *= v
    return prod


def _symbolic_stride_disjoint_key(
    offset: LIRExpr,
    iv: str,
    invariant_vars: set[str],
    sl: LIRBufferSlice,
    fparam: object,
) -> tuple[int, int, LIRExpr] | None:
    """Prove disjoint flat offset ``iv * stride + base`` with stride >= extent."""
    # Case 1: constant linear coeff * iv + base with |coeff| >= extent_const.
    lf = _expr_linear_form(offset, iv, invariant_vars)
    if lf is not None and lf[0] != 0:
        ext_const = _slice_extent_product_const(sl, fparam)
        if ext_const is not None and ext_const > 0 and abs(lf[0]) >= ext_const:
            return (-1, lf[0], _normalize_zero_offset(lf[1]))

    # Case 2: symbolic product `iv * S` (or `S * iv`) where `S` equals single extent.
    extents = sl.extent if sl.extent else getattr(fparam, "shape", ())
    if len(extents) == 1 and isinstance(offset, LIRBinary) and offset.op == "*":
        ext0 = extents[0]
        if (
            isinstance(offset.left, LIRVar)
            and offset.left.name == iv
            and offset.right == ext0
        ) or (
            isinstance(offset.right, LIRVar)
            and offset.right.name == iv
            and offset.left == ext0
        ):
            return (-2, 1, ext0)
    return None


class _ParallelAndMultilayerMixin:
    """Hoisting, parallelization, multi-layer, and optimization transforms."""

    if TYPE_CHECKING:
        _kernel: LIRKernel
        _callees: tuple[LIRKernel, ...]

        def _next(
            self,
            new_kernel: LIRKernel,
            record: LIRTransformRecord,
            *,
            callees: tuple[LIRKernel, ...] | None = None,
            lineage_edge: RegionLineageEdge | None = None,
        ) -> Self: ...

    # -----------------------------------------------------------------------
    # Transform 4: hoist_invariant
    # -----------------------------------------------------------------------

    def hoist_invariant(
        self,
        loop: str,
        target: str | Sequence[str] | None = None,
    ) -> Self:
        """Hoist pure loop-invariant ``LIRLet`` bindings out of ``LIRFor``/``LIRWhile``.

        When to use / Gotchas:
            - Use to lift repeated address calculations, scalar constants, or
              ``pure=True`` ``@loopty.foreign`` calls out of inner non-affine
              loops.
            - Rejects bindings that depend on the induction variable or any
              buffer/scalar mutated in the loop. When a hoisted expression loads
              memory or divides, automatically inserts a zero-trip guard so
              empty loops never fault.

        Example::

            sched = LIRSchedule(knl.to_lir()).hoist_invariant("k")

        Evidence:
            ``structural-checked`` (effect/dependency check + ``verify_lir``;
            ``readback-checked`` on C99).
        """
        path, idx, loop_node = _resolve_single_loop(
            self._kernel, loop, allow_while=True, transform_name="hoist_invariant"
        )
        eff = _analyze_effects(loop_node.body)
        mutated_bufs = eff.bufs_written
        mutated_scalars = eff.outer_scalar_writes | eff.local_scalar_allocs
        loop_iv = {loop_node.var} if isinstance(loop_node, LIRFor) else set()

        wanted: set[str] | None
        if target is None:
            wanted = None
        elif isinstance(target, str):
            wanted = {target}
        else:
            wanted = set(target)
            if not wanted:
                raise LIRTransformError(
                    f"hoist_invariant({loop!r}): target sequence must be non-empty"
                )

        hoisted: list[LIRStmt] = []
        hoisted_names: set[str] = set()
        hoisted_foreign = False
        refused_impure_foreign: list[str] = []
        remaining: list[LIRStmt] = []
        non_hoisted_defs: set[str] = set()
        found_wanted: set[str] = set()

        # Precompute buffers written by statements OTHER than each stmt index
        # (so a pure_out_buffer foreign call isn't blocked by its own write).
        stmt_written_bufs: list[set[str]] = [
            _analyze_effects((s,)).bufs_written for s in loop_node.body
        ]

        for s_idx, s in enumerate(loop_node.body):
            if isinstance(s, LIRLet) and (wanted is None or s.name in wanted):
                if wanted is not None:
                    found_wanted.add(s.name)
                ev, eb = _expr_vars_and_bufs(s.value)
                reasons: list[str] = []
                if ev & loop_iv:
                    reasons.append(
                        f"depends on loop induction var {sorted(ev & loop_iv)}"
                    )
                if ev & non_hoisted_defs:
                    reasons.append(
                        f"depends on loop-local var(s) {sorted(ev & non_hoisted_defs)}"
                    )
                if ev & mutated_scalars:
                    reasons.append(
                        f"reads scalar(s) mutated in loop: "
                        f"{sorted(ev & mutated_scalars)}"
                    )
                if eb & mutated_bufs:
                    reasons.append(
                        f"reads buffer(s) mutated in loop: {sorted(eb & mutated_bufs)}"
                    )
                if eb & eff.local_bufs:
                    reasons.append(
                        f"reads loop-local buffer(s): {sorted(eb & eff.local_bufs)}"
                    )
                if reasons:
                    if wanted is not None:
                        raise LIRTransformError(
                            f"hoist_invariant({loop!r}, {s.name!r}): refused because "
                            + "; ".join(reasons)
                        )
                    non_hoisted_defs.add(s.name)
                    remaining.append(s)
                    continue

                hoisted.append(s)
                hoisted_names.add(s.name)
                continue

            if isinstance(s, LIRForeignCall):
                fc_keys = {
                    k
                    for k in (s.result, s.spec.name, s.spec.symbol, s.spec.c_symbol)
                    if k
                }
                matched_wanted = wanted is not None and bool(fc_keys & wanted)
                if wanted is None or matched_wanted:
                    if matched_wanted and wanted is not None:
                        found_wanted.update(fc_keys & wanted)
                    label = s.result or s.spec.symbol
                    if not s.pure:
                        refused_impure_foreign.append(s.spec.symbol)
                        if matched_wanted:
                            raise LIRTransformError(
                                f"hoist_invariant({loop!r}, {label!r}): refused "
                                f"because foreign call {s.spec.symbol!r} is not "
                                "declared pure=True"
                            )
                        if s.result:
                            non_hoisted_defs.add(s.result)
                        remaining.append(s)
                        continue
                    ev, eb, ew = _foreign_call_arg_deps(s)
                    other_written: set[str] = set()
                    for j_idx, wb in enumerate(stmt_written_bufs):
                        if j_idx != s_idx:
                            other_written |= wb
                    fc_reasons: list[str] = []
                    if ev & loop_iv:
                        fc_reasons.append(
                            f"depends on loop induction var {sorted(ev & loop_iv)}"
                        )
                    if ev & non_hoisted_defs:
                        dep_vars = sorted(ev & non_hoisted_defs)
                        fc_reasons.append(
                            f"depends on loop-local var(s) {dep_vars}"
                        )
                    if ev & mutated_scalars:
                        fc_reasons.append(
                            f"reads scalar(s) mutated in loop: "
                            f"{sorted(ev & mutated_scalars)}"
                        )
                    if eb & mutated_bufs:
                        mut_b = sorted(eb & mutated_bufs)
                        fc_reasons.append(
                            f"reads buffer(s) mutated in loop: {mut_b}"
                        )
                    if ew & other_written:
                        fc_reasons.append(
                            f"writes buffer(s) also mutated elsewhere in loop: "
                            f"{sorted(ew & other_written)}"
                        )
                    if (eb | ew) & eff.local_bufs:
                        fc_reasons.append(
                            f"accesses loop-local buffer(s): "
                            f"{sorted((eb | ew) & eff.local_bufs)}"
                        )
                    if fc_reasons:
                        if matched_wanted:
                            raise LIRTransformError(
                                f"hoist_invariant({loop!r}, {label!r}): refused "
                                f"because foreign call {s.spec.symbol!r} "
                                + "; ".join(fc_reasons)
                            )
                        if s.result:
                            non_hoisted_defs.add(s.result)
                        remaining.append(s)
                        continue
                    hoisted.append(s)
                    hoisted_names.add(label)
                    hoisted_foreign = True
                    continue

            # Track any local definitions that stay inside the loop.
            if isinstance(s, LIRLet):
                non_hoisted_defs.add(s.name)
            elif isinstance(s, LIRAlloc):
                non_hoisted_defs.add(s.name)
            elif isinstance(s, LIRAtomic) and s.result_var:
                non_hoisted_defs.add(s.result_var)
            elif isinstance(s, (LIRKernelCall, LIRForeignCall)) and s.result:
                non_hoisted_defs.add(s.result)
            remaining.append(s)

        if wanted is not None:
            missing = wanted - found_wanted
            if missing:
                raise LIRTransformError(
                    f"hoist_invariant({loop!r}): top-level LIRLet/LIRForeignCall "
                    f"target(s) {sorted(missing)} not found inside loop {loop!r}"
                )
        if not hoisted:
            if refused_impure_foreign:
                raise LIRTransformError(
                    f"hoist_invariant({loop!r}): refused because foreign call(s) "
                    f"{refused_impure_foreign} are not declared pure=True and no "
                    f"other hoistable invariant bindings were found in loop {loop!r}"
                )
            raise LIRTransformError(
                f"hoist_invariant({loop!r}): no legal loop-invariant LIRLet or "
                f"pure LIRForeignCall found inside loop {loop!r}"
            )

        new_loop: LIRStmt = replace(loop_node, body=tuple(remaining))

        # Speculation safety guard: if any hoisted expression loads memory, divides,
        # or invokes a foreign call, guard hoisted + loop against 0-trip execution.
        needs_guard = hoisted_foreign or any(
            isinstance(lt, LIRLet) and _expr_contains_load_or_div(lt.value)
            for lt in hoisted
        )
        replacement: tuple[LIRStmt, ...]
        if needs_guard:
            if isinstance(loop_node, LIRFor):
                lo_c = _eval_const_int(loop_node.start)
                hi_c = _eval_const_int(loop_node.stop)
                if lo_c is not None and hi_c is not None and lo_c < hi_c:
                    replacement = (*hoisted, new_loop)
                else:
                    guard = LIRBinary("<", loop_node.start, loop_node.stop, BOOL)
                    replacement = (
                        LIRIf(
                            cond=guard,
                            then_body=(*hoisted, new_loop),
                            uniform=True,
                        ),
                    )
            else:
                assert isinstance(loop_node, LIRWhile)
                guard = loop_node.cond
                if loop_node.max_iters is not None:
                    guard = LIRBinary(
                        "&&",
                        LIRBinary(">", loop_node.max_iters, LIRConst(0, I64), BOOL),
                        guard,
                        BOOL,
                    )
                replacement = (
                    LIRIf(
                        cond=guard,
                        then_body=(*hoisted, new_loop),
                        uniform=loop_node.uniform,
                    ),
                )
        else:
            replacement = (*hoisted, new_loop)

        new_body = _replace_slice_at_path(
            self._kernel.body, path, (idx, idx + 1), replacement
        )
        new_kernel = replace(self._kernel, body=new_body)
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="hoist_invariant",
                target=f"{loop}:{','.join(sorted(hoisted_names))}",
                evidence=(
                    FOREIGN_EVIDENCE_LABEL
                    if hoisted_foreign
                    else "structural-checked"
                ),
                details=(
                    f"hoisted invariant item(s) {sorted(hoisted_names)} out of "
                    f"{loop!r}" + (" (with zero-trip guard)" if needs_guard else "")
                ),
            ),
        )

    # -----------------------------------------------------------------------
    # Transform 5: parallelize_disjoint
    # -----------------------------------------------------------------------

    def parallelize_disjoint(
        self,
        loop: str,
        *,
        schedule: str | None = None,
        chunk_size: int | None = None,
        contract: DisjointWriteContract | None = None,
        waive_reason: str | None = None,
    ) -> Self:
        """Mark an outer non-affine ``LIRFor`` ``parallel=True`` if write-disjoint.

        When to use / Gotchas:
            - Use on outer batch/row loops in ``@kernel(non_polyhedral=True)``
              to emit ``#pragma omp parallel for``. Refuses loudly
              (:class:`LIRTransformError`) on indirect scatters, shared scalar
              races, or non-``thread_safe`` ``@loopty.foreign`` calls.
            - Optional ``schedule`` (``"static"`` | ``"dynamic"`` | ``"guided"``
              | ``"worksteal"``) and ``chunk_size`` configure the OpenMP runtime
              ``schedule(...)`` clause on the emitted loop.
            - Three justification paths: (1) automatic injective-write proof
              (``a * iv + c``), (2) explicit :class:`DisjointWriteContract`,
              or (3) explicit ``waive_reason="..."`` (never pass both).

        Example::

            sched = LIRSchedule(knl.to_lir()).parallelize_disjoint(
                "row", schedule="guided", chunk_size=16
            )

        Evidence:
            ``structural-checked`` (automatic), ``ISL-decided`` / ``Lean-proved``
            (via ``contract``), or ``waived``; ``readback-checked`` on C99.
        """
        valid_scheds = ("static", "dynamic", "guided", "worksteal")
        norm_schedule: str | None = None
        if schedule is not None:
            if not isinstance(schedule, str):
                raise LIRTransformError(
                    f"parallelize_disjoint({loop!r}): schedule must be a string "
                    f"or None, got {schedule!r}"
                )
            norm_schedule = schedule.strip().lower()
            if norm_schedule not in valid_scheds:
                raise LIRTransformError(
                    f"parallelize_disjoint({loop!r}): invalid schedule "
                    f"{schedule!r}; expected one of {list(valid_scheds)}"
                )
        if chunk_size is not None and (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or chunk_size < 1
        ):
            raise LIRTransformError(
                f"parallelize_disjoint({loop!r}): chunk_size must be a positive "
                f"int or None, got {chunk_size!r}"
            )
        if chunk_size is not None and norm_schedule is None:
            norm_schedule = "static"

        path, idx, loop_node = _resolve_single_loop(
            self._kernel, loop, allow_while=False, transform_name="parallelize_disjoint"
        )
        assert isinstance(loop_node, LIRFor)

        if contract is not None and waive_reason is not None:
            raise LIRTransformError(
                f"parallelize_disjoint({loop!r}): pass either contract=... or "
                "waive_reason=..., not both"
            )
        if waive_reason is not None and (
            not isinstance(waive_reason, str) or not waive_reason.strip()
        ):
            raise LIRTransformError(
                f"parallelize_disjoint({loop!r}): waive_reason must be non-empty"
            )

        vars_scope, bufs_scope = _collect_scope_at_path(self._kernel, path, idx)
        invariant_vars = set(vars_scope)
        eff = _analyze_effects(loop_node.body)

        # Shared enclosing scalar alloc writes are guaranteed data races unless waived.
        if eff.outer_scalar_writes and waive_reason is None:
            raise LIRTransformError(
                f"parallelize_disjoint({loop!r}): refused because loop mutates "
                f"enclosing scalar allocation(s) {sorted(eff.outer_scalar_writes)} "
                "across iterations (data race)"
            )

        # Evaluate automatic structural disjointness across every written buffer.
        iv = loop_node.var
        unproved_buffers: dict[str, str] = {}
        has_foreign_in_loop = bool(eff.foreign_calls)

        # Thread-safety check for every LIRForeignCall in the loop body.
        for fc in eff.foreign_calls:
            if not fc.thread_safe and waive_reason is None:
                raise LIRTransformError(
                    f"parallelize_disjoint({loop!r}): refused because foreign call "
                    f"{fc.spec.symbol!r} is not declared thread_safe=True "
                    "(concurrent invocations of non-thread-safe FFI are unsafe)"
                )

        # Conservative check for opaque LIRKernelCall buffer arguments.
        for call in eff.calls:
            for arg in call.args:
                if (
                    isinstance(arg, str)
                    and arg in bufs_scope
                    and not bufs_scope[arg].readonly
                ):
                    unproved_buffers[arg] = (
                        f"mutable buffer {arg!r} passed to call {call.callee!r}"
                    )

        # Check every store to an enclosing buffer.
        proved_axis_by_buf: dict[str, tuple[int, int, LIRExpr]] = {}
        for st in eff.stores:
            if not st.indices or st.buffer in eff.local_bufs:
                continue
            found_inj: tuple[int, int, LIRExpr] | None = None
            for ax, ix in enumerate(st.indices):
                lf = _expr_linear_form(ix, iv, invariant_vars)
                if lf is not None and lf[0] != 0:
                    found_inj = (ax, lf[0], _normalize_zero_offset(lf[1]))
                    break
            if found_inj is None:
                unproved_buffers[st.buffer] = (
                    f"write to {st.buffer!r} uses non-injective/indirect index "
                    f"{st.indices!r} with respect to {iv!r}"
                )
            else:
                prev = proved_axis_by_buf.get(st.buffer)
                if prev is not None and prev != found_inj:
                    unproved_buffers[st.buffer] = (
                        f"multiple writes to {st.buffer!r} do not agree on the "
                        f"same injective axis/offset in {iv!r}"
                    )
                else:
                    proved_axis_by_buf[st.buffer] = found_inj

        # Check every written buffer slice in LIRForeignCall statements.
        for fc in eff.foreign_calls:
            for fparam, arg in zip(fc.spec.params, fc.args, strict=False):
                if not fparam.is_buffer or not fparam.is_written:
                    continue
                if isinstance(arg, str):
                    if arg in eff.local_bufs:
                        continue
                    unproved_buffers[arg] = (
                        f"foreign call {fc.spec.symbol!r} writes whole buffer "
                        f"{arg!r} on every iteration of {iv!r} (overlapping writes)"
                    )
                elif isinstance(arg, LIRBufferSlice):
                    if arg.buffer in eff.local_bufs:
                        continue
                    found_fc_inj: tuple[int, int, LIRExpr] | None = None
                    for ax, ix in enumerate(arg.indices):
                        lf = _expr_linear_form(ix, iv, invariant_vars)
                        if lf is not None and lf[0] != 0:
                            found_fc_inj = (ax, lf[0], _normalize_zero_offset(lf[1]))
                            break
                    if found_fc_inj is None and not arg.indices:
                        found_fc_inj = _symbolic_stride_disjoint_key(
                            arg.offset, iv, invariant_vars, arg, fparam
                        )
                    if found_fc_inj is None:
                        unproved_buffers[arg.buffer] = (
                            f"foreign call {fc.spec.symbol!r} writes to "
                            f"{arg.buffer!r} via slice {arg!r} which is not "
                            f"proved disjoint across {iv!r}"
                        )
                    else:
                        prev = proved_axis_by_buf.get(arg.buffer)
                        if prev is not None and prev != found_fc_inj:
                            unproved_buffers[arg.buffer] = (
                                f"multiple writes to {arg.buffer!r} do not agree on "
                                f"the same disjoint slice in {iv!r}"
                            )
                        else:
                            proved_axis_by_buf[arg.buffer] = found_fc_inj

        # Check reads of any written buffer for cross-iteration RAW/WAR conflicts.
        for ld in eff.loads:
            if ld.buffer in proved_axis_by_buf and ld.buffer not in unproved_buffers:
                ax, coeff, offset = proved_axis_by_buf[ld.buffer]
                if ax < 0 or ax >= len(ld.indices):
                    unproved_buffers[ld.buffer] = (
                        f"read of written buffer {ld.buffer!r} has mismatched rank"
                    )
                    continue
                lf = _expr_linear_form(ld.indices[ax], iv, invariant_vars)
                if (
                    lf is None
                    or lf[0] != coeff
                    or _normalize_zero_offset(lf[1]) != offset
                ):
                    unproved_buffers[ld.buffer] = (
                        f"cross-iteration read-write conflict on {ld.buffer!r}: "
                        f"reads {ld.indices!r} while writing along {iv!r}"
                    )

        for fc in eff.foreign_calls:
            for fparam, arg in zip(fc.spec.params, fc.args, strict=False):
                if not fparam.is_buffer or not fparam.is_read:
                    continue
                bname = arg.buffer if isinstance(arg, LIRBufferSlice) else arg
                if not isinstance(bname, str):
                    continue
                if bname not in proved_axis_by_buf or bname in unproved_buffers:
                    continue
                expected_key = proved_axis_by_buf[bname]
                if isinstance(arg, str):
                    unproved_buffers[bname] = (
                        f"cross-iteration read-write conflict on {bname!r}: "
                        f"foreign call {fc.spec.symbol!r} reads whole buffer "
                        f"while writing along {iv!r}"
                    )
                    continue
                read_key: tuple[int, int, LIRExpr] | None = None
                for ax, ix in enumerate(arg.indices):
                    lf = _expr_linear_form(ix, iv, invariant_vars)
                    if lf is not None and lf[0] != 0:
                        read_key = (ax, lf[0], _normalize_zero_offset(lf[1]))
                        break
                if read_key is None and not arg.indices:
                    read_key = _symbolic_stride_disjoint_key(
                        arg.offset, iv, invariant_vars, arg, fparam
                    )
                if read_key != expected_key:
                    unproved_buffers[bname] = (
                        f"cross-iteration read-write conflict on {bname!r}: "
                        f"foreign call {fc.spec.symbol!r} reads slice {arg!r} "
                        f"which may alias another iteration's write along {iv!r}"
                    )

        # Decide evidence & authorization.
        evidence: str
        used_contract: DisjointWriteContract | None = None
        used_waiver: str | None = None
        details: str

        if not unproved_buffers and contract is None and waive_reason is None:
            evidence = (
                FOREIGN_EVIDENCE_LABEL
                if has_foreign_in_loop
                else "structural-checked"
            )
            details = (
                f"structurally proved write-disjoint across {iv!r} for buffer(s) "
                f"{sorted(proved_axis_by_buf)}"
                + (
                    " (relies on declared thread_safe=True FFI contract)"
                    if has_foreign_in_loop
                    else ""
                )
            )
        elif contract is not None:
            if not isinstance(contract, DisjointWriteContract):
                raise LIRTransformError(
                    f"parallelize_disjoint({loop!r}): contract must be a "
                    f"DisjointWriteContract, got {type(contract).__name__}"
                )
            if contract.loop_var != iv:
                raise LIRTransformError(
                    f"parallelize_disjoint({loop!r}): DisjointWriteContract is for "
                    f"loop_var={contract.loop_var!r}, not {iv!r}"
                )
            if contract.buffers:
                uncovered = set(unproved_buffers) - set(contract.buffers)
                if uncovered:
                    raise LIRTransformError(
                        f"parallelize_disjoint({loop!r}): contract covers "
                        f"{list(contract.buffers)} but leaves unproved write(s) on "
                        f"{sorted(uncovered)}"
                    )
            unproved_index_syms: dict[str, set[str]] = {
                b: set() for b in unproved_buffers
            }
            unproved_store_indices: dict[str, list[tuple[LIRExpr, ...]]] = {
                b: [] for b in unproved_buffers
            }
            for st in eff.stores:
                if st.buffer in unproved_index_syms:
                    if st.indices:
                        unproved_store_indices[st.buffer].append(st.indices)
                    for ix in st.indices:
                        unproved_index_syms[st.buffer].update(
                            collect_index_symbols(ix, iv)
                        )
            for fc in eff.foreign_calls:
                for fparam, arg in zip(fc.spec.params, fc.args, strict=False):
                    if not fparam.is_buffer or not fparam.is_written:
                        continue
                    if isinstance(arg, LIRBufferSlice) and (
                        arg.buffer in unproved_index_syms
                    ):
                        for ix in arg.indices:
                            unproved_index_syms[arg.buffer].update(
                                collect_index_symbols(ix, iv)
                            )
                        if arg.offset is not None:
                            unproved_index_syms[arg.buffer].update(
                                collect_index_symbols(arg.offset, iv)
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
                unproved_buffers,
                unproved_index_syms,
                context=f"parallelize_disjoint({loop!r})",
                expected_obligations=expected_obs,
            )
            evidence = contract.evidence
            used_contract = contract
            details = f"parallelized {iv!r} under contract: {contract.statement}"
        elif waive_reason is not None:
            evidence = "waived"
            used_waiver = waive_reason
            details = f"parallelized {iv!r} via explicit waiver: {waive_reason}"
        else:
            reasons_txt = "; ".join(
                f"{b}: {r}" for b, r in sorted(unproved_buffers.items())
            )
            raise LIRTransformError(
                f"parallelize_disjoint({loop!r}): refused because writes are not "
                f"structurally write-disjoint ({reasons_txt}). Supply a "
                "DisjointWriteContract (e.g. backed by a lanky fact/claim) or "
                "explicit waive_reason=... to authorize parallelization."
            )

        par_loop = replace(
            loop_node,
            parallel=True,
            schedule_policy=(
                norm_schedule
                if norm_schedule is not None
                else loop_node.schedule_policy
            ),
            schedule_chunk=(
                chunk_size
                if chunk_size is not None
                else (
                    None
                    if norm_schedule is not None
                    else loop_node.schedule_chunk
                )
            ),
        )
        new_body = _replace_slice_at_path(
            self._kernel.body, path, (idx, idx + 1), (par_loop,)
        )
        new_kernel = replace(self._kernel, body=new_body)
        return self._next(
            new_kernel,
            LIRTransformRecord(
                transform="parallelize_disjoint",
                target=loop,
                evidence=evidence,
                contract=used_contract,
                waiver=used_waiver,
                details=details,
            ),
        )

    # -----------------------------------------------------------------------
    # Multi-Layer Transforms (v0.19.0 — delegated to loopty.ir.lir_multilayer)
    # -----------------------------------------------------------------------

    def schedule_dynamic(
        self,
        loop: str | RegionHandle,
        *,
        policy: str = "guided",
        chunk: int | None = None,
        chunk_size: int | None = None,
        contract: DisjointWriteContract | None = None,
        waive_reason: str | None = None,
    ) -> Self:
        """Configure dynamic/guided OpenMP scheduling on an imbalanced LIR loop.

        When to use / Gotchas:
            - Use on variable-work loops (CSR rows with skewed degree, adaptive
              tree/quadrature boxes, ``while``-heavy iterations) where static
              OpenMP partitioning causes tail-thread stragglers.
            - ``policy`` is ``"guided"`` (default, low overhead) or ``"dynamic"``
              with optional ``chunk`` / ``chunk_size``. Requires write
              disjointness (auto-proved or via ``contract`` / ``waive_reason``).

        Example::

            sched = LIRSchedule(knl.to_lir()).schedule_dynamic(
                "row", policy="guided", chunk=16
            )

        Evidence:
            ``structural-checked`` (or ``ISL-decided`` via ``contract``;
            ``readback-checked`` on emitted C99).
        """
        from loopty.ir.lir_multilayer import apply_schedule_dynamic

        if chunk is not None and chunk_size is not None:
            raise LIRTransformError(
                f"schedule_dynamic({loop!r}): pass either chunk=... or "
                "chunk_size=..., not both"
            )
        eff_chunk = chunk if chunk is not None else chunk_size

        return apply_schedule_dynamic(
            self,
            loop,
            policy=policy,
            chunk=eff_chunk,
            contract=contract,
            waive_reason=waive_reason,
        )

    def double_buffer(
        self,
        loop: str | RegionHandle,
        buf: str,
        *,
        stages: int = 2,
    ) -> Self:
        """Transform a staged temporary buffer into a ``stages``-deep ring buffer."""
        from loopty.ir.lir_multilayer import apply_double_buffer

        return apply_double_buffer(self, loop, buf, stages=stages)

    def overlap_comm(
        self,
        halo_stage: str | RegionHandle,
        interior_region: str | RegionHandle,
        boundary_region: str | RegionHandle,
    ) -> Self:
        """Structure async halo exchange overlapped with local interior compute."""
        from loopty.ir.lir_multilayer import apply_overlap_comm

        return apply_overlap_comm(self, halo_stage, interior_region, boundary_region)

    def split_roles(
        self,
        loop_or_block: str | RegionHandle,
        *,
        producer: str | RegionHandle,
        consumer: str | RegionHandle,
        barrier_stages: int = 2,
    ) -> Self:
        """Split a loop or block into producer/consumer roles with explicit barriers."""
        from loopty.ir.lir_multilayer import apply_split_roles

        return apply_split_roles(
            self,
            loop_or_block,
            producer=producer,
            consumer=consumer,
            barrier_stages=barrier_stages,
        )

    # -----------------------------------------------------------------------
    # Pure-LIR Optimization Pass
    # -----------------------------------------------------------------------

    def optimize_lir(self) -> Self:
        """Apply zero-``loopy`` LIR optimization passes (tiles & accumulators)."""
        opt_kernel = optimize_lir(self._kernel)
        opt_callees = tuple(optimize_lir(c) for c in self._callees)
        return self._next(
            opt_kernel,
            LIRTransformRecord(
                transform="optimize_lir",
                target=self._kernel.name,
                evidence="structural-checked",
                details="applied zero-loopy LIR tile and accumulator passes",
            ),
            callees=opt_callees,
        )
