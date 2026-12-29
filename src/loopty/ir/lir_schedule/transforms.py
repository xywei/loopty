# SPDX-License-Identifier: MIT
"""Hoisting, parallelization, multi-layer, and pure-LIR optimization transform mixin."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Self

from loopty.ir.lir import (
    BOOL,
    I64,
    LIRAlloc,
    LIRAtomic,
    LIRBinary,
    LIRConst,
    LIRExpr,
    LIRFor,
    LIRIf,
    LIRKernel,
    LIRKernelCall,
    LIRLet,
    LIRStmt,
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
from .types import DisjointWriteContract, LIRTransformError, LIRTransformRecord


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

        Checks that hoisted expressions do not depend on the loop induction
        variable, non-hoisted loop-local definitions, or any buffer/scalar
        mutated anywhere inside the loop body. When a hoisted binding performs a
        memory load or division, automatically wraps the hoisted preface + loop
        in a zero-trip execution guard so 0-iteration loops never speculate.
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

        hoisted: list[LIRLet] = []
        hoisted_names: set[str] = set()
        remaining: list[LIRStmt] = []
        non_hoisted_defs: set[str] = set()
        found_wanted: set[str] = set()

        for s in loop_node.body:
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

            # Track any local definitions that stay inside the loop.
            if isinstance(s, LIRLet):
                non_hoisted_defs.add(s.name)
            elif isinstance(s, LIRAlloc):
                non_hoisted_defs.add(s.name)
            elif isinstance(s, LIRAtomic) and s.result_var:
                non_hoisted_defs.add(s.result_var)
            elif isinstance(s, LIRKernelCall) and s.result:
                non_hoisted_defs.add(s.result)
            remaining.append(s)

        if wanted is not None:
            missing = wanted - found_wanted
            if missing:
                raise LIRTransformError(
                    f"hoist_invariant({loop!r}): top-level LIRLet binding(s) "
                    f"{sorted(missing)} not found inside loop {loop!r}"
                )
        if not hoisted:
            raise LIRTransformError(
                f"hoist_invariant({loop!r}): no legal loop-invariant LIRLet "
                f"bindings found inside loop {loop!r}"
            )

        new_loop: LIRStmt = replace(loop_node, body=tuple(remaining))

        # Speculation safety guard: if any hoisted expression loads memory or divides,
        # guard hoisted_lets + loop so 0-trip execution never runs hoisted loads/divs.
        needs_guard = any(_expr_contains_load_or_div(lt.value) for lt in hoisted)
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
                evidence="structural-checked",
                details=(
                    f"hoisted invariant binding(s) {sorted(hoisted_names)} out of "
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
        contract: DisjointWriteContract | None = None,
        waive_reason: str | None = None,
    ) -> Self:
        """Mark an outer non-affine ``LIRFor`` ``parallel=True`` if write-disjoint.

        Accepts three explicit justification paths:
        1. **Automatic structural disjointness proof** (``"structural-checked"``):
           every write targets an enclosing buffer along an axis indexed by an
           injective affine function ``a * loop_var + c`` (``a != 0``, ``c``
           loop-invariant) with no cross-iteration read-write conflict and no
           shared enclosing scalar writes.
        2. **Explicit :class:`DisjointWriteContract`** (``"Lanky-contract"`` /
           ``"ISL-decided"`` / ``"Lean-proved"``).
        3. **Explicit ``waive_reason``** (``"waived"``).

        Refuses loudly (:class:`LIRTransformError`) on indirect scatters, shared
        scalar races, or cross-iteration dependences when uncontracted/unwaived.
        """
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

        # Check reads of any written buffer for cross-iteration RAW/WAR conflicts.
        for ld in eff.loads:
            if ld.buffer in proved_axis_by_buf and ld.buffer not in unproved_buffers:
                ax, coeff, offset = proved_axis_by_buf[ld.buffer]
                if ax >= len(ld.indices):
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

        # Decide evidence & authorization.
        evidence: str
        used_contract: DisjointWriteContract | None = None
        used_waiver: str | None = None
        details: str

        if not unproved_buffers and contract is None and waive_reason is None:
            evidence = "structural-checked"
            details = (
                f"structurally proved write-disjoint across {iv!r} for buffer(s) "
                f"{sorted(proved_axis_by_buf)}"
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

        par_loop = replace(loop_node, parallel=True)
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
        contract: DisjointWriteContract | None = None,
        waive_reason: str | None = None,
    ) -> Self:
        """Mark an imbalanced/non-polyhedral loop with dynamic OpenMP scheduling."""
        from loopty.ir.lir_multilayer import apply_schedule_dynamic

        return apply_schedule_dynamic(
            self,
            loop,
            policy=policy,
            chunk=chunk,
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
