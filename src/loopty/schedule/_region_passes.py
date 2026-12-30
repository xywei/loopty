# SPDX-License-Identifier: MIT
"""Unified region addressing, Region Lineage DAG, LIR delegation, arena plan & AOT.

Mixin composed into :class:`~loopty.schedule.Schedule` so every ``@kernel``
(whether pure affine ``Term``-backed or non-affine/complex/while LIR-backed)
exposes one seamless, zero-``loopy`` API:

- First-class Region Addressing: ``regions()``, ``region(...)``,
  ``show_regions()``, ``region_lineage()``.
- Structural island-shaping transforms: ``stage_gather()``, ``chunk_ragged()``,
  ``fission()``, ``hoist_invariant()``, ``parallelize_disjoint()``,
  ``on_region()``, ``optimize_lir()``.
- Multi-stage ``arena_plan()`` (liveness-colored zero-``malloc`` shared buffer
  plan) and ``build_aot()`` (native C99 or WebAssembly library bundle).

Design invariants:
- Zero eager ``loopy``, ``islpy``, ``pyopencl``, or ``loopty.backends.lower``
  imports at module load.
- Zero static upward subpackage imports (uses ``importlib.import_module`` only
  when ``arena_plan()`` or ``build_aot()`` is invoked).
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from loopty.ir.region_lineage import (
    AFFINE_STATUS,
    RegionHandle,
    RegionLineage,
    RegionLineageEdge,
    build_semantic_path,
    format_region_table,
    resolve_region_selector,
)


def _extract_file_lineno(where: str) -> int | None:
    """Parse trailing ``:line`` from a ``Stmt.where`` source location string."""
    if not where or ":" not in where:
        return None
    tail = where.rsplit(":", 1)[-1].strip()
    return int(tail) if tail.isdigit() else None


def _term_region_handles(sched: Any) -> tuple[RegionHandle, ...]:
    """Derive first-class :class:`RegionHandle`s for an affine ``Term`` Schedule."""
    term = sched._term
    source = getattr(sched, "_source", None)
    anchors = getattr(source, "anchors", None)

    # Map statement ID -> call label (from inlined sub-@kernel calls).
    stmt_to_call: dict[str, str] = {}
    for call in getattr(term, "calls", ()):
        for sid in getattr(call, "statements", ()):
            stmt_to_call[sid] = call.label
    for scope in getattr(term, "scopes", ()):
        for sid in getattr(scope, "statements", ()):
            stmt_to_call.setdefault(sid, scope.call)

    # Group live statements by anchor (`with region(...)` > call > `# @label:` > auto).
    # For nested `with region("outer"): with region("inner"):`, also synthesize
    # ancestor group handles so both `"outer"` and `"outer/inner"` are addressable.
    grouped: dict[str, list[Any]] = {}
    group_meta: dict[str, tuple[str | None, str, tuple[str, ...], str, str | None]] = {}
    auto_counts: dict[str, int] = {}

    for stmt in term.stmts:
        if stmt.id in getattr(sched, "_gone", frozenset()):
            continue
        file_ln = _extract_file_lineno(getattr(stmt, "where", ""))
        reg_chain: tuple[str, ...] = ()
        lbl_anchors: tuple[str, ...] = ()
        if anchors is not None and file_ln is not None:
            reg_chain = anchors.region_chain_for_line(file_ln, file_lineno=True)
            lbl_anchors = anchors.labels_for_line(file_ln, file_lineno=True)

        call_anchor = stmt_to_call.get(stmt.id)
        if reg_chain:
            # Record every prefix in the nested chain (outermost -> innermost) so
            # both `"vcycle"` and `"vcycle/smoother"` resolve cleanly!
            for depth in range(len(reg_chain)):
                prefix = reg_chain[: depth + 1]
                hier = "/".join(prefix)
                leaf = prefix[-1]
                parent = "/".join(prefix[:-1]) if depth > 0 else None
                key = hier
                akind = "region"
                explicit_anchor: str | None = leaf
                lbls_here = lbl_anchors if depth == len(reg_chain) - 1 else ()
                grouped.setdefault(key, []).append(stmt)
                if key not in group_meta:
                    group_meta[key] = (explicit_anchor, akind, lbls_here, hier, parent)
                else:
                    prev_anc, prev_kind, prev_lbls, prev_hier, prev_parent = group_meta[
                        key
                    ]
                    merged_lbls = tuple(dict.fromkeys((*prev_lbls, *lbls_here)))
                    group_meta[key] = (
                        prev_anc,
                        prev_kind,
                        merged_lbls,
                        prev_hier,
                        prev_parent,
                    )
            continue
        elif call_anchor is not None:
            key = call_anchor
            akind = "callee"
            explicit_anchor = call_anchor
            hier = call_anchor
            parent = None
        elif lbl_anchors:
            key = lbl_anchors[0]
            akind = "label"
            explicit_anchor = lbl_anchors[0]
            hier = lbl_anchors[0]
            parent = None
        else:
            sem = build_semantic_path(
                (),
                tuple(stmt.inames),
                (stmt.assignee.array,),
                fallback=stmt.id,
            )
            cnt = auto_counts.get(sem, 0) + 1
            auto_counts[sem] = cnt
            key = sem if cnt == 1 else f"{sem}@{cnt}"
            akind = "auto"
            explicit_anchor = None
            hier = ""
            parent = None

        grouped.setdefault(key, []).append(stmt)
        if key not in group_meta:
            group_meta[key] = (explicit_anchor, akind, lbl_anchors, hier, parent)
        else:
            prev_anc, prev_kind, prev_lbls, prev_hier, prev_parent = group_meta[key]
            merged_lbls = tuple(dict.fromkeys((*prev_lbls, *lbl_anchors)))
            group_meta[key] = (
                prev_anc,
                prev_kind,
                merged_lbls,
                prev_hier,
                prev_parent,
            )

    handles: list[RegionHandle] = []
    from loopty.ir.trace.reductions import accesses_in

    for key, stmts in grouped.items():
        explicit_anchor, akind, lbls, hier, parent = group_meta[key]
        loops: list[str] = []
        outputs: list[str] = []
        reads: list[str] = []
        for s in stmts:
            for iname in s.inames:
                if iname not in loops:
                    loops.append(iname)
            if s.assignee.array not in outputs:
                outputs.append(s.assignee.array)
            for acc in accesses_in(s.expr):
                if acc.array not in reads:
                    reads.append(acc.array)
            for ix in s.assignee.indices:
                for acc in accesses_in(ix):
                    if acc.array not in reads:
                        reads.append(acc.array)
        out_set = set(outputs)
        inputs = tuple(r for r in reads if r not in out_set)
        rw = tuple(r for r in reads if r in out_set)
        sem = build_semantic_path((), loops, outputs, fallback=key)
        handles.append(
            RegionHandle(
                id=key,
                semantic_path=sem,
                is_affine=True,
                liftable=True,
                anchor=explicit_anchor,
                anchor_kind=akind,  # type: ignore[arg-type]
                enclosing_loops=(),
                loops=tuple(loops),
                inputs=inputs,
                outputs=tuple(outputs),
                read_write=rw,
                params=tuple(term.sizes),
                labels=lbls,
                hierarchical_path=hier,
                parent_region=parent,
            )
        )
    return tuple(handles)


def _compute_term_arena_plan(
    sched: Any,
    *,
    sizes: Mapping[str, int] | None = None,
    alignment: int = 64,
) -> Any:
    """Compute a liveness-colored zero-``malloc`` :class:`ArenaPlan`."""
    if alignment <= 0 or (alignment & (alignment - 1)) != 0:
        raise ValueError(
            f"alignment must be a positive power of two, got {alignment}"
        )
    arena_mod = importlib.import_module("loopty.pipeline.arena")
    ArenaAllocation = arena_mod.ArenaAllocation
    ArenaPlan = arena_mod.ArenaPlan
    align_up = arena_mod.align_up
    eval_dim_expr = arena_mod.eval_dim_expr

    term = sched._term
    temps = dict(getattr(term, "temporaries", ()))
    flags = {flag for flag, _msg in getattr(term, "checks", ())}
    gone = getattr(sched, "_gone", frozenset())
    active_temps = {
        name: typ
        for name, typ in temps.items()
        if name not in flags and name not in gone
    }
    if not active_temps:
        return ArenaPlan(
            allocations={},
            alignment=alignment,
            naive_scratch_bytes=0,
            arena_bytes=0,
        )

    merged_sizes = {**getattr(sched, "_sizes", {}), **(sizes or {})}

    # Group statements into logical stages (one stage per sub-@kernel call or
    # standalone statement).
    stages: list[tuple[Any, ...]] = []
    calls = getattr(term, "calls", ())
    if calls:
        claimed: set[str] = set()
        stmt_by_id = {s.id: s for s in term.stmts}
        for call in calls:
            c_stmts = tuple(
                stmt_by_id[sid]
                for sid in call.statements
                if sid in stmt_by_id and sid not in gone
            )
            if c_stmts:
                stages.append(c_stmts)
                claimed.update(s.id for s in c_stmts)
        for s in term.stmts:
            if s.id not in claimed and s.id not in gone:
                stages.append((s,))
    else:
        for s in term.stmts:
            if s.id not in gone:
                stages.append((s,))

    from loopty.ir.trace.reductions import accesses_in

    intervals: dict[str, list[int]] = {}
    for st_idx, stmts in enumerate(stages):
        touched: set[str] = set()
        for s in stmts:
            touched.add(s.assignee.array)
            for acc in accesses_in(s.expr):
                touched.add(acc.array)
            for ix in s.assignee.indices:
                for acc in accesses_in(ix):
                    touched.add(acc.array)
        for bname in touched & set(active_temps):
            if bname not in intervals:
                intervals[bname] = [st_idx, st_idx]
            else:
                intervals[bname][1] = st_idx

    from loopty.ir.lir import LIRType

    entries: list[tuple[str, int, int, int, int, tuple[int, ...], Any]] = []
    naive_bytes = 0
    for bname, typ in active_temps.items():
        dims: list[int] = []
        for ax in typ.axes:
            dims.append(int(eval_dim_expr(str(ax), merged_sizes)))
        numel = 1
        for d in dims:
            numel *= d
        lir_dt = LIRType.from_dtype(typ.dtype)
        nbytes = numel * lir_dt.byte_width
        aligned_nbytes = align_up(max(nbytes, 1), alignment)
        naive_bytes += aligned_nbytes
        fw, lr = intervals.get(bname, [0, max(len(stages) - 1, 0)])
        entries.append(
            (bname, fw, lr, nbytes, aligned_nbytes, tuple(dims), lir_dt.scalar)
        )
    entries.sort(key=lambda item: (item[1], -item[4], item[0]))

    allocs: dict[str, Any] = {}
    arena_bytes = 0
    for bname, fw, lr, nbytes, aligned_nbytes, shape_vals, dtype_str in entries:
        active = [
            o for o in allocs.values() if o.first_write <= lr and fw <= o.last_read
        ]
        used_colors = {o.color for o in active}
        color = 0
        while color in used_colors:
            color += 1
        cand = 0
        ranges = sorted((o.offset, o.offset + o.aligned_nbytes) for o in active)
        for sb, eb in ranges:
            if cand + aligned_nbytes <= sb:
                break
            if cand < eb:
                cand = align_up(eb, alignment)
        allocs[bname] = ArenaAllocation(
            name=bname,
            offset=cand,
            nbytes=nbytes,
            aligned_nbytes=aligned_nbytes,
            first_write=fw,
            last_read=lr,
            color=color,
            dtype=dtype_str,
            shape=shape_vals,
        )
        arena_bytes = max(arena_bytes, align_up(cand + aligned_nbytes, alignment))

    plan = ArenaPlan(
        allocations=allocs,
        alignment=alignment,
        naive_scratch_bytes=naive_bytes,
        arena_bytes=arena_bytes,
    )
    plan.verify_disjoint()
    return plan


class _ScheduleRegionMixin:
    """Unified region addressing, lineage DAG, LIR delegation, arena plan & AOT."""

    def _is_lir_backed(self) -> bool:
        return getattr(self, "_lir_schedule", None) is not None

    def _as_lir_schedule(self) -> Any:
        lir_sched = getattr(self, "_lir_schedule", None)
        if lir_sched is not None:
            return lir_sched
        from loopty.ir.lir_schedule import LIRSchedule

        ftz_mode = str(getattr(self, "_ftz_mode", "off"))
        ftz_enabled = bool(getattr(self, "_ftz_enabled", False))
        source = getattr(self, "_source", None)
        if (
            not getattr(self, "_steps", ())
            and source is not None
            and hasattr(source, "to_lir")
            and getattr(getattr(source, "anchors", None), "all_names", ())
        ):
            try:
                lowered = source.to_lir()
                return LIRSchedule(
                    lowered.kernel,
                    _callees=lowered.callees,
                    _ftz_mode=ftz_mode,
                    _ftz_enabled=ftz_enabled,
                )
            except Exception:  # noqa: BLE001
                pass

        lir_lower_mod = importlib.import_module("loopty.backends.lir_lower")
        lir_knl = lir_lower_mod.lower_schedule_to_lir(self, check_soundness=False)
        return LIRSchedule(
            lir_knl, _ftz_mode=ftz_mode, _ftz_enabled=ftz_enabled
        )

    def _wrap_lir_schedule(self, lir_sched: Any) -> Any:
        cls = type(self)
        origin_sched = getattr(self, "_origin_schedule", None)
        if (
            origin_sched is None
            and not self._is_lir_backed()
            and hasattr(self, "_term")
        ):
            origin_sched = self
        return cls._from_lir_schedule(
            lir_sched,
            source=getattr(self, "_source", lir_sched.kernel),
            target=getattr(self, "_target", "c"),
            strict_soundness=getattr(self, "_strict_soundness", None),
            origin_schedule=origin_sched,
            waivers=getattr(self, "_waivers", None),
        )

    @property
    def kernel(self) -> Any:
        """Underlying :class:`LIRKernel` when LIR-backed (or legacy kernel)."""
        if self._is_lir_backed():
            return self._lir_schedule.kernel
        return getattr(self, "_kernel", None)

    @property
    def callees(self) -> tuple[Any, ...]:
        """Attached helper callees when LIR-backed."""
        if self._is_lir_backed():
            return self._lir_schedule.callees
        return ()

    def _with_preset_report(self, report: Any) -> Any:
        if self._is_lir_backed():
            return self._wrap_lir_schedule(
                self._lir_schedule._with_preset_report(report)
            )
        out = self._clone()
        out._preset_report = report
        return out

    # -----------------------------------------------------------------------
    # First-Class Region Addressing & Region Lineage DAG
    # -----------------------------------------------------------------------

    def regions(
        self,
        *,
        require_loop: bool = True,
        include_non_affine: bool = False,
    ) -> tuple[Any, ...]:
        """Return active region handles for this schedule."""
        if self._is_lir_backed():
            return self._lir_schedule.regions(
                require_loop=require_loop,
                include_non_affine=include_non_affine,
            )
        return _term_region_handles(self)

    def region(
        self,
        name: str | RegionHandle | None = None,
        *,
        writes: str | None = None,
        reads: str | None = None,
        loop: str | None = None,
        affine: bool | None = None,
    ) -> RegionHandle:
        """Address a region by anchor, semantic path, or structural selector."""
        if self._is_lir_backed():
            return self._lir_schedule.region(
                name, writes=writes, reads=reads, loop=loop, affine=affine
            )
        handles = _term_region_handles(self)
        lineage = self.region_lineage()
        return resolve_region_selector(
            handles,
            lineage,
            name=name,
            writes=writes,
            reads=reads,
            loop=loop,
            affine=affine,
        )

    def show_regions(self) -> str:
        """Render a human-readable summary of active regions and lineage DAG."""
        if self._is_lir_backed():
            return self._lir_schedule.show_regions()
        handles = _term_region_handles(self)
        return format_region_table(
            handles,
            lineage=self.region_lineage(),
            title=f"Regions of {self._term.name}",
        )

    def region_lineage(self) -> RegionLineage:
        """Return the immutable Region Lineage DAG for this schedule."""
        if self._is_lir_backed():
            return self._lir_schedule.region_lineage()
        stored = getattr(self, "_region_lineage", None)
        handles = _term_region_handles(self)
        if stored is None:
            return RegionLineage(edges=(), active=handles)
        return RegionLineage(edges=stored.edges, active=handles)

    # -----------------------------------------------------------------------
    # Structural Island-Shaping Transforms (Unified on Schedule)
    # -----------------------------------------------------------------------

    def stage_gather(
        self,
        loop: str | RegionHandle,
        array: str,
        *,
        index_expr: Any = None,
        into: str | None = None,
        region_name: str | None = None,
    ) -> Any:
        """Stage indirect reads into a contiguous scratch buffer."""
        nxt = self._as_lir_schedule().stage_gather(
            loop, array, index_expr=index_expr, into=into, region_name=region_name
        )
        return self._wrap_lir_schedule(nxt)

    def fission(
        self,
        loop: str | RegionHandle,
        split_at: int | None = None,
        *,
        at: str | None = None,
        names: tuple[str | None, str | None] | None = None,
    ) -> Any:
        """Split a loop body at a statement index or ``# @label:`` anchor."""
        nxt = self._as_lir_schedule().fission(loop, split_at, at=at, names=names)
        return self._wrap_lir_schedule(nxt)

    def chunk_ragged(
        self,
        loop: str | RegionHandle,
        chunk_size: int,
        *,
        region_name: str | None = None,
        outer_var: str | None = None,
        inner_var: str | None = None,
    ) -> Any:
        """Strip-mine a ragged loop into a fixed-size tile + tail epilogue."""
        nxt = self._as_lir_schedule().chunk_ragged(
            loop,
            chunk_size,
            region_name=region_name,
            outer_var=outer_var,
            inner_var=inner_var,
        )
        return self._wrap_lir_schedule(nxt)

    def hoist_invariant(
        self,
        loop: str | RegionHandle,
        target: str | Sequence[str] | None = None,
    ) -> Any:
        """Hoist pure loop-invariant bindings out of ``for``/``while``."""
        nxt = self._as_lir_schedule().hoist_invariant(loop, target=target)
        return self._wrap_lir_schedule(nxt)

    def parallelize_disjoint(
        self,
        loop: str | RegionHandle,
        *,
        contract: Any = None,
        waive_reason: str | None = None,
    ) -> Any:
        """Mark a write-disjoint outer non-affine loop parallel."""
        nxt = self._as_lir_schedule().parallelize_disjoint(
            loop, contract=contract, waive_reason=waive_reason
        )
        return self._wrap_lir_schedule(nxt)

    def schedule_dynamic(
        self,
        loop: str | RegionHandle,
        *,
        policy: str = "guided",
        chunk: int | None = None,
        contract: Any = None,
        waive_reason: str | None = None,
    ) -> Any:
        """Mark an imbalanced/non-polyhedral loop with dynamic OpenMP scheduling."""
        nxt = self._as_lir_schedule().schedule_dynamic(
            loop,
            policy=policy,
            chunk=chunk,
            contract=contract,
            waive_reason=waive_reason,
        )
        return self._wrap_lir_schedule(nxt)

    def double_buffer(
        self,
        loop: str | RegionHandle,
        buf: str,
        *,
        stages: int = 2,
    ) -> Any:
        """Transform a staged temporary buffer into a ``stages``-deep ring buffer."""
        nxt = self._as_lir_schedule().double_buffer(loop, buf, stages=stages)
        return self._wrap_lir_schedule(nxt)

    def overlap_comm(
        self,
        halo_stage: str | RegionHandle,
        interior_region: str | RegionHandle,
        boundary_region: str | RegionHandle,
    ) -> Any:
        """Structure async halo exchange overlapped with local interior compute."""
        nxt = self._as_lir_schedule().overlap_comm(
            halo_stage, interior_region, boundary_region
        )
        return self._wrap_lir_schedule(nxt)

    def split_roles(
        self,
        loop_or_block: str | RegionHandle,
        *,
        producer: str | RegionHandle,
        consumer: str | RegionHandle,
        barrier_stages: int = 2,
    ) -> Any:
        """Split a loop or block into producer/consumer roles with explicit barriers."""
        nxt = self._as_lir_schedule().split_roles(
            loop_or_block,
            producer=producer,
            consumer=consumer,
            barrier_stages=barrier_stages,
        )
        return self._wrap_lir_schedule(nxt)

    def on_region(
        self,
        name: str | RegionHandle,
        fn: Callable[[Any], Any],
        *,
        optimize: bool = True,
        outline: bool = False,
        certify: bool = False,
        strict_soundness: bool | None = None,
        minimum_proof: str | None = None,
        target: str = "c",
    ) -> Any:
        """Lift an affine region to ``Schedule``, apply ``fn``, and splice back."""
        nxt = self._as_lir_schedule().on_region(
            name,
            fn,
            optimize=optimize,
            outline=outline,
            certify=certify,
            strict_soundness=strict_soundness,
            minimum_proof=minimum_proof,
            target=target,
        )
        return self._wrap_lir_schedule(nxt)

    def optimize_lir(self) -> Any:
        """Apply zero-``loopy`` LIR optimization passes."""
        nxt = self._as_lir_schedule().optimize_lir()
        return self._wrap_lir_schedule(nxt)

    def emit_c(self, **kwargs: Any) -> str:
        """Emit standalone C99 source."""
        if getattr(self, "_pipeline", None) is not None:
            arena_mod = importlib.import_module("loopty.pipeline.arena")
            return arena_mod.emit_pipeline_c(self._pipeline, **kwargs)
        return self._as_lir_schedule().emit_c(**kwargs)

    def to_aot_spec(self, **kwargs: Any) -> Any:
        """Package this schedule as an :class:`AOTKernelSpec`."""
        aot_mod = importlib.import_module("loopty.backends.aot")
        if self._is_lir_backed():
            if getattr(self, "_origin_schedule", None) is not None:
                return aot_mod.AOTKernelSpec(
                    source=self,
                    name=kwargs.pop("name", None) or self._lir_schedule.kernel.name,
                    **kwargs,
                )
            return self._lir_schedule.to_aot_spec(**kwargs)
        return aot_mod.AOTKernelSpec(
            source=self,
            name=kwargs.pop("name", None) or self._term.name,
            **kwargs,
        )

    # -----------------------------------------------------------------------
    # Multi-Stage Arena Plan & Unified AOT Build
    # -----------------------------------------------------------------------

    def arena_plan(
        self,
        *,
        sizes: Mapping[str, int] | None = None,
        alignment: int = 64,
    ) -> Any:
        """Return a liveness-colored zero-``malloc`` :class:`ArenaPlan`."""
        if getattr(self, "_pipeline", None) is not None:
            return self._pipeline.arena_plan(sizes=sizes, alignment=alignment)
        if self._is_lir_backed():
            return self._lir_schedule.arena_plan(sizes=sizes, alignment=alignment)
        return _compute_term_arena_plan(self, sizes=sizes, alignment=alignment)

    def build_aot(
        self,
        *,
        name: str | None = None,
        output_dir: str | Path,
        target: str = "native",
        external_modules: Sequence[Any] = (),
        openmp: bool = True,
        arena_bytes: int | None = None,
        verify_readback: bool | str = True,
        certify: bool = False,
        strict_soundness: bool | None = None,
        minimum_proof: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Build this schedule into an AOT native or WebAssembly library bundle.

        Delegates directly to :func:`loopty.aot.build_library`.
        """
        aot_mod = importlib.import_module("loopty.backends.aot")
        kernel_name = (
            self._lir_schedule.kernel.name if self._is_lir_backed() else self._term.name
        )
        lib_name = name or kernel_name
        aot_target = "c" if target in ("native", "c") else target
        eff_strict = (
            strict_soundness
            if strict_soundness is not None
            else getattr(self, "_strict_soundness", None)
        )
        spec = aot_mod.AOTKernelSpec(
            source=self,
            name=kernel_name,
            strict_soundness=eff_strict,
            minimum_proof=minimum_proof,
            certify=certify,
            verify_readback=verify_readback,
        )
        return aot_mod.build_library(
            [spec],
            output_dir,
            name=lib_name,
            target=aot_target,
            openmp=False if aot_target == "wasm" else openmp,
            arena_bytes=arena_bytes,
            verify_readback=verify_readback,
            certify=certify,
            strict_soundness=eff_strict,
            minimum_proof=minimum_proof,
            external_modules=external_modules,
            **kwargs,
        )


__all__ = [
    "AFFINE_STATUS",
    "RegionLineageEdge",
    "_ScheduleRegionMixin",
    "_compute_term_arena_plan",
    "_term_region_handles",
]
