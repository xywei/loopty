# SPDX-License-Identifier: MIT
"""Unified multi-stage capabilities on :class:`~loopty.schedule.Schedule`.

Composes every multi-stage capability directly onto :class:`Schedule` so users
author multi-stage flows as a single ``@kernel`` calling sub-``@kernel``s and
apply checked transforms through ``Schedule`` without any separate ``Pipeline``
or ``@program`` API:

- ``prune_dead_slices(...)`` — ISL backward demand slicing across stages
- ``fit_budget(...)`` — hardware latency/memory budget advisor
- ``wasm_arena_layout(...)`` & ``compile_wasm(...)`` — freestanding Wasm
- ``compile_opencl(...)`` — single-arena PyOpenCL execution
- ``emit_cuda_driver(...)`` & ``compile_cuda(...)`` — self-contained CUDA arena
- ``overlap_mpi_halo(...)`` — overlapped MPI halo runtime
- ``audit_conditioning(...)``, ``equilibrate_edges(...)``,
  ``conditioning_report()`` — inter-stage scale-cliff diagnostics & equilibration
- ``propagate_layouts(...)`` — checked copy-stage elimination

Design invariants:
- Zero eager ``loopy``, ``islpy``, ``pyopencl``, or ``loopty.backends.lower``
  imports at module load.
- Zero static upward subpackage imports (resolves internal implementation
  modules dynamically via ``importlib.import_module`` only when invoked).
"""

from __future__ import annotations

import importlib
from collections.abc import Mapping, Sequence
from typing import Any


def _build_internal_pipeline_from_schedule(
    sched: Any,
    *,
    size_hints: Mapping[str, int] | None = None,
    alignment: int = 64,
) -> Any:
    """Convert any ``Schedule`` into the internal multi-stage plan representation."""
    existing = getattr(sched, "_pipeline", None)
    if existing is not None:
        if size_hints:
            arena_mod = importlib.import_module("loopty.pipeline.arena")
            merged = {**dict(existing.size_hints), **dict(size_hints)}
            return arena_mod.Pipeline(
                existing.name,
                list(existing.stages),
                inputs=dict(existing._input_specs),
                outputs=dict(existing._output_specs),
                buffers=dict(existing._scratch_specs),
                alignment=existing.alignment,
                size_hints=merged,
            )
        return existing

    arena_mod = importlib.import_module("loopty.pipeline.arena")
    merged_hints = {
        **dict(getattr(sched, "_sizes", {}) or {}),
        **dict(size_hints or {}),
    }
    source = getattr(sched, "_source", None)

    # 1. Composition @kernel (unannotated call graph via ir.compose)
    if source is not None and getattr(source, "_is_composition", False):
        return arena_mod.pipeline_from_program(
            source,
            alignment=alignment,
            size_hints=merged_hints or None,
        )

    # 2. Multi-stage annotated @kernel calling sub-@kernels with body locals
    term = getattr(sched, "_term", None)
    if term is not None and getattr(term, "calls", ()) and source is not None:
        callees = getattr(source, "callees", None)
        if callable(callees):
            callee_list = list(callees())
            callee_by_name = {
                getattr(c, "_base_name", getattr(c, "__name__", "")): c
                for c in callee_list
            }
            for c in callee_list:
                callee_by_name.setdefault(getattr(c, "__name__", ""), c)

            # Match each Callsite in term.calls to a callee Stage if all
            # statements belong cleanly to sub-kernel calls.
            calls = tuple(term.calls)
            stages: list[Any] = []
            written_params: set[str] = set()
            param_names = {pname for pname, _ in term.params}
            all_matched = True
            for idx, call in enumerate(calls):
                cname = getattr(call, "kernel", "")
                callee = callee_by_name.get(cname)
                if callee is None:
                    all_matched = False
                    break
                cterm = callee.term
                _r, w = arena_mod._stage_rw_params(cterm)
                arr_map = dict(getattr(call, "arrays", ()))
                stage_args: dict[str, Any] = {}
                for cp_name, cp_typ in cterm.params:
                    if cp_name in arr_map:
                        bound_name = arr_map[cp_name]
                        stage_args[cp_name] = bound_name
                        if cp_name in w and bound_name in param_names:
                            written_params.add(bound_name)
                    elif cp_name in param_names:
                        stage_args[cp_name] = cp_name
                    else:
                        all_matched = False
                        break
                if not all_matched:
                    break
                label = (
                    call.labels[0]
                    if getattr(call, "labels", ())
                    else f"{cname}_{idx}"
                )
                stages.append(arena_mod.Stage(callee, args=stage_args, name=label))

            if all_matched and stages:
                from loopty.ir.term import ArrType

                inputs: dict[str, Any] = {}
                outputs: dict[str, Any] = {}
                for pname, ptype in term.params:
                    if isinstance(ptype, ArrType):
                        spec = arena_mod.BufferSpec(
                            name=pname,
                            shape=tuple(ptype.axes),
                            dtype=arena_mod._resolve_numpy_dtype(ptype.dtype),
                            is_scalar=False,
                        )
                        (outputs if pname in written_params else inputs)[pname] = spec
                    else:
                        inputs[pname] = arena_mod.BufferSpec(
                            name=pname,
                            dtype=arena_mod._resolve_numpy_dtype(ptype),
                            is_scalar=True,
                        )
                buffers = {
                    tname: arena_mod.BufferSpec(
                        name=tname,
                        shape=tuple(ttype.axes),
                        dtype=arena_mod._resolve_numpy_dtype(ttype.dtype),
                    )
                    for tname, ttype in term.temporaries
                }
                return arena_mod.Pipeline(
                    term.name,
                    stages,
                    inputs=inputs,
                    outputs=outputs,
                    buffers=buffers,
                    alignment=alignment,
                    size_hints=merged_hints or None,
                )

    # 3. Single-stage Schedule -> 1-stage internal Pipeline
    if term is None:
        raise TypeError(
            f"cannot build multi-stage plan from {type(sched).__name__} without a Term"
        )
    from loopty.ir.term import ArrType

    _r, w = arena_mod._stage_rw_params(term)
    stage_args = {pname: pname for pname, _ in term.params}
    inputs = {}
    outputs = {}
    for pname, ptype in term.params:
        if isinstance(ptype, ArrType):
            spec = arena_mod.BufferSpec(
                name=pname,
                shape=tuple(ptype.axes),
                dtype=arena_mod._resolve_numpy_dtype(ptype.dtype),
                is_scalar=False,
            )
            (outputs if pname in w else inputs)[pname] = spec
        else:
            inputs[pname] = arena_mod.BufferSpec(
                name=pname,
                dtype=arena_mod._resolve_numpy_dtype(ptype),
                is_scalar=True,
            )
    stage = arena_mod.Stage(sched, args=stage_args, name=term.name)
    return arena_mod.Pipeline(
        term.name,
        [stage],
        inputs=inputs,
        outputs=outputs,
        alignment=alignment,
        size_hints=merged_hints or None,
    )


class _ScheduleMultistageMixin:
    """Multi-stage demand slicing, budget fitting, arena compilation, and MPI halo."""

    def _is_pipeline_backed(self) -> bool:
        return getattr(self, "_pipeline", None) is not None

    def _has_multiple_stages(self) -> bool:
        pipe = getattr(self, "_pipeline", None)
        if pipe is not None:
            return True
        source = getattr(self, "_source", None)
        if source is not None and getattr(source, "_is_composition", False):
            return True
        term = getattr(self, "_term", None)
        return bool(term is not None and len(getattr(term, "calls", ())) >= 2)

    def _to_internal_pipeline(
        self,
        *,
        size_hints: Mapping[str, int] | None = None,
        alignment: int = 64,
    ) -> Any:
        return _build_internal_pipeline_from_schedule(
            self, size_hints=size_hints, alignment=alignment
        )

    def _wrap_internal_pipeline(self, pipe: Any) -> Any:
        return self._derive(pipeline=pipe)

    # -----------------------------------------------------------------------
    # Multi-Stage Inspection Properties
    # -----------------------------------------------------------------------

    @property
    def inputs(self) -> tuple[str, ...]:
        """Input parameter names for this schedule."""
        pipe = getattr(self, "_pipeline", None)
        if pipe is not None:
            return pipe.inputs
        return self._to_internal_pipeline().inputs

    @property
    def outputs(self) -> tuple[str, ...]:
        """Output parameter names for this schedule."""
        pipe = getattr(self, "_pipeline", None)
        if pipe is not None:
            return pipe.outputs
        return self._to_internal_pipeline().outputs

    @property
    def internal_buffers(self) -> tuple[str, ...]:
        """Internal intermediate buffer names for this schedule."""
        pipe = getattr(self, "_pipeline", None)
        if pipe is not None:
            return pipe.internal_buffers
        term = getattr(self, "_term", None)
        if term is not None:
            return tuple(name for name, _ in getattr(term, "temporaries", ()))
        return ()

    @property
    def stage_count(self) -> int:
        """Number of logical stages in this schedule."""
        pipe = getattr(self, "_pipeline", None)
        if pipe is not None:
            return pipe.stage_count
        term = getattr(self, "_term", None)
        if term is not None and getattr(term, "calls", ()):
            return len(term.calls)
        return 1

    # -----------------------------------------------------------------------
    # ISL Backward Demand Slicing & Budget Fitting
    # -----------------------------------------------------------------------

    def prune_dead_slices(
        self,
        output_demand: Mapping[str, Mapping[str | int, tuple[int, int] | int]],
        *,
        size_hints: Mapping[str, int] | None = None,
    ) -> tuple[Any, Any]:
        """ISL backward demand slicing across stages.

        Propagates exact read/write relations backward from ``output_demand``
        and returns ``(pruned_schedule, SliceReport)``.
        """
        pipe = self._to_internal_pipeline(size_hints=size_hints)
        pruned_pipe, report = pipe.prune_dead_slices(
            output_demand, size_hints=size_hints
        )
        return self._wrap_internal_pipeline(pruned_pipe), report

    def fit_budget(
        self,
        *,
        max_ms: float,
        max_mem_mb: float,
        device: str = "wasm_relaxed_simd",
        shape_hints: Mapping[str, int] | None = None,
        precision_candidates: Sequence[str] = ("Q8_0", "Q4_0"),
        output_demand: Mapping[str, Any] | None = None,
    ) -> Any:
        """Search Pareto-optimal slicing, mixed precision, and tiling for a budget."""
        budget_mod = importlib.import_module("loopty.perf.budget")
        pipe = self._to_internal_pipeline(size_hints=shape_hints)
        return budget_mod.fit_budget(
            pipe,
            max_ms=max_ms,
            max_mem_mb=max_mem_mb,
            device=device,
            shape_hints=shape_hints,
            precision_candidates=precision_candidates,
            output_demand=output_demand,
        )

    # -----------------------------------------------------------------------
    # Conditioning Audit, Edge Equilibration & Layout Propagation
    # -----------------------------------------------------------------------

    def audit_conditioning(
        self,
        *,
        threshold: float = 1e8,
        magnitudes: Mapping[str, tuple[float, float]] | None = None,
        sizes: Mapping[str, int] | None = None,
    ) -> Any:
        """Audit inter-stage scale cliffs across multi-stage boundaries."""
        pipe = self._to_internal_pipeline(size_hints=sizes)
        return pipe.audit_conditioning(
            threshold=threshold, magnitudes=magnitudes, sizes=sizes
        )

    def equilibrate_edges(
        self,
        *,
        threshold: float = 1e8,
        buffers: Sequence[str] | None = None,
        magnitudes: Mapping[str, tuple[float, float]] | None = None,
        sizes: Mapping[str, int] | None = None,
        radix2: bool = True,
    ) -> Any:
        """Rescale inter-stage scale cliffs by powers of two with checked parity."""
        pipe = self._to_internal_pipeline(size_hints=sizes)
        eq_pipe = pipe.equilibrate_edges(
            threshold=threshold,
            buffers=buffers,
            magnitudes=magnitudes,
            sizes=sizes,
            radix2=radix2,
        )
        return self._wrap_internal_pipeline(eq_pipe)

    def conditioning_report(self) -> Any:
        """Return the conditioning report for this multi-stage schedule."""
        pipe = self._to_internal_pipeline()
        return pipe.conditioning_report()

    def propagate_layouts(self, *, stages: Sequence[str] | None = None) -> Any:
        """Eliminate redundant layout-copy stages with ISL verification."""
        pipe = self._to_internal_pipeline()
        prop_pipe = pipe.propagate_layouts(stages=stages)
        return self._wrap_internal_pipeline(prop_pipe)

    # -----------------------------------------------------------------------
    # Multi-Target Arena Compilation (Wasm, OpenCL, CUDA, MPI Halo)
    # -----------------------------------------------------------------------

    def wasm_arena_layout(
        self,
        *,
        shape_hints: Mapping[str, int] | None = None,
        alignment: int = 16,
        weights: Sequence[str] | None = None,
    ) -> Any:
        """Plan a static 16-byte-aligned Wasm linear-memory workspace layout."""
        pipe = self._to_internal_pipeline(size_hints=shape_hints, alignment=alignment)
        return pipe.wasm_arena_layout(
            shape_hints=shape_hints, alignment=alignment, weights=weights
        )

    def compile_wasm(
        self,
        *,
        entry_name: str | None = None,
        shape_hints: Mapping[str, int] | None = None,
        alignment: int = 16,
        weights: Sequence[str] | None = None,
        weight_table_arg: bool = True,
        deduplicate_layers: bool = True,
        dim_hooks: Sequence[Any] = (),
        simd128: bool = True,
        relaxed_simd: bool = True,
        relaxed_dot_mode: str = "auto",
        opt_level: int = 3,
        fast_math: bool | None = None,
        stack_size: int = 65536,
        check_contract: bool = True,
    ) -> Any:
        """Compile this schedule into a freestanding WebAssembly module.

        ``check_contract=False`` leaves out the checks of each call that
        ``assumptions_of(schedule)`` lists, for a caller who proved them.
        """
        if (
            self._is_pipeline_backed()
            or self._has_multiple_stages()
            or shape_hints is not None
            or weights is not None
            or dim_hooks
            or entry_name is not None
        ):
            pipe = self._to_internal_pipeline(
                size_hints=shape_hints, alignment=alignment
            )
            return pipe.compile_wasm(
                entry_name=entry_name or pipe.name,
                shape_hints=shape_hints,
                alignment=alignment,
                weights=weights,
                weight_table_arg=weight_table_arg,
                deduplicate_layers=deduplicate_layers,
                dim_hooks=dim_hooks,
                simd128=simd128,
                relaxed_simd=relaxed_simd,
                relaxed_dot_mode=relaxed_dot_mode,
                opt_level=opt_level,
                fast_math=fast_math,
                stack_size=stack_size,
                check_contract=check_contract,
            )
        wasm_mod = importlib.import_module("loopty.backends.wasm")
        return wasm_mod.compile_wasm(
            self,
            simd128=simd128,
            relaxed_simd=relaxed_simd,
            opt_level=opt_level,
            fast_math=fast_math,
            check_contract=check_contract,
        )

    def compile_opencl(
        self,
        queue: Any,
        *,
        shape_hints: Mapping[str, int] | None = None,
        sizes: Mapping[str, int] | None = None,
        alignment: int | None = None,
        checking_once: bool | Sequence[str] = True,
        deduplicate_stages: bool = True,
    ) -> Any:
        """Compile this schedule to PyOpenCL with a single device arena."""
        pipe = self._to_internal_pipeline(
            size_hints=shape_hints or sizes,
            alignment=64 if alignment is None else alignment,
        )
        return pipe.compile_opencl(
            queue,
            shape_hints=shape_hints,
            sizes=sizes,
            alignment=alignment,
            checking_once=checking_once,
            deduplicate_stages=deduplicate_stages,
        )

    def emit_cuda_driver(
        self,
        *,
        entry_name: str | None = None,
        arch: str | None = None,
        sizes: Mapping[str, int] | None = None,
        shape_hints: Mapping[str, int] | None = None,
        alignment: int = 256,
    ) -> Any:
        """Emit a self-contained CUDA ``.cu`` driver with a liveness-colored arena."""
        pipe = self._to_internal_pipeline(
            size_hints=shape_hints or sizes, alignment=alignment
        )
        return pipe.emit_cuda_driver(
            entry_name=entry_name,
            arch=arch,
            sizes=sizes,
            shape_hints=shape_hints,
            alignment=alignment,
        )

    def compile_cuda(
        self,
        *,
        entry_name: str | None = None,
        arch: str | None = None,
        sizes: Mapping[str, int] | None = None,
        shape_hints: Mapping[str, int] | None = None,
        alignment: int = 256,
    ) -> Any:
        """Compile/emit this schedule for CUDA with a liveness-colored device arena."""
        pipe = self._to_internal_pipeline(
            size_hints=shape_hints or sizes, alignment=alignment
        )
        return pipe.compile_cuda(
            entry_name=entry_name,
            arch=arch,
            sizes=sizes,
            shape_hints=shape_hints,
            alignment=alignment,
        )

    def overlap_mpi_halo(
        self,
        axis: int = 0,
        *,
        halo: int | tuple[int, int] = (0, 0),
        periodic: bool = False,
        distributed_inputs: Sequence[str] | None = None,
        halo_inputs: Sequence[str] | None = None,
        distributed_outputs: Sequence[str] | None = None,
        reduce_op: str | None = None,
        compile_kwargs: Mapping[str, Any] | None = None,
        use_isl: bool = True,
    ) -> Any:
        """Wrap this compiled C schedule in a 3-stage overlapped MPI halo runtime."""
        if self._is_pipeline_backed() or self._has_multiple_stages():
            pipe = self._to_internal_pipeline()
            return pipe.overlap_mpi_halo(
                axis=axis,
                halo=halo,
                periodic=periodic,
                distributed_inputs=distributed_inputs,
                halo_inputs=halo_inputs,
                distributed_outputs=distributed_outputs,
                reduce_op=reduce_op,
                compile_kwargs=compile_kwargs,
                use_isl=use_isl,
            )
        mpi_mod = importlib.import_module("loopty.pipeline.mpi")
        compiled = self.compile_c(**dict(compile_kwargs or {}))
        return mpi_mod.DistributedMPISchedule(
            compiled,
            axis=axis,
            halo=halo,
            periodic=periodic,
            distributed_inputs=distributed_inputs,
            halo_inputs=halo_inputs,
            distributed_outputs=distributed_outputs,
            reduce_op=reduce_op,
            backend="native_c",
            use_isl=use_isl,
        )


__all__ = [
    "_ScheduleMultistageMixin",
    "_build_internal_pipeline_from_schedule",
]
