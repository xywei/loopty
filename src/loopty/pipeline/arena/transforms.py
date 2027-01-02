"""Pipeline transformations, fusion, precision/conditioning, and target hooks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from loopty.pipeline.expr import align_up

from .analysis import _PipelineAnalysisMixin
from .types import (
    IndexView,
    LoopStage,
    ReshapeView,
    SliceRef,
    Stage,
    SubView,
)
from .views import (
    _binding_target,
    _stage_term,
)

if TYPE_CHECKING:
    from loopty.pipeline.conditioning import PipelineConditioning
    from loopty.pipeline.slicing import SliceReport


class Pipeline(_PipelineAnalysisMixin):
    """Whole-pipeline single-entrypoint specification with liveness-colored arena."""

    def prune_dead_slices(
        self,
        output_demand: Mapping[str, Mapping[str | int, tuple[int, int] | int]],
        *,
        size_hints: Mapping[str, int] | None = None,
    ) -> tuple[Pipeline, SliceReport]:
        """ISL backward demand slicing across pipeline stages and ``LoopStage``s."""
        from loopty.pipeline.slicing import _prune_dead_slices

        return _prune_dead_slices(self, output_demand, size_hints=size_hints)

    def fuse_stages(
        self,
        stage_a: str | int | Sequence[str | int],
        stage_b: str | int | None = None,
        *,
        contract_intermediates: bool = True,
        keep_intermediates: bool = False,
        name: str | None = None,
    ) -> Pipeline:
        """Fuse two (or a chain of) adjacent stages connected by an internal buffer."""
        from loopty.schedule import Schedule
        from loopty.schedule.fusion import FusionError, fuse_kernels

        if stage_b is None:
            if isinstance(stage_a, str | bytes) or not isinstance(stage_a, Sequence):
                raise TypeError(
                    "fuse_stages requires either (stage_a, stage_b) or a "
                    "sequence of >= 2 adjacent stage names/indices"
                )
            seq = list(stage_a)
            if len(seq) < 2:
                raise ValueError(
                    "fuse_stages sequence requires at least 2 adjacent stages"
                )
            cur = self
            cur_first: str | int = seq[0]
            for idx_step, nxt in enumerate(seq[1:]):
                step_name = name if idx_step == len(seq) - 2 else None
                cur = cur.fuse_stages(
                    cur_first, nxt,
                    contract_intermediates=contract_intermediates,
                    keep_intermediates=keep_intermediates,
                    name=step_name,
                )
                cur_first = (
                    step_name
                    if step_name is not None
                    else cur._last_fused_stage_name  # type: ignore[attr-defined]
                )
            return cur

        def _stage_label(st: Stage) -> str:
            return st.name or _stage_term(st).name

        flat_by_id = {id(f.stage): f for f in self._flat_stages}

        def _matches(st: Stage, sel: str | int, local_idx: int) -> bool:
            if isinstance(sel, int) and not isinstance(sel, bool):
                flat = flat_by_id.get(id(st))
                return (flat is not None and flat.index == sel) or local_idx == sel
            return _stage_label(st) == sel or _stage_term(st).name == sel

        found_pair: tuple[Stage, Stage] | None = None

        def _find_in(nodes: Sequence[Stage | LoopStage]) -> None:
            nonlocal found_pair
            for i, node in enumerate(nodes):
                if found_pair is not None:
                    return
                if isinstance(node, LoopStage):
                    _find_in(node.stages)
                elif (
                    i + 1 < len(nodes)
                    and isinstance(nodes[i + 1], Stage)
                    and _matches(node, stage_a, i)
                    and _matches(nodes[i + 1], stage_b, i + 1)
                ):
                    found_pair = (node, nodes[i + 1])  # type: ignore[assignment]
                    return

        _find_in(self.stages)
        if found_pair is None:
            raise ValueError(
                f"could not find adjacent Stage pair ({stage_a!r}, {stage_b!r}) "
                f"in pipeline {self.name!r}"
            )
        sa, sb = found_pair
        fa, fb = flat_by_id[id(sa)], flat_by_id[id(sb)]
        la, lb = _stage_label(sa), _stage_label(sb)

        excl = (
            set(self._input_specs)
            if keep_intermediates
            else (set(self._input_specs) | set(self._output_specs))
        )
        candidates = sorted((fa.written_buffers & fb.read_buffers) - excl)
        if not candidates:
            raise FusionError(
                f"stages {la!r} and {lb!r} share no pipeline-internal intermediate "
                "buffer to fuse",
                producer=la, consumer=lb,
            )
        if len(candidates) > 1:
            raise FusionError(
                f"stages {la!r} and {lb!r} share multiple internal buffers "
                f"{candidates}; fuse one at a time",
                producer=la, consumer=lb,
            )
        mid = candidates[0]

        other_users = [
            _stage_label(f.stage)
            for f in self._flat_stages
            if f.index not in (fa.index, fb.index)
            and (mid in f.read_buffers or mid in f.written_buffers)
        ]
        keep_mid = bool(
            keep_intermediates and (other_users or mid in self._output_specs)
        )
        if other_users and not keep_intermediates:
            raise FusionError(
                f"cannot fuse stages over internal buffer {mid!r}: also used by "
                f"stage(s) {other_users}",
                producer=la, consumer=lb, buffer=mid,
            )

        p_mid = [
            pn for pn, _ in fa.term.params
            if _binding_target(fa.resolved_args[pn])[0] == mid
        ]
        c_mid = [
            pn for pn, _ in fb.term.params
            if _binding_target(fb.resolved_args[pn])[0] == mid
        ]
        if len(p_mid) != 1 or len(c_mid) != 1:
            raise FusionError(
                f"expected unique producer/consumer parameter binding for {mid!r}",
                producer=la, consumer=lb, buffer=mid,
            )
        p_buf_param, c_buf_param = p_mid[0], c_mid[0]
        for lbl, bval in (
            (la, fa.resolved_args[p_buf_param]),
            (lb, fb.resolved_args[c_buf_param]),
        ):
            if isinstance(bval, SliceRef | IndexView | SubView | ReshapeView):
                raise FusionError(
                    f"cannot fuse over viewed intermediate buffer {mid!r} in "
                    f"stage {lbl!r} ({bval!r})",
                    producer=la, consumer=lb, buffer=mid,
                )

        p_pmap: dict[str, str] = {}
        c_pmap: dict[str, str] = {}
        fused_args: dict[str, Any] = {}
        binding_to_param: dict[str, str] = {}
        used_pnames: set[str] = {mid}

        def _alloc_param(orig_name: str, binding: Any, suffix: str) -> str:
            is_id = isinstance(binding, str) and binding.strip().isidentifier()
            if is_id:
                bkey = binding.strip()
                if bkey in binding_to_param:
                    return binding_to_param[bkey]
                cand = bkey if bkey not in used_pnames else f"{orig_name}_{suffix}"
            else:
                cand = (
                    orig_name
                    if orig_name not in used_pnames
                    else f"{orig_name}_{suffix}"
                )
            base, k_i = cand, 0
            while cand in used_pnames:
                k_i += 1
                cand = f"{base}_{k_i}"
            used_pnames.add(cand)
            if is_id:
                binding_to_param[binding.strip()] = cand
            fused_args[cand] = binding
            return cand

        for pn, _ in fa.term.params:
            if pn != p_buf_param:
                p_pmap[pn] = _alloc_param(pn, fa.resolved_args[pn], "p")
        for pn, _ in fb.term.params:
            if pn != c_buf_param:
                c_pmap[pn] = _alloc_param(pn, fb.resolved_args[pn], "c")

        fused_stage_name = name or f"{la}_{lb}_fused"
        if keep_mid:
            fused_args[mid] = mid
        fused_res = fuse_kernels(
            sa.schedule, sb.schedule, buffer=mid, name=fused_stage_name,
            producer_buffer=p_buf_param, consumer_buffer=c_buf_param,
            producer_param_map=p_pmap, consumer_param_map=c_pmap,
            contract_intermediate=contract_intermediates and not keep_mid,
            keep_intermediate=keep_mid,
        )
        fused_sched: Any = fused_res.kernel
        if isinstance(sa.schedule, Schedule):
            fused_sched = Schedule(fused_res.kernel, target=sa.schedule.target)
        elif isinstance(sb.schedule, Schedule):
            fused_sched = Schedule(fused_res.kernel, target=sb.schedule.target)
        fused_stage = Stage(fused_sched, args=fused_args, name=fused_stage_name)

        def _replace_in(nodes: Sequence[Stage | LoopStage]) -> list[Stage | LoopStage]:
            out: list[Stage | LoopStage] = []
            i = 0
            while i < len(nodes):
                node = nodes[i]
                if isinstance(node, LoopStage):
                    out.append(
                        LoopStage(
                            node.var, node.count, _replace_in(node.stages),
                            name=node.name,
                        )
                    )
                    i += 1
                elif node is sa and i + 1 < len(nodes) and nodes[i + 1] is sb:
                    out.append(fused_stage)
                    i += 2
                else:
                    out.append(node)
                    i += 1
            return out

        rem_bufs = (
            dict(self._scratch_specs)
            if keep_mid
            else {k: v for k, v in self._scratch_specs.items() if k != mid}
        )
        new_pipe = Pipeline(
            self.name, _replace_in(self.stages),
            inputs=dict(self._input_specs), outputs=dict(self._output_specs),
            buffers=rem_bufs, alignment=self.alignment,
            size_hints=dict(self.size_hints),
        )
        new_pipe._last_fused_stage_name = fused_stage_name  # type: ignore[attr-defined]
        return new_pipe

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
        from loopty.perf.budget import fit_budget

        return fit_budget(
            self, max_ms=max_ms, max_mem_mb=max_mem_mb, device=device,
            shape_hints=shape_hints, precision_candidates=precision_candidates,
            output_demand=output_demand,
        )

    def precision(
        self,
        spec: Any = "fp32",
        *,
        accum: Any = None,
        bounds: Any = None,
        tol: float | None = None,
        reduction_len: int | None = None,
        cond_est: float = 1.0,
        sizes: Mapping[str, int] | None = None,
        per_block_scale: bool = False,
        strict: bool = True,
        error_model: str = "worst_case",
        allow_non_ieee: bool = False,
    ) -> Pipeline:
        """Transform every stage of this pipeline with checked precision refinement.

        Accepts uniform precision (``"fp64"``, ``"fp32"``, ``"fp16"``, ``"bf16"``),
        tolerance-driven auto-selection (``"auto"`` with ``tol=...``), or a
        per-stage mapping (e.g. ``{"mha": "fp32", "*": "fp16"}``). Propagates
        value-range intervals across stages and refuses unsafe lowerings with
        :class:`~loopty.verify.precision.PrecisionBudgetError` when ``strict=True``.
        """
        from loopty.verify.precision import transform_pipeline_precision

        return transform_pipeline_precision(
            self,
            spec,
            accum=accum,
            bounds=bounds,
            tol=tol,
            reduction_len=reduction_len,
            cond_est=cond_est,
            sizes=sizes,
            per_block_scale=per_block_scale,
            strict=strict,
            error_model=error_model,  # type: ignore[arg-type]
            allow_non_ieee=allow_non_ieee,
        )

    def precision_report(self) -> Any:
        """Return the :class:`~loopty.verify.precision.PrecisionReport` for this
        pipeline."""
        from loopty.verify.precision import pipeline_precision_report

        return pipeline_precision_report(self)

    def audit_conditioning(
        self,
        *,
        threshold: float = 1e8,
        magnitudes: Mapping[str, tuple[float, float]] | None = None,
        sizes: Mapping[str, int] | None = None,
    ) -> PipelineConditioning:
        """Look for tables of two stages whose scales fight each other.

        An edge is a cliff where the producer's table and the consumer's are more
        than ``threshold`` times apart. ``print`` of the result names both and the
        index. The tables of each stage are checked too, as
        :func:`~loopty.verify.check_conditioning` does.

        ``magnitudes={"x": (1e-6, 1.0)}`` says how small and how large the nonzero
        entries of an input are. Then the result also lists every product and sum
        that may overflow or be subnormal.
        """
        from loopty.pipeline.conditioning import audit

        return audit(self, threshold=threshold, magnitudes=magnitudes, sizes=sizes)

    def equilibrate_edges(
        self,
        *,
        threshold: float = 1e8,
        buffers: Sequence[str] | None = None,
        magnitudes: Mapping[str, tuple[float, float]] | None = None,
        sizes: Mapping[str, int] | None = None,
        radix2: bool = True,
    ) -> Pipeline:
        """Remove the scale cliffs that :meth:`audit_conditioning` finds.

        For each index the producer's table is multiplied by a power of two and
        the consumer's is divided by it, so the buffer between them holds numbers
        of an ordinary size. No operation is added. A power of two changes no
        digit, so the results are the same bits, as long as no product or sum
        overflows or is subnormal, before or after. Pass ``magnitudes`` to have
        that checked. Without them it is an assumption, which the report names.

        A cliff that cannot be moved is refused with the reason: a stage that is
        not linear in the buffer, a value that no table multiplies, a buffer that
        the caller sees. ``buffers=[...]`` picks the ones to scale.
        """
        from loopty.pipeline.conditioning import equilibrate

        return equilibrate(
            self, threshold=threshold, buffers=buffers, magnitudes=magnitudes,
            sizes=sizes, radix2=radix2,
        )

    def conditioning_report(self) -> PipelineConditioning:
        """What :meth:`equilibrate_edges` did, or an audit where it was not used."""
        return self._conditioning or self.audit_conditioning()

    def propagate_layouts(self, *, stages: Sequence[str] | None = None) -> Pipeline:
        """Leave out the stages that only copy a buffer into another layout.

        The stage that makes the buffer then writes the new layout at once. isl
        checks that the copy is one cell for one cell, and that each access of the
        new kernel is at the cell that the copy would have brought it to. A copy
        may fill a partial tile with zeros: the new buffer then starts as zeros.

        A copy that somebody needs is refused, with the stage that still reads the
        old layout. ``stages=[...]`` picks the copies to leave out. Without it these
        are all copies of what another stage made.
        """
        from loopty.pipeline.layouts import propagate

        return propagate(self, stages=stages)

    def _symbolic_arena_bytes(
        self, sizes: Mapping[str, int], alignment: int | None = None
    ) -> int:
        align = self.alignment if alignment is None else int(alignment)
        _colors, groups = self._symbolic_color_groups()
        total = 0
        for slot_names in groups.values():
            slot_max = 0
            for sname in slot_names:
                nbytes, _ = self._scratch_nbytes(self._scratch_specs[sname], sizes)
                slot_max = max(slot_max, align_up(max(nbytes, 1), align))
            total += slot_max
        return total

    def wasm_arena_layout(
        self,
        *,
        shape_hints: Mapping[str, int] | None = None,
        alignment: int = 16,
        weights: Sequence[str] | None = None,
    ) -> Any:
        """Plan a static 16-byte-aligned Wasm linear-memory workspace layout."""
        from loopty.pipeline.wasm_driver import plan_wasm_arena

        return plan_wasm_arena(
            self,
            shape_hints=shape_hints,
            alignment=alignment,
            weights=weights,
        )

    def _call_assumptions(self, entry: str) -> Any:
        """What :func:`loopty.assumptions_of` says of this pipeline."""
        from loopty.pipeline.call_checks import pipeline_assumptions

        return pipeline_assumptions(self, entry)

    def _what_calls_cover(self) -> tuple[bool, bool]:
        """Whether a check of a call sees all values and all overlaps of the stages."""
        from loopty.pipeline.call_checks import passed_twice, reads_every_value

        return reads_every_value(self), not any(passed_twice(self))

    def compile_wasm(
        self,
        *,
        entry_name: str = "run_pipeline",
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
        """Compile this pipeline into a freestanding WebAssembly module.

        ``check_contract=False`` is for a caller who proved what the stages need, as
        in :meth:`compile_c`.
        """
        from loopty.pipeline.wasm_driver import compile_pipeline_wasm

        return compile_pipeline_wasm(
            self,
            entry_name=entry_name,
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

    def compile_c(
        self,
        *,
        shape_hints: Mapping[str, int] | None = None,
        sizes: Mapping[str, int] | None = None,
        alignment: int | None = None,
        opt_level: int = 3,
        fast_math: bool = False,
        math_policy: Any = None,
        native: bool | None = None,
        check_contract: bool = True,
    ) -> Any:
        """Compile this pipeline to native host C with a persistent static arena.

        Each call is checked against what the stages need: their ``assume`` and
        ``require`` conditions, the values of index arrays, and outputs that share no
        storage with another array. ``check_contract=False`` turns this off, for a
        caller who proved it. ``assumptions_of(pipeline)`` lists what that is.
        """
        from loopty.pipeline.native_drivers import compile_pipeline_c

        return compile_pipeline_c(
            self,
            shape_hints=shape_hints,
            sizes=sizes,
            alignment=alignment,
            opt_level=opt_level,
            fast_math=fast_math,
            math_policy=math_policy,
            native=native,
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
        """Compile this pipeline to PyOpenCL with a single device arena."""
        from loopty.pipeline.native_drivers import compile_pipeline_opencl

        return compile_pipeline_opencl(
            self,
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
        from loopty.pipeline.native_drivers import emit_cuda_driver

        return emit_cuda_driver(
            self,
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
        """Compile/emit this pipeline for CUDA with a liveness-colored device arena."""
        from loopty.pipeline.native_drivers import compile_pipeline_cuda

        return compile_pipeline_cuda(
            self,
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
        """Wrap this compiled C pipeline in a 3-stage overlapped MPI halo runtime."""
        from loopty.pipeline.mpi import DistributedMPISchedule

        compiled_pipe = self.compile_c(**dict(compile_kwargs or {}))
        return DistributedMPISchedule(
            compiled_pipe,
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


# Preserve legacy module identity for callers checking ``type(obj).__module__``.
Pipeline.__module__ = "loopty.pipeline.arena"
