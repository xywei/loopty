"""Native host C, PyOpenCL, and CUDA arena-backed pipeline drivers.

Brings :class:`~loopty.pipeline.Pipeline`'s static liveness-colored scratch
arena, cross-stage fusion, dead-slice pruning, structured views
(:class:`~loopty.pipeline.IndexView`, :class:`~loopty.pipeline.ReshapeView`,
:class:`~loopty.pipeline.SubView`), and :class:`~loopty.pipeline.LoopStage` to:

- Host C (:func:`compile_pipeline_c`, :class:`CompiledCPipeline`): single
  compiled C entrypoint with a pre-allocated aligned static scratch arena
  reused across calls (zero per-call arena allocations).
- PyOpenCL (:func:`compile_pipeline_opencl`, :class:`CompiledOpenCLPipeline`):
  single pre-allocated liveness-colored OpenCL device arena with zero-copy
  ``pyopencl.array.Array`` sub-views, stage kernel deduplication, automatic
  ``checking_once`` on static index arrays, and single-call execution.
- CUDA (:func:`emit_cuda_driver`, :func:`compile_pipeline_cuda`,
  :class:`CudaPipelineDriver`): self-contained ``.cu`` source emitter with
  deduplicated ``__global__`` kernels, liveness-colored device arena slicing,
  and ``cudaStream_t`` host driver entrypoint.

Imports only the Python standard library at module load time.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loopty.pipeline.expr import eval_dim_expr

if TYPE_CHECKING:
    from loopty.pipeline.arena import ArenaPlan, CompiledPipeline, Pipeline

__all__ = [
    "CompiledCPipeline",
    "CompiledOpenCLPipeline",
    "CudaPipelineDriver",
    "compile_pipeline_c",
    "compile_pipeline_cuda",
    "compile_pipeline_opencl",
    "emit_cuda_driver",
]

_NON_IDENT_RE = re.compile(r"[^A-Za-z0-9_]")
_CUDA_GLOBAL_DEF_RE = re.compile(
    r'(?m)^(extern\s+"C"\s+__global__\s+void\s+(?:__launch_bounds__\([^)]*\)\s+)?)([A-Za-z_][A-Za-z0-9_]*)(\s*\()'
)


def _alloc_aligned_host_arena(nbytes: int, alignment: int) -> tuple[Any, Any]:
    """Allocate a ``uint8`` NumPy view with an ``alignment``-byte aligned pointer."""
    import numpy as np

    size = max(int(nbytes), int(alignment))
    raw = np.zeros(size + int(alignment), dtype=np.uint8)
    addr = int(raw.ctypes.data)
    rem = addr % int(alignment)
    pad = 0 if rem == 0 else int(alignment) - rem
    view = raw[pad : pad + size]
    assert int(view.ctypes.data) % int(alignment) == 0
    return raw, view


def _eval_shape(
    shape_exprs: Sequence[Any], sizes: Mapping[str, int]
) -> tuple[int, ...]:
    return tuple(int(eval_dim_expr(ax, sizes)) for ax in shape_exprs)


def _eval_int_expr(expr: int | str, env: Mapping[str, int]) -> int:
    if isinstance(expr, int):
        return int(expr)
    return int(eval_dim_expr(expr, env))


# ---------------------------------------------------------------------------
# 1. Host C zero-alloc static-arena pipeline driver
# ---------------------------------------------------------------------------


@dataclass
class CompiledCPipeline:
    """Native host C pipeline with persistent aligned liveness-colored arena."""

    pipeline: Pipeline
    compiled: CompiledPipeline
    alignment: int
    size_hints: dict[str, int] = field(default_factory=dict)
    _arena_raw: Any = field(default=None, repr=False)
    _arena_view: Any = field(default=None, repr=False)
    _arena_capacity: int = field(default=0, repr=False)
    _arena_plan: ArenaPlan | None = field(default=None, repr=False)
    _arena_alloc_count: int = field(default=0, repr=False)
    _invocation_count: int = field(default=0, repr=False)

    @property
    def entrypoint_name(self) -> str:
        return self.compiled.entrypoint_name

    @property
    def c_source(self) -> str:
        return self.compiled.c_source

    @property
    def compile_flags(self) -> tuple[str, ...]:
        return self.compiled.compile_flags

    @property
    def stage_count(self) -> int:
        return self.pipeline.stage_count

    @property
    def arena_plan(self) -> ArenaPlan | None:
        return self._arena_plan

    @property
    def arena_bytes(self) -> int:
        return int(self._arena_plan.arena_bytes) if self._arena_plan is not None else 0

    @property
    def naive_scratch_bytes(self) -> int:
        return (
            int(self._arena_plan.naive_scratch_bytes)
            if self._arena_plan is not None
            else 0
        )

    @property
    def savings_bytes(self) -> int:
        return self.naive_scratch_bytes - self.arena_bytes

    @property
    def savings_ratio(self) -> float:
        return (
            0.0
            if self.naive_scratch_bytes <= 0
            else self.savings_bytes / self.naive_scratch_bytes
        )

    @property
    def arena_alloc_count(self) -> int:
        return self._arena_alloc_count

    @property
    def invocation_count(self) -> int:
        return self._invocation_count

    def _ensure_arena(self, sizes: Mapping[str, int]) -> tuple[Any, ArenaPlan]:
        plan = (
            self.compiled.static_arena_plan
            if self.compiled.static_arena_plan is not None
            else self.pipeline.plan_arena(sizes=sizes, alignment=self.alignment)
        )
        required = plan.arena_bytes
        if self.compiled.static_arena_plan is None and self.pipeline._scratch_specs:
            required = max(
                required,
                self.pipeline._symbolic_arena_bytes(sizes, alignment=self.alignment),
            )
        if self._arena_view is None or required > self._arena_capacity:
            raw, view = _alloc_aligned_host_arena(required, self.alignment)
            self._arena_raw = raw
            self._arena_view = view
            self._arena_capacity = int(view.nbytes)
            self._arena_alloc_count += 1
        self._arena_plan = plan
        return self._arena_view, plan

    def run(self, *, arena: Any = None, **kwargs: Any) -> dict[str, Any]:
        """Execute the pipeline in one C call using the persistent static arena."""
        import numpy as np

        merged_hints = {**self.pipeline.size_hints, **self.size_hints}
        inferred = dict(merged_hints)
        inferred.update(self.compiled._infer_sizes(kwargs))

        # Auto-allocate omitted output arrays when their shapes are resolved.
        call_kwargs = dict(kwargs)
        for out_name in self.pipeline.outputs:
            if out_name not in call_kwargs:
                shape_exprs = self.pipeline._buffer_shapes.get(out_name, ())
                if not shape_exprs:
                    raise ValueError(
                        f"output buffer {out_name!r} omitted and has unknown shape"
                    )
                shape = _eval_shape(shape_exprs, inferred)
                dt = self.pipeline._buffer_dtypes.get(out_name, np.dtype(np.float64))
                call_kwargs[out_name] = np.empty(shape, dtype=dt)

        if arena is None:
            arena_buf, _plan = self._ensure_arena(inferred)
        else:
            arena_buf = arena

        for sname in (*self.pipeline.size_params, *self.pipeline.loop_count_params):
            if sname not in call_kwargs and sname in inferred:
                call_kwargs[sname] = inferred[sname]

        res = self.compiled.run(arena=arena_buf, **call_kwargs)
        self._invocation_count += 1
        return res

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return self.run(**kwargs)


def compile_pipeline_c(
    pipeline: Pipeline,
    *,
    shape_hints: Mapping[str, int] | None = None,
    sizes: Mapping[str, int] | None = None,
    alignment: int | None = None,
    opt_level: int = 3,
    fast_math: bool = False,
    math_policy: Any = None,
    native: bool | None = None,
) -> CompiledCPipeline:
    """Compile ``pipeline`` to native host C with a persistent static scratch arena."""
    from loopty.pipeline.arena import compile_pipeline

    align = pipeline.alignment if alignment is None else int(alignment)
    merged_sizes: dict[str, int] = {
        **pipeline.size_hints,
        **{k: int(v) for k, v in (shape_hints or {}).items()},
        **{k: int(v) for k, v in (sizes or {}).items()},
    }
    compiled = compile_pipeline(
        pipeline,
        target="c",
        sizes=merged_sizes or None,
        alignment=align,
        opt_level=opt_level,
        fast_math=fast_math,
        math_policy=math_policy,
        native=native,
    )
    inst = CompiledCPipeline(
        pipeline=pipeline,
        compiled=compiled,
        alignment=align,
        size_hints=merged_sizes,
        _arena_plan=compiled.static_arena_plan,
    )
    if compiled.static_arena_plan is not None:
        compiled.static_arena_plan.verify_disjoint()
        inst._ensure_arena(merged_sizes)
    return inst


# ---------------------------------------------------------------------------
# 2. PyOpenCL single-arena zero-alloc pipeline driver
# ---------------------------------------------------------------------------


def _is_index_array_param(typ: Any) -> bool:
    """Whether an ArrType parameter is a read-only integer/index array."""
    import numpy as np

    from loopty.ir.term import ArrType

    if not isinstance(typ, ArrType):
        return False
    dt = typ.dtype
    cls_name = type(dt).__name__
    if cls_name in ("FinType", "DistinctType") or getattr(dt, "name", None) in (
        "Int",
        "Nat",
    ):
        return True
    try:
        return np.dtype(dt).kind in ("i", "u")
    except Exception:  # noqa: BLE001
        return False


def _resolve_opencl_queue(queue_or_ctx: Any) -> tuple[Any, Any]:
    """Return ``(queue, context)`` from a ``pyopencl.CommandQueue`` or ``Context``."""
    import pyopencl as cl

    if isinstance(queue_or_ctx, cl.CommandQueue):
        return queue_or_ctx, queue_or_ctx.context
    if isinstance(queue_or_ctx, cl.Context):
        return cl.CommandQueue(queue_or_ctx), queue_or_ctx
    if hasattr(queue_or_ctx, "context") and hasattr(queue_or_ctx, "device"):
        return queue_or_ctx, queue_or_ctx.context
    raise TypeError(
        "compile_opencl expects a pyopencl.CommandQueue or pyopencl.Context, "
        f"got {type(queue_or_ctx).__name__}"
    )


@dataclass
class _OpenCLArenaSlotCache:
    plan: ArenaPlan
    arena_buf: Any
    views: dict[str, Any]
    capacity: int


@dataclass
class CompiledOpenCLPipeline:
    """PyOpenCL pipeline with a single pre-allocated liveness-colored device arena."""

    pipeline: Pipeline
    queue: Any
    context: Any
    alignment: int
    stage_compiled: dict[int, Any]
    unique_stage_count: int
    checking_once_params: tuple[str, ...]
    size_hints: dict[str, int] = field(default_factory=dict)
    _arena_cache: dict[tuple[tuple[str, int], ...], _OpenCLArenaSlotCache] = field(
        default_factory=dict, repr=False
    )
    _active_arena: _OpenCLArenaSlotCache | None = field(default=None, repr=False)
    _arena_alloc_count: int = field(default=0, repr=False)
    _invocation_count: int = field(default=0, repr=False)

    @property
    def entrypoint_name(self) -> str:
        return self.pipeline.name

    @property
    def stage_count(self) -> int:
        return self.pipeline.stage_count

    @property
    def arena_plan(self) -> ArenaPlan | None:
        return self._active_arena.plan if self._active_arena is not None else None

    @property
    def arena_bytes(self) -> int:
        return (
            int(self._active_arena.plan.arena_bytes)
            if self._active_arena is not None
            else 0
        )

    @property
    def naive_scratch_bytes(self) -> int:
        return (
            int(self._active_arena.plan.naive_scratch_bytes)
            if self._active_arena is not None
            else 0
        )

    @property
    def savings_bytes(self) -> int:
        return self.naive_scratch_bytes - self.arena_bytes

    @property
    def savings_ratio(self) -> float:
        return (
            0.0
            if self.naive_scratch_bytes <= 0
            else self.savings_bytes / self.naive_scratch_bytes
        )

    @property
    def arena_alloc_count(self) -> int:
        return self._arena_alloc_count

    @property
    def invocation_count(self) -> int:
        return self._invocation_count

    def _infer_sizes(self, kwargs: Mapping[str, Any]) -> dict[str, int]:
        import pymbolic.primitives as prim

        inferred: dict[str, int] = {**self.pipeline.size_hints, **self.size_hints}
        for sname in (*self.pipeline.size_params, *self.pipeline.loop_count_params):
            if sname in kwargs:
                inferred[sname] = int(kwargs[sname])
        for name, shape_exprs in self.pipeline._buffer_shapes.items():
            if name not in kwargs:
                continue
            arr = kwargs[name]
            shape = getattr(arr, "shape", None)
            if shape is None or len(shape) != len(shape_exprs):
                continue
            for ax_expr, dim_val in zip(shape_exprs, shape, strict=True):
                if isinstance(ax_expr, prim.Variable):
                    inferred.setdefault(ax_expr.name, int(dim_val))
                elif isinstance(ax_expr, str) and ax_expr.isidentifier():
                    inferred.setdefault(ax_expr, int(dim_val))
        return inferred

    def _ensure_device_arena(self, sizes: Mapping[str, int]) -> _OpenCLArenaSlotCache:
        import numpy as np
        import pyopencl as cl
        import pyopencl.array as cla

        key = tuple(sorted((k, int(v)) for k, v in sizes.items()))
        cached = self._arena_cache.get(key)
        if cached is not None:
            self._active_arena = cached
            return cached

        plan = self.pipeline.plan_arena(sizes=sizes, alignment=self.alignment)
        plan.verify_disjoint()
        req_bytes = max(int(plan.arena_bytes), int(self.alignment))

        # Reuse existing device cl.Buffer if it already has enough capacity!
        if self._active_arena is not None and self._active_arena.capacity >= req_bytes:
            arena_buf = self._active_arena.arena_buf
            capacity = self._active_arena.capacity
        else:
            arena_buf = cl.Buffer(self.context, cl.mem_flags.READ_WRITE, size=req_bytes)
            capacity = req_bytes
            self._arena_alloc_count += 1

        views: dict[str, Any] = {}
        for name in self.pipeline.internal_buffers:
            alloc = plan.allocations[name]
            dt = np.dtype(alloc.dtype if alloc.dtype is not None else np.uint8)
            shape = tuple(int(d) for d in alloc.shape)
            if not shape:
                shape = (max(alloc.nbytes // max(dt.itemsize, 1), 1),)
            views[name] = cla.Array(
                self.queue, shape, dt, data=arena_buf, offset=int(alloc.offset)
            )

        entry = _OpenCLArenaSlotCache(
            plan=plan, arena_buf=arena_buf, views=views, capacity=capacity
        )
        self._arena_cache[key] = entry
        self._active_arena = entry
        return entry

    def _resolve_view(
        self,
        binding: Any,
        dev_bufs: Mapping[str, Any],
        loop_env: Mapping[str, int],
        stage_smap: Mapping[str, str],
        ptype: Any,
    ) -> Any:
        import pyopencl.array as cla

        from loopty.pipeline.arena import (
            IndexView,
            ReshapeView,
            SliceRef,
            SubView,
            _binding_target,
            _subst_axis,
        )

        if isinstance(binding, IndexView):
            base = dev_bufs[binding.buffer]
            idx = _eval_int_expr(binding.index, loop_env)
            if base.ndim < 2:
                raise ValueError(
                    f"IndexView on {binding.buffer!r} requires rank >= 2, "
                    f"got {base.shape}"
                )
            stride = 1
            for d in base.shape[1:]:
                stride *= int(d)
            byte_off = int(base.offset) + idx * stride * int(base.dtype.itemsize)
            return cla.Array(
                self.queue,
                base.shape[1:],
                base.dtype,
                data=base.base_data,
                offset=byte_off,
            )
        if isinstance(binding, ReshapeView):
            base = dev_bufs[binding.buffer]
            new_shape = _eval_shape(binding.shape, loop_env)
            return cla.Array(
                self.queue,
                new_shape,
                base.dtype,
                data=base.base_data,
                offset=int(base.offset),
            )
        if isinstance(binding, SubView):
            base = dev_bufs[binding.buffer]
            elem_off = _eval_int_expr(binding.offset, loop_env)
            shape_exprs = (
                binding.shape
                if binding.shape is not None
                else tuple(_subst_axis(ax, stage_smap) for ax in ptype.axes)
            )
            new_shape = _eval_shape(shape_exprs, loop_env)
            byte_off = int(base.offset) + elem_off * int(base.dtype.itemsize)
            return cla.Array(
                self.queue, new_shape, base.dtype, data=base.base_data, offset=byte_off
            )
        if isinstance(binding, SliceRef):
            base = dev_bufs[binding.buffer]
            elem_off = _eval_int_expr(binding.offset, loop_env)
            shape_exprs = tuple(_subst_axis(ax, stage_smap) for ax in ptype.axes)
            new_shape = _eval_shape(shape_exprs, loop_env)
            byte_off = int(base.offset) + elem_off * int(base.dtype.itemsize)
            return cla.Array(
                self.queue, new_shape, base.dtype, data=base.base_data, offset=byte_off
            )

        target, off_str, lit = _binding_target(binding)
        if target is None and lit is not None:
            return lit
        assert target is not None
        if target not in dev_bufs:
            raise KeyError(
                f"pipeline {self.pipeline.name!r} missing buffer/scalar {target!r}"
            )
        val = dev_bufs[target]
        if off_str is not None:
            elem_off = _eval_int_expr(off_str, loop_env)
            shape_exprs = tuple(_subst_axis(ax, stage_smap) for ax in ptype.axes)
            new_shape = _eval_shape(shape_exprs, loop_env)
            byte_off = int(val.offset) + elem_off * int(val.dtype.itemsize)
            return cla.Array(
                self.queue, new_shape, val.dtype, data=val.base_data, offset=byte_off
            )
        return val

    def run(
        self,
        *,
        return_host: bool | None = None,
        finish: bool = True,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Execute all pipeline stages on OpenCL using the single device arena."""
        import numpy as np
        import pyopencl as cl
        import pyopencl.array as cla

        from loopty.backends.compiled import on_a_device
        from loopty.ir.contract import argument_array
        from loopty.ir.term import ArrType
        from loopty.pipeline.arena import LoopStage, _validate_views

        sizes = self._infer_sizes(kwargs)
        _validate_views(self.pipeline, sizes)
        slot_cache = self._ensure_device_arena(sizes)

        # Zero-init scratch slots that explicitly requested zero_init=True.
        zero_events: list[Any] = []
        for sname, spec in self.pipeline._scratch_specs.items():
            if spec.zero_init and sname in slot_cache.plan.allocations:
                alloc = slot_cache.plan.allocations[sname]
                if alloc.nbytes > 0:
                    ev = cl.enqueue_fill_buffer(
                        self.queue,
                        slot_cache.arena_buf,
                        np.uint8(0),
                        int(alloc.offset),
                        int(alloc.nbytes),
                    )
                    zero_events.append(ev)

        # Bind inputs, outputs, scalars, and zero-copy scratch arena views.
        dev_bufs: dict[str, Any] = dict(slot_cache.views)
        host_outputs_to_writeback: dict[str, Any] = {}
        any_host_input = False

        for name in self.pipeline.inputs:
            if name not in kwargs:
                raise KeyError(
                    f"pipeline {self.pipeline.name!r} missing required input {name!r}"
                )
            val = kwargs[name]
            if self.pipeline._buffer_is_scalar.get(name, False):
                dev_bufs[name] = val
            elif on_a_device(val):
                dev_bufs[name] = val
            else:
                any_host_input = True
                arr = argument_array(
                    self.pipeline.name, name, val, self.pipeline._buffer_dtypes[name],
                    written=name in self.pipeline._output_specs, copied_back=True,
                )
                dev_arr = cla.to_device(self.queue, arr)
                dev_bufs[name] = dev_arr
                if name in self.pipeline._output_specs:
                    host_outputs_to_writeback[name] = (val, dev_arr)

        for name in self.pipeline.outputs:
            if name in dev_bufs:
                continue
            if name in kwargs:
                val = kwargs[name]
                if on_a_device(val):
                    dev_bufs[name] = val
                else:
                    any_host_input = True
                    arr = argument_array(
                        self.pipeline.name, name, val,
                        self.pipeline._buffer_dtypes[name],
                        written=True, copied_back=True,
                    )
                    dev_arr = cla.to_device(self.queue, arr)
                    dev_bufs[name] = dev_arr
                    host_outputs_to_writeback[name] = (val, dev_arr)
            else:
                shape_exprs = self.pipeline._buffer_shapes.get(name, ())
                shape = _eval_shape(shape_exprs, sizes)
                dt = self.pipeline._buffer_dtypes.get(name, np.dtype(np.float64))
                dev_bufs[name] = cla.zeros(self.queue, shape, dt)

        # Execute stages (including nested LoopStage) in order.
        flat_cursor = [0]
        last_events: list[Any] = list(zero_events)

        def _exec_nodes(nodes: Sequence[Any], loop_env: dict[str, int]) -> None:
            for node in nodes:
                if isinstance(node, LoopStage):
                    cnt = _eval_int_expr(node.count, loop_env)
                    start_idx = flat_cursor[0]
                    # Count how many flat stages sit inside this LoopStage.
                    body_len = _count_flat_stages(node.stages)
                    for it_val in range(cnt):
                        flat_cursor[0] = start_idx
                        loop_env[node.var] = it_val
                        _exec_nodes(node.stages, loop_env)
                    loop_env.pop(node.var, None)
                    flat_cursor[0] = start_idx + body_len
                    continue

                flat = self.pipeline._flat_stages[flat_cursor[0]]
                flat_cursor[0] += 1
                comp = self.stage_compiled[flat.index]
                stage_smap = self.pipeline._stage_size_maps[flat.index]
                call_args: dict[str, Any] = {}
                for pname, ptype in flat.term.params:
                    binding = flat.resolved_args[pname]
                    if isinstance(ptype, ArrType):
                        call_args[pname] = self._resolve_view(
                            binding, dev_bufs, loop_env, stage_smap, ptype
                        )
                    else:
                        if isinstance(binding, str) and binding in dev_bufs:
                            call_args[pname] = dev_bufs[binding]
                        elif isinstance(binding, str) and binding in loop_env:
                            call_args[pname] = loop_env[binding]
                        elif isinstance(binding, str):
                            call_args[pname] = _eval_int_expr(binding, loop_env)
                        else:
                            call_args[pname] = binding

                if last_events:
                    ret = comp(wait_for=last_events, **call_args)
                else:
                    ret = comp(**call_args)
                if isinstance(ret, cl.Event):
                    last_events[:] = [ret]
                else:
                    cand_ev = getattr(comp, "last_event", None)
                    last_events[:] = [cand_ev] if isinstance(cand_ev, cl.Event) else []

        _exec_nodes(self.pipeline.stages, dict(sizes))

        want_host = any_host_input if return_host is None else bool(return_host)
        if finish or want_host or host_outputs_to_writeback:
            self.queue.finish()

        outputs: dict[str, Any] = {}
        for out_name in self.pipeline.outputs:
            dev_arr = dev_bufs[out_name]
            if out_name in host_outputs_to_writeback:
                orig, _ = host_outputs_to_writeback[out_name]
                host_val = dev_arr.get(queue=self.queue)
                if isinstance(orig, np.ndarray) and orig.shape == host_val.shape:
                    orig[...] = host_val
                elif hasattr(orig, "numpy"):
                    orig.numpy()[...] = host_val
                outputs[out_name] = host_val if want_host else dev_arr
            else:
                outputs[out_name] = (
                    dev_arr.get(queue=self.queue) if want_host else dev_arr
                )

        self._invocation_count += 1
        return outputs

    def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return self.run(**kwargs)


def _count_flat_stages(nodes: Sequence[Any]) -> int:
    from loopty.pipeline.arena import LoopStage

    total = 0
    for n in nodes:
        if isinstance(n, LoopStage):
            total += _count_flat_stages(n.stages)
        else:
            total += 1
    return total


def compile_pipeline_opencl(
    pipeline: Pipeline,
    queue: Any,
    *,
    shape_hints: Mapping[str, int] | None = None,
    sizes: Mapping[str, int] | None = None,
    alignment: int | None = None,
    checking_once: bool | Sequence[str] = True,
    deduplicate_stages: bool = True,
) -> CompiledOpenCLPipeline:
    """Compile ``pipeline`` to PyOpenCL with a single pre-allocated device arena."""
    from loopty.schedule import Schedule

    cq, ctx = _resolve_opencl_queue(queue)
    align = max(int(pipeline.alignment if alignment is None else alignment), 64)
    merged_sizes: dict[str, int] = {
        **pipeline.size_hints,
        **{k: int(v) for k, v in (shape_hints or {}).items()},
        **{k: int(v) for k, v in (sizes or {}).items()},
    }

    explicit_once: set[str] | None = None
    if isinstance(checking_once, str):
        explicit_once = {checking_once}
    elif not isinstance(checking_once, bool):
        explicit_once = set(checking_once)

    dedup_cache: dict[tuple[int, tuple[str, ...]], Any] = {}
    stage_compiled: dict[int, Any] = {}
    once_covered: list[str] = []

    for flat in pipeline._flat_stages:
        obj = flat.stage.schedule
        if isinstance(obj, Schedule):
            sched = obj if obj.target == "opencl" else obj.retarget("opencl")
        else:
            sched = Schedule(obj, target="opencl")

        # Identify static index/read-only parameters for checking_once.
        param_types = dict(flat.term.params)
        stage_once: list[str] = []
        if checking_once is True:
            for pname, ptype in flat.term.params:
                if _is_index_array_param(ptype):
                    stage_once.append(pname)
                    bname = flat.resolved_args.get(pname)
                    if isinstance(bname, str) and bname not in once_covered:
                        once_covered.append(bname)
        elif explicit_once is not None:
            for pname in param_types:
                bname = flat.resolved_args.get(pname)
                if (
                    isinstance(bname, str) and bname in explicit_once
                ) or pname in explicit_once:
                    stage_once.append(pname)
                    label = bname if isinstance(bname, str) else pname
                    if label not in once_covered:
                        once_covered.append(label)

        dkey = (id(obj), tuple(stage_once))
        if deduplicate_stages and dkey in dedup_cache:
            stage_compiled[flat.index] = dedup_cache[dkey]
            continue

        comp = sched.compiled(cq)
        if hasattr(comp, "checking_once"):
            if checking_once is True:
                comp = comp.checking_once()
            elif stage_once:
                comp = comp.checking_once(*stage_once)
        stage_compiled[flat.index] = comp
        if deduplicate_stages:
            dedup_cache[dkey] = comp

    inst = CompiledOpenCLPipeline(
        pipeline=pipeline,
        queue=cq,
        context=ctx,
        alignment=align,
        stage_compiled=stage_compiled,
        unique_stage_count=len(dedup_cache)
        if deduplicate_stages
        else len(stage_compiled),
        checking_once_params=tuple(once_covered),
        size_hints=merged_sizes,
    )

    # Pre-allocate the single device arena immediately when sizes are known.
    try:
        inst._ensure_device_arena(merged_sizes)
    except ValueError:
        pass
    return inst


# ---------------------------------------------------------------------------
# 3. CUDA single-arena pipeline driver emitter
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CudaPipelineDriver:
    """Emitted self-contained CUDA C++ pipeline driver with liveness-colored arena."""

    cuda_source: str
    entry_name: str
    arch: str
    arena_plan: ArenaPlan | None
    stage_kernels: tuple[str, ...]
    sig_params: tuple[tuple[str, str, bool, Any], ...]

    @property
    def arena_bytes(self) -> int | None:
        return int(self.arena_plan.arena_bytes) if self.arena_plan is not None else None

    @property
    def naive_scratch_bytes(self) -> int | None:
        return (
            int(self.arena_plan.naive_scratch_bytes)
            if self.arena_plan is not None
            else None
        )

    def save(self, dir_path: str | Path, *, name: str | None = None) -> Path:
        out_dir = Path(dir_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"{name or self.entry_name}.cu"
        out_path.write_text(self.cuda_source, encoding="utf-8")
        return out_path


def _rename_cuda_global_fn(code: str, new_name: str) -> str:
    replaced, count = _CUDA_GLOBAL_DEF_RE.subn(rf"\1{new_name}\3", code, count=1)
    if count == 0:
        raise RuntimeError(f"failed to locate CUDA __global__ kernel in:\n{code}")
    return replaced


#: ``dim3`` holds 32 bits an axis, and CUDA launches at most 2**31 - 1 blocks along one.
_DRIVER_HELPERS = {
    "loopty_refuse": """static inline void loopty_refuse(char const *what)
{
  fprintf(stderr, "%s\\n", what);
  abort();
}""",
    "loopty_extent": """static inline unsigned int loopty_extent(int64_t n)
{
  if (n > 2147483647LL) {
    fprintf(stderr, "a launch of %lld blocks along one axis: CUDA takes 2147483647\\n",
            (long long)n);
    abort();
  }
  return n > 0 ? (unsigned int)n : 1u;
}""",
}


def _assumed_c(kernel: Any) -> tuple[list[str], str] | None:
    """The sizes that ``kernel``'s code is for, as a C condition on 64-bit integers.

    Nothing else checks them: the driver's caller is not loopty.
    """
    import islpy as isl

    from loopty.verify.named import as_isl_set

    assumed = as_isl_set(kernel.assumptions).params().coalesce()
    names = [
        assumed.get_dim_name(isl.dim_type.param, axis)
        for axis in range(assumed.dim(isl.dim_type.param))
    ]
    extents = isl.Set.universe(assumed.get_space())
    for axis in range(len(names)):
        extents = extents.lower_bound_val(
            isl.dim_type.param, axis, isl.Val.zero(assumed.get_ctx())
        )
    if extents.is_subset(assumed):
        return None
    build = isl.AstBuild.from_context(isl.Set.universe(assumed.get_space()))
    return names, build.expr_from_set(assumed).to_C_str()


def _without_repeated_helpers(code: str, seen: set[str]) -> str:
    """The code of one kernel without the helper functions of an earlier one."""
    start = _CUDA_GLOBAL_DEF_RE.search(code)
    if start is None:
        return code
    kept: list[str] = []
    helper: list[str] = []
    for line in code[: start.start()].splitlines():
        helper.append(line)
        # loopy and loopty close a function in the first column
        if line.startswith("}"):
            text = "\n".join(helper).strip()
            if text not in seen:
                kept.append(text)
            seen.add(text)
            helper = []
    kept.append("\n".join(helper).strip())
    head = "\n\n".join(each for each in kept if each)
    return f"{head}\n\n{code[start.start():]}" if head else code[start.start():]


def _cuda_dim3_expr(exprs: Sequence[Any], stage_smap: Mapping[str, str]) -> str:
    from loopty.pipeline.arena import _shape_expr_to_c

    parts: list[str] = []
    for axis_i in range(3):
        if axis_i < len(exprs):
            c_e = _shape_expr_to_c(exprs[axis_i], stage_smap)
            parts.append(f"loopty_extent({c_e})")
        else:
            parts.append("1u")
    return f"dim3({', '.join(parts)})"


def emit_cuda_driver(
    pipeline: Pipeline,
    *,
    entry_name: str | None = None,
    arch: str | None = None,
    sizes: Mapping[str, int] | None = None,
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 256,
) -> CudaPipelineDriver:
    """Emit a self-contained CUDA ``.cu`` driver with a liveness-colored arena."""
    import loopy as lp
    import numpy as np

    from loopty.backends.cuda.target import detect_cuda_arch
    from loopty.backends.widths import argument_dtype
    from loopty.pipeline.arena import (
        LoopStage,
        _check_pointer,
        _format_c_literal,
        _numpy_dtype_to_c,
        _resolve_binding_c_offset,
        _shape_expr_to_c,
    )
    from loopty.schedule import Schedule
    from loopty.verify.decided import check_basis
    from loopty.verify.isl_reading import declining

    fn_entry = entry_name or pipeline.name
    resolved_arch = arch or detect_cuda_arch()
    align = int(alignment)
    merged_sizes = {
        **pipeline.size_hints,
        **{k: int(v) for k, v in (shape_hints or {}).items()},
        **{k: int(v) for k, v in (sizes or {}).items()},
    }
    try:
        static_plan: ArenaPlan | None = pipeline.plan_arena(
            sizes=merged_sizes, alignment=align
        )
        static_plan.verify_disjoint()
    except ValueError:
        static_plan = None

    seen_defines: list[str] = []
    seen_define_set: set[str] = set()
    stage_fn_by_key: dict[str, tuple[str, Any, Any]] = {}
    stage_fn_defs: list[str] = []
    seen_helpers: set[str] = set()
    stage_call_meta: dict[int, tuple[str, Any, Any]] = {}

    with declining():
        for flat in pipeline._flat_stages:
            obj = flat.stage.schedule
            if isinstance(obj, Schedule):
                sched = obj if obj.target == "cuda" else obj.retarget("cuda")
            else:
                sched = Schedule(obj, target="cuda")
            check_basis(sched, checked_by_calls=False)
            t_unit = sched.kernel
            knl = t_unit.default_entrypoint
            raw_cu = lp.generate_code_v2(t_unit).device_code()

            # Hoist `#define` / `#include` lines out of per-kernel bodies.
            body_lines_k: list[str] = []
            for ln in raw_cu.splitlines():
                stripped = ln.strip()
                if stripped.startswith(("#define ", "#include ")):
                    if stripped not in seen_define_set:
                        seen_define_set.add(stripped)
                        seen_defines.append(stripped)
                else:
                    body_lines_k.append(ln)
            clean_body = "\n".join(body_lines_k).strip()

            arg_sig = tuple(
                (a.name, isinstance(a, lp.ArrayArg), str(a.dtype.numpy_dtype))
                for a in knl.args
            )
            norm = _CUDA_GLOBAL_DEF_RE.sub(r"\1__STAGE__\3", clean_body, count=1)
            dedup_key = hashlib.sha256(f"{norm}\n{arg_sig!r}".encode()).hexdigest()

            if dedup_key not in stage_fn_by_key:
                safe_base = _NON_IDENT_RE.sub("_", knl.name)
                kname = f"__loopty_cuda_stage_{len(stage_fn_by_key)}_{safe_base}"
                grid_exprs, local_exprs = knl.get_grid_size_upper_bounds_as_exprs(
                    t_unit.callables_table
                )
                stage_fn_by_key[dedup_key] = (kname, knl, (grid_exprs, local_exprs))
                own = _without_repeated_helpers(clean_body, seen_helpers)
                stage_fn_defs.append(_rename_cuda_global_fn(own, kname))
            stage_call_meta[flat.index] = stage_fn_by_key[dedup_key]

    # Host driver signature: inputs, outputs, arena, sizes, loop_counts, stream
    sig_params: list[tuple[str, str, bool, Any]] = []
    c_params: list[str] = []
    seen_p: set[str] = set()

    for name in pipeline.inputs:
        if name in seen_p:
            continue
        seen_p.add(name)
        dt = pipeline._buffer_dtypes.get(name, np.dtype(np.float64))
        ctype = _numpy_dtype_to_c(dt)
        if pipeline._buffer_is_scalar.get(name, False):
            c_params.append(f"{ctype} const {name}")
            sig_params.append((name, "input", False, dt))
        elif name in pipeline._output_specs:
            c_params.append(f"{ctype} *__restrict__ {name}")
            sig_params.append((name, "output", True, dt))
        else:
            c_params.append(f"{ctype} const *__restrict__ {name}")
            sig_params.append((name, "input", True, dt))

    for name in pipeline.outputs:
        if name in seen_p:
            continue
        seen_p.add(name)
        dt = pipeline._buffer_dtypes.get(name, np.dtype(np.float64))
        c_params.append(f"{_numpy_dtype_to_c(dt)} *__restrict__ {name}")
        sig_params.append((name, "output", True, dt))

    c_params.append("uint8_t *__restrict__ arena")
    sig_params.append(("arena", "arena", True, np.dtype(np.uint8)))

    for sname in pipeline.size_params:
        if sname not in seen_p:
            seen_p.add(sname)
            c_params.append(f"int64_t const {sname}")
            sig_params.append((sname, "size", False, np.dtype(np.int64)))

    for lname in pipeline.loop_count_params:
        if lname not in seen_p:
            seen_p.add(lname)
            c_params.append(f"int64_t const {lname}")
            sig_params.append((lname, "loop_count", False, np.dtype(np.int64)))

    c_params.append("cudaStream_t stream")

    body_lines: list[str] = []
    if not pipeline._scratch_specs:
        body_lines.append("  (void)arena;")
    elif static_plan is not None:
        body_lines.append(
            f"  /* Liveness-colored CUDA device arena ({resolved_arch}): "
            f"{static_plan.arena_bytes} B (naive {static_plan.naive_scratch_bytes} B, "
            f"alignment {static_plan.alignment} B) */"
        )
        for name, spec in pipeline._scratch_specs.items():
            alloc = static_plan.allocations[name]
            ctype = _numpy_dtype_to_c(spec.dtype or np.float64)
            body_lines.append(
                f"  {ctype} *__restrict__ {name} = "
                f"reinterpret_cast<{ctype} *>(arena + {alloc.offset}ULL);"
            )
            if spec.zero_init and alloc.nbytes > 0:
                body_lines.append(
                    f"  cudaMemsetAsync(arena + {alloc.offset}ULL, 0, "
                    f"{alloc.nbytes}ULL, stream);"
                )
    else:
        colors, groups = pipeline._symbolic_color_groups()
        body_lines.append(
            f"  /* Symbolic liveness-colored CUDA device arena (alignment {align} B) */"
        )
        for color in sorted(groups):
            body_lines.append(f"  size_t _slot_{color}_bytes = 0ULL;")
            for sname in groups[color]:
                sz_expr = pipeline._scratch_nbytes_c(pipeline._scratch_specs[sname])
                body_lines.append(f"  size_t _sz_{sname} = {sz_expr};")
                body_lines.append(
                    f"  if (_sz_{sname} > _slot_{color}_bytes) "
                    f"_slot_{color}_bytes = _sz_{sname};"
                )
            body_lines.append(
                f"  _slot_{color}_bytes = "
                f"((_slot_{color}_bytes + {align - 1}ULL) & ~((size_t){align - 1}ULL));"
            )
        body_lines.append("  size_t _arena_cursor = 0ULL;")
        for color in sorted(groups):
            body_lines.append(f"  size_t _slot_{color}_off = _arena_cursor;")
            body_lines.append(f"  _arena_cursor += _slot_{color}_bytes;")
        for name, spec in pipeline._scratch_specs.items():
            c = colors[name]
            ctype = _numpy_dtype_to_c(spec.dtype or np.float64)
            body_lines.append(
                f"  {ctype} *__restrict__ {name} = "
                f"reinterpret_cast<{ctype} *>(arena + _slot_{c}_off);"
            )
            if spec.zero_init:
                body_lines.append(
                    f"  cudaMemsetAsync(arena + _slot_{c}_off, 0, _sz_{name}, stream);"
                )

    flat_cursor = [0]

    def _emit_nodes(nodes: Sequence[Any], indent: str) -> None:
        for node in nodes:
            if isinstance(node, LoopStage):
                body_lines.append(
                    f"{indent}for (int64_t {node.var} = 0; "
                    f"{node.var} < {node.count}; ++{node.var}) {{"
                )
                _emit_nodes(node.stages, indent + "  ")
                body_lines.append(f"{indent}}}")
                continue
            flat = pipeline._flat_stages[flat_cursor[0]]
            flat_cursor[0] += 1
            kname, knl, (grid_exprs, local_exprs) = stage_call_meta[flat.index]
            stage_smap = pipeline._stage_size_maps[flat.index]
            param_names = {p for p, _ in flat.term.params}

            call_args: list[str] = []
            for lp_arg in knl.args:
                aname = lp_arg.name
                is_ptr = isinstance(lp_arg, lp.ArrayArg)
                if aname in param_names:
                    target, off, lit = _resolve_binding_c_offset(
                        flat.resolved_args[aname], pipeline._buffer_shapes, stage_smap
                    )
                    if is_ptr and target is not None:
                        _check_pointer(pipeline, target, lp_arg, flat.stage)
                    if target is None and lit is not None:
                        call_args.append(
                            _format_c_literal(lit, lp_arg.dtype.numpy_dtype)
                        )
                    elif off is not None:
                        call_args.append(f"({target} + ({off}))")
                    elif is_ptr:
                        assert target is not None
                        call_args.append(target)
                    else:
                        ctype = _numpy_dtype_to_c(argument_dtype(lp_arg, knl))
                        call_args.append(f"({ctype})({target})")
                else:
                    mapped = _shape_expr_to_c(stage_smap.get(aname, aname), {})
                    ctype = _numpy_dtype_to_c(argument_dtype(lp_arg, knl))
                    call_args.append(f"({ctype})({mapped})")

            assumed = _assumed_c(knl)
            if assumed is not None:
                names, holds = assumed
                moved = [size for size in names if stage_smap.get(size, size) != size]
                # first all values, then all names: a stage may swap two sizes
                sizes_c = "".join(
                    f"int64_t const given_{size} = "
                    f"{_shape_expr_to_c(stage_smap[size], {})}; "
                    for size in moved
                )
                body_lines.append(f"{indent}{{ {sizes_c}{{")
                body_lines.extend(
                    f"{indent}  int64_t const {size} = given_{size};" for size in moved
                )
                body_lines.append(
                    f"{indent}  if (!({holds})) loopty_refuse(\n"
                    f'{indent}    "{knl.name} is generated for sizes where {holds}");'
                )
                body_lines.append(f"{indent}}} }}")
            grid_s = _cuda_dim3_expr(grid_exprs, stage_smap)
            block_s = _cuda_dim3_expr(local_exprs, stage_smap)
            body_lines.append(
                f"{indent}{kname}<<<{grid_s}, {block_s}, 0, stream>>>"
                f"({', '.join(call_args)});"
            )

    _emit_nodes(pipeline.stages, "  ")

    headers = [
        "#include <cuda_runtime.h>",
        "#include <stdint.h>",
        "#include <stddef.h>",
        "#include <stdbool.h>",
        "#include <math.h>",
        "#include <stdio.h>",
        "#include <stdlib.h>",
    ]
    extra_hdrs = [d for d in seen_defines if d not in headers]
    driver_fn = (
        f'extern "C" void {fn_entry}({", ".join(c_params)})\n'
        "{\n" + "\n".join(body_lines) + "\n}"
    )
    helpers = [
        text for name, text in _DRIVER_HELPERS.items() if f"{name}(" in driver_fn
    ]
    cuda_source = (
        "\n".join([*headers, *extra_hdrs])
        + "\n\n"
        + "\n\n".join([*helpers, *stage_fn_defs, driver_fn])
        + "\n"
    )
    return CudaPipelineDriver(
        cuda_source=cuda_source,
        entry_name=fn_entry,
        arch=resolved_arch,
        arena_plan=static_plan,
        stage_kernels=tuple(v[0] for v in stage_fn_by_key.values()),
        sig_params=tuple(sig_params),
    )


def compile_pipeline_cuda(
    pipeline: Pipeline,
    *,
    entry_name: str | None = None,
    arch: str | None = None,
    sizes: Mapping[str, int] | None = None,
    shape_hints: Mapping[str, int] | None = None,
    alignment: int = 256,
) -> CudaPipelineDriver:
    """Emit (and return) a CUDA pipeline driver with liveness-colored device arena."""
    return emit_cuda_driver(
        pipeline,
        entry_name=entry_name,
        arch=arch,
        sizes=sizes,
        shape_hints=shape_hints,
        alignment=alignment,
    )
