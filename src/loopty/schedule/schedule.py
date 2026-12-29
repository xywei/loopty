"""Schedules: loop transformations as casts, checked one at a time.

:class:`Schedule` is the fluent facade over composable pass mixins:

- :class:`~loopty.schedule._loop_passes._ScheduleLoopMixin` (loop nest transforms)
- :class:`~loopty.schedule._parallel_passes._ScheduleParallelMixin` (parallel/GPU)
- :class:`~loopty.schedule._compile_passes._ScheduleCompileMixin` (compile/lower)
- :class:`~loopty.schedule._commit_passes._ScheduleCommitMixin` (dependences/commit)
- :class:`~loopty.schedule._witness_passes._ScheduleWitnessMixin` (witnesses/facts)
- :class:`~loopty.schedule.storage_ops._ScheduleStorageMixin` (fusion/storage)
- :class:`~loopty.schedule.term_ops._ScheduleTermMixin` (rewrites/streaming)
"""

from __future__ import annotations

import dataclasses
import itertools
import re
import weakref
from collections.abc import Iterable, Mapping, Sequence
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

import pymbolic.primitives as prim
from lanky.ledger import fact_id
from pymbolic.mapper.substitutor import substitute

from loopty import _lazy_module
from loopty.backends import build_cache
from loopty.ir.handles import (
    Array,
    Condition,
    Handle,
    Kept,
    Loop,
    _Several,
    statement_names,
)
from loopty.ir.source import Named
from loopty.schedule._commit_passes import (  # noqa: F401
    _obligations_isl_only,
    _ScheduleCommitMixin,
)
from loopty.schedule._compile_passes import (  # noqa: F401
    _SCHEDULE_LAUNCH_LOCK,
    _ScheduleCompileMixin,
)
from loopty.schedule._loop_passes import _ScheduleLoopMixin
from loopty.schedule._multistage_passes import _ScheduleMultistageMixin
from loopty.schedule._parallel_passes import _ScheduleParallelMixin
from loopty.schedule._region_passes import _ScheduleRegionMixin
from loopty.schedule._witness_passes import _ScheduleWitnessMixin
from loopty.schedule.buildable import (  # noqa: F401
    _ATOMIC_DTYPES,
    _atomic_kernel,
    _atomic_reason,
    _axis_reason,
    _concurrent,
    _constant_width_offset,
    _data_dependent_in,
    _detach_independent_params,
    _enclosing_loops,
    _extent_reason,
    _extent_text,
    _full_simd_lanes,
    _hardware_axis,
    _has_numeric_length,
    _instruction_text,
    _kernel_tags,
    _linear_coeff,
    _materialize_scoped_temps,
    _nest_reason,
    _privatized_reason,
    _privatizing,
    _ragged_reason,
    _reduction_reason,
    _reduction_role,
    _replicate_row_lengths,
    _scoped_opencl_reason,
    _shown_tag,
    _statement_of,
    _sum_place_reason,
    _sum_priorities,
    _tags_text,
    _target_reason,
    _unbounded_extent,
    _unbuildable_reason,
    _unroll_reason,
    _vectorize_stride_reason,
    data_dependent_inames,
)
from loopty.schedule.dependences import (  # noqa: F401
    _OTHER_WORK_ITEM,
    _accesses,
    _apart,
    _CarriedRead,
    _cross_check,
    _Dep,
    _dependences,
    _direct_axes,
    _grid_axis,
    _grid_base,
    _host_iterations,
    _index_text,
    _same_cell,
    _scoped_indices,
    _union,
    _unread,
    _updates,
    _updating,
    _widened,
    _within_instances,
    _work_items,
    _WorkItems,
    _zeros_ids,
    _zeros_tags,
)
from loopty.schedule.helpers import (  # noqa: F401
    _C_SIMD_TAGS,
    _EXACTNESS_ORDER,
    _HOST_SIMD_TAGS,
    _HOST_TAGS,
    _PAIRS_ASKED,
    _REPLAYED_AT,
    IllegalCast,
    UnbuildableSchedule,
    _apply_wg_tile,
    _assumption_text,
    _at_sizes,
    _author_namespace,
    _call_text,
    _called_at,
    _cell_text,
    _clamp_2d_tile,
    _computed_in,
    _dim_names,
    _element_exactness,
    _is_cpu_device,
    _joined,
    _key,
    _no_update_text,
    _not_pointwise,
    _parse_existential_assumption,
    _prev_pow2,
    _replaying,
    _resolve_device_object,
    _sizes_text,
    _slot_pair_text,
    _steps_text,
    _subscript_text,
    _unbuildable_fix_hint,
    _variables,
    _WorkgroupPlan,
    parallel_tag,
)
from loopty.schedule.nest import nest_of
from loopty.schedule.private_axes import (  # noqa: F401
    _collapse_private_hw_axes as _collapse_private_hw_axes,
)
from loopty.schedule.private_axes import (  # noqa: F401
    _linear_terms as _linear_terms,
)
from loopty.schedule.private_axes import (  # noqa: F401
    _shrink_private_local_axes as _shrink_private_local_axes,
)
from loopty.schedule.private_axes import (  # noqa: F401
    shrink_private_axes as shrink_private_axes,
)
from loopty.schedule.records import (  # noqa: F401
    _C_TARGETS,
    _GPU_TARGETS,
    _V1_FALLBACK,
    Cast,
    Defined,
    Step,
    Window,
    _article,
    _as_maps,
    _axis,
    _defined_at,
    _Definedness,
    _Draft,
    _expecting_v1_scheduler,
    _first_loops,
    _Gone,
    _inherited,
    _is_power_of_two,
    _is_reserved_name,
    _keep_text,
    _loopy_tag,
    _MadeLoops,
    _names_index,
    _normalize_target_name,
    _one_first_cell,
    _part,
    _reduction_nesting_of,
    _reductions_of_expr,
    _reindexing,
    _resolve_parallel_reduce_width,
    _Settled,
    _streaming_project,
    _streaming_shown,
    _streaming_top,
    _taken_loops,
    _term_of,
    _transformed,
    _unwrap_device,
    _with_priority,
    _WorkItemRefusal,
    definition_of,
)
from loopty.schedule.space import (  # noqa: F401
    _codegen_nests,
    _coefficients,
    _embed,
    _Layout,
    _nests,
    _step_map,
    _time_map,
)
from loopty.schedule.storage_ops import _ScheduleStorageMixin
from loopty.schedule.term_ops import _ScheduleTermMixin
from loopty.schedule.transforms import (  # noqa: F401
    _check_factor,
    _prepare_opencl_local,
    _stepped,
)
from loopty.schedule.transforms import (  # noqa: F401
    _common_strides as _common_strides,
)
from loopty.schedule.transforms import (  # noqa: F401
    _counted as _counted,
)
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl

    from loopty.backends.lower import Lowering
    from loopty.ir.term import Term
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
from loopty.ir.expr import (
    EXPR_NODE_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")
_FORCE_LOOPY_CTX: ContextVar[bool] = ContextVar("_loopty_force_loopy", default=False)
_SKIP_LOOPY_BUILDABLE_CTX: ContextVar[bool] = ContextVar(
    "_loopty_skip_loopy_buildable", default=False
)


def _plain(expr: Any) -> Any:
    from loopty.schedule.records import _plain_expr

    return _plain_expr(expr)


__all__ = [
    "IllegalCast",
    "Schedule",
    "UnbuildableSchedule",
    "definition_of",
    "parallel_tag",
]


@declining_methods
class Schedule(
    _ScheduleLoopMixin,
    _ScheduleParallelMixin,
    _ScheduleCompileMixin,
    _ScheduleCommitMixin,
    _ScheduleWitnessMixin,
    _ScheduleStorageMixin,
    _ScheduleTermMixin,
    _ScheduleRegionMixin,
    _ScheduleMultistageMixin,
):
    """A kernel plus the transformations applied to it, each one checked."""

    @classmethod
    def _from_internal_pipeline(
        cls,
        pipe: Any,
        *,
        source: Any = None,
        target: str = "c",
        strict_soundness: bool | None = None,
    ) -> Schedule:
        """Construct a multi-stage ``Schedule`` backed by an internal stage plan."""
        inst = object.__new__(cls)
        inst._pipeline = pipe
        inst._lir_schedule = None
        inst._source = pipe if source is None else source
        inst._first_source = inst._source
        inst._target = _normalize_target_name(target)
        inst._raw_target = target
        inst._strict_soundness = (
            None if strict_soundness is None else bool(strict_soundness)
        )
        inst._preset_report = None
        inst._waivers = {}
        inst._sizes = dict(getattr(pipe, "size_hints", {}) or {})
        return inst

    @classmethod
    def _from_lir_schedule(
        cls,
        lir_schedule: Any,
        *,
        source: Any = None,
        target: str = "c",
        strict_soundness: bool | None = None,
    ) -> Schedule:
        """Construct an LIR-backed unified ``Schedule`` (zero ``loopy``)."""
        inst = object.__new__(cls)
        inst._pipeline = None
        inst._lir_schedule = lir_schedule
        inst._source = lir_schedule.kernel if source is None else source
        inst._first_source = inst._source
        inst._target = _normalize_target_name(target)
        inst._raw_target = target
        inst._strict_soundness = (
            None if strict_soundness is None else bool(strict_soundness)
        )
        inst._preset_report = lir_schedule.preset
        inst._waivers = {}
        return inst

    def __init__(
        self,
        kernel: Any,
        target: str | None = None,
        sizes: dict[str, int] | None = None,
        *,
        strict_soundness: bool | None = None,
        _layouts: dict[str, str] | None = None,
        _term: Term | None = None,
        _names_from: Any = None,
        _parent_source: Any = None,
        _force_loopy: bool = False,
    ) -> None:
        if isinstance(kernel, Schedule):
            if kernel._is_pipeline_backed():
                self._pipeline = kernel._pipeline
                self._lir_schedule = None
                self._source = kernel._source
                self._first_source = kernel._first_source
                self._target = _normalize_target_name(target or kernel._target)
                self._raw_target = target or kernel._raw_target
                self._strict_soundness = (
                    kernel._strict_soundness
                    if strict_soundness is None
                    else bool(strict_soundness)
                )
                self._preset_report = kernel._preset_report
                self._waivers = dict(kernel._waivers)
                self._sizes = {**dict(getattr(kernel, "_sizes", {})), **(sizes or {})}
                return
            if kernel._is_lir_backed():
                self._pipeline = None
                self._lir_schedule = kernel._lir_schedule
                self._source = kernel._source
                self._first_source = kernel._first_source
                self._target = _normalize_target_name(target or kernel._target)
                self._raw_target = target or kernel._raw_target
                self._strict_soundness = (
                    kernel._strict_soundness
                    if strict_soundness is None
                    else bool(strict_soundness)
                )
                self._preset_report = kernel._preset_report
                self._waivers = dict(kernel._waivers)
                return
            self._start_from(kernel, target, sizes)
            if strict_soundness is not None:
                self._strict_soundness = bool(strict_soundness)
            self._author_namespace = _author_namespace()
            return
        if target is None:
            target = "c"

        # Wrap an internal multi-stage plan object seamlessly as a Schedule.
        if (
            type(kernel).__name__ == "Pipeline"
            and type(kernel).__module__ == "loopty.pipeline.arena"
        ):
            self._pipeline = kernel
            self._lir_schedule = None
            self._source = kernel
            self._first_source = kernel
            self._target = _normalize_target_name(target)
            self._raw_target = target
            self._strict_soundness = (
                None if strict_soundness is None else bool(strict_soundness)
            )
            self._preset_report = None
            self._waivers = {}
            self._sizes = {
                **dict(getattr(kernel, "size_hints", {}) or {}),
                **(sizes or {}),
            }
            return

        # Seamless unified LIR-backed Schedule path (zero @lir_kernel, zero loopy):
        from loopty.ir.lir import LIRKernel
        from loopty.ir.lir_schedule import LIRSchedule

        if isinstance(kernel, LIRSchedule):
            self._pipeline = None
            self._lir_schedule = kernel
            self._source = kernel.kernel
            self._first_source = self._source
            self._target = _normalize_target_name(target)
            self._raw_target = target
            self._strict_soundness = (
                None if strict_soundness is None else bool(strict_soundness)
            )
            self._preset_report = kernel.preset
            self._waivers = {}
            return
        if isinstance(kernel, LIRKernel):
            lir_sched = LIRSchedule(kernel)
            self._pipeline = None
            self._lir_schedule = lir_sched
            self._source = kernel
            self._first_source = kernel
            self._target = _normalize_target_name(target)
            self._raw_target = target
            self._strict_soundness = (
                None if strict_soundness is None else bool(strict_soundness)
            )
            self._preset_report = None
            self._waivers = {}
            return
        if _term is None and hasattr(kernel, "_enforce_polyhedral"):
            kernel._enforce_polyhedral()
        if _term is None and getattr(kernel, "requires_lir_frontend", False):
            lowered = kernel.to_lir()
            lir_sched = LIRSchedule(lowered.kernel, _callees=lowered.callees)
            self._pipeline = None
            self._lir_schedule = lir_sched
            self._source = kernel
            self._first_source = kernel
            self._target = _normalize_target_name(target)
            self._raw_target = target
            self._strict_soundness = (
                None if strict_soundness is None else bool(strict_soundness)
            )
            self._preset_report = None
            self._waivers = {}
            return

        self._pipeline: Any = None
        self._lir_schedule: Any = None
        self._region_lineage: Any = None
        self._source = kernel
        self._waivers: dict[str, str] = {}
        self._strict_soundness: bool | None = (
            None if strict_soundness is None else bool(strict_soundness)
        )
        #: What the steps are taken on again, by retarget() for example. A step such
        #: as batch() makes a source of its own, which has the step already.
        self._first_source = kernel
        #: How many of the steps the source has already.
        self._source_steps = 0
        self._parent_source = _parent_source
        self._author_namespace = _author_namespace()
        self._storage_checkpoints: tuple[Any, ...] = ()
        self._storage_binding = object()
        #: Scratchpads that share cells, in pairs, and whether slot by slot
        self._aliased: tuple[tuple[str, str, bool], ...] = ()
        self._launch_cache: weakref.WeakKeyDictionary[Any, dict[Any, Any]] | None = None
        self._host_launch_cache: dict[Any, Any] | None = None
        self._workgroup_plan: _WorkgroupPlan | None = None
        #: The term the kernel's body traces, which postconditions, cited
        try:
            self._traced = _term_of(kernel)
        except Exception as trace_exc:  # noqa: BLE001
            from loopty.ir.arr import ArrSpec
            from loopty.ir.term import ArrType
            from loopty.ir.trace.messages import NonPolyhedralError

            if isinstance(trace_exc, NonPolyhedralError):
                raise
            has_arr_return_callee = (
                hasattr(kernel, "callees")
                and any(
                    isinstance(
                        getattr(c, "annotations", {}).get("return"),
                        (ArrSpec, ArrType),
                    )
                    for c in kernel.callees()
                )
            )
            if (
                _term is None
                and (
                    getattr(kernel, "non_polyhedral", False)
                    or has_arr_return_callee
                )
                and hasattr(kernel, "to_lir")
                and hasattr(kernel, "fn")
            ):
                try:
                    lowered = kernel.to_lir()
                    lir_sched = LIRSchedule(lowered.kernel, _callees=lowered.callees)
                except Exception:  # noqa: BLE001
                    raise trace_exc from None
                self._lir_schedule = lir_sched
                self._target = _normalize_target_name(target)
                self._raw_target = target
                self._preset_report = None
                return
            raise
        self._term = self._traced if _term is None else _term
        #: The math steps taken, each a :class:`loopty.verify.rewriting.Rewritten`
        self._rewrites: tuple[Any, ...] = ()
        #: The precomputes and recomputes taken, each with its rows
        self._precomputes: tuple[Any, ...] = ()
        self._tabulates: tuple[Any, ...] = ()
        self._implementations: tuple[Any, ...] = ()
        #: How many of the steps, from the first, are term steps: math steps,
        self._term_steps = 0
        #: Where the schedule was made, ``Schedule(...)``; see :attr:`where`.
        self._made_at = _called_at()
        #: What the ids of the schedule's facts name the kernel by; see
        self._definition = definition_of(kernel, self._term)
        #: The layout facts a ``monotone`` cast rests on: the dependences of a
        from loopty.verify.typing import layout_fact_ids

        self._layout_ids = tuple(
            dict.fromkeys(
                identifier
                for ids in layout_fact_ids(self._term, **self._definition).values()
                for identifier in ids
            )
        )
        self._raw_target = target
        self._target = _normalize_target_name(target)
        self._sizes = dict(sizes or {})
        #: The layout of each array over a domain that is not boxed; only
        self._layouts = dict(_layouts or {})
        defer_loopy = (
            not _force_loopy
            and not _FORCE_LOOPY_CTX.get()
            and self._target == "c"
            and isinstance(target, str)
        )
        # The lowering, the dependences and their cross-check are a function
        entry = build_cache.key(self._term, target, self._layouts)
        kept = build_cache.read(entry, self._term) if entry is not None else None
        #: Whether the lowering, dependences and cross-check were read back
        self._cached = kept is not None
        if defer_loopy:
            self._validate_deferred_lowering()
            cached_lowering = kept.get("lowering") if kept is not None else None
            self._lowering: Any = cached_lowering
            self._kernel: Any = (
                cached_lowering.kernel if cached_lowering is not None else None
            )
            self._code: Any = self._kernel
            self._code_origin: Any = self._code
        else:
            cached_lowering = kept.get("lowering") if kept is not None else None
            self._lowering = (
                cached_lowering
                if cached_lowering is not None
                else _lower.lower_generic(self._term, target, self._layouts)
            )
            self._kernel = self._lowering.kernel
            #: The kernel code is generated from: :attr:`_kernel`, which the steps
            self._code = self._kernel
            self._code_origin = self._code
        self._strides: dict[str, str] = {}
        self._preset_report: Any = None

        #: The term's instances, their order and their dependences
        nest = nest_of(self._term)
        if kept is not None:
            nest.keep(kept)
        self._layout = nest.layout
        self._domains = dict(nest.domains)
        self._instances = nest.instances
        self._origin = self._instances
        self._origin_layout = self._layout
        order = self._order = list(nest.order)
        #: The loop order the term was written in, which the source order of
        self._origin_order = tuple(order)
        self._records: tuple[Step, ...] = ()
        #: What :meth:`assume` was told of the sizes, as terms, and the ids
        #: after what the kernel itself requires of them (``require``).
        self._assumptions: tuple[Any, ...] = tuple(
            condition.expr for condition in self._term.size_conditions
        )
        self._assumption_ids: tuple[str, ...] = ()
        self._tags: dict[str, str] = {}
        # A reduction iname is not a coordinate of the instance space: a whole
        self._reductions: dict[str, str] = {}
        self._reduction_info: dict[str, tuple[str, str]] = {}
        #: Which reduction each nested one sits in, by key; nesting is a fact
        self._nested_in: dict[str, str] = {}
        #: Each sum's loops, outermost first, by key (see :class:`_Draft`).
        self._sums: dict[str, tuple[str, ...]] = {}
        #: The loops of its statement each loop of a sum runs outside of.
        self._outside: dict[str, frozenset[str]] = {}
        #: Internal ``__local`` buffers and lane bindings from :meth:`parallel_reduce`.
        self._parallel_reduce_temps: tuple[str, ...] = ()
        self._parallel_reduce_axes: dict[str, frozenset[str]] = {}
        self._parallel_reduce_lanes: dict[tuple[str, int], tuple[str, int]] = {}
        reduction_inames = (
            self._lowering.reduction_inames
            if self._lowering is not None
            else self._plan_reduction_inames(order)
        )
        for stmt in self._term.stmts:
            nesting = _reduction_nesting_of(stmt.expr)
            for position, (reduction, enclosing) in enumerate(nesting):
                key = f"{stmt.id}:{position}"
                self._reduction_info[key] = (
                    stmt.assignee.array,
                    reduction.exactness,
                )
                if enclosing:
                    self._nested_in[key] = f"{stmt.id}:{enclosing[-1]}"
                for iname in reduction_inames.get(key, reduction.inames):
                    self._reductions[iname] = key
                self._sums[key] = tuple(reduction_inames.get(key, reduction.inames))
        #: The names a handle can have (:mod:`loopty.ir.handles`), and the loops
        self._names_from = _names_from
        named = kernel if _names_from is None else _names_from
        self._handles = _names_index(named, self._term)
        self._loops: dict[tuple, Any] = _first_loops(
            self._handles, self._term, order, reduction_inames
        )
        self._reassoc: frozenset[str] = frozenset()
        self._data_dependent = data_dependent_inames(self._term, reduction_inames)
        self._history: tuple[str, ...] = ()
        #: Each step as ``(method, args, kwargs)``, so that :meth:`retarget` can
        self._steps: tuple[tuple[str, tuple, dict], ...] = ()
        self._step_texts: tuple[str, ...] = ()
        self._path_cache: dict[tuple, str] = {}
        self._last_step_text: tuple[Any, str] | None = None
        #: The line each step was taken at, which its facts are placed at.
        self._steps_at: tuple[str, ...] = ()
        self._facts: tuple[Any, ...] = ()
        self._unbuildable: str | None = None
        self._unbuildable_step: str | None = None
        self._buildable_pending: tuple[Any, ...] | None = None
        self._examples: dict[str, Any] | None = None

        self._params = set(nest.params)

        self._before_cache: isl.Map | None = None
        #: The arrays :meth:`substitute` computed where they are read, and
        self._substituted: tuple[str, ...] = ()
        self._substitution_input: Schedule | None = None
        self._gone: frozenset[str] = frozenset()
        #: The arrays :meth:`contract` keeps in a window, and each window.
        self._windows: dict[str, Window] = {}
        self._deps = nest.deps
        #: The pairs of updates of one cell, which need no order but may not
        self._updates = nest.updates
        #: The arrays whose updates :meth:`atomic` made atomic.
        self._atomic: frozenset[str] = frozenset()
        #: What the term touched on each example input, logged once and
        self._logged: dict[str, Any] = {}
        #: Pairs that only work items can separate (see :func:`_work_items`).
        self._within = nest.within
        self._deps_total, self._flow_note = nest.checked
        if kept is None and entry is not None:
            build_cache.write(
                entry,
                self._term,
                {
                    "lowering": self._lowering,
                    "deps": self._deps,
                    "updates": self._updates,
                    "within": self._within,
                    "checked": (self._deps_total, self._flow_note),
                },
            )
        self._reindex = isl.Map.identity(
            self._instances.get_space().map_from_set()
        ).intersect_domain(self._instances)
        #: The arrays the program makes whose zeros no read sees, each with
        self._unseen: dict[str, Any] = {}
        self._kept: dict[str, tuple[str, str]] = {}
        self._scoped_memory: dict[str, str] = {}
        self._iname_origin: dict[str, str] = {}
        self._precision_report: Any = None
        self._precision_facts: tuple[Any, ...] = ()
        self._precision_runtime: Any = None
        #: What :meth:`split_complex` split, by which a call takes complex arrays.
        self._split_complex_meta: Any = getattr(kernel, "_split_complex_meta", None)
        self._storage_metas: tuple[Any, ...] = ()
        self._derivation_facts: tuple[Any, ...] = tuple(
            getattr(kernel, "_derivation_facts", ())
        )
        self._derivation_report: Any = getattr(kernel, "_derivation_report", None)
        self._ring_buffers: dict[str, Any] = dict(
            getattr(kernel, "_baked_ring_buffers", {})
        )
        baked_facts = tuple(getattr(kernel, "_baked_facts", ()))
        if baked_facts:
            self._facts = (*baked_facts, *self._facts)
        self._drop_unseen_zeros()
        if self._target in _GPU_TARGETS and self._term.scoped_temporaries:
            self._kernel = _materialize_scoped_temps(
                self._kernel, self._term, self._scoped_memory
            )
            self._code = _materialize_scoped_temps(
                self._code, self._term, self._scoped_memory
            )
            self._code_origin = self._code
            self._unbuildable = _scoped_opencl_reason(
                self._code or self._kernel, self._term
            )
            if self._unbuildable is not None:
                self._unbuildable_step = (
                    f"Schedule({self._term.name}, target={self._target!r})"
                )

    def _start_from(
        self, schedule: Schedule, target: str | None, sizes: dict[str, int] | None
    ) -> None:
        """Become ``schedule``, built again, on ``target`` and with ``sizes``."""
        plan = schedule._workgroup_plan
        if plan is not None:
            base = Schedule(
                plan.base._first_source,
                target=schedule._target if target is None else target,
                sizes=dict(schedule._sizes) if sizes is None else sizes,
            )
            base = _replaying(base, plan.base._steps, plan.base._steps_at)
            loops_arg = plan.loops if len(plan.loops) > 1 else plan.loops[0]
            out = base.parallel_for(
                loops_arg,
                device=plan.device if plan.device is not None else "auto",
                prefer_inner=plan.prefer_inner,
                fallback=plan.fallback,
            )
        else:
            out = Schedule(
                schedule._first_source,
                target=schedule._target if target is None else target,
                sizes=dict(schedule._sizes) if sizes is None else sizes,
            )
            out = _replaying(out, schedule._steps, schedule._steps_at)
        if schedule._examples is not None:
            out = out.example(**schedule._examples)
        out._waivers = dict(getattr(schedule, "_waivers", ()))
        out._strict_soundness = getattr(schedule, "_strict_soundness", None)
        self.__dict__.update(out.__dict__)

    @property
    def _before(self) -> isl.Map:
        """The pairs of instances, as the term wrote them, of which the first runs
        first. No step changes it: a step that changes the instances sets it."""
        if self._before_cache is None:
            nest = nest_of(self._term)
            if self._origin_layout is not nest.layout:
                raise RuntimeError(
                    f"{self!r}: a step changed the instances and not their order"
                )
            self._before_cache = nest.before
        return self._before_cache

    @_before.setter
    def _before(self, value: isl.Map) -> None:
        self._before_cache = value

    def _clone(self) -> Schedule:
        """A shallow copy; every public method builds one rather than mutating."""
        other = object.__new__(Schedule)
        other.__dict__.update(self.__dict__)
        other._author_namespace = _author_namespace()
        other._storage_binding = object()
        other._launch_cache = None
        other._host_launch_cache = None
        other._workgroup_plan = None
        other._waivers = dict(getattr(self, "_waivers", ()))
        return other

    def _draft(self) -> _Draft:
        return _Draft(
            coords=dict(self._layout.coords),
            order=list(self._order),
            tags=dict(self._tags),
            kernel=self._kernel,
            reductions=dict(self._reductions),
            reduction_info=dict(self._reduction_info),
            reassoc=set(self._reassoc),
            data_dependent=set(self._data_dependent),
            nested_in=dict(self._nested_in),
            target=self._target,
            sums=dict(self._sums),
            outside=dict(self._outside),
            atomic=set(self._atomic),
            shown=self._shown,
            array_shown=self._shown_array,
            stmt_shown=self._stmt_shown,
            sum_statements=(
                dict(self._lowering.sum_statements)
                if self._lowering is not None
                else {}
            ),
            parallel_reduce_temps=list(self._parallel_reduce_temps),
            parallel_reduce_axes={
                stmt: set(axes)
                for stmt, axes in self._parallel_reduce_axes.items()
            },
            parallel_reduce_lanes=dict(self._parallel_reduce_lanes),
        )

    @property
    def term(self) -> Term:
        """The term being scheduled, which the schedule compiles."""
        return self._term

    @property
    def traced(self) -> Term:
        """The term the kernel's body traces, whatever the math steps rewrote."""
        return self.__dict__.get("_traced", self._term)

    @property
    def rewritten(self) -> frozenset[str]:
        """The arrays a math step rewrote, compared at ``approx`` (:meth:`rewrite`)."""
        steps = self.__dict__.get("_rewrites", ())
        tabulated = self.__dict__.get("_tabulates", ())
        return frozenset(rows.rewritten.array for rows in steps) | frozenset(
            name for rows in tabulated for name in rows.arrays
        )

    @property
    def where(self) -> str:
        """``file:line`` the schedule is written at, which its run is placed at."""
        for at in reversed(self._steps_at):
            if at:
                return at
        return self._made_at or self._kernel_where()

    def _kernel_where(self) -> str:
        """``file:line`` of the kernel's definition, or of its first statement."""
        return (
            getattr(self._source, "where", "")
            or self._term.where
            or (self._term.stmts[0].where if self._term.stmts else "")
        )

    @property
    def source(self) -> Any:
        """The object the schedule was built from (a kernel, or a term)."""
        return self._source

    @property
    def target(self) -> str:
        """The name of the loopy target, ``"c"`` or ``"opencl"``."""
        return self._target

    @property
    def sizes(self) -> dict[str, int]:
        """The size hint given at construction."""
        return dict(self._sizes)

    def _validate_deferred_lowering(self) -> None:
        """Run fast pure-Term ``LoweringError`` checks while deferring ``loopy``."""
        import re as _re

        from loopty.ir.domain import Union as _DomainUnion

        seen_ids: dict[str, str] = {}
        for stmt in self._term.stmts:
            sid = _re.sub(r"[^0-9A-Za-z_]", "_", stmt.id)
            if sid in seen_ids:
                from loopty.backends.lower import LoweringError

                prev = seen_ids[sid]
                if prev == stmt.id:
                    raise LoweringError(f"two statements have the id {stmt.id!r}")
                raise LoweringError(
                    f"statements {prev!r} and {stmt.id!r} both spell the "
                    f"instruction id {sid!r}; give the statements ids that "
                    "stay apart"
                )
            seen_ids[sid] = stmt.id

        if self._layouts:
            arr_types = dict(self._term.array_types)
            for name, storage in self._layouts.items():
                if storage != "packed":
                    continue
                typ = arr_types.get(name)
                if typ is None or typ.domain is None:
                    continue
                pieces = (
                    typ.domain.pieces
                    if isinstance(typ.domain, _DomainUnion)
                    else (typ.domain,)
                )
                for piece in pieces:
                    if not piece.rows_are_intervals():
                        from loopty.backends.lower import LoweringError

                        raise LoweringError(
                            f"{name} of {self._term.name} is stored packed, a row "
                            f"at a time from its first column, and a row of "
                            f"{piece} is not an interval for every size: a "
                            "constraint with a remainder or a floor division "
                            "skips columns inside a row. Store it boxed."
                        )

        reflected = getattr(self._term, "reflected", ())
        if reflected:
            written_arrs = {stmt.assignee.array for stmt in self._term.stmts}
            if written_arrs:
                from loopty.ir.calls import _arrays_read as _expr_arrays_read

                for _name, expr in reflected:
                    if _expr_arrays_read(expr) & written_arrs:
                        _lower.lower_generic(
                            self._term, self._raw_target, self._layouts
                        )
                        return

    def _plan_reduction_inames(
        self, order: Sequence[str]
    ) -> dict[str, tuple[str, ...]]:
        """Mirror ``_Builder._plan_in`` reduction iname disambiguation without loopy."""
        from loopty.ir.description import fast_init_args as _fast_init_args
        from loopty.ir.term import Access as _TermAccess
        from loopty.ir.term import Reduction as _TermReduction

        taken: set[str] = (
            set(order)
            | set(self._term.sizes)
            | {name for name, _ in self._term.params}
            | set(dict(self._term.stored_counts))
            | set(dict(self._term.temporaries))
            | set(dict(self._term.tables))
            | {iname for stmt in self._term.stmts for iname in stmt.inames}
            | {symbol for symbol, _ in self._term.reflected}
        )
        for stmt in self._term.stmts:
            for reduction, _enclosing in _reduction_nesting_of(stmt.expr):
                taken |= set(reduction.inames)

        def _expr_key(node: Any) -> Any:
            if node is None or isinstance(node, bool | int | float | str | bytes):
                return (type(node).__name__, node)
            if isinstance(node, _TermAccess):
                return (
                    "Access",
                    node.array,
                    tuple(_expr_key(idx) for idx in node.indices),
                )
            if isinstance(node, _TermReduction):
                return (
                    "Reduction",
                    node.op,
                    node.exactness,
                    tuple(node.inames),
                    node.unnarrowed,
                    str(node.domain),
                    _expr_key(node.body),
                )
            if isinstance(node, VAR_TYPES):
                return ("Var", node.name)
            if isinstance(node, EXPR_NODE_TYPES):
                return (
                    type(node).__qualname__,
                    tuple(_expr_key(arg) for arg in _fast_init_args(node)),
                )
            if isinstance(node, tuple | list):
                return (type(node).__name__, tuple(_expr_key(item) for item in node))
            if isinstance(node, isl.Set):
                return ("isl.Set", str(node))
            if dataclasses.is_dataclass(node) and not isinstance(node, type):
                return (
                    type(node).__qualname__,
                    tuple(
                        _expr_key(getattr(node, f.name))
                        for f in dataclasses.fields(node)
                    ),
                )
            return ("other", type(node).__qualname__, repr(node))

        def _reads_of(node: Any) -> set[str]:
            reads: set[str] = set()
            stack: list[Any] = [node]
            while stack:
                cur = stack.pop()
                if isinstance(cur, _TermAccess):
                    reads.add(cur.array)
                    stack.extend(cur.indices)
                elif isinstance(cur, _TermReduction):
                    stack.append(cur.body)
                elif isinstance(cur, SUBSCRIPT_TYPES):
                    if isinstance(cur.aggregate, VAR_TYPES):
                        reads.add(cur.aggregate.name)
                    stack.append(cur.index)
                elif isinstance(cur, EXPR_NODE_TYPES):
                    stack.extend(_fast_init_args(cur))
                elif isinstance(cur, tuple | list):
                    stack.extend(cur)
            return reads

        # Track active cross-statement reusable reductions.
        active: list[tuple[Any, ...]] = []

        owner: dict[str, str] = {}
        for stmt in self._term.stmts:
            for iname in stmt.inames:
                owner.setdefault(iname, stmt.id)
        out: dict[str, tuple[str, ...]] = {}
        for stmt in self._term.stmts:
            seen: dict[tuple[str, ...], list[tuple[Any, tuple[str, ...]]]] = {}
            nesting = _reduction_nesting_of(stmt.expr)
            guard_key = _expr_key(stmt.guard)
            for position, (reduction, enclosing) in enumerate(nesting):
                names = tuple(reduction.inames)
                dom = reduction.domain
                red_sig = (
                    reduction.op,
                    reduction.exactness,
                    names,
                    reduction.unnarrowed,
                    _expr_key(reduction.body),
                )
                chosen: tuple[str, ...] | None = None
                if not enclosing and reduction.op not in ("argmin", "argmax"):
                    for (
                        a_inames,
                        a_sdom,
                        a_guard_key,
                        a_sig,
                        a_rdom,
                        _a_reads,
                        a_alloc,
                    ) in active:
                        if (
                            a_inames == stmt.inames
                            and a_sdom == stmt.domain
                            and a_guard_key == guard_key
                            and a_sig == red_sig
                            and a_rdom == dom
                        ):
                            chosen = a_alloc
                            break
                if chosen is None:
                    known = seen.setdefault(names, [])
                    if all(owner.get(name, stmt.id) == stmt.id for name in names):
                        for other_dom, allocated in known:
                            if dom == other_dom:
                                chosen = allocated
                                break
                        if chosen is None and not any(name in owner for name in names):
                            chosen = names
                    else:
                        for other_dom, allocated in known:
                            if allocated != names and dom == other_dom:
                                chosen = allocated
                                break
                    if chosen is None:
                        fresh_list: list[str] = []
                        for stem in names:
                            suffix = 0
                            cand = f"{stem}_{suffix}"
                            while cand in taken:
                                suffix += 1
                                cand = f"{stem}_{suffix}"
                            taken.add(cand)
                            fresh_list.append(cand)
                        chosen = tuple(fresh_list)
                    if not any(allocated == chosen for _other, allocated in known):
                        known.append((dom, chosen))
                    for name in chosen:
                        owner.setdefault(name, stmt.id)
                        taken.add(name)
                    if not enclosing and reduction.op not in ("argmin", "argmax"):
                        active.append(
                            (
                                stmt.inames,
                                stmt.domain,
                                guard_key,
                                red_sig,
                                dom,
                                frozenset(_reads_of(reduction)),
                                chosen,
                            )
                        )
                out[f"{stmt.id}:{position}"] = chosen
            written = stmt.assignee.array
            active = [entry for entry in active if written not in entry[5]]
        return out

    def _ensure_loopy(self) -> None:
        """Lazily materialize the ``loopy`` lowering/kernel when needed."""
        if self._lowering is not None:
            return
        skip = max(
            self.__dict__.get("_term_steps", 0),
            self.__dict__.get("_source_steps", 0),
        )
        replay_steps = self._steps[skip:]
        replay_at = self._steps_at[skip:]
        if not replay_steps:
            lowering = _lower.lower_generic(
                self._term, self._raw_target, self._layouts
            )
            self._lowering = lowering
            self._kernel = lowering.kernel
            self._code = self._kernel
            self._code_origin = self._code
            self._strides = {}
            if self._gone:
                self._drop_unseen_zeros_from_kernel()
            return
        from loopty.schedule import rewrites as _rewrites

        tok = _FORCE_LOOPY_CTX.set(True)
        try:
            base = _rewrites._ensure_loopy_base(self, skip)
            if self.__dict__.get("_blocks") is not None:
                base._blocks = self._blocks
                base._walk = self.__dict__.get("_walk")
                base._sums_loops(base._blocks, base._walk)
            for binder, loop in self.__dict__.get("_expanded_aliases", ()):
                if loop in base._order:
                    base._loops.setdefault((binder, None, ()), (loop,))
            if skip:
                for loop_name in base._order:
                    base._loops.setdefault((None, loop_name, ()), (loop_name,))
                for key, val in self._loops.items():
                    if isinstance(val, tuple) and all(
                        name in base._order for name in val
                    ):
                        base._loops.setdefault(key, val)
            rebuilt = _replaying(base, replay_steps, replay_at)
        finally:
            _FORCE_LOOPY_CTX.reset(tok)
        self._lowering = rebuilt._lowering
        self._kernel = rebuilt._kernel
        self._code = rebuilt._code
        self._code_origin = rebuilt._code_origin
        self._strides = dict(rebuilt._strides)
        rebuilt._ensure_buildable()
        self._buildable_pending = None
        self._unbuildable = rebuilt._unbuildable
        self._unbuildable_step = rebuilt._unbuildable_step
        kept = [f for f in self._facts if f.kind != "buildable"]
        rebuilt_bf = [f for f in rebuilt._facts if f.kind == "buildable"]
        self._facts = (*kept, *rebuilt_bf)

    def _drop_unseen_zeros_from_kernel(self) -> None:
        """Remove eliminated unseen-zero insns from a materialized kernel."""
        if not self._gone or self._lowering is None or self._kernel is None:
            return
        from loopty.verify.named import domains_of, with_domains

        ids = self._lowering.insn_ids
        removed = {ids[stmt_id] for stmt_id in self._gone if stmt_id in ids}
        if not removed:
            return
        entry = self._kernel.default_entrypoint
        loops = {
            loop
            for insn in entry.instructions
            if insn.id in removed
            for loop in insn.within_inames
        }
        kept_insns = [
            insn.copy(depends_on=insn.depends_on - removed)
            for insn in entry.instructions
            if insn.id not in removed
        ]
        used = {loop for insn in kept_insns for loop in insn.within_inames}
        unused = loops - used
        loop_priority = (
            frozenset(
                cleaned
                for chain in entry.loop_priority
                if len(
                    cleaned := tuple(name for name in chain if name not in unused)
                )
                > 1
            )
            if unused
            else entry.loop_priority
        )
        if unused:
            new_domains = [
                domain.project_out_except(
                    [
                        name
                        for name in domain.get_var_names(isl.dim_type.set)
                        if name not in unused
                    ],
                    [isl.dim_type.set],
                )
                if unused.intersection(domain.get_var_names(isl.dim_type.set))
                else domain
                for domain in domains_of(entry)
            ]
            entry = with_domains(entry, new_domains)
        entry = entry.copy(
            instructions=kept_insns,
            loop_priority=loop_priority,
        )
        self._kernel = self._kernel.with_kernel(entry)
        self._code = self._kernel
        self._code_origin = self._code

    @property
    def preset(self) -> Any:
        """The :class:`~loopty.schedule.presets.PresetReport` if built via a preset."""
        if self._is_lir_backed():
            return self._lir_schedule.preset
        return self.__dict__.get("_preset_report")

    def apply_preset(self, preset: Any, **overrides: Any) -> Schedule:
        """Apply a named checked transform preset to this schedule."""
        from loopty.schedule.presets import apply_preset

        if self._is_lir_backed():
            return self._wrap_lir_schedule(
                apply_preset(self._lir_schedule, preset, **overrides)
            )
        return apply_preset(self, preset, **overrides)

    @property
    def kernel(self) -> Any:
        """The lowered kernel as transformed so far (LIR or loopy)."""
        if self._is_lir_backed():
            return self._lir_schedule.kernel
        self._ensure_loopy()
        made = self.__dict__.get("_hoisted")
        has_exchange = bool(self._records and self._records[-1].exchange)
        has_pr_barriers = bool(
            self._parallel_reduce_temps
            and self._target in _GPU_TARGETS
            and self.buildable[0]
        )
        if has_exchange or has_pr_barriers:
            # Never fall back to ordinary hoisting for a cast that relies on
            # fences. Only the exact unit checked for this code is valid.
            bound = self.__dict__.get("_checked_exchange")
            if (
                made is None
                or made[0] is not self._code
                or bound is None
                or made[1] is not bound.unit
                or not bound.order_matches()
            ):
                from loopty.schedule.storage import UnsupportedStoragePlan

                raise UnsupportedStoragePlan("stale scratchpad exchange order")
            return made[1]
        if made is None or made[0] is not self._code:
            # A clone shares this with the schedule it was made from until a
            # step gives it code of its own.
            from loopty.schedule.hoist import hoist_invariants

            made = (self._code, hoist_invariants(self._code))
            self._hoisted = made
        return made[1]

    @property
    def cached(self) -> bool:
        """Whether the schedule's start was read back from the build cache."""
        return self.__dict__.get("_cached", False)

    @property
    def strides(self) -> dict[str, str]:
        """The loops :attr:`kernel` steps through, and how."""
        self._ensure_loopy()
        return dict(self._strides)

    @property
    def lowering(self) -> Lowering:
        """The lowering the schedule started from."""
        self._ensure_loopy()
        return self._lowering

    @property
    def history(self) -> tuple[Any, ...]:
        """The transformations applied, as they would be written in Python."""
        if self._is_lir_backed():
            return self._lir_schedule.history
        return self._history

    @property
    def order(self) -> tuple[str, ...]:
        """The loop nest, outermost first, as the kernel names its loops."""
        return tuple(self._order)

    @property
    def nest(self) -> tuple[str, ...]:
        """The loop nest, outermost first, each loop by its handle's path."""
        return tuple(self._shown(name) for name in self._order)

    @property
    def tags(self) -> dict[str, str]:
        """The tags applied so far, by the kernel's names for the loops."""
        return dict(self._tags)

    @property
    def reassociated(self) -> frozenset[str]:
        """Arrays whose accumulation has been marked reassociated."""
        return self._reassoc

    @property
    def buildable(self) -> tuple[bool, str]:
        """Can this target generate code for this schedule, and if not, why not?"""
        if (
            not self._is_lir_backed()
            and not self._is_pipeline_backed()
            and self._lowering is None
        ):
            try:
                self._ensure_loopy()
            except ImportError:
                pass
        self._ensure_buildable()
        reason = self._unbuildable or self._exact_in_float32()
        return (reason is None, reason or "")

    @property
    def unbuildable_step(self) -> str | None:
        """The exact step in :attr:`history` that flipped ``buildable`` to ``False``."""
        if (
            not self._is_lir_backed()
            and not self._is_pipeline_backed()
            and self._lowering is None
        ):
            try:
                self._ensure_loopy()
            except ImportError:
                pass
        self._ensure_buildable()
        return self._unbuildable_step

    def example(self, **arrays: Any) -> Schedule:
        """Record example inputs for ``loopty run``; returns a new schedule."""
        other = self._clone()
        other._examples = dict(arrays)
        other._logged = {}
        # Example inputs change diagnostics and sampling, not the symbolic
        # kernel or its transformation evidence. Retargeting also uses this.
        other._storage_binding = self._storage_binding
        other._workgroup_plan = self._workgroup_plan
        return other

    @property
    def examples(self) -> dict[str, Any] | None:
        """The example inputs recorded with :meth:`example`, if any."""
        return None if self._examples is None else dict(self._examples)

    @property
    def key(self) -> str:
        """The schedule, as the ids of its facts name it."""
        cached_texts = self.__dict__.get("_step_texts")
        if cached_texts is not None and len(cached_texts) == len(self._steps):
            return (
                f"{self._term.name}[{self._target}]"
                + "".join(f".{c}" for c in cached_texts)
            )
        return _key(self._term.name, self._target, self._steps)

    def fact_id(self, kind: str, detail: str = "") -> str:
        """The id of a fact of ``kind`` about this schedule."""
        return self._fact_id(kind, self._steps, detail)

    def _call_text_cached(self, step: tuple[str, tuple, dict]) -> str:
        last = self.__dict__.get("_last_step_text")
        if last is not None and last[0] is step:
            return last[1]
        rendered = _call_text(step)
        self._last_step_text = (step, rendered)
        return rendered

    def _fact_id(
        self,
        kind: str,
        steps: Sequence[tuple[str, tuple, dict]],
        detail: str = "",
        *,
        target: bool = True,
    ) -> str:
        n = len(self._steps)
        cached_texts = self.__dict__.get("_step_texts")
        if (
            cached_texts is not None
            and len(cached_texts) == n
            and len(steps) >= n
            and tuple(steps[:n]) == self._steps
        ):
            calls = [
                *cached_texts,
                *(self._call_text_cached(s) for s in steps[n:]),
            ]
            t = self._target if target else None
            text = (
                ".".join(calls)
                if t is None
                else f"[{t}]" + "".join(f".{c}" for c in calls)
            )
        else:
            text = _steps_text(self._target if target else None, steps)
        return fact_id(
            kind, **self._definition, detail=f"{text}:{detail}" if detail else text
        )

    def __repr__(self) -> str:
        if self._is_lir_backed():
            name = (
                getattr(self._source, "__name__", None)
                or self._lir_schedule.kernel.name
            )
            return (
                f"Schedule({name}, target={self._target!r}, "
                f"transforms={len(self._lir_schedule.history)}, "
                f"regions={[r.name for r in self._lir_schedule.regions()]})"
            )
        steps = "".join(f".{step}" for step in self._history)
        # the kernel it was made from, even where a rewrite into a program
        # named the arrays from the program (``_names_from``)
        name = getattr(self._source, "__name__", None) or self._handles.name
        return f"Schedule({name}, target={self._target!r}){steps}"

    @property
    def loops(self) -> Any:
        """The loops a map of :meth:`affine` named, by name: ``diamond.loops.a``."""
        return _MadeLoops(self)

    def _loop_names(self, handle: Any, text: str, what: str = "loop") -> tuple:
        """The loops of the kernel a loop handle names now, by the steps so far."""
        if isinstance(handle, _Several):
            if handle.lanes:
                found = [
                    self._loop_names(item, text, what)
                    for item in self._lane_handles(handle)
                ]
                return tuple(dict.fromkeys(itertools.chain.from_iterable(found)))
            raise ValueError(f"{text}: {handle.message}")
        if not isinstance(handle, Loop):
            raise TypeError(self._wanted(handle, text, "loop", what))
        self._own(handle, text)
        key = (handle.binder, handle.made, handle.part)
        found = self._loops.get(key)
        if found is None and handle.sums and not handle.part:
            found = self._array_sums(handle.binder) or None
        if isinstance(found, tuple):
            return found
        if isinstance(found, _Gone):
            raise ValueError(f"{text}: {self._gone_text(handle, found)}")
        # a child of a loop no split made, or of one a step replaced
        for depth in range(len(handle.part) - 1, -1, -1):
            parent = (handle.binder, handle.made, handle.part[:depth])
            above = self._loops.get(parent)
            shown = Loop(self._handles, handle.binder, handle.part[:depth], handle.made)
            if isinstance(above, _Gone):
                raise ValueError(f"{text}: {self._gone_text(shown, above)}")
            if isinstance(above, tuple):
                raise ValueError(
                    f"{text}: {handle!r} is a loop a split of {shown!r} makes, and "
                    f"{shown!r} is not split; split it first, split({shown!r}, ...)"
                )
        if handle.made is not None:
            index = self._handles
            raise ValueError(
                f"{text}: {index.name} has no loop {handle.made}, "
                f"{index.contents(())}, and no map of affine(...) in {self!r} "
                "named one"
            )
        raise ValueError(
            f"{text}: {handle!r} runs no statement of {self._handles.name}, so "
            "it is no loop of its kernel"
        )

    def _lane_handles(self, handle: _Several) -> list[Loop]:
        """The loops over the axis of a ``batch`` that still run something."""
        live = {*self._order, *self._reductions}

        def runs(item: Loop) -> bool:
            whole = self._loops.get((item.binder, item.made, ()))
            if isinstance(whole, _Gone):
                return bool(whole.made)
            return whole is None or not live.isdisjoint(whole)

        return [item for item in handle if runs(item)] or list(handle)

    def _loop(self, handle: Any, text: str, what: str = "loop") -> str:
        """The one loop of the kernel a loop handle names now; see :meth:`_loop_na..."""
        names = self._loop_names(handle, text, what)
        if len(names) > 1 and isinstance(handle, _Several):
            raise ValueError(f"{text}: {handle.message}")
        if len(names) > 1:
            raise ValueError(
                f"{text}: {handle!r} binds a sum that {len(names)} statements "
                "compute, each in a loop of its own, and the step takes one loop"
            )
        return names[0]

    def _array(self, handle: Any, text: str) -> str:
        """The term's array an array handle names: a string is refused naming it."""
        if isinstance(handle, _Several):
            raise ValueError(f"{text}: {handle.message}")
        if isinstance(handle, Kept):
            self._own(handle, text)
            return handle.name
        if not isinstance(handle, Array):
            raise TypeError(self._wanted(handle, text, "array", "array"))
        self._own(handle, text)
        return handle.name

    def _own(self, handle: Handle, text: str) -> None:
        """Refuse a handle of another kernel, naming this schedule's own."""
        root = handle.root
        if root is self._source or _term_of(root) is self._term:
            return
        # Accept handles from the unspecialized origin kernel/program, or from
        # an enclosing LaunchPlan's source program.
        source_origin = getattr(self._source, "_origin", None)
        root_origin = getattr(root, "_origin", None)
        if (
            (source_origin is not None and root is source_origin)
            or (root_origin is not None and root_origin is self._source)
            or (
                source_origin is not None
                and root_origin is not None
                and source_origin is root_origin
            )
        ):
            return
        parent = getattr(self, "_parent_source", None)
        if parent is not None:
            parent_origin = getattr(parent, "_origin", None)
            if (
                root is parent
                or (parent_origin is not None and root is parent_origin)
                or (root_origin is not None and root_origin is parent)
                or (
                    parent_origin is not None
                    and root_origin is not None
                    and parent_origin is root_origin
                )
            ):
                return
        mine = self._handles.name
        suggestion = ""
        if isinstance(handle, Loop) and handle.binder is not None:
            same = [
                Loop(self._handles, binder).path
                for binder in self._handles.binders
                if binder.binder == handle.binder.binder
            ]
            if same:
                suggestion = f"; write {_joined(same, 'or')}"
        elif isinstance(handle, Array):
            same = [
                self._handles.array_path((), name)
                for name in self._handles.root_arrays
                if name == handle.name
            ]
            if same:
                suggestion = f"; write {same[0]}"
        theirs = getattr(root, "__name__", None) or _term_of(root).name
        if theirs == mine:
            # two kernels of one name: a file loaded twice, or a factory's
            theirs = f"another {theirs}{_defined_at(root)}"
            mine = f"the {mine}{_defined_at(self._source)}"
        raise ValueError(
            f"{text}: {handle!r} names something of {theirs}, and this "
            f"schedule is of {mine}: a handle is a path from what is scheduled"
            f"{suggestion}"
        )

    def _wanted(self, value: Any, text: str, kind: str, what: str) -> str:
        """Why ``value`` is refused where a handle of ``kind`` is taken, with one."""
        method = text.split("(", 1)[0]
        if isinstance(value, str):
            found = self._named_like(value, kind)
            example = _joined(found, "or") if found else self._an_example(kind, method)
            given = f"the string {value!r}"
        else:
            found = []
            example = self._an_example(kind, method)
            given = (
                f"the {type(value).__name__.lower()} {value!r}"
                if isinstance(value, Handle)
                else f"{type(value).__name__} {value!r}"
            )
        if not example:
            return f"{method}() takes {_article(what)} {what} handle, not {given}"
        return (
            f"{method}() takes {_article(what)} {what} handle such as {example}, "
            f"not {given}"
        )

    def _named_like(self, name: str, kind: str) -> list[str]:
        """The handles of this schedule a string names: the loops or arrays called..."""
        if kind == "array":
            # the term's own array by that name, or else each call's
            index = self._handles
            if name in index.root_arrays:
                return [index.array_path((), name)]
            out = [
                index.array_path(labels, param)
                for labels, site in index.sites.items()
                for param, _array in site.arrays
                if param == name
            ]
            return list(dict.fromkeys(out))
        out: dict[tuple[str, ...], str] = {}
        for key, names in self._loops.items():
            if not isinstance(names, tuple):
                continue
            binder, made, part = key
            spelled = made if binder is None else binder.binder
            if (
                name in names
                or (not part and spelled == name)
                or (part and name == f"{spelled}_{'_'.join(part)}")
            ):
                # one loop, after a fusion, is named once, as it is printed
                out.setdefault(names, self._shown(names[0]))
        return list(dict.fromkeys(out.values()))

    def _an_example(self, kind: str, method: str = "") -> str:
        """A handle of ``kind`` this schedule has, to name in a refusal."""
        if kind == "array":
            index = self._handles
            names = list(index.root_arrays)
            if method in ("contract", "substitute"):
                made = {name for name, _typ in self._term.temporaries}
                names.sort(key=lambda name: name not in made)
            for name in names:
                return index.array_path((), name)
            return ""
        for key, names in self._loops.items():
            if isinstance(names, tuple):
                return Loop(self._handles, key[0], key[2], key[1]).path
        return ""

    def _gone_text(self, handle: Loop, gone: _Gone) -> str:
        """``split(h, 16) replaced l2p.reconstruct.a by ...``: why a loop is gone."""
        if gone.made:
            made = _joined([repr(child) for child in gone.made])
            return f"{gone.step} replaced {handle!r} by {made}"
        return f"{handle!r} is no loop after {gone.step}: {gone.why}"

    def _shown(self, name: str, loops: Mapping[tuple, Any] | None = None) -> str:
        """A loop of the kernel by its path, as everything printed names it."""
        loops = self._loops if loops is None else loops
        best = None
        for key, names in loops.items():
            if not isinstance(names, tuple) or name not in names:
                continue
            binder, made, part = key
            own = (made if binder is None else binder.name) == name and not part
            if best is None or (own and not best[0]):
                best = (own, key)
        if best is not None:
            key = best[1]
            cache = self.__dict__.get("_path_cache")
            if cache is not None:
                cached = cache.get(key)
                if cached is not None:
                    return cached
                binder, made, part = key
                path = Loop(self._handles, binder, part, made).path
                cache[key] = path
                return path
            binder, made, part = key
            return Loop(self._handles, binder, part, made).path
        for stmt in self._term.stmts:
            if stmt.id.endswith(".zeros") and name in stmt.inames:
                array = stmt.assignee.array
                path = f"{self._handles.array_path((), array)}.zeros"
                if len(stmt.inames) > 1:
                    path += f"[{stmt.inames.index(name)}]"
                return path
        for prefix in ("_outer", "_inner"):
            if name.endswith(prefix):
                return f"{self._shown(name[: -len(prefix)], loops)}.{prefix[1:]}"
        return name

    def _statement_names(self) -> Named:
        """The term's statements as a message names them, by the schedule's paths."""
        return statement_names(self._term, self._handles)

    def _stmt_shown(self, stmt_id: str) -> str:
        """A statement as the source writes it, with its line, or its id."""
        return self._statement_names()(stmt_id)

    def _mapped_shown(self, stmt_id: str) -> str:
        """A statement a map names by its id, with its text: ``S0 (u[t + 1, i] = ...."""
        shown = self._stmt_shown(stmt_id)
        if shown == stmt_id or not shown.endswith(")"):
            return stmt_id
        text, _, where = shown[:-1].rpartition(" (")
        return f"{stmt_id} ({text}, {where})"

    def _stmts_shown(self, stmt_ids: Iterable[str], word: str = "or") -> str:
        """Statements as a reader knows them: by their call, or as written."""
        calls: dict[str, tuple[str, ...]] = {}
        for scope in self._term.scopes:
            for stmt_id in scope.statements:
                calls[stmt_id] = (scope.call,)
        for call in self._term.calls:
            for stmt_id in call.statements:
                calls.setdefault(stmt_id, (*call.within, call.label))
        out: list[str] = []
        for stmt_id in stmt_ids:
            if stmt_id in calls:
                out.append(self._handles.scope_path(calls[stmt_id]))
            else:
                out.append(self._stmt_shown(stmt_id))
        return _joined(list(dict.fromkeys(out)), word)

    def _shown_array(self, name: str) -> str:
        """An array of the term by its path: ``l2p.R``."""
        kept = self._kept_path(name)
        if kept:
            return kept
        if name in self._handles.root_arrays:
            return self._handles.array_path((), name)
        if any(flag == name for flag, _message in self._term.checks):
            return "the check's flag"
        return name

    def _moved_loops(self, draft: _Draft, text: str) -> dict[tuple, Any]:
        """The loops each loop of the source is after a step, from the draft."""
        live = set(draft.order) | set(draft.reductions)
        out: dict[tuple, Any] = {}
        for key, names in self._loops.items():
            if not isinstance(names, tuple):
                out[key] = names
                continue
            binder, made, part = key
            handle = Loop(self._handles, binder, part, made)
            moved = tuple(dict.fromkeys(draft.renamed.get(n, n) for n in names))
            split = [name for name in moved if name in draft.children]
            if split:
                out[key] = _Gone(text, (handle.outer, handle.inner))
                for side, position in (("outer", 0), ("inner", 1)):
                    out[(binder, made, (*part, side))] = tuple(
                        draft.children[name][position] for name in split
                    )
                continue
            kept = tuple(name for name in moved if name in live)
            if kept:
                out[key] = kept
            elif any(name in draft.renamed or name not in live for name in moved):
                replaced = [
                    Loop(self._handles, None, (), name)
                    for name in draft.made
                ]
                out[key] = (
                    _Gone(text, tuple(replaced))
                    if replaced and text.startswith("affine(")
                    else _Gone(text, why="no statement that still runs runs in it")
                )
        for name in draft.made:
            out.setdefault((None, name, ()), (name,))
        return out

    def __getattr__(self, name: str) -> Any:
        """An array a math step kept, and its nest: ``factored.r_pass``, ``.r_pass..."""
        if name.startswith("_"):
            raise AttributeError(name)
        steps = self.__dict__.get("_rewrites", ())
        kept = [kept.name for rows in steps for kept in rows.rewritten.kept]
        term = self.__dict__.get("_term")
        stored = {held for held, _typ in getattr(term, "temporaries", ())}
        kept += [
            table.name
            for rows in self.__dict__.get("_precomputes", ())
            for table in getattr(getattr(rows, "done", None), "tables", ())
            if table.name in stored
        ]
        kept += list(self.__dict__.get("_cached_inputs", ()))
        if term is not None:
            param_and_temp = {n for n, _ in (*term.params, *term.temporaries)}
            seen_kept = set(kept)
            for cs in getattr(term, "callsites", ()):
                if (
                    len(cs.labels) == 1
                    and cs.labels[0] in param_and_temp
                    and cs.labels[0] not in seen_kept
                ):
                    kept.append(cs.labels[0])
                    seen_kept.add(cs.labels[0])
            for stmt in getattr(term, "stmts", ()):
                arr = stmt.assignee.array
                if arr in stored and arr not in seen_kept:
                    kept.append(arr)
                    seen_kept.add(arr)
        if name in kept:
            path = self._kept_path(name)
            shown = path.rsplit(".", 1)[0] if path else self._bound_name()
            return Kept(self.__dict__["_handles"], (name,), name, shown)
        hint = f"; the arrays its math steps keep are {_joined(kept)}" if kept else ""
        raise AttributeError(f"'Schedule' object has no attribute {name!r}{hint}")

    @property
    def waivers(self) -> Mapping[str, str]:
        """Undecided facts explicitly waived on this schedule, by fact id."""
        from types import MappingProxyType

        return MappingProxyType(dict(getattr(self, "_waivers", ())))

    def waive(self, name: str, *, reason: str) -> Schedule:
        """Accept the undecided fact ``name`` for builds of this schedule.

        Returns a new schedule with the waiver attached so that builds and
        reports (``compiled().basis``, ``compile_c().basis``, ``basis_of(sched)``)
        record the accepted fact and its ``reason`` explicitly.
        """
        from loopty.verify.decided import waive as _validate_waive

        _validate_waive(name, reason=reason)
        other = self._clone()
        other._waivers = {**getattr(self, "_waivers", {}), name: reason}
        return other

    def strict_soundness(self, enabled: bool = True) -> Schedule:
        """Return a schedule that refuses (or allows) unwaived undecided builds."""
        other = self._clone()
        other._strict_soundness = bool(enabled)
        return other

    def assume(self, condition: Any) -> Schedule:
        """Take ``condition`` of the sizes as given: loopy's ``assume``, checked."""
        from lanky.ledger import Fact, Status
        from pymbolic import parse

        from loopty.backends.widths import assume_sizes

        sizes = set(self._term.sizes) | set(self._params)
        if isinstance(condition, str):
            if re.match(r"^\s*exists\b", condition):
                shown = condition.strip()
                text, names, expr, assumed = _parse_existential_assumption(
                    condition, sizes
                )
                written = text
            else:
                raise TypeError(self._condition_wanted(condition))
        elif isinstance(condition, Condition):
            root = condition.root
            source_origin = getattr(self._source, "_origin", None)
            root_origin = getattr(root, "_origin", None)
            parent_source = getattr(self, "_parent_source", None)
            parent_origin = getattr(parent_source, "_origin", None)
            same_family = (
                root is self._source
                or _term_of(root) is self._term
                or (parent_source is not None and root is parent_source)
                or (parent_origin is not None and root is parent_origin)
                or (source_origin is not None and root is source_origin)
                or (root_origin is not None and root_origin is self._source)
                or (
                    source_origin is not None
                    and root_origin is not None
                    and source_origin is root_origin
                )
            )
            if not same_family:
                raise ValueError(
                    f"assume({condition!r}) is a condition of the sizes of "
                    f"{getattr(root, '__name__', None) or _term_of(root).name}, and "
                    f"this schedule is of {self._handles.name}"
                )
            shown = repr(condition)
            written = condition.text
            expr = parse(written)
            text = _assumption_text(expr, sizes, shown)
            names = sorted(sizes & set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", text)))
            assumed = isl.Set(f"[{', '.join(names)}] -> {{ : {text} }}")
        else:
            raise TypeError(
                f"assume() takes a condition of the sizes, written with their "
                f"handles, such as {self._a_condition()}, not "
                f"{type(condition).__name__} {condition!r}"
            )
        other = self._clone()

        def narrowed(obj: Any) -> Any:
            if obj is None:
                return None
            context = assumed.align_params(obj.get_space())
            return obj.align_params(context.get_space()).intersect_params(context)

        other._instances = narrowed(self._instances)
        other._origin = narrowed(self._origin)
        other._reindex = narrowed(self._reindex)
        other._before = narrowed(self._before)
        other._deps_total = narrowed(self._deps_total)
        other._deps = tuple(
            dataclasses.replace(dep, relation=narrowed(dep.relation))
            for dep in self._deps
        )
        other._updates = tuple(
            dataclasses.replace(dep, relation=narrowed(dep.relation))
            for dep in self._updates
        )
        other._kernel = _transformed(self._kernel, assume_sizes, text, names)
        other._code = _transformed(self._code, assume_sizes, text, names)
        if self._target in _GPU_TARGETS and self._term.scoped_temporaries:
            other._kernel = _materialize_scoped_temps(
                other._kernel, self._term, other._scoped_memory
            )
            other._code = _materialize_scoped_temps(
                other._code, self._term, other._scoped_memory
            )
        recipe = ("assume", (condition,), {})
        fact = Fact(
            id=self._fact_id("assumption", (*self._steps, recipe), target=False),
            kind="assumption",
            statement=f"{shown}, which {self._handles.name} is scheduled assuming",
            term=None,
            status=Status.ASSUMED,
            provenance={
                "condition": written,
                "reason": (
                    "the caller's word, checked against the sizes of every call "
                    "the schedule runs"
                ),
                # how a cast that rests on it names it in the ledger's status
                "label": f"assume({shown})",
            },
            where=_called_at() or self._kernel_where(),
            owner=self._term.name,
        )
        other._assumptions = (*self._assumptions, expr)
        other._assumption_ids = (*self._assumption_ids, fact.id)
        self._ensure_buildable()
        other._unbuildable = self._unbuildable
        other._unbuildable_step = self._unbuildable_step
        other._buildable_pending = None
        other._facts = (*self._facts, fact)
        other._steps = (*self._steps, recipe)
        other._step_texts = (*self._step_texts, self._call_text_cached(recipe))
        other._steps_at = (*self._steps_at, _called_at())
        other._history = (*self._history, f"assume({shown})")
        if self._target in _GPU_TARGETS and self._term.scoped_temporaries:
            other._refresh_scoped_buildability(f"assume({shown})", recipe)
        if (
            self._target == "opencl"
            and other._unbuildable
            and "reads the vec loop" in other._unbuildable
        ):
            if _privatized_reason(other._draft()) is None:
                other._unbuildable = None
                other._unbuildable_step = None
                other._facts = tuple(
                    f for f in other._facts if f.kind != "buildable"
                )
        if (
            self._target in _C_TARGETS
            and other._unbuildable
            and "lanes in each active split block" in other._unbuildable
        ):
            rechecked = other._compute_unbuildable(
                other, other._draft(), f"assume({shown})"
            )
            if rechecked is None:
                other._unbuildable = None
                other._unbuildable_step = None
                other._facts = tuple(
                    f for f in other._facts if f.kind != "buildable"
                )
            else:
                other._unbuildable = rechecked
        other._bind_exchange(unchanged_order_from=self)
        return other

    def set_memory(self, array: Any, memory: str) -> Schedule:
        """Override the memory space of a ``scratch(...)`` array."""
        if memory not in ("auto", "private", "local"):
            raise ValueError(
                f"set_memory() memory must be 'auto', 'private' or 'local', "
                f"got {memory!r}"
            )
        text = f"set_memory({array!r}, {memory!r})"
        name = self._array(array, text)
        scoped = self._term.scoped_temp(name)
        if scoped is None:
            raise ValueError(
                f"{text}: {self._shown_array(name)} is not a scratch(...) array"
            )
        recipe = ("set_memory", (array, memory), {})
        self._ensure_buildable()
        other = self._clone()
        other._scoped_memory = {**self._scoped_memory, name: memory}
        if self._target in _GPU_TARGETS:
            if memory == "local":
                other._check_local_scoped_tags(
                    other._tags, other._iname_origin, text, recipe=None
                )
            other._kernel = _materialize_scoped_temps(
                other._kernel, self._term, other._scoped_memory
            )
            other._code = _materialize_scoped_temps(
                other._code, self._term, other._scoped_memory
            )
        other._steps = (*self._steps, recipe)
        other._step_texts = (*self._step_texts, self._call_text_cached(recipe))
        other._steps_at = (*self._steps_at, _called_at())
        other._history = (*self._history, text)
        if self._target in _GPU_TARGETS:
            other._refresh_scoped_buildability(text, recipe)
        other._bind_exchange(unchanged_order_from=self)
        return other

    def _check_local_scoped_tags(
        self,
        tags: Mapping[str, str],
        iname_origin: Mapping[str, str],
        text: str,
        *,
        recipe: tuple[str, tuple, dict] | None,
    ) -> None:
        """Refuse mapping a ``local`` scratch's scope loop onto work-items ``l.*``."""
        for st in self._term.scoped_temporaries:
            mem = self._scoped_memory.get(st.name, st.memory)
            if mem != "local" or not st.scope:
                continue
            for iname, tag in tags.items():
                if not tag.startswith("l."):
                    continue
                origin = iname_origin.get(iname, iname)
                if origin in st.scope:
                    shown = self._shown_array(st.name)
                    message = (
                        f"{text} illegal: local scratch array {shown} is scoped to "
                        f"{st.scope}, so {self._shown(iname)} cannot be tagged {tag!r} "
                        "(work-items in one work-group share local memory); map the "
                        "scope loop to groups with on_groups(...) or use "
                        "memory='private'"
                    )
                    if recipe is None:
                        raise ValueError(message)
                    raise IllegalCast(
                        message,
                        witness=None,
                        fact=self._fact(
                            "local-scope",
                            f"local scratch {shown} is not shared across work-items "
                            "of its enclosing scope",
                            status="refuted",
                            witness=None,
                            detail=message,
                            step=recipe,
                            reason=message,
                            about=st.name,
                        ),
                    )

    def _refresh_scoped_buildability(
        self, text: str, recipe: tuple[str, tuple, dict]
    ) -> None:
        """Re-evaluate OpenCL buildability for scoped scratch bounds and memory."""
        self._ensure_buildable()
        reason = _scoped_opencl_reason(self._code or self._kernel, self._term)
        if (
            reason is None
            and self._unbuildable
            and "scratch array" in self._unbuildable
        ):
            self._unbuildable = None
            self._unbuildable_step = None
            self._facts = tuple(f for f in self._facts if f.kind != "buildable")
        elif reason is not None and reason != self._unbuildable:
            self._unbuildable = reason
            self._unbuildable_step = text
            self._facts = (
                *(f for f in self._facts if f.kind != "buildable"),
                self._fact(
                    "buildable",
                    f"{self._target} code can be generated for "
                    f"{self._term.name} after {text}",
                    status="refuted",
                    witness=None,
                    detail=reason,
                    step=recipe,
                    oracle="loopy-target",
                    reason=reason,
                ),
            )

    def _condition_wanted(self, condition: str) -> str:
        """Why a string is refused by :meth:`assume`, with it written in handles."""
        from pymbolic import parse

        example = self._a_condition()
        try:
            expr = parse(condition)
            names = {
                var.name
                for var in _variables(expr)
                if var.name in self._term.sizes
            }
            rewritten = substitute(
                expr,
                {name: prim.Variable(self._handles.size_path(name)) for name in names},
            )
            if names:
                example = str(rewritten).replace(" and ", " & ")
        except Exception:  # noqa: BLE001 - the example stands
            pass
        return (
            f"assume() takes a condition of the sizes, written with their handles, "
            f"such as {example}, not the string {condition!r}"
        )

    def _a_condition(self) -> str:
        """A condition of this schedule's sizes, to name in a refusal."""
        sizes = list(self._term.sizes)
        if not sizes:
            return f"{self._handles.name}.n >= 1"
        return f"{self._handles.size_path(sizes[0])} >= 1"

    @property
    def assumptions(self) -> tuple[Any, ...]:
        """What the kernel requires of its sizes, then what :meth:`assume` was told."""
        return self._assumptions

    def realize(
        self, handle: Any, tree: bool = True, *, exactness: str | None = None
    ) -> Schedule:
        """Realize an accumulation or set transcendental exactness: ``realize(spmv..."""
        if exactness is not None and exactness not in ("exact", "reassoc", "approx"):
            raise ValueError(
                f"realize(): exactness must be 'exact', 'reassoc', or 'approx', "
                f"not {exactness!r}"
            )
        kwargs: dict[str, Any] = {"tree": tree}
        if exactness is not None:
            kwargs["exactness"] = exactness
            text = f"realize({handle!r}, tree={tree}, exactness={exactness!r})"
        else:
            text = f"realize({handle!r}, tree={tree})"
        recipe = ("realize", (handle,), kwargs)
        var = self._array(handle, text)
        acc_exactness = self._exactness_of(var)
        if exactness is None and acc_exactness is None:
            raise ValueError(
                f"{text}: {handle!r} is not accumulated by {self._handles.name}"
            )
        floating = self._exactness_of(var, include_integers=False)
        if tree and floating == "exact":
            message = (
                f"{text} illegal: the accumulation into {handle!r} is exact, and a "
                "reduction tree reassociates it; ask for the accumulation at "
                "'reassoc' if the bits may change "
                "(e.g. reduce_sum(..., exactness='reassoc')), or keep the "
                "reduction sequential with tree=False"
            )
            fact = self._fact(
                "exactness",
                f"the accumulation into {handle!r} may be reassociated",
                status="refuted",
                witness=None,
                detail=f"the accumulation into {var} is exact",
                step=recipe,
                reason=message,
                about=var,
            )
            raise IllegalCast(message, witness=None, fact=fact)
        leading: list[Any] = []
        draft = self._draft()
        if tree and floating is not None:
            draft.reassoc.add(var)
        if exactness == "approx":
            from loopty.verify.tolerance import output_class

            current_class = output_class(self._term, var, self._reassoc)
            if current_class == "exact":
                message = (
                    f"{text} illegal: {handle!r} is compared exact, bit for bit, "
                    "and exactness='approx' allows approximate device intrinsics "
                    "(such as native_exp2)"
                )
                fact = self._fact(
                    "exactness",
                    f"{handle!r} may use approximate transcendental intrinsics",
                    status="refuted",
                    witness=None,
                    detail=f"exactness of {var} is exact",
                    step=recipe,
                    reason=message,
                    about=var,
                )
                raise IllegalCast(message, witness=None, fact=fact)
            leading.append(
                self._fact(
                    "exactness",
                    f"{handle!r} lowers transcendental intrinsics at "
                    "exactness='approx' (native_exp2 on OpenCL float32)",
                    status="decided",
                    witness=None,
                    detail=(
                        f"exactness of {var} lowered to approx for hardware "
                        "transcendental intrinsics"
                    ),
                    step=recipe,
                    about=var,
                )
            )
            if self._target in _GPU_TARGETS and draft.kernel is not None:
                from loopty.backends.backend import lower_native_exp2

                ids = self._lowering.insn_ids
                target_stmts = {
                    stmt.id
                    for stmt in self._term.stmts
                    if stmt.assignee.array == var
                }
                walk = self.__dict__.get("_walk")
                if walk is not None and walk.array == var:
                    for state in walk.states:
                        target_stmts.update((*state.start, state.step))
                    if walk.weights_stmt is not None:
                        target_stmts.add(walk.weights_stmt)
                    if walk.rescale_stmt is not None:
                        target_stmts.add(walk.rescale_stmt)
                    target_stmts.update(walk.stmts)
                selected_insns = {
                    ids[sid] for sid in target_stmts if sid in ids
                }
                draft.kernel = lower_native_exp2(
                    draft.kernel, selected_insns, target=self._target
                )
        return self._commit(draft, text, recipe, cast=False, leading=tuple(leading))

    def atomic(self, handle: Any) -> Schedule:
        """Make every update of ``array`` atomic, so two may run at the same time."""
        text = f"atomic({handle!r})"
        recipe = ("atomic", (handle,), {})
        array = self._array(handle, text)
        if array in self._atomic:
            return self
        if array in self._windows and any(
            p.kind == "accumulate" for p in self._windows[array].producers
        ):
            raise ValueError(
                f"{text}: atomic updates require a full array; keep {handle!r} whole"
            )
        updates = [
            stmt
            for stmt in self._term.stmts
            if stmt.assignee.array == array and stmt.exactness is not None
        ]
        name = self._handles.name
        if not updates:
            writers = [
                stmt for stmt in self._term.stmts if stmt.assignee.array == array
            ]
            if not writers:
                raise ValueError(f"{text}: {name} does not write {handle!r}")
            raise ValueError(
                f"{text}: {name} does not update {handle!r}: "
                + "; ".join(
                    _no_update_text(stmt, self._statement_names()) for stmt in writers
                )
                + f". An update adds to the cell it writes a value that reads "
                f"nothing else of {array}, {array}[...] += v, and atomic makes "
                "two such updates safe to run at the same time"
            )
        from loopty.ir.term import commutes

        exact = [stmt.id for stmt in updates if not commutes(stmt, self._term)]
        if exact:
            message = (
                f"{text} illegal: the accumulation into {handle!r} is exact, and "
                "updates that run at the same time are applied in an order the "
                "source did not write, which reassociates it. Use a sort or "
                "update permitting exactness='reassoc' (e.g. Real), or keep "
                "the updates sequential"
            )
            fact = self._fact(
                "exactness",
                f"the accumulation into {handle!r} may be reassociated",
                status="refuted",
                witness=None,
                detail=f"the accumulation into {array} is exact",
                step=recipe,
                reason=message,
                about=array,
            )
            raise IllegalCast(message, witness=None, fact=fact)
        draft = self._draft()
        simd_host = sorted(
            name for name, tag in draft.tags.items() if tag in _HOST_SIMD_TAGS
        )
        if simd_host and draft.target in _C_TARGETS:
            raise ValueError(
                f"{text}: the C target's updates are atomic in one thread only, "
                f"and {', '.join(map(self._shown, simd_host))} runs on the host's "
                "threads or lanes. Run in sequence or update distinct cells"
            )
        draft.atomic.add(array)
        has_c_threads = draft.target in _C_TARGETS and any(
            tag == "threads" for tag in draft.tags.values()
        )
        if draft.target not in _C_TARGETS or has_c_threads:
            ids = {self._lowering.insn_ids[stmt.id] for stmt in updates}
            draft.kernel = _transformed(draft.kernel, _atomic_kernel, array, ids)
            # Two statements that update one cell are ordered by no
            if len(updates) > 1 and draft.kernel is not None:
                draft.kernel = self._ordered_by_dependences(draft)
        return self._commit(draft, text, recipe, cast=False)

    @property
    def atomics(self) -> frozenset[str]:
        """The arrays whose updates :meth:`atomic` made atomic."""
        return self._atomic

    def _exactness_of(self, var: str, *, include_integers: bool = True) -> str | None:
        """The strictest exactness class of any accumulation into ``var``."""
        exclude = frozenset() if include_integers else self._term.integer_accumulations
        classes: list[str] = []
        for stmt in self._term.stmts:
            if stmt.assignee.array != var:
                continue
            reductions = _reductions_of_expr(stmt.expr)
            classes.extend(
                reduction.exactness
                for position, reduction in enumerate(reductions)
                if f"{stmt.id}:{position}" not in exclude
            )
            if not reductions and stmt.kind == "accumulate" and stmt.id not in exclude:
                classes.append(
                    stmt.exactness or _element_exactness(self._term, var)
                )
        known = [name for name in classes if name in _EXACTNESS_ORDER]
        if not known:
            return classes[0] if classes else None
        return min(known, key=_EXACTNESS_ORDER.index)
