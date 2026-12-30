"""Core :class:`Schedule` facade, construction, cloning, and drafting."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.schedule._commit_passes import _ScheduleCommitMixin
from loopty.schedule._compile_passes import _ScheduleCompileMixin
from loopty.schedule._loop_passes import _ScheduleLoopMixin
from loopty.schedule._multistage_passes import _ScheduleMultistageMixin
from loopty.schedule._parallel_passes import _ScheduleParallelMixin
from loopty.schedule._region_passes import _ScheduleRegionMixin
from loopty.schedule._witness_passes import _ScheduleWitnessMixin
from loopty.schedule.buildable import (
    _materialize_scoped_temps,
    _scoped_opencl_reason,
    data_dependent_inames,
)
from loopty.schedule.helpers import (
    _author_namespace,
    _called_at,
    _replaying,
    _WorkgroupPlan,
)
from loopty.schedule.nest import nest_of
from loopty.schedule.records import (
    _GPU_TARGETS,
    Step,
    Window,
    _Draft,
    _first_loops,
    _names_index,
    _normalize_target_name,
    _reduction_nesting_of,
    _term_of,
    definition_of,
)
from loopty.schedule.schedule._backend import (
    _FORCE_LOOPY_CTX,
    build_cache,
)
from loopty.schedule.schedule.assumptions import _ScheduleAssumptionsMixin
from loopty.schedule.schedule.introspection import _ScheduleIntrospectionMixin
from loopty.schedule.schedule.lowering import _ScheduleLoweringMixin
from loopty.schedule.storage_ops import _ScheduleStorageMixin
from loopty.schedule.term_ops import _ScheduleTermMixin
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl

    from loopty.ir.term import Term
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")


def _plain(expr: Any) -> Any:
    from loopty.schedule.records import _plain_expr

    return _plain_expr(expr)


@declining_methods
class Schedule(
    _ScheduleLoweringMixin,
    _ScheduleIntrospectionMixin,
    _ScheduleAssumptionsMixin,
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
    """Checked, immutable tiling, memory, and target planner for a ``@kernel``.

    When to use / Gotchas:
        - Keep one untiled mathematical ``@kernel`` and express every machine
          decision (tiling, tail peeling, vectorization, batching, epilogues,
          precision, FTZ, OpenMP, CPU/GPU/Wasm targeting) on ``Schedule``.
        - Every transform returns a **new** ``Schedule`` and checks legality
          with ISL (refusing invalid reorderings with :class:`IllegalCast`,
          :class:`FusionError`, :class:`IllegalStreaming`, or
          :class:`PrecisionBudgetError`).
        - Start from checked presets (``preset="cpu_fast" | "cpu_ragged_csr" |
          "cpu_tensor_sweep" | "cpu_recurrence" | "gpu_opencl" | "gpu_cuda" |
          "aot_native" | "aot_wasm"``) or compose explicit transforms.

    Example::

        sched = (
            Schedule(matmul, target="c")
            .tile(matmul.i, matmul.j, 16, 16, tail="peel")
            .parallelize(matmul.i.outer)
        )
        fast = sched.compile_c()

    Evidence:
        ``ISL-decided`` legality on every transform; ``readback-checked`` on
        compiled C99 (``fp_relaxed`` added if :meth:`with_ftz` is enabled).
    """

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
        origin_schedule: Schedule | None = None,
        waivers: dict[str, str] | None = None,
    ) -> Schedule:
        """Construct an LIR-backed unified ``Schedule`` (zero ``loopy``)."""
        inst = object.__new__(cls)
        inst._pipeline = None
        inst._lir_schedule = lir_schedule
        inst._origin_schedule = origin_schedule
        inst._source = lir_schedule.kernel if source is None else source
        inst._first_source = inst._source
        inst._target = _normalize_target_name(target)
        inst._raw_target = target
        inst._strict_soundness = (
            None if strict_soundness is None else bool(strict_soundness)
        )
        inst._preset_report = lir_schedule.preset
        inst._waivers = dict(waivers) if waivers else {}
        inst._ftz_mode = getattr(lir_schedule, "_ftz_mode", "off")
        inst._ftz_enabled = bool(getattr(lir_schedule, "_ftz_enabled", False))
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
                self._origin_schedule = getattr(kernel, "_origin_schedule", None)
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
                self._ftz_mode = getattr(kernel, "_ftz_mode", "off")
                self._ftz_enabled = bool(getattr(kernel, "_ftz_enabled", False))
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
            self._origin_schedule = None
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
            self._origin_schedule = None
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
            self._origin_schedule = None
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
        self._ftz_mode: str = "off"
        self._ftz_enabled: bool = False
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
        out._ftz_mode = getattr(schedule, "_ftz_mode", "off")
        out._ftz_enabled = bool(getattr(schedule, "_ftz_enabled", False))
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

    @property
    def ftz_mode(self) -> str:
        """Configured MXCSR FTZ+DAZ mode (``'on'``, ``'off'``, or ``'auto'``)."""
        if getattr(self, "_lir_schedule", None) is not None:
            return self._lir_schedule.ftz_mode
        return str(self.__dict__.get("_ftz_mode", "off"))

    @property
    def ftz_enabled(self) -> bool:
        """Whether scoped MXCSR FTZ+DAZ lowering is active on this schedule."""
        if getattr(self, "_lir_schedule", None) is not None:
            return bool(self._lir_schedule.ftz_enabled)
        return bool(self.__dict__.get("_ftz_enabled", False))

    def with_ftz(
        self,
        mode: str = "on",
        *,
        float_cert: Any = None,
    ) -> Schedule:
        """Enable or disable scoped x86 MXCSR FTZ+DAZ subnormal flushing.

        When to use / Gotchas:
            - Use ``mode="on"`` or ``mode="auto"`` on x86 workloads where tiny
              decaying tails (e.g. stencils, exponentials, FP32 recurrences)
              trigger 10-100x microcode subnormal stalls.
            - Default ``mode="off"`` preserves strict IEEE-754 subnormals.
              ``mode="auto"`` activates on narrow floats (``float32`` /
              ``complex64``) or when a ``lanky`` ``FloatFormatCert`` flags
              subnormal risk.
            - Scoped: generated C99 saves MXCSR on entry and always restores it
              on exit so caller FP state is never leaked.

        Example::

            fast = Schedule(decay_step, target="c").with_ftz("on").compile_c()

        Evidence:
            ``fp_relaxed`` (subnormal inputs/outputs flush to zero inside the
            kernel body; ``readback-checked`` on emitted C99).
        """
        from loopty.ir.lir._ftz_c import normalize_ftz_mode, resolve_ftz_enabled

        if getattr(self, "_lir_schedule", None) is not None:
            nxt_lir = self._lir_schedule.with_ftz(mode, float_cert=float_cert)
            return Schedule._from_lir_schedule(
                nxt_lir,
                source=self._source,
                target=self._target,
                strict_soundness=self._strict_soundness,
            )

        norm = normalize_ftz_mode(mode)
        dtypes: list[Any] = []
        term_obj = self.__dict__.get("_term")
        if term_obj is not None:
            for _pname, ptyp in getattr(term_obj, "params", ()):
                dt = getattr(ptyp, "dtype", ptyp)
                dtypes.append(dt)
        enabled = resolve_ftz_enabled(norm, dtypes, float_cert=float_cert)
        other = self._clone()
        other._ftz_mode = norm
        other._ftz_enabled = enabled
        return other

