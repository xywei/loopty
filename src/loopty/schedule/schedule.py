"""Schedules: loop transformations as casts, checked one at a time."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import re
import threading
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pymbolic.primitives as prim
from lanky.ledger import fact_id
from pymbolic.mapper.substitutor import substitute

from loopty import _lazy_module
from loopty.backends import build_cache
from loopty.ir.description import describe, map_text_of
from loopty.ir.handles import (
    Array,
    Condition,
    Handle,
    Kept,
    Loop,
    LoopExpression,
    SizeExpression,
    _Several,
    statement_names,
)
from loopty.ir.source import Named, instances_text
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
from loopty.schedule.helpers import (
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
    _computed_in,  # noqa: F401
    _dim_names,
    _element_exactness,
    _is_cpu_device,
    _joined,
    _key,
    _no_update_text,
    _not_pointwise,  # noqa: F401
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
from loopty.schedule.private_axes import (
    _collapse_private_hw_axes as _collapse_private_hw_axes,
)
from loopty.schedule.private_axes import (
    _linear_terms as _linear_terms,
)
from loopty.schedule.private_axes import (
    _shrink_private_local_axes as _shrink_private_local_axes,
)
from loopty.schedule.private_axes import (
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
    _keep_text,
    _loopy_tag,
    _MadeLoops,
    _names_index,
    _one_first_cell,
    _part,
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
from loopty.schedule.space import (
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
from loopty.schedule.transforms import (
    _check_factor,
    _prepare_opencl_local,
    _stepped,
)
from loopty.schedule.transforms import (
    _common_strides as _common_strides,
)
from loopty.schedule.transforms import (
    _counted as _counted,
)
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl
    import loopy as lp

    from loopty.backends.compiled import Compiled
    from loopty.backends.lower import Lowering
    from loopty.ir.term import Stmt, Term
    from loopty.verify import oracle as isl_oracle
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    lp: Any = _lazy_module("loopy", globals(), "lp")
    isl_oracle: Any = _lazy_module("loopty.verify.oracle", globals(), "isl_oracle")

_lower: Any = _lazy_module("loopty.backends.lower", globals(), "_lower")


def _plain(expr: Any) -> Any:
    return _lower._plain(expr)


def _obligations_isl_only(reason: str) -> Any:
    from loopty.verify.obligations import IslOnly

    return IslOnly(reason)


__all__ = [
    "IllegalCast",
    "Schedule",
    "UnbuildableSchedule",
    "definition_of",
    "parallel_tag",
]

_SCHEDULE_LAUNCH_LOCK = threading.RLock()


@declining_methods
class Schedule(_ScheduleStorageMixin, _ScheduleTermMixin):
    """A kernel plus the transformations applied to it, each one checked."""

    def __init__(
        self,
        kernel: Any,
        target: str | None = None,
        sizes: dict[str, int] | None = None,
        *,
        _layouts: dict[str, str] | None = None,
        _term: Term | None = None,
        _names_from: Any = None,
        _parent_source: Any = None,
    ) -> None:
        if isinstance(kernel, Schedule):
            self._start_from(kernel, target, sizes)
            self._author_namespace = _author_namespace()
            return
        if target is None:
            target = "c"
        self._source = kernel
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
        self._traced = _term_of(kernel)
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
        self._target = _lower.normalize_target_name(target)
        self._sizes = dict(sizes or {})
        #: The layout of each array over a domain that is not boxed; only
        self._layouts = dict(_layouts or {})
        # The lowering, the dependences and their cross-check are a function
        entry = build_cache.key(self._term, target, self._layouts)
        kept = build_cache.read(entry, self._term) if entry is not None else None
        #: Whether the lowering, dependences and cross-check were read back
        self._cached = kept is not None
        self._lowering: Lowering = (
            kept["lowering"]
            if kept is not None
            else _lower.lower_generic(self._term, target, self._layouts)
        )
        self._kernel = self._lowering.kernel
        #: The kernel code is generated from: :attr:`_kernel`, which the steps
        self._code = self._kernel
        self._code_origin = self._code
        self._strides: dict[str, str] = {}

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
        reduction_inames = self._lowering.reduction_inames
        for stmt in self._term.stmts:
            nesting = _lower._reduction_nesting(stmt.expr)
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
            sum_statements=dict(self._lowering.sum_statements),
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
    def kernel(self) -> Any:
        """The loopy kernel as transformed so far, the one code is made from."""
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

    def compiled(
        self,
        queue: Any = None,
        *,
        static_inputs: Any = (),
        checking_once: Any = (),
        auto_check_once: bool = False,
    ) -> Compiled | Any:
        """The schedule built once, as a call on arrays where they are.

        ``static_inputs`` accepts parameter name(s), ``True``, or ``"auto"`` to
        declare static index/offset arrays once at compile time (weakref-backed
        ``checking_once`` per live buffer). ``auto_check_once=True`` enables
        automatic weakref memoization for all read-only checked inputs.
        """
        from loopty.backends.compiled import (
            AdaptiveCompiled,
            Compiled,
            PolymorphicCompiled,
            _apply_static_inputs,
        )

        if self._target == "wasm":
            raise NotImplementedError(
                f"{self._handles.name} is scheduled for WebAssembly, and compiled() "
                "builds for this process. compile_wasm(schedule) builds the module, "
                "and WasmCompiled(schedule) is a call on arrays that runs it; both "
                "are in loopty.backends.wasm. schedule.retarget('c').compiled() "
                "runs the kernel on the host"
            )
        if self._target == "cuda":
            from loopty.backends.cuda import compiled as cuda_compiled
            from loopty.backends.executor import _resolve
            from loopty.verify.decided import basis_of

            self.require_buildable()
            device_ord = queue if isinstance(queue, int) else 0
            _, unit, _, _ = _resolve(self, running=False)
            inner: Any = cuda_compiled(unit, device=device_ord)
            inner.basis = basis_of(self)
        elif (
            self._target == "c"
            and queue is None
            and not static_inputs
            and not checking_once
            and not auto_check_once
            and self.__dict__.get("_precision_runtime") is None
            and not self.__dict__.get("_symmetry_guards")
            and self._resolve_c_ozaki_lowering() is not None
        ):
            from loopty.backends.c_isa_simd import compile_c_ozaki_fp64_gemm

            return compile_c_ozaki_fp64_gemm(
                lowering=self._resolve_c_ozaki_lowering()
            )
        elif getattr(self._source, "is_generic", False):
            inner = PolymorphicCompiled(self, queue)
        elif self._workgroup_plan is not None and self._target == "opencl":
            inner = AdaptiveCompiled(self, queue)
        else:
            inner = Compiled(self, queue)
        inner = _apply_static_inputs(
            inner,
            static_inputs=static_inputs,
            checking_once=checking_once,
            auto_check_once=auto_check_once,
        )
        prec_rt = self.__dict__.get("_precision_runtime")
        if prec_rt is not None:
            from loopty.verify.precision import MixedPrecisionCompiled

            mp_meta, per_array_specs = prec_rt
            inner = MixedPrecisionCompiled(
                mp_meta, inner, queue=queue, per_array_specs=per_array_specs
            )
        sym_guards = self.__dict__.get("_symmetry_guards")
        if sym_guards:
            from loopty.schedule.algebraic import SymmetryGuardedCompiled

            inner = SymmetryGuardedCompiled(
                inner, sym_guards, tuple(self._term.param_names)
            )
        from loopty.schedule.split_complex import taking_arguments

        return taking_arguments(inner, self)

    def compile(
        self,
        queue: Any = None,
        *,
        static_inputs: Any = (),
        checking_once: Any = (),
        auto_check_once: bool = False,
    ) -> Compiled | Any:
        """Alias for :meth:`compiled` supporting ``static_inputs`` and auto-check."""
        return self.compiled(
            queue,
            static_inputs=static_inputs,
            checking_once=checking_once,
            auto_check_once=auto_check_once,
        )

    def _resolve_c_ozaki_lowering(self) -> Any:
        """Lazily detect verified Ozaki INT8-VNNI FP64 GEMM lowering if eligible."""
        if self.__dict__.get("_disable_ozaki_vnni", False):
            return None
        if self.__dict__.get("_step_texts"):
            return None
        if "_c_ozaki_lowering_cached" in self.__dict__:
            return self.__dict__["_c_ozaki_lowering_cached"]
        origin = getattr(self._source, "_origin", None)
        origin_term = getattr(origin, "term", None) if origin is not None else None
        from loopty.backends.c_isa_simd import detect_c_ozaki_sliced_term

        low = detect_c_ozaki_sliced_term(self._term, origin_term=origin_term)
        self.__dict__["_c_ozaki_lowering_cached"] = low
        return low

    def compile_c(
        self,
        *,
        native: bool | None = True,
        openmp: bool = True,
        contract: bool | None = None,
        opt_level: int = 3,
        fast_math: bool | None = None,
        math_policy: Any = None,
        checking_once: Any = True,
        check_contract: bool = True,
        strided: bool | Sequence[str] = False,
        extra_flags: Sequence[str] = (),
        explicit_cc: str | None = None,
    ) -> Any:
        """Compile this schedule into a zero-copy native host C shared library.

        Mirrors :meth:`~loopty.pipeline.Pipeline.compile_c` and
        :meth:`~loopty.schedule.guards.DispatchSchedule.compile_c`, delegating to
        :func:`loopty.backends.native_c.compile_native_c` (or automatically to
        the verified AVX-512 VNNI / AVX2 / ARM64 SDOT Ozaki backend for
        ``ozaki_slice(..., slice_dtype="int8")`` FP64 GEMM schedules).
        """
        if strided is False:
            c_ozaki = self._resolve_c_ozaki_lowering()
            if c_ozaki is not None:
                from loopty.backends.c_isa_simd import compile_c_ozaki_fp64_gemm

                return compile_c_ozaki_fp64_gemm(
                    lowering=c_ozaki,
                    native=True if native is None else bool(native),
                    openmp=openmp,
                    extra_flags=extra_flags,
                )
        from loopty.backends.native_c import compile_native_c
        from loopty.schedule.split_complex import taking_arguments

        compiled = compile_native_c(
            self,
            native=native,
            openmp=openmp,
            contract=contract,
            opt_level=opt_level,
            fast_math=fast_math,
            math_policy=math_policy,
            checking_once=checking_once,
            check_contract=check_contract,
            strided=strided,
            extra_flags=extra_flags,
            explicit_cc=explicit_cc,
        )
        return taking_arguments(compiled, self)

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        checking_once: Any = (),
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Compile (cached weakly per OpenCL context) and enqueue directly."""
        from loopty.backends.compiled import _inner_context, _normalize_checking_once

        once_key = _normalize_checking_once(checking_once)
        if self._target != "opencl":
            if queue is not None:
                raise TypeError(
                    f"{self!r} is a C schedule and runs on the host; pass "
                    "queue=None or retarget('opencl') before launch(queue, ...)"
                )
            with _SCHEDULE_LAUNCH_LOCK:
                by_once = self.__dict__.get("_host_launch_cache")
                if by_once is None:
                    by_once = {}
                    self._host_launch_cache = by_once
                compiled = by_once.get(once_key)
                if compiled is None:
                    base = by_once.get(())
                    if base is None:
                        base = self.compiled()
                        by_once[()] = base
                    if once_key == ():
                        compiled = base
                    elif once_key is True:
                        compiled = base.checking_once()
                    else:
                        compiled = base.checking_once(*once_key)
                    by_once[once_key] = compiled
            return compiled.launch(
                None, *args, wait_for=wait_for, auto_events=auto_events, **kwargs
            )

        if not (hasattr(queue, "context") and hasattr(queue, "device")):
            raise TypeError(
                f"{self!r}.launch() expects a pyopencl.CommandQueue, "
                f"got {type(queue).__name__}"
            )
        ctx = queue.context
        with _SCHEDULE_LAUNCH_LOCK:
            cache = self.__dict__.get("_launch_cache")
            if cache is None:
                cache = weakref.WeakKeyDictionary()
                self._launch_cache = cache
            by_once = cache.get(ctx)
            if by_once is None:
                by_once = {}
                cache[ctx] = by_once
            compiled = by_once.get(once_key)
            if compiled is None:
                base = by_once.get(())
                if base is None:
                    base = self.compiled(_inner_context(ctx))
                    by_once[()] = base
                if once_key == ():
                    compiled = base
                elif once_key is True:
                    compiled = base.checking_once()
                else:
                    compiled = base.checking_once(*once_key)
                by_once[once_key] = compiled
        return compiled.launch(
            queue, *args, wait_for=wait_for, auto_events=auto_events, **kwargs
        )

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> Schedule:
        """Replay this schedule onto a specialized source kernel or program."""
        source = self._first_source
        if not hasattr(source, "specialize"):
            raise TypeError(
                f"{self!r}: its source ({type(source).__name__}) "
                "cannot be specialized"
            )
        specialized_source = source.specialize(mapping, **bindings)
        if specialized_source is source:
            return self
        if self._workgroup_plan is not None:
            plan = self._workgroup_plan
            base_spec = plan.base.specialize(mapping, **bindings)
            loops_arg = plan.loops if len(plan.loops) > 1 else plan.loops[0]
            out = base_spec.parallel_for(
                loops_arg,
                device=plan.device if plan.device is not None else "auto",
                prefer_inner=plan.prefer_inner,
                fallback=plan.fallback,
            )
            if self._examples is not None:
                out = out.example(**self._examples)
            return out
        out = Schedule(
            specialized_source,
            target=self._target,
            sizes=dict(self._sizes),
            _layouts=dict(self._layouts) if self._layouts else None,
        )
        out._made_at = self._made_at
        out = _replaying(out, self._steps, self._steps_at)
        if self._examples is not None:
            out = out.example(**self._examples)
        return out

    def __getitem__(self, item: Any) -> Schedule:
        """Positional ``DType`` specialization: ``sched[np.complex128]``."""
        if not hasattr(self._source, "unbound_type_params"):
            raise TypeError(
                f"{self!r}: its source ({type(self._source).__name__}) "
                "has no DType parameters"
            )
        items = item if isinstance(item, tuple) else (item,)
        unbound = self._source.unbound_type_params
        if not unbound:
            raise TypeError(f"{self!r} has no unbound DType parameters to specialize")
        if len(items) > len(unbound):
            names = ", ".join(dt.name for dt in unbound)
            raise TypeError(
                f"{self!r} takes at most {len(unbound)} DType binding(s) "
                f"({names}), got {len(items)}"
            )
        return self.specialize(
            {dt: val for dt, val in zip(unbound, items, strict=False)}
        )

    def parallel_for(
        self,
        loops: Any,
        *,
        device: Any = None,
        local_size: int | Sequence[int] | None = None,
        prefer_inner: bool = True,
        fallback: str = "shrink",
    ) -> Schedule:
        """Schedule one loop or a 2D ``(outer, inner)`` pair for OpenCL work-groups."""
        if fallback not in ("shrink", "error"):
            raise ValueError(
                f"fallback must be 'shrink' or 'error', got {fallback!r}"
            )
        if isinstance(device, str):
            low = device.lower()
            if low not in ("auto", "cpu", "gpu"):
                raise ValueError(
                    f"device string must be 'auto', 'cpu', or 'gpu', got {device!r}"
                )
            device = low
        if isinstance(loops, Sequence) and not isinstance(loops, str | bytes | Handle):
            loop_tuple = tuple(loops)
            if len(loop_tuple) == 0:
                raise ValueError("parallel_for() requires at least one loop")
            if len(loop_tuple) > 2:
                raise ValueError(
                    f"parallel_for() supports 1 or 2 loops, got {len(loop_tuple)}"
                )
        else:
            loop_tuple = (loops,)

        resolved_device = _resolve_device_object(device)
        is_cpu = _is_cpu_device(device)

        if len(loop_tuple) == 1:
            (loop,) = loop_tuple
            ls_1d: int | None
            if local_size is None:
                ls_1d = None
            elif isinstance(local_size, Sequence) and not isinstance(
                local_size, str | bytes
            ):
                if len(local_size) != 1:
                    raise ValueError(
                        "local_size for a 1D parallel_for must be a positive "
                        f"integer or 1-tuple, got {local_size!r}"
                    )
                val = local_size[0]
                if not isinstance(val, int) or isinstance(val, bool) or val < 1:
                    raise ValueError(
                        f"local_size must be a positive integer, got {local_size!r}"
                    )
                ls_1d = val
            elif (
                isinstance(local_size, int)
                and not isinstance(local_size, bool)
                and local_size >= 1
            ):
                ls_1d = local_size
            else:
                raise ValueError(
                    f"local_size must be a positive integer, got {local_size!r}"
                )

            if device == "auto" and ls_1d is None:
                probe = self.on_groups(loop)
                out = probe._clone()
                out._workgroup_plan = _WorkgroupPlan(
                    base=self,
                    loops=(loop,),
                    prefer_inner=prefer_inner,
                    fallback=fallback,
                    device="auto",
                )
                return out

            if ls_1d is not None:
                wg = ls_1d
            elif device == "gpu":
                wg = 64
            elif is_cpu or resolved_device is None:
                wg = 1
            else:
                wg = 64
            if resolved_device is not None and wg > 1:
                max_wg = getattr(resolved_device, "max_work_group_size", None)
                if isinstance(max_wg, int) and max_wg >= 1 and wg > max_wg:
                    wg = _prev_pow2(max_wg)
            if wg <= 1:
                return self.on_groups(loop)
            return self.split(loop, wg).on_groups(loop.outer).on_items(loop.inner)

        # 2D multi-axis parallel_for((outer, inner), ...)
        outer, inner = loop_tuple
        outer_iname = self._loop(outer, f"parallel_for(({outer!r}, {inner!r}))")
        inner_iname = self._loop(inner, f"parallel_for(({outer!r}, {inner!r}))")
        if outer_iname == inner_iname:
            raise ValueError(
                f"parallel_for(({outer!r}, {inner!r})) requires two distinct loops"
            )

        def _probe_2d() -> Schedule:
            if prefer_inner:
                return self.on_groups(inner, axis=0).on_groups(outer, axis=1)
            return self.on_groups(outer, axis=0).on_groups(inner, axis=1)

        if local_size is not None:
            if (
                isinstance(local_size, int)
                and not isinstance(local_size, bool)
                and local_size == 1
            ):
                out_wg, in_wg = 1, 1
            elif (
                isinstance(local_size, Sequence)
                and not isinstance(local_size, str | bytes)
                and len(local_size) == 2
                and all(
                    isinstance(v, int) and not isinstance(v, bool) and v >= 1
                    for v in local_size
                )
            ):
                # Convention: local_size matches loops order = (outer_wg, inner_wg)
                out_wg, in_wg = int(local_size[0]), int(local_size[1])
            else:
                raise ValueError(
                    "for 2D parallel_for((outer, inner), ...), local_size must be "
                    "a (outer_wg, inner_wg) pair of positive integers, 1, or None; "
                    f"got {local_size!r}"
                )
            tile = _clamp_2d_tile(
                (in_wg, out_wg), resolved_device, prefer_inner=prefer_inner
            )
            if tile[0] <= 1:
                # Verify independence of BOTH outer and inner eagerly via isl
                # even though the concrete schedule keeps inner sequential.
                _probe_2d()
            return _apply_wg_tile(
                self, (outer, inner), tile, prefer_inner=prefer_inner
            )

        # local_size is None: eagerly check independence of BOTH loops via isl.
        probe = _probe_2d()
        if is_cpu:
            return self.on_groups(outer)

        out = probe._clone()
        out._workgroup_plan = _WorkgroupPlan(
            base=self,
            loops=(outer, inner),
            prefer_inner=prefer_inner,
            fallback=fallback,
            device=device,
        )
        return out

    def parallel_reduce(
        self,
        loop: Any,
        width: int | None = None,
        axis: int = 0,
        device: Any = None,
    ) -> Schedule:
        """Reduce ``loop`` in parallel across a GPU work-group in ``__local`` memory."""
        from loopty.backends.backend import ParallelReduceRequest, lower_parallel_reduce

        axis_num = _axis(axis, "parallel_reduce", loop)
        prelim_text = f"parallel_reduce({loop!r})"
        resolved_width = _resolve_parallel_reduce_width(
            width, device, self._target, prelim_text
        )
        kwargs: dict[str, Any] = {"width": resolved_width}
        if axis_num:
            kwargs["axis"] = axis_num
        recipe = ("parallel_reduce", (loop,), kwargs)
        text = _call_text(recipe)

        iname = self._loop(loop, text)
        if iname not in self._reductions:
            raise ValueError(
                f"{text}: {self._shown(iname)} is not a reduction binder of "
                f"{self._handles.name}"
            )
        self._refuse_tagged(
            (iname,), text, "call parallel_reduce before tagging the binder"
        )
        key = self._reductions[iname]
        if key in self._nested_in:
            raise ValueError(
                f"{text}: {self._shown(iname)} belongs to a nested reduction; "
                "apply parallel_reduce to an outer reduction binder instead"
            )
        stmt_id, pos_str = key.rsplit(":", 1)
        pos = int(pos_str)
        stmt = next((s for s in self._term.stmts if s.id == stmt_id), None)
        if stmt is not None:
            nesting = _lower._reduction_nesting(stmt.expr)
            if pos < len(nesting):
                red_op = nesting[pos][0].op
                if red_op != "sum":
                    raise ValueError(
                        f"{text}: parallel_reduce supports reduce_sum only, "
                        f"not reduce_{red_op}"
                    )

        if resolved_width == 1:
            return self

        accumulated, exactness = self._reduction_info[key]
        is_integer = key in self._term.integer_accumulations
        shown_arr = self._shown_array(accumulated)
        if not is_integer and exactness == "exact":
            message = (
                f"{text} illegal: it would partition the accumulation into "
                f"{shown_arr} across {resolved_width} work items and sum them "
                "in a reduction tree, which reassociates an exact reduction"
            )
            fact = self._fact(
                "exactness",
                f"the accumulation into {shown_arr} may be reassociated",
                status="refuted",
                witness=None,
                detail=f"the accumulation into {accumulated} is exact",
                step=recipe,
                reason=message,
                about=accumulated,
            )
            raise IllegalCast(message, witness=None, fact=fact)

        draft = self._draft()
        if is_integer:
            exact_fact = self._fact(
                "exactness",
                f"the integer accumulation into {shown_arr} is partitioned "
                f"across {resolved_width} lanes (j = {resolved_width}*k + tid) "
                f"and summed in a halving tree by {text}, which is bitwise exact",
                status="decided",
                witness=None,
                detail=(
                    f"strided partition identity j = {resolved_width}*k + tid "
                    f"(0 <= tid < {resolved_width}) with power-of-two halving "
                    f"tree is exact for fixed-width integer addition into "
                    f"{accumulated}"
                ),
                step=recipe,
                about=accumulated,
            )
        else:
            draft.reassoc.add(accumulated)
            exact_fact = self._fact(
                "exactness",
                f"the accumulation into {shown_arr} is reassociated by {text}, "
                "so its result is compared at 'reassoc'",
                status="decided",
                witness=None,
                detail=(
                    f"strided partition identity j = {resolved_width}*k + tid "
                    f"(0 <= tid < {resolved_width}) with power-of-two halving "
                    f"tree; exactness of {accumulated} lowered to reassoc"
                ),
                step=recipe,
                about=accumulated,
            )

        existing_lane = draft.parallel_reduce_lanes.get((stmt_id, axis_num))
        reuse_tid: str | None = None
        if existing_lane is not None:
            existing_tid, existing_width = existing_lane
            if existing_width != resolved_width:
                raise ValueError(
                    f"{text}: statement already uses local axis l.{axis_num} "
                    f"for parallel_reduce with width={existing_width}, not "
                    f"{resolved_width}"
                )
            reuse_tid = existing_tid

        if draft.kernel is not None:
            try:
                result = lower_parallel_reduce(
                    ParallelReduceRequest(
                        kernel=draft.kernel,
                        iname=iname,
                        width=resolved_width,
                        axis=axis_num,
                        reuse_tid=reuse_tid,
                        row_length_inits=self._lowering.row_length_inits,
                        warp_shuffle=(self._target == "cuda" and axis_num == 0),
                    )
                )
            except ValueError as exc:
                raise ValueError(f"{text}: {exc}") from exc
            tid = result.tid_iname
            bk = result.counter_iname
            draft.kernel = result.kernel
            if result.partial_name:
                draft.parallel_reduce_temps.append(result.partial_name)
        else:
            tid = reuse_tid or f"{iname}_tid"
            bk = f"{iname}_k"

        draft.children[iname] = (bk, tid)
        draft.reductions.pop(iname)
        draft.reductions[bk] = key
        position = draft.sums[key].index(iname)
        draft.sums[key] = (
            *draft.sums[key][:position],
            bk,
            *draft.sums[key][position + 1 :],
        )
        if iname in draft.outside:
            draft.outside[bk] = draft.outside.pop(iname)
        if iname in draft.data_dependent:
            draft.data_dependent.discard(iname)
            draft.data_dependent.add(bk)
        draft.tags[tid] = f"l.{axis_num}"
        draft.parallel_reduce_axes.setdefault(stmt_id, set()).add(f"l.{axis_num}")
        draft.parallel_reduce_lanes[(stmt_id, axis_num)] = (tid, resolved_width)
        return self._commit(draft, text, recipe, leading=(exact_fact,), cast=False)

    def mma_tile(
        self,
        handle: Any,
        *,
        m: int | None = None,
        n: int | None = None,
        k: int | None = None,
        dtype: Any = "float16",
        trans_b: bool = False,
        level: str = "wmma",
        warps: int | None = None,
        stages: int = 2,
    ) -> Schedule:
        """Lower a checked matrix-multiply contraction onto CUDA Tensor Cores."""
        from loopty.schedule.mma import apply_mma_tile as _apply_mma_tile

        return _apply_mma_tile(
            self,
            handle,
            m=m,
            n=n,
            k=k,
            dtype=dtype,
            trans_b=trans_b,
            level=level,
            warps=warps,
            stages=stages,
        )

    def use_tensor_core(self, output: Any, *, isa: str = "avx512_vnni") -> Schedule:
        """Compute a sum of products of bytes with the processor's own instruction.

        ``output`` is the array of ``c[i, j] = reduce_sum((np.int32(0) + a[i, r]) *
        (np.int32(0) + b[j, r]) for r in ...)``, with ``a`` and ``b`` in ``int8`` or
        ``uint8``. ``isa="avx512_vnni"`` takes 64 products at a time with ``vpdpbusd``.
        The result is the same to the last bit, also where the sum wraps. A processor
        without the instruction runs the plain loop. A kernel that means something else
        than the instruction computes is refused, and the message says what differs.
        """
        from loopty.schedule.tensor_core import apply_use_tensor_core

        return apply_use_tensor_core(self, output, isa=isa)

    def swizzle_local(
        self,
        array: Any,
        *,
        bits: int = 3,
        base: int = 3,
        shift: int = 3,
        cols: int | None = None,
        elem_bytes: int | None = None,
    ) -> Schedule:
        """Attach a checked CuTe-style XOR shared-memory swizzle layout to ``array``."""
        from loopty.backends.cuda.swizzle import SwizzleLayout, swizzle_cuda_preamble

        recipe_kw: dict[str, Any] = {"bits": bits, "base": base, "shift": shift}
        if cols is not None:
            recipe_kw["cols"] = cols
        if elem_bytes is not None:
            recipe_kw["elem_bytes"] = elem_bytes
        recipe = ("swizzle_local", (array,), recipe_kw)
        text = _call_text(recipe)

        if isinstance(array, str) and array in self._windows:
            arr_name = array
        else:
            arr_name = self._array(array, text)

        inferred_bytes = elem_bytes
        if inferred_bytes is None:
            arr_type = self._term.array_types.get(arr_name)
            if arr_type is not None:
                dt = getattr(arr_type, "dtype", None)
                if dt is not None and hasattr(dt, "itemsize"):
                    inferred_bytes = int(dt.itemsize)
                elif dt is not None:
                    try:
                        inferred_bytes = int(np.dtype(dt).itemsize)
                    except TypeError:
                        inferred_bytes = None
            if inferred_bytes is None:
                inferred_bytes = 2

        eff_cols = cols if cols is not None else (1 << (base + bits))
        layout = SwizzleLayout(
            bits=bits,
            base=base,
            shift=shift,
            cols=eff_cols,
            elem_bytes=inferred_bytes,
        )
        check_rows = max(8, 1 << bits)
        if not layout.check_bijection(check_rows):
            msg = (
                f"{text} illegal: Swizzle<{bits}, {base}, {shift}> is not a "
                f"bijection on {check_rows}x{eff_cols}"
            )
            raise IllegalCast(
                msg,
                witness=None,
                fact=self._fact(
                    "swizzle-layout",
                    f"{self._shown_array(arr_name)} swizzle is bijective",
                    status="refuted",
                    witness=None,
                    detail=msg,
                    step=recipe,
                    reason=msg,
                    about=arr_name,
                ),
            )
        bank_report = layout.check_bank_conflicts(rows=check_rows)
        if bits > 0 and not bank_report["conflict_free"]:
            msg = (
                f"{text} illegal: loopty.backends.cuda.hw_layout "
                f"refuted Swizzle<{bits}, "
                f"{base}, {shift}> on cols={eff_cols} (elem_bytes={inferred_bytes}) "
                f"with bank conflicts (row_ways={bank_report['row_ways']}, "
                f"col_ways={bank_report['col_ways']})"
            )
            raise IllegalCast(
                msg,
                witness=bank_report,
                fact=self._fact(
                    "swizzle-layout",
                    f"{self._shown_array(arr_name)} swizzle is 32-bank conflict-free",
                    status="refuted",
                    witness=bank_report,
                    detail=msg,
                    step=recipe,
                    reason=msg,
                    about=arr_name,
                ),
            )

        other = self._clone()
        existing_swz = dict(self.__dict__.get("_swizzle_layouts", {}))
        existing_swz[arr_name] = layout
        other._swizzle_layouts = existing_swz
        if self._target == "cuda" and other._kernel is not None:
            pre = swizzle_cuda_preamble(layout)
            for attr in ("_kernel", "_code"):
                unit = getattr(other, attr, None)
                if unit is not None and hasattr(unit, "default_entrypoint"):
                    e = unit.default_entrypoint
                    pres = list(e.preambles)
                    if not any(tag == pre[0] for tag, _ in pres):
                        pres.append(pre)
                        setattr(
                            other, attr, unit.with_kernel(e.copy(preambles=tuple(pres)))
                        )
        fact = self._fact(
            "swizzle-layout",
            f"{self._shown_array(arr_name)} uses verified Swizzle<{bits}, {base}, "
            f"{shift}> (cols={eff_cols}, elem_bytes={inferred_bytes}, "
            f"row_ways={bank_report['row_ways']}, col_ways={bank_report['col_ways']})",
            status="decided",
            witness=None,
            detail=(
                f"bijection=True, conflict_free={bank_report['conflict_free']}, "
                f"hw_layout_max_ways={bank_report['max_ways']}"
            ),
            step=recipe,
            oracle="loopty.backends.cuda.hw_layout",
            about=arr_name,
        )
        other._history = (*self._history, text)
        other._steps = (*self._steps, recipe)
        other._steps_at = (*self._steps_at, _called_at())
        other._facts = (*self._facts, fact)
        return other

    def warp_specialize(
        self,
        *,
        producer_warps: int = 1,
        consumer_warpgroups: int = 1,
        stages: int = 2,
        pending_wgmma: int = 0,
    ) -> Schedule:
        """Attach and formally verify a producer-consumer ``mbarrier`` ring schedule."""
        from loopty.backends.cuda import hw_layout
        from loopty.schedule.storage import UnsupportedStoragePlan

        recipe = (
            "warp_specialize",
            (),
            {
                "producer_warps": producer_warps,
                "consumer_warpgroups": consumer_warpgroups,
                "stages": stages,
                "pending_wgmma": pending_wgmma,
            },
        )
        text = _call_text(recipe)
        if self._target != "cuda":
            raise UnsupportedStoragePlan(
                f"{text}: warp_specialize requires target='cuda'"
            )

        if type(producer_warps) is not int or producer_warps < 1:
            raise ValueError(
                f"{text}: producer_warps must be >= 1, got {producer_warps!r}"
            )
        if type(consumer_warpgroups) is not int or consumer_warpgroups not in (1, 2):
            raise ValueError(
                f"{text}: consumer_warpgroups must be 1 or 2, "
                f"got {consumer_warpgroups!r}"
            )
        if type(stages) is not int or stages < 2 or stages > 3:
            raise ValueError(
                f"{text}: circular mbarrier ring requires stages in (2, 3) to "
                f"avoid producer-consumer stall/deadlock, got stages={stages!r}"
            )
        if type(pending_wgmma) is not int or pending_wgmma < 0:
            raise ValueError(
                f"{text}: pending_wgmma must be an integer >= 0, got {pending_wgmma!r}"
            )
        if pending_wgmma >= stages:
            counterexample = {
                "hazard": "WAR",
                "stages": stages,
                "pending_wgmma": pending_wgmma,
                "slot": 0,
                "reason": (
                    f"pending_wgmma={pending_wgmma} >= stages={stages} allows "
                    "producer to overwrite stage slot 0 before in-flight "
                    "wgmma.wait_group completes"
                ),
            }
            raise IllegalCast(
                f"{text} illegal: {counterexample['reason']}",
                witness=counterexample,
                fact=self._fact(
                    "warp-specialize",
                    "warp-specialized circular mbarrier ring is WAR/RAW/deadlock-free",
                    status="refuted",
                    witness=counterexample,
                    detail=counterexample["reason"],
                    step=recipe,
                    reason=counterexample["reason"],
                ),
            )

        n_blocks = max(8, stages * 4)
        hw_ring = hw_layout.verify_tma_ring_protocol(
            hw_layout.WarpGroupRingSpec(
                stages=stages,
                producer_warps=producer_warps,
                consumer_warps=4 * consumer_warpgroups,
                pending=pending_wgmma,
                n_tiles=n_blocks,
            )
        )
        if not hw_ring.safe:
            msg = (
                f"{text} illegal: loopty.backends.cuda.hw_layout refuted ring "
                f"({hw_ring.violation_kind}): {hw_ring.counterexample}"
            )
            raise IllegalCast(
                msg,
                witness=hw_ring.counterexample,
                fact=self._fact(
                    "warp-specialize",
                    "warp-specialized ring verified by loopty.backends.cuda.hw_layout",
                    status="refuted",
                    witness=hw_ring.counterexample,
                    detail=msg,
                    step=recipe,
                    reason=msg,
                ),
            )

        spec = {
            "producer_warps": producer_warps,
            "consumer_warpgroups": consumer_warpgroups,
            "stages": stages,
            "pending_wgmma": pending_wgmma,
            "total_threads": (producer_warps + 4 * consumer_warpgroups) * 32,
            "verified_blocks": n_blocks,
            "hw_ring_states": hw_ring.states_explored,
        }
        other = self._clone()
        other._warp_specialization = spec
        fact = self._fact(
            "warp-specialize",
            f"warp-specialized {producer_warps}P/{consumer_warpgroups}WG "
            f"{stages}-stage mbarrier ring (pending_wgmma={pending_wgmma}) "
            f"is WAR/RAW/deadlock-free",
            status="decided",
            witness=None,
            detail=(
                f"total_threads={spec['total_threads']}, "
                f"verified_blocks={n_blocks}, "
                f"bfs_states={hw_ring.states_explored}"
            ),
            step=recipe,
            oracle="loopty.backends.cuda.hw_layout",
        )
        other._history = (*self._history, text)
        other._steps = (*self._steps, recipe)
        other._steps_at = (*self._steps_at, _called_at())
        other._facts = (*self._facts, fact)
        return other

    @property
    def swizzle_layouts(self) -> dict[str, Any]:
        """Checked XOR swizzle layouts attached via :meth:`swizzle_local`."""
        return dict(self.__dict__.get("_swizzle_layouts", {}))

    @property
    def warp_specialization(self) -> dict[str, Any] | None:
        """Checked warp-specialization spec attached via :meth:`warp_specialize`."""
        spec = self.__dict__.get("_warp_specialization")
        return None if spec is None else dict(spec)

    @property
    def mma_specs(self) -> tuple[Any, ...]:
        """Checked Tensor-Core tile specs attached via :meth:`mma_tile`."""
        return tuple(self.__dict__.get("_wmma_specs", ()))
    @property
    def cached(self) -> bool:
        """Whether the schedule's start was read back from the build cache."""
        return self.__dict__.get("_cached", False)

    @property
    def strides(self) -> dict[str, str]:
        """The loops :attr:`kernel` steps through, and how."""
        return dict(self._strides)

    @property
    def lowering(self) -> Lowering:
        """The lowering the schedule started from."""
        return self._lowering

    @property
    def history(self) -> tuple[str, ...]:
        """The transformations applied, as they would be written in Python."""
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
        self._ensure_buildable()
        reason = self._unbuildable or self._exact_in_float32()
        return (reason is None, reason or "")

    @property
    def unbuildable_step(self) -> str | None:
        """The exact step in :attr:`history` that flipped ``buildable`` to ``False``."""
        self._ensure_buildable()
        return self._unbuildable_step

    def require_buildable(self) -> None:
        """Raise :class:`UnbuildableSchedule` unless code can be generated."""
        self._ensure_buildable()
        reason = self._unbuildable or self._exact_in_float32()
        if reason is None:
            return
        step = self._unbuildable_step
        lines = [
            f"Error: {self!r} cannot be built for the {self._target} target: "
            f"{reason}",
        ]
        if step:
            lines.append(f"Where: {step}")
        lines.append(
            f"Fix: {_unbuildable_fix_hint(reason, self._target, step)}"
        )
        raise UnbuildableSchedule(
            "\n".join(lines),
            reason=reason,
            fact=next(
                (fact for fact in self.facts() if fact.kind == "buildable"), None
            ),
            step=step,
        )

    def _left_in_float32(self) -> dict[str, tuple[str, ...]]:
        """The roundings to float16 this target's code leaves out, by statement."""
        if self._target not in _GPU_TARGETS or self.__dict__.get("_wmma_specs"):
            return {}
        from loopty.ir.promotion import statements_left_in_float32

        unrounded = frozenset(self._float32_scratch())
        kept = self.__dict__.get("_float32_kept")
        if kept is None or kept[0] is not self._term or kept[1] != unrounded:
            found = statements_left_in_float32(self._term, unrounded)
            kept = self._float32_kept = (self._term, unrounded, found)
        return kept[2]

    def _float32_scratch(self) -> Iterator[str]:
        """The float16 arrays that this target's code keeps in float32, or nowhere.

        A window is an array of the kernel's own, and those are declared float.
        """
        yield from self._substituted
        if self._kernel is None:
            return
        entry = self._kernel.default_entrypoint
        for stmt in self._term.stmts:
            insn = entry.id_to_insn.get(self._lowering.insn_ids.get(stmt.id))
            for name in () if insn is None else insn.assignee_var_names():
                held = entry.temporary_variables.get(name)
                if held is not None and held.address_space in (
                    lp.AddressSpace.LOCAL, lp.AddressSpace.PRIVATE
                ):
                    yield stmt.assignee.array

    def _exact_in_float32(self) -> str | None:
        """Why an exact array would not get the number the kernel states, if so."""
        from loopty.ir.trace.reductions import accesses_in

        left = self._left_in_float32()
        if not left:
            return None
        # What reads a number that is rounded differently differs as well.
        differ = {s.assignee.array for s in self._term.stmts if s.id in left}
        grew = True
        while grew:
            grew = False
            for stmt in self._term.stmts:
                read = {a.array for a in accesses_in((stmt.expr, stmt.guard))}
                if stmt.assignee.array not in differ and read & differ:
                    differ.add(stmt.assignee.array)
                    grew = True
        for name, typ in self._term.array_types.items():
            exact = getattr(typ.dtype, "exactness", None) == "exact"
            if name in differ and exact:
                return (
                    f"{self._shown_array(name)} is exact, and {self._target} code "
                    "computes float16 numbers in float32, without the roundings to "
                    "float16 that NumPy does"
                )
        return None

    def _float32_facts(self) -> tuple[Any, ...]:
        """What the roundings that this target's code leaves out do to each result."""
        from lanky.ledger import Fact, Status

        def fact(kind: str, about: str, where: str, statement: str, **rest: Any) -> Any:
            return Fact(
                id=self._fact_id("cast", (), f"{kind}:float16:{about}"),
                kind=kind,
                statement=statement,
                term=None,
                where=where or self._kernel_where(),
                owner=self._term.name,
                **rest,
            )

        left = self._left_in_float32()
        facts = [
            fact(
                "exactness",
                stmt.id,
                stmt.where,
                f"{self._target} code computes {self._shown_array(stmt.assignee.array)}"
                " with other roundings than the kernel: the kernel rounds "
                f"{_joined(left[stmt.id])} to float16, as NumPy does, and the code "
                "keeps them in float32",
                status=Status.DECIDED,
                decided_by="type",
                provenance={"target": self._target, "roundings": left[stmt.id]},
            )
            for stmt in self._term.stmts
            if stmt.id in left
        ]
        reason = self._exact_in_float32()
        if reason is not None and self._unbuildable is None:
            facts.append(
                fact(
                    "buildable",
                    "",
                    "",
                    f"{self._target} code can be generated for {self._term.name}",
                    status=Status.REFUTED,
                    decided_by="type",
                    provenance={"target": self._target, "reason": reason},
                )
            )
        return tuple(facts)

    def retarget(self, target: str) -> Schedule:
        """The same transformations, checked again against another target."""
        if target == self._target:
            return self
        if self._workgroup_plan is not None:
            plan = self._workgroup_plan
            base_ret = plan.base.retarget(target)
            loops_arg = plan.loops if len(plan.loops) > 1 else plan.loops[0]
            out = base_ret.parallel_for(
                loops_arg,
                device=plan.device if plan.device is not None else "auto",
                prefer_inner=plan.prefer_inner,
                fallback=plan.fallback,
            )
            if self._examples is not None:
                out = out.example(**self._examples)
            return out
        out = Schedule(self._first_source, target=target, sizes=dict(self._sizes))
        out._made_at = self._made_at
        out = _replaying(out, self._steps, self._steps_at)
        if self._examples is not None:
            out = out.example(**self._examples)
        return out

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
        from loopty.schedule.helpers import _call_text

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


    def tag(self, loop: Any = None, tag: str | None = None, **names: Any) -> Schedule:
        """Put a loop on a target coordinate, loopy's tag: ``tag(spmv.r, "g.0")``."""
        if names or (isinstance(loop, str) and tag is None and ":" in loop):
            raise TypeError(self._tag_spelled(loop, names))
        return self._tag(loop, tag)

    def _tag_spelled(self, loop: Any, names: Mapping[str, Any]) -> str:
        """Why ``tag(i="g.0")`` or ``tag("i:g.0")`` is refused, with the step to w..."""
        if names:
            pairs = list(names.items())
            given = "the keyword" + ("s " if len(pairs) > 1 else " ") + ", ".join(
                f"{name}={value!r}" for name, value in pairs
            )
        else:
            name, _colon, value = loop.partition(":")
            pairs = [(name.strip(), value.strip())]
            given = f"the string {loop!r}"
        found = [self._named_like(name, "loop") for name, _value in pairs]
        example = self._an_example("loop") or "k.i"
        if len(pairs) == 1:
            ((_name, value),) = pairs
            written = _joined(
                [f"tag({path}, {value!r})" for path in found[0] or [example]], "or"
            )
        else:
            written = (
                "tag({"
                + ", ".join(
                    f"{(paths or [example])[0]}: {value!r}"
                    for paths, (_name, value) in zip(found, pairs, strict=True)
                )
                + "})"
            )
        if all(found):
            return (
                f"tag() takes a loop handle and its tag, not {given}: write {written}"
            )
        return (
            f"tag() takes a loop handle and its tag, such as {written}, not {given}"
        )

    def _tag(
        self,
        loop: Any,
        tag: str | None,
        text: str | None = None,
        recipe: tuple[str, tuple, dict] | None = None,
    ) -> Schedule:
        """:meth:`tag`, written as ``text`` and ``recipe`` where they are given."""

        if isinstance(loop, Mapping):
            if tag is not None:
                raise TypeError(
                    "tag() takes a loop and its tag, or a dict of loops and tags, "
                    "not both"
                )
            pairs = list(loop.items())
            recipe = recipe or ("tag", (dict(loop),), {})
            text = text or "tag({" + ", ".join(f"{h!r}: {t!r}" for h, t in pairs) + "})"
        else:
            if tag is None:
                if isinstance(loop, str):
                    raise TypeError(self._wanted(loop, "tag()", "loop", "loop"))
                raise TypeError(
                    f"tag({loop!r}) names no tag; tag(loop, 'g.0') puts a loop on "
                    "a work group axis, as loopy's tags read"
                )
            pairs = [(loop, tag)]
            recipe = recipe or ("tag", (loop, tag), {})
            text = text or f"tag({loop!r}, {tag!r})"
        if not pairs:
            raise ValueError("tag({}) names no loop to tag")
        draft = self._draft()
        inames: dict[str, str] = {}
        given: dict[str, Any] = {}
        for handle, value in pairs:
            if not isinstance(value, str):
                raise TypeError(
                    f"{text}: a tag is loopy's text, such as 'g.0', not {value!r}"
                )
            for name in self._loop_names(handle, text):
                if name in inames and inames[name] != value:
                    # two handles of one loop, as after a fusion, given two tags
                    raise ValueError(
                        f"{text}: {given[name]!r} and {handle!r} are one loop, "
                        f"{self._shown(name)}, which takes one tag, not "
                        f"{inames[name]!r} and {value!r}"
                    )
                inames[name] = value
                given.setdefault(name, handle)
        for name, value in inames.items():
            try:
                _loopy_tag(value)
            except ValueError as exc:
                if value in _C_SIMD_TAGS:
                    raise ValueError(
                        f"{text}: the installed loopy backend does not implement "
                        f"the C SIMD tag {value!r}"
                    ) from exc
                raise ValueError(
                    f"{text}: loopy cannot read the tag {value!r} of "
                    f"{self._shown(name)}: {exc}"
                ) from exc
        for name, value in inames.items():
            previous = draft.tags.get(name)
            if (previous is not None and previous != value
                    and (previous in _HOST_TAGS or value in _HOST_TAGS)):
                raise ValueError(
                    f"{text}: {self._shown(name)} already has tag {previous!r}; "
                    "apply one host tag to an untagged loop"
                )
            if value in _HOST_TAGS and draft.target not in _C_TARGETS:
                raise ValueError(
                    f"{text}: the host's threads and lanes are the C target's; "
                    f"on {draft.target!r} put {self._shown(name)} on a hardware "
                    f"axis, on_groups({given[name]!r})"
                )
            if value in _HOST_SIMD_TAGS and self._atomic and draft.target in _C_TARGETS:
                raise ValueError(
                    f"{text}: the C target makes updates atomic in one thread "
                    f"only, and {', '.join(sorted(self._atomic))} is updated "
                    "atomically; run its updates in sequence"
                )
            if value == "threads" and name in draft.reductions:
                raise ValueError(
                    f"{text}: {self._shown(name)} is the loop of a sum, whose "
                    "iterations add into one accumulator; run the loop of the "
                    "statement around it on the host's threads instead"
                )
        for name, value in inames.items():
            if name not in draft.reductions or not parallel_tag(value):
                continue
            # Running the pieces of a reduction at the same time sums them in an
            key = draft.reductions[name]
            if key in self._term.integer_accumulations:
                continue
            accumulated, exactness = draft.reduction_info[key]
            if exactness == "exact":
                shown = self._shown_array(accumulated)
                message = (
                    f"{text} illegal: it would run the pieces of the "
                    f"accumulation into {shown} at the same time, which "
                    "reassociates an exact reduction. To allow parallel "
                    "reduction, declare it with exactness='reassoc' "
                    "(e.g. reduce_sum(..., exactness='reassoc')), or keep "
                    "this reduction loop sequential"
                )
                raise IllegalCast(
                    message,
                    witness=None,
                    fact=self._fact(
                        "exactness",
                        f"the accumulation into {shown} may be reassociated",
                        status="refuted",
                        witness=None,
                        detail=f"the accumulation into {accumulated} is exact",
                        step=recipe,
                        reason=message,
                        about=accumulated,
                    ),
                )
            draft.reassoc.add(accumulated)
        draft.tags.update(inames)
        if draft.target in _GPU_TARGETS and self._term.scoped_temporaries:
            self._check_local_scoped_tags(
                draft.tags, self._iname_origin, text, recipe=recipe
            )
        # the zeros of an array the program makes go where it is stored
        zeros = _zeros_tags(draft, self._term, self._lowering.insn_ids)
        draft.tags.update(zeros)
        if draft.parallel_reduce_temps:
            from loopy.kernel.data import LocalInameTag

            from loopty.backends.backend import privatize_parallel_reduce_temps

            for name, value in inames.items():
                if isinstance(_loopy_tag(value), LocalInameTag):
                    draft.kernel = _transformed(
                        draft.kernel,
                        privatize_parallel_reduce_temps,
                        name,
                        draft.parallel_reduce_temps,
                    )
        draft.kernel = _transformed(
            draft.kernel,
            lp.tag_inames,
            {
                name: _loopy_tag(value) if value in _HOST_TAGS else value
                for name, value in {**dict(inames), **zeros}.items()
            },
        )
        if any(value in _HOST_TAGS for value in inames.values()):
            draft.kernel = _transformed(draft.kernel, _lower.with_host_flags)
        if (
            draft.target in _C_TARGETS
            and draft.atomic
            and any(value == "threads" for value in inames.values())
        ):
            reordered_any = False
            for array in sorted(draft.atomic):
                updates = [
                    stmt
                    for stmt in self._term.stmts
                    if stmt.assignee.array == array and stmt.exactness is not None
                ]
                ids = {self._lowering.insn_ids[stmt.id] for stmt in updates}
                draft.kernel = _transformed(draft.kernel, _atomic_kernel, array, ids)
                if len(updates) > 1:
                    reordered_any = True
            if reordered_any and draft.kernel is not None:
                draft.kernel = self._ordered_by_dependences(draft)
        draft.kernel = _transformed(
            draft.kernel, _replicate_row_lengths, self._lowering.row_length_inits
        )
        if any(value == "c_vec" or value.split(".")[0] in ("ilp", "vec")
               for value in inames.values()):
            draft.kernel = _transformed(draft.kernel, _expecting_v1_scheduler)
        return self._commit(draft, text, recipe)

    def parallel(self, loop: Any) -> Schedule:
        """Run a loop's iterations on the host's threads: ``parallel(k.box)``."""
        if isinstance(loop, Mapping):
            raise TypeError("parallel() takes one loop handle")
        return self._tag(
            loop, "threads", text=f"parallel({loop!r})",
            recipe=("parallel", (loop,), {}),
        )

    def simd(self, loop: Any) -> Schedule:
        """Run a loop's iterations in the host's vector lanes: ``simd(k.b)``."""
        if isinstance(loop, Mapping):
            raise TypeError("simd() takes one loop handle")
        return self._tag(
            loop, "lanes", text=f"simd({loop!r})", recipe=("simd", (loop,), {})
        )

    def unroll(self, loop: Any, factor: int | None = None) -> Schedule:
        """Unroll ``loop`` completely (``factor=None``) or by ``factor``."""
        if isinstance(loop, Mapping):
            raise TypeError("unroll() takes one loop handle")
        if factor is None:
            return self._tag(
                loop, "unr", text=f"unroll({loop!r})", recipe=("unroll", (loop,), {})
            )
        _check_factor(factor)
        token = _REPLAYED_AT.set(_called_at())
        try:
            split_sched = self.split(loop, factor)
            return split_sched.tag(loop.inner, "unr")
        finally:
            _REPLAYED_AT.reset(token)

    def vectorize(
        self,
        loop: Any,
        width: int | None = None,
        *,
        pattern: str | None = None,
    ) -> Schedule:
        """Portably vectorize ``loop`` on C or OpenCL."""
        if isinstance(loop, Mapping):
            raise TypeError("vectorize() takes one loop handle")
        if width is not None and (
            isinstance(width, bool) or not isinstance(width, int)
        ):
            raise TypeError("vectorize() width must be a positive integer or None")
        if pattern is not None:
            from lanky.ledger import Status

            from loopty.backends.dot_isa import (
                SUPPORTED_ISAS,
                check_dot_obligations,
                detect_widening_dots,
            )

            isa_for_pattern = (
                ("wasm_simd128" if self._target == "wasm" else "x86_avx2")
                if pattern in ("widening_dot", "dot")
                else pattern
            )
            if isa_for_pattern not in SUPPORTED_ISAS and pattern not in (
                "widening_dot",
                "dot",
            ):
                known = ", ".join(("widening_dot", *SUPPORTED_ISAS))
                raise ValueError(
                    f"unknown vectorize pattern {pattern!r}; expected one of: {known}"
                )
            loop_name = self._loop(loop, f"vectorize({loop!r}, pattern={pattern!r})")
            dots = detect_widening_dots(self, isa=isa_for_pattern)
            matched = [d for d in dots if d.reduction_iname == loop_name]
            if not matched:
                raise ValueError(
                    f"vectorize(..., pattern={pattern!r}): no widening integer "
                    f"dot reduction found on loop {loop_name!r}"
                )
            for dot in matched:
                for fact in check_dot_obligations(dot.spec):
                    if fact.status is Status.REFUTED:
                        raise IllegalCast(
                            fact.statement,
                            witness=fact.provenance.get("witness"),
                            fact=fact,
                        )
        if self._target in _C_TARGETS:
            if width is None:
                return self.simd(loop)
            _check_factor(width)
            token = _REPLAYED_AT.set(_called_at())
            try:
                split_sched = self.split(loop, width)
                inner_names = split_sched._loop_names(
                    loop.inner, f"vectorize({loop!r}, width={width})"
                )
                entry = (
                    None
                    if split_sched._kernel is None
                    else split_sched._kernel.default_entrypoint
                )
                if entry is not None and all(
                    _full_simd_lanes(entry, name, width) for name in inner_names
                ):
                    return split_sched.tag(loop.inner, "omp_simd")
                return split_sched.simd(loop.inner)
            finally:
                _REPLAYED_AT.reset(token)
        vec_width = 4 if width is None else width
        if vec_width not in (2, 4, 8, 16):
            raise ValueError(
                f"vectorize() on {self._target!r} requires width in "
                f"(2, 4, 8, 16), got {vec_width!r}"
            )
        token = _REPLAYED_AT.set(_called_at())
        try:
            split_sched = self.split(loop, vec_width)
            return split_sched.tag(loop.inner, "vec")
        finally:
            _REPLAYED_AT.reset(token)

    def tile_sums(self, loop: Any, width: int) -> Schedule:
        """Run ``width`` iterations of ``loop`` side by side, inside their sums.

        ``tile_sums(k.i, 8)`` keeps the ``reduce_sum`` of each of eight iterations
        in a lane of a small array, ``double y_sum[8]``, and runs the loops of the sum
        around the lanes. Nothing is added up across lanes, and each sum adds its terms
        in the order of the source. It is short for :meth:`expand_reduction` with
        ``into``, :meth:`split`, :meth:`interchange`, :meth:`fuse`, :meth:`contract`
        and :meth:`simd`. Take it before :meth:`parallel`.
        """
        from loopty.schedule.tile_sums import tile_sums

        text = f"tile_sums({loop!r}, {width!r})"
        if isinstance(width, bool) or not isinstance(width, int) or width < 2:
            raise ValueError(
                f"{text}: the width is a number of lanes, 2 or more, such as 8"
            )
        if self._target not in _C_TARGETS:
            raise ValueError(
                f"{text}: the lanes are those of a processor, and this schedule is for "
                f"{self._target!r}. Make it with target='c'"
            )
        token = _REPLAYED_AT.set(_called_at())
        try:
            return tile_sums(self, loop, width, text)
        finally:
            _REPLAYED_AT.reset(token)

    def _last_tile_apart(self, tiles: Any) -> Schedule:
        """Write the code of the last iteration of ``tiles`` on its own.

        The tiles before it are full, so their loops over lanes have a fixed number of
        iterations. It changes how loopy writes the loop, and not what runs.
        """
        from loopty.schedule.buildable import _last_iteration_apart

        text = f"_last_tile_apart({tiles!r})"
        name = self._loop(tiles, text)
        draft = self._draft()
        apart = _last_iteration_apart(draft.kernel, name)
        if apart is None:
            return self
        draft.kernel = apart
        return self._commit(draft, text, ("_last_tile_apart", (tiles,), {}), cast=False)

    def with_host_isa(self, *, contract: bool | None = None) -> Schedule:
        """Build for the host's own instruction set: ``-march=native``."""
        from loopty.backends.lower import (
            NO_CONTRACTION_FLAG,
            _no_contraction_preambles,
            allows_contraction,
        )

        if contract is not None and type(contract) is not bool:
            raise TypeError("contract must be True, False or None")
        permitted = allows_contraction(self._term)
        if contract and not permitted:
            raise ValueError("an exact output forbids floating-point contraction")
        options = {} if contract is None else {"contract": contract}
        text = (
            "with_host_isa()" if not options else f"with_host_isa(contract={contract})"
        )
        recipe = ("with_host_isa", (), options)
        draft = self._draft()
        if draft.target not in ("c", "c-source"):
            raise ValueError(
                f"{text}: a host build is the C target's; {draft.target!r} "
                "builds for its device"
            )
        flags = ["-march=native", "-fno-math-errno", "-fno-trapping-math"]
        fuse = permitted and contract is not False
        flags.append("-ffp-contract=fast" if fuse else NO_CONTRACTION_FLAG)

        def built(kernel: Any) -> Any:
            entry = kernel.default_entrypoint
            options = [
                flag for flag in (entry.options.build_options or ())
                if not flag.startswith("-ffp-contract=")
            ]
            pragmas = _no_contraction_preambles(draft.target)
            preserved = tuple(p for p in entry.preambles if p not in pragmas)
            kernel = kernel.with_kernel(entry.copy(
                preambles=preserved if fuse else (*pragmas, *preserved)
            ))
            added = [flag for flag in flags if flag not in options]
            return lp.set_options(kernel, build_options=[*options, *added])

        draft.kernel = _transformed(draft.kernel, built)
        out = self._commit(draft, text, recipe, cast=False)
        if self.__dict__.get("_pack_specs"):
            out._pack_specs = self._pack_specs
            out._pack_facts = self.__dict__.get("_pack_facts", ())
            packed_code = _transformed(self._code, built)
            out._code = packed_code
            out._code_origin = packed_code
            out._hoisted = None
        return out

    def on_groups(self, *loops: Any, axis: int = 0) -> Schedule:
        """Run each value of a loop in a work group of its own: ``tag(loop, "g.0")``."""
        return self._on_axis("on_groups", "g", loops, axis)

    def on_items(self, *loops: Any, axis: int = 0) -> Schedule:
        """Run each value of a loop on a work item of its own: ``tag(loop, "l.0")``."""
        return self._on_axis("on_items", "l", loops, axis)

    def _on_axis(
        self, method: str, letter: str, loops: Sequence[Any], axis: int
    ) -> Schedule:
        """:meth:`on_groups` and :meth:`on_items`, with one loop or several."""
        if not loops:
            raise TypeError(f"{method}() names a loop to put on the axis")
        number = _axis(axis, method, loops[0])
        kwargs = {"axis": number} if number else {}
        recipe = (method, tuple(loops), kwargs)
        if len(loops) == 1:
            return self._tag(loops[0], f"{letter}.{number}", _call_text(recipe), recipe)
        return self._tag(
            {loop: f"{letter}.{number}" for loop in loops},
            None,
            _call_text(recipe),
            recipe,
        )

    def split(self, loop: Any, factor: int, **names: Any) -> Schedule:
        """Split a loop by ``factor`` into two: ``loop.outer`` and ``loop.inner``."""
        if names:
            shown = (
                [repr(loop)]
                if isinstance(loop, Loop)
                else self._named_like(loop, "loop")
                if isinstance(loop, str)
                else []
            )
            path = shown[0] if len(shown) == 1 else "loop"
            given = ", ".join(f"{name}=" for name in names)
            raise TypeError(
                f"split() takes no {given}: the loops a split makes are the "
                f"handle's, {path}.outer and {path}.inner"
            )
        if isinstance(loop, Loop) and loop.sums and not loop.part:
            return self._split_sums(loop, factor)
        if isinstance(loop, _Several) and loop.lanes:
            out = self
            for one in self._lane_handles(loop):
                out = out.split(one, factor)
            return out
        text = f"split({loop!r}, {factor})"
        recipe = ("split", (loop, factor), {})
        iname = self._loop(loop, text)
        inner = f"{iname}_inner"
        outer = f"{iname}_outer"
        self._refuse_tagged(
            (iname,), text, "split it before tagging the loops it makes"
        )
        if iname in self._reductions:
            return self._split_reduction(iname, factor, inner, outer, text, recipe)
        _check_factor(factor)
        mapping = _reindexing(
            (iname,),
            (outer, inner),
            [f"a0 = {factor} * b0 + b1", f"0 <= b1 < {factor}"],
        )
        shared = self._move_visible_zeros(
            mapping, text, recipe, {iname: (outer, inner)}
        )
        if shared is not None:
            return shared
        draft = self._draft()
        self._check_new_names(draft, (outer, inner), (iname,), text)
        self._reindex_into(draft, mapping, text)
        position = draft.order.index(iname)
        draft.order[position : position + 1] = [outer, inner]
        draft.children[iname] = (outer, inner)
        draft.kernel = _transformed(
            draft.kernel,
            lp.split_iname,
            iname,
            factor,
            inner_iname=inner,
            outer_iname=outer,
        )
        return self._commit(draft, text, recipe)

    def _reindex_into(
        self,
        draft: _Draft,
        mapping: isl.Map,
        text: str,
        pieces: Mapping[str, isl.Map] | None = None,
        *,
        fusion: bool = False,
    ) -> None:
        """Record ``mapping`` as the draft's reindexing, and rename its loops."""
        inputs = _dim_names(mapping, isl.dim_type.in_)
        outputs = _dim_names(mapping, isl.dim_type.out)
        if pieces is not None:
            inputs = _taken_loops(pieces.values(), draft.order)
            self._check_pieces(draft, pieces, inputs, outputs, text, fusion=fusion)
        if not inputs:
            raise ValueError(f"{text}: the map names no loop to replace")
        every = [mapping] if pieces is None else list(pieces.values())
        for piece in every:
            for side, kind in (
                ("input", isl.dim_type.in_),
                ("output", isl.dim_type.out),
            ):
                names = _dim_names(piece, kind)
                doubled = sorted({name for name in names if names.count(name) > 1})
                if doubled:
                    raise ValueError(
                        f"{text}: {', '.join(doubled)} is named twice among the "
                        f"map's {side}s"
                    )
        folded = [name for name in inputs if name in draft.reductions]
        if folded:
            raise ValueError(
                f"{text}: {', '.join(folded)} is the loop of a reduction, which "
                "runs inside one statement instance and has no instances to "
                "rename; split it instead"
            )
        unknown = [name for name in inputs if name not in draft.order]
        if unknown:
            raise ValueError(
                f"{text}: not loops of {self._term.name}: {', '.join(unknown)}"
            )
        self._check_new_names(draft, outputs, inputs, text)
        foreign = sorted(
            {
                name
                for piece in every
                for name in piece.get_var_names(isl.dim_type.param)
            }
            - set(self._params)
            - set(self._term.sizes)
        )
        if foreign:
            raise ValueError(
                f"{text}: the map's parameters {', '.join(foreign)} are not "
                f"sizes of {self._term.name}"
            )
        mappings: dict[str, isl.Map] = {}
        for stmt_id, coords in list(draft.coords.items()):
            inside = [name for name in inputs if name in coords]
            if not inside or stmt_id in self._gone:
                # A statement a substitution took out has no instances, and
                # keeps the loops it had, which are no loops of the kernel.
                continue
            own = mapping if pieces is None else pieces[stmt_id]
            own_inputs = _dim_names(own, isl.dim_type.in_)
            if (pieces is None or fusion) and len(inside) != len(own_inputs):
                # A preceding fusion may have put a third call in just the
                # outer loops. Move its instances along those coordinates.
                part = _part(own, inside)
                if part is None:
                    outside = [name for name in own_inputs if name not in coords]
                    raise ValueError(
                        f"{text}: {self._stmt_shown(stmt_id)} runs in "
                        f"{', '.join(inside)} but not in {', '.join(outside)}, "
                        "and the map mixes them, so it has no part that moves "
                        "the loops of that statement alone"
                    )
                own = part
            first = min(coords.index(name) for name in inside)
            kept = [name for name in coords if name not in inside]
            new = _dim_names(own, isl.dim_type.out)
            draft.coords[stmt_id] = (*kept[:first], *new, *kept[first:])
            mappings[stmt_id] = own
        for name, placed in list(draft.outside.items()):
            # A loop a sum runs outside of is replaced by the loops that
            # replace it, and the sum runs outside those.
            if placed & set(inputs):
                draft.outside[name] = (placed - set(inputs)) | set(outputs)
        dependent = draft.data_dependent & set(inputs)
        if dependent:
            inherited = {name: set() for name in outputs}
            for piece in every:
                for name, olds in _inherited(piece).items():
                    inherited[name] |= olds
            draft.data_dependent -= set(inputs)
            draft.data_dependent |= {
                name for name in outputs if inherited[name] & dependent
            }
        draft.mappings = mappings

    def _check_pieces(
        self,
        draft: _Draft,
        pieces: Mapping[str, isl.Map],
        inputs: Sequence[str],
        outputs: Sequence[str],
        text: str,
        *,
        fusion: bool,
    ) -> None:
        """Refuse maps per statement that the statements' loops cannot take."""
        unknown = sorted(set(pieces) - set(draft.coords))
        if unknown:
            verb = "is not a statement" if len(unknown) == 1 else "are not statements"
            raise ValueError(
                f"{text}: {', '.join(unknown)} {verb} of {self._term.name}"
            )
        gone = sorted(set(pieces) & self._gone)
        if gone:
            raise ValueError(
                f"{text}: {', '.join(gone)} runs no more: a substitution took it "
                "out of the kernel"
            )
        first = next(iter(pieces))
        first_ins = _dim_names(pieces[first], isl.dim_type.in_)
        taken: dict[str, tuple[str, tuple[str, ...]]] = {}
        for stmt_id, piece in pieces.items():
            ins = _dim_names(piece, isl.dim_type.in_)
            outs = _dim_names(piece, isl.dim_type.out)
            shared = next((taken[name] for name in ins if name in taken), None)
            if outs != tuple(outputs) or (shared is not None and shared[1] != ins):
                other, other_ins = shared if shared is not None else (first, first_ins)
                other_outs = _dim_names(pieces[other], isl.dim_type.out)
                why = (
                    "the statements of one loop share their loops in the kernel, "
                    "so their maps have to take the same loops to the same new "
                    "ones"
                    if set(ins) & set(other_ins)
                    else "the statements the maps fuse share the loops the maps "
                    "make, so their maps have to make the same new ones"
                )
                raise ValueError(
                    f"{text}: the map of {self._mapped_shown(stmt_id)} takes "
                    f"[{', '.join(ins)}] to [{', '.join(outs)}] and the map of "
                    f"{self._mapped_shown(other)} takes [{', '.join(other_ins)}] "
                    f"to [{', '.join(other_outs)}]; {why}"
                )
            for name in ins:
                taken.setdefault(name, (stmt_id, ins))
        for stmt_id, coords in draft.coords.items():
            if stmt_id in self._gone:
                continue
            inside = [name for name in inputs if name in coords]
            piece = pieces.get(stmt_id)
            ins = () if piece is None else _dim_names(piece, isl.dim_type.in_)
            if not inside:
                if piece is not None:
                    raise ValueError(
                        f"{text}: {self._mapped_shown(stmt_id)} does not run in "
                        f"{', '.join(ins)}, so its map has no loop of it to move"
                    )
                continue
            if piece is None:
                raise ValueError(
                    f"{text}: {self._mapped_shown(stmt_id)} runs in "
                    f"{', '.join(inside)} and is given no map; with a map per "
                    "statement, every statement in the loops the maps name "
                    "needs one"
                )
            outside = [name for name in ins if name not in coords]
            if outside and not fusion:
                mine = [name for name in ins if name in coords]
                raise ValueError(
                    f"{text}: {self._mapped_shown(stmt_id)} runs in "
                    f"{', '.join(mine)} but not in {', '.join(outside)}, and a "
                    "map per statement moves statements that run in every loop "
                    "it names"
                )
            extra = [name for name in inside if name not in ins]
            if extra:
                owner = taken[extra[0]][0]
                raise ValueError(
                    f"{text}: {self._mapped_shown(stmt_id)} runs in "
                    f"{', '.join(extra)} as well, which the map of "
                    f"{self._mapped_shown(owner)} moves and its own does not; a "
                    "statement's map moves every loop of the step it runs in"
                )

    def _check_new_names(
        self,
        draft: _Draft,
        names: Sequence[str],
        replaced: Sequence[str],
        text: str,
    ) -> None:
        """Refuse a new loop name that generated code cannot use as one."""
        entry = self._lowering.kernel.default_entrypoint
        taken = (
            set(draft.order)
            | set(draft.reductions)
            | set(self._params)
            | set(self._term.sizes)
            | {name for name, _ in self._term.params}
            | (set(entry.all_variable_names()) - set(entry.all_inames()))
        ) - set(replaced)
        for name in names:
            if not name.isidentifier() or _lower.is_reserved(name):
                raise ValueError(
                    f"{text}: {name!r} cannot name a loop in generated code"
                )
            if name in taken:
                raise ValueError(
                    f"{text}: the new loop {name!r} would share its name with "
                    f"a loop, a size, an array or another name of "
                    f"{self._term.name}"
                )

    def _refuse_tagged(self, inames: Sequence[str], text: str, fix: str) -> None:
        """Refuse a step that replaces a loop carrying a tag, naming ``fix``."""
        tagged = [name for name in inames if name in self._tags]
        if not tagged:
            return
        carried = " and ".join(
            f"{self._shown(name)} carries the tag {self._tags[name]!r}"
            for name in tagged
        )
        raise ValueError(f"{text}: {carried}; {fix}")

    def _split_reduction(
        self,
        iname: str,
        factor: int,
        inner: str,
        outer: str,
        text: str,
        recipe: tuple[str, tuple, dict],
    ) -> Schedule:
        """Split a reduction iname: the instances are untouched, the sum is not."""
        _check_factor(factor)
        draft = self._draft()
        self._check_new_names(draft, (outer, inner), (iname,), text)
        draft.children[iname] = (outer, inner)
        key = draft.reductions.pop(iname)
        draft.reductions[inner] = key
        draft.reductions[outer] = key
        position = draft.sums[key].index(iname)
        draft.sums[key] = (
            *draft.sums[key][:position],
            outer,
            inner,
            *draft.sums[key][position + 1 :],
        )
        if iname in draft.outside:
            placed = draft.outside.pop(iname)
            draft.outside[outer] = draft.outside[inner] = placed
        if iname in draft.data_dependent:
            draft.data_dependent.discard(iname)
            draft.data_dependent.update((inner, outer))
        draft.kernel = _transformed(
            draft.kernel,
            lp.split_iname,
            iname,
            factor,
            inner_iname=inner,
            outer_iname=outer,
        )
        return self._commit(draft, text, recipe)

    def interchange(self, *loops: Any, accumulate: bool = False) -> Schedule:
        """Reorder the named loops into the order given: ``interchange(k.b, k.a)``."""
        return self._reorder(loops, "interchange", accumulate=accumulate)

    def reorder(self, *loops: Any, accumulate: bool = False) -> Schedule:
        """Ergonomic alias of :meth:`interchange`."""
        return self._reorder(loops, "reorder", accumulate=accumulate)

    def prioritize(self, *loops: Any, accumulate: bool = False) -> Schedule:
        """Alias of :meth:`interchange`, in loopy's vocabulary."""
        return self._reorder(loops, "prioritize", accumulate=accumulate)

    def _maybe_expand_for_interchange(
        self, handles: Sequence[Any], inames: Sequence[str], method: str
    ) -> Schedule | None:
        """Expand reductions when ``accumulate=True`` moves a binder outside a loop."""
        keys: list[str] = []
        for pos, iname in enumerate(inames):
            if iname not in self._reductions:
                continue
            key = self._reductions[iname]
            if key in keys or key in self._nested_in:
                continue
            stmt_id = key.rsplit(":", 1)[0]
            nest = [n for n in self._order if n in self._layout.coords[stmt_id]]
            after = [n for n in inames[pos + 1 :] if n in nest]
            seq_after = [
                n
                for n in after
                if not _hardware_axis(self._tags.get(n) or "for")
                and self._tags.get(n) not in ("ilp", "ilp.seq")
            ]
            if seq_after:
                keys.append(key)
        if not keys:
            return None

        token = _REPLAYED_AT.set(_called_at())
        try:
            sched = self
            for key in keys:
                stmt_id = key.rsplit(":", 1)[0]
                nest = [
                    n for n in sched._order if n in sched._layout.coords[stmt_id]
                ]
                red_positions = [
                    i
                    for i, n in enumerate(inames)
                    if sched._reductions.get(n) == key
                ]
                first_red = min(red_positions)
                after = [n for n in inames[first_red + 1 :] if n in nest]
                first = min(nest.index(n) for n in after)
                inner_names = tuple(nest[first:])
                inner_handles = tuple(sched._handle_of(n) for n in inner_names)
                red_handle = handles[first_red]
                sched = sched.expand_reduction(red_handle, over=inner_handles)
            resolved = [
                sched._loop(h, f"{method}(...)")
                for h in handles
            ]
            current = [n for n in sched._order if n in resolved]
            if current != resolved:
                sched = sched._reorder(handles, method, accumulate=False)
            return sched
        finally:
            _REPLAYED_AT.reset(token)

    def _reorder(
        self, handles: Sequence[Any], method: str, *, accumulate: bool = False
    ) -> Schedule:
        if not isinstance(accumulate, bool):
            raise TypeError(f"{method}(): accumulate must be a bool")
        kwargs = {"accumulate": True} if accumulate else {}
        text = (
            _call_text((method, tuple(handles), kwargs))
            if accumulate
            else f"{method}({', '.join(repr(handle) for handle in handles)})"
        )
        recipe = (method, tuple(handles), kwargs)
        inames = [self._loop(handle, text) for handle in handles]
        twice = [name for name in dict.fromkeys(inames) if inames.count(name) > 1]
        if twice:
            raise ValueError(
                f"{text}: {', '.join(self._shown(name) for name in twice)} is "
                "named twice"
            )
        if accumulate:
            expanded = self._maybe_expand_for_interchange(handles, inames, method)
            if expanded is not None:
                return expanded
        loops = [iname for iname in inames if iname in self._order]
        draft = self._draft()
        positions = sorted(draft.order.index(iname) for iname in loops)
        for position, iname in zip(positions, loops, strict=True):
            draft.order[position] = iname
        if len(loops) < len(inames):
            self._place_sums(draft, inames, text, recipe)
        if (
            method == "interchange"
            and draft.order == list(self._order)
            and draft.sums == self._sums
            and draft.outside == self._outside
        ):
            import warnings

            shown = ", ".join(self._shown(name) for name in inames)
            if len(inames) == 2:
                rev = ", ".join(self._shown(name) for name in reversed(inames))
                hint = (
                    f"pass interchange({rev}) to swap them, or use reorder({shown})"
                )
            else:
                hint = (
                    "pass loops in the desired target order to interchange(...), "
                    f"or use reorder({shown}) if keeping the current order is "
                    "intentional"
                )
            warnings.warn(
                f"{text}: loops are already in order ({shown}); {hint}",
                UserWarning,
                stacklevel=4,
            )
        if draft.kernel is not None:
            draft.kernel = _detach_independent_params(draft.kernel, draft.order)
        return self._commit(draft, text, recipe)

    def _place_sums(
        self,
        draft: _Draft,
        inames: Sequence[str],
        text: str,
        recipe: tuple[str, tuple, dict],
    ) -> None:
        """Record where each loop of a sum in ``inames`` runs; see :meth:`intercha..."""
        show = self._shown
        reordered_keys: set[str] = set()
        for iname in inames:
            if iname not in draft.reductions:
                continue
            key = draft.reductions[iname]
            stmt_id = key.rsplit(":", 1)[0]
            stmt = self._stmt_shown(stmt_id)
            binders = ", ".join(show(name) for name in draft.sums[key])
            if key in draft.nested_in:
                raise ValueError(
                    f"{text}: {show(iname)} is a loop of a sum nested in another "
                    f"sum of {stmt}, which runs inside that sum's loops; only "
                    "the loops of an outermost sum are ordered against the "
                    "loops of their statement"
                )
            named = [name for name in inames if draft.reductions.get(name) == key]
            if (
                key not in reordered_keys
                and named != [name for name in draft.sums[key] if name in named]
            ):
                if key not in self._term.integer_accumulations:
                    accumulated, exactness = draft.reduction_info[key]
                    if exactness == "exact":
                        shown_arr = self._shown_array(accumulated)
                        named_text = ", ".join(show(name) for name in named)
                        message = (
                            f"{text} illegal: {named_text} "
                            f"are loops of one sum of {stmt}, which adds its terms "
                            f"outermost first ({binders}); reordering them "
                            f"reassociates an exact reduction into {shown_arr}"
                        )
                        stmt_text = (
                            f"the accumulation into {shown_arr} may be reassociated"
                        )
                        raise IllegalCast(
                            message,
                            witness=None,
                            fact=self._fact(
                                "exactness",
                                stmt_text,
                                status="refuted",
                                witness=None,
                                detail=f"the accumulation into {accumulated} is exact",
                                step=recipe,
                                reason=message,
                                about=accumulated,
                            ),
                        )
                    draft.reassoc.add(accumulated)
                updated = list(draft.sums[key])
                pos = sorted(updated.index(name) for name in named)
                for p, name in zip(pos, named, strict=True):
                    updated[p] = name
                draft.sums[key] = tuple(updated)
                reordered_keys.add(key)
            after = [
                name
                for name in inames[inames.index(iname) + 1 :]
                if name in draft.order
            ]
            nest = [name for name in draft.order if name in draft.coords[stmt_id]]
            foreign = [name for name in after if name not in nest]
            if foreign:
                raise ValueError(
                    f"{text}: {show(iname)} is a loop of the sum over {binders} "
                    f"in {stmt}, which does not run in "
                    f"{', '.join(show(name) for name in foreign)}"
                )
            if after:
                first = min(nest.index(name) for name in after)
                draft.outside[iname] = frozenset(nest[first:])
            else:
                draft.outside.pop(iname, None)
        for key, loops in draft.sums.items():
            for outer, inner in itertools.pairwise(loops):
                missing = draft.outside.get(inner, frozenset()) - draft.outside.get(
                    outer, frozenset()
                )
                if missing:
                    stmt = self._stmt_shown(key.rsplit(":", 1)[0])
                    raise ValueError(
                        f"{text}: {show(inner)} runs inside {show(outer)} in the "
                        f"sum over {', '.join(show(name) for name in loops)} in "
                        f"{stmt}, so it can run outside "
                        f"{', '.join(show(name) for name in sorted(missing))} only "
                        f"where {show(outer)} does; name {show(outer)} first"
                    )

    def tile(
        self,
        first: Any,
        second: Any,
        first_factor: int,
        second_factor: int,
    ) -> Schedule:
        """Split two loops and interchange the pieces, tiling the nest."""
        text = f"tile({first!r}, {second!r}, {first_factor}, {second_factor})"
        recipe = ("tile", (first, second, first_factor, second_factor), {})
        names = [self._loop(first, text), self._loop(second, text)]
        for name in names:
            if name not in self._order:
                raise ValueError(
                    f"{text}: {self._shown(name)} is a loop of a sum, which runs "
                    "inside one instance of its statement; a tiling takes two loops "
                    "of the statements"
                )
        if names[0] == names[1]:
            raise ValueError(
                f"{text}: a tiling needs two different loops, and "
                f"{first!r} and {second!r} are one loop"
            )
        first_name, second_name = names
        for factor in (first_factor, second_factor):
            _check_factor(factor)
        self._refuse_tagged(
            (first_name, second_name),
            text,
            "tile before tagging the loops the tiling makes",
        )
        draft = self._draft()
        outer_first, inner_first = f"{first_name}_outer", f"{first_name}_inner"
        outer_second, inner_second = f"{second_name}_outer", f"{second_name}_inner"
        if self._has_device_zeros():
            mapping = _reindexing(
                (first_name, second_name),
                (outer_first, outer_second, inner_first, inner_second),
                [
                    f"a0 = {first_factor} * b0 + b2",
                    f"0 <= b2 < {first_factor}",
                    f"a1 = {second_factor} * b1 + b3",
                    f"0 <= b3 < {second_factor}",
                ],
            )
            shared = self._move_visible_zeros(
                mapping,
                text,
                recipe,
                {
                    first_name: (outer_first, inner_first),
                    second_name: (outer_second, inner_second),
                },
            )
            if shared is not None:
                return shared
        self._reindex_into(
            draft,
            _reindexing(
                (first_name, second_name),
                (outer_first, inner_first, outer_second, inner_second),
                [
                    f"a0 = {first_factor} * b0 + b1",
                    f"0 <= b1 < {first_factor}",
                    f"a1 = {second_factor} * b2 + b3",
                    f"0 <= b3 < {second_factor}",
                ],
            ),
            text,
        )
        for iname, factor, outer, inner in (
            (first_name, first_factor, outer_first, inner_first),
            (second_name, second_factor, outer_second, inner_second),
        ):
            position = draft.order.index(iname)
            draft.order[position : position + 1] = [outer, inner]
            draft.children[iname] = (outer, inner)
            draft.kernel = _transformed(
                draft.kernel,
                lp.split_iname,
                iname,
                factor,
                inner_iname=inner,
                outer_iname=outer,
            )
        wanted = [outer_first, outer_second, inner_first, inner_second]
        positions = sorted(draft.order.index(iname) for iname in wanted)
        for position, iname in zip(positions, wanted, strict=True):
            draft.order[position] = iname
        return self._commit(draft, text, recipe)

    def tile_image(
        self, coordinates: Mapping, factors: Mapping, *, within: Sequence[Loop]
    ) -> Schedule:
        """Tile transformed coordinates and visit each tile in source coordinates."""
        from loopty.schedule.affine_handles import scoped_map

        if not isinstance(coordinates, Mapping) or not isinstance(factors, Mapping):
            raise TypeError("tile_image takes coordinate and tile-size mappings")
        inner = tuple(within)
        coords = {
            k: dict(v) if isinstance(v, Mapping) else v for k, v in coordinates.items()
        }
        sizes = dict(factors)
        text = f"tile_image({coords!r}, {sizes!r}, within={inner!r})"
        names = [self._loop(loop, text) for loop in inner]
        if not names or names != [name for name in self.order if name in names]:
            raise ValueError(f"{text}: within needs distinct loops in nest order")
        if not sizes or any(not isinstance(key, Loop) for key in sizes):
            raise ValueError(f"{text}: tile sizes must name the new tile loops")
        for size in sizes.values():
            if not isinstance(size, int) or isinstance(size, bool):
                raise TypeError(f"{text}: a tile size must be a positive integer")
            _check_factor(size)

        def tiled(axes: Mapping) -> dict:
            if not isinstance(axes, Mapping) or axes.keys() != sizes.keys():
                raise ValueError(f"{text}: each coordinate needs a matching tile size")
            if axes.keys() & set(inner):
                raise ValueError(f"{text}: tile and within coordinates share a name")
            for value in axes.values():
                if isinstance(value, bool) or not isinstance(
                    value, (int, Loop, LoopExpression, SizeExpression)
                ):
                    raise TypeError(f"{text}: a tile coordinate needs an index")
            return {k: axes[k] // size for k, size in sizes.items()} | {
                k: k for k in inner
            }

        if any(isinstance(v, Mapping) for v in coords.values()):
            combined = {key: tiled(axes) for key, axes in coords.items()}
        else:
            combined = tiled(coords)
        recorded, pieces, _, _ = scoped_map(self, combined)
        recipe = ("tile_image", (coords, sizes), {"within": inner})
        return self._moved(recorded, pieces, text, recipe)

    def skew(self, loop: Any, by: Any, factor: int = 1) -> Schedule:
        """Skew a loop by ``factor`` times another, making tiling legal."""
        text = f"skew({loop!r}, by={by!r}" + (
            f", factor={factor})" if factor != 1 else ")"
        )
        recipe = ("skew", (loop,), {"by": by, "factor": factor})
        iname = self._loop(loop, text)
        other = self._loop(by, text)
        for name in (iname, other):
            if name not in self._order:
                raise ValueError(
                    f"{text}: {self._shown(name)} is a loop of a sum, which runs "
                    "inside one instance of its statement; a skew takes loops of "
                    "the statements"
                )
        if iname == other:
            raise ValueError(
                f"{text}: a skew needs two different loops, and {loop!r} and "
                f"{by!r} are one loop"
            )
        draft = self._draft()
        mapping = _reindexing(
            (other, iname), (other, iname), ["b0 = a0", f"b1 = a1 + {factor} * a0"]
        )
        self._reindex_into(draft, mapping, text)
        self._affine_into(draft, mapping)
        return self._commit(draft, text, recipe)

    def affine(self, mapping: Any) -> Schedule:
        """Reindex loops along an injective affine map, checked like every cast."""
        if isinstance(mapping, Mapping):
            from loopty.schedule.affine_handles import scoped_map

            recorded, pieces, text, recipe = scoped_map(self, mapping)
            return self._moved(recorded, pieces, text, ("affine", (recipe,), {}))
        try:
            recorded, pieces = _as_maps(mapping)
        except ValueError as exc:
            hint = self._spelling_hint(mapping)
            if hint is None:
                raise
            raise ValueError(f"{exc}\n{hint}") from exc
        text = f"affine({recorded})"
        if pieces is not None:
            pieces = self._statements_named(pieces)
        return self._moved(recorded, pieces, text, ("affine", (recorded,), {}))

    def _moved(
        self,
        recorded: Any,
        pieces: Mapping[str, isl.Map] | None,
        text: str,
        recipe: tuple[str, tuple, dict],
        renamed: Mapping[str, str] | None = None,
        children: Mapping[str, tuple[str, str]] | None = None,
    ) -> Schedule:
        """The step that moves loops along one map, or a map per statement."""
        mapping = recorded if pieces is None else next(iter(pieces.values()))
        if pieces is None and self._has_device_zeros():
            shared = self._move_visible_zeros(mapping, text, recipe)
            if shared is not None:
                return shared
        draft = self._draft()
        self._reindex_into(draft, mapping, text, pieces, fusion=recipe[0] == "fuse")
        inputs = (
            _dim_names(mapping, isl.dim_type.in_)
            if pieces is None
            else _taken_loops(pieces.values(), draft.order)
        )
        outputs = _dim_names(mapping, isl.dim_type.out)
        tagged = sorted(name for name in inputs if name in draft.tags)
        if tagged:
            raise ValueError(
                f"{text}: {', '.join(self._shown(name) for name in tagged)} "
                "carries a tag; apply the map before tagging the loops it makes"
            )
        if children:
            draft.children.update(children)
        elif renamed is not None:
            draft.renamed.update(renamed)
        else:
            draft.made.extend(name for name in outputs if name not in inputs)
        positions = sorted(draft.order.index(name) for name in inputs)
        if len(outputs) == len(inputs):
            for position, name in zip(positions, outputs, strict=True):
                draft.order[position] = name
        else:
            kept = [name for name in draft.order if name not in inputs]
            first = positions[0]
            draft.order = [*kept[:first], *outputs, *kept[first:]]
        self._affine_into(draft, mapping, pieces)
        if (
            pieces is not None
            and len({_dim_names(piece, isl.dim_type.in_) for piece in pieces.values()})
            > 1
        ):
            draft.kernel = self._ordered_by_dependences(draft)
        return self._commit(draft, text, recipe)

    def _has_device_zeros(self) -> bool:
        return (
            self._target in _GPU_TARGETS
            and self._kernel is not None
            and bool(set(_zeros_ids(self._term)) - self._gone)
        )

    def _move_visible_zeros(
        self,
        mapping: isl.Map,
        text: str,
        recipe: tuple,
        children: Mapping[str, tuple[str, str]] | None = None,
    ) -> Schedule | None:
        """Apply the same coordinate map to visible padding and its actual writers."""
        if not self._has_device_zeros():
            return None
        entry = self._kernel.default_entrypoint
        inputs = _dim_names(mapping, isl.dim_type.in_)
        description = map_text_of(mapping)
        if description is None:
            return None
        pieces = {}
        for sid, coords in self._layout.coords.items():
            if sid in self._gone or not set(inputs).intersection(coords):
                continue
            if not set(inputs).issubset(coords):
                return None
            pieces[sid] = mapping

        def positions(insn):
            assignee = getattr(insn, "assignee", None)
            if not isinstance(assignee, prim.Subscript):
                return ()
            index = assignee.index_tuple
            # Require each transformed input loop to appear uniquely as a
            direct: dict[str, list[int]] = {}
            for pos, expr in enumerate(index):
                if isinstance(expr, prim.Variable):
                    direct.setdefault(expr.name, []).append(pos)
            slots: list[int] = []
            for inp in inputs:
                found = direct.get(inp)
                if not found or len(found) != 1:
                    return ()
                slots.append(found[0])
            return tuple(slots)

        changed = False
        for sid, array in _zeros_ids(self._term).items():
            if sid in self._gone or sid in pieces:
                continue
            zero = entry.id_to_insn.get(self._lowering.insn_ids[sid])
            if not isinstance(getattr(zero, "assignee", None), prim.Subscript):
                continue
            writers = [
                insn
                for insn in entry.instructions
                if insn.id != zero.id and array in insn.assignee_var_names()
            ]
            axes = {positions(writer) for writer in writers}
            if len(axes) != 1 or () in axes:
                continue
            slots = axes.pop()
            index = zero.assignee.index_tuple
            if max(slots) >= len(index) or any(
                not isinstance(index[i], prim.Variable) for i in slots
            ):
                continue
            own = tuple(index[i].name for i in slots)
            if len(set(own)) != len(own) or not set(own) <= zero.within_inames:
                continue
            piece = mapping
            for k, name in enumerate(own):
                piece = piece.set_dim_name(isl.dim_type.in_, k, name)
            pieces[sid] = describe(piece, dataclasses.replace(description, inputs=own))
            changed = True
        if not changed:
            return None
        try:
            result = self._moved(mapping, pieces, text, recipe, children=children)
        except (IllegalCast, ValueError):
            return None
        return result if result._kernel is not None else None

    def _ordered_by_dependences(self, draft: _Draft) -> Any:
        """The draft's kernel, its statements ordered as the dependences order them."""
        kernel = draft.kernel
        if kernel is None:
            return None
        total = self._deps_total
        statement_of = {insn: stmt for stmt, insn in self._lowering.insn_ids.items()}
        layout = self._origin_layout
        instances = {
            stmt_id: _embed(self._domains[stmt_id], layout.index(stmt_id), layout)
            for stmt_id in layout.stmt_ids
        }
        joined: set[frozenset[str]] = set()
        if total is not None:
            for first in layout.stmt_ids:
                for second in layout.stmt_ids:
                    if first == second:
                        continue
                    pairs = total.intersect_domain(
                        instances[first].align_params(total.get_space().domain())
                    ).intersect_range(
                        instances[second].align_params(total.get_space().range())
                    )
                    if not pairs.is_empty():
                        joined.add(frozenset((first, second)))
        current = _Layout(
            stmt_ids=self._layout.stmt_ids,
            coords=dict(draft.coords),
            order_ids=self._layout.order_ids,
        )
        position = _coefficients(
            current.ordered_stmt_ids, _nests(current, draft.order, {})
        )
        entry = kernel.default_entrypoint
        present = {
            statement_of[insn.id]: insn
            for insn in entry.instructions
            if insn.id in statement_of
        }
        touched = {
            stmt_id: (
                set(insn.assignee_var_names()),
                set(insn.assignee_var_names()) | set(insn.read_dependency_names()),
            )
            for stmt_id, insn in present.items()
        }
        insns = []
        for insn in entry.instructions:
            mine = statement_of.get(insn.id)
            if mine is None:
                insns.append(insn)
                continue
            kept = {other for other in insn.depends_on if other not in statement_of}
            free: set[str] = set()
            for theirs, other in present.items():
                if theirs == mine:
                    continue
                if frozenset((mine, theirs)) in joined:
                    if position[theirs] < position[mine]:
                        kept.add(other.id)
                    continue
                writes, reads = touched[mine]
                their_writes, their_reads = touched[theirs]
                if writes & their_reads or their_writes & reads:
                    free.add(other.id)
            insns.append(
                insn.copy(
                    depends_on=frozenset(kept),
                    no_sync_with=frozenset(
                        item for item in insn.no_sync_with if item[0] not in free
                    )
                    | frozenset((other, "any") for other in free),
                )
            )
        return kernel.with_kernel(entry.copy(instructions=insns))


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


    def assume(self, condition: Any) -> Schedule:
        """Take ``condition`` of the sizes as given: loopy's ``assume``, checked."""
        from lanky.ledger import Fact, Status
        from pymbolic import parse

        from loopty.backends.widths import assume_sizes

        if isinstance(condition, str):
            raise TypeError(self._condition_wanted(condition))
        if not isinstance(condition, Condition):
            raise TypeError(
                f"assume() takes a condition of the sizes, written with their "
                f"handles, such as {self._a_condition()}, not "
                f"{type(condition).__name__} {condition!r}"
            )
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
        sizes = set(self._term.sizes) | set(self._params)
        text = _assumption_text(expr, sizes, shown)
        names = sorted(sizes & set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", text)))
        assumed = isl.Set(f"[{', '.join(names)}] -> {{ : {text} }}")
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
            reductions = _lower.reductions_of(stmt.expr)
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


    def _commit(
        self,
        draft: _Draft,
        text: str,
        recipe: tuple[str, tuple, dict],
        leading: Sequence[Any] = (),
        gone: frozenset[str] = frozenset(),
        substituted: tuple[str, Any, tuple[Any, ...]] | None = None,
        cast: bool = True,
    ) -> Schedule:
        """Check one transformation and return the schedule it produces."""
        # the loops each loop of the source is after the step, which the
        # step's messages and the schedule's after it name loops by
        loops = self._moved_loops(draft, text)
        draft.shown = functools.partial(self._shown, loops=loops)
        layout = _Layout(
            stmt_ids=self._layout.stmt_ids,
            coords=dict(draft.coords),
            order_ids=self._layout.order_ids,
        )
        unordered = frozenset().union(*draft.outside.values())
        unchanged_schedule = (
            not cast
            and not gone
            and substituted is None
            and not draft.mappings
            and not draft.children
            and draft.coords == self._layout.coords
            and list(draft.order) == self._order
            and draft.tags == self._tags
            and draft.outside == self._outside
            and draft.atomic == self._atomic
            and {k: frozenset(v) for k, v in draft.parallel_reduce_axes.items()}
            == self._parallel_reduce_axes
        )
        if unchanged_schedule:
            prev_record = self._records[-1] if self._records else None
            record = Step(
                text=text,
                recipe=recipe,
                old=dict(self._layout.coords),
                new=dict(self._layout.coords),
                maps={},
                isl_maps={},
                order=tuple(draft.order),
                tags=dict(draft.tags),
                parent=self,
                assumptions=self._assumptions,
                exchange=prev_record.exchange if prev_record is not None else (),
                work=prev_record.work if prev_record is not None else None,
                unordered=unordered,
            )
            records = (*self._records, record)
            facts: list[Any] = list(leading)
            other = self._clone()
            other._loops = loops
            other._kernel = _transformed(
                draft.kernel,
                _with_priority,
                [
                    *_codegen_nests(self._layout, draft).values(),
                    *_sum_priorities(draft),
                ],
            )
            other._code, other._strides = _stepped(
                other._kernel, draft.order, draft.tags
            )
            if self._target in _GPU_TARGETS:
                other._code = _prepare_opencl_local(other._code)
            other._code_origin = other._code
            other._reassoc = frozenset(draft.reassoc)
            other._atomic = frozenset(draft.atomic)
            other._reductions = dict(draft.reductions)
            other._reduction_info = dict(draft.reduction_info)
            other._sums = dict(draft.sums)
            other._outside = dict(draft.outside)
            other._data_dependent = frozenset(draft.data_dependent)
            other._parallel_reduce_temps = tuple(draft.parallel_reduce_temps)
            other._parallel_reduce_axes = {
                stmt: frozenset(axes)
                for stmt, axes in draft.parallel_reduce_axes.items()
            }
            other._parallel_reduce_lanes = dict(draft.parallel_reduce_lanes)
            insert_pos = len(facts)
            leading_exact = {
                fact.id for fact in leading if fact.kind == "exactness"
            }
            for accumulated in sorted(set(draft.reassoc) - set(self._reassoc)):
                expected_id = self._fact_id(
                    "cast",
                    (*self._steps, recipe),
                    f"exactness:{accumulated}",
                    target=False,
                )
                if expected_id in leading_exact:
                    continue
                shown = self._shown_array(accumulated)
                facts.append(
                    self._fact(
                        "exactness",
                        f"the accumulation into {shown} is reassociated by "
                        f"{text}, so its result is compared at 'reassoc'",
                        status="decided",
                        witness=None,
                        detail=f"exactness of {accumulated} lowered to reassoc",
                        step=recipe,
                        about=accumulated,
                    )
                )
            other._history = (*self._history, text)
            other._steps = (*self._steps, recipe)
            other._step_texts = (*self._step_texts, self._call_text_cached(recipe))
            other._steps_at = (*self._steps_at, _called_at())
            other._records = records
            other._facts = (*self._facts, *facts)
            other._buildable_pending = (
                self, draft, text, recipe, tuple(facts), insert_pos
            )
            other._bind_exchange(unchanged_order_from=self)
            return other

        is_identity_step = not draft.mappings and layout.coords == self._layout.coords
        step = (
            None
            if is_identity_step
            else _step_map(self._layout, layout, draft.mappings)
        )
        # Where each instance runs on the launch grid, which the order leaves
        # out (see "Work items" in the module docstring).
        sums: dict[str, list[str]] = {}
        for name, key in draft.reductions.items():
            sums.setdefault(key.rsplit(":", 1)[0], []).append(name)
        work = _work_items(
            layout,
            draft.tags,
            draft.kernel,
            set(self._params) | set(self._term.sizes),
            sums,
            self._lowering.insn_ids,
            draft.parallel_reduce_axes,
        )
        if work is not None:
            # A missing local axis would duplicate a store across the group.
            # A local fence can order a read but cannot repair a write race.
            for window in self._windows.values():
                if window.scratchpad:
                    for axis in work.axes:
                        if axis.startswith("l.") and any(
                            work.loops[p.id][axis] is None
                            and axis not in work.summed.get(p.id, ())
                            for p in window.producers
                        ):
                            from loopty.schedule.storage import UnsupportedStoragePlan

                            raise UnsupportedStoragePlan(
                                f"{text}: scratchpad writer must cover "
                                f"local axis {axis}"
                            )
        record = Step(
            text=text,
            recipe=recipe,
            old=dict(self._layout.coords),
            new=dict(draft.coords),
            maps={
                stmt_id: map_text_of(mapping)
                for stmt_id, mapping in draft.mappings.items()
            },
            isl_maps=dict(draft.mappings),
            order=tuple(draft.order),
            tags=dict(draft.tags),
            parent=self,
            substitution=recipe[0] == "substitute",
            assumptions=self._assumptions,
            gone=gone,
            substituted=substituted,
            work=work,
            unordered=unordered,
        )
        records = (*self._records, record)

        facts: list[Any] = list(leading)

        if is_identity_step:
            verdict = isl_oracle.Verdict(True, None, "bijective on the domain")
            reindex = self._reindex
            instances = self._instances
        else:
            assert step is not None
            verdict = isl_oracle.is_bijection_on(step, self._instances)
            step = step.intersect_domain(self._instances)
        bijective_unproved = bool(verdict.unproved)
        if verdict.ok:
            bijective_status = "decided"
            message = ""
            bijective_extra: dict[str, Any] | None = None
        elif bijective_unproved:
            from loopty.verify.decided import CAUSE, Cause

            bijective_status = "undecided"
            quota_reason = verdict.reason or verdict.detail
            message = (
                f"{text} undecided: could not decide whether the reindexing is a "
                f"bijection on the instances of {self._term.name} within the isl "
                f"operation quota ({quota_reason})"
            )
            bijective_extra = {
                "unproved": True,
                "quota_exceeded": True,
                CAUSE: Cause.TIME_LIMIT.value,
            }
        else:
            bijective_status = "refuted"
            message = (
                f"{text} illegal: the reindexing is not a bijection on the "
                f"instances of {self._term.name}; {verdict.detail}"
            )
            bijective_extra = None
        facts.append(
            self._fact(
                "bijective",
                f"{text} renames the instances of {self._term.name} one for one",
                status=bijective_status,
                witness=verdict.witness,
                detail=verdict.detail,
                step=recipe,
                reason=message,
                term=Cast(
                    self._first(),
                    records,
                    "bijective",
                    refuted=bijective_status == "refuted",
                ),
                extra_provenance=bijective_extra,
            )
        )
        if not verdict.ok:
            raise IllegalCast(
                message,
                witness=verdict.witness,
                fact=facts[-1],
                instances=self._witnessed(verdict.witness),
            )

        if not is_identity_step:
            assert step is not None
            reindex = self._reindex.apply_range(step)
            instances = step.range()

        deps, total = self._per_work_item(reindex, work)
        deps, total = self._per_host_private(layout, draft, reindex, deps, total)
        if total is not None or self._updates:
            time = _time_map(layout, draft.order, draft.tags, unordered)
            schedule = reindex.apply_range(time).intersect_domain(self._origin)
        else:
            schedule = None
        overall = (
            isl_oracle.is_monotone(schedule, total)
            if total is not None
            else isl_oracle.Verdict(True, None, "no dependences to violate")
        )
        # Attribution costs one isl question per dependence, and is only needed
        # to explain a refusal, so it is asked only when there is one to explain.
        monotone_unproved = bool(overall.unproved)
        violated_value = False
        if overall.ok or monotone_unproved:
            bad = None
        else:
            from loopty.schedule.nest import settled_nest_of

            val_order = settled_nest_of(self._term).value_order
            if val_order is not None and schedule is not None:
                val_verdict = isl_oracle.is_monotone(schedule, val_order)
                violated_value = not val_verdict.ok
            bad = self._first_violation(schedule, deps)
        refused = bad is not None or not overall.ok
        refusal = None if bad is None else (bad[0], bad[1])
        witness = overall.witness if bad is None else bad[1]
        detail = overall.detail if bad is None else bad[2]
        monotone_extra: dict[str, Any] | None = None
        if bad is not None:
            message = self._render_violation(
                text, *bad, step=recipe[0], violated_value=violated_value
            )
        elif monotone_unproved:
            from loopty.verify.decided import CAUSE, Cause

            quota_reason = overall.reason or overall.detail
            message = (
                f"{text} undecided: could not decide whether the order after {text} "
                f"preserves the dependences of {self._term.name} within the isl "
                f"operation quota ({quota_reason})"
            )
            monotone_extra = {
                "unproved": True,
                "quota_exceeded": True,
                CAUSE: Cause.TIME_LIMIT.value,
            }
        elif refused:
            message = f"{text} illegal: {overall.detail}"
        else:
            message = ""
        exchanges: set[str] = set()
        if not refused and work is not None:
            crossing = self._first_crossing(
                text, reindex, work, deps, total, exchanges=exchanges
            )
            if crossing is not None:
                refused = True
                message, witness, detail, refusal = crossing
        within = "" if work is None else ", within one work item"
        support = self._layout_ids
        if exchanges and not refused:
            arrays = tuple(sorted(exchanges))
            record = dataclasses.replace(record, exchange=arrays)
            records = (*self._records, record)
            within = ", within a group for the exchange and one item otherwise"
            # A candidate is never returned without checking and retaining
            # its Loopy linearization in _bind_exchange below.
            fence = self._exchange_fact(arrays, text, recipe, self._assumption_ids)
            facts.append(fence)
            support = (*support, fence.id)
        monotone_status = (
            "undecided"
            if monotone_unproved
            else "refuted"
            if refused
            else "decided"
        )
        facts.append(
            self._fact(
                "monotone",
                f"the order after {text} runs every dependence of "
                f"{self._term.name} forward{within}",
                status=monotone_status,
                witness=witness,
                detail=detail,
                step=recipe,
                reason=message,
                rests_on=support,
                term=Cast(
                    self._first(),
                    records,
                    "monotone",
                    refusal=refusal,
                    refuted=monotone_status == "refuted",
                ),
                extra_provenance=monotone_extra,
            )
        )
        if refused:
            raise IllegalCast(
                message,
                witness=witness,
                fact=facts[-1],
                instances=self._witnessed(witness),
            )
        self._check_host_iterations(text, recipe, layout, draft, reindex, deps, total)
        concurrent = self._concurrent_updates(
            text, schedule, reindex, work, draft, exchanges=exchanges
        )
        if concurrent is not None:
            message, witness, detail, oracle, array = concurrent
            facts.append(
                self._fact(
                    "disjoint-writes",
                    f"two updates of {self._shown_array(array)} that run at the "
                    f"same time after {text} update distinct cells",
                    status="refuted",
                    witness=witness,
                    detail=detail,
                    step=recipe,
                    oracle=oracle,
                    reason=message,
                    about=array,
                    term=(
                        Cast(
                            self._first(), records, "disjoint-writes",
                            refusal=(array, witness), refuted=True,
                        )
                        if oracle == "isl"
                        else _obligations_isl_only(
                            "the updates select a cell read from an array on this "
                            "input, witnessed by the native trace"
                        )
                    ),
                )
            )
            raise IllegalCast(
                message,
                witness=witness,
                fact=facts[-1],
                instances=self._witnessed(witness),
            )

        other = self._clone()
        other._loops = loops
        other._layout = layout
        other._instances = instances
        other._reindex = reindex
        other._order = list(draft.order)
        other._tags = dict(draft.tags)
        if draft.children:
            origins = dict(self._iname_origin)
            for parent, kids in draft.children.items():
                root_origin = origins.get(parent, parent)
                for kid in kids:
                    origins[kid] = root_origin
            other._iname_origin = origins
        other._kernel = _transformed(
            draft.kernel,
            _with_priority,
            [
                *_codegen_nests(layout, draft).values(),
                *_sum_priorities(draft),
            ],
        )
        other._code, other._strides = _stepped(
            other._kernel, draft.order, draft.tags
        )
        if self._target in _GPU_TARGETS:
            other._code = _prepare_opencl_local(other._code)
        other._code_origin = other._code
        other._reassoc = frozenset(draft.reassoc)
        other._atomic = frozenset(draft.atomic)
        other._reductions = dict(draft.reductions)
        other._reduction_info = dict(draft.reduction_info)
        other._sums = dict(draft.sums)
        other._outside = dict(draft.outside)
        other._data_dependent = frozenset(draft.data_dependent)
        other._parallel_reduce_temps = tuple(draft.parallel_reduce_temps)
        other._parallel_reduce_axes = {
            stmt: frozenset(axes)
            for stmt, axes in draft.parallel_reduce_axes.items()
        }
        other._parallel_reduce_lanes = dict(draft.parallel_reduce_lanes)
        insert_pos = len(facts)
        leading_exact = {
            fact.id
            for fact in leading
            if fact.kind == "exactness"
        }
        for accumulated in sorted(set(draft.reassoc) - set(self._reassoc)):
            expected_id = self._fact_id(
                "cast",
                (*self._steps, recipe),
                f"exactness:{accumulated}",
                target=False,
            )
            if expected_id in leading_exact:
                continue
            shown = self._shown_array(accumulated)
            statement = (
                f"atomic updates of {shown} run at the same time after "
                f"{text}, so their sum is reassociated and compared at 'reassoc'"
                if accumulated in draft.concurrent
                else f"the accumulation into {shown} is reassociated by "
                f"{text}, so its result is compared at 'reassoc'"
            )
            facts.append(
                self._fact(
                    "exactness",
                    statement,
                    status="decided",
                    witness=None,
                    detail=f"exactness of {accumulated} lowered to reassoc",
                    step=recipe,
                    about=accumulated,
                )
            )
        if not cast:
            kept_facts = []
            new_insert = 0
            for idx_f, fact in enumerate(facts):
                if fact.kind not in ("bijective", "monotone"):
                    if idx_f < insert_pos:
                        new_insert += 1
                    kept_facts.append(fact)
            facts = kept_facts
            insert_pos = new_insert
        other._history = (*self._history, text)
        other._steps = (*self._steps, recipe)
        other._step_texts = (*self._step_texts, self._call_text_cached(recipe))
        other._steps_at = (*self._steps_at, _called_at())
        other._records = records
        other._facts = (*self._facts, *facts)
        other._buildable_pending = (
            self, draft, text, recipe, tuple(facts), insert_pos
        )
        other._check_aliased(text)
        other._bind_exchange()
        return other

    def _exchange_fact(
        self,
        arrays: tuple[str, ...],
        text: str,
        recipe: tuple[str, tuple, dict],
        assumptions: tuple[str, ...],
    ) -> Any:
        names = ", ".join(arrays)
        detail = (
            "two uniform phases in one linearized OpenCL launch"
            if len(arrays) == 1
            else (
                f"uniform cooperative phases for {names} "
                "in one linearized OpenCL launch"
            )
        )
        return self._fact(
            "local-barriers",
            f"the launch after {text} fences {names} before read and any reuse",
            status="decided",
            witness=None,
            detail=detail,
            step=recipe,
            oracle="loopy-linearization",
            rests_on=assumptions,
        )

    def _bind_exchange(self, *, unchanged_order_from: Schedule | None = None) -> None:
        """Check the exact backend schedule passed to code generation."""
        arrays = self._records[-1].exchange if self._records else ()
        pr_temps = (
            self._parallel_reduce_temps
            if (
                self._target in _GPU_TARGETS
                and self._code is not None
                and self.buildable[0]
            )
            else ()
        )
        if not arrays and not pr_temps:
            return
        from loopty.verify.cooperative import verify_local_barriers

        self._checked_exchange = verify_local_barriers(
            self, arrays=arrays, local_temps=pr_temps
        )
        self._hoisted = (self._code, self._checked_exchange.unit)
        # An assumption or storage step has no new monotone cast, but
        # its code needs a fresh check under the current assumptions.
        if unchanged_order_from is not None and arrays:
            fence = unchanged_order_from._exchange_fact(
                arrays, self._history[-1], self._steps[-1], self._assumption_ids
            )
            self._facts = (*self._facts, fence)
        elif pr_temps and not arrays:
            step_recipe = self._steps[-1] if self._steps else None
            parent = self._records[-1].parent if self._records else None
            if (
                parent is not None
                and self._history
                and step_recipe is not None
            ):
                expected_id = parent._fact_id(
                    "cast",
                    (*parent._steps, step_recipe),
                    "local-barriers",
                    target=True,
                )
                already = any(fact.id == expected_id for fact in self._facts)
                if not already:
                    names = ", ".join(pr_temps)
                    n_bars = len(self._checked_exchange.barrier_positions)
                    fence = parent._fact(
                        "local-barriers",
                        f"the launch after {self._history[-1]} fences local "
                        f"reduction buffer {names} with {n_bars} uniform "
                        "barrier(s)",
                        status="decided",
                        witness=None,
                        detail=(
                            "verified uniform CLK_LOCAL_MEM_FENCE barriers and "
                            f"race-free tree stages for {names}"
                        ),
                        step=step_recipe,
                        oracle="loopy-linearization",
                        rests_on=self._assumption_ids,
                    )
                    self._facts = (*self._facts, fence)

    def _compute_unbuildable(
        self, parent: Schedule, draft: _Draft, text: str
    ) -> str | None:
        if draft.kernel is None:
            if draft.unbuildable:
                return draft.unbuildable
            parent._ensure_buildable()
            return parent._unbuildable
        reason = _unbuildable_reason(
            draft,
            code_kernel=(self._code if parent._target in _GPU_TARGETS else None),
        )
        if reason is None and draft.target in _GPU_TARGETS:
            reason = _scoped_opencl_reason(self._code or self._kernel, parent._term)
        for iname, tag in draft.tags.items():
            if reason or tag not in _C_SIMD_TAGS:
                continue
            width = None
            for step, args, _ in reversed(parent._steps):
                if step != "split":
                    continue
                try:
                    inner = self._loop(args[0].inner, text)
                except ValueError:
                    continue
                if inner == iname:
                    width = args[1]
                    break
            if draft.target not in _C_TARGETS or width is None:
                reason = f"{tag} needs the inner half of a fixed-width split on C"
            elif tag == "omp_simd" and width == 1:
                reason = "omp_simd needs at least two lanes"
            elif not _full_simd_lanes(
                draft.kernel.default_entrypoint, iname, width
            ):
                reason = f"{tag} needs all {width} lanes in each active split block"
        return reason

    def _ensure_buildable(self) -> None:
        pending = self.__dict__.get("_buildable_pending")
        if pending is None:
            return
        parent, draft, text, recipe, own_facts, insert_pos = pending
        self._buildable_pending = None
        reason = self._compute_unbuildable(parent, draft, text)
        if reason is None:
            self._unbuildable = None
            self._unbuildable_step = None
            if any(f.kind == "buildable" for f in self._facts):
                self._facts = tuple(f for f in self._facts if f.kind != "buildable")
            return
        parent._ensure_buildable()
        self._unbuildable = reason
        if reason != parent._unbuildable or parent._unbuildable_step is None:
            self._unbuildable_step = text
        else:
            self._unbuildable_step = parent._unbuildable_step
        earlier = parent._facts
        own = list(own_facts)
        if reason != parent._unbuildable:
            earlier = tuple(f for f in earlier if f.kind != "buildable")
            own.insert(
                insert_pos,
                parent._fact(
                    "buildable",
                    f"{parent._target} code can be generated for "
                    f"{parent._term.name} after {text}",
                    status="refuted",
                    witness=None,
                    detail=reason,
                    step=recipe,
                    oracle="loopy-target",
                    reason=reason,
                ),
            )
        self._facts = (*earlier, *own)

    def _buildable_into(
        self,
        other: Schedule,
        draft: _Draft,
        text: str,
        recipe: tuple[str, tuple, dict],
        facts: list[Any],
    ) -> tuple[Any, ...]:
        """Ask whether ``other`` can be built, and return the facts it keeps."""
        self._ensure_buildable()
        reason = other._compute_unbuildable(self, draft, text)
        other._unbuildable = reason
        if reason is None:
            other._unbuildable_step = None
        elif reason != self._unbuildable or self._unbuildable_step is None:
            other._unbuildable_step = text
        else:
            other._unbuildable_step = self._unbuildable_step
        earlier = self._facts
        if reason != self._unbuildable:
            earlier = tuple(fact for fact in earlier if fact.kind != "buildable")
            if reason is not None:
                facts.append(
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
                    )
                )
        return earlier

    def _first(self) -> Schedule:
        """The schedule the steps start from: this one, before any step."""
        return self._records[0].parent if self._records else self

    def _private_windows(self) -> frozenset[str]:
        """The arrays kept in a window every work item has its own of."""
        return frozenset(
            name for name, window in self._windows.items() if window.private
        )

    def _shared(
        self, dep: _Dep, reindex: isl.Map, work: _WorkItems, axis: str
    ) -> isl.Map:
        """``{ a -> b }``: the pairs whose two accesses share a work item of ``axi..."""
        a, b = work.placements(dep, axis)
        src_idx = self._layout.index(dep.source)
        sink_idx = self._layout.index(dep.sink)
        first = reindex.fix_val(isl.dim_type.in_, 0, src_idx).apply_range(a)
        second = reindex.fix_val(isl.dim_type.in_, 0, sink_idx).apply_range(b)
        return first.apply_range(second.reverse())

    @staticmethod
    def _some_start(relation: isl.Map, work: _WorkItems) -> isl.Map:
        """``relation`` for some start of each loop loopy cannot say the start of."""
        for name in work.hidden:
            names = relation.get_var_names(isl.dim_type.param)
            if name in names:
                at = names.index(name)
                relation = relation.project_out(isl.dim_type.param, at, 1)
        return relation

    def _per_host_private(
        self,
        layout: _Layout,
        draft: _Draft,
        reindex: isl.Map,
        deps: tuple[_Dep, ...],
        total: isl.Map | None,
    ) -> tuple[tuple[_Dep, ...], isl.Map | None]:
        """Drop cross-iteration slot conflicts on host-privatized OpenMP windows."""
        if (
            self._target != "c"
            or total is None
            or not self._windows
            or not any(tag in _HOST_TAGS for tag in draft.tags.values())
        ):
            return deps, total
        private = self._private_windows()
        if not private:
            return deps, total
        cur_deps = deps
        cur_total = total
        for name, _siblings, same in _host_iterations(
            layout, draft.order, draft.tags, reindex
        ):
            local = {
                array
                for array, window in self._windows.items()
                if array in private
                and all(
                    name in layout.coords[s.id]
                    for s in (*window.producers, *window.readers)
                )
            }
            if not local or cur_total is None:
                continue
            kept: list[_Dep] = []
            removed: isl.Map | None = None
            for dep in cur_deps:
                if dep.array not in local or (
                    dep.window is None and dep.kind == "raw"
                ):
                    kept.append(dep)
                    continue
                same_aligned = same.align_params(dep.relation.get_space())
                rel_aligned = dep.relation.align_params(same_aligned.get_space())
                mine = rel_aligned.intersect(same_aligned).coalesce()
                apart = rel_aligned.subtract(same_aligned).coalesce()
                if not mine.is_empty():
                    kept.append(dataclasses.replace(dep, relation=mine))
                if not apart.is_empty():
                    removed = apart if removed is None else removed.union(apart)
            if removed is None:
                continue
            needed = _union(dep.relation for dep in kept)
            if needed is not None:
                removed = removed.subtract(needed)
            cur_deps = tuple(kept)
            cur_total = cur_total.align_params(removed.get_space())
            removed = removed.align_params(cur_total.get_space())
            cur_total = cur_total.subtract(removed).coalesce()
        return cur_deps, cur_total

    def _check_host_iterations(
        self, text, recipe, layout, draft, reindex, deps, total
    ) -> None:
        """Enforce OpenMP independence beyond logical serial time."""
        if total is None and not self._updates:
            return
        for name, siblings, same in _host_iterations(
            layout, draft.order, draft.tags, reindex
        ):
            # Host temporaries written and read entirely in the loop are
            local = {
                array
                for array, window in self._windows.items()
                if all(
                    name in layout.coords[s.id]
                    for s in (*window.producers, *window.readers)
                )
            }
            conflict = None if total is None else total.intersect(siblings)
            if (
                not local
                and not self._updates
                and (conflict is None or conflict.is_empty())
            ):
                continue
            for dep in (*deps, *self._updates, None):
                lost = False
                if dep is None:
                    if conflict is None or conflict.is_empty():
                        break
                    pairs = conflict
                else:
                    if (
                        dep.kind == "update"
                        and draft.tags.get(name) == "threads"
                        and dep.array in draft.atomic
                    ):
                        if not dep.relation.intersect(siblings).is_empty() and (
                            dep.source not in self._term.integer_accumulations
                            or dep.sink not in self._term.integer_accumulations
                        ):
                            draft.reassoc.add(dep.array)
                        continue
                    pairs = dep.relation.intersect(siblings)
                    if (
                        pairs.is_empty()
                        and dep.kind == "raw"
                        and dep.window is None
                        and dep.array in local
                    ):
                        pairs = dep.relation.subtract(same)
                        lost = True
                    if pairs.is_empty():
                        continue
                witness = self._pair_in(pairs)
                instances = self._witnessed(witness)
                if dep is None:
                    reason = "a required dependence crosses iterations"
                else:
                    first, second = dep.verbs()
                    reason = (
                        f"{instances[0]} {first} {self._shown_array(dep.array)}, "
                        f"{second} by {instances[1]}"
                    )
                why = (
                    "the private window does not survive between invocations"
                    if lost
                    else (
                        "different iterations run in no order; make the updates "
                        f"atomic, with atomic({draft.show_array(dep.array)}) "
                        "before this step"
                        if dep is not None
                        and dep.kind == "update"
                        and draft.tags.get(name) == "threads"
                        else "different iterations run in no order"
                    )
                )
                storage_note = ""
                if (
                    dep is not None
                    and not lost
                    and dep.window is None
                    and dep.kind in ("war", "waw")
                ):
                    from loopty.schedule.nest import settled_nest_of
                    from loopty.schedule.values import storage_refusal_hint

                    val_order = settled_nest_of(self._term).value_order
                    has_val = (
                        val_order is not None
                        and not val_order.intersect(siblings).is_empty()
                    )
                    storage_note = storage_refusal_hint(
                        self, dep, violated_value=has_val
                    )
                detail = f"{reason}. On {draft.show(name)}, {why}{storage_note}"
                message = f"{text} illegal: {detail}"
                raise IllegalCast(
                    message,
                    witness=witness,
                    instances=instances,
                    fact=self._fact(
                        "host-independence",
                        f"iterations of {draft.show(name)} are independent",
                        status="refuted",
                        witness=witness,
                        detail=detail,
                        step=recipe,
                        reason=message,
                        term=_obligations_isl_only(
                            "OpenMP iteration and private storage scope"
                        ),
                    ),
                )

    def _per_work_item(
        self, reindex: isl.Map, work: _WorkItems | None
    ) -> tuple[tuple[_Dep, ...], isl.Map | None]:
        """The dependences a step is checked against, and their union."""
        deps, total = self._deps, self._deps_total
        private = self._private_windows()
        if work is None or total is None or not self._windows:
            return deps, total
        # A work-group scratchpad separates groups, never lanes of a group.
        groups = tuple(axis for axis in work.axes if axis.startswith("g."))
        scratch = {w.array for w in self._windows.values() if w.scratchpad}
        kept: list[_Dep] = []
        changed = False
        removed: isl.Map | None = None
        need_subtract = bool(self._flow_note)
        shared_cache: dict[tuple[str, str, str, str, tuple[str, ...]], isl.Map] = {}
        for dep in deps:
            axes = work.axes if dep.array in private else (
                groups if dep.array in scratch else ()
            )
            if not axes or (dep.window is None and dep.kind == "raw"):
                kept.append(dep)
                continue
            cache_key = (
                dep.source,
                dep.sink,
                dep.source_part,
                dep.sink_part,
                axes,
            )
            shared = shared_cache.get(cache_key)
            if shared is None:
                for axis in axes:
                    one = self._shared(dep, reindex, work, axis)
                    shared = one if shared is None else shared.intersect(one)
                assert shared is not None  # there is an axis
                shared = self._some_start(shared, work)
                shared_cache[cache_key] = shared
            mine = dep.relation.intersect(shared).coalesce()
            if not mine.is_empty():
                kept.append(dataclasses.replace(dep, relation=mine))
            if need_subtract:
                apart = dep.relation.subtract(shared).coalesce()
                if not apart.is_empty():
                    changed = True
                    removed = apart if removed is None else removed.union(apart)
            elif not dep.relation.is_subset(shared):
                changed = True
        if not changed:
            return deps, total
        needed = _union(dep.relation for dep in kept)
        if not need_subtract:
            return tuple(kept), needed
        assert removed is not None
        if needed is not None:
            removed = removed.subtract(needed)
        return tuple(kept), total.subtract(removed).coalesce()

    def _stored_elsewhere(
        self, dep: _Dep, reindex: isl.Map, work: _WorkItems, axis: str
    ) -> isl.Map:
        """The reads of a cell of a work item's own window that its store is not on."""
        a, b = work.placements(dep, axis)
        src_idx = self._layout.index(dep.source)
        sink_idx = self._layout.index(dep.sink)
        stores = reindex.fix_val(isl.dim_type.in_, 0, src_idx).apply_range(a)
        reads = reindex.fix_val(isl.dim_type.in_, 0, sink_idx).apply_range(b)
        elsewhere = isl.Map.universe(stores.get_space()).subtract(stores)
        missed = elsewhere.apply_range(reads.reverse())
        return self._some_start(dep.relation.intersect(missed), work).coalesce()

    def _first_violation(
        self, schedule: isl.Map, deps: Sequence[_Dep] | None = None
    ) -> tuple[_Dep, tuple, str, Any] | None:
        """The first dependence the new order runs backwards, with its witness."""

        def backwards() -> Iterator[tuple[_Dep, isl.Map, str]]:
            for dep in self._deps if deps is None else deps:
                verdict = isl_oracle.is_monotone(schedule, dep.relation)
                if not verdict.ok and not verdict.unproved:
                    yield dep, self._violating(schedule, dep), verdict.detail

        return self._first_named(backwards())

    def _first_named(
        self, backwards: Iterable[tuple[_Dep, isl.Map, str]]
    ) -> tuple[_Dep, tuple, str, Any] | None:
        """The dependence run backwards that a refusal names, with its witness."""
        deferred: list[tuple[_Dep, isl.Map, str]] = []
        for dep, violating, detail in backwards:
            if not _widened(dep):
                return dep, self._pair_in(violating), detail, None
            real = self._real_pair(dep, violating, drawn=False)
            if real is not None:
                return dep, real[0], detail, real[1]
            deferred.append((dep, violating, detail))
        for dep, violating, detail in deferred:
            real = self._real_pair(dep, violating, drawn=True)
            if real is not None:
                return dep, real[0], detail, real[1]
        if deferred:
            dep, violating, detail = deferred[0]
            return dep, self._pair_in(violating), detail, None
        return None

    def _violating(self, schedule: isl.Map, dep: _Dep) -> isl.Map:
        """The pairs of ``dep`` that ``schedule`` runs the other way round."""
        relation = dep.relation.subtract(
            isl.Map.identity(dep.relation.get_space().domain().map_from_set())
        )
        timed = relation.apply_domain(schedule).apply_range(schedule)
        lex = isl.Map.lex_lt(timed.get_space().domain())
        violating_times = timed.subtract(lex)
        inverse = schedule.reverse()
        return (
            violating_times.apply_domain(inverse)
            .apply_range(inverse)
            .intersect(relation)
        )

    def _witness(self, schedule: isl.Map, dep: _Dep) -> tuple:
        """A concrete violating pair, with the size parameters instantiated."""
        return self._pair_in(self._violating(schedule, dep))


    def _concurrent_updates(
        self,
        text: str,
        schedule: isl.Map,
        reindex: isl.Map,
        work: _WorkItems | None,
        draft: _Draft,
        *,
        exchanges: set[str] | None = None,
    ) -> tuple[str, tuple, str, str, str] | None:
        """Updates of one cell the step runs at the same time, or reorders."""
        if not self._updates:
            return None
        same = schedule.apply_range(schedule.reverse())
        offending: list[tuple[_Dep, list[tuple[str | None, isl.Map]]]] = []
        for dep in self._updates:
            relation = dep.relation
            timed = relation.apply_domain(schedule).apply_range(schedule)
            later = isl.Map.lex_gt(timed.get_space().domain())
            reordered = not timed.intersect(later).is_empty()
            together = relation.intersect(same)
            apart: list[tuple[str, isl.Map]] = []
            if work is not None:
                src_idx = self._layout.index(dep.source)
                sink_idx = self._layout.index(dep.sink)
                for axis in work.axes:
                    if (
                        exchanges
                        and dep.array in exchanges
                        and axis.startswith("l.")
                        and dep.source != dep.sink
                    ):
                        continue
                    crossing = relation.intersect(
                        _apart(
                            reindex,
                            work.placed("", axis),
                            source_index=src_idx,
                            sink_index=sink_idx,
                        )
                    )
                    if not crossing.is_empty():
                        apart.append((axis, crossing))
            concurrent = not together.is_empty() or bool(apart)
            if concurrent and dep.array not in draft.atomic:
                ways: list[tuple[str | None, isl.Map]] = list(apart)
                if not together.is_empty():
                    ways.append((None, together))
                offending.append((dep, ways))
                continue
            if concurrent:
                draft.concurrent.add(dep.array)
            if (concurrent or reordered) and (
                dep.source not in self._term.integer_accumulations
                or dep.sink not in self._term.integer_accumulations
            ):
                draft.reassoc.add(dep.array)
        if offending:
            return self._render_concurrent(text, offending, draft, work)
        return None

    def _render_concurrent(
        self,
        text: str,
        offending: Sequence[tuple[_Dep, Sequence[tuple[str | None, isl.Map]]]],
        draft: _Draft,
        work: _WorkItems | None,
    ) -> tuple[str, tuple, str, str, str]:
        """The refusal of two updates of one cell that a step runs at once."""
        chosen: tuple[_Dep, Sequence[tuple[str | None, isl.Map]], Any] | None = None
        for drawn in (False, True):
            for dep, ways in offending:
                if not _widened(dep):
                    if not drawn:
                        chosen = (dep, ways, None)
                        break
                    continue
                real = self._real_pair(
                    dep, *(relation for _, relation in ways), drawn=drawn
                )
                if real is not None:
                    chosen = (dep, ways, real)
                    break
            if chosen is not None:
                break
        if chosen is None:
            dep, ways = offending[0]
            chosen = (dep, ways, None)
        dep, ways, real = chosen
        axis, violating = ways[0]
        found = None
        if real is not None:
            witness, found = real
            axis = ways[found.relation][0]
        else:
            witness = self._pair_in(violating)
        (source_id, source_coords), (sink_id, sink_coords), params = witness
        cell, at, note = self._cell_and_sizes(dep, source_coords, params, found)
        oracle = "isl" if found is None else "native"
        if axis is None:
            loops = []
            for stmt_id in dict.fromkeys((source_id, sink_id)):
                for name in draft.coords.get(stmt_id, ()):
                    tag = draft.tags.get(name, "")
                    shown = f"{draft.show(name)} ({tag})"
                    if parallel_tag(tag) and shown not in loops:
                        loops.append(shown)
            how = (
                f"the {'loop' if len(loops) == 1 else 'loops'} "
                f"{' and '.join(loops)} {'leaves' if len(loops) == 1 else 'leave'} "
                "them in no order"
            )
        else:
            assert work is not None
            names = [
                draft.show(name)
                for name in dict.fromkeys(
                    (work.loops[source_id][axis], work.loops[sink_id][axis])
                )
                if name is not None
            ]
            how = (
                f"the {'loop' if len(names) == 1 else 'loops'} "
                f"{' and '.join(names) or 'of the statements'} on {axis} "
                f"{'runs' if len(names) == 1 else 'run'} them on two work items"
            )
        first, second = self._named(
            (source_id, source_coords), (sink_id, sink_coords)
        )
        if second.startswith("the same statement at "):
            # one statement's two instances: R[...] = ... (f.py:3) at c=0
            # and at c=1
            second = second.removeprefix("the same statement ")
        message = (
            f"{text} illegal: {first} and {second} both update {cell}{at}, and "
            f"{how}, so one can overwrite what the other added; make the "
            f"updates atomic, with atomic({draft.show_array(dep.array)}) before "
            f"this step{note}"
        )
        detail = f"two updates of {draft.show_array(dep.array)} run at the same time"
        return message, witness, detail, oracle, dep.array

    def _real_pair(
        self, dep: _Dep, *violating: isl.Map, drawn: bool | None = None
    ) -> tuple[tuple, Any] | None:
        """A pair of ``violating`` that touches one cell on an example input."""
        if not _widened(dep):
            return None
        from loopty.verify.faithful import carried_collisions, collisions

        kinds = {
            "raw": ("write", "read"),
            "war": ("read", "write"),
            "waw": ("write", "write"),
            "update": ("write", "write"),
        }[dep.kind]

        def wanted(first: Any, second: Any) -> bool:
            return (first.stmt, second.stmt) == (dep.source, dep.sink) and (
                first.kind,
                second.kind,
            ) == kinds

        for logged in self._example_logs(drawn):
            fixed = [_at_sizes(relation, logged.sizes) for relation in violating]
            found_pairs = (
                carried_collisions(self._term, logged, dep)
                if dep.through else collisions(self._term, logged, dep.array, wanted)
            )
            for found in itertools.islice(found_pairs, _PAIRS_ASKED):
                for position, relation in enumerate(fixed):
                    if self._holds(relation, found.first, found.second):
                        witness = (
                            (found.first[0], dict(found.first[1])),
                            (found.second[0], dict(found.second[1])),
                            dict(logged.sizes),
                        )
                        return witness, dataclasses.replace(found, relation=position)
        return None

    def _holds(
        self,
        relation: isl.Map,
        first: tuple[str, Mapping[str, int]],
        second: tuple[str, Mapping[str, int]],
    ) -> bool:
        """Whether ``relation``, at an input's sizes, holds of two instances."""
        layout = self._origin_layout
        ctx = relation.get_ctx()

        def point(space: Any, instance: tuple[str, Mapping[str, int]]) -> Any:
            stmt_id, coords = instance
            values = [layout.index(stmt_id), *coords.values()]
            values += [0] * (layout.width + 1 - len(values))
            out = isl.Set.universe(space)
            for position, value in enumerate(values):
                out = out.fix_val(
                    isl.dim_type.set, position, isl.Val.int_from_si(ctx, int(value))
                )
            return out

        try:
            pairs = relation.intersect_domain(
                point(relation.domain().get_space(), first)
            ).intersect_range(point(relation.range().get_space(), second))
            return not pairs.is_empty()
        except isl.Error:
            return False

    def _example_logs(self, drawn: bool | None = None) -> Iterator[Any]:
        """What the term touched on each example input, logged once."""
        cache = self._logged
        if "logs" not in cache:
            cache["logs"] = self._log_inputs()
        for logged, sampled in cache["logs"]:
            if drawn is None or drawn == sampled:
                yield logged

    def _log_inputs(self) -> list[tuple[Any, bool]]:
        """Each input of :meth:`_example_logs`, logged, and whether it was drawn."""
        from loopty.ir.interpret import interpret
        from loopty.verify.faithful import (
            MAX_INSTANCES,
            Logged,
            _copy,
            _inputs,
            _sizes_of,
        )

        sources: list[tuple[str, Any, bool]] = []
        if self._examples is not None:
            sources.append(
                ("the schedule's example inputs", dict(self._examples), False)
            )
        if hasattr(self._source, "fn"):
            try:
                for label, arguments, record in _inputs(self._source, self._term):
                    if not isinstance(arguments, str):
                        sources.append((label, arguments, record is not None))
            except Exception:  # noqa: BLE001 - an input not made is passed over
                pass
        logs: list[tuple[Any, bool]] = []
        for label, arguments, sampled in sources:
            log: list[Any] = []
            copies = {name: _copy(value) for name, value in arguments.items()}
            try:
                with np.errstate(all="ignore"):
                    interpret(self._term, copies, limit=MAX_INSTANCES, log=log)
            except Exception:  # noqa: BLE001 - an input not interpreted is passed over
                continue
            logs.append((Logged(label, _sizes_of(self._term, arguments), log), sampled))
        return logs


    def _pair_in(self, relation: isl.Map) -> tuple:
        """One pair of instances ``relation`` holds, named, and its sizes."""
        bad = self._at_hint(relation)
        n_params = bad.dim(isl.dim_type.param)
        n_in = bad.dim(isl.dim_type.in_)
        wrapped = bad.wrap()
        if n_params:
            wrapped = wrapped.move_dims(
                isl.dim_type.set, 0, isl.dim_type.param, 0, n_params
            )
        point = isl_oracle.sample_point(wrapped)
        if point is None:  # pragma: no cover - the map is known to be non-empty
            return ()
        params = dict(
            zip(
                bad.get_var_names(isl.dim_type.param),
                point[:n_params],
                strict=False,
            )
        )
        source = point[n_params : n_params + n_in]
        sink = point[n_params + n_in :]
        return (self._name_instance(source), self._name_instance(sink), params)

    def _statements(self) -> dict[str, Stmt]:
        """The term's statements by id, which a refusal names its instances by."""
        return {stmt.id: stmt for stmt in self._term.stmts}

    def _named(self, *instances: tuple[str, dict[str, int]]) -> list[str]:
        """Instances as a refusal names them (:func:`loopty.ir.source.instances_text`).
        """
        return instances_text(self._statement_names(), *instances)

    def _witnessed(self, witness: Any) -> tuple[str, ...]:
        """A refusal's witness, its instances as its message names them."""
        if not isinstance(witness, tuple) or len(witness) < 2:
            return ()
        *instances, sizes = witness
        if not isinstance(sizes, Mapping) or not all(
            isinstance(instance, tuple)
            and len(instance) == 2
            and isinstance(instance[0], str)
            and isinstance(instance[1], Mapping)
            for instance in instances
        ):
            return ()
        try:
            return tuple(self._named(*instances))
        except Exception:  # noqa: BLE001 - the witness by its ids still stands
            return ()

    def _name_instance(self, point: Sequence[int]) -> tuple[str, dict[str, int]]:
        """A uniform-space point read back as ``(statement id, coordinates)``."""
        stmt_id = self._origin_layout.stmt_ids[int(point[0])]
        coords = self._origin_layout.coords[stmt_id]
        return stmt_id, {
            iname: int(value)
            for iname, value in zip(coords, point[1:], strict=False)
        }

    def _render_violation(
        self,
        text: str,
        dep: _Dep,
        witness: tuple,
        _: str,
        found: Any = None,
        step: str = "",
        *,
        violated_value: bool = True,
    ) -> str:
        """The rejection message: which instance, which cell, which way round."""
        if not witness:  # pragma: no cover - a violation always has a witness
            return f"{text} illegal: {dep.kind} on {dep.array} runs backwards"
        (source_id, source_coords), (sink_id, sink_coords), params = witness
        source_verb, sink_verb = dep.verbs()
        cell, at, note = self._cell_and_sizes(dep, source_coords, params, found)
        if dep.window is not None:
            # a window's pair, and the fix: take the window after the step,
            # which a tag that drops the order it is kept over has none of
            pair = _slot_pair_text(dep, witness, self._statements(), now=True)
            window = self._windows.get(dep.array)
            fix = (
                "a window keeps the order it was taken in, so take it after this "
                "step"
                if step not in ("tag", "on_groups", "on_items")
                else f"{self._shown_array(dep.array)} is kept in a window over the "
                "order this tag drops"
                if window is None or window.private
                else f"{self._shown_array(dep.array)} is kept in a window over the "
                "order this tag "
                "drops, one for every work item since its size is not a number "
                "(in global memory on OpenCL); a window of a number of cells is "
                "each work item's own"
            )
            if window is not None and window.scratchpad:
                fix = "work items in one group share this scratchpad slot"
            return f"{text} illegal: {pair}{at}; {fix}"
        first, second = self._named(
            (source_id, source_coords), (sink_id, sink_coords)
        )
        storage_note = ""
        if not violated_value and dep.kind in ("war", "waw"):
            from loopty.schedule.values import storage_refusal_hint

            storage_note = storage_refusal_hint(
                self, dep, violated_value=violated_value
            )
        return (
            f"{text} illegal: {first} {source_verb} {cell}, {sink_verb} by "
            f"{second}, scheduled earlier{at}{note}{storage_note}"
        )

    def _cell_and_sizes(
        self, dep: _Dep, coords: dict[str, int], params: dict[str, int], found: Any
    ) -> tuple[str, str, str]:
        """The cell a refusal names, where its pair was read off, and a note."""
        if dep.array in dict(self._term.checks):
            # the flag a checked point sets, which no line of the source names
            cell = "the check's flag"
            if found is not None:
                return cell, f" on {found.at}{found.where}", ""
            return cell, self._sizes_shown(params), ""
        if found is not None:
            return found.cell_text, f" on {found.at}{found.where}", ""
        cell = f"{dep.array}[{_cell_text(dep.source_indices, coords, params)}]"
        if any(flag == dep.array for flag, _message in self._term.checks):
            # a checked point's flag, one cell no line of the file names
            cell = self._shown_array(dep.array)
        at = self._sizes_shown(params)
        note = ""
        if _widened(dep):
            why = (
                f"no example input connects that read of {dep.through} to a "
                f"producer read and a conflicting write of {dep.array}"
                if dep.through
                else "no example input has two such instances on one cell"
            )
            note = (
                f". The pair is isl's: the cell {_subscript_text(dep, self._term)} "
                f"is read from an array, which isl cannot follow, and {why}"
            )
        return cell, at, note

    def _sizes_shown(self, params: dict[str, int]) -> str:
        """`` (at nb=1, isl's choice)``: the sizes a pair was read off at."""
        return _sizes_text(params, self._sizes, dict(self._term.reflected))

    def _at_hint(self, obj: Any) -> Any:
        """``obj`` with the sizes fixed at the hint, if it has a point there."""
        if not self._sizes:
            return obj
        names = obj.get_var_names(isl.dim_type.param)
        fixed = obj
        for name, value in self._sizes.items():
            if name in names:
                fixed = fixed.fix_val(
                    isl.dim_type.param,
                    names.index(name),
                    isl.Val.int_from_si(obj.get_ctx(), value),
                )
        return obj if fixed.is_empty() else fixed

    def _first_crossing(
        self,
        text: str,
        reindex: isl.Map,
        work: _WorkItems,
        deps: Sequence[_Dep] | None = None,
        total: isl.Map | None = None,
        *,
        exchanges: set[str] | None = None,
    ) -> tuple[str, tuple, str, _WorkItemRefusal | None] | None:
        """A dependence the schedule puts on two work items, or ``None``."""
        if deps is None:
            deps, total = self._deps, self._deps_total
        crossed = False
        spread: dict[str, isl.Map] = {}
        if total is not None:
            total = total.subtract(
                isl.Map.identity(total.get_space().domain().map_from_set())
            )
            spread = {
                axis: _apart(reindex, work.spread[axis]) for axis in work.axes
            }
            crossed = any(
                not total.intersect(spread[axis]).is_empty() for axis in work.axes
            )
        private = self._private_windows()
        # The zeros of a program's array go where the statements that store
        zeros = _zeros_ids(self._term)
        ordered = sorted(
            deps if crossed else (),
            key=lambda dep: dep.source in zeros or dep.sink in zeros,
        )
        for dep in (*ordered, *self._within):
            for axis in work.axes:
                if dep.array in private:
                    # two work items keep two windows: only a read can miss
                    # a store, made on a work item it is not on
                    if dep.window is not None or dep.kind != "raw":
                        continue
                    elsewhere = self._stored_elsewhere(dep, reindex, work, axis)
                    if elsewhere.is_empty():
                        continue
                    return self._render_crossing(
                        text, dataclasses.replace(dep, relation=elsewhere), axis,
                        reindex, work,
                    )
                apart = _apart(
                    reindex,
                    *work.placements(dep, axis),
                    source_index=self._layout.index(dep.source),
                    sink_index=self._layout.index(dep.sink),
                )
                if dep.relation.intersect(apart).is_empty():
                    continue
                # Defer only inter-statement, intra-group scratchpad
                window = self._windows.get(dep.array)
                scoped = self._term.scoped_temp(dep.array)
                is_local_scratchpad = (window is not None and window.scratchpad) or (
                    self._target in _GPU_TARGETS
                    and scoped is not None
                    and scoped.memory == "local"
                )
                if (
                    exchanges is not None
                    and is_local_scratchpad
                    and axis.startswith("l.")
                    and dep.source != dep.sink
                    and dep.source_part in ("", "sum")
                    and dep.sink_part in ("", "sum")
                ):
                    exchanges.add(dep.array)
                    continue
                return self._render_crossing(text, dep, axis, reindex, work)
        if not crossed or total is None:
            return None
        mine = _union(dep.relation for dep in deps)
        others = total if mine is None else total.subtract(mine)
        for axis in work.axes:
            crossing = others.intersect(spread[axis])
            if crossing.is_empty():
                continue
            return self._unattributed_crossing(  # pragma: no cover - see below
                text, crossing, axis, reindex, work
            )
        return None

    def _unattributed_crossing(
        self,
        text: str,
        relation: isl.Map,
        axis: str,
        reindex: isl.Map,
        work: _WorkItems,
    ) -> tuple[str, tuple, str, None]:  # pragma: no cover - loopy.flow agrees here
        """A crossing only ``loopy.flow``'s dependences have, which name no cell."""
        spread = work.spread[axis]
        witness, _, _ = self._crossing_witness(
            relation, axis, reindex, work, spread, spread
        )
        message = (
            f"{text} illegal: a dependence loopty.ir.flow finds joins two work "
            f"items of {axis}, and nothing in a kernel orders two work items "
            "through global memory"
        )
        return message, witness, f"a dependence joins two work items of {axis}", None

    def _crossing_witness(
        self,
        relation: isl.Map,
        axis: str,
        reindex: isl.Map,
        work: _WorkItems,
        source: isl.Map,
        sink: isl.Map,
    ) -> tuple[tuple, tuple[int, int], dict[str, int]]:
        """A pair of ``relation`` on two work items of ``axis``, and the two."""
        pairs = (
            reindex.apply_range(source)
            .product(reindex.apply_range(sink))
            .intersect_domain(relation.wrap())
            .intersect_range(isl.Map(_OTHER_WORK_ITEM).wrap())
        )
        full = pairs.wrap().flatten()
        points = full
        for name in work.hidden:
            names = points.get_var_names(isl.dim_type.param)
            if name in names:
                points = points.project_out(isl.dim_type.param, names.index(name), 1)
        points = self._at_hint(points)
        n_params = points.dim(isl.dim_type.param)
        names = points.get_var_names(isl.dim_type.param)
        if n_params:
            points = points.move_dims(
                isl.dim_type.set, 0, isl.dim_type.param, 0, n_params
            )
        point = isl_oracle.sample_point(points)
        if point is None:  # pragma: no cover - the pairs are known to be there
            return (), (0, 0), {}
        params = dict(zip(names, point[:n_params], strict=True))
        width = self._origin_layout.width + 1
        values = point[n_params:]
        source_instance = self._name_instance(values[:width])
        sink_instance = self._name_instance(values[width : 2 * width])
        hidden = {}
        if work.hidden:
            fixed = full
            for k, value in enumerate(values):
                fixed = fixed.fix_val(isl.dim_type.set, k, value)
            for name, value in params.items():
                k = fixed.find_dim_by_name(isl.dim_type.param, name)
                fixed = fixed.fix_val(isl.dim_type.param, k, value)
            hidden = {
                name: value
                for name, value in isl_oracle.sample_parameters(fixed).items()
                if name in work.hidden
            }
        items = values[2 * width], values[2 * width + 1]
        return (source_instance, sink_instance, params), items, hidden

    def _render_crossing(
        self, text: str, dep: _Dep, axis: str, reindex: isl.Map, work: _WorkItems
    ) -> tuple[str, tuple, str, _WorkItemRefusal]:
        """The refusal of a dependence between two work items, and its witness."""
        witness, (first, second), hidden = self._crossing_witness(
            dep.relation,
            axis,
            reindex,
            work,
            *work.placements(dep, axis),
        )
        refusal = _WorkItemRefusal(dep, witness, axis, (first, second), hidden)
        apart = dep.relation.intersect(
            _apart(
                reindex,
                *work.placements(dep, axis),
            )
        )
        real = self._real_pair(dep, apart)
        found = None
        if real is not None:
            witness, found = real
            first = second = None
        (source_id, source_coords), (sink_id, sink_coords), params = witness
        source_loop = work.loops[source_id][axis]
        sink_loop = work.loops[sink_id][axis]
        hints: list[str] = []
        if source_loop is None or sink_loop is None:
            # each access by what it does, as the pair named them: "the
            # write is in a sum", where the pair said who writes and where
            roles = {
                "raw": ("the write", "the read"),
                "war": ("the read", "the write"),
                "waw": ("the first write", "the second write"),
            }[dep.kind]
            everywhere: list[str] = []
            # the statements of those, for the zeros among them
            everywhere_ids: list[str] = []
            parts: list[str] = []
            body_a, body_b = work.body_items(dep, axis)
            for stmt_id, loop, part, role, body in (
                (source_id, source_loop, dep.source_part, roles[0], body_a),
                (sink_id, sink_loop, dep.sink_part, roles[1], body_b),
            ):
                if loop is not None:
                    continue
                if axis not in work.summed[stmt_id]:
                    if not everywhere:
                        parts.append("")
                    everywhere.append(role)
                    everywhere_ids.append(stmt_id)
                elif part == "":
                    item = work.result_items.get((stmt_id, axis))
                    where = "one work item" if item is None else f"work item {item}"
                    parts.append(
                        f"{role} is on {where} of {axis}, once its sum "
                        f"on {axis} is done"
                    )
                elif body is not None:
                    parts.append(
                        f"{role} of the shared cell runs on work item {body} of {axis}"
                    )
                elif part == "sum":
                    parts.append(f"{role} is in a sum, on every work item of {axis}")
                else:
                    parts.append(
                        f"{role} is for the length of a row, on every work item "
                        f"of {axis}"
                    )
            if everywhere:
                both = len(everywhere) > 1
                parts[parts.index("")] = (
                    f"{' and '.join(everywhere)} {'are' if both else 'is'} in no "
                    f"loop on {axis}, so on every work item of it"
                )
                # zeros the tag could not place (see _zeros_tags): why, and
                # why they are there at all (see _drop_unseen_zeros)
                zeros = _zeros_ids(self._term)
                for stmt_id in dict.fromkeys(everywhere_ids):
                    if stmt_id in zeros:
                        hints.append(self._kept_zeros_hint(zeros[stmt_id], axis))
            how = "; ".join(parts)
        else:
            one = source_loop == sink_loop
            loops = (
                self._shown(source_loop)
                if one
                else f"{self._shown(source_loop)} and {self._shown(sink_loop)}"
            )
            which = (
                f"work items {first} and {second} of it"
                if {source_loop, sink_loop} <= work.known and first is not None
                else "two work items of it"
            )
            how = (
                f"the {'loop' if one else 'loops'} {loops} on {axis} "
                f"{'runs' if one else 'run'} them on {which}"
            )
        source_verb, sink_verb = dep.verbs()
        cell, at, note = self._cell_and_sizes(dep, source_coords, params, found)
        window = self._windows.get(dep.array)
        if dep.window is None:
            first, second = self._named(
                (source_id, source_coords), (sink_id, sink_coords)
            )
            pair = f"{first} {source_verb} {cell}, {sink_verb} by {second}"
            why = (
                f"each work item keeps a window of {self._shown_array(dep.array)} "
                "of its own, which no other work item sees"
                if window is not None and window.private
                else "nothing in a kernel orders two work items through global "
                "memory"
            )
        else:
            pair = _slot_pair_text(dep, witness, self._statements())
            why = (
                f"a window of {self._shown_array(dep.array)} whose size is not a "
                "number is one for every work item (in global memory on OpenCL), "
                "so its slots are "
                "shared by them, which nothing orders; a window of a number of "
                "cells is each work item's own"
            )
        if window is not None and window.scratchpad:
            why = "scratchpad transfers between work items require synchronization"
        storage_note = ""
        if dep.window is None and dep.kind in ("war", "waw"):
            from loopty.schedule.nest import settled_nest_of
            from loopty.schedule.values import storage_refusal_hint

            val_order = settled_nest_of(self._term).value_order
            has_val = (
                val_order is not None
                and not val_order.intersect(
                    _apart(reindex, work.spread[axis])
                ).is_empty()
            )
            storage_note = storage_refusal_hint(
                self, dep, violated_value=has_val
            )
        message = (
            f"{text} illegal: {pair} on another work item{at}: {how}, and {why}"
            f"{note}{storage_note}{''.join(hints)}"
        )
        detail = (
            f"a {dep.kind} dependence on {dep.array} joins two work items of {axis}"
        )
        return message, witness, detail, refusal


    def _fact(
        self,
        kind: str,
        statement: str,
        status: str,
        witness: Any,
        detail: str,
        step: tuple[str, tuple, dict],
        oracle: str = "isl",
        reason: str = "",
        about: str = "",
        rests_on: tuple[str, ...] = (),
        term: Any = None,
        extra_provenance: Mapping[str, Any] | None = None,
    ) -> Any:
        """One ledger entry for one question about one step."""
        from lanky.ledger import Fact, Status

        is_undecided = status in ("assumed", "undecided")
        provenance: dict[str, Any] = {
            "oracle": oracle,
            "detail": detail,
            "dependences": self._flow_note,
            "target": self._target,
        }
        if witness:
            provenance["witness"] = witness
        if status == "refuted" or is_undecided:
            provenance["reason"] = reason or detail
        if extra_provenance:
            provenance.update(extra_provenance)
        suffix = f":{about}" if about else ""
        if kind in ("bijective", "monotone"):
            # decided where the sizes are as assumed (see assume)
            rests_on = (*rests_on, *self._assumption_ids)
        fact = Fact(
            # what a step means is the same on every target, and a schedule
            # retargeted shares those facts; what the target builds is not
            id=self._fact_id(
                "cast",
                (*self._steps, step),
                f"{kind}{suffix}",
                target=kind in ("buildable", "local-barriers"),
            ),
            kind=kind,
            statement=statement,
            term=term,
            status=(
                Status.REFUTED
                if status == "refuted"
                else Status.ASSUMED
                if is_undecided
                else Status.DECIDED
            ),
            decided_by=None if is_undecided else oracle,
            provenance=provenance,
            where=_called_at() or self._kernel_where(),
            owner=self._term.name,
            rests_on=rests_on,
        )
        if status == "undecided":
            from loopty.verify.decided import as_decided

            return as_decided(fact)
        return fact

    def facts(self) -> tuple:
        """Facts of the steps taken so far: term steps' rows, casts', and precision."""
        from loopty.ir.packing import place_fact

        self._ensure_buildable()
        steps = (
            *self.__dict__.get("_rewrites", ()),
            *self.__dict__.get("_precomputes", ()),
            *self.__dict__.get("_tabulates", ()),
            *self.__dict__.get("_implementations", ()),
        )
        rows = tuple(fact for step in steps for fact in step.facts(self))
        prec_facts = self.__dict__.get("_precision_facts", ())
        pack_facts = self.__dict__.get("_pack_facts", ())
        domains = self._term.array_types
        places = (
            place_fact(name, domains[name].domain, self._handles.name)
            for name, storage in self._layouts.items()
            if isinstance(storage, str) and storage == "packed" and name in domains
        )
        deriv_facts = self.__dict__.get("_derivation_facts", ())
        return (
            *deriv_facts,
            *rows,
            *self._facts,
            *self._float32_facts(),
            *prec_facts,
            *pack_facts,
            *(fact for fact in places if fact is not None),
        )

    def prove_value(self, /, **inputs: Any) -> Any:
        """The right value of the scheduled kernel on small inputs, proved by Lean.

        ``print(sched.prove_value(x=x, w=w))`` says what the kernel has to give, and
        whether every compiler has to return exactly that. ``judge`` of the result
        compares a compiled run with it. See :mod:`loopty.verify.right_value`.
        """
        from loopty.verify.right_value import right_value

        return right_value(self, inputs)

    def cross_check(self, /, **inputs: Any) -> Any:
        """Compare what every compiler and device here makes of the schedule.

        ``print(sched.cross_check())`` chooses small whole numbers that fit the types
        of the kernel, runs plain Python, loopty's interpreter, and every C compiler,
        WebAssembly toolchain and OpenCL device here, and compares the results. If one
        is wrong it says whether the compiler or loopty is at fault and what avoids it,
        and writes a small file that shows the fault without loopty. The answer is true
        if no result is wrong. See :mod:`loopty.backends.cross_check`.
        """
        from loopty.backends.cross_check import cross_check

        return cross_check(self, inputs)

    @property
    def tile_plan(self) -> Any:
        """Return the :class:`~loopty.perf.autotile.TilePlan` from :meth:`auto_tile`."""
        return self.__dict__.get("_tile_plan")

    @property
    def pack_specs(self) -> tuple[Any, ...]:
        """Return checked BLIS :class:`~loopty.schedule.pack.PanelPackSpec` entries."""
        return self.__dict__.get("_pack_specs", ())

    def pack(
        self,
        *handles: Any,
        tile: Any = None,
        micro_tile: Any = None,
        scope: Any = None,
        align: int | None = None,
        k_unroll: int | None = None,
        prefetch: bool | None = None,
        omp_schedule: str | None = None,
        simd_width_bits: int | None = None,
        parallel: bool | None = None,
    ) -> Schedule:
        """Pack polyhedral-domain arrays or apply checked BLIS panel packing.

        When called with only positional handles (no ``tile``/``scope``/BLIS
        options), stores ``Where``/``Sigma``/union arrays packed row-by-row.
        When any panel-packing option (``tile``, ``micro_tile``, ``scope``,
        ``align``, ``k_unroll``, ``prefetch``, ``omp_schedule``,
        ``simd_width_bits``, ``parallel``) is provided, verifies packing index
        bijection and bounds via ISL and lowers to a 64-byte-aligned BLIS
        panel-packed microkernel.
        """
        if all(
            opt is None
            for opt in (
                tile,
                micro_tile,
                scope,
                align,
                k_unroll,
                prefetch,
                omp_schedule,
                simd_width_bits,
                parallel,
            )
        ):
            return super().pack(*handles)
        from loopty.schedule.pack import apply_panel_pack

        return apply_panel_pack(
            self,
            handles,
            tile=tile,
            micro_tile=micro_tile,
            scope=scope,
            align=align,
            k_unroll=k_unroll,
            prefetch=prefetch,
            omp_schedule=omp_schedule,
            simd_width_bits=simd_width_bits,
            parallel=parallel,
        )

    def auto_tile(
        self,
        device: Any = None,
        *,
        pack: bool = True,
        shapes: Mapping[str, int] | None = None,
        k_unroll: int | None = None,
        omp_schedule: str = "static",
        prefetch: bool = True,
        host_isa: bool = True,
    ) -> Schedule:
        """Automatically derive and apply hardware-optimal tiles from ``device``."""
        from loopty.perf.autotile import auto_tile

        return auto_tile(
            self,
            device=device,
            pack=pack,
            shapes=shapes,
            k_unroll=k_unroll,
            omp_schedule=omp_schedule,
            prefetch=prefetch,
            host_isa=host_isa,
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
        per_block_scale: bool = False,
        strict: bool = True,
        error_model: str = "worst_case",
        allow_non_ieee: bool = False,
    ) -> Schedule:
        """Transform a ``Real``/polymorphic schedule into a checked target precision.

        Verifies dynamic-range safety, reduction accumulator width, and Higham
        mixed-precision error bounds before lowering. Refuses unsafe precision
        drops with :class:`~loopty.verify.precision.PrecisionBudgetError` when
        ``strict=True``.
        """
        from loopty.verify.precision import transform_schedule_precision

        return transform_schedule_precision(
            self,
            spec,
            accum=accum,
            bounds=bounds,
            tol=tol,
            reduction_len=reduction_len,
            cond_est=cond_est,
            per_block_scale=per_block_scale,
            strict=strict,
            error_model=error_model,  # type: ignore[arg-type]
            allow_non_ieee=allow_non_ieee,
        )

    def batch(
        self,
        axis_name: str,
        size_sym: Any,
        *,
        layout: str = "trailing",
        shared_arrays: Iterable[Any] | None = None,
    ) -> Schedule:
        """Lift this schedule by a new batch axis ``axis_name: Fin[size_sym]``.

        The kernel then computes ``size_sym`` right-hand sides in one call. The
        arrays in ``shared_arrays`` keep their shape, and every other one gets the
        axis, last or, with ``layout="leading"``, first. Without ``shared_arrays``
        the index arrays, the row lengths and the operators are shared, and
        ``source.shared_arrays`` says which those are.
        """
        from loopty.schedule.batch_lift import batch_schedule

        return batch_schedule(
            self,
            axis_name,
            size_sym,
            layout=layout,
            shared_arrays=shared_arrays,
        )

    def split_complex(self) -> Schedule:
        """Compute a complex kernel in real arithmetic, on two arrays for each one.

        The build takes the arrays of the kernel as it is written. ``run(w=w)``
        copies the parts of a complex ``w`` in, and out again where the kernel
        stores into ``w``. ``run(w=(w_re, w_im))`` copies nothing.
        """
        from loopty.schedule.split_complex import split_complex_schedule

        return split_complex_schedule(self)

    def fold_symmetric(
        self,
        axis: Any,
        *,
        parity: str = "even_odd",
        matrix: Any = None,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> Schedule:
        """Fold a symmetric contraction along ``axis`` into even/odd halves.

        Halves contraction FLOPs per folded axis (2x in 1D, 4x in 2D, 8x in 3D)
        with compile-time and runtime symmetry witnesses, refusing non-symmetric
        matrices.
        """
        from loopty.schedule.algebraic import fold_symmetric_schedule

        return fold_symmetric_schedule(
            self,
            axis,
            parity=parity,
            matrix=matrix,
            rtol=rtol,
            atol=atol,
        )

    def ring_buffer(
        self,
        buf: str | Any,
        axis: str | Any,
        *,
        window: int | None = None,
        mode: str = "registers",
    ) -> Schedule:
        """Compact a recurrence/sliding-window temporary ``buf`` along ``axis``.

        Uses ISL to infer the exact read-after-write lookback distance (setting
        ``window = max_distance + 1`` when ``window is None``), proves no live
        slot is clobbered (``0 REFUTED``), and lowers into either explicit
        shift-register temporaries (``mode="registers"``, ``window <= 4``) or a
        modulo ring buffer ``scratch[k % window, ...]`` (``mode="modulo"``).
        ``unroll(axis, window)`` after that one leaves no modulo.

        The loop may run upward or downward, ``for k in reversed(x.dom)``, and start
        values may be stored in front of it. An array of the caller's keeps every
        value the loop stores; only the loop's reads take the window. A window that
        is too short is refused with the read that breaks it (docs/recurrences.md).
        """
        from loopty.schedule.ring_buffer import ring_buffer_schedule

        return ring_buffer_schedule(
            self,
            buf,
            axis,
            window=window,
            mode=mode,  # type: ignore[arg-type]
        )

    @property
    def derivation_report(self) -> Any:
        """Return the :class:`~loopty.derive.DerivationReport` if derived."""
        return self.__dict__.get("_derivation_report")

    @property
    def ring_buffers(self) -> dict[str, Any]:
        """Return metadata for buffers compacted by :meth:`ring_buffer`."""
        return dict(self.__dict__.get("_ring_buffers", {}))

    def precision_report(self) -> Any:
        """Return the :class:`~loopty.verify.precision.PrecisionReport` for this
        schedule."""
        from loopty.verify.precision import schedule_precision_report

        return schedule_precision_report(self)

    def artifact_facts(self, arguments: Mapping[str, Any] | None = None) -> tuple:
        """What the compiled library of this schedule does, read off the build."""
        from loopty.verify.artifact import artifact_facts

        return artifact_facts(self, arguments)

    def quantize(
        self,
        arg: Any,
        scheme: Any = "Q8_0",
        *,
        k_tile: int | None = None,
        name: str | None = None,
    ) -> Any:
        """Lower a floating-point weight matrix ``arg`` into a block-quantized sch..."""
        from loopty.schedule.quantize import quantize_kernel

        arg_name = arg if isinstance(arg, str) else getattr(arg, "name", str(arg))
        return quantize_kernel(
            self,
            arg_name,
            scheme,
            target=self.target,
            k_tile=k_tile,
            name=name,
        )

    def quantize_storage(
        self,
        array: Any,
        storage_dtype: Any = "fp16",
        *,
        scale: str | None = "per_row",
        compute_dtype: Any = "fp32",
    ) -> Schedule:
        """Keep an input in ``fp16``, ``bf16`` or ``int8``, and read it as a float.

        ``schedule.quantize_storage(k.w)`` reads ``w_fp16[i, j] * w_scale[i]`` where
        the kernel says ``w[i, j]``. ``scale`` is ``"per_row"``, one factor for each
        run of the last index, ``"per_array"``, or ``None``. The build takes ``w``
        and rounds it at every call, or takes what :meth:`store` made of it once.
        ``facts()`` and ``precision_report()`` say how far a stored number is from
        the one it was made from.
        """
        from loopty.schedule.quantize_storage import quantize_storage

        return quantize_storage(
            self, array, storage_dtype=storage_dtype, scale=scale,
            compute_dtype=compute_dtype,
        )

    def store(self, **arrays: Any) -> Any:
        """An array in the storage of :meth:`quantize_storage`, to pass many times."""
        from loopty.schedule.quantize_storage import store

        return store(self, arrays)

    def tile_waterfall(
        self,
        loop: Any,
        widths: Sequence[int] = (8, 4, 1),
        *,
        hoist: str | Sequence[str] | None = None,
        name: str | None = None,
    ) -> Any:
        """Decompose ``loop`` into ISL-proved disjoint, exhaustive greedy strips."""
        from loopty.schedule.waterfall import tile_waterfall

        return tile_waterfall(
            self, loop, widths=widths, hoist=hoist, target=self.target, name=name
        )

    def specialize_when(
        self,
        guard: Any,
        transform: Any,
        fallback_transform: Any = None,
        *,
        label: str | None = None,
        name: str | None = None,
        verify_equivalence: bool = True,
        require_disjoint: bool = False,
    ) -> Any:
        """Create a Timsort-style checked
        :class:`~loopty.schedule.guards.DispatchSchedule`."""
        from loopty.schedule.guards import specialize_when

        return specialize_when(
            self,
            guard,
            transform,
            fallback_transform=fallback_transform,
            label=label,
            name=name,
            verify_equivalence=verify_equivalence,
            require_disjoint=require_disjoint,
        )

    def fast_path(
        self,
        guard: Any,
        transform: Any,
        fallback_transform: Any = None,
        *,
        label: str | None = None,
        name: str | None = None,
        verify_equivalence: bool = True,
        require_disjoint: bool = False,
    ) -> Any:
        """Ergonomic alias for :meth:`specialize_when`."""
        return self.specialize_when(
            guard,
            transform,
            fallback_transform=fallback_transform,
            label=label,
            name=name,
            verify_equivalence=verify_equivalence,
            require_disjoint=require_disjoint,
        )

    def minimal_order(self) -> Any:
        """The minimal order the mathematics requires, separated from storage reuse.

        Always computed on the kernel as written (before loop steps). Print the
        result to see which pairs are required by values, which come only from
        storage reuse (with ``sched.rename(...)`` hints), and which loops are free.
        """
        from loopty.schedule.values import minimal_order

        return minimal_order(self)

    def rename(
        self,
        array: Any,
        *,
        along: Any = None,
        name: str | None = None,
    ) -> Schedule:
        """Give reused storage of ``array`` its own array (checked by ISL).

        Works on scratch arrays (splitting disjoint writes or expanding along an
        enclosing loop via ``along=``) and on output parameters whose earlier
        values are only used inside (keeping the parameter's final values intact).
        """
        from loopty.schedule.values import rename_schedule

        return rename_schedule(self, array, along=along, name=name)

    def certify(
        self, *, timeout: float = 600, flags: Sequence[str] = ()
    ) -> Any:
        """What Lean proves of this schedule for all sizes, one verdict a step.

        Nothing else calls this, so a build does not wait for Lean. ``flags``
        names any extra compiler flags (such as ``"-ffast-math"``) so rounding
        bounds can report when a flag breaks the standard rounding model. See
        :mod:`loopty.schedule.certificate`.
        """
        from loopty.schedule.certificate import certify

        return certify(self, timeout=timeout, flags=flags)

    def roofline(
        self,
        profile: Any = None,
        *,
        shapes: Mapping[str, int] | None = None,
        code: str | None = None,
    ) -> Any:
        """Compute a 3-layer hardware-pipe roofline + Little's-Law report."""
        from loopty.perf.roofline import analyze_roofline

        return analyze_roofline(self, profile, shapes=shapes, code=code)

    def suggest_optimizations(
        self,
        profile: Any = None,
        *,
        shapes: Mapping[str, int] | None = None,
    ) -> Any:
        """Discover polyhedral and hardware-pipe optimization opportunities."""
        from loopty.perf.roofline import suggest_optimizations

        return suggest_optimizations(self, profile, shapes=shapes)

    def check_contracts(
        self,
        contracts: Sequence[Any],
        *,
        profile: Any = None,
        shapes: Mapping[str, int] | None = None,
        code: str | None = None,
        compiler_stats: Mapping[str, Any] | None = None,
    ) -> Any:
        """Verify declarative performance ``contracts`` against this schedule."""
        from loopty.verify.contracts import check_contracts

        return check_contracts(
            self,
            contracts,
            profile=profile,
            shapes=shapes,
            code=code,
            compiler_stats=compiler_stats,
        )

    def enforce_contracts(
        self,
        contracts: Sequence[Any],
        *,
        profile: Any = None,
        shapes: Mapping[str, int] | None = None,
        code: str | None = None,
        compiler_stats: Mapping[str, Any] | None = None,
    ) -> Any:
        """Verify ``contracts`` and raise PerformanceContractError on failure."""
        from loopty.verify.contracts import enforce_contracts

        return enforce_contracts(
            self,
            contracts,
            profile=profile,
            shapes=shapes,
            code=code,
            compiler_stats=compiler_stats,
        )

    def profile(
        self,
        inputs: Mapping[str, Any],
        *,
        device_profile: Any = None,
        flops: float | None = None,
        bytes_moved: float | None = None,
        dtype_ablation_fn: Any = None,
        warmup: int = 2,
        repeats: int = 7,
        queue: Any = None,
        collect_compiler_feedback: bool = False,
    ) -> Any:
        """Profile this schedule against empirically calibrated device ceilings."""
        from loopty.perf.profiler import profile_kernel

        return profile_kernel(
            self,
            inputs,
            target=self.target,
            queue=queue,
            device_profile=device_profile,
            flops=flops,
            bytes_moved=bytes_moved,
            dtype_ablation_fn=dtype_ablation_fn,
            warmup=warmup,
            repeats=repeats,
            collect_compiler_feedback=collect_compiler_feedback,
        )

    def distribute_mpi(
        self,
        axis: int = 0,
        *,
        halo: int | tuple[int, int] = (0, 0),
        periodic: bool = False,
        distributed_inputs: Sequence[str] | None = None,
        halo_inputs: Sequence[str] | None = None,
        distributed_outputs: Sequence[str] | None = None,
        halo_offset_arg: str | None = None,
        reduce_op: str | None = None,
        backend: str = "native_c",
        compile_kwargs: Mapping[str, Any] | None = None,
        use_isl: bool = True,
    ) -> Any:
        """Schedule multi-node MPI domain decomposition and overlapped halo exchange.

        Returns a :class:`loopty.pipeline.mpi.DistributedMPISchedule` that leaves
        the underlying ``@kernel`` mathematics unchanged while partitioning
        ``axis`` across MPI ranks, statically proving interior/boundary overlap
        safety in ISL, and executing the 3-stage overlapped latency-hiding
        pipeline (``Isend/Irecv || Interior -> Waitall -> Boundary``).
        """
        from loopty.pipeline.mpi import DistributedMPISchedule

        return DistributedMPISchedule(
            self,
            axis=axis,
            halo=halo,
            periodic=periodic,
            distributed_inputs=distributed_inputs,
            halo_inputs=halo_inputs,
            distributed_outputs=distributed_outputs,
            halo_offset_arg=halo_offset_arg,
            reduce_op=reduce_op,
            backend=backend,
            compile_kwargs=compile_kwargs,
            use_isl=use_isl,
        )

    @property
    def wasm_lowering(self) -> Any:
        """Specialized WebAssembly SIMD128 lowering recognized from this term (#921).

        Returns a :class:`~loopty.backends.wasm.WasmLoweringMatch` when this
        schedule targets ``"wasm"`` and matches a specialized SIMD128 lowering,
        or ``None`` otherwise.
        """
        if self._target != "wasm":
            return None
        from loopty.backends.wasm.recognize import recognize_wasm_lowering

        policy = getattr(self, "_math_policy", None)
        fast = bool(getattr(policy, "fast_transcendentals", False))
        return recognize_wasm_lowering(self, simd128=True, fast_math=fast)
