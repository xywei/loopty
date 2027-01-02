"""Dependence verification, buildability checks, and commit gate on Schedule."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from loopty import _lazy_module
from loopty.ir.description import map_text_of
from loopty.schedule.buildable import (
    _full_simd_lanes,
    _scoped_opencl_reason,
    _sum_priorities,
    _unbuildable_reason,
)
from loopty.schedule.dependences import (
    _Dep,
    _host_iterations,
    _union,
    _work_items,
    _WorkItems,
)
from loopty.schedule.helpers import (
    _C_SIMD_TAGS,
    _HOST_TAGS,
    IllegalCast,
    _called_at,
)
from loopty.schedule.records import (
    _C_TARGETS,
    _GPU_TARGETS,
    Cast,
    Step,
    _Draft,
    _transformed,
    _with_priority,
)
from loopty.schedule.space import _codegen_nests, _Layout, _step_map, _time_map
from loopty.schedule.transforms import _prepare_opencl_local, _stepped
from loopty.verify.isl_reading import declining_methods

if TYPE_CHECKING:
    import islpy as isl

    from loopty.schedule.schedule import Schedule
    from loopty.verify import oracle as isl_oracle
else:
    isl: Any = _lazy_module("islpy", globals(), "isl")
    isl_oracle: Any = _lazy_module("loopty.verify.oracle", globals(), "isl_oracle")


def _obligations_isl_only(reason: str) -> Any:
    from loopty.verify.obligations import IslOnly

    return IslOnly(reason)


@declining_methods
class _ScheduleCommitMixin:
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
            if draft.kernel is not None:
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
            else:
                other._kernel = None
                other._code = None
                other._code_origin = None
                other._strides = {}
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
            if other._reassoc == self._reassoc:
                return other
            return self._kept_within(other, text)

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
            self._lowering.insn_ids if self._lowering is not None else None,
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
        if draft.kernel is not None:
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
        else:
            other._kernel = None
            other._code = None
            other._code_origin = None
            other._strides = {}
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
        if other._reassoc == self._reassoc:
            return other
        return self._kept_within(other, text)

    def _kept_within(self, other: Schedule, text: str) -> Schedule:
        """``other``, which ``text`` made, where the kernel's tolerance allows it."""
        from loopty.schedule.helpers import _REPLAYED_AT
        from loopty.verify.tolerance_claim import keep_within

        if _REPLAYED_AT.get() is not None:
            # a step taken again is checked with the step that takes it again
            return other
        return keep_within(other, self, text)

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
            if getattr(self, "_atomic", None):
                from loopty.ir.contract import compiled_storage
                from loopty.ir.term import ArrType
                from loopty.schedule.buildable import _ATOMIC_DTYPES

                arr_types = dict((*parent._term.params, *parent._term.temporaries))
                for arr_name in sorted(self._atomic):
                    typ = arr_types.get(arr_name)
                    if isinstance(typ, ArrType):
                        dt = compiled_storage(typ.dtype)
                        if dt is not None and dt.name not in _ATOMIC_DTYPES:
                            return (
                                f"atomic update on {arr_name} has unsupported "
                                f"dtype {dt.name} on target {draft.target!r}"
                            )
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
            outer_iname = None
            for step, args, _ in reversed(parent._steps):
                if step == "split":
                    try:
                        inner = self._loop(args[0].inner, text)
                    except ValueError:
                        continue
                    if inner == iname:
                        width = args[1]
                        try:
                            outer_iname = self._loop(args[0].outer, text)
                        except ValueError:
                            outer_iname = None
                        break
                elif step == "tile":
                    for loop_arg, fac in ((args[0], args[2]), (args[1], args[3])):
                        try:
                            inner = self._loop(loop_arg.inner, text)
                        except ValueError:
                            continue
                        if inner == iname:
                            width = fac
                            try:
                                outer_iname = self._loop(loop_arg.outer, text)
                            except ValueError:
                                outer_iname = None
                            break
                    if width is not None:
                        break
            entry = draft.kernel.default_entrypoint
            peeled_outer = (
                tag == "omp_simd"
                and outer_iname is not None
                and entry.iname_slab_increments.get(outer_iname, (0, 0))[1] > 0
            )
            if draft.target not in _C_TARGETS or width is None:
                reason = f"{tag} needs the inner half of a fixed-width split on C"
            elif tag in _C_SIMD_TAGS and width == 1:
                reason = f"{tag} needs at least two lanes"
            elif not peeled_outer and not _full_simd_lanes(entry, iname, width):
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
