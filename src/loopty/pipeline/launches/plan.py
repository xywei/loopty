"""LaunchPlan construction, partitioning, and launch schedule inspection."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import loopy as lp
from loopy.schedule import (
    Barrier,
    CallKernel,
    EnterLoop,
    LeaveLoop,
    ReturnFromKernel,
    RunInstruction,
)

from loopty.backends.lower import CheckedOpenCLTarget
from loopty.backends.protocol import get_target_caps
from loopty.ir.handles import Array, Call, _call_statements
from loopty.ir.term import ArrType
from loopty.schedule import Schedule
from loopty.verify.isl_reading import declining

from .compiled import (
    _CudaMultiPhaseCompiled,
    _MultiPhaseCompiled,
    _PolymorphicMultiPhaseCompiled,
)
from .phases import _phase_terms
from .types import (
    Launch,
    LaunchEvent,
    _DeviceTarget,
    _SourceTarget,
)

#: Weak per-OpenCL-context intermediate device buffer pool for multi-phase plans.
#: Maps ``context -> {(name, shape, dtype_str): cla.Array}``.
_PLAN_LAUNCH_LOCK = threading.RLock()
_PLAN_LAUNCH_CACHE: weakref.WeakKeyDictionary[
    LaunchPlan, weakref.WeakKeyDictionary[Any, dict[Any, Any]]
] = weakref.WeakKeyDictionary()



@dataclass(frozen=True)
class LaunchPlan:
    """Static calls in host order, excluding runtime argument validation."""

    schedule: Schedule
    launches: tuple[Launch, ...]
    code: str = field(repr=False)
    _unit: Any = field(repr=False, compare=False)
    _binding: tuple[Any, ...] = field(
        default=(), repr=False, compare=False, kw_only=True
    )
    _cuts: tuple[Any, ...] = field(default=(), repr=False, compare=False, kw_only=True)
    _phase_schedules: tuple[Schedule, ...] | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )
    _phase_fns: tuple[Callable[[Schedule], Schedule] | None, ...] = field(
        default=(), repr=False, compare=False, kw_only=True
    )
    _promoted_temps: tuple[tuple[str, ArrType, bool], ...] = field(
        default=(), repr=False, compare=False, kw_only=True
    )

    def _checked_schedule(self) -> Schedule:
        # A frozen dataclass still permits replace(plan, schedule=...). A
        # cut changes the unit, so comparing only to schedule.kernel would
        # also reject legitimate partitions. Bind both units at inspection.
        current = (
            self.schedule,
            self.schedule.kernel,
            self._unit,
            self.launches,
            self.code,
        )
        if len(current) != len(self._binding) or any(
            actual is not original
            for actual, original in zip(current, self._binding, strict=True)
        ):
            raise ValueError("stale launch plan, rebuild it with launch_plan(schedule)")
        return self.schedule

    @property
    def phase_schedules(self) -> tuple[Schedule, ...]:
        """The independent per-phase :class:`Schedule` objects of this plan."""
        self._checked_schedule()
        if self._phase_schedules is not None:
            return self._phase_schedules
        if not self._cuts:
            return (self.schedule,)
        terms, _promoted = _phase_terms(self.schedule, self._cuts)
        return tuple(
            Schedule(
                pterm,
                target=self.schedule.target,
                sizes=dict(self.schedule._sizes),
                _parent_source=self.schedule._source,
            )
            for pterm in terms
        )

    @declining()
    def schedule_phase(
        self, index: int, fn: Callable[[Schedule], Schedule]
    ) -> LaunchPlan:
        """Apply schedule transformation ``fn`` to phase ``index`` (ISL-verified)."""
        self._checked_schedule()
        n = (
            len(self.launches)
            if self._phase_schedules is None
            else len(self._phase_schedules)
        )
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < n:
            raise IndexError(
                f"phase index {index} out of range for plan with {n} phase(s)"
            )
        if not callable(fn):
            raise TypeError(
                f"schedule_phase expects a callable, got {type(fn).__name__}"
            )
        prev_fns = (
            list(self._phase_fns)
            if self._phase_fns
            else [None] * n
        )
        prev = prev_fns[index]
        if prev is None:
            prev_fns[index] = fn
        else:
            def composed(s: Schedule, f1: Any = prev, f2: Any = fn) -> Schedule:
                return f2(f1(s))

            prev_fns[index] = composed
        return _build_scheduled_plan(self.schedule, self._cuts, tuple(prev_fns))

    def facts(self) -> tuple[Any, ...]:
        """Combined cast facts across all phase schedules."""
        out: list[Any] = []
        for ps in self.phase_schedules:
            out.extend(ps.facts())
        return tuple(out)

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> LaunchPlan:
        """Specialize the schedule and rebuild this plan with the same cuts/phases."""
        self._checked_schedule()
        spec_sched = self.schedule.specialize(mapping, **bindings)
        if self._phase_schedules is not None:
            return _build_scheduled_plan(spec_sched, self._cuts, self._phase_fns)
        return launch_plan(spec_sched, after=self._cuts)

    def compiled(
        self,
        queue: Any = None,
        *,
        static_inputs: Any = (),
        checking_once: Any = (),
        auto_check_once: bool = False,
    ) -> Any:
        """Bind the contract to this plan and compile for ``queue`` or ``context``."""
        from loopty.backends.compiled import Compiled, _apply_static_inputs

        self._checked_schedule()
        if self._phase_schedules is not None:
            if self.schedule.target == "cuda":
                out: Any = _CudaMultiPhaseCompiled(self, queue)
            elif getattr(self.schedule._source, "is_generic", False):
                out = _PolymorphicMultiPhaseCompiled(self, queue)
            else:
                out = _MultiPhaseCompiled(self, queue)
            return _apply_static_inputs(
                out,
                static_inputs=static_inputs,
                checking_once=checking_once,
                auto_check_once=auto_check_once,
            )
        if self.schedule.target == "cuda":
            return self.schedule.compiled(
                queue,
                static_inputs=static_inputs,
                checking_once=checking_once,
                auto_check_once=auto_check_once,
            )
        return _apply_static_inputs(
            Compiled(self, queue),
            static_inputs=static_inputs,
            checking_once=checking_once,
            auto_check_once=auto_check_once,
        )

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        checking_once: Any = (),
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Compile (cached weakly per OpenCL context) and enqueue all phases.

        Returns the final phase's ``cl.Event`` directly (and attaches it to
        output device arrays when ``auto_events=True``).
        """
        from loopty.backends.compiled import _inner_context, _normalize_checking_once

        self._checked_schedule()
        if not (hasattr(queue, "context") and hasattr(queue, "device")):
            raise TypeError(
                "LaunchPlan.launch() expects a pyopencl.CommandQueue, "
                f"got {type(queue).__name__}"
            )
        once_key = _normalize_checking_once(checking_once)
        ctx = queue.context
        with _PLAN_LAUNCH_LOCK:
            by_ctx = _PLAN_LAUNCH_CACHE.get(self)
            if by_ctx is None:
                by_ctx = weakref.WeakKeyDictionary()
                _PLAN_LAUNCH_CACHE[self] = by_ctx
            by_once = by_ctx.get(ctx)
            if by_once is None:
                by_once = {}
                by_ctx[ctx] = by_once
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


def _has_loop_transforms(s: Schedule) -> bool:
    """True if ``s`` has loop/cast steps beyond pure term-level derivations."""
    term_steps = s.__dict__.get("_term_steps", 0)
    return len(s._steps) > term_steps


def _partition(s, unit, cuts):
    if not get_target_caps(s.target).is_gpu or _has_loop_transforms(s):
        raise ValueError(
            "cut an original OpenCL or CUDA schedule before loop transforms"
        )
    entry = unit.default_entrypoint
    names = s.lowering.insn_ids
    active = [
        (stmt, names[stmt.id])
        for stmt in s.term.stmts
        if names.get(stmt.id) in entry.id_to_insn
    ]
    ids = [name for _, name in active]
    extra_insns = set(entry.id_to_insn) - set(ids)
    if extra_insns:
        # Assign lowering-generated helper instructions (e.g. extracted
        # reductions like ``<insn>_sum0``) to the same source phase as the
        # instruction that consumes them.
        id_to_pos = {name: pos for pos, name in enumerate(ids)}
        assigned_before: dict[int, list[str]] = {}
        unassigned: set[str] = set()
        for eid in sorted(extra_insns):
            owner_pos: int | None = None
            e_insn = entry.id_to_insn[eid]
            e_written = set(e_insn.assignee_var_names())
            for cand_id, pos in id_to_pos.items():
                c_insn = entry.id_to_insn[cand_id]
                if eid in c_insn.depends_on or (
                    e_written & set(c_insn.read_dependency_names())
                ):
                    owner_pos = pos if owner_pos is None else min(owner_pos, pos)
            if owner_pos is None:
                unassigned.add(eid)
            else:
                assigned_before.setdefault(owner_pos, []).append(eid)
        if unassigned:
            raise ValueError("cannot assign generated instructions to source phases")
        expanded_active: list[tuple[Any, str]] = []
        for pos, (stmt, iname_id) in enumerate(active):
            for eid in assigned_before.get(pos, ()):
                expanded_active.append((stmt, eid))
            expanded_active.append((stmt, iname_id))
        active = expanded_active
        ids = [name for _, name in active]
    if set(ids) != set(entry.id_to_insn):
        raise ValueError("cannot assign generated instructions to source phases")
    ends = [0]
    for cut in cuts:
        if isinstance(cut, Call) and type(cut).__name__ != "Kept":
            s._own(cut, "after")
            statements = _call_statements(s.term, cut._labels)
            matches = [i for i, (stmt, _) in enumerate(active) if stmt.id in statements]
        elif isinstance(cut, Array) or (
            hasattr(cut, "name") and type(cut).__name__ == "Kept"
        ):
            name = s._array(cut, "after")
            matches = [
                i for i, (stmt, _) in enumerate(active) if stmt.assignee.array == name
            ]
            split_red = s.__dict__.get("_split_reduce")
            is_sr_cut = split_red is not None and name in split_red.partial_names
            if len(matches) > 1 and not is_sr_cut:
                raise ValueError("choose a boundary with a single writer")
            if is_sr_cut and matches:
                s1_set = set(split_red.stage1_stmts)
                s1_matches = [
                    i for i, (stmt, _) in enumerate(active) if stmt.id in s1_set
                ]
                if s1_matches:
                    matches = s1_matches
        else:
            raise TypeError("after expects a call or a single-writer array handle")
        if not matches or matches[0] < ends[-1] or matches[-1] + 1 >= len(ids):
            raise ValueError("cuts must leave nonempty phases in source order")
        end = matches[-1] + 1
        before, after = ids[:end], ids[end:]

        def loops(group):
            return {n for key in group for n in entry.id_to_insn[key].within_inames}

        if loops(before) & loops(after):
            raise ValueError("cannot cut inside a shared loop")

        def accessed(group):
            return {
                v for key in group for v in entry.id_to_insn[key].dependency_names()
            }

        for var in accessed(before) & accessed(after):
            temp = entry.temporary_variables.get(var)
            if temp is not None and temp.address_space != lp.AddressSpace.GLOBAL:
                raise ValueError(f"{var} needs global storage across a launch boundary")
        ends.append(end)
    ends.append(len(ids))
    target = (
        _SourceTarget()
        if isinstance(unit.target, CheckedOpenCLTarget) or s.target == "cuda"
        else _DeviceTarget()
    )
    unit = unit.with_kernel(entry.copy(target=target)).copy(target=target)
    for end in ends[1:-1]:
        unit = lp.add_barrier(
            unit,
            insn_before=" or ".join("id:" + name for name in ids[:end]),
            insn_after=" or ".join("id:" + name for name in ids[end:]),
        )
    return unit, [set(ids[a:b]) for a, b in zip(ends[:-1], ends[1:], strict=True)]


def _launches(entry):
    current = None
    for step in entry.linearization:
        if isinstance(step, CallKernel):
            current = step.kernel_name
            events = []
        elif isinstance(step, ReturnFromKernel):
            yield Launch(current, tuple(events))
            current = None
        elif current is None:
            if not isinstance(step, Barrier) or step.synchronization_kind != "global":
                raise ValueError("host control flow requires a dynamic launch plan")
        elif isinstance(step, RunInstruction):
            events.append(LaunchEvent("instruction", step.insn_id))
        elif isinstance(step, Barrier):
            events.append(
                LaunchEvent("barrier", step.synchronization_kind, step.mem_kind)
            )
        elif isinstance(step, EnterLoop):
            events.append(LaunchEvent("enter", step.iname))
        elif isinstance(step, LeaveLoop):
            events.append(LaunchEvent("leave", step.iname))
        else:
            raise ValueError(f"unsupported launch step {step!r}")


@declining()
def _build_scheduled_plan(
    schedule: Schedule,
    cuts: tuple[Any, ...],
    phase_fns: tuple[Callable[[Schedule], Schedule] | None, ...],
) -> LaunchPlan:
    """Build a multi-phase ``LaunchPlan`` with ISL-verified phase schedules."""
    from loopty.backends.executor import _resolve
    from loopty.verify.execution_evidence import _linearized
    from loopty.verify.refusal import naming_the_fix

    if not get_target_caps(schedule.target).is_gpu or _has_loop_transforms(schedule):
        raise ValueError(
            "cut an original OpenCL or CUDA schedule before loop transforms"
        )
    # The calls of a plan are compiled calls, except on CUDA.
    checked = schedule.target != "cuda"
    _term, original, _lowering, _target = _resolve(
        schedule, running=False, checked_by_calls=checked
    )
    # Validate cuts with _partition first
    unit, _expected = _partition(schedule, original, cuts)
    p_terms, promoted = _phase_terms(schedule, cuts)
    if len(phase_fns) != len(p_terms):
        raise ValueError(
            f"expected {len(p_terms)} phase schedule(s), got {len(phase_fns)}"
        )

    phase_schedules: list[Schedule] = []
    all_launches: list[Launch] = []
    codes: list[str] = []
    for p_term, fn in zip(p_terms, phase_fns, strict=True):
        ps = Schedule(
            p_term,
            target=schedule.__dict__.get("_raw_target", schedule.target),
            sizes=dict(schedule._sizes),
            _parent_source=schedule._source,
        )
        if fn is not None:
            ps = fn(ps)
            if not isinstance(ps, Schedule):
                raise TypeError(
                    "phase schedule callback must return a Schedule, "
                    f"got {type(ps).__name__}"
                )
        phase_schedules.append(ps)
        _pt, punit, plowering, _ptarget = _resolve(
            ps, running=False, checked_by_calls=checked
        )
        with naming_the_fix(plowering):
            linear = _linearized(punit)
            p_launches = tuple(_launches(linear.default_entrypoint))
            generated = lp.generate_code_v2(linear)
        all_launches.extend(p_launches)
        codes.append(generated.device_code())

    launches = tuple(all_launches)
    code = "\n\n".join(codes)
    binding = (schedule, original, unit, launches, code)
    return LaunchPlan(
        schedule,
        launches,
        code,
        unit,
        _binding=binding,
        _cuts=cuts,
        _phase_schedules=tuple(phase_schedules),
        _phase_fns=tuple(phase_fns),
        _promoted_temps=promoted,
    )


@declining()
def launch_plan(
    schedule: Schedule,
    *,
    after: Any = (),
    schedules: Sequence[Callable[[Schedule], Schedule] | None]
    | Mapping[int, Callable[[Schedule], Schedule]]
    | None = None,
) -> LaunchPlan:
    """Inspect a schedule, optionally cutting after a call or array writer.

    Multiple cuts are a tuple in source order. Each cut must separate
    complete loops in an untransformed OpenCL schedule.

    Pass ``schedules=`` (a sequence of per-phase callbacks or a ``{phase_idx: fn}``
    mapping) or call :meth:`LaunchPlan.schedule_phase` to schedule each OpenCL
    phase with its own parallel grid (``on_groups`` / ``on_items`` / ``split`` /
    ``parallel_for``), independently verified by isl.
    """
    from loopty.backends.executor import _off_the_stack, _resolve
    from loopty.verify.execution_evidence import _linearized
    from loopty.verify.refusal import naming_the_fix

    if not isinstance(schedule, Schedule):
        raise TypeError("launch_plan expects a Schedule")
    cuts = after if isinstance(after, tuple) else (after,)
    if (
        not cuts
        and get_target_caps(schedule.target).is_gpu
        and not _has_loop_transforms(schedule)
    ):
        split_red = schedule.__dict__.get("_split_reduce")
        if split_red is not None:
            cuts = (getattr(schedule, split_red.stage1_cut_array),)
    if schedules is not None:
        if not cuts:
            raise ValueError("per-phase schedules require at least one cut via after=")
        n_phases = len(cuts) + 1
        if isinstance(schedules, Mapping):
            fns: list[Callable[[Schedule], Schedule] | None] = [None] * n_phases
            for idx, fn in schedules.items():
                if (
                    not isinstance(idx, int)
                    or isinstance(idx, bool)
                    or not 0 <= idx < n_phases
                ):
                    raise IndexError(
                        f"phase index {idx} out of range for plan with "
                        f"{n_phases} phase(s)"
                    )
                fns[idx] = fn
        else:
            fns = list(schedules)
            if len(fns) != n_phases:
                raise ValueError(
                    f"expected {n_phases} phase schedule(s) for {len(cuts)} cut(s), "
                    f"got {len(fns)}"
                )
        return _build_scheduled_plan(schedule, cuts, tuple(fns))

    term, unit, lowering, target = _resolve(
        schedule,
        running=False,
        # The calls of a plan are compiled calls, except on CUDA.
        checked_by_calls=schedule.target != "cuda",
    )
    original = unit
    expected = None
    if cuts:
        unit, expected = _partition(schedule, unit, cuts)
    physical = (
        _off_the_stack(unit, term)[0] if get_target_caps(target).host_callable else unit
    )
    with naming_the_fix(lowering):
        linear = _linearized(physical)
        launches = tuple(_launches(linear.default_entrypoint))
        generated = lp.generate_code_v2(linear)
    programs = {p.name for p in generated.device_programs}
    if not launches or any(call.name not in programs for call in launches):
        raise ValueError("generated device programs do not cover scheduled launches")
    if expected is not None and (
        len(expected) != len(launches)
        or any(
            not ids.issubset(call.instructions)
            for ids, call in zip(expected, launches, strict=True)
        )
    ):
        raise ValueError("backend instruction groups differ from the requested cuts")
    code = generated.device_code()
    binding = (schedule, original, unit, launches, code)
    return LaunchPlan(schedule, launches, code, unit, _binding=binding, _cuts=cuts)

