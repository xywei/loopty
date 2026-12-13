"""Inspect generated launches and request explicit OpenCL phase boundaries."""

from __future__ import annotations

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
from loopy.target import DummyHostASTBuilder

from loopty.handles import Array, Call, _call_statements
from loopty.isl_reading import declining
from loopty.lower import (
    CheckedOpenCLTarget,
    InKernelOpenCLTarget,
    PyOpenCLPythonASTBuilder,
)
from loopty.schedule import Schedule


# Loopy's no-conditionals host path visits just the first sibling. Traverse
# all siblings instead and refuse any conditional launch (the event may be
# unbound when the guard is false). Leave ordinary single launches alone.
class _Unconditional:
    can_implement_conditionals = True

    def emit_if(self, *args, **kwargs):
        raise ValueError("a conditional host launch needs an explicit event policy")


class _SourceHost(_Unconditional, DummyHostASTBuilder):
    pass


class _DeviceHost(_Unconditional, PyOpenCLPythonASTBuilder):
    pass


class _SourceTarget(CheckedOpenCLTarget):
    def get_host_ast_builder(self):
        return _SourceHost(self)


class _DeviceTarget(InKernelOpenCLTarget):
    def get_host_ast_builder(self):
        return _DeviceHost(self)


@dataclass(frozen=True)
class LaunchEvent:
    kind: str
    name: str
    memory: str | None = None


@dataclass(frozen=True)
class Launch:
    name: str
    events: tuple[LaunchEvent, ...]

    @property
    def instructions(self) -> tuple[str, ...]:
        return tuple(e.name for e in self.events if e.kind == "instruction")

    @property
    def barriers(self) -> tuple[str, ...]:
        return tuple(e.name for e in self.events if e.kind == "barrier")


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

    def compiled(self, queue=None):
        """Bind the same argument contract to the planned translation unit."""
        from loopty.compiled import Compiled

        return Compiled(self, queue)


def _partition(s, unit, cuts):
    if s.target != "opencl" or s.history:
        raise ValueError("cut an original OpenCL schedule before loop transforms")
    entry = unit.default_entrypoint
    names = s.lowering.insn_ids
    active = [
        (stmt, names[stmt.id])
        for stmt in s.term.stmts
        if names.get(stmt.id) in entry.id_to_insn
    ]
    ids = [name for _, name in active]
    if set(ids) != set(entry.id_to_insn):
        raise ValueError("cannot assign generated instructions to source phases")
    ends = [0]
    for cut in cuts:
        if isinstance(cut, Call):
            s._own(cut, "after")
            statements = _call_statements(s.term, cut._labels)
            matches = [i for i, (stmt, _) in enumerate(active) if stmt.id in statements]
        elif isinstance(cut, Array):
            name = s._array(cut, "after")
            matches = [
                i for i, (stmt, _) in enumerate(active) if stmt.assignee.array == name
            ]
            if len(matches) > 1:
                raise ValueError("choose a boundary with a single writer")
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
        if isinstance(unit.target, CheckedOpenCLTarget)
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
def launch_plan(schedule: Schedule, *, after: Any = ()) -> LaunchPlan:
    """Inspect a schedule, optionally cutting after a call or array writer.

    Multiple cuts are a tuple in source order. Each cut must separate
    complete loops in an untransformed OpenCL schedule.
    """
    from loopty.execution_evidence import _linearized
    from loopty.executor import _off_the_stack, _resolve
    from loopty.refusal import naming_the_fix

    if not isinstance(schedule, Schedule):
        raise TypeError("launch_plan expects a Schedule")
    term, unit, lowering, target = _resolve(schedule, running=False)
    original = unit
    cuts = after if isinstance(after, tuple) else (after,)
    expected = None
    if cuts:
        unit, expected = _partition(schedule, unit, cuts)
    physical = _off_the_stack(unit, term)[0] if target == "c" else unit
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
    return LaunchPlan(schedule, launches, code, unit, _binding=binding)
