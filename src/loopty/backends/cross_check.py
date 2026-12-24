"""``sched.cross_check()``: does every compiler and device here compute it rightly?

::

    print(sched.cross_check())

    dot, at n = 0, 1, 2, 3, 5 and 17:
      plain Python                 right
      the interpreter              right
      gcc 16.2.0                   right
      zig 0.17.1 for WebAssembly   right
      PoCL 7.2, CPU                right
    Nothing rounds on these numbers, so every result has to be equal, and it is.
    ...

It chooses small whole numbers that fit the types of the kernel, so that no step
rounds and every program has to return the same number, also with fast math. Where
steps may round it says so, and how far apart results may be. A wrong result is
followed by :mod:`~loopty.backends.who_is_at_fault`.

Setting ``LOOPTY_CROSS_CHECK=1`` does this at the first call of each compiled kernel.
"""

from __future__ import annotations

import contextlib
import io
import os
import shutil
import sys
import warnings
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from loopty.backends.hooks import cross_check_asked
from loopty.backends.known_faults import FaultyCompilerError
from loopty.backends.standalone import (
    CTool,
    NotCovered,
    OpenCLTool,
    Program,
    Ran,
    Stage,
    WasmTool,
    buffer_of,
    opencl_program,
    program_for,
)
from loopty.backends.who_is_at_fault import Answer, Fault, find
from loopty.verify.right_value import RightValue, _shown, judge_runs, must_be_exact

__all__ = ["CrossCheck", "Row", "WrongResult", "cross_check", "tools_here"]

VARIABLE = "LOOPTY_CROSS_CHECK"

#: The most statement instances of one run, which plain Python makes too.
MOST_STEPS = 20_000
_JOBS = 4


class WrongResult(UserWarning):
    """A compiler or device here computes a kernel wrongly, but not the one in use."""


# {{{ the inputs


class _WholeNumbers(np.random.Generator):
    """Draws whole numbers that are not zero, and neighbours that are not equal.

    Many faults take one cell for another, which shows only if the two differ.
    """

    signs = (-1, 1)

    def standard_normal(self, size: Any = None, *args: Any, **kwargs: Any) -> Any:
        shape = () if size is None else size
        count = int(np.prod(shape))
        rows = [self.permutation(9) + 1 for _ in range(count // 9 + 1)]
        numbers = np.concatenate(rows)[:count] * self.choice(self.signs, count)
        return numbers.reshape(shape).astype(np.float64)

    def integers(self, low: Any, high: Any = None, *args: Any, **kwargs: Any) -> Any:
        if (low, high) == (-3, 4):  # an integer of any size and sign
            return self.standard_normal(kwargs.get("size")).astype(np.int64)
        return super().integers(low, high, *args, **kwargs)


class _Positive(_WholeNumbers):
    signs = (1,)


@dataclass
class Case:
    """One call: its inputs, and what they have to become."""

    inputs: dict[str, Any]
    #: What plain Python leaves in the arrays.
    want: dict[str, np.ndarray]
    #: Whether every correct program has to leave exactly that.
    exact: bool
    why_not: str = ""
    #: The kernel to ask for a right value, and the answer.
    kernel: Any = None
    right: RightValue | None = None
    #: The relative difference to accept in each array where nothing better is known.
    classes: Mapping[str, str] = field(default_factory=dict)

    def judge(
        self, left: Mapping[str, np.ndarray], flags: Sequence[str] = (), by: str = ""
    ) -> Answer:
        """What to say about a run that left ``left``."""
        if self.exact:
            return self._compared(left, dict.fromkeys(self.want, "exact"), "right")
        if self.right is not None:
            one = self.right.judge(left, by=by, flags=flags)
            if one.verdict == "wrong":
                (name, index), number = one.wrong[0]
                right = self.right.cells.get((name, index))
                if self.right.low is not None and self.right.high is not None:
                    between = self.right._between((name, index))
                    return Answer("wrong", _cell(name, index, number), f"in {between}")
                assert right is not None
                return Answer("wrong", _cell(name, index, number), _shown(right))
            if one.verdict in ("right", "possible"):
                return Answer("agrees")
        return self._compared(left, self.classes, "agrees")

    def _compared(
        self, left: Mapping[str, np.ndarray], classes: Mapping[str, str], good: str
    ) -> Answer:
        from loopty.verify.tolerance import disagreement

        for name, want in self.want.items():
            got = np.asarray(left[name])
            if classes.get(name, "approx") == "exact":
                # a zero may have either sign, which no value tells apart
                apart = ~((got == want) | (_nan(got) & _nan(want)))
            else:
                apart = disagreement(got.astype(want.dtype), want, classes[name])
            if apart.any():
                index = tuple(int(at) for at in np.argwhere(apart)[0])
                state = "wrong" if self.exact else "differs"
                return Answer(
                    state, _cell(name, index, got[index]), _shown_number(want[index])
                )
        return Answer(good)


def _nan(array: np.ndarray) -> np.ndarray:
    kind = array.dtype.kind
    return np.isnan(array) if kind in "fc" else np.zeros(array.shape, bool)


def _shown_number(number: Any) -> str:
    return str(number) if np.iscomplexobj(number) else _shown(number)


def _cell(name: str, index: Sequence[int], number: Any) -> str:
    return f"{name}[{', '.join(map(str, index))}] = {_shown_number(number)}"


def _sizes(names: Sequence[str]) -> Iterator[dict[str, int]]:
    """Sizes to try. The larger ones fill a vector, with a rest."""
    for size in (0, 1, 2):
        yield dict.fromkeys(names, size)
    yield {name: 3 - at % 2 for at, name in enumerate(names)}
    yield {name: 4 + at for at, name in enumerate(names)}
    yield {name: 17 + at for at, name in enumerate(names)}
    # for a kernel that asks for a multiple of something, or has many loops
    for size in (4, 8, 9, 16, 32, 64):
        yield dict.fromkeys(names, size)


#: How many sizes to compare at.
_ENOUGH = 6


def _cases(schedule: Any, source: Any, given: Mapping[str, Any]) -> tuple[Any, Any]:
    """The calls to compare, and their sizes."""
    from loopty.backends.executor import check_call
    from loopty.verify.faithful import _NoSample, drawn_size_names, sample_arguments

    term = schedule.term
    own = Stage.of(schedule, "c" if schedule.target == "cuda" else schedule.target)
    reason = ""

    def accepted(inputs: dict[str, Any]) -> Case | None:
        """The case of these inputs, if a call takes them."""
        nonlocal reason
        try:
            taken = {name: _copied(value) for name, value in inputs.items()}
            refused = check_call(
                own.schedule, own.term, own.kernel, own.lowering, taken
            )
            if refused is not None:
                raise refused
            want = _reference(getattr(source, "term", source), inputs)
        except Exception as error:  # noqa: BLE001 - a kernel may refuse in any way
            reason = _first_line(error)
            return None
        return _case(term, source, inputs, want)

    if given:
        case = accepted(dict(given))
        if case is None:
            raise NotCovered(reason)
        return [case], []
    names = drawn_size_names(term)
    found: list[Case] = []
    sizes: list[dict[str, int]] = []
    for at in _sizes(names):
        if at in sizes or len(found) >= _ENOUGH:
            continue
        for draw in (_WholeNumbers, _Positive):
            numbers = draw(np.random.PCG64(sum(at.values())))
            try:
                inputs, _ = sample_arguments(term, numbers, at=at)
            except (_NoSample, ValueError, TypeError) as error:
                reason = reason or _first_line(error)
                break
            case = accepted(inputs)
            if case is not None:
                found.append(case)
                sizes.append(at)
                break
        if not names:
            break
    if not found:
        arguments = ", ".join(f"{name}=..." for name in term.param_names)
        raise NotCovered(
            f"loopty found no numbers that {term.name} takes ({reason}). Give it "
            f"some: sched.cross_check({arguments})"
        )
    largest = [max([0, *at.values()]) for at in sizes]
    order = sorted(range(len(found)), key=largest.__getitem__)
    return [found[one] for one in order], [sizes[one] for one in order]


def _copied(value: Any) -> Any:
    return value.copy() if hasattr(value, "copy") else value


def _reference(term: Any, inputs: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """What loopty's interpreter leaves in the arrays the kernel writes."""
    from loopty.ir.interpret import interpret

    after = {name: _copied(value) for name, value in inputs.items()}
    with np.errstate(all="ignore"):
        written = interpret(term, after, MOST_STEPS)
    return {
        name: np.array(buffer_of(after[name])) for name in written if name in after
    }


def _case(
    term: Any, source: Any, inputs: dict[str, Any], want: dict[str, np.ndarray]
) -> Case:
    from loopty.verify.tolerance import output_class

    plain = {
        name: value if np.isscalar(value) else buffer_of(value)
        for name, value in inputs.items()
    }
    classes = {name: output_class(term, name) for name in want}
    if all(each == "exact" for each in classes.values()):
        return Case(inputs, want, True, classes=classes)
    try:
        exact = must_be_exact(source, plain)
    except Exception as error:  # noqa: BLE001 - it says what it does not cover
        return Case(inputs, want, False, _first_line(error), classes=classes)
    case = Case(inputs, want, exact.exact, exact.reason, source, classes=classes)
    if exact:
        # the exact numbers take the place of what the interpreter gives
        for (name, index), number in exact.value.items():
            if name in want:
                want[name][index] = want[name].dtype.type(float(number)) if (
                    want[name].dtype.kind == "f"
                ) else int(number)
        return case
    found = judge_runs(source, plain, {}, lean=False)
    return replace(case, right=found.right)


def _first_line(error: BaseException) -> str:
    text = str(error).strip().split("\n", 1)[0] or type(error).__name__
    return text if len(text) <= 160 else f"{text[:157]}..."


# }}}


# {{{ the tools


def tools_here() -> list[Any]:
    """The compilers and devices to compare, and why others are not."""
    from loopty.backends import doctor

    out: list[Any] = []
    for one in doctor.found_here():
        tool = doctor.runner(one)
        out.append(tool or Row(one.name, "not checked", one.note))
    return out


@dataclass(frozen=True)
class Row:
    """A line of the answer."""

    name: str
    #: ``"right"``, ``"agrees"``, ``"differs"``, ``"wrong"`` or ``"not checked"``.
    state: str
    note: str = ""

    def __str__(self) -> str:
        return f"{self.state}: {self.note}" if self.note else self.state


@dataclass(frozen=True)
class Build:
    """One program and its flags, as loopty builds it."""

    program: Program
    flags: tuple[str, ...]


def _own_flags(stage: Stage) -> tuple[str, ...]:
    entry = stage.kernel.default_entrypoint
    return tuple(getattr(entry.options, "build_options", ()) or ())


@dataclass(frozen=True)
class InUse:
    """The tool that is about to run a kernel, and the flags it was built with."""

    target: str
    #: The path of a compiler, or the title of an OpenCL device.
    name: str
    flags: tuple[str, ...] = ()

    def is_(self, tool: Any) -> bool:
        if isinstance(tool, Row) or tool.target != self.target:
            return False
        if self.target == "c":
            path = shutil.which(self.name) or self.name
            return os.path.realpath(tool.path) == os.path.realpath(path)
        return self.target == "wasm" or tool.name == self.name


class _Builds:
    """The programs of a schedule for each target, made once."""

    def __init__(
        self, schedule: Any, inputs: Sequence[Mapping[str, Any]],
        in_use: InUse | None = None,
    ) -> None:
        self.schedule, self.inputs, self.in_use = schedule, inputs, in_use
        self.stages: dict[str, Stage] = {}
        self._programs: dict[Any, Program] = {}

    def stage(self, target: str) -> Stage:
        if target not in self.stages:
            self.stages[target] = Stage.of(self.schedule, target)
        return self.stages[target]

    def program(self, target: str, **options: Any) -> Program:
        key = (target, *sorted(options.items()))
        if key not in self._programs:
            stage = self.stage(target)
            make = opencl_program if target == "opencl" else program_for
            self._programs[key] = make(stage, self.inputs, **options)
        return self._programs[key]

    def of(self, tool: Any) -> list[Build]:
        """What loopty builds for a tool, with the flags it uses there."""
        used = self.in_use
        if used is not None and used.flags and used.is_(tool):
            options = {}
            if tool.target == "wasm":
                options["fast_math"] = "-ffast-math" in used.flags
                if "-mrelaxed-simd" in used.flags:
                    options["relaxed_simd"] = True
            return [Build(self.program(tool.target, **options), used.flags)]
        return getattr(self, f"_{tool.target}")(tool)

    def _c(self, tool: CTool) -> list[Build]:
        from loopty.backends.native_c import _resolve_compile_flags, probe_c_compiler
        from loopty.backends.toolchain import compiler_workarounds

        program, stage = self.program("c"), self.stage("c")
        caps = probe_c_compiler(tool.path)
        if caps is None:
            raise NotCovered("it does not compile C99")
        native = _resolve_compile_flags(
            stage.schedule, program.code, caps, native=True, openmp=True,
            contract=None, opt_level=3, fast_math=None, math_policy=None,
            extra_flags=(),
        )
        out = [tuple(flag for flag in native if flag != "-shared")]
        if tool.kind == "gcc":  # compiled() always uses gcc
            work = compiler_workarounds(tool.path)
            own = _own_flags(stage)
            out.append(("-std=c99", "-O3", "-fPIC", *work, *own))
        return [Build(program, tuple(dict.fromkeys(flags))) for flags in out]

    def _wasm(self, tool: WasmTool) -> list[Build]:
        from loopty.backends import wasm

        stage = self.stage("wasm")
        name = stage.term.name
        fast, _ = wasm._fast_math_for(
            [(name, stage.schedule)], {name: stage.term}, None
        )
        flags = ("-O3", *(["-ffast-math"] if fast else []))
        program = self.program("wasm", fast_math=fast)
        relaxed = self.program("wasm", fast_math=fast, relaxed_simd=True)
        avoid = wasm._contraction_flags(tool.toolchain) if fast else ()
        return [
            Build(program, flags),
            Build(relaxed, (*flags, "-mrelaxed-simd", *avoid)),
        ]

    def _opencl(self, tool: OpenCLTool) -> list[Build]:
        from loopty.backends.executor import device_flags
        from loopty.backends.known_faults import examine_opencl_device

        stage = self.stage("opencl")
        found = examine_opencl_device(tool.device)
        more = device_flags(stage.kernel, stage.lowering, tool.name, found)
        program = self.program("opencl")
        return [Build(program, (*_own_flags(stage), *more))]


# }}}


# {{{ the answer


@dataclass(frozen=True)
class CrossCheck:
    """What every compiler and device here makes of a kernel. Print it.

    It is true if no result is wrong and none differs. ``faults`` says who is at fault
    for each that is wrong.
    """

    kernel: str
    where: str
    rows: tuple[Row, ...]
    faults: tuple[Fault, ...]
    #: Whether rounding could change nothing, and how far results may differ if not.
    exact: bool
    rule: str
    shared: str = ""

    def __bool__(self) -> bool:
        return not any(row.state in ("wrong", "differs") for row in self.rows)

    @property
    def wrong(self) -> tuple[str, ...]:
        """The names of what gave a wrong result."""
        return tuple(row.name for row in self.rows if row.state == "wrong")

    def __str__(self) -> str:
        wide = max(len(row.name) for row in self.rows) + 3
        lines = [f"{self.kernel}{self.where}:"]
        lines += [f"  {row.name:<{wide}}{row}" for row in self.rows]
        lines.append(self.rule)
        if self.shared and self:
            lines.append(self.shared)
        for fault in self.faults:
            lines += ["", str(fault)]
        return "\n".join(lines)

    __repr__ = __str__


def _where(sizes: Sequence[Mapping[str, int]]) -> str:
    if not sizes or not sizes[0]:
        return ""
    names = list(sizes[0])
    if len(names) == 1:
        numbers = [str(each[names[0]]) for each in sizes]
        said = ", ".join(numbers[:-1])
        said = f"{said} and {numbers[-1]}" if said else numbers[-1]
        return f", at {names[0]} = {said}"
    largest = ", ".join(f"{name} = {size}" for name, size in sizes[-1].items())
    if len(sizes) == 1:
        return f", at {largest}"
    return f", at {len(sizes)} sizes up to {largest}"


def _rule(cases: Sequence[Case]) -> str:
    """How results were compared, in a sentence or two."""
    from loopty.verify.tolerance import TOLERANCE

    loose = [case for case in cases if not case.exact]
    if not loose:
        return (
            "Nothing rounds on these numbers, so all results have to be equal to the "
            "last digit."
        )
    case = max(loose, key=lambda each: sum(w.size for w in each.want.values()))
    why = case.why_not or "a step may round"
    if case.right is not None and case.right.bounded:
        assert case.right.low is not None and case.right.high is not None
        low, high = case.right.low, case.right.high
        widest = max(low, key=lambda cell: high[cell] - low[cell])
        index = ", ".join(map(str, widest[1]))
        return (
            f"Results may differ by rounding: {why}. For example, {widest[0]}[{index}] "
            f"may be between {case.right._between(widest)}."
        )
    part = max(TOLERANCE[each] for each in case.classes.values())
    return (
        f"Results may differ by {part:g} of their size, because loopty knows no exact "
        f"ones: {why}."
    )


def _shared(tools: Sequence[Any]) -> str:
    """A warning about tools that can have one fault in common."""
    same = [
        tool.name.partition(",")[0].removesuffix(" for WebAssembly") for tool in tools
        if tool.kind in ("clang", "pocl") or "Intel" in tool.name
    ]
    text = "That is evidence, not a proof."
    if len(same) > 1:
        names = f"{', '.join(same[:-1])} and {same[-1]}"
        text += f" {names} are built on LLVM, so they can share a fault."
    return text


# }}}


# {{{ the check


def _concrete(schedule: Any) -> Any:
    """The schedule with a type for each type parameter: its default, or a wide one."""
    source = schedule.source
    if not getattr(source, "is_generic", False):
        return schedule
    wide = {
        "floating": np.float64, "complex": np.complex128,
        "integer": np.int64, "integral": np.int64,
    }
    types = {
        each: each.default or wide.get(str(getattr(each, "kind", "")), np.float64)
        for each in source.unbound_type_params
    }
    # a schedule is not made while one of these has no default
    constants = {
        name: default for name, (_, default) in source.unbound_const_params.items()
    }
    return schedule.specialize(types, **constants)


def _plain_rows(schedule: Any, source: Any, cases: Sequence[Case]) -> list[Row]:
    """Plain Python, and the interpreter on what the schedule made of the kernel."""
    from loopty.ir.interpret import interpret

    rows = []
    ways: list[tuple[str, Callable]] = []
    if callable(source):
        ways.append(("plain Python", lambda given: source(**given)))
    ways.append(("the interpreter", lambda given: interpret(schedule.term, given)))
    for name, run in ways:
        answer = Answer("right")
        note = ""
        for case in cases:
            given = {k: _copied(v) for k, v in case.inputs.items()}
            try:
                with np.errstate(all="ignore"):
                    run(given)
            except Exception as error:  # noqa: BLE001 - it says why
                answer, note = Answer("not checked"), _first_line(error)
                break
            left = {name: buffer_of(given[name]) for name in case.want}
            answer = _worse(answer, case.judge(left, by=name))
        rows.append(_row(name, answer, note))
    return rows


_ORDER = ("right", "agrees", "differs", "wrong")


def _worse(one: Answer, other: Answer) -> Answer:
    return max(one, other, key=lambda each: _ORDER.index(each.state))


def _row(name: str, answer: Answer, note: str = "") -> Row:
    if answer.state in ("wrong", "differs"):
        note = answer.got
        if answer.right:
            other = "it has to be" if answer.state == "wrong" else "plain Python gives"
            note += f", and {other} {answer.right}"
    return Row(name, answer.state, note)


def _judged(
    stage: Stage, cases: Sequence[Case], ran: Ran, build: Build, name: str
) -> tuple[Answer, int]:
    """The answer about a run, and which case it is about."""
    if ran.state in ("crashed", "timed out"):
        how = "it crashes" if ran.state == "crashed" else "it does not end"
        return Answer("wrong", how), -1
    worst, where = Answer("right"), 0
    for at, (case, outputs) in enumerate(zip(cases, ran.outputs, strict=True)):
        left = stage.left(case.inputs, outputs)
        answer = case.judge(left, build.flags, name)
        if _ORDER.index(answer.state) > _ORDER.index(worst.state):
            worst, where = answer, at
    return worst, where


class Comparison:
    """Runs ``cases`` on every tool, and says what came out once they are done."""

    def __init__(
        self,
        schedule: Any,
        cases: Sequence[Case],
        tools: Sequence[Any],
        pool: ThreadPoolExecutor,
        *,
        kernel: Any = None,
        in_use: InUse | None = None,
    ) -> None:
        self.name, self.cases, self.kernel = schedule.term.name, cases, kernel
        self.builds = _Builds(schedule, [case.inputs for case in cases], in_use)
        #: Each tool with its builds, and why there are none.
        self.jobs: list[tuple[Any, list[Build], str]] = []
        for tool in tools:
            if isinstance(tool, Row):
                self.jobs.append((tool, [], tool.note))
                continue
            try:
                # loopy prints a kernel that it refuses
                with contextlib.redirect_stdout(io.StringIO()):
                    self.jobs.append((tool, self.builds.of(tool), ""))
            except FaultyCompilerError as error:
                self.jobs.append((tool, [], f"loopty does not use it. {error}"))
            except Exception as error:  # noqa: BLE001 - it may not fit a target
                self.jobs.append((tool, [], _first_line(error)))
        self.runs = [
            [pool.submit(tool.run, each.program, each.flags) for each in made]
            for tool, made, _ in self.jobs
        ]

    def rows(self) -> list[Row]:
        """A line for each tool. It waits for the runs."""
        rows = []
        #: For each tool with a wrong result, the build and the case.
        self.wrong: list[tuple[Any, Build, int]] = []
        for (tool, made, note), runs in zip(self.jobs, self.runs, strict=True):
            answer = Answer("not checked")
            for build, run in zip(made, runs, strict=True):
                ran = run.result()
                if ran.state in ("not built", "not run"):
                    why = "the program does not build. " * (ran.state == "not built")
                    note = note or why + ran.said
                    continue
                stage = self.builds.stage(tool.target)
                one, at = _judged(stage, self.cases, ran, build, tool.name)
                known = answer.state != "not checked"
                answer = _worse(answer, one) if known else one
                if one.state == "wrong":
                    self.wrong.append((tool, build, at))
                    break
            note *= answer.state == "not checked"
            rows.append(_row(tool.name, answer, note))
        return rows

    def faults(self) -> list[Fault]:
        """Who is at fault for each wrong result that :meth:`rows` found."""
        out = []
        for tool, build, at in self.wrong:
            others = [
                each for each, made, _ in self.jobs
                if each is not tool and made and each.target == tool.target
            ]
            stage = self.builds.stage(tool.target)
            out.append(
                _blamed(tool, build, stage, self.cases, at, others, self.kernel)
            )
        return out


def _blamed(
    tool: Any, build: Build, stage: Stage, cases: Sequence[Case], at: int,
    others: Sequence[Any], kernel: Any,
) -> Fault:
    def one(at: int) -> Program:
        return replace(build.program, calls=(build.program.calls[at],))

    if at < 0:  # it crashed, so ask each call which one does it
        at = next(
            (
                each for each in range(len(cases))
                if tool.run(one(each), build.flags).state in ("crashed", "timed out")
            ),
            len(cases) - 1,
        )
    case = cases[at]

    def judge(outputs: Any, flags: Sequence[str]) -> Answer:
        return case.judge(stage.left(case.inputs, outputs), flags, tool.name)

    proof = ""
    if case.kernel is not None:
        ran = tool.run(one(at), build.flags)
        if ran.state == "done":
            left = stage.left(case.inputs, ran.outputs[0])
            said = judge_runs(
                case.kernel,
                {k: v if np.isscalar(v) else buffer_of(v)
                 for k, v in case.inputs.items()},
                {tool.name: left},
                flags={tool.name: build.flags},
            )
            if said.wrong and said.right is not None and said.right.proved:
                proof = said.right.summary
    return find(
        tool, one(at), build.flags, judge, kernel=str(stage.term.name),
        others=others, proof=proof,
    )


def cross_check(
    schedule: Any, inputs: Mapping[str, Any] | None = None, *,
    tools: Sequence[Any] | None = None, in_use: InUse | None = None,
) -> CrossCheck:
    """Compare what every compiler and device here makes of ``schedule``.

    See :meth:`loopty.Schedule.cross_check`. Raises
    :class:`~loopty.backends.standalone.NotCovered` with what to do where no inputs can
    be chosen.
    """
    schedule = _concrete(schedule)
    source = schedule.source
    term = schedule.term
    # Some steps change the arguments. Then the kernel as written has others.
    same = getattr(source, "term", None)
    judged = source if same is not None and _alike(same, term) else term
    cases, sizes = _cases(schedule, judged, inputs or {})
    rows = _plain_rows(schedule, judged, cases)
    tools = tools_here() if tools is None else tools
    with ThreadPoolExecutor(_JOBS) as pool:
        found = Comparison(schedule, cases, tools, pool, kernel=judged, in_use=in_use)
        more = found.rows()
    faults = found.faults()
    if any(row.state == "wrong" for row in rows):
        faults = [*_loopty_is_wrong(term.name, rows), *faults]
    ran = [
        tool for tool, row in zip(tools, more, strict=True)
        if row.state != "not checked"
    ]
    return CrossCheck(
        term.name, _where(sizes), (*rows, *more), tuple(faults),
        all(case.exact for case in cases), _rule(cases), _shared(ran),
    )


def _alike(one: Any, other: Any) -> bool:
    return [(n, str(t)) for n, t in one.params] == [
        (n, str(t)) for n, t in other.params
    ]


def _loopty_is_wrong(kernel: str, rows: Sequence[Row]) -> Iterator[Fault]:
    for row in rows:
        if row.state == "wrong":
            yield Fault(
                kernel, row.name, "python", "loopty",
                f"{row.name[0].upper()}{row.name[1:]} computes {kernel} wrongly: "
                f"{row.note}. That is loopty's fault, not a compiler's.",
            )


# }}}


# {{{ at the first call

_DONE: weakref.WeakKeyDictionary[Any, set[InUse]] = weakref.WeakKeyDictionary()


def at_first_call(schedule: Any, in_use: InUse) -> Callable[[], None] | None:
    """What a compiled kernel runs before its first call, or ``None``.

    A fault of the compiler or device ``in_use`` raises
    :class:`~loopty.backends.known_faults.FaultyCompilerError`, because the call would
    give wrong numbers. A fault of another one is a warning.
    """
    if not cross_check_asked():
        return None

    def check() -> None:
        with contextlib.suppress(TypeError):
            done = _DONE.setdefault(schedule, set())
            if in_use in done:
                return
            done.add(in_use)
        try:
            tools = tools_here()
            if in_use.target == "c" and not any(map(in_use.is_, tools)):
                tools.insert(0, CTool(in_use.name, "cc", in_use.name))
            found = cross_check(schedule, tools=tools, in_use=in_use)
        except Exception as error:  # noqa: BLE001 - the check must not stop the call
            name = getattr(getattr(schedule, "term", None), "name", "a kernel")
            _say(f"{name} is not checked. {_first_line(error)}")
            return
        if found:
            ran = [row.name for row in found.rows if row.state != "not checked"]
            _say(f"{found.kernel} is right on {', '.join(ran[2:]) or 'nothing here'}.")
            return
        used = [tool.name for tool in tools if in_use.is_(tool)]
        for fault in found.faults:
            if fault.whose == "loopty" or fault.tool in used:
                raise FaultyCompilerError(str(found))
        warnings.warn(str(found), WrongResult, stacklevel=4)

    return check


def _say(text: str) -> None:
    print(f"{VARIABLE}: {text}", file=sys.stderr)


# }}}
