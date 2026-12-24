"""Who is at fault when a compiled kernel gives a wrong number, and what avoids it.

:func:`find` takes a compiler, a program of :mod:`loopty.backends.standalone` that it
gets wrong, and a judge of the results. It asks in this order:

1. Do the sanitizers find an error in loopty's C, or is the C wrong without
   optimization too, whatever compiles it? Then the fault is loopty's.
2. Which level and which flags does the fault need?
3. Which single flag avoids it?
4. Which statements can go? What is left is written to a file.
"""

from __future__ import annotations

import platform
import re
import subprocess
import time
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from loopty import __version__
from loopty.backends import known_faults
from loopty.backends.standalone import CTool, Program, Ran, write_example
from loopty.verify.right_value import _LOOSE, _shown

__all__ = ["Answer", "Fault", "find"]

REPORT = "https://github.com/xywei/loopty/issues/new"

#: Seconds to spend on a smaller program.
SHRINK_LIMIT = 30.0
#: Seconds after which a program does not end.
QUICK_LIMIT = 3.0
_JOBS = 4


@dataclass(frozen=True)
class Answer:
    """What the right value says about what a run left in its arrays."""

    #: ``"right"``, ``"agrees"`` where rounding explains a difference, ``"differs"``
    #: where nothing decides who is right, or ``"wrong"``.
    state: str
    #: ``y[0] = 326``, the first cell that is not right.
    got: str = ""
    #: ``272``, or the numbers it may lie between.
    right: str = ""

    @property
    def is_good(self) -> bool:
        return self.state in ("right", "agrees")


@dataclass(frozen=True)
class Fault:
    """A wrong number, and what is known about it. It prints as the message."""

    kernel: str
    tool: str
    target: str
    #: ``"compiler"``, ``"loopty"`` or ``"unknown"``.
    whose: str
    sentence: str
    #: The flags that the fault needs, the level first.
    needs: tuple[str, ...] = ()
    #: The flag that avoids it, and what to write in Python.
    avoided_by: str = ""
    what_to_do: str = ""
    #: The file that shows it without loopty.
    example: str = ""
    proof: str = ""

    def __str__(self) -> str:
        lines = [self.sentence]
        if self.what_to_do:
            lines.append(f"What to do: {self.what_to_do}")
        if self.example:
            lines.append(f"Example without loopty: {self.example}")
        if self.proof:
            lines.append(self.proof)
        ask = "Please report it"
        if self.whose == "compiler":
            ask += ", so that loopty avoids it for everyone"
        lines.append(f"{ask}: {REPORT}" + " (add the file)" * bool(self.example))
        return "\n".join(lines)


# {{{ flags


def _is_level(flag: str) -> bool:
    return re.fullmatch(r"-O(\d|s|z|g|fast)", flag) is not None


def _at(level: str, flags: Sequence[str]) -> list[str]:
    return [level, *(flag for flag in flags if not _is_level(flag))]


def _plain(flags: Sequence[str]) -> list[str]:
    """The same build without optimization, fusing and fast math."""
    fast = {*_LOOSE, "-ffp-contract=fast", "-march=native", "-mrelaxed-simd"}
    return _at("-O0", [flag for flag in flags if flag not in fast])


def _shown_flags(flags: Sequence[str]) -> str:
    return " ".join(flags) or "its default options"


#: The usual suspects, tried first.
_AVOID = {
    "gcc": (
        "-ffp-contract=off", "-fno-split-loops", "-fno-tree-loop-vectorize",
        "-fno-tree-slp-vectorize", "-fno-tree-vectorize",
    ),
    "clang": (
        "-ffp-contract=off", "-fno-vectorize", "-fno-slp-vectorize",
        "-fno-unroll-loops", "-fno-fast-math", "-fno-builtin",
    ),
}


def _optimizers(path: str, level: str) -> list[str]:
    """The flags that turn off each step that GCC takes at ``level``."""
    try:
        said = known_faults.limited_run(
            [path, level, "-Q", "--help=optimizers"], timeout=10
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    on = re.findall(r"^\s*-f([\w-]+)\s+\[enabled\]", said.stdout, re.M)
    return [f"-fno-{name}" for name in on]


# }}}


# {{{ smaller code


def _extent(lines: Sequence[str], at: int) -> int:
    """The end of the statement that begins in line ``at``, with all under it."""

    def indent(line: str) -> int:
        return len(line) - len(line.lstrip())

    end = at + 1
    while end < len(lines) and (
        not lines[end].strip()
        or indent(lines[end]) > indent(lines[at])
        or (lines[end].strip() in "{}" and indent(lines[end]) == indent(lines[at]))
    ):
        end += 1
    return end


def _smaller(code: str) -> Iterator[str]:
    """The code without one definition, one statement, or one condition."""
    lines = code.splitlines()
    for at, line in enumerate(lines):
        if line.startswith("#ifndef "):
            end = next(i for i in range(at, len(lines)) if lines[i] == "#endif")
            yield "\n".join([*lines[:at], *lines[end + 1 :]])
        elif line.startswith("#include "):
            yield "\n".join([*lines[:at], *lines[at + 1 :]])
    for at, line in enumerate(lines):
        text = line.strip()
        if not line.startswith(" ") or text in "{}":
            continue
        yield "\n".join([*lines[:at], *lines[_extent(lines, at) :]])
        if text.startswith("if (") or text == "else":
            yield "\n".join([*lines[:at], *lines[at + 1 :]])


def _small_whole(outputs: Any) -> bool:
    """Whether no sum of such numbers rounds, in any order."""
    return all(
        np.all(np.isfinite(a)) and np.all(a == np.rint(a.real) + 1j * np.rint(a.imag))
        and np.all(np.abs(a) < 2**20)
        for done in outputs for a in done.values()
    )


def _same(first: Any, second: Any) -> bool:
    return all(
        np.array_equal(a[name], b[name])
        for a, b in zip(first, second, strict=True) for name in a
    )


# }}}


class _Case:
    """One tool that gets one program wrong with ``flags``."""

    def __init__(
        self, tool: Any, program: Program, flags: Sequence[str],
        judge: Callable[[Any, Sequence[str]], Answer],
    ) -> None:
        #: The tool with its own time limit, for the sanitizers.
        self.given = tool
        if isinstance(tool, CTool):  # small programs, and many of them may hang
            tool = replace(tool, limit=min(QUICK_LIMIT, tool.limit or QUICK_LIMIT))
        self.tool, self.program, self.flags = tool, program, list(flags)
        self._judge = judge

    def try_(self, flags: Sequence[str], tool: Any = None) -> tuple[Ran, Answer]:
        ran = (tool or self.tool).run(self.program, flags)
        return ran, self.answer(ran, flags)

    def answer(self, ran: Ran, flags: Sequence[str]) -> Answer:
        if ran.state == "done":
            return self._judge(ran.outputs[0], flags)
        bad = ran.state in ("crashed", "timed out")
        return Answer("wrong" if bad else "unknown", ran.state)

    def is_good(self, flags: Sequence[str]) -> bool:
        return self.try_(flags)[1].is_good

    def is_wrong(self, flags: Sequence[str]) -> bool:
        return self.try_(flags)[1].state == "wrong"

    def first_that_helps(self, flags: Sequence[str]) -> str:
        with ThreadPoolExecutor(_JOBS) as pool:
            tried = pool.map(lambda flag: self.is_good([*self.flags, flag]), flags)
            return next((f for f, good in zip(flags, tried, strict=True) if good), "")


_SANITIZE = (
    # without optimization, so that a fault of the compiler does not show here
    "-O0", "-g0", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
    # loopty's C counts on this, and builds with it
    "-fwrapv",
)


@dataclass(frozen=True)
class _Sanitized:
    """What the sanitizers of the first compiler that has them say about the C."""

    #: The compiler, or nothing where no run of theirs came to an answer.
    tool: Any = None
    #: Its name and the error it found, if any.
    name: str = ""
    error: str = ""
    #: The compilers whose sanitizers were stopped before they came to an answer.
    stopped: tuple[str, ...] = ()

    @property
    def unfinished(self) -> str:
        """A sentence for a fault that no sanitizer checked for lack of time."""
        if self.name or not self.stopped:
            return ""
        return (
            f" The sanitizers of {' and '.join(self.stopped)} did not finish in time, "
            "so an error in loopty's C is not ruled out."
        )


def _sanitized(case: _Case, tools: Sequence[Any]) -> _Sanitized:
    """Asks the sanitizers. They make a program slow, so ``tools`` have a long limit."""
    stopped = []
    std = [flag for flag in case.flags if flag.startswith("-std=")]
    for tool in tools:
        ran = tool.run(case.program, [*std, *_SANITIZE])
        if ran.state == "done":
            return _Sanitized(tool, tool.name)
        found = re.search(r"(runtime error|AddressSanitizer): (.*)", ran.said)
        if ran.state == "crashed" and found:
            return _Sanitized(tool, tool.name, found[2].partition(" on address")[0])
        if ran.state == "timed out":
            stopped.append(tool.name)
    return _Sanitized(stopped=tuple(stopped))


def _message_of(ran: Ran, answer: Answer) -> str:
    if ran.state == "crashed":
        return "the program crashes"
    if ran.state == "timed out":
        return "the program does not end"
    return answer.got


def find(
    tool: Any,
    program: Program,
    flags: Sequence[str],
    judge: Callable[[Any, Sequence[str]], Answer],
    *,
    kernel: str,
    others: Sequence[Any] = (),
    proof: str = "",
) -> Fault:
    """Who is at fault for the wrong result of ``program``, which makes one call.

    ``judge`` takes what the call left in the outputs and the flags of the build.
    ``others`` are more tools for the same target.
    """
    case = _Case(tool, program, flags, judge)
    find_in = _find_in_opencl if program.target == "opencl" else _find_in_c
    return replace(find_in(case, kernel, others), proof=proof)


# {{{ C and WebAssembly


def _find_in_c(case: _Case, kernel: str, others: Sequence[Any]) -> Fault:
    tool, language = case.tool, "C"
    ran, wrong = case.try_(case.flags)
    compilers = [t for t in (tool, *others) if isinstance(t, CTool)]
    sanitized = _Sanitized()
    if case.program.target == "c":
        sanitized = _sanitized(case, [case.given, *compilers[1:]])
    make = _maker(case, kernel)
    if sanitized.error:
        return make(
            "loopty",
            f"Loopty's {language} for {kernel} has an error: {sanitized.error} (found "
            f"by the sanitizers of {sanitized.name}). That is loopty's fault, not the "
            "compiler's.",
        )
    if wrong.state != "wrong":
        return make(
            "unknown",
            f"{tool.name} gave a wrong result for {kernel} once, and a right one when "
            f"it was tried again.{sanitized.unfinished}",
        )
    plain = _plain(case.flags)
    base, base_answer = case.try_(plain)
    if base_answer.state == "unknown":  # the code itself needs one of the flags
        plain = _at("-O0", case.flags)
        base, base_answer = case.try_(plain)
    if not base_answer.is_good:
        for other in compilers:
            if other.name == tool.name:
                continue
            _, second = case.try_(_plain(case.flags), other)
            if second.is_good:
                return make(
                    "compiler",
                    f"{tool.name} computes {kernel} wrongly at every level: "
                    f"{_message_of(base, base_answer)} at -O0, and it has to be "
                    f"{wrong.right}. {other.name} is right for the same C."
                    + sanitized.unfinished,
                    needs=("-O0",),
                    what_to_do=f"set CC={other.path}, and use sched.compile_c().",
                )
        gives = _message_of(base, base_answer)
        return make(
            "loopty",
            f"Loopty's {language} for {kernel} is wrong: {gives} also at -O0"
            + (f", and it has to be {base_answer.right}" if base_answer.right else "")
            + ". That is loopty's fault, not the compiler's.",
        )

    needs = _needed(case)
    avoided = _avoided(case)
    todo = _words(case, avoided)
    case, base = _shrunk(case, needs, plain, base, sanitized.tool)
    ran, _ = case.try_(needs)
    cell, gives, right = _first_difference(ran, base)
    level = needs[0] if needs and _is_level(needs[0]) else _shown_flags(needs)
    clean = "."
    if sanitized.name:
        clean = f", and the sanitizers of {sanitized.name} find no error in it."
    what = f"computes {kernel} wrongly at"
    if ran.state != "done":
        does = "crashes" if ran.state == "crashed" else "does not end"
        what = f"makes a program that {does} of {kernel} at"
    others = [flag for flag in needs if not _is_level(flag)]
    slow = "-O0"
    if others and not case.is_good(_at("-O0", needs)):
        slow = f"-O0 without {' '.join(others)}"
    numbers = f"{cell[0]}[{cell[1]}] = {right} at {slow}"
    if gives:
        numbers += f" and {gives} at {level}"
    whose = f"Loopty's {language} is right: the same C gives {numbers}{clean}"
    return _maker(case, kernel)(
        "compiler",
        f"{tool.name} {what} {_shown_flags(needs)}. {whose}{sanitized.unfinished}",
        needs=tuple(needs),
        avoided_by=avoided,
        what_to_do=todo,
        cell=cell,
        right=right,
        gives=gives,
    )


def _needed(case: _Case) -> list[str]:
    """The flags without which the result is right, the level first."""
    kept = list(case.flags)
    for flag in [f for f in reversed(kept) if not _is_level(f)]:
        less = [f for f in kept if f != flag]
        if case.is_wrong(less):
            kept = less
    level = next((f for f in kept if _is_level(f)), "")
    return [level, *(f for f in kept if f != level)] if level else kept


def _avoided(case: _Case) -> str:
    """The most special flag that makes the build right, or a lower level."""
    kind = case.tool.kind if case.tool.kind in _AVOID else "clang"
    found = case.first_that_helps(_AVOID[kind])
    if not found and kind == "gcc":
        level = next((f for f in case.flags if _is_level(f)), "-O0")
        found = case.first_that_helps(_optimizers(case.tool.path, level))
    if found:
        return found
    for level in ("-O2", "-O1", "-O0"):
        if case.is_good(_at(level, case.flags)):
            return level
    return ""


def _words(case: _Case, avoided: str) -> str:
    if case.program.target == "wasm":
        without = {
            "relaxed_simd": [f for f in case.flags if f != "-mrelaxed-simd"],
            "fast_math": [f for f in case.flags if f != "-ffast-math"],
        }
        for option, flags in without.items():
            if flags != case.flags and case.is_good(flags):
                return f"compile_wasm(sched, {option}=False) avoids it" + (
                    f". So does the flag {avoided}." if avoided else "."
                )
        if _is_level(avoided):
            return f"compile_wasm(sched, opt_level={avoided[2:]}) avoids it."
        return "use another WebAssembly toolchain." + (
            f" The flag {avoided} avoids it." if avoided else ""
        )
    if not avoided:
        other = known_faults.another_c_compiler(case.tool.path)
        if other is None:
            return "no flag avoids it. Use another compiler: set CC to its path."
        return f"no flag avoids it. Set CC={other}, and use sched.compile_c()."
    if _is_level(avoided):
        return f"sched.compile_c(opt_level={avoided[2:]}) avoids it."
    return f'sched.compile_c(extra_flags=("{avoided}",)) avoids it.'


def _shrunk(
    case: _Case, needs: Sequence[str], plain: Sequence[str], base: Ran, sanitizer: Any
) -> tuple[_Case, Ran]:
    """The case with fewer statements, and its right result."""
    if not _small_whole(base.outputs):
        return case, base
    until = time.monotonic() + SHRINK_LIMIT
    first, _ = case.try_(needs)
    # a build that starts every variable with other bits shows one never set
    filled = [*plain, "-ftrivial-auto-var-init=pattern"]
    fills = case.tool.run(case.program, filled).state == "done"

    def still(code: str) -> Ran | None:
        less = replace(case.program, code=code)
        wrong = case.tool.run(less, needs)
        if wrong.state != first.state:
            return None
        right = case.tool.run(less, plain)
        if right.state != "done" or not _small_whole(right.outputs):
            return None
        if wrong.state == "done" and _same(wrong.outputs, right.outputs):
            return None
        checks = [(case.tool, filled)] * fills
        checks += [(sanitizer, _SANITIZE)] * (sanitizer is not None)
        for tool, flags in checks:
            ran = tool.run(less, flags)
            if ran.state != "done" or not _same(ran.outputs, right.outputs):
                return None
        return right

    code = case.program.code
    going = True
    while going:
        going = False
        for less in _smaller(code):
            if time.monotonic() > until:
                going = False
                break
            right = still(less)
            if right is not None:
                code, base, going = less, right, True
                break
    if code == case.program.code:
        return case, base

    def judge(outputs: Any, flags: Sequence[str]) -> Answer:
        same = _same([outputs], base.outputs)
        return Answer("right" if same else "wrong")

    less = replace(case.program, code=code)
    return _Case(case.tool, less, case.flags, judge), base


def _first_difference(
    wrong: Ran, right: Ran
) -> tuple[tuple[str, int], str, str]:
    """The first cell that differs, the wrong number and the right one."""
    good = right.outputs[0]
    if wrong.state == "done":
        for name, value in good.items():
            bad = wrong.outputs[0][name].reshape(-1)
            flat = value.reshape(-1)
            at = np.flatnonzero(~((bad == flat) | (np.isnan(bad) & np.isnan(flat))))
            if at.size:
                return (name, int(at[0])), *_pair(bad[at[0]], flat[at[0]])
    name = next((n for n, value in good.items() if value.size), next(iter(good)))
    flat = good[name].reshape(-1)
    return (name, 0), "", _pair(flat[0], flat[0])[1] if flat.size else "0"


def _pair(bad: Any, good: Any) -> tuple[str, str]:
    if np.iscomplexobj(good):
        part = "real" if bad.real != good.real else "imag"
        return _shown(getattr(bad, part)), f"{part} {_shown(getattr(good, part))}"
    return _shown(bad), _shown(good)


# }}}


# {{{ OpenCL


def _find_in_opencl(case: _Case, kernel: str, others: Sequence[Any]) -> Fault:
    tool, off = case.tool, "-cl-opt-disable"
    make = _maker(case, kernel)
    ran, wrong = case.try_(case.flags)
    if wrong.state != "wrong":
        return make(
            "unknown",
            f"{tool.name} gave a wrong result for {kernel} once, and a right one when "
            "it was tried again.",
        )
    gives = _message_of(ran, wrong)
    needs = case.flags if ran.state == "timed out" else _needed(case)
    if off not in case.flags:
        base, good = case.try_([*case.flags, off])
        if good.is_good:
            cell, bad, right = _first_difference(ran, base)
            numbers = f"{cell[0]}[{cell[1]}] = {right} with {off}"
            numbers += f" and {bad} without it" if bad else f", and {gives} without it"
            return make(
                "compiler",
                f"{tool.name} computes {kernel} wrongly. Loopty's OpenCL C is right: "
                f"the same code gives {numbers}.",
                needs=tuple(needs),
                avoided_by=off,
                what_to_do=f"set PYOPENCL_BUILD_OPTIONS={off}, which avoids it, or "
                "use target='c'.",
                cell=cell,
                right=right,
                gives=bad,
            )
    for other in others:
        base, good = case.try_(case.flags, other)
        if good.is_good:
            cell, bad, right = _first_difference(ran, base)
            return make(
                "compiler",
                f"{tool.name} computes {kernel} wrongly: {gives}. The same OpenCL C "
                f"is right on {other.name}.",
                needs=tuple(needs),
                what_to_do=f"use target='c', or {other.name}.",
                cell=cell,
                right=right,
                gives=bad,
            )
    return make(
        "unknown",
        f"{tool.name} computes {kernel} wrongly: {gives}"
        + (f", and it has to be {wrong.right}" if wrong.right else "")
        + ". No other OpenCL device here is right for the same code, so loopty cannot "
        "tell whether the driver or loopty is at fault.",
        what_to_do="use target='c'.",
    )


# }}}


# {{{ the file


def _maker(case: _Case, kernel: str) -> Callable[..., Fault]:
    """Makes the fault and writes its file."""

    def make(
        whose: str, sentence: str, *, needs: tuple[str, ...] = (),
        avoided_by: str = "", what_to_do: str = "",
        cell: tuple[str, int] | None = None, right: str = "", gives: str = "",
    ) -> Fault:
        example = ""
        if cell is not None:
            example = _write(case, kernel, needs, avoided_by, cell, right)
        return Fault(
            kernel, case.tool.name, case.program.target, whose, sentence, needs,
            avoided_by, what_to_do, example,
        )

    return make


def _write(
    case: _Case, kernel: str, needs: Sequence[str], avoided: str,
    cell: tuple[str, int], right: str,
) -> str:
    target = case.program.target
    name = case.tool.name.partition(",")[0].removesuffix(" for WebAssembly")
    slug = re.sub(r"[^\w.]+", "_", name).strip("_").lower()
    stem = f"fault_{slug}_{kernel}"
    flags = " ".join(needs)
    if target == "c":
        how = [f"{case.tool.kind} {flags} {stem}.c -lm && ./a.out"]
    elif target == "wasm":
        relaxed = "+relaxed_simd" * ("-mrelaxed-simd" in needs)
        own = " ".join(f for f in needs if f != "-mrelaxed-simd")
        compiler = "clang --target=wasm32 -msimd128 -nostdlib"
        if case.tool.toolchain.kind == "zig":
            compiler = "zig cc -target wasm32-freestanding"
            compiler += f" -mcpu=generic+simd128{relaxed}"
        elif relaxed:
            compiler += " -mrelaxed-simd"
        how = [
            f"{compiler} {own} -Wl,--no-entry {stem}.c -o {stem}.wasm",
            f"wasmtime run --invoke check {stem}.wasm",
        ]
    else:
        device = case.tool.device
        how = [f"python {stem}.py {device.platform} {device.index} {flags}".rstrip()]
    header = [f"{case.tool.name} computes this wrongly.", ""]
    header += [f"  {line}" for line in how]
    header.append("")
    if target != "opencl":
        levels = ("-O0", "-O1", "-O2", "-O3")
        good = [level for level in levels if case.is_good(_at(level, needs))]
        others = " ".join(flag for flag in needs if not _is_level(flag))
        header.append(
            f"It is right at {', '.join(good) or f'-O0 without {others}'}."
        )
    if avoided:
        header.append(f"It is right with {avoided}.")
    header.append(
        f"Written by loopty {__version__} from the kernel {kernel}, on "
        f"{platform.machine()} {platform.system()}."
    )
    text = case.program.example(0, cell, right, header)
    return write_example(text, stem, ".py" if target == "opencl" else ".c")


# }}}
