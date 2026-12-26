"""Known faults of compilers and drivers, each a small program and its right numbers.

Loopty's C can be right and the compiled numbers wrong, because the compiler is at
fault. :data:`KNOWN_FAULTS` lists the cases found so far. Before the first build
with a compiler, loopty compiles and runs the entries that apply to it and
remembers the answers on disk. A compiler that gives a wrong number is used with
the flag that avoids the fault. If no flag does, the build is refused.

To add a fault, add one :class:`KnownFault`. ``tests/test_known_faults.py`` checks
every entry: its C must have no undefined behaviour, and no order of the sums and
no fused multiply-add may round.
"""

from __future__ import annotations

import contextlib
import errno
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import warnings
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

__all__ = [
    "KNOWN_FAULTS",
    "FaultyCompilerError",
    "Finding",
    "KnownFault",
    "UncheckedCompiler",
    "cannot_round",
    "examine",
    "examine_c_compiler",
    "flags_that_avoid",
]


class FaultyCompilerError(RuntimeError):
    """The compiler gives wrong numbers, and no flag is known that avoids it."""


class UncheckedCompiler(UserWarning):
    """Loopty could not finish its check of a compiler and took the safe flags."""


# {{{ the entries


@dataclass(frozen=True)
class KnownFault:
    """A fault of a compiler, and a program that shows it.

    ``code`` is C that defines ``int check(int i)``. The number ``check(i)`` has to
    return is the sum of ``terms[i]``. In OpenCL C it is a kernel,
    ``check(int i, __global double *y, __global double *z)``, run by one work item,
    and the number is the sum of all cells of ``y`` and ``z``, eight zeros each before.
    """

    name: str
    issue: int
    #: What goes wrong, as a sentence that begins with the compiler: "computes ...".
    summary: str
    #: ``"c"``, ``"opencl"``, or ``"wasm"`` for modules with relaxed operations and
    #: fast math.
    target: str
    #: :func:`~loopty.backends.toolchain.compiler_kind` of the compilers to try, or
    #: ``"pocl"`` for PoCL on any device. ``loopty doctor`` tries every entry on all.
    kinds: tuple[str, ...]
    code: str
    terms: tuple[tuple[int, ...], ...]
    #: The flags to try, one build each. The fault may need vector loops, or none.
    builds: tuple[tuple[str, ...], ...]
    #: The flags that avoid the fault. Empty if none do.
    workaround: tuple[str, ...]
    #: Whether generated code has what the fault needs. Without it every kernel may.
    can_hit: Callable[[str], bool] | None = None
    #: What the user can do when they do not.
    otherwise: str = ""
    #: Judges the compiled bytes when there is nothing here to run them with.
    reads_right: Callable[[bytes], bool] | None = None

    @property
    def expected(self) -> tuple[int, ...]:
        return tuple(map(sum, self.terms))


def _has_a_condition(code: str) -> bool:
    """Whether there is an ``if``, or a work-group whose size the kernel leaves open.

    PoCL makes a loop with conditions of its own for such a group.
    """
    return " if (" in code or "reqd_work_group_size" not in code


@dataclass
class _Statement:
    """A statement of generated C with those under it, read from the indentation."""

    text: str
    under: list[_Statement]

    @property
    def is_loop(self) -> bool:
        return re.match(r"(for|while|do)\b", self.text) is not None

    def walk(self) -> Iterator[_Statement]:
        for statement in self.under:
            yield statement
            yield from statement.walk()


def _statements(code: str) -> _Statement:
    root = _Statement("", [])
    open_ = [(-1, root)]
    for line in code.splitlines():
        text = line.lstrip()
        if not text or text[0] in "{}#":
            continue
        indent = len(line) - len(text)
        while open_[-1][0] >= indent:
            open_.pop()
        statement = _Statement(text, [])
        open_[-1][1].under.append(statement)
        open_.append((indent, statement))
    return root


def _changes_what_it_reads(loop: _Statement) -> bool:
    """Whether running a statement of ``loop`` twice can give another number."""
    written, read = set(), set()
    for statement in loop.walk():
        arrays = re.findall(r"(\w+)\[", statement.text)
        if arrays and statement.text.startswith(f"{arrays[0]}[") and (
            " = " in statement.text
        ):
            written.add(arrays.pop(0))
        read.update(arrays)
    return bool(written & read)


def _has_a_loop_under_a_condition(code: str) -> bool:
    """Whether a loop holds a condition with another loop, and other statements.

    It is no problem if the condition is of the sizes alone, like those that loopy puts
    around loops, or if the outer loop reads nothing that it writes.
    """
    sizes = {*re.findall(r"\bconst (\w+)[,)]", code), "if"}
    for loop in filter(lambda each: each.is_loop, _statements(code).walk()):
        if len(loop.under) < 2 or not _changes_what_it_reads(loop):
            continue
        for held in loop.under:
            # a name before a parenthesis is a function, and only these two differ
            names = {*re.findall(r"\b[A-Za-z_]\w*\b(?!\()|\b[gl]id\b", held.text)}
            if (
                re.match(r"(if|else)\b", held.text)
                and not names <= sizes
                and any(inner.is_loop for inner in held.walk())
            ):
                return True
    return False


def _adds_the_first_parameter(wasm: bytes) -> bool:
    """Do all relaxed multiply-adds of ``wasm`` add the function's first parameter?

    They add their last operand, so ``local.get 0`` has to stand before each.
    """
    # f32x4.relaxed_madd and nmadd, f64x2.relaxed_madd and nmadd
    relaxed = rb"\xfd[\x85-\x88]\x02"
    first = re.findall(rb"\x20\x00" + relaxed, wasm)
    return len(re.findall(relaxed, wasm)) == len(first)


_ANOTHER_DEVICE = (
    "Use target='c', another OpenCL device, or PoCL 7.2: "
    "pip install 'pyopencl[pocl]'."
)
_ANOTHER_DEVICE_NO_POCL = "Use target='c' or another OpenCL device."


def _is_pocl_72_or_newer(name: str) -> bool:
    """Whether ``name`` already identifies PoCL 7.2 or a newer release."""
    match = re.search(r"PoCL\s+(\d+)\.(\d+)", name)
    if match is None:
        return False
    return (int(match.group(1)), int(match.group(2))) >= (7, 2)


def _otherwise_for(fault: KnownFault, name: str) -> str:
    """User guidance for ``fault`` on ``name`` when no workaround flag avoids it."""
    if fault.otherwise == _ANOTHER_DEVICE and _is_pocl_72_or_newer(name):
        return _ANOTHER_DEVICE_NO_POCL
    return fault.otherwise

KNOWN_FAULTS: tuple[KnownFault, ...] = (
    KnownFault(
        name="loop splitting",
        issue=777,
        summary="computes a recurrence with two starting values wrongly",
        target="c",
        kinds=("gcc", "cc"),
        code="""\
__attribute__((noinline)) static void two_starts(
    int m, int n, const double *restrict x, double *restrict z, double *restrict u)
{
  for (long i = 0; i < n; ++i)
    for (long j = 0; j < m; ++j) {
      if (j == 0) u[j] = 1;
      if (j == 1) u[j] = x[i];
      if (j > 1) u[j] = u[j - 1];
      z[j] = u[j];
    }
}

int check(int i)
{
  double x[4] = {5, 6, 7, 8}, z[4] = {0}, u[4];
  two_starts(2 + i % 3, 2 + i / 3, x, z, u);
  return 100 * (int)z[0] + 10 * (int)z[1] + (int)z[1 + i % 3];
}
""",
        terms=tuple(
            (100, 10 * last, last) for last in (6, 7, 8) for _length in (2, 3, 4)
        ),
        # Without vectors the fault shows on every CPU. The second build is
        # compile_c()'s own, and shows it only where the loop is not vectorized.
        builds=(
            ("-O3", "-fno-tree-vectorize"),
            ("-O3", "-fno-trapping-math", "-march=native"),
        ),
        workaround=("-fno-split-loops",),
    ),
    KnownFault(
        name="sums of products in WebAssembly",
        issue=821,
        summary="computes acc + x * w as acc * x + w in relaxed WebAssembly",
        target="wasm",
        kinds=("clang", "gcc", "cc"),
        code="""\
typedef float f32x4 __attribute__((vector_size(16)));
typedef double f64x2 __attribute__((vector_size(16)));
#define DEFINE(name, T, op) \\
  __attribute__((noinline, export_name(#name))) \\
  T name(T acc, T x, T w) { return acc op x * w; }
DEFINE(add_f32, f32x4, +)
DEFINE(sub_f32, f32x4, -)
DEFINE(add_f64, f64x2, +)
DEFINE(sub_f64, f64x2, -)

__attribute__((export_name("check"))) int check(int i)
{
  f32x4 a = {1, 2, 3, 4}, x = {3, 3, 3, 3}, w = {5, 5, 5, 5};
  f64x2 b = {1, 2}, y = {3, 3}, v = {5, 5};
  if (i < 2) a = i == 0 ? add_f32(a, x, w) : sub_f32(a, x, w);
  else b = i == 2 ? add_f64(b, y, v) : sub_f64(b, y, v);
  return i < 2 ? (int)(a[0] + a[1] + a[2] + a[3]) : (int)(b[0] + b[1]);
}
""",
        terms=(
            (1, 15, 2, 15, 3, 15, 4, 15),
            (1, -15, 2, -15, 3, -15, 4, -15),
            (1, 15, 2, 15),
            (1, -15, 2, -15),
        ),
        builds=(("-O3",),),
        workaround=("-ffp-contract=off",),
        otherwise="Build with relaxed_simd=False, which avoids the fault.",
        reads_right=_adds_the_first_parameter,
    ),
    KnownFault(
        name="stores that run twice",
        issue=764,
        summary="runs a store under a condition twice",
        target="opencl",
        kinds=("pocl",),
        code="""\
__kernel void check(int i, __global double *restrict y, __global double *restrict z)
{
  int const m = i / 3, n = i % 3;
  double s;
  for (int k = 0; k < m; ++k) {
    s = 0;
    for (int j = 0; j < n; ++j) s = s + 1;
    z[k] = s;
  }
  if (n > 0) y[0] = y[0] + 1;
}
""",
        terms=((), (1,), (1,), (), (1, 1), (1, 2)),
        builds=((),),
        workaround=("-cl-opt-disable",),
        can_hit=_has_a_condition,
        otherwise=_ANOTHER_DEVICE,
    ),
    KnownFault(
        name="a loop under a condition",
        issue=764,
        summary="can run an update twice in a loop that also has a condition with "
        "another loop in it",
        target="opencl",
        kinds=("pocl",),
        code="""\
__kernel void check(int n, __global double *restrict y, __global double *restrict z)
{
  double s;
  for (int i = 0; i < n; ++i) {
    if (i % 2 == 0) s = 0;
    if (i == 0) {
      for (int j = 0; j < n; ++j)
        if (i % 2 == 0) s = s + 1;
      if (i % 2 == 0)
        y[n - 1] = y[n - 1] + s;
      if (i % 2 == 0) y[i] = 1;
    }
    if (i > 1 && i % 2 == 0) y[i] = 1;
  }
}
""",
        # the last cell gets n, and then every other one is set to 1
        terms=((), (1,), (1, 2), (1, 1), (1, 1, 4)),
        # The other fault's workaround brings this one out in more kernels.
        builds=((), ("-cl-opt-disable",)),
        workaround=(),
        can_hit=_has_a_loop_under_a_condition,
        otherwise=_ANOTHER_DEVICE,
    ),
)


def cannot_round(terms: Iterable[Any], digits: int) -> bool:
    """Is the sum of ``terms`` exact in every order, with ``digits`` binary digits?

    It is when all terms lie on one grid, a power of two, and the sum of their
    absolute values is below ``2**digits`` steps of it: every partial sum is then a
    number of the format. A fused multiply-add adds the same exact products, so it
    changes nothing. ``digits`` is 24 for single and 53 for double precision.
    Overflow and underflow are not looked at.
    """
    values = [value for term in terms if (value := Fraction(term))]
    if not values:
        return True
    # over one denominator, then without the powers of two that all share
    denominator = math.lcm(*(value.denominator for value in values))
    if denominator & (denominator - 1):
        return False
    counts = [abs(int(value * denominator)) for value in values]
    shared = math.gcd(*counts)
    return sum(counts) // (shared & -shared) < 2**digits


# }}}


# {{{ what a build of an entry gives


@dataclass(frozen=True)
class Outcome:
    """What one build of an entry did."""

    #: ``"right"``, ``"wrong"``, ``"crashed"`` or ``"timed out"``; ``"not run"`` if
    #: this machine cannot run it, and ``"not built"`` if the compiler refused it.
    state: str
    #: The numbers, when it printed them.
    numbers: tuple[int, ...] = ()

    @property
    def is_faulty(self) -> bool:
        return self.state in ("wrong", "crashed", "timed out")

    @property
    def is_settled(self) -> bool:
        """Would the same compiler do the same again?"""
        return self.state in ("right", "wrong", "crashed")


def judged(numbers: Sequence[int], fault: KnownFault) -> Outcome:
    state = "right" if tuple(numbers) == fault.expected else "wrong"
    return Outcome(state, tuple(numbers))


@dataclass(frozen=True)
class Finding:
    """What loopty knows about one fault in one compiler."""

    fault: KnownFault
    #: The first build that was not right, or the last one tried.
    outcome: Outcome
    #: The flags of that build.
    build: tuple[str, ...]
    #: What the same build did with the workaround. ``None`` where it needs none or
    #: there is none.
    avoided: Outcome | None = None

    @property
    def is_refused(self) -> bool:
        """Wrong as it is, and no better with the workaround."""
        return self.outcome.state in ("wrong", "crashed") and (
            self.avoided is None
            or self.avoided.state in ("wrong", "crashed", "not built")
        )

    @property
    def flags(self) -> tuple[str, ...]:
        """The workaround, unless the compiler is right or does not take it."""
        if self.avoided is None or self.avoided.state == "not built":
            return ()
        return self.fault.workaround

    @property
    def is_settled(self) -> bool:
        return (self.avoided or self.outcome).is_settled and self.outcome.is_settled


#: Compiles ``fault.code`` with the flags and gives the numbers of ``check``.
Runner = Callable[[KnownFault, tuple[str, ...]], Outcome]


def _try(
    fault: KnownFault, run: Runner, extra: tuple[str, ...] = ()
) -> tuple[Outcome, tuple[str, ...]]:
    """The first faulty build and its flags, or else the one that says most."""
    said: dict[str, tuple[Outcome, tuple[str, ...]]] = {}
    for build in fault.builds:
        outcome = run(fault, (*build, *extra))
        if outcome.is_faulty:
            return outcome, build
        said.setdefault(outcome.state, (outcome, build))
    # A build with a flag the compiler does not know does not count where another
    # one was right.
    return next(said[s] for s in ("right", "not run", "not built") if s in said)


def _find(fault: KnownFault, run: Runner) -> Finding:
    outcome, build = _try(fault, run)
    if outcome.state == "right" or not fault.workaround:
        return Finding(fault, outcome, build)
    return Finding(fault, outcome, build, _try(fault, run, fault.workaround)[0])


# }}}


# {{{ running C on this machine

#: Seconds for one build and for one run. Both take a small part of a second.
BUILD_LIMIT = 30.0
RUN_LIMIT = 10.0

_MAIN = """
#include <stdio.h>
int main(void)
{{
  for (int i = 0; i < {count}; ++i) printf("%d\\n", check(i));
  return 0;
}}
"""


def limited_run(
    command: Sequence[str], *, timeout: float, stdout: Any = subprocess.PIPE
) -> subprocess.CompletedProcess[str]:
    """Run ``command`` like ``subprocess.run`` and stop it with all it started.

    A compiler driver starts the real compiler as another process, which would go
    on after the driver is stopped and hold its output open.
    """
    process = subprocess.Popen(
        list(command),
        stdin=subprocess.DEVNULL,
        stdout=stdout,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        start_new_session=os.name == "posix",
    )
    try:
        out, err = process.communicate(timeout=timeout)
    except BaseException:
        if os.name == "posix":
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        else:
            process.kill()
        process.communicate()
        raise
    return subprocess.CompletedProcess(command, process.returncode, out, err)


#: The exit code of a program that the loader could not start, because a library is
#: missing or is made for a newer processor. The programs here never return it.
NOT_STARTED = 127


def _run_c(cc: str, fault: KnownFault, flags: tuple[str, ...]) -> Outcome:
    from loopty.backends.toolchain import C_FLAGS

    with tempfile.TemporaryDirectory(prefix="loopty_known_fault_") as folder:
        source, program = Path(folder) / "check.c", Path(folder) / "check"
        source.write_text(fault.code + _MAIN.format(count=len(fault.terms)))
        command = [cc, "-std=c99", *C_FLAGS, *flags, str(source), "-o", str(program)]
        try:
            built = limited_run(command, timeout=BUILD_LIMIT)
            if built.returncode != 0:
                # Loopty links libraries. A compiler that links no programs is
                # good enough for that, but its fault cannot be seen here.
                built = limited_run([*command, "-c"], timeout=BUILD_LIMIT)
                return Outcome("not built" if built.returncode else "not run")
            done = limited_run([str(program)], timeout=RUN_LIMIT)
        except subprocess.TimeoutExpired:
            return Outcome("timed out")
        except OSError as exc:
            # A program for another machine, or a folder that runs no programs.
            if exc.errno in (errno.ENOEXEC, errno.EACCES, errno.EPERM):
                return Outcome("not run")
            raise
    if done.returncode in (-signal.SIGTERM, -9):
        return Outcome("not run")  # stopped from outside, for example for memory
    if done.returncode == NOT_STARTED:
        return Outcome("not run")
    if done.returncode != 0:
        return Outcome("crashed")
    return judged([int(line) for line in done.stdout.split()], fault)


# }}}


# {{{ asking once for each compiler

_LOCK = threading.RLock()
_FOUND: dict[str, tuple[Finding, ...]] = {}


def _key(target: str, identity: Sequence[Any], faults: Sequence[KnownFault]) -> str:
    """Names the compiler, the checks, and the CPU where a check depends on it."""
    from loopty.backends.disk_cache import _hash_payload, python_abi_fingerprint

    entries = [
        [f.name, f.code, list(f.terms), list(f.builds), list(f.workaround)]
        for f in faults
    ]
    native = any("-march=native" in build for f in faults for build in f.builds)
    if native:
        from loopty.backends.native_c import host_cpu_fingerprint
    return _hash_payload(
        {
            "target": target,
            "compiler": list(identity),
            "machine": python_abi_fingerprint()[:2],
            "cpu": host_cpu_fingerprint() if native else "",
            "entries": entries,
        }
    )


def examine(
    target: str,
    name: str,
    kind: str,
    identity: Sequence[Any],
    run: Runner,
    *,
    again: bool = False,
) -> tuple[Finding, ...]:
    """Try the known faults of ``target`` on a compiler, or recall the answers.

    ``name`` is what a message calls the compiler, ``kind`` one of the kinds of
    :attr:`KnownFault.kinds`, and ``identity`` all that changes when the compiler
    does. ``run`` builds and runs one entry. A warning says when a check did not
    finish.

    ``again`` is for ``loopty doctor``: it tries every entry of the target, whatever
    the kind, recalls nothing, and leaves it to the caller to say what it found.
    """
    faults = [
        f for f in KNOWN_FAULTS if f.target == target and (again or kind in f.kinds)
    ]
    if not faults:
        return ()
    key = _key(target, identity, [f for f in faults if kind in f.kinds])
    with _LOCK:
        found = None if again else _FOUND.get(key) or _recalled(key, faults)
        if found is None:
            found = tuple(_find(fault, run) for fault in faults)
            if not again:
                _say_what_did_not_finish(name, found)
            # what a build asks for
            asked = tuple(finding for finding in found if kind in finding.fault.kinds)
            if asked and all(finding.is_settled for finding in asked):
                _remember(key, asked)
                _FOUND[key] = asked
        if not again:
            _FOUND[key] = found
    return found


def _recalled(key: str, faults: Sequence[KnownFault]) -> tuple[Finding, ...] | None:
    from loopty.backends import disk_cache

    folder = disk_cache._safe_tier_dir("compiler_checks")
    if folder is None:
        return None
    path = folder / f"{key}.json"
    try:
        stat = os.stat(path)
        if disk_cache._owner_problem(stat) is not None:
            return None
        rows = json.loads(path.read_text(encoding="utf-8"))
        found = tuple(
            Finding(
                fault,
                Outcome(row["state"], tuple(row["numbers"])),
                tuple(row["build"]),
                Outcome(row["avoided"]) if row["avoided"] else None,
            )
            for fault, row in zip(faults, rows, strict=True)
        )
    except (OSError, ValueError, KeyError, TypeError):
        return None
    disk_cache._touch_lazy(path, stat)
    return found


def _remember(key: str, found: Sequence[Finding]) -> None:
    from loopty.backends import disk_cache

    folder = disk_cache._safe_tier_dir("compiler_checks", create=True)
    if folder is None:
        return
    rows = [
        {
            "fault": finding.fault.name,
            "state": finding.outcome.state,
            "numbers": finding.outcome.numbers,
            "build": finding.build,
            "avoided": finding.avoided.state if finding.avoided else None,
        }
        for finding in found
    ]
    # One file for each compiler, put in place whole: processes that check at the
    # same time write the same answer.
    disk_cache._atomic_write_bytes(
        folder / f"{key}.json", json.dumps(rows, indent=1).encode()
    )


def examine_c_compiler(cc: str, *, again: bool = False) -> tuple[Finding, ...]:
    """What loopty knows about the C compiler that ``cc`` runs."""
    from loopty.backends.disk_cache import compiler_identity
    from loopty.backends.toolchain import compiler_kind

    path = shutil.which(cc)
    if path is None:
        return ()
    identity = compiler_identity(path)

    def run(fault: KnownFault, flags: tuple[str, ...]) -> Outcome:
        return _run_c(path, fault, flags)

    name = f"{path} ({identity[1]})" if identity[1] else path
    kind = compiler_kind(identity[1])
    return examine("c", name, kind, identity, run, again=again)


# }}}


# {{{ OpenCL devices

#: Seconds for the checks of a device. They stop at the first that hangs.
DEVICE_LIMIT = 60.0

_OPENCL_CHECK = Path(__file__).with_name("_opencl_check.py")


@dataclass(frozen=True)
class OpenCLDevice:
    """A device as another process finds it, and what names its driver."""

    platform: int
    index: int
    runtime: str
    version: str
    name: str
    driver: str
    is_cpu: bool
    has_doubles: bool = True

    @property
    def kind(self) -> str:
        """``"pocl"`` on a GPU too. The check says whether it has the faults there."""
        pocl = self.runtime == "Portable Computing Language"
        return "pocl" if pocl else "opencl"

    @property
    def title(self) -> str:
        """``PoCL 7.0, CPU`` or ``NVIDIA CUDA, NVIDIA H200``."""
        pocl = re.search(r"PoCL \d+\.\d+", self.version)
        runtime = pocl[0] if pocl else self.runtime.strip()
        return f"{runtime}, {'CPU' if self.is_cpu else self.name.strip()}"


def device_of(device: Any) -> OpenCLDevice:
    """The same for a device that pyopencl has here."""
    import pyopencl as cl  # noqa: PLC0415 - deliberately local

    platform = device.platform
    return OpenCLDevice(
        platform=cl.get_platforms().index(platform),
        index=platform.get_devices().index(device),
        runtime=platform.name,
        version=platform.version,
        name=device.name,
        driver=device.driver_version,
        is_cpu=bool(device.type & cl.device_type.CPU),
        has_doubles="cl_khr_fp64" in device.extensions,
    )


def _ask_opencl(*words: str) -> tuple[list[Any], str]:
    """The answers that ``_opencl_check.py`` prints, and how it ended."""
    # ``-P``: this folder has modules named like those of the standard library's
    command = [sys.executable, "-P", str(_OPENCL_CHECK), *words]
    with tempfile.TemporaryFile("w+") as output:
        try:
            ended = limited_run(command, timeout=DEVICE_LIMIT, stdout=output)
            state = "done" if ended.returncode == 0 else "crashed"
        except subprocess.TimeoutExpired:
            state = "timed out"
        output.seek(0)
        lines = output.read().splitlines()
    ours = "loopty "
    return [json.loads(x[len(ours) :]) for x in lines if x.startswith(ours)], state


def opencl_devices() -> tuple[list[OpenCLDevice], str]:
    """The devices here, asked in another process, and how that ended.

    A driver can crash or hang when it is asked.
    """
    answers, state = _ask_opencl("list")
    return [OpenCLDevice(**answer) for answer in answers], state


def _device_runner(device: OpenCLDevice, faults: Sequence[KnownFault]) -> Runner:
    """Runs entries on ``device`` in another process, all builds in one start."""
    done: dict[tuple[str, tuple[str, ...]], Outcome] = {}
    jobs = [
        (fault, (*build, *extra))
        for fault in faults
        for extra in dict.fromkeys(((), fault.workaround))
        for build in fault.builds
    ]

    def run(fault: KnownFault, flags: tuple[str, ...]) -> Outcome:
        while (fault.name, flags) not in done:
            left = [(f, build) for f, build in jobs if (f.name, build) not in done]
            text = json.dumps([[f.code, " ".join(b), len(f.terms)] for f, b in left])
            answers, state = _ask_opencl(
                "run", str(device.platform), str(device.index), text
            )
            for (tried, build), numbers in zip(left, answers, strict=False):
                done[tried.name, build] = (
                    Outcome("not built")
                    if numbers is None
                    else judged(numbers, tried)
                )
            # A crash is of the one it was at, and the next start goes on after it. The
            # others are not waited for if one hangs.
            stopped = len(answers)
            end = stopped + 1 if state == "crashed" else None
            for tried, build in left[stopped:end]:
                done[tried.name, build] = Outcome(
                    "not run" if state == "done" else state
                )
        return done[fault.name, flags]

    return run


def examine_opencl_device(
    device: OpenCLDevice, *, again: bool = False
) -> tuple[Finding, ...]:
    """What loopty knows about an OpenCL device and its driver."""
    faults = [
        fault
        for fault in KNOWN_FAULTS
        if fault.target == "opencl" and (again or device.kind in fault.kinds)
    ]
    identity = (device.runtime, device.version, device.name, device.driver)
    run = _device_runner(device, faults)
    return examine("opencl", device.title, device.kind, identity, run, again=again)


# }}}


# {{{ what the user sees


def _issue(fault: KnownFault) -> str:
    return f"https://github.com/xywei/loopty/issues/{fault.issue}"


def another_c_compiler(cc: str) -> str | None:
    """A C compiler on the path that has no fault without a workaround."""
    refused = os.path.realpath(shutil.which(cc) or cc)
    versions = [f"-{number}" for number in range(30, 9, -1)]
    names = ["clang", "gcc", "cc"]
    names += [name + version for name in ("clang", "gcc") for version in versions]
    for name in names:
        path = shutil.which(name)
        if path is None or os.path.realpath(path) == refused:
            continue
        found = examine_c_compiler(path)
        if not any(finding.is_refused for finding in found):
            return path
    return None


#: Files that a warning does not point at: loopty's own, and the ``with`` between.
_NOT_THE_USERS = (
    str(Path(__file__).parents[1]),
    # a prefix: Python 3.12 does not match a whole name
    contextlib.contextmanager.__code__.co_filename.removesuffix(".py"),
)


def _say_what_did_not_finish(name: str, found: Sequence[Finding]) -> None:
    whys = {
        "timed out": "did not finish",
        "crashed": "crashed",
        "not run": "cannot run here",
    }
    for finding in found:
        fault = finding.fault
        why = whys.get(finding.outcome.state)
        if why is None or finding.is_refused:
            continue
        text = f"loopty's check of {name} for a known fault {why}. "
        if fault.workaround:
            text += (
                f"loopty builds with {' '.join(fault.workaround)}, which avoids the "
                "fault. You need to do nothing."
            )
        else:
            text += (
                f"If it has the fault, it {fault.summary}. "
                f"{_otherwise_for(fault, name)}"
            )
        warnings.warn(
            f"{text} The fault: {_issue(fault)}",
            UncheckedCompiler,
            stacklevel=2,
            skip_file_prefixes=_NOT_THE_USERS,
        )


def flags_that_avoid(
    found: Sequence[Finding], cc: str, *, refused: str = "loopty does not build with it"
) -> tuple[str, ...]:
    """The flags to build with, or a :class:`FaultyCompilerError`.

    ``refused`` says what does not happen because of the fault.
    """
    for finding in found:
        fault = finding.fault
        if finding.is_refused:
            what = fault.summary
            if finding.outcome.state == "crashed":
                what = "makes a program that crashes of a small correct one"
            help_ = "no flag avoids it"
            if fault.workaround:
                help_ = f"{' '.join(fault.workaround)} does not help"
            raise FaultyCompilerError(
                f"{cc} {what}, and {help_}. {refused}. {_what_to_do(fault, cc)} "
                f"The fault: {_issue(fault)}"
            )
    return tuple(dict.fromkeys(flag for finding in found for flag in finding.flags))


def _what_to_do(fault: KnownFault, cc: str) -> str:
    if fault.otherwise:
        return _otherwise_for(fault, cc)
    other = another_c_compiler(cc)
    if other is None:
        return "Install clang, or another version of GCC, and set CC to its path."
    return f"Use {other}: set CC={other} and build with compile_c()."


# }}}
