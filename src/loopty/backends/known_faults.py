"""Known faults of compilers, each a small program with the numbers it must give.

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
import tempfile
import threading
import warnings
from collections.abc import Callable, Iterable, Sequence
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
    return is the sum of ``terms[i]``.
    """

    name: str
    issue: int
    #: What goes wrong, as a sentence that begins with the compiler: "computes ...".
    summary: str
    #: ``"c"``, or ``"wasm"`` for modules with relaxed operations and fast math.
    target: str
    #: :func:`~loopty.backends.toolchain.compiler_kind` of the compilers to try.
    kinds: tuple[str, ...]
    code: str
    terms: tuple[tuple[int, ...], ...]
    #: The flags to try, one build each. The fault may need vector loops, or none.
    builds: tuple[tuple[str, ...], ...]
    #: The flags that avoid the fault.
    workaround: tuple[str, ...]
    #: What the user can do when they do not.
    otherwise: str = ""
    #: Judges the compiled bytes when there is nothing here to run them with.
    reads_right: Callable[[bytes], bool] | None = None

    @property
    def expected(self) -> tuple[int, ...]:
        return tuple(map(sum, self.terms))


def _adds_the_first_parameter(wasm: bytes) -> bool:
    """Do all relaxed multiply-adds of ``wasm`` add the function's first parameter?

    They add their last operand, so ``local.get 0`` has to stand before each.
    """
    # f32x4.relaxed_madd and nmadd, f64x2.relaxed_madd and nmadd
    relaxed = rb"\xfd[\x85-\x88]\x02"
    first = re.findall(rb"\x20\x00" + relaxed, wasm)
    return len(re.findall(relaxed, wasm)) == len(first)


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
    #: What the same build did with the workaround. ``None`` where it needs none.
    avoided: Outcome | None = None

    @property
    def is_refused(self) -> bool:
        """Wrong as it is, and no better with the workaround."""
        return (
            self.outcome.state in ("wrong", "crashed")
            and self.avoided is not None
            and self.avoided.state in ("wrong", "crashed", "not built")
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
    if outcome.state == "right":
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
    command: Sequence[str], *, timeout: float
) -> subprocess.CompletedProcess[str]:
    """Run ``command`` like ``subprocess.run`` and stop it with all it started.

    A compiler driver starts the real compiler as another process, which would go
    on after the driver is stopped and hold its output open.
    """
    process = subprocess.Popen(
        list(command),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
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
    target: str, name: str, version: str, identity: Sequence[Any], run: Runner
) -> tuple[Finding, ...]:
    """Try the known faults of ``target`` on a compiler, or recall the answers.

    ``name`` is what a message calls the compiler, ``version`` its ``--version``
    line, and ``identity`` all that changes when the compiler does. ``run`` builds
    and runs one entry. A warning says when a check did not finish.
    """
    from loopty.backends.toolchain import compiler_kind

    kind = compiler_kind(version)
    faults = [f for f in KNOWN_FAULTS if f.target == target and kind in f.kinds]
    if not faults:
        return ()
    key = _key(target, identity, faults)
    with _LOCK:
        found = _FOUND.get(key)
        if found is None:
            found = _recalled(key, faults)
            if found is None:
                found = tuple(_find(fault, run) for fault in faults)
                _say_what_did_not_finish(name, found)
                if all(finding.is_settled for finding in found):
                    _remember(key, found)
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


def examine_c_compiler(cc: str) -> tuple[Finding, ...]:
    """What loopty knows about the C compiler that ``cc`` runs."""
    from loopty.backends.disk_cache import compiler_identity

    path = shutil.which(cc)
    if path is None:
        return ()
    identity = compiler_identity(path)

    def run(fault: KnownFault, flags: tuple[str, ...]) -> Outcome:
        return _run_c(path, fault, flags)

    name = f"{path} ({identity[1]})" if identity[1] else path
    return examine("c", name, identity[1], identity, run)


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
        why = whys.get(finding.outcome.state)
        if why is None or finding.is_refused:
            continue
        warnings.warn(
            f"loopty's check of {name} for a known fault {why}. loopty builds with "
            f"{' '.join(finding.fault.workaround)}, which avoids the fault. You need "
            f"to do nothing. The fault: {_issue(finding.fault)}",
            UncheckedCompiler,
            stacklevel=2,
            skip_file_prefixes=_NOT_THE_USERS,
        )


def flags_that_avoid(found: Sequence[Finding], cc: str) -> tuple[str, ...]:
    """The flags to build with, or a :class:`FaultyCompilerError`."""
    for finding in found:
        fault = finding.fault
        if finding.is_refused:
            what = fault.summary
            if finding.outcome.state == "crashed":
                what = "makes a program that crashes of a small correct one"
            raise FaultyCompilerError(
                f"{cc} {what}, and {' '.join(fault.workaround)} does not "
                f"help. loopty does not build with it. {_what_to_do(fault, cc)} "
                f"The fault: {_issue(fault)}"
            )
    return tuple(dict.fromkeys(flag for finding in found for flag in finding.flags))


def _what_to_do(fault: KnownFault, cc: str) -> str:
    if fault.otherwise:
        return fault.otherwise
    other = another_c_compiler(cc)
    if other is None:
        return "Install clang, or another version of GCC, and set CC to its path."
    return f"Use {other}: set CC={other} and build with compile_c()."


# }}}
