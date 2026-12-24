"""Several schedules in one C library: :func:`compile_c_bundle`.

Every kernel is a translation unit of its own, with the text and the flags that
``compile_c()`` gives it, so that no other kernel changes its code: a ``static``
table or helper of one is not seen by another, and neither is a fast-math flag or
an instruction set. The compiler runs on several units at a time, and one more call
links them. In the library each function has a name made from the key of its unit, so
two kernels of one name, or a kernel named like a function of the math library, do
not meet.
"""

from __future__ import annotations

import contextlib
import ctypes
import json
import os
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loopty.backends import native_c

if TYPE_CHECKING:
    from loopty.backends.native_c import NativeCKernel, _Loaded, _Unit
    from loopty.schedule import Schedule

__all__ = ["compile_c_bundle"]

#: What a compiler driver answers at the link by code that changes how the whole
#: process rounds. The units have been compiled by then and need none of it.
_NOT_AT_THE_LINK = ("-ffast-math", "-Ofast", "-funsafe-math-optimizations")


def compile_c_bundle(
    schedules: Mapping[str, Schedule] | Iterable[Schedule],
    *,
    jobs: int | None = None,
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
) -> dict[str, NativeCKernel]:
    """Compile several schedules into one library, and return a handle for each.

    ::

        fast = compile_c_bundle({"p2m": Schedule(p2m), "m2m": Schedule(m2m)})
        fast["p2m"](x=x, coeffs=coeffs)

    A handle is what ``schedule.compile_c()`` returns: the same code, flags, checks
    and messages. Schedules given without names are called by their kernels' names.

    ``jobs`` is how many compilers run at a time, by default one per processor this
    process may use. The other options are those of
    :meth:`loopty.Schedule.compile_c`, and hold for every schedule.

    The library is kept on disk, and a later process that asks for the same kernels
    loads it. Where a kernel does not compile, the error names it, and nothing is
    kept.
    """
    if jobs is not None and jobs < 1:
        raise ValueError(f"jobs is how many compilers run at a time, not {jobs}")
    options: dict[str, Any] = {
        "native": native, "openmp": openmp, "contract": contract,
        "opt_level": opt_level, "fast_math": fast_math, "math_policy": math_policy,
        "strided": strided, "extra_flags": extra_flags, "explicit_cc": explicit_cc,
    }
    named = _named(schedules)
    made: dict[str, NativeCKernel] = {}
    units: dict[str, _Unit] = {}
    for name, schedule in named.items():
        with _saying(name):
            if strided is False and schedule._resolve_c_ozaki_lowering() is not None:
                # Not one C function but a runtime of its own, with its own library.
                made[name] = schedule.compile_c(
                    checking_once=checking_once, check_contract=check_contract,
                    **options,
                )
            else:
                units[name] = native_c._unit_of(schedule, **options)
    loaded = _load(units, jobs, extra_flags)
    for name, unit in units.items():
        with _saying(name):
            made[name] = native_c._handle(
                unit, loaded[unit.key], checking_once=checking_once,
                check_contract=check_contract,
            )
    return {name: made[name] for name in named}


def _named(schedules: Any) -> dict[str, Schedule]:
    from loopty.schedule import Schedule

    if isinstance(schedules, Schedule):
        raise TypeError(
            "compile_c_bundle takes several schedules, as in "
            "compile_c_bundle([first, second]); one alone has compile_c()"
        )
    if isinstance(schedules, Mapping):
        pairs = list(schedules.items())
    else:
        pairs = [(getattr(s, "term", s), s) for s in schedules]
        pairs = [(getattr(term, "name", None), s) for term, s in pairs]
    out: dict[str, Schedule] = {}
    for name, schedule in pairs:
        if not isinstance(schedule, Schedule):
            raise TypeError(
                f"compile_c_bundle takes schedules, and was given {schedule!r}; "
                "write Schedule(kernel) for a kernel whose loops run as written"
            )
        if name in out:
            raise ValueError(
                f"two of the schedules are of a kernel named {name}. Give them "
                f"names of your own: compile_c_bundle({{'{name}_a': ..., "
                f"'{name}_b': ...}})"
            )
        out[name] = schedule
    return out


@contextlib.contextmanager
def _saying(name: str) -> Any:
    """Add to an error which of the schedules it is about."""
    try:
        yield
    except Exception as error:
        error.add_note(f"This is about {name!r}, given to compile_c_bundle.")
        raise


# {{{ the library


def _load(
    units: Mapping[str, _Unit], jobs: int | None, extra_flags: Sequence[str]
) -> dict[str, _Loaded]:
    """The compiled function of every unit, by its key."""
    loaded: dict[str, _Loaded] = {}
    missing: dict[str, _Unit] = {}
    names: dict[str, str] = {}
    for name, unit in units.items():
        here = native_c._in_this_process(unit)
        if here is not None:
            loaded[unit.key] = here
        elif unit.key not in missing:
            missing[unit.key], names[unit.key] = unit, name
    if not missing:
        return loaded
    # In this order whatever order they came in, so that the library is found again.
    wanted = [missing[key] for key in sorted(missing)]
    link = _link_flags(extra_flags)
    key = _key(wanted, link)
    found = _from_disk(key, wanted)
    if found is None:
        found = _build(key, wanted, names, link, jobs)
    return loaded | found


def _key(units: Sequence[_Unit], link: Sequence[str]) -> str:
    """Of the units' own keys, which hold their text, flags, compiler and processor."""
    from loopty.backends.disk_cache import native_lib_key

    return native_lib_key(
        cc=units[0].compiler.compiler,
        c_source="\n".join(unit.key for unit in units),
        ldflags=link,
        libraries=("m",),
        kind="native_c_bundle",
    )


def _symbols(unit: _Unit) -> tuple[str, str, str]:
    """What the kernel and the function to call are named, and the C to add."""
    kernel = f"loopty_{unit.key[:20]}_{unit.name}"
    symbol, shim, _types = native_c._called(kernel, unit.c_params)
    return kernel, symbol, shim


def _source(unit: _Unit) -> str:
    """The unit's C with the kernel's definition under its name in the library."""
    kernel, _symbol, shim = _symbols(unit)
    head = list(native_c._C_ENTRY_RE.finditer(unit.c_source))[-1]
    assert head.group(1) == unit.name
    start, end = head.span(1)
    return unit.c_source[:start] + kernel + unit.c_source[end:] + shim


def _link_flags(extra_flags: Sequence[str]) -> tuple[str, ...]:
    return tuple(str(f) for f in extra_flags if f and f not in _NOT_AT_THE_LINK)


def _held(
    units: Sequence[_Unit],
    lib: ctypes.CDLL,
    path: Path,
    flags: Mapping[str, Sequence[str]],
) -> dict[str, _Loaded]:
    for unit in units:
        getattr(lib, _symbols(unit)[1])  # all of them, before any is taken
    return {
        unit.key: native_c._hold(
            unit, lib, _symbols(unit)[1], path, tuple(flags[unit.key])
        )
        for unit in units
    }


def _from_disk(key: str, units: Sequence[_Unit]) -> dict[str, _Loaded] | None:
    from loopty.backends.disk_cache import cache_root, get_native_lib

    if cache_root() is None:
        return None
    path = get_native_lib(key, suffix=native_c._SHARED_LIB_SUFFIX)
    if path is None:
        return None
    try:
        meta = json.loads(path.with_suffix(".meta.json").read_text(encoding="utf-8"))
        return _held(units, ctypes.CDLL(str(path)), path, meta["flags_of"])
    except (OSError, ValueError, KeyError, AttributeError):
        # Not whole: built again, and put in its place.
        return None


def _build(
    key: str,
    units: Sequence[_Unit],
    names: Mapping[str, str],
    link: Sequence[str],
    jobs: int | None,
) -> dict[str, _Loaded]:
    with tempfile.TemporaryDirectory(prefix="loopty_c_bundle_") as build_dir:
        where = Path(build_dir)

        def compiled(unit: _Unit) -> tuple[str, tuple[str, ...], str]:
            """The object file of ``unit``, its flags, and what went wrong."""
            stem = _symbols(unit)[0]
            (where / f"{stem}.c").write_text(_source(unit), encoding="utf-8")

            def command(flags: tuple[str, ...]) -> list[str]:
                kept = [flag for flag in flags if flag != "-shared"]
                return [
                    unit.compiler.compiler, *kept, "-c", f"{stem}.c", "-o", f"{stem}.o",
                ]

            try:
                done, flags = native_c._run_compiler(unit, command, where)
            except subprocess.TimeoutExpired as late:
                return stem, unit.flags, str(late)
            said = "" if done.returncode == 0 else (
                f"{' '.join(done.args)}:\n{done.stderr}"
            )
            return stem, flags, said

        if jobs is None:
            jobs = len(os.sched_getaffinity(0)) if hasattr(
                os, "sched_getaffinity"
            ) else os.cpu_count() or 1
        with ThreadPoolExecutor(min(jobs, len(units))) as pool:
            results = list(pool.map(compiled, units))

        wrong = [
            f"{names[unit.key]!r}, with {said}"
            for unit, (_stem, _flags, said) in zip(units, results, strict=True)
            if said
        ]
        if wrong:
            raise RuntimeError(
                f"{len(wrong)} of the {len(units)} kernels do not compile:\n"
                + "\n".join(wrong)
            )
        flags_of = {
            unit.key: flags
            for unit, (_stem, flags, _said) in zip(units, results, strict=True)
        }
        openmp = any("-fopenmp" in flags for flags in flags_of.values())
        built = where / f"bundle{native_c._SHARED_LIB_SUFFIX}"
        command = [
            units[0].compiler.compiler, "-shared", "-fPIC",
            *(["-fopenmp"] if openmp else []),
            *(f"{stem}.o" for stem, _flags, _said in results),
            "-o", built.name, *link, "-lm",
        ]
        done = subprocess.run(
            command, cwd=where, capture_output=True, text=True, check=False,
            timeout=120,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"The {len(units)} kernels compile, and cannot be linked into one "
                f"library with {' '.join(command)}:\n{done.stderr}"
            )
        lib, path = native_c._stored(
            key,
            built,
            "bundle",
            {
                "cc": units[0].compiler.compiler,
                "flags_of": {unit: list(flags) for unit, flags in flags_of.items()},
            },
        )
        return _held(units, lib, path, flags_of)


# }}}
