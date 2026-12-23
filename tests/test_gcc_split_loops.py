# ruff: noqa: F821
"""GCC 14 and later miscompile a loop with two special first iterations (#777)."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

from loopty import Arr, Fin, Pipeline, Real, Schedule, Stage, compile_pipeline, kernel
from loopty.backends import c_isa_simd, lower
from loopty.backends.native_c import clear_native_c_cache
from loopty.backends.toolchain import workaround_flags
from loopty.pipeline import BufferSpec
from loopty.schedule.guards import Divisible

FLAG = "-fno-split-loops"

pytestmark = pytest.mark.skipif(
    sys.platform == "win32" or not (shutil.which("gcc") or shutil.which("cc")),
    reason="needs a C compiler",
)


@kernel
def two_starts(x: Arr[Fin[n], Real], z: Arr[Fin[m], Real]):
    u: Arr[Fin[m], Real]
    for i in Fin[n]:
        for j in Fin[m]:
            if j == 0:
                u[j] = 1.0
            elif j == 1:
                u[j] = x[i]
            else:
                u[j] = u[j - 1]
            z[j] = u[j]


def _pipeline(schedule: Schedule) -> Pipeline:
    return Pipeline(
        "two_starts_pipeline",
        [Stage(schedule, args={"x": "x", "z": "z"}, name="only")],
        inputs={"x": BufferSpec("x", shape=("n",), dtype=np.float64)},
        outputs={"z": BufferSpec("z", shape=("m",), dtype=np.float64)},
    )


BUILDS = {
    "compiled": lambda s: s.compiled(),
    "with_host_isa": lambda s: s.with_host_isa().compiled(),
    "compile_c": lambda s: s.compile_c(),
    "compile_c native": lambda s: s.compile_c(native=True),
    "dispatch": lambda s: s.fast_path(Divisible("n", 2), lambda b: b).compile_c(
        native=True
    ),
    "pipeline": lambda s: compile_pipeline(
        _pipeline(s), target="c", native=True, opt_level=3
    ),
}


@pytest.mark.parametrize("build", BUILDS)
def test_a_recurrence_with_two_starting_values(build: str) -> None:
    run = BUILDS[build](Schedule(two_starts, target="c"))
    for size in (1, 2, 3, 9):
        x = np.arange(size, 0, -1.0)
        z = np.full(size, np.nan)
        # a dispatch takes its scratch array from the caller
        run(x=x, z=z, **({"u": np.empty(size)} if build == "dispatch" else {}))
        np.testing.assert_array_equal(z, [1.0] * size, err_msg=f"m = n = {size}")


@pytest.mark.parametrize(
    ("version", "flags"),
    [
        ("gcc (GCC) 13.2.1 20230801", ()),
        ("gcc (Ubuntu 13.3.0-6ubuntu2~24.04) 13.3.0", ()),
        ("cc (Debian 14.2.0-19) 14.2.0", (FLAG,)),
        ("gcc (GCC) 14.2.1 20240912 (Red Hat 14.2.1-3)", (FLAG,)),
        ("x86_64-conda-linux-gnu-cc (conda-forge gcc 15.1.0-2) 15.1.0", (FLAG,)),
        ("gcc-16 (GCC) 16.2.0", (FLAG,)),
        ("Ubuntu clang version 19.1.1 (1ubuntu1)", ()),
        ("Apple clang version 16.0.0 (clang-1600.0.26.4)", ()),
        ("icc (ICC) 2021.10.0 20230609", ()),
        ("", ()),
    ],
)
def test_the_version_line_decides(version: str, flags: tuple[str, ...]) -> None:
    assert workaround_flags(version) == flags


@pytest.fixture
def commands(request, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """The compile commands of a ``cc`` and ``gcc`` that say they are ``version``."""
    real = shutil.which("gcc") or shutil.which("cc")
    log = tmp_path / "log"
    script = f"""#!/bin/sh
if [ "$1" = --version ]; then echo "cc (Packager 1.2) {request.param}"; exit; fi
echo "$*" >> '{log}'
for arg; do shift; [ "$arg" = {FLAG} ] || set -- "$@" "$arg"; done
exec '{real}' "$@"
"""
    programs = tmp_path / "bin"
    programs.mkdir()
    for name in ("cc", "gcc"):
        (programs / name).write_text(script)
        (programs / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{programs}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("LOOPTY_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    for name in ("CC", "LOOPTY_CC"):
        monkeypatch.delenv(name, raising=False)
    clear_native_c_cache()

    def read() -> list[str]:
        lines = log.read_text().splitlines() if log.exists() else []
        log.unlink(missing_ok=True)
        # not the questions about which flags the compiler takes
        return [line for line in lines if "probe.c" not in line]

    yield read
    clear_native_c_cache()


def _process_compiler() -> None:
    # the one that compiled() and with_host_isa() build with
    lower._ProcessCompiler().build("one", "int one(void) { return 1; }\n")


def _shared_c() -> None:
    c_isa_simd._compile_shared_c("int one(void) { return 1; }\n", "one", ("-shared",))


def _opencl_on_the_host() -> None:
    from loopty.migrate.verify import _try_prepare_opencl_c_cpu_runner

    source = """__kernel void twice(__global double *x, int n) {
        int i = get_global_id(0); x[i] = 2.0 * x[i]; }"""
    assert _try_prepare_opencl_c_cpu_runner(source, kernel_name="twice")


def _calibration() -> None:
    from loopty.perf.profiler import _calibrate_c_compiled

    assert _calibrate_c_compiled()


OTHER_BUILDS = {
    "loopy's executor": _process_compiler,
    "isa kernels": _shared_c,
    "opencl on the host": _opencl_on_the_host,
    "calibration": _calibration,
}


@pytest.mark.parametrize(
    "build", ["compile_c", "compile_c native", "dispatch", "pipeline", *OTHER_BUILDS]
)
@pytest.mark.parametrize("commands", ["13.3.0", "14.2.0"], indirect=True)
def test_every_c_build_reads_the_version(commands, request, build: str) -> None:
    if build in BUILDS:
        BUILDS[build](Schedule(two_starts, target="c"))
    else:
        OTHER_BUILDS[build]()
    lines = commands()
    assert lines
    new = request.node.callspec.params["commands"] == "14.2.0"
    assert [FLAG in line.split() for line in lines] == [new] * len(lines), lines
