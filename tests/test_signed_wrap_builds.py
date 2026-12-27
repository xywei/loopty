# ruff: noqa: F821
"""Every build of C lets a signed integer wrap round, as numpy does (#811)."""

from __future__ import annotations

import sys

import numpy as np
import pytest

from loopty import Arr, Fin, Int, Schedule, kernel
from loopty.backends import wasm
from loopty.backends.toolchain import C_FLAGS
from loopty.math import where
from loopty.pipeline import BufferSpec
from loopty.pipeline.arena import Pipeline, Stage, compile_pipeline
from loopty.schedule.guards import Divisible
from test_gcc_split_loops import OTHER_BUILDS, commands  # noqa: F401 - a fixture

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="needs a C compiler")

LARGEST = np.iinfo(np.int64).max


@kernel
def grows(x: Arr[Fin[n], Int], y: Arr[Fin[n], Int]):
    for i in y.dom:
        y[i] = where(x[i] + 1 > x[i], 1, 0)


def _pipeline(target: str = "c") -> Pipeline:
    return Pipeline(
        "grows_pipeline",
        [Stage(Schedule(grows, target=target), args={"x": "x", "y": "y"}, name="only")],
        inputs={"x": BufferSpec("x", shape=("n",), dtype=np.int64)},
        outputs={"y": BufferSpec("y", shape=("n",), dtype=np.int64)},
    )


def _dispatch(native: bool):
    schedule = Schedule(grows, target="c").fast_path(Divisible("n", 2), lambda b: b)
    return schedule.compile_c(native=native)


BUILDS = {
    "compiled": lambda: Schedule(grows, target="c").compiled(),
    "with_host_isa": lambda: Schedule(grows, target="c").with_host_isa().compiled(),
    "compile_c": lambda: Schedule(grows, target="c").compile_c(),
    "compile_c native": lambda: Schedule(grows, target="c").compile_c(native=True),
    "compile_c -O0": lambda: Schedule(grows, target="c").compile_c(opt_level=0),
    "dispatch": lambda: _dispatch(False),
    "dispatch native": lambda: _dispatch(True),
    "pipeline": lambda: compile_pipeline(_pipeline(), target="c"),
    "pipeline native": lambda: compile_pipeline(_pipeline(), target="c", native=True),
}


@pytest.mark.parametrize("build", BUILDS)
def test_one_more_than_the_largest_integer_is_the_smallest(build: str) -> None:
    run = BUILDS[build]()
    for size in (1, 2, 5, 8):
        x, y = np.arange(size), np.full(size, 7)
        x[-1] = LARGEST
        run(x=x, y=y)
        np.testing.assert_array_equal(y, [1] * (size - 1) + [0])


@pytest.mark.parametrize("commands", ["good"], indirect=True)
@pytest.mark.parametrize(
    "build",
    [
        *BUILDS,
        # the flags of loopy's executor come with the kernel, as in "compiled"
        *(name for name in OTHER_BUILDS if name != "loopy's executor"),
    ],
)
def test_every_c_build_has_the_flags(commands, build: str) -> None:  # noqa: F811
    builds = {**BUILDS, **OTHER_BUILDS}
    builds[build]()
    lines = commands()
    assert lines
    for line in lines:
        words = line.split()
        assert all(words.count(flag) == 1 for flag in C_FLAGS), line


@pytest.mark.skipif(
    wasm.detect_wasm_toolchain() is None or wasm.detect_wasm_runtime() is None,
    reason="needs a compiler and a runtime for WebAssembly",
)
def test_webassembly_wraps_too() -> None:
    module = wasm.compile_wasm(Schedule(grows))
    out = module.run("grows", x=np.array([1, LARGEST]), y=np.zeros(2, np.int64))
    assert out["y"].tolist() == [1, 0]
