# ruff: noqa: F821
"""Sizes, strides and the addresses made of them are 64 bits wide in C (#810).

The large arrays are never touched beyond a few pages, so they cost address space
and next to no memory.
"""

from __future__ import annotations

import functools
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from loopty import Arr, Fin, Pipeline, Schedule, Stage, compile_pipeline, kernel
from loopty.backends import wasm
from loopty.backends.compiled import Compiled
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.pipeline import BufferSpec
from loopty.schedule.guards import Divisible
from loopty.verify.read_back import read_back
from test_window import WINDOWS

needs_room = pytest.mark.skipif(
    sys.platform == "win32" or sys.maxsize < 2**32,
    reason="reserves 2.3 GiB of addresses",
)

#: ``8 * M * N`` is past ``2**31`` and each size is far below it.
M, N = 16384, 16400


@kernel
def corners(x: Arr[Fin[k], Fin[m], Fin[n], np.int8], y: Arr[Fin[k], np.int8]):
    """The first cell of each layer."""
    for i in x.dom:
        for a in x.dom[i]:
            for b in x.dom[i, a]:
                if a == 0 and b == 0:
                    y[i] = x[i, a, b]


@kernel
def rows_at(
    x: Arr[Fin[m], Fin[n], np.int8], at: Arr[Fin[k], Fin[m]], y: Arr[Fin[k], np.int8]
):
    """A row number read from 32-bit data, times the length of a row."""
    for i in y.dom:
        for b in x.dom[at[i]]:
            if b == 0:
                y[i] = x[at[i], b]


@kernel
def heads(
    cnt: Arr[Fin[k], np.int64], val: Arr[Fin[k], Fin[cnt], np.int8],
    y: Arr[Fin[k], np.int8],
):
    """The first cell of each row."""
    for r in val.dom:
        for j in val.dom[r]:
            if j == 0:
                y[r] = val[r, j]


def _pipeline() -> Pipeline:
    return Pipeline(
        "corners_pipeline",
        [Stage(Schedule(corners), args={"x": "x", "y": "y"}, name="only")],
        inputs={"x": BufferSpec("x", shape=("k", "m", "n"), dtype=np.int8)},
        outputs={"y": BufferSpec("y", shape=("k",), dtype=np.int8)},
    )


BUILDS = {
    "compiled": lambda source: Schedule(source).compiled(),
    "with_host_isa": lambda source: Schedule(source).with_host_isa().compiled(),
    "compile_c": lambda source: Schedule(source).compile_c(),
    "run": lambda source: functools.partial(LoopyExecutor().run, Schedule(source)),
    "dispatch": lambda source: (
        Schedule(source).fast_path(Divisible("n", 2), lambda b: b).compile_c()
    ),
    "pipeline": lambda source: compile_pipeline(_pipeline(), target="c"),
}


@needs_room
@pytest.mark.parametrize("build", BUILDS)
def test_a_product_of_sizes_past_32_bits_is_an_address(build: str) -> None:
    run = BUILDS[build](corners)
    x, y = np.zeros((9, M, N), np.int8), np.zeros(9, np.int8)
    x[:, 0, 0] = range(1, 10)
    out = run(x=x, y=y)
    np.testing.assert_array_equal(out["y"] if build == "run" else y, range(1, 10))


@needs_room
@pytest.mark.parametrize("build", ["compiled", "with_host_isa", "compile_c", "run"])
def test_an_index_from_32_bit_data_is_widened_before_the_product(build: str) -> None:
    run = BUILDS[build](rows_at)
    x, y = np.zeros((9 * M, N), np.int8), np.zeros(9, np.int8)
    at = np.arange(9, dtype=np.int32) * M
    x[at, 0] = range(1, 10)
    out = run(x=x, at=at, y=y)
    np.testing.assert_array_equal(out["y"] if build == "run" else y, range(1, 10))


@needs_room
@pytest.mark.parametrize("build", ["compiled", "compile_c", "run"])
def test_a_row_past_32_bits_is_refused_by_name(build: str) -> None:
    counts = np.array([2**31, 3])
    values = np.zeros(counts.sum(), np.int8)
    run = BUILDS[build](heads)
    with pytest.raises(ValueError, match="in the offsets of val does not fit in int32"):
        run(cnt=counts, val=Arr.ragged(counts, values), y=np.zeros(2, np.int8))


def test_the_types_in_the_c() -> None:
    @kernel
    def scaled(
        x: Arr[Fin[m], Fin[2], np.int64], at: Arr[Fin[n], Fin[m]],
        y: Arr[Fin[n], np.int64], shift: np.int32,
    ):
        for i in y.dom:
            y[i] = x[at[i], 1] + shift

    code = emit_code(Schedule(scaled))
    assert "int64_t const n" in code, code
    # the kernel's own number keeps its declared type
    assert "int32_t const shift" in code, code
    # the stride is a literal, and what it multiplies comes from 32-bit data
    assert "x[2 * (int64_t) (at[i]) + 1]" in code, code
    strided = Schedule(corners).compile_c(strided=True)
    assert "int64_t const x_stride0" in strided.c_source, strided.c_source


def test_webassembly_keeps_its_32_bit_sizes() -> None:
    code = emit_code(Schedule(corners, target="wasm"))
    assert "int32_t const n" in code and "int64_t const n" not in code, code


def test_webassembly_refuses_more_cells_than_it_counts() -> None:
    if wasm.detect_wasm_toolchain() is None:
        pytest.skip("needs a compiler for WebAssembly")
    module = wasm.compile_wasm(Schedule(corners))
    x = np.broadcast_to(np.int8(1), (9, M, N))  # one cell in memory
    with pytest.raises(ValueError, match=f"x spans {x.size} cells, and WebAssembly"):
        module.run("corners", x=x, y=np.zeros(9, np.int8))


def test_opencl_refuses_more_cells_than_it_counts() -> None:
    check = Compiled._require_device_offset
    dtype = np.dtype(np.float32)
    small = SimpleNamespace(size=6, shape=(2, 3), strides=(12, 4), offset=0)
    check("x", small, dtype)
    # few cells, far apart
    wide = SimpleNamespace(size=2, shape=(2,), strides=(2**33,), offset=0)
    with pytest.raises(ValueError, match="x spans 2147483649 cells, and an OpenCL"):
        check("x", wide, dtype)
    backwards = SimpleNamespace(size=2, shape=(2,), strides=(-(2**33),), offset=0)
    with pytest.raises(ValueError, match="x spans 2147483649 cells"):
        check("x", backwards, dtype)


def test_a_loop_of_one_step_keeps_a_wide_counter() -> None:
    @kernel
    def last(x: Arr[Fin[n], np.int64], y: Arr[Fin[n], np.int64]):
        for i in y.dom:
            if i == y.dom.size - 1:
                y[i] = x[i]

    code = emit_code(Schedule(last))
    assert "int64_t const i = -1 + n;" in code, code
    assert read_back(last).accepted


def test_a_quotient_of_a_counter_is_taken_in_64_bits() -> None:
    """loopy's rounding quotient took the counter of a reversed loop as an int."""
    code = emit_code(WINDOWS.reversed_window)
    assert "loopy_floor_div_pos_b_int64(-1 * k, 3)" in code, code
    assert "_int32(" not in code, code
