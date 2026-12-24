"""What decides the sizes of a call: the arrays, then the caller, then a hint."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from loopty import Arr, Fin, dims, kernel
from loopty.backends.wasm import (
    compile_wasm_module,
    detect_wasm_runtime,
    detect_wasm_toolchain,
)
from loopty.pipeline import (
    LoopStage,
    Pipeline,
    Stage,
    compile_pipeline,
    emit_pipeline_c,
)

n, m = dims("n m")


@kernel
def twice(x: Arr[Fin[n], np.float64], t: Arr[Fin[n], np.float64]):
    for i in t.dom:
        t[i] = 2 * x[i]


@kernel
def plus_one(t: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = t[i] + 1


def two_stages(hint: int) -> Pipeline:
    return Pipeline(
        "two", [twice, plus_one], inputs=["x"], outputs=["y"], size_hints={"n": hint}
    )


@pytest.mark.parametrize("hint", [1, 3, 6, 9])
def test_a_hint_does_not_shorten_a_call(hint: int) -> None:
    x = np.arange(6.0)
    for run in (compile_pipeline(two_stages(hint)), two_stages(hint).compile_c()):
        y = np.full(6, -7.0)
        run(x=x, y=y)
        np.testing.assert_array_equal(y, 2 * x + 1)


def test_the_pipeline_is_built_once_more_and_only_once() -> None:
    run = compile_pipeline(two_stages(3))
    assert run.for_sizes({"n": 3}) is run
    larger = run.for_sizes({"n": 6})
    assert larger is not run
    assert run.for_sizes({"n": 60}) is larger


def test_the_c_source_stops_where_a_buffer_has_outgrown_its_place() -> None:
    source = emit_pipeline_c(two_stages(3))
    assert "__builtin_trap(); /* t has 24 bytes */" in source


def test_arrays_that_disagree_are_named() -> None:
    run = compile_pipeline(two_stages(3))
    with pytest.raises(ValueError, match=(
        "two: y has length 4 along axis 0, declared as n, but x gives n = 6"
    )):
        run(x=np.zeros(6), y=np.zeros(4))
    with pytest.raises(ValueError, match="but the call says n = 3"):
        run(x=np.zeros(6), y=np.zeros(6), n=3)


@kernel
def every_fourth(x: Arr[Fin[n], np.float64], t: Arr[Fin[(n + 3) // 4], np.float64]):
    for i in t.dom:
        t[i] = x[4 * i]


@kernel
def spread(t: Arr[Fin[(m + 3) // 4], np.float64], y: Arr[Fin[m], np.float64]):
    for i in y.dom:
        y[i] = t[i // 4]


@pytest.mark.parametrize("target", ["c", "wasm"])
def test_a_compiled_kernel_checks_the_lengths_too(target: str) -> None:
    def run(knl: Any, **arguments: Any) -> None:
        if target == "c":
            knl.compile_c()(**arguments)
        elif detect_wasm_toolchain() and detect_wasm_runtime():
            compile_wasm_module([knl]).run(knl.__name__, **arguments)
        else:
            pytest.skip("no WebAssembly toolchain or runtime")

    six = np.zeros(6)
    with pytest.raises(ValueError, match="mismatch.*4"):
        run(twice, x=six, t=np.zeros(4))
    if target == "c":
        return  # in 0.16, compile_c compares neither n=3 nor (n + 3) // 4 with an array
    with pytest.raises(ValueError, match="shape mismatch.*n = 3"):
        run(twice, x=six, t=np.zeros(6), n=3)
    with pytest.raises(ValueError, match="which is 2 where n = 8"):
        run(every_fourth, x=np.zeros(8), t=np.zeros(3))


@pytest.mark.parametrize("route", ["c", "native c", "opencl", "wasm"])
def test_two_names_for_one_size_need_two_equal_arrays(route: str) -> None:
    """``x`` has ``n`` cells and ``y`` ``m``, and ``t`` says that they are one size."""
    pipe = Pipeline(
        "names", [every_fourth, spread], inputs=["x"], outputs=["y"],
        size_hints={"n": 8},
    )
    if route == "c":
        run = compile_pipeline(pipe, target="c")
    elif route == "native c":
        run = pipe.compile_c()
    elif route == "opencl":
        cl = pytest.importorskip("pyopencl")
        try:
            queue = cl.CommandQueue(cl.create_some_context(interactive=False))
        except cl.Error as error:
            pytest.skip(f"no OpenCL device: {error}")
        run = pipe.compile_opencl(queue)
    elif detect_wasm_toolchain() and detect_wasm_runtime():
        run = pipe.compile_wasm(weight_table_arg=False).run
    else:
        pytest.skip("no WebAssembly toolchain or runtime")
    y = np.zeros(6)
    run(x=np.arange(6.0), y=y)
    np.testing.assert_array_equal(y, [0, 0, 0, 0, 4, 4])
    for wrong in (5, 7, 8):  # t has two cells for each of them
        with pytest.raises(ValueError, match="have to agree"):
            run(x=np.arange(6.0), y=np.zeros(wrong))


def test_a_cuda_driver_has_one_parameter_for_the_two_names() -> None:
    """The text takes pointers and ``n``. It has no ``m`` that could differ from it."""
    source = Pipeline(
        "names", [every_fourth, spread], inputs=["x"], outputs=["y"]
    ).emit_cuda_driver().cuda_source
    entry = source[source.index("void names("):]
    assert "int32_t const n" in entry and ")(n), t, y)" in entry
    assert "m" not in re.findall(r"\w+", entry)


def test_a_module_says_which_hint_it_needs() -> None:
    if not (detect_wasm_toolchain() and detect_wasm_runtime()):
        pytest.skip("no WebAssembly toolchain or runtime")
    module = two_stages(3).compile_wasm(weight_table_arg=False)
    y = np.zeros(2)
    module.run(x=np.arange(2.0), y=y)
    np.testing.assert_array_equal(y, [1, 3])
    with pytest.raises(ValueError, match=r"Compile the pipeline with size_hints="):
        module.run(x=np.zeros(6), y=np.zeros(6))


def test_what_a_loop_reads_is_kept_where_its_count_is_hinted_as_zero() -> None:
    loop = LoopStage("k", "K", [Stage(plus_one, args={"t": "t", "y": "y"})])
    pipe = Pipeline(
        "loop", [Stage(twice, args={"x": "x", "t": "t"}), loop],
        inputs=["x"], outputs=["y"], size_hints={"n": 4, "K": 0},
    )
    pruned, _report = pipe.prune_dead_slices({"y": {0: (0, 1)}})
    assert len(pruned.stages) == 2
