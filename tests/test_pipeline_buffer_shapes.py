"""The shape of a buffer is one shape, for the stage that writes it and the next."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
import pytest

from loopty import Arr, Fin, dims, kernel
from loopty.pipeline import BufferSpec, Pipeline, Stage, compile_pipeline
from loopty.pipeline.expr import eval_dim_expr, parse_dim

n, m = dims("n m")


@kernel
def down(x: Arr[Fin[n], np.float64], t: Arr[Fin[(n + 3) // 4], np.float64]):
    for i in t.dom:
        t[i] = x[4 * i]


@kernel
def up(t: Arr[Fin[n], np.float64], y: Arr[Fin[n], np.float64]):
    for i in y.dom:
        y[i] = t[i] + 1


@kernel
def up_any(t: Arr[Fin[m], np.float64], y: Arr[Fin[m], np.float64]):
    for i in y.dom:
        y[i] = t[i] + 1


@kernel
def up_scratch(t: Arr[Fin[m], np.float64], y: Arr[Fin[m], np.float64]):
    s = Arr.zeros(m, np.float64)
    for i in y.dom:
        s[i] = t[i] + 1
    for i in y.dom:
        y[i] = s[i]


def chain(*stages: Any, **options: Any) -> Pipeline:
    return Pipeline("chain", stages, inputs=["x"], outputs=["y"], **options)


def test_two_shapes_are_refused_with_the_smallest_size_where_they_differ() -> None:
    with pytest.raises(
        ValueError,
        match=re.escape(
            "chain: the buffer 't' has shape ((n + 3) // 4,) (from stage 'down' param "
            "'t'), and stage 'up' declares 't' with shape (n,). The lengths of axis 0 "
            "are 1 and 2 at n = 2. They agree only for n = 0 and 1."
        ),
    ):
        chain(down, up, size_hints={"n": 1})


def every_way(pipe: Pipeline) -> dict[str, Any]:
    from loopty.backends.wasm import detect_wasm_runtime, detect_wasm_toolchain

    out = {"pipeline": compile_pipeline(pipe), "c": pipe.compile_c()}
    if detect_wasm_toolchain() and detect_wasm_runtime():
        out["wasm"] = pipe.compile_wasm(weight_table_arg=False).run
    try:
        import pyopencl as cl

        queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    except Exception:  # noqa: BLE001 - no device here
        return out
    return {**out, "opencl": pipe.compile_opencl(queue)}


@pytest.mark.parametrize("second", [up_any, up_scratch])
def test_a_name_of_its_own_takes_the_length_of_the_buffer(second: Any) -> None:
    for how, run in every_way(chain(down, second, size_hints={"n": 9})).items():
        y = np.zeros(3)
        run(x=np.arange(9.0), y=y)
        np.testing.assert_array_equal(y, [1, 5, 9], err_msg=how)


def test_the_last_cell_is_computed_where_only_that_one_is_wanted() -> None:
    pruned, _report = chain(down, up_any, size_hints={"n": 9}).prune_dead_slices(
        {"y": {0: (0, 1)}}
    )
    y = np.zeros(3)
    compile_pipeline(pruned)(x=np.arange(9.0), y=y)
    assert y[0] == 1


def test_a_size_with_another_name_inside_a_length_is_the_same_size() -> None:
    @kernel
    def spread(t: Arr[Fin[(m + 3) // 4], np.float64], y: Arr[Fin[m], np.float64]):
        for i in y.dom:
            y[i] = t[i // 4]

    run = compile_pipeline(chain(down, spread))
    y = np.zeros(6)
    run(x=np.arange(6.0), y=y)
    np.testing.assert_array_equal(y, [0, 0, 0, 0, 4, 4])
    # t has room for y[7] of 8, but nothing says that 6 and 8 belong together.
    with pytest.raises(ValueError):
        run(x=np.arange(6.0), y=np.zeros(8))


def test_two_arrays_of_a_call_with_their_own_names_need_one_length() -> None:
    with pytest.raises(ValueError, match="0 and 1 at k = 0 and n = 1"):
        Pipeline(
            "one",
            [Stage(up_any, args={"t": "x", "y": "y"})],
            inputs={"x": (("n",), np.float64)},
            outputs={"y": (("k",), np.float64)},
        )


def test_a_buffer_has_the_bytes_of_its_shape_at_least() -> None:
    pipe = chain(down, up_any, buffers={"t": BufferSpec("t", nbytes=8)})
    assert pipe.plan_arena(sizes={"n": 9}).allocations["t"].nbytes == 24
    y = np.zeros(3)
    compile_pipeline(pipe)(x=np.arange(9.0), y=y)
    np.testing.assert_array_equal(y, [1, 5, 9])


def test_a_length_that_is_text_is_read_as_python_reads_it() -> None:
    assert eval_dim_expr("2*n//3", {"n": 4}) == 2
    assert eval_dim_expr("max(n - 5, 1)", {"n": 4}) == 1
    with pytest.raises(ValueError, match="cannot read 'n if n' as a length"):
        parse_dim("n if n")
