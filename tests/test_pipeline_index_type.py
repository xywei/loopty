"""A pipeline stores indices as its kernels read them, in 32 bits (#815)."""

from __future__ import annotations

import functools
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from lanky.prelude import Bool, Nat, Real

from loopty import Arr, Fin, kernel
from loopty.ir.contract import INDEX_STORAGE, stored_array
from loopty.pipeline.arena import (
    BufferSpec,
    LoopStage,
    Pipeline,
    Stage,
    pipeline_from_program,
)

# {{{ kernels


@kernel
def gather(p: Arr[Fin[n], Real], at: Arr[Fin[n], Fin[n]], q: Arr[Fin[n], Real]):
    for i in p.dom:
        q[i] = p[at[i]]


@kernel
def mirror(order: Arr[Fin[n], Fin[n]]):
    for i in order.dom:
        for j in order.dom:
            if i + j == 2:
                order[i] = j


@kernel
def pick(p: Arr[Fin[n], Real], at: Fin[n], q: Arr[Fin[n], Real]):
    for i in q.dom:
        q[i] = p[at]


@kernel
def double(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real]):
    for i in p.dom:
        q[i] = 2 * p[i]


@kernel
def flip(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real]):
    for i in p.dom:
        for j in q.dom:
            if i + j == 2:
                q[j] = p[i]


@kernel
def put(p: Arr[Fin[n], Real], q: Arr[Fin[n], Real], at: Nat):
    for i in p.dom:
        if i == at:
            q[i] = p[i]


@kernel
def numbers(at: Arr[Fin[n], Nat], q: Arr[Fin[n], Real]):
    for i in q.dom:
        q[i] = at[i]


@kernel
def where(p: Arr[Fin[n], Real], on: Arr[Fin[n], Bool], q: Arr[Fin[n], Real]):
    for i in p.dom:
        if on[i]:
            q[i] = p[i]


# }}}


X = np.array([1.0, 2.0, 3.0])
AT = [2, 0, 1]
GATHERED = [3.0, 1.0, 2.0]
VECTOR = ((3,), np.float64)


def gathering(spec: Any = None) -> Pipeline:
    inputs = {"x": VECTOR, "at": BufferSpec(shape=(3,), dtype=spec)}
    return Pipeline(
        "f", [Stage(gather, {"p": "x", "at": "at", "q": "y"})],
        inputs=inputs, outputs={"y": VECTOR},
    )


def compiler_script(tmp_path: Path, flag: str) -> str:
    real = next(filter(None, map(shutil.which, ("gcc", "cc", "clang"))), None)
    if real is None:
        pytest.skip("no C compiler")
    script = tmp_path / "cc"
    script.write_text(f'#!/bin/sh\nexec "{real}" {flag} "$@"\n')
    script.chmod(0o755)
    return str(script)


@functools.cache
def _compiled_gathering():
    return gathering().compile_c()


def test_an_index_array() -> None:
    for spec in (None, np.int32, np.int64, np.uint32, np.int8):
        pipe = gathering(spec)
        assert pipe.buffer_specs["at"].dtype == INDEX_STORAGE
    call = _compiled_gathering()
    assert "int32_t const *__restrict__ at" in call.c_source
    for given in (np.int32, np.int64, np.uint8, np.uint64):
        at = np.array(AT, dtype=given)
        np.testing.assert_array_equal(
            call.run(x=X, at=at, y=np.zeros(3))["y"], GATHERED
        )


@pytest.mark.parametrize(
    "flag",
    [
        "-Werror=incompatible-pointer-types",
        # What a compiler before gcc 14 does: it warns, and builds.
        "-Wno-error=incompatible-pointer-types",
    ],
)
def test_the_numbers_do_not_depend_on_the_compiler(
    flag: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("CC", compiler_script(tmp_path, flag))
    out = gathering(np.int64).compile_c().run(
        x=X, at=np.array(AT, dtype=np.int64), y=np.zeros(3)
    )
    np.testing.assert_array_equal(out["y"], GATHERED)


def test_an_index_that_32_bits_do_not_hold() -> None:
    call = _compiled_gathering()
    cases = (
        (np.array([2, 0, 2**32]), ValueError, "holds 4294967296.*int32"),
        (np.array([2, -(2**31) - 1, 1]), ValueError, "holds -2147483649.*int32"),
        (np.array([2**63, 0, 1], dtype=np.uint64), ValueError, "int32"),
        (np.array([2.0, 0.5, 1.0]), TypeError, "not whole numbers.*int32"),
        (np.array([2.0, np.nan, 1.0]), TypeError, "not whole numbers.*int32"),
    )
    for at, error, match in cases:
        with pytest.raises(error, match=match):
            call.run(x=X, at=at, y=np.zeros(3))


def test_stored_array_copies_only_if_it_has_to() -> None:
    at = np.array(AT, dtype=np.int32)
    assert stored_array("at", at, np.int32) is at
    assert stored_array("at", np.array([2.0, 0.0]), np.int32).tolist() == [2, 0]
    assert stored_array("at", [], np.int32).dtype == np.int32


def test_an_index_array_that_a_stage_makes() -> None:
    pipe = Pipeline(
        "f",
        [
            Stage(mirror, {"order": "order"}),
            Stage(gather, {"p": "x", "at": "order", "q": "y"}),
        ],
        inputs={"x": VECTOR}, outputs={"y": VECTOR},
    )
    assert pipe.plan_arena().allocations["order"].nbytes == 12
    out = pipe.compile_c().run(x=X, y=np.zeros(3))
    np.testing.assert_array_equal(out["y"], [3, 2, 1])


def test_an_index_output() -> None:
    call = Pipeline("f", [Stage(mirror)], outputs={"order": ((3,), None)}).compile_c()
    assert call.run()["order"].tolist() == [2, 1, 0]
    with pytest.raises(ValueError, match="'order' of f must be .* int32"):
        call.run(order=np.zeros(3, dtype=np.int64))


def test_a_program_with_an_index_array() -> None:
    @kernel
    def twice(x, at, y):
        t = Arr.zeros_like(x)
        gather(x, at, t)
        gather(t, at, y)

    out = pipeline_from_program(twice).compile_c().run(
        x=X, at=np.array(AT), y=np.zeros(3)
    )
    np.testing.assert_array_equal(out["y"], [2, 3, 1])


def test_an_index_that_is_a_number() -> None:
    pipe = Pipeline(
        "f", [Stage(pick, {"p": "x", "q": "y"})],
        inputs={"x": VECTOR}, outputs={"y": VECTOR},
    )
    call = pipe.compile_c()
    np.testing.assert_array_equal(call.run(x=X, at=1, y=np.zeros(3))["y"], [2, 2, 2])
    with pytest.raises(ValueError, match="at holds 4294967297.*int32"):
        call.run(x=X, at=2**32 + 1, y=np.zeros(3))


def test_one_buffer_as_an_index_and_as_a_number() -> None:
    """``Nat`` is stored in 64 bits, so the two stages cannot read one buffer."""
    for stages in ([gather, numbers], [numbers, gather]):
        with pytest.raises(ValueError, match="dtype mismatch for buffer 'at'"):
            Pipeline(
                "f",
                [Stage(k, {"p": "x", "at": "at", "q": "y"}) for k in stages],
                inputs={"x": VECTOR, "at": ((3,), np.int64)}, outputs={"y": VECTOR},
            )


@pytest.mark.parametrize("spec", [None, np.bool_, np.int8])
def test_an_array_of_truth_values(spec: Any) -> None:
    pipe = Pipeline(
        "f", [Stage(where, {"p": "x", "q": "y"})],
        inputs={"x": VECTOR, "on": BufferSpec(shape=(3,), dtype=spec)},
        outputs={"y": VECTOR},
    )
    out = pipe.compile_c().run(x=X, on=np.array([True, False, True]), y=np.zeros(3))
    np.testing.assert_array_equal(out["y"], [1, 0, 3])


@pytest.mark.parametrize("given", [np.int32, np.int64])
def test_opencl(given: Any) -> None:
    cl = pytest.importorskip("pyopencl")
    try:
        queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    except cl.Error:
        pytest.skip("no OpenCL device")
    if not queue.device.double_fp_config:
        pytest.skip("no FP64 device")
    call = gathering(given).compile_opencl(queue)
    out = call.run(x=X, at=np.array(AT, dtype=given), y=np.zeros(3))
    np.testing.assert_array_equal(out["y"], GATHERED)
    with pytest.raises(ValueError, match="at holds 4294967296"):
        call.run(x=X, at=np.array([2, 0, 2**32]), y=np.zeros(3))


@pytest.mark.parametrize("driver", ["compile_wasm", "compile_pipeline"])
def test_wasm(driver: str) -> None:
    from loopty.backends.wasm import detect_wasm_runtime, detect_wasm_toolchain

    if detect_wasm_toolchain() is None or detect_wasm_runtime() is None:
        pytest.skip("Requires wasm32 toolchain and runtime")
    from loopty.pipeline.arena import compile_pipeline

    pipe = gathering(np.int64)
    if driver == "compile_wasm":
        call = pipe.compile_wasm()
    else:
        call = compile_pipeline(pipe, target="wasm")
    out = call.run(x=X, at=np.array(AT, dtype=np.int64), y=np.zeros(3))
    np.testing.assert_array_equal(out["y"], GATHERED)
    with pytest.raises(ValueError, match="at holds 4294967296"):
        call.run(x=X, at=np.array([2, 0, 2**32]), y=np.zeros(3))


def test_the_cuda_driver_has_the_type_of_its_kernels() -> None:
    source = gathering(np.int64).emit_cuda_driver().cuda_source
    assert "int32_t const *__restrict__ at" in source
    assert "int64_t const *__restrict__ at" not in source


def test_a_slice_with_a_loop_variable_as_a_number() -> None:
    """The last round is taken out of the loop, and ``at`` is ``K - 1`` there."""
    stages = [
        Stage(double, {"p": "x", "q": "c"}),
        LoopStage("k", "K", [
            Stage(double, {"p": "c", "q": "b"}),
            Stage(flip, {"p": "b", "q": "c"}),
            Stage(put, {"p": "x", "q": "c", "at": "k"}),
        ]),
        Stage(double, {"p": "c", "q": "y"}),
    ]
    pipe = Pipeline(
        "f", stages, inputs={"x": VECTOR}, outputs={"y": VECTOR}, size_hints={"K": 3}
    )
    pruned, _report = pipe.prune_dead_slices({"y": {0: (0, 1)}})
    assert [type(node).__name__ for node in pruned.stages].count("LoopStage") == 2
    assert pruned.inputs == pipe.inputs
    whole_c, some_c = pipe.compile_c(), pruned.compile_c()
    for rounds in (0, 1, 3):
        whole = whole_c.run(x=X, y=np.zeros(3), K=rounds)["y"]
        some = some_c.run(x=X, y=np.zeros(3), K=rounds)["y"]
        assert some[0] == whole[0]
