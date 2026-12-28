"""Compiled code reads an argument in its own type, whoever calls it (#818)."""

from __future__ import annotations

import ctypes
import shutil
from functools import partial
from typing import Any

import numpy as np
import pytest
from lanky.prelude import Nat, Real

from loopty import (
    Arr,
    Fin,
    Ragged,
    Rows,
    Schedule,
    dims,
    kernel,
    reduce_sum,
    require,
)
from loopty.backends.cuda.launcher import CompiledCudaKernel
from loopty.backends.cuda.mma_ptx import EmittedCudaKernel
from loopty.ir.contract import argument_array
from loopty.pipeline.arena import Pipeline, Stage
from loopty.schedule.guards import Divisible

pytest.importorskip("loopy")

m, n = dims("m n")

# {{{ kernels


@kernel
def pick(x: Arr[Fin[m], Real], at: Arr[Fin[n], Fin[m]], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[at[i]]


@kernel
def add(x: Arr[Fin[n], Real], by: Nat, y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[i] + by


@kernel
def some(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    require(n >= 2)
    for i in y.dom:
        y[i] = x[i]


# }}}

# {{{ every way of calling them on host arrays


def dispatch(k: Any) -> Any:
    return Schedule(k).fast_path(Divisible("n", 2), lambda s: s).compile_c()


def specialized(k: Any) -> Any:
    return Schedule(k).specialize_when(Divisible("n", 3), lambda s: s).compile_c()


def plain(k: Any) -> Any:
    return Schedule(k).compile_c()


def pipeline(k: Any) -> Pipeline:
    params = {name: name for name, _ in k.term.params}
    numbers = {"by"} & params.keys()
    return Pipeline(
        "f", [Stage(k, params)],
        inputs={
            name: ((), np.int64) if name in numbers else ((4,), None)
            for name in params if name != "y"
        },
        outputs={"y": ((4,), None)},
    )


def opencl(k: Any) -> Any:
    cl = pytest.importorskip("pyopencl")
    if not cl.get_platforms():
        pytest.skip("no OpenCL platform")
    return pipeline(k).compile_opencl(
        cl.CommandQueue(cl.create_some_context(interactive=False))
    )


def wasm(make: Any) -> Any:
    from loopty.backends.wasm import detect_wasm_runtime, detect_wasm_toolchain

    if detect_wasm_toolchain() is None or detect_wasm_runtime() is None:
        pytest.skip("no WebAssembly toolchain or runtime")
    return make()


def module(k: Any) -> Any:
    from loopty.backends.wasm import compile_wasm

    name = k.term.name
    return partial(compile_wasm({name: Schedule(k, target="c")}).run, name)


CALLERS = {
    "compile_c": plain,
    "fast_path": dispatch,
    "specialize_when": specialized,
    "pipeline C": lambda k: pipeline(k).compile_c(),
    "pipeline OpenCL": opencl,
    "WebAssembly": lambda k: wasm(lambda: module(k)),
    "pipeline WebAssembly": lambda k: wasm(lambda: pipeline(k).compile_wasm().run),
}


@pytest.fixture(params=CALLERS)
def call(request: Any) -> Any:
    if shutil.which("cc") is None and shutil.which("gcc") is None:
        pytest.skip("no C compiler")
    return CALLERS[request.param]


# }}}

X = np.arange(4.0) * 10


@pytest.mark.parametrize("kind", [np.int32, np.int64, np.uint8])
def test_inputs_of_other_types_are_converted(call: Any, kind: Any) -> None:
    y = np.zeros(4)
    call(pick)(x=X.astype(kind), at=np.arange(4)[::-1].astype(kind), y=y)
    assert y.tolist() == [30, 20, 10, 0]


def test_an_input_with_strides(call: Any) -> None:
    y = np.zeros(4)
    call(pick)(x=np.repeat(X, 2)[::2], at=np.arange(8)[::2] // 2, y=y)
    assert y.tolist() == X.tolist()


def test_an_output_of_another_type_is_refused_by_name(call: Any) -> None:
    y = np.zeros(4, dtype=np.float32)
    with pytest.raises(ValueError, match="'y'.*float64.*float32"):
        call(pick)(x=X, at=np.arange(4), y=y)


def test_a_read_only_output_is_refused(call: Any) -> None:
    y = np.zeros(4)
    y.flags.writeable = False
    with pytest.raises(ValueError, match="y.*writeable"):
        call(pick)(x=X, at=np.arange(4), y=y)


@pytest.mark.parametrize("at", [[0, 1, 2, 2**32], [0, 1, 2, 0.5]])
def test_an_index_that_does_not_fit_is_refused(call: Any, at: Any) -> None:
    with pytest.raises((TypeError, ValueError), match="at"):
        call(pick)(x=X, at=np.array(at), y=np.zeros(4))


def test_complex_numbers_are_not_cut_to_real_ones(call: Any) -> None:
    with pytest.raises((TypeError, ValueError), match="x"):
        call(pick)(x=X + 1j, at=np.arange(4), y=np.zeros(4))
    y = np.zeros(4)
    call(pick)(x=X + 0j, at=np.arange(4), y=y)
    assert y.tolist() == X.tolist()


def test_a_number_that_does_not_fit_is_refused(call: Any) -> None:
    with pytest.raises((TypeError, ValueError), match="by"):
        call(add)(x=X, by=2**64, y=np.zeros(4))


# {{{ what else the dispatch did not check


@pytest.mark.parametrize("change, match", [
    ({"at": np.array([0, 1, 2, 4])}, "at"),
    ({"y": np.zeros(3)}, None),
])
def test_a_dispatch_checks_values_and_shapes(change: dict, match: Any) -> None:
    given = {"x": X, "at": np.arange(4), "y": np.zeros(4)} | change
    if match is None:
        given["at"] = np.arange(4)
        with pytest.raises(ValueError, match="shape mismatch"):
            dispatch(pick)(**given)
        return
    with pytest.raises((IndexError, ValueError), match=match):
        dispatch(pick)(**given)


def test_a_dispatch_checks_the_conditions_on_sizes() -> None:
    run = dispatch(some)
    y = np.zeros(4)
    run(x=X, y=y)
    assert y.tolist() == X.tolist()
    with pytest.raises(ValueError, match="n >= 2"):
        run(x=X[:1], y=np.zeros(1))


# }}}

# {{{ calls on fixed arrays (#831)


@kernel
def copy(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = x[i]


@kernel
def sums(v: Arr[Fin[n], Ragged("csr"), Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = reduce_sum(v[i, j] for j in v.dom[i])


@pytest.mark.parametrize("x, have", [
    (np.arange(3), "int64"),
    (np.arange(3, dtype=np.float32), "float32"),
    (np.arange(6.0)[::2], "float64 with strides"),
])
def test_bind_refuses_an_input_it_would_copy(x: Any, have: str) -> None:
    run = plain(copy)
    y = np.zeros(3)
    with pytest.raises(ValueError, match=f"address of x.*float64.*passed is {have}:"):
        run.bind(x=x, y=y)
    run(x=x, y=y)
    assert y.tolist() == list(x)


@pytest.mark.parametrize("wrap", [lambda x: x, Arr])
def test_a_bound_call_sees_later_changes(wrap: Any) -> None:
    x, y = np.arange(3.0), np.zeros(3)
    run = plain(copy).bind(x=wrap(x), y=y)
    x[:] = 7
    run()
    assert y.tolist() == [7, 7, 7]


def test_bind_reads_strides_where_the_kernel_does() -> None:
    from loopty.backends.native_c import compile_native_c

    x, y = np.arange(6.0), np.zeros(3)
    run = compile_native_c(Schedule(copy), strided=True).bind(x=x[::2], y=y)
    x[:] = 7
    run()
    assert y.tolist() == [7, 7, 7]


def test_bind_refuses_offsets_it_would_copy() -> None:
    values, offsets = np.arange(3.0), np.array([0, 1, 3], dtype=np.int64)
    run, y = plain(sums), np.zeros(2)
    with pytest.raises(ValueError, match=r"v\.offsets.*int64.*int16"):
        run.bind(v=Rows(values, offsets=offsets.astype(np.int16)), y=y)
    run.bind(v=Rows(values, offsets=offsets), y=y)()
    assert y.tolist() == [0, 3]


def test_a_prepared_call_copies_no_argument() -> None:
    """``prepare``, which is the ``bind`` of ``compiled()``."""
    run = Schedule(pick).compiled()
    x, at, y = np.arange(3.0), np.arange(3), np.zeros(3)
    step = run.prepare(x=x, at=at, y=y)
    x[:] = [5, 6, 7]
    step()
    assert y.tolist() == [5, 6, 7]
    for other in (np.arange(3), np.arange(6.0)[::2]):
        with pytest.raises(TypeError, match="the argument x (is strided|holds int64)"):
            run.prepare(x=other, at=at, y=y)


# }}}

# {{{ the check itself


def test_an_argument_that_fits_is_passed_as_it_is() -> None:
    y = np.zeros(4)
    for written in (False, True):
        assert argument_array("f", "y", y, np.float64, written=written) is y
    wide = np.zeros(8)[::2]
    with pytest.raises(ValueError, match="'y' of f must be a C-contiguous"):
        argument_array("f", "y", wide, np.float64, written=True)
    copy = argument_array("f", "y", wide, np.float64, written=True, copied_back=True)
    assert copy.flags.c_contiguous
    with pytest.raises(ValueError, match="got list"):
        argument_array("f", "y", [0.0], np.float64, written=True)


# }}}

# {{{ the launcher of the CUDA templates


class Device:
    """What the launcher looks at in a device array."""

    def __init__(self, shape: tuple[int, ...], dtype: str, strides: Any = None) -> None:
        self.shape, self.dtype = shape, np.dtype(dtype)
        self.__cuda_array_interface__ = {
            "shape": shape, "typestr": self.dtype.str, "strides": strides,
            "data": (4096, False), "version": 3,
        }


def gemm(monkeypatch: Any, launched: list) -> CompiledCudaKernel:
    made = CompiledCudaKernel(EmittedCudaKernel(
        name="gemm", source="", arch="sm_90", certificate=None,
        block_dim=(1, 1, 1), smem_bytes=0,
        metadata={"template": "dmma_multiwarp", "block_m": 8, "block_n": 8},
    ))
    monkeypatch.setattr(made, "launch_raw", lambda *a, **k: launched.append(a))
    return made


def test_the_cuda_launcher_checks_the_type_and_the_strides(monkeypatch: Any) -> None:
    launched: list = []
    run = gemm(monkeypatch, launched)
    good = Device((8, 8), "float64")
    run(good, good, good)
    run(good, Device((8, 8), "float64", (64, 8)), good)
    assert len(launched) == 2
    assert isinstance(launched[0][3][0], ctypes.c_void_p)
    with pytest.raises(ValueError, match="gemm reads B as float64.*float32"):
        run(good, Device((8, 8), "float32"), good)
    with pytest.raises(ValueError, match="gemm reads C as float64.*int64"):
        run(good, good, Device((8, 8), "int64"))
    with pytest.raises(ValueError, match="gemm reads A as a C-contiguous"):
        run(Device((8, 8), "float64", (8, 64)), good, good)
    assert len(launched) == 2


# }}}

# {{{ a C kernel that a migration is compared with


def test_a_migrated_kernel_gets_the_types_its_c_declares() -> None:
    from loopty.migrate.c_lifter import parse_c_kernel
    from loopty.migrate.verify import _marshal_c_args

    parsed = parse_c_kernel(
        "__kernel void f(__global const long *at, __global float *y, int n)"
        "{ int i = get_global_id(0); y[i] = at[i]; }",
        "opencl",
    )
    given = {"at": np.arange(3, dtype=np.int32), "y": np.ones(3)}
    _, args = _marshal_c_args(
        parsed, given, {"n": 3},
        make_ptr=lambda a: (a, a), make_scalar=lambda dt, val: (dt, val),
    )
    assert [a.dtype for a in args[:2]] == [np.int64, np.float32]
    assert args[0].tolist() == [0, 1, 2]


# }}}
