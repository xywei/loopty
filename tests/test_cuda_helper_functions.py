"""``//``, ``%``, shifts and integer powers on CUDA and OpenCL give NumPy's numbers.

(#902) The emitted CUDA is compiled as C++ for the host and run on the values where C
and NumPy differ. nvcc says whether it is device code as well. No device is needed.
"""

from __future__ import annotations

import ctypes
import operator
import re
import shutil
import subprocess

import numpy as np
import pytest

from loopty import Arr, Pipeline, Schedule, Stage, dims, emit_code, kernel
from loopty.backends.cuda.build import build_cubin

(n,) = dims("n")
OPERATIONS = {
    "//": operator.floordiv, "%": operator.mod, "<<": operator.lshift,
    ">>": operator.rshift, "**": operator.pow,
}
CASES = [
    *((op, t) for op in ("//", "%") for t in (np.float16, np.float32, np.float64)),
    *((op, t) for op in ("//", "%", "<<", ">>")
      for t in (np.int8, np.int16, np.int32, np.int64, np.uint32)),
    ("**", np.int32), ("**", np.int64), ("**", np.uint32),
]


def _kernel(op, dtype):
    compute = OPERATIONS[op]

    @kernel
    def f(a: Arr[n, dtype], b: Arr[n, dtype], y: Arr[n, dtype]):
        for i in y.dom:
            y[i] = compute(a[i], b[i])

    return f


def _values(op, dtype):
    """Every pair of the numbers at which these operations have a special case."""
    if np.dtype(dtype).kind == "f":
        ends = [np.inf, np.nan, 0.0, np.finfo(dtype).tiny, np.finfo(dtype).max]
        one = [1.0, 0.1, 0.3, 0.7, 2.5, 3.0, 7.0, 1000.0]
        some = [sign * x for x in (*ends, *one) for sign in (1, -1)]
    elif op == "**":
        pairs = [(x, k) for x in range(4) for k in range(9)]
        return tuple(np.array(side, dtype) for side in zip(*pairs, strict=True))
    else:
        info = np.iinfo(dtype)
        some = [*range(9), info.max, info.max - 1, info.min, info.min // 2, info.bits]
        some += [-x for x in range(1, 9)] if info.min < 0 else []
    a, b = np.meshgrid(np.array(some, dtype), np.array(some, dtype))
    return a.ravel(), b.ravel()


def _native(knl, a, b):
    want = np.zeros_like(a)
    with np.errstate(all="ignore"):
        knl(a, b, want)
    return want


def _same(got, want) -> None:
    np.testing.assert_array_equal(got, want)
    if want.dtype.kind == "f":
        real = ~np.isnan(want)
        np.testing.assert_array_equal(np.signbit(got[real]), np.signbit(want[real]))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
@pytest.mark.parametrize(("op", "dtype"), CASES)
def test_the_cuda_text_computes_what_numpy_does(op, dtype, tmp_path) -> None:
    knl = _kernel(op, dtype)
    code = emit_code(Schedule(knl, target="cuda:sm_80"))
    code = re.sub(r"#include <cuda_\w+\.h>", "", code)
    source, library = tmp_path / "f.cpp", tmp_path / "f.so"
    half = (
        "typedef _Float16 __half;\n"
        "static float __half2float(__half x) { return x; }\n"
        "static __half __float2half_rn(float x) { return (__half) x; }\n"
    )
    source.write_text(
        "#define __global__\n#define __device__\n#define __launch_bounds__(x)\n"
        + (half if dtype is np.float16 else "") + code
    )
    built = subprocess.run(
        ["g++", "-O1", "-fwrapv", "-shared", "-fPIC", "-w", str(source), "-o",
         str(library)], capture_output=True, text=True,
    )
    if "_Float16" in built.stderr:
        pytest.skip("this g++ has no _Float16")
    assert built.returncode == 0, built.stderr
    a, b = _values(op, dtype)
    got = np.zeros_like(a)
    given = {"a": a, "b": b, "y": got}
    (params,) = re.findall(r"__launch_bounds__\(1\) f\((.*?)\)\n", code, re.S)
    ctypes.CDLL(str(library)).f(*(
        len(a) if name == "n" else given[name].ctypes.data_as(ctypes.c_void_p)
        for name in re.findall(r"(\w+)(?:,|$)", params)
    ))
    _same(got, _native(knl, a, b))


def _build(source: str) -> None:
    try:
        build_cubin(source, arch="sm_80")
    except RuntimeError as error:
        if "No such file" in str(error):
            pytest.skip("nvcc is here without the headers of CUDA")
        raise


needs_nvcc = pytest.mark.skipif(shutil.which("nvcc") is None, reason="needs nvcc")


@needs_nvcc
@pytest.mark.parametrize(("op", "dtype"), CASES)
def test_nvcc_compiles_it(op, dtype) -> None:
    _build(emit_code(Schedule(_kernel(op, dtype), target="cuda:sm_80")))


@pytest.fixture(scope="module")
def cpu_queue():
    cl = pytest.importorskip("pyopencl")
    try:
        found = [d for p in cl.get_platforms() if "Portable" in p.name
                 for d in p.get_devices(cl.device_type.CPU)]
    except cl.Error:
        found = []
    if not found:
        pytest.skip("no OpenCL device on the CPU")
    return cl.CommandQueue(cl.Context(found[:1]))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(("op", "dtype"), CASES)
def test_opencl_computes_what_numpy_does(op, dtype, cpu_queue) -> None:
    knl = _kernel(op, dtype)
    a, b = _values(op, dtype)
    from pyopencl.array import to_device

    on_device = [to_device(cpu_queue, each) for each in (a, b, np.zeros_like(a))]
    compiled = Schedule(knl, target="opencl").compiled(cpu_queue)
    compiled(**dict(zip("aby", on_device, strict=True)))
    _same(on_device[2].get(), _native(knl, a, b))


def test_a_pipeline_defines_a_helper_once() -> None:
    @kernel
    def g(a: Arr[n, np.float64], y: Arr[n, np.float64]):
        for i in y.dom:
            y[i] = a[i] % 3.0 + a[i] // 2.0

    pipeline = Pipeline(
        "two",
        [
            Stage(_kernel("%", np.float64), {"a": "a", "b": "b", "y": "r"}),
            Stage(g, {"a": "r", "y": "y"}),
        ],
        inputs=("a", "b"), outputs=("r", "y"),
    )
    source = pipeline.emit_cuda_driver(arch="sm_80").cuda_source
    assert source.count("double loopty_mod_float64(double a") == 1
    assert source.count("double loopty_floor_div_float64(double a") == 1
    if shutil.which("nvcc") is not None:
        _build(source)
