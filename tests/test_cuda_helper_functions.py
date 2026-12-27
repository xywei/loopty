"""Operators and the functions of loopty.math on CUDA give NumPy's numbers.

(#902, #882) The emitted CUDA is compiled as C++ for the host and run on the values
where C and NumPy differ. nvcc says whether it is device code as well. No device is
needed.
"""

from __future__ import annotations

import ctypes
import operator
import re
import shutil
import subprocess

import numpy as np
import pytest

from loopty import Arr, Schedule, dims, emit_code, kernel
from loopty import math as lm
from loopty.backends.cuda.build import build_cubin
from loopty.pipeline.arena import Pipeline, Stage

(n,) = dims("n")
needs_gxx = pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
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


#: What the CUDA text needs of the CUDA headers, as NVIDIA's "CUDA Math API Reference"
#: describes it. A count of the zeros of 0 is not described there, so it fails here.
_HOST = """
#include <math.h>
#include <stdlib.h>
#include <string.h>
#define __global__
#define __device__
#define __launch_bounds__(x)
static int __popc(unsigned x) { return __builtin_popcount(x); }
static int __popcll(unsigned long long x) { return __builtin_popcountll(x); }
static int __clz(int x) { return x ? __builtin_clz(x) : (abort(), 0); }
static int __clzll(long long x) { return x ? __builtin_clzll(x) : (abort(), 0); }
static float __uint_as_float(unsigned x) { float f; memcpy(&f, &x, 4); return f; }
"""
_HOST_HALF = """
typedef _Float16 __half;
static float __half2float(__half x) { return x; }
static __half __float2half_rn(float x) { return (__half) x; }
"""


def _run_cuda_text(knl, tmp_path, **arrays) -> None:
    """Compile the CUDA text of ``knl`` as C++ for this machine and run it."""
    code = emit_code(Schedule(knl, target="cuda:sm_80"))
    code = re.sub(r"#include <cuda_\w+\.h>", "", code)
    source, library = tmp_path / "f.cpp", tmp_path / "f.so"
    source.write_text(_HOST + (_HOST_HALF if "__half" in code else "") + code)
    built = subprocess.run(
        ["g++", "-O1", "-fwrapv", "-shared", "-fPIC", "-w", str(source), "-o",
         str(library)], capture_output=True, text=True,
    )
    if "_Float16" in built.stderr:
        pytest.skip("this g++ has no _Float16")
    assert built.returncode == 0, built.stderr
    (params,) = re.findall(r"__launch_bounds__\(1\) f\((.*?)\)\n", code, re.S)
    ctypes.CDLL(str(library)).f(*(
        ctypes.c_int64(len(arrays["a"])) if name == "n"
        else arrays[name].ctypes.data_as(ctypes.c_void_p)
        for name in re.findall(r"(\w+)(?:,|$)", params)
    ))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@needs_gxx
@pytest.mark.parametrize(("op", "dtype"), CASES)
def test_the_cuda_text_computes_what_numpy_does(op, dtype, tmp_path) -> None:
    knl = _kernel(op, dtype)
    a, b = _values(op, dtype)
    got = np.zeros_like(a)
    _run_cuda_text(knl, tmp_path, a=a, b=b, y=got)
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


INTEGERS = [np.int8, np.int16, np.int32, np.int64]
INTEGERS += [np.uint8, np.uint16, np.uint32, np.uint64]
#: The functions that loopty defines itself, whose numbers have to be NumPy's.
EXACT = [
    *((name, t) for name in ("popcount", "clz") for t in INTEGERS),
    *(
        (name, t)
        for name in ("clz32", "popcount32")
        for t in (np.int32, np.uint32)
    ),
    *(
        (name, t)
        for name in ("clz64", "popcount64")
        for t in (np.int64, np.uint64)
    ),
    *(("isfinite", t) for t in (np.float16, np.float32, np.float64, np.int32)),
    *(("rint", t) for t in (np.float32, np.float64, np.int32)),
    ("from_bf16", np.uint16),
    *((name, t) for name in ("floor", "ceil", "fmin", "fmax")
      for t in (np.float32, np.float64)),
    *((name, t) for name in ("bit_and", "bit_or", "bit_xor") for t in INTEGERS[1:4]),
]
#: Those that the library of the device computes, and ``exp1``, which is a sum.
ROUNDED = [
    (name, t) for t in (np.float32, np.float64) for name in (
        "sqrt", "exp", "exp2", "log", "log2", "log10", "sin", "cos", "tan", "sinh",
        "cosh", "tanh", "arcsin", "arccos", "arctan", "arctan2", "erf", "erfc", "exp1",
        "pow", "real", "conj",
    )
]


def _function(name, dtype):
    compute = getattr(lm, name)
    two = name.startswith("bit_") or name in ("fmin", "fmax", "arctan2", "pow")
    one = dtype(1)
    result = np.asarray(compute(one, one) if two else compute(one)).dtype.type
    if two:
        @kernel
        def f(a: Arr[n, dtype], b: Arr[n, dtype], y: Arr[n, result]):
            for i in y.dom:
                y[i] = compute(a[i], b[i])
    else:
        @kernel
        def f(a: Arr[n, dtype], y: Arr[n, result]):
            for i in y.dom:
                y[i] = compute(a[i])
    return f, two, result


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@needs_gxx
@pytest.mark.parametrize(("name", "dtype"), EXACT + ROUNDED)
def test_a_function_of_loopty_math_is_numpys_on_cuda(name, dtype, tmp_path) -> None:
    knl, two, result = _function(name, dtype)
    a, b = _values("//", dtype)
    if name == "from_bf16":
        a = np.arange(1 << 16, dtype=np.uint16)
    elif name == "rint":
        a = np.concatenate([a, np.array([0.5, 1.5, -0.5, -2.5, 4.5], dtype)])
    given = {"a": a, "b": b} if two else {"a": a}
    got, want = np.zeros(len(a), result), np.zeros(len(a), result)
    _run_cuda_text(knl, tmp_path, **given, y=got)
    with np.errstate(all="ignore"):
        knl(*given.values(), want)
    if name in ("fmin", "fmax"):  # NumPy gives either zero of 0 and -0
        np.testing.assert_array_equal(got, want)
    elif (name, dtype) in EXACT:
        _same(got, want)
    else:
        np.testing.assert_allclose(got, want, rtol=32 * np.finfo(result).eps)


def test_every_function_of_loopty_math_is_in_the_cuda_tests() -> None:
    from loopty.math import _PUBLIC_NAME, FUNCTIONS

    tested = {name for name, _ in EXACT + ROUNDED}
    # The shifts and the integer power are among the operators above. The imaginary
    # part of a real array is 0, and that of a complex one needs split_complex().
    assert {_PUBLIC_NAME.get(name, name) for name in FUNCTIONS} - tested == {
        "lshift", "rshift", "ipow", "imag",
    }


@needs_nvcc
@pytest.mark.parametrize("name", sorted({name for name, _ in EXACT + ROUNDED}))
def test_nvcc_compiles_a_function_of_loopty_math(name) -> None:
    for each, dtype in EXACT + ROUNDED:
        if each == name:
            _build(emit_code(Schedule(_function(name, dtype)[0], target="cuda:sm_80")))


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_complex_arrays_on_cuda_name_the_step_that_splits_them(dtype) -> None:
    @kernel
    def f(a: Arr[n, dtype], y: Arr[n, dtype]):
        for i in y.dom:
            y[i] = 2 * a[i]

    with pytest.raises(TypeError, match=r"loopty writes no complex.*split_complex\(\)"):
        emit_code(Schedule(f, target="cuda"))
    assert "a_im[i]" in emit_code(Schedule(f, target="cuda").split_complex())
