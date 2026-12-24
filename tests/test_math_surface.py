"""Each scalar math function against numpy at the precision of its operands."""

from __future__ import annotations

import numpy as np
import pytest

from loopty import Arr, Fin, Schedule, TraceError, kernel
from loopty import math as lm
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.backends.lower import LoweringError

NAMES = (
    "tan", "sinh", "cosh", "tanh", "arcsin", "arccos", "arctan", "arctan2",
    "log2", "log10", "floor", "ceil", "fmin", "fmax", "pow",
)
BINARY = {"arctan2", "fmin", "fmax", "pow"}
REAL_ONLY = {"arctan2", "floor", "ceil"}
COMPLEX_C_ONLY = {"arcsin", "arccos", "arctan"}


def scalar_calls(names, dtype):
    def evaluate(x, b, y):
        for i in x.dom:
            for col, name in enumerate(names):
                function = getattr(lm, name)
                y[i, col] = (
                    function(x[i], b[i]) if name in BINARY else function(x[i])
                )

    output = np.complex128 if np.dtype(dtype).kind == "c" else np.float64
    evaluate.__annotations__ = {
        "x": Arr[Fin[3], dtype], "b": Arr[Fin[3], dtype],
        "y": Arr[Fin[3], Fin[len(names)], output],
    }
    return kernel(evaluate), output


@pytest.mark.parametrize("target", ["c", "opencl"])
@pytest.mark.parametrize("dtype", [np.int16, np.int64, np.float32, np.float64,
                                   np.complex64, np.complex128])
def test_scalar_functions_in_numpys_type(dtype, target):
    if target == "opencl":
        cl = pytest.importorskip("pyopencl")
        try:
            context = cl.create_some_context(interactive=False)
        except (cl.Error, RuntimeError) as exc:
            pytest.skip(f"no OpenCL device: {exc}")
        if "cl_khr_fp64" not in context.devices[0].extensions.split():
            pytest.skip("device has no double precision")
    complex_input = np.dtype(dtype).kind == "c"
    names = [
        n for n in NAMES
        if not complex_input
        or n not in REAL_ONLY and (target == "c" or n not in COMPLEX_C_ONLY)
    ]
    kern, output = scalar_calls(names, dtype)
    if complex_input:
        x = np.array([0.5 + 0.25j, 0.5 - 0.75j, 0.25 + 0.5j], dtype)
        b = np.array([0.5 - 0.25j, 0.5 + 0.5j, 0.5 + 0.5j], dtype)
    elif np.dtype(dtype).kind == "i":
        x = np.array([1, 0, -1], dtype)
        b = np.array([1, 2, 3], dtype)
    else:
        x = np.array([0.25, 0.5, 0.75], dtype)
        b = np.array([0.75, 0.5, 0.25], dtype)
    native = np.zeros((3, len(names)), output)
    with np.errstate(divide="ignore", invalid="ignore"):
        kern(x=x, b=b, y=native)
        expected = []
        for name in names:
            ufunc = getattr(np, "power" if name == "pow" else name)
            operands = (x[0], b[0]) if name in BINARY else (x[0],)
            assert getattr(lm, name)(*operands).dtype == ufunc(*operands).dtype
            expected.append(ufunc(x, b) if name in BINARY else ufunc(x))
    np.testing.assert_allclose(native, np.array(expected).T, rtol=1e-6)
    schedule = Schedule(kern, target=target)
    compiled = LoopyExecutor(target=target).run(
        schedule, x=x, b=b, y=np.zeros_like(native)
    )
    np.testing.assert_allclose(compiled["y"], native, atol=1e-7, rtol=1e-6)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_extrema_preserve_scalar_ties_and_ignore_one_nan(dtype):
    """numpy fixes the sign of a zero for complex numbers alone (#837, #797).

    For two real zeros of opposite sign it returns one or the other, depending on the
    CPU and on the length of the array, so either is right.
    """
    if dtype == np.complex128:
        x = np.array([complex(-0.0, 0.0), complex(3.0, np.nan), complex(np.nan, 4)])
        b = np.array([complex(0.0, -0.0), complex(2.0, 1.0), complex(np.nan, 3)])
    else:
        x = np.array([-0.0, np.nan, 2.0])
        b = np.array([0.0, 2.0, np.nan])
    names = ["fmin", "fmax"]
    kern, output = scalar_calls(names, dtype)
    actual = LoopyExecutor().run(kern, x=x, b=b, y=np.zeros((3, 2), output))["y"]
    for col, name in enumerate(names):
        ufunc = getattr(np, name)
        expected = np.array([ufunc(p, q) for p, q in zip(x, b, strict=True)])
        np.testing.assert_array_equal(actual[:, col], expected)
        if dtype == np.complex128:
            np.testing.assert_array_equal(
                np.signbit(actual[:, col].real), np.signbit(expected.real)
            )
            np.testing.assert_array_equal(actual[:, col].imag, expected.imag)
            assert np.signbit(actual[0, col].imag) == np.signbit(expected[0].imag)


@pytest.mark.parametrize("name", sorted(REAL_ONLY))
def test_complex_operands_refused_when_numpy_requires_reals(name):
    kern, _ = scalar_calls([name], np.complex64)
    match = rf"{name}.*requires real operands.*real\(x\[i\]\)"
    with pytest.raises(TraceError, match=match):
        kern.trace()


@pytest.mark.parametrize("name", sorted(COMPLEX_C_ONLY))
def test_opencl_names_the_fix_for_its_missing_complex_functions(name):
    kern, _ = scalar_calls([name], np.complex128)
    with pytest.raises(LoweringError, match=rf"no complex {name}.*use the C target"):
        emit_code(kern, target="opencl")


@pytest.mark.parametrize("name", ["tan", "arctan2"])
def test_half_precision_refusal_names_converted_operands(name):
    kern, _ = scalar_calls([name], np.int8)
    match = rf"{name}.*float16.*write {name}\(1.0 \* x\[i\]"
    with pytest.raises(TraceError, match=match):
        kern.trace()
