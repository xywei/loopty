"""``loopty.math.erf`` and ``erfc``: the C library's error functions in a kernel.

numpy has no error function, and the C library and OpenCL C both have one,
so a kernel that needs ``erf`` called it through nothing at all: a body that
called ``scipy.special.erf`` ran natively and could not be traced. Here they
are loopty's like ``sqrt``: Python's ``math.erf`` natively, cell by cell, in
the type numpy computes ``sqrt`` in, and the target's ``erf`` compiled.
"""

from __future__ import annotations

import math as python_math

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Int, Real

from loopty import Arr, Fin, Schedule, TraceError, kernel
from loopty.backends.executor import LoopyExecutor, emit_code
from loopty.math import erf, erfc, real, sqrt
from loopty.verify.faithful import KIND

pytest.importorskip("loopy")


@kernel
def error_functions(x: Arr[Fin[n], Real], y: Arr[Fin[n], Fin[3], Real]):  # noqa: F821
    """Both functions, and the integral of exp(-s^2) over [0, x], which is one."""
    for i in x.dom:
        y[i, 0] = erf(x[i])
        y[i, 1] = erfc(x[i])
        y[i, 2] = 0.5 * sqrt(np.pi) * erf(x[i])


@kernel
def of_singles(x: Arr[Fin[n], np.float32], y: Arr[Fin[n], Fin[2], np.float32]):  # noqa: F821
    """Single precision stays single precision."""
    for i in x.dom:
        y[i, 0] = erf(x[i])
        y[i, 1] = erfc(x[i])


@kernel
def of_integers(k: Arr[Fin[n], Int], y: Arr[Fin[n], Real]):  # noqa: F821
    """Of an integer, a double, as numpy computes sqrt of one."""
    for i in k.dom:
        y[i] = erf(k[i])


@kernel
def of_complex(z: Arr[Fin[n], np.complex128], y: Arr[Fin[n], Real]):  # noqa: F821
    """No library has a complex erf; the trace says how to take the real part."""
    for i in z.dom:
        y[i] = erf(z[i])


@kernel
def of_real_part(z: Arr[Fin[n], np.complex128], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in z.dom:
        y[i] = erf(real(z[i]))


@kernel
def guarded(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """erfc in a condition on data, compared as any value is.

    The value calls ``erfc`` too: loopy resolves a function by the values
    that call it, and a guard alone is refused when lowered (note 20).
    """
    for i in y.dom:
        if erfc(x[i]) < 1e-3:
            y[i] = 1.0 - erfc(x[i])
        else:
            y[i] = erf(x[i])


POINTS = np.array(
    [-6.0, -2.5, -1.0, -0.3, -1e-9, 0.0, 1e-9, 0.25, 0.5, 0.9, 1.5, 2.0, 3.7, 5.0,
     6.0, 9.0, 27.0]
)


def agrees(kern, inputs: dict) -> None:
    fact = LoopyExecutor().differential(kern, Schedule(kern), inputs)
    assert fact.status is Status.TESTED, fact.provenance
    (faithful,) = [f for f in kern.facts() if f.kind == KIND]
    assert faithful.status is Status.TESTED, faithful.provenance


def test_natively_each_is_pythons_in_numpys_type() -> None:
    assert erf(0.5) == python_math.erf(0.5)
    assert erfc(6.0) == python_math.erfc(6.0) > 0.0
    assert isinstance(erf(np.float64(0.5)), np.float64)
    assert isinstance(erf(np.float32(0.5)), np.float32)
    assert isinstance(erfc(np.int64(2)), np.float64)
    assert erf(-np.inf) == -1.0 and erfc(np.inf) == 0.0
    assert np.isnan(erf(np.nan))
    with pytest.raises(TypeError, match=r"erf\(x\[i\]\), and not an array"):
        erf(Arr.from_numpy(np.ones(3)))


def test_compiled_agrees_with_native_to_the_ulp() -> None:
    inputs = {"x": Arr.from_numpy(POINTS), "y": Arr.zeros((POINTS.size, 3))}
    agrees(error_functions, inputs)
    native = {"x": Arr.from_numpy(POINTS), "y": Arr.zeros((POINTS.size, 3))}
    error_functions(**native)
    compiled = LoopyExecutor().run(
        error_functions, x=POINTS, y=np.zeros((POINTS.size, 3))
    )["y"]
    # Both runs call a C library's erf: Python's math.erf natively. Where
    # they are the same library the two agree bit for bit; the test asks
    # only for the last place, which any two correctly built libraries meet.
    np.testing.assert_array_max_ulp(compiled[:, :2], native["y"].numpy()[:, :2], 2)
    assert compiled[POINTS == 6.0, 1][0] > 0.0  # erfc keeps its tail


def test_code_calls_the_library() -> None:
    code = emit_code(error_functions)
    assert "erf(x[i])" in code and "erfc(x[i])" in code
    single = emit_code(of_singles)
    assert "erff(" in single and "erfcf(" in single
    assert "erf((double) (k[i]))" in emit_code(of_integers)


def test_single_precision_and_integers() -> None:
    x = np.array([0.5, 2.0, -1.0], np.float32)
    agrees(of_singles, {"x": Arr.from_numpy(x), "y": Arr.zeros((3, 2), np.float32)})
    k = np.array([0, 1, -2, 7], np.int64)
    native = {"k": Arr.from_numpy(k), "y": Arr.zeros(4)}
    of_integers(**native)
    assert native["y"].numpy()[1] == python_math.erf(1.0)
    agrees(of_integers, {"k": Arr.from_numpy(k), "y": Arr.zeros(4)})


def test_a_complex_operand_is_refused_with_the_fix() -> None:
    with pytest.raises(TraceError, match=r"erf\(z\[i\]\).*takes a real operand"):
        of_complex.trace()
    z = np.array([0.5 + 1j, -2.0 + 0j])
    agrees(of_real_part, {"z": Arr.from_numpy(z), "y": Arr.zeros(2)})


def test_in_a_guard_on_data() -> None:
    x = np.array([-1.0, 0.1, 2.0, 2.5, 4.0])
    agrees(guarded, {"x": Arr.from_numpy(x), "y": Arr.zeros(5)})


@pytest.mark.parametrize("name", ["erf", "erfc"])
def test_the_interpreter_and_the_trace_know_them(name) -> None:
    from loopty.ir.interpret import _FUNCTIONS
    from loopty.ir.promotion import MATH_FUNCTIONS

    assert name in _FUNCTIONS and name in MATH_FUNCTIONS
    values = _FUNCTIONS[name](POINTS)
    assert values.dtype == np.float64 and values.shape == POINTS.shape
    expected = [getattr(python_math, name)(float(v)) for v in POINTS]
    assert values.tolist() == expected


@kernel
def pythons_erf(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = python_math.erf(x[i])


def test_pythons_erf_of_a_traced_value_names_loopty_math() -> None:
    listed = r"Call loopty.math's functions on them \(.*arctan2, erf, erfc,"
    with pytest.raises(TraceError, match=listed):
        pythons_erf.trace()


def test_scipys_erf_of_a_traced_value_names_loopty_math() -> None:
    special = pytest.importorskip("scipy.special")

    @kernel
    def scipys_erfc(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
        for i in y.dom:
            y[i] = special.erfc(x[i])

    named = r"the ufunc erfc of a traced value at .*Write erfc\(\.\.\.\) from loopty"
    with pytest.raises(TraceError, match=named):
        scipys_erfc.trace()
