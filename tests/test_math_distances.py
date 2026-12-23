"""Stable lengths and near-zero inverse hyperbolic sine in kernels."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.executor import LoopyExecutor, emit_code, exactness_of_output
from loopty.math import abs, asinh, hypot


@kernel
def distances(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    a: Arr[Fin[n], Real.exact],  # noqa: F821
    b: Arr[Fin[n], Real.exact],  # noqa: F821
    c: Arr[Fin[n], Real.exact],  # noqa: F821
):
    for i in x.dom:
        a[i] = abs(x[i])
        b[i] = hypot(x[i], y[i])
        c[i] = asinh(x[i])


@kernel
def single(
    x: Arr[Fin[n], np.float32],  # noqa: F821
    y: Arr[Fin[n], np.float32],  # noqa: F821
    z: Arr[Fin[n], np.float32],  # noqa: F821
):
    for i in x.dom:
        z[i] = asinh(hypot(abs(x[i]), y[i]))


def test_native_math():
    assert abs(-3) == 3 and abs(3 + 4j) == 5
    assert not np.signbit(abs(-0.0))
    assert hypot(3.0, 4.0) == 5
    assert hypot(np.int8(4), np.int8(7)) == np.hypot(4.0, 7.0)
    assert asinh(np.int8(3)) == np.arcsinh(3.0)
    assert asinh(1e-25) == 1e-25
    with pytest.raises(TypeError, match="one cell"):
        abs(np.ones(2))
    with pytest.raises(TypeError, match="real"):
        hypot(1j, 1.0)


def test_stable_operations_and_accuracy_classes():
    x = np.array([-1e300, -1e-300, -0.0, 0.0, 3.0, 1e-300, 1e300])
    y = np.abs(x)
    y[4] = 4.0
    got = LoopyExecutor().run(
        distances, x=x, y=y, **{k: np.zeros_like(x) for k in "abc"}
    )
    assert got["a"].tobytes() == np.abs(x).tobytes()
    np.testing.assert_allclose(got["b"], np.hypot(x, y), rtol=1e-15, atol=0)
    np.testing.assert_allclose(got["c"], np.arcsinh(x), rtol=1e-15, atol=0)
    assert [exactness_of_output(distances.term, None, k) for k in "abc"] == [
        "exact",
        "approx",
        "approx",
    ]
    code = emit_code(distances)
    assert all(f"{name}(" in code for name in ("fabs", "hypot", "asinh"))


def test_single_precision_symbols():
    x = np.array([-3, -1e-30, 1e30], np.float32)
    y = np.abs(x)
    got = LoopyExecutor().run(single, x=x, y=y, z=np.zeros_like(x))["z"]
    np.testing.assert_allclose(got, np.arcsinh(np.hypot(x, y)), rtol=1e-6, atol=0)
    code = emit_code(single)
    assert "asinhf(" in code and "hypotf(" in code
    device = emit_code(Schedule(single, target="opencl"))
    assert "asinh(" in device and "hypot(" in device
