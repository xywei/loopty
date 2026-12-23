"""A CUDA launch on a device passes what the generated function takes, in its order.

Skipped unless this machine has nvcc, ``cuda.core`` (the ``cuda`` extra), CuPy
for the arrays and a CUDA device; CI has none of them. The kernel is declared
``(nout, x, unused, n, y)`` and its body reads ``x``, ``n`` and ``y``, so loopy
writes the device function with those three. A launch that laid out one value
per declared argument wrote no correct value of ``y``.
"""

from __future__ import annotations

import shutil

import numpy as np
import pytest


def _ready() -> str | None:
    """Why the test cannot run here, or ``None``."""
    if shutil.which("nvcc") is None:
        return "no nvcc"
    try:
        import cupy  # noqa: F401
        from cuda.core import Device
    except ImportError:
        return "no cuda.core or no CuPy"
    try:
        Device(0).compute_capability  # noqa: B018
    except Exception as error:  # noqa: BLE001 - no driver, no device
        return f"no CUDA device ({error})"
    return None


_WHY = _ready()
pytestmark = pytest.mark.skipif(_WHY is not None, reason=f"needs a CUDA GPU: {_WHY}")


def test_an_argument_the_body_does_not_read_shifts_nothing() -> None:
    import cupy as cp
    import loopy as lp
    from cuda.core import Device

    import loopty.backends.cuda
    from loopty.backends.cuda import CudaTarget

    major, minor = Device(0).compute_capability
    knl = lp.make_kernel(
        "{[i]: 0 <= i < n}",
        "y[i] = 2 * x[i]",
        [lp.ValueArg("nout", np.int32),
         lp.GlobalArg("x", np.float64, shape=("n",)),
         lp.GlobalArg("unused", np.float64, shape=("nout",)),
         lp.ValueArg("n", np.int32),
         lp.GlobalArg("y", np.float64, shape=("n",))],
        target=CudaTarget(f"sm_{major}{minor}"), lang_version=(2018, 2))
    knl = lp.split_iname(knl, "i", 128, outer_tag="g.0", inner_tag="l.0")
    kernel = loopty.backends.cuda.compiled(knl)
    assert kernel.signature == ("x", "n", "y")
    n = 1 << 12
    x = cp.arange(n, dtype=np.float64)
    y = cp.full(n, -1.0)
    kernel(x=x, unused=cp.zeros(8), y=y)
    cp.cuda.Device().synchronize()
    np.testing.assert_array_equal(cp.asnumpy(y), 2 * np.arange(n, dtype=np.float64))
