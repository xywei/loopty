# ruff: noqa: F821
"""OpenCL arrays whose names loopy could take for constants such as ``M_PI``."""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.lower import _OpenCLCode, target_for

lp = pytest.importorskip("loopy")


@kernel
def mirror(M: Arr[Fin[n], Fin[n], Real], y: Arr[Fin[n], Fin[n], Real]):
    for i in y.dom:
        for j in y.dom[i]:
            y[i, j] = 0.5 * M[i, M.dom.size - 1 - j]


@kernel
def mirror_three(
    FLT: Arr[Fin[n], Real],
    DBL: Arr[Fin[n], Real],
    LONG: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    for i in y.dom:
        k = y.dom.size - 1 - i
        y[i] = 0.5 * FLT[k] + 2.0 * DBL[k] + 3.0 * LONG[k]


def test_a_declared_name_is_not_a_constant() -> None:
    program = lp.make_kernel(
        "{[i]: 0<=i<n}",
        "y[i] = M_k[i] * M_PI",
        [
            lp.GlobalArg("y", np.float64, shape="n"),
            lp.GlobalArg("M_k", np.int32, shape="n"),
            lp.ValueArg("n", np.int32),
        ],
        target=target_for("opencl"),
        lang_version=(2018, 2),
    )
    knl = program.default_entrypoint
    code = _OpenCLCode(target_for("opencl"))
    assert knl.mangle_symbol(code, "M_k") is None
    assert knl.mangle_symbol(code, "M_PI") is not None


@pytest.fixture(scope="module")
def queue():
    cl = pytest.importorskip("pyopencl")
    try:
        return cl.CommandQueue(cl.create_some_context(interactive=False))
    except cl.Error as exc:
        pytest.skip(f"no OpenCL device: {exc}")


def test_arrays_with_such_names_are_read_at_their_own_index(queue) -> None:
    import pyopencl.array as cla

    rng = np.random.default_rng(0)
    m = rng.random((7, 7))
    y = cla.zeros(queue, (7, 7), np.float64)
    Schedule(mirror, target="opencl").compiled(queue)(M=cla.to_device(queue, m), y=y)
    np.testing.assert_array_equal(y.get(), 0.5 * m[:, ::-1])

    f, d, g = rng.random((3, 7))
    y = cla.zeros(queue, 7, np.float64)
    given = {"FLT": f, "DBL": d, "LONG": g}
    Schedule(mirror_three, target="opencl").compiled(queue)(
        **{name: cla.to_device(queue, value) for name, value in given.items()}, y=y
    )
    np.testing.assert_allclose(
        y.get(), (0.5 * f + 2.0 * d + 3.0 * g)[::-1], rtol=1e-15
    )
