"""A C kernel's math calls set no ``errno``: every C build has ``-fno-math-errno``.

C lets ``sinh``, ``sqrt`` and the other library calls set ``errno``, so a
compiler must make each call where the source makes it: it cannot move a call
whose inputs do not change out of an inner loop, nor turn ``sqrt`` into a
vector instruction. No loopty kernel can read ``errno``, and the flag changes
no value, so every kernel the C target builds has it, as it has ``-fwrapv``.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.backends.executor import emit_code
from loopty.backends.lower import C_FLAGS, MATH_ERRNO_FLAG, WRAP_FLAG
from loopty.math import cosh, sinh, sqrt
from loopty.verify.artifact import loaded_build
from test_wide_counters import vectorizer_report

pytest.importorskip("loopy")


@kernel
def roots(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        y[i] = sqrt(x[i])


@kernel
def quad(
    x: Arr[Fin[q], Real],  # noqa: F821
    wq: Arr[Fin[q], Real],  # noqa: F821
    y: Arr[Fin[b], Real],  # noqa: F821
    z: Arr[Fin[b], Real],  # noqa: F821
    out: Arr[Fin[b], Real],  # noqa: F821
):
    """A quadrature over nodes mapped by ``sinh``, summed for a batch of targets."""
    for i in out.dom:
        out[i] = 0.0
    for k in x.dom:
        lam = sinh(x[k])
        w = wq[k] * cosh(x[k])
        for j in out.dom:
            d = lam - y[j]
            out[j] += w * d / (d * d + z[j] * z[j])


def _flags(schedule: Schedule) -> list[str]:
    return list(schedule.kernel.default_entrypoint.options.build_options or ())


def test_every_c_kernel_is_built_without_errno() -> None:
    assert MATH_ERRNO_FLAG == "-fno-math-errno"
    assert C_FLAGS == (WRAP_FLAG, MATH_ERRNO_FLAG)
    assert _flags(Schedule(roots))[:2] == [WRAP_FLAG, MATH_ERRNO_FLAG]
    # The host build adds its own flags and does not repeat this one.
    host = _flags(Schedule(roots).with_host_isa())
    assert host.count(MATH_ERRNO_FLAG) == 1


def test_a_device_kernel_has_no_c_flags() -> None:
    assert MATH_ERRNO_FLAG not in _flags(Schedule(roots, target="opencl"))


def test_a_square_root_is_vectorized_in_the_default_build(tmp_path) -> None:
    schedule = Schedule(roots)
    report = vectorizer_report(emit_code(schedule), _flags(schedule), tmp_path)
    assert "loop vectorized" in report, report


def test_the_quadrature_is_built_without_errno_and_agrees_with_numpy() -> None:
    rng = np.random.default_rng(7)
    q, b = 16, 64
    x = np.linspace(-2.0, 2.0, q)
    wq, y, z = rng.random(q), rng.normal(size=b), rng.random(b) + 0.5
    out = np.empty(b)
    build = loaded_build(Schedule(quad), dict(x=x, wq=wq, y=y, z=z, out=out))
    assert MATH_ERRNO_FLAG in build.command
    Schedule(quad).compiled()(x=x, wq=wq, y=y, z=z, out=out)
    lam, w = np.sinh(x), wq * np.cosh(x)
    d = lam[:, None] - y[None, :]
    ref = (w[:, None] * d / (d * d + z * z)).sum(axis=0)
    np.testing.assert_allclose(out, ref, rtol=1e-13, atol=1e-13)
