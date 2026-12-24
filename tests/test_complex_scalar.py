# ruff: noqa: F821
"""A complex scalar parameter reaches compiled code with both its parts."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest

from loopty import Arr, Complex, Fin, Int, Real, Schedule, kernel, program
from loopty.pipeline.arena import pipeline_from_program
from loopty.schedule.guards import Divisible


@kernel
def scaled(c: Complex, z: Arr[Fin[n], Complex], y: Arr[Fin[n], Complex]):
    for i in y.dom:
        y[i] = c * z[i] + 1.0


@kernel
def of_reals(c: Complex, x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = (c * c * x[i]).imag + (c * x[i]).real


@kernel
def two(
    a: Complex, s: Real, k: Int, b: Complex, y: Arr[Fin[n], Complex]
):
    for i in y.dom:
        y[i] = a * s + b * k


@program
def steps(c: Complex, z: Arr[Fin[n], Complex], y: Arr[Fin[n], Complex]):
    scaled(c, z, y)


NUMBERS = [
    2, 2.5, 3j, 1 + 2j, np.int64(2), np.float32(1.5), np.float64(2.5),
    np.complex64(1 + 2j), np.complex128(-3j), np.complex128(1 + 2j), np.complex128(3),
]
CALLS = {
    "compiled": lambda s: s.compiled(),
    "prepared": lambda s: lambda **given: s.compiled().prepare(**given)(),
    "launched": lambda s: lambda **given: s.launch(None, **given),
    "batched": lambda s: s.batch("rhs", 1).compiled(),
    "dispatched": lambda s: s.fast_path(Divisible("n", 2), lambda b: b).compiled(),
    "native C": lambda s: s.compile_c(),
}


def arrays(k: Any, *, batched: bool = False) -> dict[str, Any]:
    rng = np.random.default_rng(1)
    x = rng.random(4)
    given = {
        "scaled": {"z": x + 1j * rng.random(4), "y": np.zeros(4, complex)},
        "of_reals": {"x": x, "y": np.zeros(4)},
        "two": {"y": np.zeros(4, complex)},
    }[k.__name__]
    return {name: a[:, None] if batched else a for name, a in given.items()}


@pytest.mark.parametrize("how", CALLS)
@pytest.mark.parametrize("k", [scaled, of_reals], ids=lambda k: k.__name__)
def test_a_call_agrees_with_the_native_run(how: str, k: Any) -> None:
    run = CALLS[how](Schedule(k))
    for c in NUMBERS:
        want, got = arrays(k), arrays(k, batched=how == "batched")
        k(c=c, **want)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            run(c=c, **got)
        np.testing.assert_allclose(
            got["y"].ravel(), want["y"], rtol=1e-14, err_msg=repr(c)
        )


def test_among_scalars_of_other_types() -> None:
    want, got = arrays(two), arrays(two)
    given = {"a": 1 + 2j, "s": 0.5, "k": 3, "b": np.complex128(4 - 1j)}
    two(**given, **want)
    Schedule(two).compiled()(**given, **got)
    np.testing.assert_allclose(got["y"], want["y"], rtol=1e-14)


def test_in_single_precision() -> None:
    x = np.arange(4, dtype=np.float32)
    y = np.zeros(4, dtype=np.float32)
    run = Schedule(of_reals).precision("fp32").compiled()
    for c in (0.5 + 2j, np.complex64(0.5 + 2j), np.complex128(-3j)):
        run(c=c, x=x, y=y)
        value = complex(c)
        np.testing.assert_allclose(
            y, (value * value * x).imag + (value * x).real, rtol=1e-6
        )


@pytest.mark.parametrize(
    "how",
    [
        lambda s: s.split_complex().compiled(),
        lambda s: s.split_complex().compile_c(),
        lambda s: s.batch("rhs", 1).compile_c(),
    ],
    ids=["split", "split, native C", "batched, native C"],
)
def test_after_a_step(how: Any, request: pytest.FixtureRequest) -> None:
    batched = "batched" in request.node.name
    for k in (scaled, of_reals):
        run = how(Schedule(k))
        for c in NUMBERS:
            want, got = arrays(k), arrays(k, batched=batched)
            k(c=c, **want)
            run(c=c, **got)
            np.testing.assert_allclose(got["y"].ravel(), want["y"], rtol=1e-14)


@pytest.mark.parametrize("how", ["compiled", "batch", "dispatch", "pipeline"])
def test_on_an_opencl_device(how: str) -> None:
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as device

    try:
        queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    except cl.Error as exc:
        pytest.skip(f"no OpenCL device: {exc}")
    if not queue.device.double_fp_config:
        pytest.skip("the OpenCL device lacks binary64")
    schedule = Schedule(scaled, target="opencl")
    run = {
        "compiled": lambda: schedule.compiled(queue),
        "batch": lambda: schedule.batch("rhs", 1).compiled(queue),
        "dispatch": lambda: schedule.fast_path(
            Divisible("n", 2), lambda b: b
        ).compiled(queue),
        "pipeline": lambda: pipeline_from_program(steps).compile_opencl(queue),
    }[how]()
    for c in NUMBERS:
        want = arrays(scaled)
        scaled(c=c, **want)
        got = {
            name: device.to_device(queue, a.copy())
            for name, a in arrays(scaled, batched=how == "batch").items()
        }
        run(queue=queue, c=c, **got)
        np.testing.assert_allclose(got["y"].get().ravel(), want["y"], rtol=1e-14)
