"""One checked source term can have one or more device launches."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from examples.fusion import burgers_rhs as p
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.launches import launch_plan


@kernel
def chain(
    x: Arr[Fin[n], Real],  # noqa: F821
    a: Arr[Fin[n], Real],  # noqa: F821
    b: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in x.dom:
        a[i] = x[i] + 1
    for j in a.dom:
        b[j] = a[j] * 2
    for t in b.dom:
        y[t] = b[t] - 1


def test_cut_call():
    source = Schedule(p, target="opencl")
    one = launch_plan(source)
    two = launch_plan(source, after=p.flux)
    assert len(one.launches) == len(launch_plan(Schedule(p)).launches) == 1
    assert len(two.launches) == two.code.count("__kernel void") == 2
    assert (
        tuple(i for step in two.launches for i in step.instructions)
        == one.launches[0].instructions
    )
    assert launch_plan(source).code == one.code
    assert not source.history


def test_cut_kernel_and_refuse_bad_cuts():
    s = Schedule(chain, target="opencl")
    three = launch_plan(s, after=(chain.a, chain.b))
    assert len(three.launches) == three.code.count("__kernel void") == 3
    assert len({step.name for step in three.launches}) == 3
    for bad in (chain.y, chain.x, (chain.b, chain.a)):
        with pytest.raises(ValueError, match="nonempty"):
            launch_plan(s, after=bad)
    with pytest.raises(ValueError, match="original OpenCL"):
        launch_plan(Schedule(chain), after=chain.a)
    with pytest.raises(ValueError, match="original OpenCL"):
        launch_plan(s.split(chain.i, 4), after=chain.a)


def test_launch_plan_cannot_rebind_its_schedule_or_inspection():
    from loopty.pipeline.execution import ExecutionPlan
    from loopty.stdlib.execution import call_event, host

    source = Schedule(chain)
    plan = launch_plan(source)
    transformed = source.split(chain.i, 4)
    other = launch_plan(transformed)
    event = call_event("chain", "host", source)
    for stale in (
        replace(plan, schedule=transformed),
        replace(plan, _unit=other._unit),
        replace(plan, launches=other.launches),
        replace(plan, code=other.code),
    ):
        with pytest.raises(ValueError, match="stale launch plan"):
            call_event("chain", "host", stale)
        with pytest.raises(ValueError, match="stale launch plan"):
            stale.compiled()
        with pytest.raises(ValueError, match="stale launch plan"):
            ExecutionPlan((event,)).lower(host({"chain": stale}))
    assert call_event("chain", "host", plan) == event


def test_run_opencl_launches():
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as ca

    q = cl.CommandQueue(cl.create_some_context(interactive=False))
    plan = launch_plan(Schedule(p, target="opencl"), after=p.flux)
    run = plan.compiled(q)
    for n in (1, 2, 7, 129):
        u = np.arange(n, dtype=float)
        rhs = ca.to_device(q, np.zeros(n))
        run(u=ca.to_device(q, u), rhs=rhs)
        expected = np.zeros(n)
        expected[1:-1] = -(u[2:] ** 2 - u[:-2] ** 2) * 0.25
        np.testing.assert_array_equal(rhs.get(), expected)

    steps = launch_plan(Schedule(chain, target="opencl"), after=(chain.a, chain.b))
    x = np.arange(19, dtype=float)
    buffers = [ca.empty(q, x.shape, x.dtype) for _ in range(3)]
    steps.compiled(q)(x=ca.to_device(q, x), a=buffers[0], b=buffers[1], y=buffers[2])
    np.testing.assert_array_equal(buffers[2].get(), (x + 1) * 2 - 1)


def test_a_phase_has_the_arrays_of_its_conditions() -> None:
    """An array that only a condition reads was no argument of its phase."""

    @kernel
    def marks(
        x: Arr[Fin[n], Real],  # noqa: F821
        t: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for i in t.dom:
            t[i] = 2 * x[i]
        for i in y.dom:
            if t[i] > 4:
                y[i] = 1

    plan = launch_plan(
        Schedule(marks, target="opencl"), after=marks.t, schedules=[None, None]
    )
    assert [name for name, _typ in plan.phase_schedules[1].term.params] == ["t", "y"]
