from dataclasses import replace

import numpy as np
import pytest
from examples.execution.mixed import bindings, broken, plan, schedule, square

from loopty.pipeline.execution import ExecutionPlan
from loopty.pipeline.launches import launch_plan


def test_reassignment_makes_handoff_redundant():
    def colocate(p):
        return replace(p, events=tuple(replace(e, agent="worker") for e in p.events))

    def remove(p):
        return replace(p, syncs=())

    serial = plan.transform(colocate, remove)
    assert serial.check().ok
    assert plan.syncs and not serial.syncs
    with pytest.raises(ValueError, match="copy -> square on x"):
        plan.transform(remove, colocate)
    with pytest.raises(ValueError, match="copy -> square on x"):
        broken.lower(lambda _: pytest.fail("lowered an invalid plan"))

    def reverse(p):
        return ExecutionPlan(tuple(reversed(p.events)))

    assert reverse(serial).check().ok  # considered as a new source
    with pytest.raises(ValueError, match="copy -> square on x"):
        serial.transform(reverse)
    with pytest.raises(ValueError, match="same effects"):
        serial.transform(lambda p: replace(p, events=p.events[1:]))


def test_host_bindings_and_aliases():
    x = np.arange(13, dtype=float)
    buffers = dict(source=x, x=x.copy(), y=np.empty_like(x), total=np.empty(()))
    for impl in (schedule, launch_plan(schedule.split(square.i, 4))):
        run = plan.lower(bindings(impl))
        run(**buffers)
        assert buffers["total"] == x @ x
        with pytest.raises(ValueError, match="alias"):
            run(**{**buffers, "y": x.view()})
    copy, compute, reduce = plan.events
    stale = ExecutionPlan((copy, replace(compute, reads=()), reduce), plan.syncs)
    with pytest.raises(ValueError, match="effects differ"):
        stale.lower(bindings())


def test_completion():
    from examples.execution.device import opencl, plan

    plan.check().require()
    assert not replace(plan, syncs=()).check().ok
    assert (
        not replace(plan, events=plan.events[:2] + plan.events[3:], syncs=()).check().ok
    )
    pytest.importorskip("pyopencl")
    run = plan.lower(opencl)
    for size in (1, 7, 65):
        x = np.arange(size, dtype=float)
        assert run(x) == x @ x


def test_composition_preserves_both_sources_and_adds_no_implicit_fence():
    copy, square, reduce = (ExecutionPlan((e,)) for e in plan.events)
    assert copy.then(square).check().witness.resource == "x"
    assert copy.then(square, syncs=plan.syncs).then(reduce) == plan
    assert copy.then(square.then(reduce), syncs=plan.syncs) == plan
    worker = square.then(reduce)
    wrong = replace(worker, events=worker.events[::-1])
    assert copy.then(wrong, syncs=plan.syncs).check().witness.resource == "y"
    assert wrong.then(copy).check().witness.resource == "y"
    with pytest.raises(ValueError, match="unique"):
        copy.then(copy).check()
