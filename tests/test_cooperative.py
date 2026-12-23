"""OpenCL exchanges need both a local hand-off and safe reuse of the slots."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real
from loopy.schedule import Barrier

from loopty import Arr, Fin, IllegalCast, Schedule, kernel, program
from loopty.backends.executor import emit_code
from loopty.schedule.storage import UnsupportedStoragePlan
from loopty.stdlib.transforms import compose
from loopty.verify import cooperative
from loopty.verify.cooperative import _verify_order


@kernel
def fill(
    x: Arr[Fin[n], Fin[8], Real],  # noqa: F821
    buf: Arr[Fin[n], Fin[8], Real],  # noqa: F821
):
    for i, j in x.dom:
        buf[i, j] = x[i, j] * 2


@kernel
def consume(
    buf: Arr[Fin[n], Fin[8], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[8], Real],  # noqa: F821
):
    for i, t in y.dom:
        y[i, t] = buf[i, 7 - t]


@program
def reverse_rows(x, y):
    buf = Arr.zeros_like(x)
    fill(x, buf)
    consume(buf, y)


def shared(memory="local"):
    k = reverse_rows
    s = Schedule(k, target="opencl").fuse(k.fill.i, k.consume.i)
    return s.contract(k.buf, lambda i, j: j, memory=memory)


def mapped():
    k = reverse_rows
    return shared().tag({k.fill.j: "l.0", k.consume.t: "l.0"})


def test_cross_lane_barriers_and_evidence():
    k = reverse_rows
    sequential = mapped()
    for plan, count in (
        (sequential, 2),
        (sequential.on_groups(k.fill.i), 1),
        (sequential.assume(k.n >= 2), 2),
    ):
        code = emit_code(plan)
        assert "__local double buf_window[8]" in code
        assert code.count("barrier(CLK_LOCAL_MEM_FENCE)") == count
        assert code.count("__kernel void") == 1
        order = [fact for fact in plan.facts() if fact.kind == "monotone"][-1]
        barriers = [fact for fact in plan.facts() if fact.kind == "local-barriers"]
        assert all(f.status is Status.DECIDED for f in barriers)
        assumptions = [fact for fact in plan.facts() if fact.kind == "assumption"]
        if assumptions:
            assert barriers[-1].rests_on == (assumptions[0].id,)
            assert barriers[-2].id in order.rests_on
        else:
            assert barriers[-1].id in order.rests_on
        assert any(
            "on one work group" in part.label
            for part in order.term.lean_obligation().parts
        )


def blocked(plan):
    i = reverse_rows.fill.i
    return compose(lambda s: s.split(i, 4), lambda s: s.on_groups(i.outer))(plan)


def test_exchange_composes_and_replays():
    k = reverse_rows
    lanes = {k.fill.j: "l.0", k.consume.t: "l.0"}
    after = blocked(mapped().assume(k.n >= 2))
    before = blocked(shared().assume(k.n >= 2)).tag(lanes)
    for plan in (after, before, Schedule(after)):
        # The last, possibly short, block still needs reuse protection.
        assert emit_code(plan).count("barrier(CLK_LOCAL_MEM_FENCE)") == 2
        facts = plan.facts()
        fence = [f for f in facts if f.kind == "local-barriers"][-1]
        order = [f for f in facts if f.kind == "monotone"][-1]
        assert fence.id in order.rests_on
        assert fence.rests_on == tuple(f.id for f in facts if f.kind == "assumption")


def test_later_steps_reject_missing_backend_fence(monkeypatch):
    plan = mapped()
    linearize = cooperative._linearized

    def without_fence(kernel):
        unit = linearize(kernel)
        entry = unit.default_entrypoint
        order = tuple(x for x in entry.linearization if not isinstance(x, Barrier))
        return unit.with_kernel(entry.copy(linearization=order))

    monkeypatch.setattr(cooperative, "_linearized", without_fence)
    for transform in (
        blocked,
        lambda s: s.assume(reverse_rows.n >= 2),
        lambda s: s.on_groups(reverse_rows.fill.i),
        Schedule,
    ):
        with pytest.raises(UnsupportedStoragePlan, match="local memory fence"):
            transform(plan)
    assert emit_code(plan).count("barrier(CLK_LOCAL_MEM_FENCE)") == 2


def test_exchange_rejects_stale_lowering():
    plan = mapped()
    order = plan.kernel.default_entrypoint.linearization
    if isinstance(order, list):
        # Restore Loopy's shared cache entry even on a failed assertion.
        saved = order[:]
        try:
            order[:] = [item for item in order if not isinstance(item, Barrier)]
            with pytest.raises(UnsupportedStoragePlan, match="stale scratchpad"):
                emit_code(plan)
        finally:
            order[:] = saved
    changed = plan._clone()
    changed._code = shared()._code
    with pytest.raises(UnsupportedStoragePlan, match="stale scratchpad"):
        emit_code(changed)
    changed = plan._clone()
    changed._hoisted = (changed._code, changed._code)
    with pytest.raises(UnsupportedStoragePlan, match="stale scratchpad"):
        emit_code(changed)


def test_fences_fail_closed():
    entry = mapped().kernel.default_entrypoint
    items = list(entry.linearization)
    barriers = [i for i, item in enumerate(items) if isinstance(item, Barrier)]
    assert len(barriers) == 2
    for i in barriers:
        for change in ([], [replace(items[i], mem_kind="global")]):
            altered = items[:i] + change + items[i + 1 :]
            with pytest.raises(UnsupportedStoragePlan, match="local memory fence"):
                _verify_order(altered, ["i"], "fill_S0", "consume_S0")


def test_groups_cannot_exchange_and_private_storage_is_not_shared():
    k = reverse_rows
    with pytest.raises(IllegalCast):
        shared().tag({k.fill.j: "g.0", k.consume.t: "g.0"})
    with pytest.raises(IllegalCast):
        shared("private").tag({k.fill.j: "l.0", k.consume.t: "l.0"})


def test_opencl_exchange_and_reuse():
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as ca

    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    plan = mapped()
    for schedule in (plan, plan.on_groups(reverse_rows.fill.i), blocked(plan)):
        run = schedule.compiled(queue)
        for n in (1, 5, 19):
            x = np.arange(n * 8, dtype=np.float64).reshape(n, 8)
            y = ca.empty(queue, x.shape, x.dtype)
            run(x=ca.to_device(queue, x), y=y)
            np.testing.assert_array_equal(y.get(), x[:, ::-1] * 2)
