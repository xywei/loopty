"""OpenCL exchanges need both a local hand-off and safe reuse of the slots."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from lanky.ledger import Status
from lanky.prelude import Real
from loopy.schedule import Barrier

from loopty import Arr, Fin, IllegalCast, Schedule, kernel, program
from loopty.cooperative import _verify_order
from loopty.executor import emit_code
from loopty.storage import UnsupportedStoragePlan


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
        barrier = [fact for fact in plan.facts() if fact.kind == "local-barriers"][-1]
        assert barrier.status is Status.DECIDED
        assert barrier.id in order.rests_on
        assert any(
            "on one work group" in part.label
            for part in order.term.lean_obligation().parts
        )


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
    for schedule in (plan, plan.on_groups(reverse_rows.fill.i)):
        run = schedule.compiled(queue)
        for n in (1, 5, 19):
            x = np.arange(n * 8, dtype=np.float64).reshape(n, 8)
            y = ca.empty(queue, x.shape, x.dtype)
            run(x=ca.to_device(queue, x), y=y)
            np.testing.assert_array_equal(y.get(), x[:, ::-1] * 2)
