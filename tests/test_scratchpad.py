"""The same local slot is shared within a group and independent across groups."""

from dataclasses import replace

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import IllegalCast, Schedule
from loopty.backends.executor import emit_code
from loopty.schedule.storage import UnsupportedStoragePlan
from loopty.verify.backend_evidence import InvalidStorageEvidence
from test_movement import scale as k


def staged(*, row=False, registers=None):
    s = Schedule(k, target="opencl")
    axes = (k.i, k.t)
    p = s.storage(s.part(k.y.read(k.x), over=axes))
    src = p.stage(name="input", memory="global")
    p.stage(
        name="cache",
        source=src,
        memory="local",
        at=(k.i,) if row else axes,
        registers=registers,
        placement=None if row else lambda i, t: t % 8,
    )
    return s.materialize(p)


def mapped():
    return staged().split(k.t, 8).on_items(k.t.inner).on_groups(k.i)


def test_scratchpad_evidence_and_groups():
    windowed = staged()
    assert windowed.windows["cache"].scratchpad
    assert not windowed.windows["cache"].private
    (fact,) = windowed.storage_facts()
    assert fact.status is Status.DECIDED
    cp = fact.term.checkpoint
    with pytest.raises(InvalidStorageEvidence):
        cp.result.evidence.verify(
            replace(cp.request, scratchpad=False), cp.result.kernel
        )
    code = emit_code(mapped())
    assert "__local double cache_window[8]" in code
    assert "cache_window[lid(0)]" in code
    with pytest.raises(UnsupportedStoragePlan, match="requires OpenCL"):
        windowed.retarget("c")


def test_local_ownership_and_capacity():
    windowed = staged()
    with pytest.raises(UnsupportedStoragePlan, match="writer"):
        windowed.on_items(k.j)
    with pytest.raises(IllegalCast, match="scratchpad"):
        windowed.split(k.t, 16).on_items(k.t.inner)
    with pytest.raises(UnsupportedStoragePlan, match="shift registers"):
        staged(registers=True)
    built, reason = staged(row=True).buildable
    assert not built and "local storage needs a finite" in reason


def test_opencl_scratchpad_tails():
    cl = pytest.importorskip("pyopencl")
    import pyopencl.array as ca

    q = cl.CommandQueue(cl.create_some_context(interactive=False))
    run = mapped().compiled(q)
    for n in (7, 8, 9, 17):
        x = np.arange(3 * n, dtype=float).reshape(3, n)
        w = np.array([1.0, -1.5])
        y = ca.empty(q, (3, n, 2), dtype=np.float64)
        run(x=ca.to_device(q, x), w=ca.to_device(q, w), y=y)
        np.testing.assert_array_equal(y.get(), x[:, :, None] * w)
