from dataclasses import replace

import numpy as np
import pytest
from examples.accelerator.mesh import blocking, mesh, queued, simulator, stencil
from examples.execution.exchange import direct, scratchpad

from loopty import Arr
from loopty.pipeline.instructions import Group
from loopty.stdlib.topology import Topology


@pytest.mark.parametrize("shape", [(7, 11), (1, 1), (1, 4), (5, 1), (2, 3)])
def test_mesh(shape):
    target = mesh(*shape)
    rows, columns = shape
    count = (rows - 1) * columns + (columns - 1) * rows
    assert len(target.links) == count
    x = np.arange(rows * columns, dtype=np.float64).reshape(shape)
    x[0, 0] = -0.0
    y = Arr.zeros(shape)
    stencil(Arr.from_numpy(x), y)
    plan = blocking(target.group, shape)
    candidate = plan.transform(lambda _: queued(target.group, shape))
    for variant in (plan, candidate):
        assert len(variant.syncs) == count
        assert variant.lower(simulator(target, x)).tobytes() == np.asarray(y).tobytes()


def test_missing_wire_is_distinct_from_missing_order():
    x = np.arange(77.0).reshape(7, 11)
    target = mesh()
    plan = queued(target.group, x.shape)
    missing = replace(plan, syncs=plan.syncs[1:])
    assert missing.check().witness.reason == "unordered completion"
    no_wait = replace(
        plan, events=tuple(e for e in plan.events if not e.completes), syncs=()
    )
    assert no_wait.check().witness.reason == "missing completion"
    broken = replace(target, links=target.links - {("0,0", "0,1")})
    assert plan.check().ok
    with pytest.raises(ValueError, match="missing direct link 0,0 -> 0,1"):
        plan.lower(simulator(broken, x))
    extra = replace(plan, syncs=plan.syncs * 2)
    with pytest.raises(ValueError, match="unsupported mesh"):
        extra.lower(simulator(target, x))
    with pytest.raises(ValueError, match="FP64"):
        simulator(target, x.astype(np.float32))


def test_direct_links_also_apply_to_exchange():
    row = Group("row", ("a", "b", "c", "d"))
    pairs = Topology(row, frozenset({("a", "b"), ("b", "a"), ("c", "d"), ("d", "c")}))
    direct(row).lower(pairs.require_direct)
    with pytest.raises(ValueError, match="missing direct link"):
        scratchpad(row).lower(pairs.require_direct)
    with pytest.raises(ValueError, match="reaches outside"):
        Topology(row, frozenset({("a", "other")}))
    with pytest.raises(ValueError, match="outside"):
        direct(Group("other", ("a", "e"))).lower(pairs.require_direct)
    with pytest.raises(ValueError, match="participants outside"):
        plan = direct(row)
        expanded = replace(plan.syncs[0], participants=(*row.members, "other"))
        replace(plan, syncs=(expanded, *plan.syncs[1:])).lower(pairs.require_direct)
