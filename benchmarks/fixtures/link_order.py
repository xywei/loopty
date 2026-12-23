"""Share a single uplink between two weather stations.

Run python link_order.py with Loopty, Lanky, NumPy and a C compiler.
All times and rates are illustrative. No network is used.
"""

# ruff: noqa: F821
from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.instructions import Group
from loopty.stdlib.batches import Batch, Link
from loopty.stdlib.timing import critical_path


# 1. Each station reports average rainfall per hour over a 15-minute
# interval. Multiply by a quarter of an hour to get millimeters.
@kernel
def rain(rate: Arr[Fin[n], Real], depth: Arr[Fin[n], Real]):
    for i in depth.dom:
        depth[i] = rate[i] * 0.25


def plan():
    # Groups of four readings can be evaluated side by side. Each
    # reading writes one output without inspecting the neighboring ones.
    i = rain.i
    return Schedule(rain).split(i, 4).simd(i.inner)


def assignment(n):
    return Batch(Group("stations", ("north", "south")), (0, n // 2, n))


def walkthrough():
    for i in (4, 3, 0):
        yield plan().explain(point={"i": i}, sizes={"n": 5})


def timelines():
    yield "Two workers", assignment(10).protocol()


def estimate():
    # 2. Each worker gets 4 MB of FP64 input from the same 1 MB/s uplink.
    # Replies travel on independent links and take one second each.
    # The slower worker needs seven seconds to compute, the other three.
    batch = assignment(1_000_000)
    protocol = batch.protocol()
    uplink = Link(latency=0, bandwidth=1_000_000)
    costs, sends = {}, []
    for event in protocol.plan.events:
        if event.name.endswith("/send"):
            sends.append(event.name)
            costs[event.name] = uplink.seconds(500_000 * 8)
        elif event.name.endswith("/run"):
            costs[event.name] = {"north": 3, "south": 7}[event.agent]
        elif event.name.endswith("/return"):
            costs[event.name] = 1

    # 3. The first calculation assumes two separate uplinks. In both
    # alternatives one upload must finish before the other starts.
    # Ordering the uploads does not prevent computation during a transfer.
    return {
        "independent": critical_path(protocol, costs),
        "north first": critical_path(protocol, costs, serialize=[sends]),
        "south first": critical_path(protocol, costs, serialize=[sends[::-1]]),
    }


def check():
    # Check the math on two tiny batches. The timing order changes only
    # when data is available, never which reading a worker receives.
    x = np.arange(10.0)
    result = np.full_like(x, np.nan)
    call = plan().compiled()
    for span in assignment(10).active.values():
        call(rate=x[span], depth=result[span])
    np.testing.assert_array_equal(result, x / 4)
    for order, timing in estimate().items():
        print(order, timing.seconds, "seconds", timing.path)


if __name__ == "__main__":
    check()
