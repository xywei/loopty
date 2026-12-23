"""Estimate the risk of missing a sensor processing deadline.

Run python deadline_risk.py with Loopty, Lanky, NumPy and a C compiler.
The twenty scenarios are synthetic, not measurements or a forecast.
"""

# ruff: noqa: F821
from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.instructions import Group
from loopty.stdlib.batches import Batch
from loopty.stdlib.calibration import Timings
from loopty.stdlib.timing import critical_path


# 1. A line of position sensors is recalibrated every ten seconds.
# The reference mark is at count 100. One count is 0.5 mm.
@kernel
def position(count: Arr[Fin[n], Real], mm: Arr[Fin[n], Real]):
    for i in mm.dom:
        mm[i] = (count[i] - 100.0) * 0.5


def plan():
    # The adjustment reads exactly one count per output. We can
    # divide at any sensor and process four at a time on each CPU.
    return Schedule(position).split(position.i, 4).simd(position.i.inner)


def assignment():
    return Batch(Group("line", ("a", "b")), (0, 5, 10))


def walkthrough():
    for i in (4, 3, 0):
        yield plan().explain(point={"i": i}, sizes={"n": 5})


def timelines():
    yield "Wait for both halves", assignment().protocol()


def trials():
    # 2. Each pair holds elapsed seconds for the two halves IN THE SAME
    # run, including transfers. The workers use independent connections.
    # A late return from either worker delays the whole result.
    observed = [(6, 7)] * 16 + [(14, 7)] * 2 + [(6, 14)] * 2
    protocol = assignment().protocol()
    compute = [e.name for e in protocol.plan.events if e.name.endswith("/run")]
    elapsed = []
    for pair in observed:
        # Charge the whole service time to one event per worker. Adding
        # another upload or download estimate would double-count it.
        durations = dict(zip(compute, pair, strict=True))
        elapsed.append(critical_path(protocol, durations).seconds)
    return Timings("two workers", tuple(elapsed)), Timings("local", (9,) * 20)


def check():
    # 3. Verify that the implementations being compared calculate the
    # same result. Only their elapsed times are allowed to differ.
    x = np.arange(95.0, 105.0)
    call = plan().compiled()
    for spans in [(slice(0, 10),), assignment().active.values()]:
        y = np.full_like(x, np.nan)
        for part in spans:
            call(count=x[part], mm=y[part])
        np.testing.assert_array_equal(y, (x - 100) / 2)
    for times in trials():
        print(
            times.plan,
            "median rank",
            times.quantile(0.5),
            "95th percentile",
            times.quantile(0.95),
            "fraction late",
            times.miss_rate(10),
        )


if __name__ == "__main__":
    check()
