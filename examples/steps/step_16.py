"""Step 16. Run python step_16.py with Loopty, Lanky, NumPy and a C compiler."""

from __future__ import annotations

import numpy as np
from lanky.ledger import Status
from lanky.prelude import Real

from loopty import Arr, Fin, IllegalCast, IslOracle, Schedule, kernel, layout

# 1. A row is a snapshot of a rod. Save all eight snapshots so that we
# can later plot the history of any sensor. The ends stay at zero.
STEPS = 8


@kernel
def heat(u: Arr[Fin[STEPS], Fin[n], Real]):  # noqa: F821
    for t in u.dom:
        row = u.dom[t]
        for i in row:
            if t + 1 < STEPS and i > 0 and i + 1 < row.size:
                u[t + 1, i] = (u[t, i - 1] + 2 * u[t, i] + u[t, i + 1]) / 4


# 2. Each block should compute up to two time updates and four positions.
# A plain rectangle visits (t=1, i=3) before (t=0, i=4). But the former
# needs u[1, 4] from the latter. Return the checker's actual witness.
def unsafe():
    try:
        Schedule(heat, sizes={"n": 9}).tile(heat.t, heat.i, 2, 4)
    except IllegalCast as error:
        return str(error)
    raise AssertionError("expected a dependency violation")


def wave():
    # Move row t right by t places on the scheduling diagram. From one
    # update to the next, i changes by -1, 0 or 1. The new coordinate
    # i+t changes by 0, 1 or 2. No update needs a later block anymore.
    # This changes the order of work. Array addresses are unchanged.
    t, i = heat.t, heat.i
    return Schedule(heat).skew(i, by=t).tile(t, i, 2, 4)


# 3. The plotting tool expects all times for sensor 0, then sensor 1,
# etc. Describe the output addresses separately from the visit order.
@layout
def slot(t: Fin[STEPS], i: Fin[n]) -> Fin[n * STEPS]:  # noqa: F821
    return STEPS * i + t


@kernel
def pack(
    u: Arr[Fin[STEPS], Fin[n], Real],  # noqa: F821
    series: Arr[Fin[n * STEPS], Real],  # noqa: F821
):
    for t, i in u.dom:
        series[slot(t, i)] = u[t, i]


def walkthrough():
    for t, i in [(1, 3), (0, 4), (6, 7)]:
        yield wave().explain(point={"t": t, "i": i}, sizes={"n": 9})


def check():
    print("Rejected rectangle", unsafe())
    # 4. Check bounds, unique slots and full coverage symbolically.
    # N0 names the fastest varying index. The time index comes first.
    oracle = IslOracle()
    for fact in (*slot.facts(), *slot.same_as("N0,N1").facts()):
        assert oracle.establish(fact).status is Status.DECIDED
    (wrong,) = slot.same_as("N1,N0").facts()
    assert oracle.establish(wrong).status is Status.REFUTED

    # 5. Check both compiled kernels against a separate NumPy calculation.
    # Nine points produce incomplete tiles at the edge.
    u = np.zeros((STEPS, 9))
    u[0, 4] = 1
    expected = u.copy()
    for t in range(STEPS - 1):
        row = expected[t]
        expected[t + 1, 1:-1] = (row[:-2] + 2 * row[1:-1] + row[2:]) / 4
    wave().compiled()(u=u)
    np.testing.assert_array_equal(u, expected)
    series = np.full(u.size, np.nan)
    Schedule(pack).compiled()(u=u, series=series)
    np.testing.assert_array_equal(series, expected.T.ravel())
    print("Center sensor", series[4 * STEPS : 5 * STEPS])


if __name__ == "__main__":
    check()
