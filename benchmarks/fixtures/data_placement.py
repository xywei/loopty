"""Place recorded data before changing which worker processes it.

Run python data_placement.py with Loopty, Lanky, NumPy and a C compiler.
The two workers are simulated locally.
"""

# ruff: noqa: F821
from __future__ import annotations

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.instructions import Group
from loopty.stdlib.batches import Batch
from loopty.stdlib.placement import redistribute
from loopty.stdlib.topology import Topology


# 1. A detector measures each sample twice. Keep the mean.
@kernel
def average(pair: Arr[Fin[n], Fin[2], Real], signal: Arr[Fin[n], Real]):
    for i in signal.dom:
        signal[i] = (pair[i, 0] + pair[i, 1]) * 0.5


# Each row has two independent measurements. No row reads another.
# SIMD invites the CPU to process several rows in one instruction.
def plan():
    return Schedule(average).simd(average.i)


TEAM = Group("lab", ("west", "east"))
BEFORE = Batch(TEAM, (0, 6, 10))
AFTER = Batch(TEAM, (0, 4, 10))


def move():
    # 2. East has spare compute. Give it rows 4 and 5 from west.
    # Only this direction of communication is available. Each worker
    # can hold six raw pairs while the handoff is in progress.
    return redistribute(
        BEFORE,
        AFTER,
        bytes_per_row=16,
        topology=Topology(TEAM, frozenset({("west", "east")})),
        capacities={"west": 96, "east": 96},
    )


def walkthrough():
    for i in (4, 5, 6):
        yield plan().explain(point={"i": i}, sizes={"n": 10})


def timelines():
    yield "Send only changed rows", move().protocol()


def check():
    # 3. Simulate a separate raw array on each worker. Each destination
    # keeps its local overlap as a view and receives missing rows.
    original = np.arange(20.0, dtype=np.float64).reshape(10, 2)
    local = {m: original[s].copy() for m, s in BEFORE.active.items()}
    pieces = []
    for m, new in AFTER.active.items():
        old = BEFORE.active[m]
        a, b = max(old.start, new.start), min(old.stop, new.stop)
        if a < b:
            pieces.append((m, slice(a, b), local[m][a - old.start : b - old.start]))
    proposal = move()
    for packet in proposal.copies:
        first = BEFORE.active[packet.source].start
        span = packet.rows
        values = local[packet.source][span.start - first : span.stop - first].copy()
        assert values.nbytes == packet.nbytes
        pieces.append((packet.destination, span, values))

    # No concatenation on the receiving worker. Translate global row i
    # to local position i-start in BOTH the read and the write. The row
    # number never enters the formula, so every result is preserved.
    call = plan().compiled()
    result = np.full(10, np.nan)
    written = np.zeros(10, dtype=int)
    for m, span, values in pieces:
        owned = AFTER.active[m]
        assert owned.start <= span.start < span.stop <= owned.stop
        call(pair=values, signal=result[span])
        written[span] += 1
    np.testing.assert_array_equal(written, np.ones(10))
    np.testing.assert_array_equal(result, original.mean(axis=1))
    print("Bytes transferred", sum(c.nbytes for c in proposal.copies))
    print("Peak raw bytes per worker", dict(proposal.peak_bytes))
    print("Signal", result)


if __name__ == "__main__":
    check()
