"""row partition. Distribute a kernel with one extra keyword.

Run python row_partition.py with Loopty, Lanky, NumPy and a C compiler.
Add --ssh lab to use a configured worker instead of a local process.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.distributed import serve_kernel
from loopty.stdlib.execution import evaluate
from loopty.stdlib.workers import Worker


# 1. Each apartment has a meter. Take readings before and after a day.
# A row is a floor, a column is an apartment on that floor.
@kernel
def usage(
    start: Arr[Fin[floors], Fin[homes], Real],
    end: Arr[Fin[floors], Fin[homes], Real],
    used: Arr[Fin[floors], Fin[homes], Real],
):
    for i, j in used.dom:
        used[i, j] = end[i, j] - start[i, j]


def readings():
    start = np.arange(15.0).reshape(5, 3) + 1000
    end = start + np.array([[4, 2, 5], [1, 3, 2], [4, 4, 8], [3, 0, 5], [2, 4, 1]])
    return start, end


# 2. The coordinator (None) gets rows 0,1,2. The other worker gets
# rows 3,4. That worker labels floor 3 as its own row 0, but subtracts
# the same two readings. Neither the formula nor its bounds change
# for any assigned cell. Loopty checks these conditions before dispatch.
def check(host=None):
    start, end = readings()
    here = evaluate(usage, start=start, end=end)
    with Worker(__file__, host=host).connect() as peer:
        team = (None, peer)
        shared = evaluate(usage, workers=team, start=start, end=end)
        print("Array bytes sent and returned", peer.sent_bytes, peer.received_bytes)
    # All readings are small whole numbers, exact in double precision.
    np.testing.assert_array_equal(here, end - start)
    np.testing.assert_array_equal(shared, here)
    print(shared)


def walkthrough():
    # Draw the same row partition as a loop split. The last group is
    # short. The distributed call derives the slice bounds automatically.
    for row in (3, 2, 4):
        yield (
            Schedule(usage)
            .split(usage.i, 3)
            .explain(point={"i": row, "j": 1}, sizes={"floors": 5, "homes": 3})
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        # 3. Register just the typed kernel. The worker adapter uses it
        # to construct and compile the native implementation locally.
        serve_kernel(__file__, usage)
    else:
        check(args.ssh)
