"""tile partition. Partition a dataset and return a summary for each sensor.

Run python tile_partition.py with Loopty, NumPy, Lanky and a C compiler.
Use --ssh lab to replace the local child with a configured worker.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.stdlib.partitions import TileProgram, blocks
from loopty.stdlib.workers import Worker


# 1. Five vibration sensors record seven samples each. Each sensor reads
# 8 when at rest. Subtract that offset before computing signal energy.
@kernel
def center(raw: Arr[Fin[m], Fin[n], Real], signal: Arr[Fin[m], Fin[n], Real]):
    for i, j in signal.dom:
        signal[i, j] = raw[i, j] - 8


@kernel
def energy(signal: Arr[Fin[m], Fin[n], Real], total: Arr[Fin[m], Real]):
    for i in total.dom:
        total[i] = reduce_sum(signal[i, j] * signal[i, j] for j in signal.dom[i])


# 2. Each worker compiles both kernels. The output of center is the input
# of energy. Only one partial sum per sensor goes back to the coordinator.
program = TileProgram(center, energy)
BLOCK = (3, 4)


def walkthrough():
    # Show the coordinates inside one block. For sensor 4, sample 6,
    # the row group and column group are both 1. The local indices
    # are 4 - 3*1 = 1 and 6 - 4*1 = 2. No extra samples are needed.
    schedule = Schedule(center).split(center.i, 3).split(center.j, 4)
    for i, j in ((4, 6), (0, 3), (0, 4)):
        yield schedule.explain(point={"i": i, "j": j}, sizes={"m": 5, "n": 7})


def check(host=None):
    raw = np.arange(35.0).reshape(5, 7) % 16
    print("Blocks in dispatch order", list(blocks(raw.shape, BLOCK)))

    # 3. The first block of each row group runs here. The next runs
    # on the peer. When both replies arrive, add their partial sums
    # in column order. Then repeat for the remaining two sensors.
    with Worker(__file__, host=host).connect() as peer:
        actual = program.run(raw, block=BLOCK, workers=(None, peer), reassociate=True)
        print(
            "Peer array bytes sent and returned", peer.sent_bytes, peer.received_bytes
        )

    # 4. The two column intervals cover every sample exactly once.
    # Reparenthesizing a floating-point sum can change rounding. Here
    # every term is an integer between 0 and 64. No intermediate sum
    # exceeds 7*64, so double precision represents every value exactly.
    expected = np.sum((raw - 8) ** 2, axis=1)
    np.testing.assert_array_equal(actual, expected)
    print("Energy per sensor", actual)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--ssh")
    args = cli.parse_args()
    if args.worker:
        program.serve(__file__)
    else:
        check(args.ssh)
