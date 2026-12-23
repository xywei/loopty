"""stencil halo. Exchange temperatures automatically.

Run python stencil_halo.py with Loopty, Lanky, NumPy and a C compiler.
Add --ssh lab to use a configured worker instead of a local process.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.instructions import Group
from loopty.stdlib.distributed import advance, serve_kernel
from loopty.stdlib.placement import strips
from loopty.stdlib.workers import Worker


# 1. Two rods, one per column, touch a cold bath at both ends. Each
# interior point keeps half its heat and takes a quarter from each
# neighbor. A fresh output begins at zero, so both ends stay cold.
@kernel
def diffuse(
    old: Arr[Fin[n], Fin[rods], Real],
    new: Arr[Fin[n], Fin[rods], Real],
):
    for i, j in new.dom:
        if i > 0 and i + 1 < new.dom.size:
            new[i, j] = (old[i - 1, j] + 2 * old[i, j] + old[i + 1, j]) / 4


# 2. Split after position 5. The two workers each own part of both rods.
# Inspect the symbolic access maps. Neither neighbor nor direction of
# transfer is specified by the user. Each copy comes from an actual read.
CUTS = (0, 6, 11)


def inspect():
    return strips(
        Schedule(diffuse),
        at=diffuse.i,
        sizes={"n": 11, "rods": 2},
        group=Group("rods", ("desk", "lab")),
        cuts=CUTS,
        owners={diffuse.old: 0},
    )


def implementation():
    return {
        f"{move.source.name} to {move.destination.name}": str(move.cells)
        for part in inspect().work
        for move in part.copies
    }


def walkthrough():
    for i in (5, 6, 9):
        yield (
            Schedule(diffuse)
            .split(diffuse.i, 6)
            .explain(point={"i": i, "j": 0}, sizes={"n": 11, "rods": 2})
        )


# 3. A pulse starts on opposite sides of the boundary on the two rods.
# The lab keeps positions 6 through 10. Before each update it receives
# row 5 and supplies row 6 to the desk. Both old rows stay available
# until both participants finish. No new value is read a step early.
def check(host=None):
    x = np.zeros((11, 2))
    x[5, 0], x[6, 1] = 1.0, 2.0
    print(implementation())
    steps = 8
    with Worker(__file__, host=host).connect() as lab:
        y = advance(diffuse, x, workers=(None, lab), steps=steps, cuts=CUTS)
        print("Array bytes sent and returned", lab.sent_bytes, lab.received_bytes)

    # 4. One whole-array update reads the same values as both translated
    # local updates. Starting with identical temperatures, induction gives
    # the same result every step. Check all values against NumPy as well.
    expected = x.copy()
    for _ in range(steps):
        expected[1:-1] = (expected[:-2] + 2 * expected[1:-1] + expected[2:]) / 4
    np.testing.assert_array_equal(y, expected)
    print("Temperatures beside the cut", y[5:7])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--ssh")
    args = parser.parse_args()
    if args.worker:
        serve_kernel(__file__, diffuse)
    else:
        check(args.ssh)
