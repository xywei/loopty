"""resident batch. Run python resident_batch.py, optionally with --ssh lab.

The worker runs this same script using its local Loopty and C compiler.
Its temperature array lives until release or the end of the connection.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.workers import Worker, serve


# 1. A heated rod cools at both ends. Each interior point takes a quarter
# of each neighbor and half its previous value. Endpoints stay at zero.
@kernel
def diffuse(old: Arr[Fin[n], Real], new: Arr[Fin[n], Real]):
    for i in new.dom:
        if i > 0 and i + 1 < new.dom.size:
            new[i] = (old[i - 1] + 2.0 * old[i] + old[i + 1]) * 0.25


def plan():
    # Each point reads only the previous step and writes a distinct
    # destination. Split into groups of eight to expose adjacent points.
    i = diffuse.i
    return Schedule(diffuse).split(i, 8).simd(i.inner)


def native():
    step = plan().compiled()

    def advance(old):
        new = np.zeros_like(old)
        step(old=old, new=new)
        return new

    return advance


# 2. Send the initial state once. Each update consumes the previous
# result on that worker. By induction the state after k iterations is
# the same as k individual calls with the same native kernel.
def evolve(worker, initial, steps):
    state = worker.put(initial)
    worker.apply("advance", state, repeat=steps)
    result = worker.get(state)
    worker.release(state)
    return result


def check(host=None):
    n, steps = 1025, 100
    initial = np.zeros(n)
    initial[n // 2] = 1.0
    with Worker(__file__, host=host).connect() as w:
        result = evolve(w, initial, steps)
        actual = w.sent_bytes + w.received_bytes
        assert actual == initial.nbytes * 2
        print("Array bytes", actual, "vs", 2 * steps * initial.nbytes)

    # 3. Independently evaluate every update with NumPy. The slice
    # expression creates a complete next row before overwriting old data.
    ref = initial.copy()
    for _ in range(steps):
        ref[1:-1] = (ref[:-2] + 2 * ref[1:-1] + ref[2:]) / 4
    np.testing.assert_allclose(result, ref, rtol=1e-13, atol=1e-15)
    print("Center after 100 updates", result[n // 2])


def walkthrough():
    for i in (8, 7, 17):
        yield plan().explain(point={"i": i}, sizes={"n": 19})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        serve(__file__, {"advance": native()})
    else:
        check(args.ssh)
