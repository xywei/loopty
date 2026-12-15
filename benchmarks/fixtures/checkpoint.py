"""Recover a diffusion simulation after losing a worker.

python checkpoint.py               # two successive local subprocesses
python checkpoint.py --ssh lab     # two successive sessions on a trusted worker

Use Loopty, Lanky, NumPy and a C compiler on each machine.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.checkpoints import Checkpoint
from loopty.stdlib.workers import Worker, serve


# 1. Simulate dye spreading through a line of compartments.
# Each compartment sends a quarter of its dye in each direction.
# Outside the line is an open drain. Both ends stay at zero.
@kernel
def spread(old: Arr[Fin[n], Real], new: Arr[Fin[n], Real]):
    for i in new.dom:
        if i > 0 and i + 1 < new.dom.size:
            new[i] = (old[i - 1] + 2.0 * old[i] + old[i + 1]) / 4.0


def plan():
    # Every update reads the previous row. Separating the rows lets
    # us process four adjacent compartments side by side.
    i = spread.i
    return Schedule(spread).split(i, 4).simd(i.inner)


def native():
    step = plan().compiled()

    def run(old):
        new = np.zeros_like(old)
        step(old=old, new=new)
        return new

    return run


def walkthrough():
    for i in (4, 3, 7):
        yield plan().explain(point={"i": i}, sizes={"n": 9})


def start():
    dye = np.zeros(9)
    dye[4] = 1.0
    return dye


def snapshot(path, initial):
    # Bind the restart file to these inputs and this program version.
    # Applications with additional parameters must include those too.
    key = sha256(Path(__file__).read_bytes())
    key.update(initial.tobytes())
    return Checkpoint(path, key.hexdigest())


def advance(peer, saved, *, fail=False):
    # 2. The coordinator owns the restart file. Even a fresh process
    # can restore the last published row and rebuild its local handle.
    done, state = saved.restore(like=start())
    print("Starting at step", done)
    handle = peer.put(state)
    while done < 10:
        group = min(4, 10 - done)
        if fail and done == 4:
            # Simulate a missing reply after two more updates. Discard
            # the entire connection and its state. No checkpoint at 6.
            peer.apply("run", handle, repeat=2)
            raise ConnectionError("simulated disconnect after step 6")
        peer.apply("run", handle, repeat=group)
        done += group
        state = peer.get(handle)
        saved.save(done, state)
    peer.release(handle)
    return state


def check(host=None):
    initial = start()
    worker = Worker(__file__, host=host)
    with TemporaryDirectory() as folder:
        saved = snapshot(Path(folder) / "dye", initial)
        saved.save(0, initial)
        try:
            with worker.connect() as first:
                advance(first, saved, fail=True)
        except (ConnectionError, TimeoutError) as error:
            print(error)
            # 3. Rejoin once. This session has no access to the old
            # handle. It recomputes steps 5 and 6 from the saved row.
            with worker.connect() as second:
                result = advance(second, saved)
        else:
            raise AssertionError("expected a disconnect")

        # By induction on completed steps, deterministic replay from
        # any intact snapshot gives the same row as continuous execution.
        # Dyadic fractions at this small depth fit exactly in FP64.
        expected = initial.copy()
        for _ in range(10):
            expected[1:-1] = (expected[:-2] + 2 * expected[1:-1] + expected[2:]) / 4
        np.testing.assert_array_equal(result, expected)
        print("Final dye", result)
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        serve(__file__, {"run": native()})
    else:
        check(args.ssh)
