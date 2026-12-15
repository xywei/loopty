"""Stream satellite strips while correcting brightness.

python strip_stream.py             # simulate the link with a local function
python strip_stream.py --ssh lab   # lab is a trusted SSH alias, see ssh call
Install Loopty, NumPy, Lanky and a C compiler on each machine.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.stdlib.progress import Protocol
from loopty.stdlib.staging import Rotation


# 1. A satellite image arrives as 10-bit readings in a 64-bit array.
# The first 32 counts come from the detector even in the dark.
# The worker subtracts them. The coordinator then scales the corrected
# brightness so a reading of 544 gives 1.0. Keep negative readings.
@kernel
def dark(raw: Arr[Fin[n], Real], net: Arr[Fin[n], Real]):
    for i in raw.dom:
        net[i] = raw[i] - 32.0


@kernel
def scale(net: Arr[Fin[n], Real], image: Arr[Fin[n], Real]):
    for i in net.dom:
        image[i] = net[i] / 512.0


def detector():
    call = Schedule(dark).compiled()

    def run(raw):
        net = np.empty_like(raw)
        call(raw=raw, net=net)
        return net

    return run


def plan():
    # Each pixel is independent. A group of four can use vector lanes.
    return Schedule(scale).split(scale.i, 4).simd(scale.i.inner)


def image(raw, worker, *, height=2, stages=2):
    # 2. A strip always spans whole rows. No pixel reads its neighbors,
    # so flattening a strip and splitting at any row preserves both rules.
    if type(height) is not int or height < 1:
        raise ValueError("height must be positive")
    output = np.empty_like(raw, order="C")
    count = (len(raw) + height - 1) // height
    normalize = plan().compiled()

    def rows(i):
        return slice(i * height, (i + 1) * height)

    def fetch(i):
        # One background thread handles the whole request, including
        # receiving the reply. It never needs a second SSH connection.
        return worker(raw[rows(i)].flatten())

    def consume(i, net):
        # Use the actual strip shape, including a short final strip.
        dest = output[rows(i)]
        if net.shape != (dest.size,):
            raise ValueError("unexpected strip size")
        normalize(net=net, image=dest.reshape(-1))

    # 3. With two stages, fetch(1) can run during consume(0). The last
    # consume runs even though no further requests can be issued.
    Rotation(stages, stages).prefetch(count, fetch=fetch, consume=consume)
    return output


def walkthrough():
    for i in (3, 4, 9):
        yield plan().explain(point={"i": i}, sizes={"n": 10})


def timelines():
    for depth in (1, 2):
        events = Rotation(depth, depth).plan(3)
        requests = tuple(e.name for e in events.events if e.asynchronous)
        yield f"{depth} in flight", Protocol(events, local=requests)


def check(worker):
    raw = np.arange(25.0).reshape(5, 5) * 32
    for depth in (1, 2):
        result = image(raw, worker, stages=depth)
        # Subtraction and division by 2**9 are exact for these small inputs.
        np.testing.assert_array_equal(result, (raw - 32) / 512)
    print("Last row", result[-1])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--ssh")
    args = cli.parse_args()
    if args.worker:
        from loopty.stdlib.workers import serve

        serve(__file__, {"run": detector()})
    elif args.ssh:
        from loopty.stdlib.workers import Worker

        with Worker(__file__, host=args.ssh).connect() as link:
            check(lambda x: link.call("run", x))
    else:
        check(detector())
