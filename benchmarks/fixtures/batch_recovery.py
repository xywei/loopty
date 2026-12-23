"""Recover a lost batch of temperature readings.

python batch_recovery.py             # simulate a missing reply
python batch_recovery.py --ssh lab   # also try a real trusted worker (ssh call)
Install Loopty, NumPy, Lanky and a C compiler on each machine.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.instructions import Group
from loopty.stdlib.batches import Batch


# 1. A freezer logs temperature in sixteenths of a degree Celsius.
# Convert each sample to degrees. A retry sees the original raw sample.
# It has no side effects such as issuing an alarm or updating a counter.
@kernel
def decode(raw: Arr[Fin[n], Real], celsius: Arr[Fin[n], Real]):
    for i in raw.dom:
        celsius[i] = raw[i] / 16.0


def plan():
    return Schedule(decode).split(decode.i, 4).simd(decode.i.inner)


def decoder():
    call = plan().compiled()

    def run(raw):
        out = np.empty_like(raw)
        call(raw=raw, celsius=out)
        return out

    return run


def assignment():
    # 2. The desk keeps the first three records. The laptop takes five.
    return Batch(Group("recorders", ("desk", "laptop")), (0, 3, 8))


def recover(raw, laptop):
    # 3. Only use the desk as a backup. It can accept the whole lost
    # interval. The policy can inspect the slice to check memory limits.
    def backup(failed, part, live):
        if failed != "laptop" or "desk" not in live:
            raise ConnectionError("no backup for this interval")
        print("Repeat on desk", part)
        return "desk"

    return assignment().run(
        raw, {"desk": decoder(), "laptop": laptop}, reschedule=backup
    )


def walkthrough():
    for i in (0, 3, 4):
        yield plan().explain(point={"i": i}, sizes={"n": 5})


def timelines():
    yield "First attempt", assignment().protocol()


def check(laptop):
    raw = np.array([-320.0, -317.0, -316.0, -314.0, -318.0, -322.0, -323.0, -320.0])
    reference = raw / 16
    np.testing.assert_array_equal(recover(raw, laptop), reference)

    def missing_reply(x):
        # The request may already have finished. Discard its reply to
        # reproduce the ambiguous case without stopping a real computer.
        laptop(x)
        raise ConnectionError("simulated lost reply")

    replayed = recover(raw, missing_reply)
    # Each answer is a small integer times 2**-4, represented exactly.
    np.testing.assert_array_equal(replayed, reference)
    print("Degrees Celsius", replayed)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cli.add_argument("--ssh")
    args = cli.parse_args()
    if args.worker:
        from loopty.stdlib.workers import serve

        serve(__file__, {"run": decoder()})
    elif args.ssh:
        from loopty.stdlib.workers import Worker

        with Worker(__file__, host=args.ssh).connect() as link:
            check(lambda x: link.call("run", x))
    else:
        check(decoder())
