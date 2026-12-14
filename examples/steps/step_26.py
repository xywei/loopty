"""Step 26. Estimate when to send a scan to another machine.

Run python step_26.py for a tiny check with illustrative timing data.
To measure a configured worker, add --ssh office. To exercise the same
protocol with a subprocess on this machine, use --local.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
from time import perf_counter

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.math import exp
from loopty.stdlib.calibration import Sample, fit, measure

BINS = 48


# 1. In a spectrum, each peak spreads into neighboring frequencies.
# Sum the contributions of all 48 peaks at each frequency x[i].
# The worker already has the peak positions. Only x and the result travel.
@kernel
def spectrum(
    x: Arr[Fin[n], Real],
    centers: Arr[Fin[BINS], Real],
    signal: Arr[Fin[n], Real],
):
    for i in x.dom:
        signal[i] = reduce_sum(
            exp(-4.0 * (x[i] - centers[j]) * (x[i] - centers[j])) for j in centers.dom
        )


def plan():
    # Number each frequency by a group and a position inside the group.
    # Dividing i by 16 gives both numbers. Every output has a unique
    # writer and the 48 terms in that output retain their order.
    return Schedule(spectrum).split(spectrum.i, 16)


def worker():
    call = plan().compiled()
    centers = np.arange(BINS, dtype=np.float64)

    def run(x):
        out = np.empty_like(x)
        call(x=x, centers=centers, signal=out)
        return out

    return run


def reference(x):
    return sum(np.exp(-4 * (x - j) ** 2) for j in range(BINS))


def walkthrough():
    for i in (15, 16, 34):
        yield plan().explain(point={"i": i}, sizes={"n": 35})


# 2. Use illustrative elapsed seconds for a reproducible first run.
# In each remote sample the fields after size give processing, upload
# and download seconds. Two different sizes separate fixed and per-row cost.
def example():
    here = fit([Sample(1000, 0.004), Sample(5000, 0.020)], limit=5000)
    there = fit(
        [
            Sample(1000, 0.002, 0.002, 0.0019),
            Sample(5000, 0.006, 0.006, 0.0039),
        ],
        limit=5000,
    )
    return here, there


def seconds(profile, n):
    return profile.seconds(n, sent=8, received=8)


# 3. Ask when moving the WHOLE scan is predicted to win. For positive
# sizes each fitted cost is a straight line. If the remote line starts
# above the local line and ends below, it crosses exactly once.
def first_win(here, there):
    lo, hi = 1, min(here.limit, there.limit)

    def wins(n):
        return seconds(there, n) < seconds(here, n)

    if not hi:
        return None
    if wins(lo):
        return lo
    if not wins(hi):
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if wins(mid):
            hi = mid
        else:
            lo = mid + 1
    return lo


# 4. Optional calibration. Measure all stages on the coordinator's monotonic
# clock, so unsynchronized machine clocks are fine. The baseline is the
# same operation in this process. Check warmup and every timed answer.
def calibrate(peer, run):
    local, remote = [], []
    sizes = (1024, 8192, 32768, 65536)
    for n in sizes:
        x = np.linspace(0, BINS, n)
        expected = reference(x)
        for trial in range(4):
            before = perf_counter()
            result = run(x)
            elapsed = perf_counter() - before
            sample, other = measure(peer, "run", x)
            for output in (result, other):
                np.testing.assert_allclose(output, expected, atol=1e-13, rtol=1e-12)
            if trial:
                local.append(Sample(n, elapsed))
                remote.append(sample)
    return fit(local, limit=max(sizes)), fit(remote, limit=max(sizes))


def check(peer=None):
    run = worker()
    x = np.linspace(0, BINS, 35)
    np.testing.assert_allclose(run(x), reference(x), atol=1e-13, rtol=1e-12)
    here, there = example() if peer is None else calibrate(peer, run)
    print("Illustrative profiles" if peer is None else "Measured profiles")
    print("Here", here)
    print("There", there)
    crossing = first_win(here, there)
    if crossing is None:
        print("No offload win predicted within the capacity limits")
    else:
        print("First predicted offload win at", crossing, "frequencies")
    return crossing


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ssh")
    mode.add_argument("--local", action="store_true")
    mode.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        from loopty.stdlib.workers import serve

        serve(__file__, {"run": worker()})
    elif args.ssh or args.local:
        from loopty.stdlib.workers import Worker

        with Worker(__file__, host=args.ssh).connect() as remote:
            check(remote)
    else:
        check()
