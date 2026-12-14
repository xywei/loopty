"""Estimate transmission through a material on a mixed team.

python step_22.py                       # local simulation, no network
python step_22.py --ssh lab --ssh home  # opt in to configured SSH aliases
python step_22.py --opencl              # add a local OpenCL device

Install the same script on each trusted remote machine at
~/loopty-worker/step_22.py, with ~/loopty-worker/.venv/bin/python.
Use the same Loopty checkout. Only this file and a C compiler are needed
besides the Python environment. Use --rows to change the number of samples.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import hashlib
import math
import re
import struct
import subprocess
import sys
from contextlib import ExitStack, contextmanager
from itertools import accumulate
from pathlib import Path
from statistics import median
from threading import Timer
from time import perf_counter

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.instructions import Group
from loopty.math import exp
from loopty.stdlib.batches import Batch, Link, Profile

BANDS = 64
LIMIT = 1_000_000


# 1. Simulate independent rays passing through different thicknesses.
# The material absorbs light differently in each of 64 wavelength bands.
# A second kernel converts the sum of the transmitted fractions to the
# fraction absorbed. Each worker constructs the same small table locally.
@kernel
def transmit(
    depth: Arr[Fin[n], Real],
    rates: Arr[Fin[BANDS], Real],
    light: Arr[Fin[n], Real],
):
    for i in depth.dom:
        light[i] = reduce_sum(exp(-depth[i] * rates[j]) for j in rates.dom)


@kernel
def absorb(light: Arr[Fin[n], Real], loss: Arr[Fin[n], Real]):
    for i in light.dom:
        loss[i] = 1.0 - light[i] / BANDS


def rates():
    return np.arange(1, BANDS + 1, dtype=np.float64) / BANDS


# 2. Both backends implement depth -> light -> loss. On OpenCL keep
# the intermediate array on the device, using one in-order queue.
def cpu():
    first, second = Schedule(transmit).compiled(), Schedule(absorb).compiled()
    table = rates()

    def run(depth):
        light, loss = np.empty_like(depth), np.empty_like(depth)
        first(depth=depth, rates=table, light=light)
        second(light=light, loss=loss)
        return loss

    return run


def device():
    import pyopencl as cl
    import pyopencl.array as ca

    q = cl.CommandQueue(cl.create_some_context(interactive=False))

    def build(k):
        return Schedule(k, target="opencl").on_groups(k.i).compiled(q)

    first, second = build(transmit), build(absorb)
    table = ca.to_device(q, rates())

    def run(depth):
        x = ca.to_device(q, depth)
        light, loss = ca.empty_like(x), ca.empty_like(x)
        first(depth=x, rates=table, light=light)
        second(light=light, loss=loss)
        return loss.get()

    return run


def scenario():
    # Illustrative numbers, not hardware measurements. One link has a
    # longer delay in both directions, even though its worker is fastest.
    return {
        "desk": Profile(1_000, LIMIT),
        "near": Profile(
            2_000, LIMIT, upload=Link(0.001, 1e7), download=Link(0.001, 5e6)
        ),
        "far": Profile(
            8_000, LIMIT, upload=Link(0.030, 1e6), download=Link(0.030, 2e6)
        ),
    }


# 3. An example policy. The library will also execute hand-picked cuts.
# Each ray costs eight bytes each way. For a given deadline find how
# many rays each worker could finish, including the round trip. Those
# counts only grow as we relax the deadline, so we can bisect it.
def choose(n, profiles):
    group = Group("rays", tuple(profiles))
    if type(n) is not int or n < 1 or n > sum(p.limit for p in profiles.values()):
        raise ValueError("need a positive batch within collective capacity")

    def cost(p, rows):
        return p.seconds(rows, sent=8, received=8)

    def capacity(p, deadline):
        lo, hi = 0, min(n, p.limit)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if cost(p, mid) <= deadline:
                lo = mid
            else:
                hi = mid - 1
        return lo

    lo, hi = 0.0, max(cost(p, min(n, p.limit)) for p in profiles.values())
    if not math.isfinite(hi):
        raise ValueError("nonfinite service time")
    while True:
        mid = lo + (hi - lo) / 2
        if mid == lo or mid == hi:
            break
        if sum(capacity(p, mid) for p in profiles.values()) >= n:
            hi = mid
        else:
            lo = mid
    counts, left = [], n
    for p in profiles.values():
        counts.append(min(left, capacity(p, hi)))
        left -= counts[-1]
    assert left == 0
    return Batch(group, tuple(accumulate(counts, initial=0)))


def validate(batch):
    # Check both stages at the chosen cuts before executing. No worker
    # needs a neighbor's depth or light. Each local index j is global
    # index start+j, so translating both sides preserves the computation.
    from loopty.stdlib.placement import strips

    for k, source, dest in [(transmit, "depth", "light"), (absorb, "light", "loss")]:
        plan = strips(
            Schedule(k),
            at=k.i,
            cuts=batch.cuts,
            group=batch.group,
            sizes={"n": batch.cuts[-1]},
            owners={getattr(k, source): 0},
        )
        for w in plan.work:
            assert not w.copies
            for region in (w.reads[source], w.writes[dest]):
                assert region.count_val().to_python() == w.stop - w.start


def walkthrough():
    for i in [0, 3, 6]:
        yield (
            Schedule(transmit)
            .split(transmit.i, 4)
            .explain(point={"i": i}, sizes={"n": 7})
        )


def timelines():
    for size in [120, 1200]:
        yield f"{size} rays", choose(size, scenario()).protocol()


# 4. A trusted worker reads bounded frames of little-endian binary64.
# No Python objects or executable code are received. Check the exact
# script digest before the first request. Compile locally on each CPU.
def version():
    return hashlib.sha256(Path(__file__).read_bytes()).digest()


def read(stream, size):
    value = stream.read(size)
    if len(value) != size:
        raise EOFError("incomplete worker response")
    return value


def send(stream, array):
    stream.write(struct.pack("<I", len(array)))
    stream.write(array.astype("<f8", copy=False).tobytes())
    stream.flush()


def receive(stream, expected=None):
    header = stream.read(4)
    if not header and expected is None:
        return None
    if len(header) != 4:
        raise EOFError("missing batch length")
    (n,) = struct.unpack("<I", header)
    if not 1 <= n <= LIMIT or expected is not None and n != expected:
        raise ValueError("unexpected batch length")
    return np.frombuffer(read(stream, 8 * n), dtype="<f8").astype(np.float64)


def serve():
    run = cpu()
    out = sys.stdout.buffer
    out.write(version())
    out.flush()
    while (x := receive(sys.stdin.buffer)) is not None:
        send(out, run(x))


@contextmanager
def session(command, timeout=120):
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as p:

        @contextmanager
        def deadline():
            # SSH keepalives detect a broken link. A live link can still
            # have a stalled application, so bound each exchange too.
            timer = Timer(timeout, p.kill)
            timer.start()
            try:
                yield
            finally:
                timer.cancel()
                timer.join()

        try:
            with deadline():
                digest = read(p.stdout, 32)
            if digest != version():
                raise ValueError("worker script differs")

            def call(data):
                with deadline():
                    send(p.stdin, data)
                    return receive(p.stdout, len(data))

            yield call
        finally:
            p.stdin.close()
            try:
                p.wait(timeout=5)
            except subprocess.TimeoutExpired:
                p.kill()


def remote(alias):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", alias):
        raise ValueError("use a configured SSH host alias")
    return session(
        [
            "ssh",
            "-T",
            "-oBatchMode=yes",
            "-oStrictHostKeyChecking=yes",
            "-oConnectTimeout=10",
            "-oServerAliveInterval=15",
            "-oServerAliveCountMax=2",
            alias,
            "cd loopty-worker && exec .venv/bin/python step_22.py --worker",
        ]
    )


# 5. Fit a warm end-to-end profile. This includes transfers, so adding
# another Link cost would count them twice. Keep calibration outside
# normal calls and repeat it if the workload or network changes.
def reference(x):
    result = np.zeros_like(x)
    for coefficient in rates():
        result += np.exp(-x * coefficient)
    return 1.0 - result / BANDS


def measure(run):
    def timed(n):
        x = np.linspace(0.0, 5.0, n)
        np.testing.assert_allclose(run(x), reference(x), atol=1e-13, rtol=1e-12)
        samples = []
        for _ in range(3):
            start = perf_counter()
            run(x)
            samples.append(perf_counter() - start)
        return median(samples)

    small, large = timed(32), timed(16384)
    slope = (large - small) / (16384 - 32)
    if slope <= 0:
        # Latency noise dominates these samples. Use the larger observed
        # per-record cost at the large size and retain a startup penalty.
        slope = large / 16384
    return Profile(1 / slope, LIMIT, startup=max(0, small - 32 * slope))


def check(n=120, workers=None):
    if workers is None:
        profiles = scenario()
        workers = {name: cpu() for name in profiles}
    else:
        profiles = {name: measure(run) for name, run in workers.items()}
    batch = choose(n, profiles)
    validate(batch)
    print("Rows", dict(zip(profiles, map(int, np.diff(batch.cuts)), strict=True)))
    print("Predicted seconds", batch.seconds(profiles, sent=8, received=8))
    x = np.linspace(0.0, 5.0, n)
    result = batch.run(x, workers)
    np.testing.assert_allclose(result, reference(x), atol=1e-13, rtol=1e-12)
    print("Checked absorbed fractions", result[:3])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=120)
    parser.add_argument("--ssh", action="append", default=[])
    parser.add_argument("--opencl", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        serve()
    elif args.ssh or args.opencl:
        with ExitStack() as stack:
            functions = {"cpu": cpu()}
            if args.opencl:
                functions["device"] = device()
            for alias in args.ssh:
                if alias in functions:
                    parser.error("use distinct worker names")
                functions[alias] = stack.enter_context(remote(alias))
            check(args.rows, functions)
    else:
        check(args.rows)
