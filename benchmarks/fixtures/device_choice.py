"""device choice. Share a light transmission calculation across devices.

python device_choice.py                              # two local CPU slices
python device_choice.py --list                       # explicitly probe OpenCL
python device_choice.py --device opencl:0:0 --rows 65536 --cpu-rows 512 --bench
Add --ssh lab to select the second device on a prepared worker (worker install).
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
from contextlib import nullcontext
from time import perf_counter

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.math import exp
from loopty.pipeline.instructions import Group
from loopty.stdlib import devices
from loopty.stdlib.batches import Batch
from loopty.stdlib.workers import Worker, serve

BANDS = 64
RATES = np.linspace(0.125, 2.0, BANDS)
CHUNK = 524288


# Each ray crosses a different depth of water. In each wavelength band
# a fraction exp(-depth * rate) survives. Add up the transmitted light.
@kernel
def transmit(
    depth: Arr[Fin[n], Real],
    rates: Arr[Fin[BANDS], Real],
    light: Arr[Fin[n], Real],
):
    for i in depth.dom:
        light[i] = reduce_sum(exp(-depth[i] * rates[j]) for j in rates.dom)


def plan(opencl=False):
    # The CPU loops over rays. OpenCL assigns a group of 64 rays to
    # 64 work items, one ray per item. Quotient and remainder uniquely
    # recover i. A guard skips unused lanes at the end. Neither path
    # splits the sum, so every ray visits all bands in the same order.
    if not opencl:
        return Schedule(transmit)
    i = transmit.i
    return (
        Schedule(transmit, target="opencl")
        .split(i, 64)
        .on_groups(i.outer)
        .on_items(i.inner)
    )


def build(device):
    # Compile where the data will run. Upload the table once per queue.
    if not device.fp64 or (device.max_group is not None and device.max_group < 64):
        raise ValueError("this schedule requires FP64 and groups of 64")
    queue = device.queue()
    if queue is None:
        call = plan().compiled()
        table = RATES
    else:
        import pyopencl.array as ca

        call = plan(True).compiled(queue)
        table = ca.to_device(queue, RATES)

    def run(x):
        if x.ndim != 1 or x.dtype != np.float64 or not x.size:
            raise ValueError("expected a vector of FP64 depths")
        inp = x if queue is None else ca.to_device(queue, x)
        out = np.empty_like(x) if queue is None else ca.empty_like(inp)
        call(depth=inp, rates=table, light=out)
        # Download waits for completion before the coordinator gathers.
        return out if queue is None else out.get()

    return run


def split(rows, cpu_rows):
    # Every index belongs to exactly one half-open interval, even if
    # either worker is idle. Each interval reads only its own inputs.
    return Batch(Group("pool", ("desk", "helper")), (0, cpu_rows, rows))


def walkthrough():
    for i in (0, 63, 64):
        yield plan(True).explain(point={"i": i}, sizes={"n": 65})


def timelines():
    yield "Divide the scan", split(65, 16).protocol()


def prepare(rows, cpu_rows, device, peer=None):
    helper = devices.bind(device, build, peer=peer)

    def chunked(x):
        # Leave space for the selector in each bounded worker request.
        if len(x) <= CHUNK:
            return helper(x)
        return np.concatenate(
            [helper(x[i : i + CHUNK]) for i in range(0, len(x), CHUNK)]
        )

    desk = build(devices.discover()[0]) if cpu_rows else None
    return split(rows, cpu_rows).bind({"desk": desk or chunked, "helper": chunked})


def check(run, x, bench=False):
    result = run(x)
    # Compare every ray against NumPy. Separate math libraries can
    # round exp differently. The tolerance is a test, not an error proof.
    reference = sum(np.exp(-x * rate) for rate in RATES)
    np.testing.assert_allclose(result, reference, rtol=1e-12, atol=0)
    print("Verified", len(x), "rays, first and last", result[[0, -1]])
    if bench:
        times = []
        for _ in range(7):
            start = perf_counter()
            actual = run(x)
            times.append(perf_counter() - start)
            np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=0)
        print("Median seconds", np.median(times), "samples", times)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--worker", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--ssh")
    p.add_argument("--directory", default="loopty-worker")
    p.add_argument("--rows", type=int, default=129)
    p.add_argument("--cpu-rows", type=int)
    p.add_argument("--bench", action="store_true")
    args = p.parse_args()
    if args.worker:
        serve(__file__, devices.operations(build))
        return
    cut = args.rows // 2 if args.cpu_rows is None else args.cpu_rows
    if args.rows < 1 or not 0 <= cut <= args.rows:
        p.error("expected positive rows and 0 <= cpu-rows <= rows")
    with (
        Worker(__file__, host=args.ssh, directory=args.directory).connect()
        if args.ssh
        else nullcontext()
    ) as peer:
        inventory = devices.discover(
            peer=peer, opencl=args.list or args.device != "cpu"
        )
        if args.list:
            for device in inventory:
                print(device)
            return
        device = next((d for d in inventory if d.key == args.device), None)
        if device is None:
            p.error("unknown device, check --list")
        print("Local CPU rows", cut, "helper rows", args.rows - cut, device)
        run = prepare(args.rows, cut, device, peer)
        check(run, np.linspace(0.0, 8.0, args.rows), args.bench)


if __name__ == "__main__":
    main()
