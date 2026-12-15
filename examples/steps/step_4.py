"""Predict how much light reaches a detector through each sample.

python step_4.py
python step_4.py --input depths.csv --rates calibration.csv --output scan.csv
python step_4.py --gpu 0:0 --rows 262144 --chunk 65536 --slots 2 --save timings.json

The input CSV has one column named depth_mm. The calibration CSV has
16 values in one column named rate_per_mm.
Requires Loopty, NumPy and a C compiler. The optional GPU experiment needs
PyOpenCL, a double precision GPU and its OpenCL driver on this machine.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.math import exp
from loopty.stdlib.staging import Pipeline


# Equal incoming intensity in 16 bands. Our simplified detector has four
# identical sensors per band. A beam crossing x mm retains exp(-x * rate).
# Adding four copies of each term and dividing by 64 equals summing once
# and dividing by 16, over real numbers. Independent noise, unequal gains
# or different rates across copies would invalidate that shortcut.
@kernel
def total(depth: Arr[Fin[n], Real], rates: Arr[Fin[m], Real], out: Arr[Fin[n], Real]):
    for i in depth.dom:
        out[i] = reduce_sum(exp(-depth[i] * rates[j]) for j in rates.dom)


# Move the final division next to the sum. One writer can use its sum
# immediately. No other ray's data or synchronization is needed.
@kernel
def transmission(
    depth: Arr[Fin[n], Real], rates: Arr[Fin[16], Real], out: Arr[Fin[n], Real]
):
    for i in depth.dom:
        out[i] = reduce_sum(exp(-depth[i] * rates[j]) for j in rates.dom) / 16.0


def plan(kernel=transmission, width=0):
    if not width:
        return Schedule(kernel)
    # i = group * width + item is unique by integer division. Each item
    # sums a complete ray in order. Split guards inactive items at the end.
    i = kernel.i
    return (
        Schedule(kernel, target="opencl")
        .split(i, width)
        .on_groups(i.outer)
        .on_items(i.inner)
    )


def walkthrough():
    for i in (0, 63, 64):
        yield plan(width=64).explain(point={"i": i}, sizes={"n": 65})


def column(path, name):
    with Path(path).open(newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != [name]:
            raise ValueError(f"expected one column called {name}")
        values = []
        for row in reader:
            if None in row:
                raise ValueError(f"extra column on line {reader.line_num}")
            values.append(float(row[name]))
    return np.array(values, dtype=np.float64)


def validate(depth, rates):
    if depth.ndim != 1 or not len(depth) or rates.shape != (16,):
        raise ValueError("expected one or more depths and exactly 16 rates")
    if any(not np.isfinite(a).all() or np.any(a < 0) for a in (depth, rates)):
        raise ValueError("expected finite, nonnegative depths and rates")


def reference(x, rates):
    # Keep all 64 terms for the independent NumPy check. Work in small
    # pieces so a million samples never require a million-by-64 table.
    full = np.tile(rates, 4)
    result = np.empty_like(x)
    for start in range(0, len(x), 4096):
        part = slice(start, start + 4096)
        result[part] = np.exp(-x[part, None] * full).mean(axis=1)
    return result


def cpu(rates):
    call = plan().compiled()

    def run(x):
        out = np.empty_like(x)
        call(depth=x, rates=rates, out=out)
        return out

    return run


def fresh(queue, rates, *, normalize):
    # Control experiment. Keep the calibration on the GPU, allocate two
    # arrays for each scan, then download and optionally divide on the CPU.
    import pyopencl.array as ca

    kernel = transmission if normalize else total
    call = plan(kernel, 64).compiled(queue)
    table = ca.to_device(queue, rates)

    def run(x):
        depths = ca.to_device(queue, x)
        out = ca.empty_like(depths)
        call(depth=depths, rates=table, out=out)
        return out.get() if normalize else out.get() / len(rates)

    return run


def staged(queue, rates, rows, slots=1):
    # Each slot owns an upload, a computation and a download in that
    # order. The next slot can start while this one is still busy. Since
    # slices of the input use disjoint output slices, order cannot change
    # an answer. A slot is reused only after its download has completed.
    return Pipeline(
        plan(width=64),
        queue,
        rows=rows,
        slots=slots,
        fixed={"rates": rates},
        outputs={"out": ((), np.float64)},
    )


def experiment(x, rates, *, queue=None, chunk=65536, slots=2):
    validate(x, rates)
    expected = reference(x, rates)
    rng = np.random.default_rng(71)
    paths = {"native": cpu(rates)}
    if queue is not None:
        paths["host_normalize"] = fresh(queue, rates, normalize=False)
        paths["device_normalize"] = fresh(queue, rates, normalize=True)
        full = staged(queue, rates, len(x))
        one = staged(queue, rates, min(chunk, len(x)))
        many = staged(queue, rates, min(chunk, len(x)), slots)
        paths["reuse"] = lambda data: full(depth=data)["out"]
        paths["serial_chunks"] = lambda data: one(depth=data)["out"]
        paths["pipeline"] = lambda data: many(depth=data)["out"]

    trials = {}
    for name, run in paths.items():
        # Warm up on different data to catch stale buffers during validation.
        run(x[::-1].copy())
        trials[name] = {"samples_ns": []}

    def check(name, result, elapsed):
        # Transcendental functions and summation can round differently.
        # A small absolute tolerance handles nearly opaque samples.
        np.testing.assert_allclose(
            result, expected, rtol=1e-13, atol=1e-15, equal_nan=False
        )
        row = trials[name]
        row["samples_ns"].append(elapsed)
        row["max_abs_error"] = float(np.max(np.abs(result - expected)))

    prediction = None
    for _ in range(7):
        for name in rng.permutation(list(paths)):
            start = perf_counter_ns()
            result = paths[name](x)
            check(name, result, perf_counter_ns() - start)
            if name == ("pipeline" if queue is not None else "native"):
                prediction = result

    if queue is not None:
        # Measure the case where both adjacent stages run on the GPU.
        # Time the launch and wait for completion. Transfer and check
        # the result after stopping the timer.
        full.upload(depth=x)
        trials["resident"] = {"samples_ns": []}
        for _ in range(7):
            start = perf_counter_ns()
            full.launch().wait()
            elapsed = perf_counter_ns() - start
            check("resident", full.download()["out"], elapsed)

    for trial in trials.values():
        trial["median_ns"] = median(trial["samples_ns"])
    return prediction, trials


def gpu(selector):
    import pyopencl as cl

    i, j = map(int, selector.split(":"))
    if min(i, j) < 0:
        raise ValueError("use nonnegative OpenCL platform and device indices")
    device = cl.get_platforms()[i].get_devices()[j]
    if not device.type & cl.device_type.GPU or not device.double_fp_config:
        raise ValueError("select an FP64 GPU")
    return cl.CommandQueue(cl.Context([device]))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--input", type=Path)
    source.add_argument("--rows", type=int, default=37)
    p.add_argument("--rates", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--gpu", help="OpenCL platform and device indices, e.g. 0:0")
    p.add_argument(
        "--chunk",
        type=int,
        default=65536,
        help="rows per block in the chunked GPU runs",
    )
    p.add_argument(
        "--slots",
        type=int,
        default=2,
        help="number of reusable buffer sets for the GPU pipeline",
    )
    p.add_argument(
        "--save", type=Path, help="write timing and error measurements to JSON"
    )
    args = p.parse_args()
    if min(args.rows, args.chunk, args.slots) < 1:
        p.error("rows, chunk and slots must be positive")
    x = (
        column(args.input, "depth_mm")
        if args.input
        else np.random.default_rng(71).random(args.rows) * 5
    )
    rates = (
        column(args.rates, "rate_per_mm")
        if args.rates
        else np.arange(1, 17, dtype=float) / 16
    )
    queue = gpu(args.gpu) if args.gpu else None
    result, trials = experiment(
        x, rates, queue=queue, chunk=args.chunk, slots=args.slots
    )
    report = dict(rows=len(x), chunk=args.chunk, slots=args.slots, trials=trials)
    if queue is not None:
        report.update(device=queue.device.name, driver=queue.device.driver_version)
    print("First depth (mm)", x[0], "transmission", result[0])
    for name, row in trials.items():
        print(
            name,
            "median",
            row["median_ns"],
            "ns, max absolute error",
            row["max_abs_error"],
        )
    if args.save:
        args.save.write_text(json.dumps(report, indent=2) + "\n")
    if args.output:
        np.savetxt(
            args.output,
            np.column_stack((x, result)),
            delimiter=",",
            header="depth_mm,transmission",
            comments="",
        )


if __name__ == "__main__":
    main()
