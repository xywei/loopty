"""Evolve a spectrum calculation under a simulated meter.

python step_49.py                         # small CPU check
python step_49.py --gpu 0:0 --rows 262144 --save trials.json

Only select authorized devices. Requires a C compiler, and for GPU trials
PyOpenCL and an fp64 device. This file never provisions or contacts a cloud.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.math import exp
from loopty.stdlib.billing import SECOND, Rate


# 1. Each ray crosses the same material at a different depth. Average
# transmission across 64 channels. Each of 16 rates occurs four times.
@kernel
def spectrum(
    depth: Arr[Fin[n], Real], rates: Arr[Fin[m], Real], out: Arr[Fin[n], Real]
):
    for i in depth.dom:
        out[i] = reduce_sum(exp(-depth[i] * rates[j]) for j in rates.dom)


def plan(width=0):
    # One GPU work item owns a ray. Adjacent items read adjacent depths.
    # Split into work groups, guarding any incomplete last group.
    if not width:
        return Schedule(spectrum)
    i = spectrum.i
    return (
        Schedule(spectrum, target="opencl")
        .split(i, width)
        .on_groups(i.outer)
        .on_items(i.inner)
    )


def walkthrough():
    for i in (0, 15, 16):
        yield plan(16).explain(point={"i": i}, sizes={"n": 17, "m": 16})


def channels(copies):
    # In real arithmetic repeating a sum k times and dividing by k leaves
    # the mean unchanged. This rewrite permits a change of rounding.
    return np.tile(np.arange(1, 17, dtype=float) / 16, copies)


def reference(x):
    # Independent evaluation of all 64 terms, bounded temporary storage.
    return np.concatenate(
        [
            np.exp(-part[:, None] * channels(4)).mean(axis=1)
            for part in np.array_split(x, max(1, (len(x) + 4095) // 4096))
        ]
    )


def build(queue, width, copies):
    rates = channels(copies)
    if width:
        import pyopencl.array as ca

        run = plan(width).compiled(queue)
        table = ca.to_device(queue, rates)
    else:
        run = plan().compiled()

    def evaluate(x):
        if width:
            a = ca.to_device(queue, x)
            out = ca.empty_like(a)
            run(depth=a, rates=table, out=out)
            return out.get() / len(rates)
        out = np.empty_like(x)
        run(depth=x, rates=rates, out=out)
        return out / len(rates)

    return evaluate


def measure(fn, x, expected):
    start = perf_counter_ns()
    result = fn(x)
    ns = perf_counter_ns() - start
    np.testing.assert_allclose(
        result, expected, rtol=1e-13, atol=1e-15, equal_nan=False
    )
    return ns


def experiment(rows=37, gpu=None, deadline_ns=SECOND, gpu_hour=170_000_000):
    # 2. An illustrative meter for one core and 2 GiB, plus the accelerator
    # when reserved. Replace these nano-USD/hour rates with your own.
    if type(rows) is not int or rows < 2 or deadline_ns <= 0:
        raise ValueError("expected at least two rows and a positive deadline")
    cpu_hour = 63_144_000
    queue = None
    setup = perf_counter_ns()
    if gpu is not None:
        import pyopencl as cl

        p, d = map(int, gpu.split(":"))
        if min(p, d) < 0:
            raise ValueError("use nonnegative platform and device indices")
        device = cl.get_platforms()[p].get_devices()[d]
        if not device.type & cl.device_type.GPU or not device.double_fp_config:
            raise ValueError("select an fp64 GPU")
        queue = cl.CommandQueue(cl.Context([device]))
    setup_ns = perf_counter_ns() - setup
    rng = np.random.default_rng(71)
    x, holdout = rng.random((2, rows)) * 5
    expected, fresh = reference(x), reference(holdout)
    builds, trials, calls = {}, {}, {}

    def compile_once(width, copies):
        key = width, copies
        if key not in builds:
            start = perf_counter_ns()
            builds[key] = build(queue, width, copies)
            builds[key](x[:17])
            timings[str(key)] = perf_counter_ns() - start
        return builds[key]

    timings = {}
    with ThreadPoolExecutor(max_workers=1) as pool:

        def propose(width, copies, split=False):
            # A mutation can remove duplicate channels, change the GPU
            # block size, or put a prefix on the CPU. Both spans are disjoint.
            primary = compile_once(width, copies)
            label = f"{'gpu' + str(width) if width else 'cpu'}-{16 * copies}"
            if split:
                label += "-shared"
                prefix = compile_once(0, copies)
                cut = max(1, rows // 64)

                def run(v):
                    pending = pool.submit(prefix, v[:cut])
                    rest = primary(v[cut:])
                    return np.concatenate([pending.result(), rest])
            else:
                run = primary
            if label in calls:
                return
            calls[label] = run
            hourly = cpu_hour + (gpu_hour if width else 0)
            first = measure(run, x, expected)
            ns = [measure(run, x, expected) for _ in range(3)]
            trials[label] = dict(
                first_ns=first,
                training_ns=ns,
                hourly=hourly,
                estimate=Rate(hourly).charge(median(ns)),
            )

        for width in [0, 64] if gpu is not None else [0]:
            for copies in (4, 1):
                propose(width, copies)
        if gpu is not None:
            # Keep the cheaper measured GPU parent, then mutate placement.
            copies = min((4, 1), key=lambda c: trials[f"gpu64-{16 * c}"]["estimate"])
            propose(128, copies)
            propose(64, copies, True)

        # 3. Freeze the ranking before touching the new input. Test every
        # option in shuffled order, retaining the first feasible prediction
        # whose held-out calls also meet the requested deadline.
        ranking = sorted(trials, key=lambda k: trials[k]["estimate"])
        validation = {name: [] for name in calls}
        for _ in range(7):
            order = list(calls)
            rng.shuffle(order)
            for name in order:
                validation[name].append(measure(calls[name], holdout, fresh))
        for name, ns in validation.items():
            t = trials[name]
            t.update(
                validation_ns=ns,
                median_ns=median(ns),
                nano_usd=Rate(t["hourly"]).charge(median(ns)),
                one_second_minimum=Rate(t["hourly"], minimum_ns=SECOND).charge(
                    median(ns)
                ),
            )
        chosen = next(
            (
                k
                for k in ranking
                if max(trials[k]["training_ns"] + validation[k]) <= deadline_ns
            ),
            None,
        )
    return dict(
        rows=rows,
        setup_ns=setup_ns,
        compile_and_prime_ns=timings,
        trials=trials,
        deadline_ns=deadline_ns,
        selected=chosen,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu")
    parser.add_argument("--rows", type=int, default=37)
    parser.add_argument("--deadline-ns", type=int, default=SECOND)
    parser.add_argument("--gpu-hour", type=int, default=170_000_000)
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    report = experiment(args.rows, args.gpu, args.deadline_ns, args.gpu_hour)
    for name, t in report["trials"].items():
        print(name, t["median_ns"], "ns", t["nano_usd"], "nano-USD")
    print("Selected", report["selected"])
    if args.save:
        args.save.write_text(json.dumps(report, indent=2) + "\n")
