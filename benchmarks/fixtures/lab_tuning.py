"""Tune a detector scan. Run python lab_tuning.py for the offline walkthrough.
Add --ssh lab --ssh home for live workers, or --local for a local child.
Use --save trial.json to keep the measurements and choice. No host names
are written to the report. Each worker runs its own copy of this file.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.stdlib.transforms import record
from loopty.stdlib.workers import Worker, serve


# 1. A detector makes 32 readings per scan line. Compute one energy
# per line. With counts 0..255 the result is below 2**21, so every
# partial sum and result is exact in double precision.
@kernel
def energy(raw: Arr[Fin[n], Fin[32], Real], total: Arr[Fin[n], Real]):
    for i in total.dom:
        total[i] = reduce_sum(raw[i, j] * raw[i, j] for j in raw.dom[i])


def plans():
    plain = Schedule(energy)
    # i = 8*group + lane. Each group still owns complete rows,
    # so no worker needs a partial reduction from a neighbor.
    return {"plain": plain, "blocked": plain.split(energy.i, 8)}


def walkthrough():
    for i in (7, 8, 16):
        yield plans()["blocked"].explain(point={"i": i}, sizes={"n": 17})


def build(plan):
    call = plan.compiled()

    def run(x):
        out = np.full(len(x), np.nan)
        call(raw=x, total=out)
        return out

    return run


def inputs(seed, n):
    x = np.random.default_rng(seed).integers(256, size=(n, 32))
    return x.astype(np.float64), (x * x).sum(axis=1)


# 2. Give each machine either zero rows or one contiguous interval.
# Compare one, two, ... equal parts per worker. Calibration measures
# the entire call, including data motion. The policy lives in this file.
PARTS = 8


def allocation(costs, parts=PARTS):
    # Dynamic programming. For a fixed number of completed parts, only
    # the smallest finish time matters to the next independent worker.
    states = {0: (0, [])}
    for recipes in costs:
        options = [(0, 0, None)]
        for name, times in recipes.items():
            if len(times) != parts or any(t <= 0 for t in times):
                raise ValueError("expected a positive cost for each size")
            options.extend((i, t, name) for i, t in enumerate(times, 1))
        updated = {}
        for done, (time, path) in states.items():
            for count, cost, name in options:
                k, finish = done + count, max(time, cost)
                if k <= parts and (k not in updated or finish < updated[k][0]):
                    updated[k] = finish, path + [[count, name]]
        states = updated
    return states[parts]


def execute(calls, path, x):
    if len(x) % PARTS or sum(n for n, _ in path) != PARTS:
        raise ValueError("expected complete scan groups")
    jobs = []
    start = 0
    for machine, (count, name) in zip(calls, path, strict=True):
        stop = start + count * (len(x) // PARTS)
        if count:
            jobs.append((machine[name], x[start:stop]))
        start = stop
    # Keep a single-worker plan on the direct path.
    if len(jobs) == 1:
        return jobs[0][0](jobs[0][1])
    with ThreadPoolExecutor(len(jobs)) as pool:
        pending = [pool.submit(fn, block) for fn, block in jobs]
        return np.concatenate([job.result() for job in pending])


def timed(fn, x, expected):
    start = perf_counter_ns()
    answer = fn(x)
    elapsed = perf_counter_ns() - start
    np.testing.assert_array_equal(answer, expected)
    return elapsed


def train(calls, rows):
    x, expected = inputs(42, rows)
    samples = [
        {name: [[] for _ in range(PARTS)] for name in worker} for worker in calls
    ]
    jobs = [
        (w, name, q)
        for w, worker in enumerate(calls)
        for name in worker
        for q in range(PARTS)
    ]
    rng = np.random.default_rng(42)
    for rep in range(4):
        rng.shuffle(jobs)
        for w, name, q in jobs:
            n = (q + 1) * (rows // PARTS)
            ns = timed(calls[w][name], x[:n], expected[:n])
            if rep:
                samples[w][name][q].append(ns)
    return samples


# 3. Calibration misses shared bottlenecks and thread startup.
# Freeze the proposed split, then compare end-to-end on fresh readings.
def experiment(peers):
    local = plans()
    calls = [{k: build(s) for k, s in local.items()}]
    for peer in peers:
        calls.append({k: partial(peer.invoke, k) for k in local})
    rows = 8192 if peers else 80
    if peers:
        samples = train(calls, rows)
        costs = [
            {k: list(map(median, v)) for k, v in machine.items()} for machine in samples
        ]
    else:
        # Two illustrative machines. The second has a startup penalty.
        calls.append(calls[0])
        costs = [
            {
                "plain": [i * 100 for i in range(1, 9)],
                "blocked": [i * 80 for i in range(1, 9)],
            },
            {
                "plain": [240 + i * 40 for i in range(1, 9)],
                "blocked": [240 + i * 60 for i in range(1, 9)],
            },
        ]
        samples = []

    estimate, path = allocation(costs)
    trial = partial(execute, calls, path)
    x, expected = inputs(91, rows)
    np.testing.assert_array_equal(trial(x), expected)
    print("Proposed parts and local recipes", path)
    validation = {"original": [], "proposal": []}
    decision = "illustration"
    if peers:
        pair = [("original", calls[0]["plain"]), ("proposal", trial)]
        for i in range(8):
            pair.reverse()
            for key, run in pair:
                elapsed = timed(run, x, expected)
                if i:
                    validation[key].append(elapsed)
        times = {k: median(v) for k, v in validation.items()}
        # This experiment requires a 5% win to change the default.
        decision = (
            "proposal" if times["proposal"] < 0.95 * times["original"] else "original"
        )
        print("Median ns", times, "keep", decision)
    return dict(
        rows=rows,
        mode="measured_ns" if peers else "illustrative_units",
        calibration=samples,
        costs=costs,
        estimate=estimate,
        assignment=path,
        validation_ns=validation,
        decision=decision,
        local_recipes={k: record(k, s) for k, s in local.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ssh", action="append")
    group.add_argument("--local", action="store_true")
    group.add_argument("--worker", action="store_true")
    parser.add_argument("--save", type=Path)
    args = parser.parse_args()
    if args.worker:
        serve(__file__, {name: build(s) for name, s in plans().items()})
    else:
        hosts = [None] if args.local else args.ssh or []
        if len(set(hosts)) != len(hosts):
            parser.error("choose distinct workers")
        with ExitStack() as stack:
            peers = [
                stack.enter_context(Worker(__file__, host=h).connect()) for h in hosts
            ]
            result = experiment(peers)
        if args.save:
            args.save.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
