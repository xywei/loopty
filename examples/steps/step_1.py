"""Estimate warehouse staffing from order counts and handling times.

python step_1.py --example dispatch.csv
python step_1.py --csv dispatch.csv --minutes 90 --crew 4 --output shifts.csv
python step_1.py --simulate 8193 128 --tune --save report.json

Requires Loopty, Lanky, NumPy and a C compiler. OpenCL and a configured
SSH worker are optional. Rental costs use simulated rates.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path
from statistics import median
from time import perf_counter_ns, time

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, program, reduce_sum
from loopty.stdlib.billing import SECOND, Market, Offer, Rate, Reservation
from loopty.stdlib.partitions import TileProgram
from loopty.stdlib.transforms import fuse_producer
from loopty.stdlib.workers import Worker


# 1. Each row is a complete dispatch wave. Column j counts units that
# take w[j] seconds each. Calculate labor seconds, then sum across items.
@kernel
def multiply(
    x: Arr[Fin[n], Fin[m], Real],
    w: Arr[Fin[m], Real],
    weighted: Arr[Fin[n], Fin[m], Real],
):
    for i, j in weighted.dom:
        weighted[i, j] = x[i, j] * w[j]


@kernel
def row_sum(weighted: Arr[Fin[n], Fin[m], Real], total: Arr[Fin[n], Real]):
    for r in total.dom:
        total[r] = reduce_sum(weighted[r, q] for q in weighted.dom[r])


@program
def load(x, w, total):
    weighted = Arr.zeros_like(x)
    multiply(x, w, weighted)
    row_sum(weighted, total)


def fused():
    # Bring both visits to a row together, then replace each read by
    # the product for that cell. No later consumer needs the large array.
    return fuse_producer(
        Schedule(load), load.multiply.i, load.row_sum.r, inline=load.weighted
    )


def walkthrough():
    schedule = Schedule(multiply).split(multiply.i, 4)
    for i in (0, 3, 4):
        yield schedule.explain(point={"i": i, "j": 1}, sizes={"n": 5, "m": 3})


def cpu(schedule):
    compiled = schedule.compiled()

    def run(x, w):
        result = np.empty(len(x))
        compiled(x=x, w=w, total=result)
        return result

    return run


# The reference uses signed integers. Reject fractional, negative, or
# values outside the bound below. Every partial sum is then exact in binary64.
def reference(x, w):
    if x.ndim != 2 or w.shape != (x.shape[1],) or not x.size:
        raise ValueError("expected one duration per column and at least one wave")
    if (
        any(
            not np.isfinite(a).all()
            or a.min() < 0
            or (a != np.floor(a)).any()
            or a.max() > 2**52
            for a in (x, w)
        )
        or int(x.max()) * int(w.max()) * len(w) > 2**52
    ):
        raise ValueError("expected small nonnegative integer counts and seconds")
    return x.astype(np.int64) @ w.astype(np.int64)


def sample():
    return [
        ["wave", "books", "fragile", "oversize"],
        ["seconds", 18, 54, 120],
        ["Mon", 400, 100, 25],
        ["Tue", 500, 70, 22],
        ["Wed", 600, 110, 45],
        ["Thu", 380, 125, 18],
        ["Fri", 540, 130, 45],
    ]


def unpack(rows):
    header, durations, *waves = rows
    if (
        not waves
        or header[0] != "wave"
        or durations[0] != "seconds"
        or any(len(row) != len(header) for row in rows)
        or len(header) < 2
        or any(not name.strip() for name in header)
        or len(set(header)) != len(header)
    ):
        raise ValueError("expected wave, seconds and matching count columns")
    labels = [r[0] for r in waves]
    if len(labels) != len(set(labels)) or any(not s.strip() for s in labels):
        raise ValueError("give each wave a distinct label")
    w = np.array(list(map(int, durations[1:])), dtype=float)
    x = np.array([list(map(int, r[1:])) for r in waves], dtype=float)
    return labels, x, w


def staffing(labels, total, crew, minutes):
    # Divide total labor by the time available per worker and round up.
    # Workstation limits and indivisible jobs can raise this lower bound.
    if crew < 1 or minutes < 1:
        raise ValueError("crew and minutes must be positive")
    yield ["wave", "labor_seconds", "minimum_people", "shortfall_seconds"]
    for label, seconds in zip(labels, total, strict=True):
        n = int(seconds)
        yield [
            label,
            n,
            (n + minutes * 60 - 1) // (minutes * 60),
            max(0, n - crew * minutes * 60),
        ]


def write(path, rows):
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)


# 2. Each GPU item owns an entire wave. Keep the small lookup table on
# the device. Stream the large count matrix one block of rows at a time.
@kernel
def dot(x: Arr[Fin[n], Fin[m], Real], w: Arr[Fin[m], Real], total: Arr[Fin[n], Real]):
    for i in total.dom:
        total[i] = reduce_sum(x[i, j] * w[j] for j in x.dom[i])


def accelerator(key, weights, rows, slots):
    from loopty.stdlib.devices import discover
    from loopty.stdlib.staging import Pipeline

    device = next((d for d in discover(opencl=True) if d.key == key), None)
    if not device or not device.fp64 or device.key == "cpu":
        raise ValueError("select an OpenCL device with double precision")
    i = dot.i
    s = Schedule(dot, target="opencl").split(i, 64).on_groups(i.outer).on_items(i.inner)
    stream = Pipeline(
        s,
        device.queue(),
        rows=rows,
        slots=slots,
        fixed={"w": weights},
        outputs={"total": ((), np.float64)},
    )
    return lambda x: stream(x=x)["total"]


def tiles():
    return TileProgram(multiply, row_sum)


def share(x, w, peer, *, interrupt=False):
    # Commit complete row ranges only. On a disconnected session replay
    # just the unfinished suffix locally. Arithmetic errors must propagate.
    result = np.empty(len(x))
    size = min(4096, (len(x) + 1) // 2)
    task = tiles()
    for a in range(0, len(x), size):
        b = min(len(x), a + size)
        try:
            if interrupt and a:
                raise ConnectionError("simulated lost worker")
            result[a:b] = task.run(
                x=x[a:b],
                w=w,
                block=(size, (len(w) + 1) // 2),
                workers=(None, peer),
                reassociate=True,
            )
        except (ConnectionError, TimeoutError, EOFError):
            result[a:] = cpu(fused())(x[a:], w)
            return result, a
    return result, len(x)


# 3. Price complete, measured trials on existing hardware. The operator
# controls the bounded search. All candidates use the same volume of data.
def frontier(trials, deadline, minimum=0):
    # Reprice stored measurements without running a kernel. Keep options
    # that improve on every faster option's price. Require all validation
    # samples to meet the deadline. This is an empirical filter only.
    if deadline <= 0 or minimum < 0:
        raise ValueError("invalid time budget")
    options = []
    for t in trials:
        ns = median(t["validation_ns"])
        if max(t["validation_ns"]) <= deadline:
            cost = Rate(t["hourly"], minimum_ns=minimum).charge(ns)
            options.append((ns, cost, t["name"]))
    result = []
    for option in sorted(options):
        if not result or option[1] < result[-1][1]:
            result.append(option)
    return result


def tune(x, w, key=None):
    # Reverse the waves in a fresh allocation for validation so both
    # versions must return each answer at the new location.
    held = x[::-1].copy()
    expected = reference(x, w)
    now = int(time())
    market = Market(quotas={"lab": 1}, cap_nano_usd=50_000_000)
    trials = []

    def measure(name, build, hourly):
        offer = Offer(name, Rate(hourly), 1, "lab", 1, 2**31, now, now + 900)
        request = Reservation(
            offer, 10 * SECOND, 3 * x.nbytes + 2 * w.nbytes + 2 * expected.nbytes
        )
        with market.reserve(request, deadline_ns=10 * SECOND):
            start = perf_counter_ns()
            run = build()
            np.testing.assert_array_equal(run(x), expected)
            setup = perf_counter_ns() - start

            def sample_call(data, answer):
                before = perf_counter_ns()
                y = run(data)
                elapsed = perf_counter_ns() - before
                np.testing.assert_array_equal(y, answer)
                return elapsed

            training = [sample_call(x, expected) for _ in range(3)]
            validation = [sample_call(held, expected[::-1]) for _ in range(7)]
            del run
        trials.append(
            dict(
                name=name,
                hourly=hourly,
                setup_ns=setup,
                training_ns=training,
                validation_ns=validation,
                receipt=asdict(market.receipts[-1]),
                search_nano_usd=market.receipts[-1].cost(),
            )
        )
        return median(training)

    # Compare the original and rewritten loop. Try a row split on the
    # stronger parent. Keep exploration policy out of kernel definitions.
    def native(s):
        run = cpu(s)
        return lambda data: run(data, w)

    base = measure("materialized", lambda: native(Schedule(load)), 63_144_000)
    inline = measure("fused", lambda: native(fused()), 63_144_000)
    if inline <= base:
        measure("direct", lambda: native(Schedule(dot)), 63_144_000)
    if key:
        # Measure both one and two slots. Try a third slot at the faster
        # chunk size. All times include transfers into and out of the device.
        def option(rows, slots):
            return measure(
                f"opencl-{rows}-{slots}",
                lambda: accelerator(key, w, rows, slots),
                233_144_000,
            )

        sizes = sorted({max(1, (len(x) + 3) // 4), max(1, (len(x) + 7) // 8)})
        best = min((option(rows, slots), rows) for rows in sizes for slots in (1, 2))
        option(best[1], 3)
    return trials


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    action = cli.add_mutually_exclusive_group()
    action.add_argument("--csv", type=Path)
    action.add_argument(
        "--simulate", nargs=2, type=int, metavar=("WAVES", "CATEGORIES")
    )
    action.add_argument(
        "--replay",
        type=Path,
        help="apply billing and deadline settings to a saved trial report",
    )
    action.add_argument("--worker", action="store_true")
    cli.add_argument("--example", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--minutes", type=int, default=90)
    cli.add_argument("--crew", type=int, default=4)
    cli.add_argument(
        "--tune", action="store_true", help="time and validate candidate schedules"
    )
    cli.add_argument("--device", help="OpenCL selector for tuning, e.g. opencl:0:0")
    cli.add_argument(
        "--deadline-ms",
        type=int,
        default=200,
        help="maximum duration of each validation run in milliseconds",
    )
    cli.add_argument(
        "--minimum-ms",
        type=int,
        default=0,
        help="minimum billable time per run in milliseconds",
    )
    cli.add_argument("--save", type=Path)
    cli.add_argument("--ssh")
    cli.add_argument("--directory", default="loopty-worker")
    cli.add_argument(
        "--interrupt",
        action="store_true",
        help="simulate a worker disconnect after the first block",
    )
    args = cli.parse_args()
    if args.worker:
        tiles().serve(__file__)
        return
    if args.replay:
        trials = json.loads(args.replay.read_text())["trials"]
    else:
        if args.example:
            if args.csv and args.example.resolve() == args.csv.resolve():
                cli.error("choose a separate output file for the example")
            write(args.example, sample())
        if args.simulate:
            n, m = args.simulate
            if min(n, m) < 1 or n * m > 24_000_000:
                cli.error("use positive dimensions with at most 24 million entries")
            rng = np.random.default_rng(52)
            labels = [f"wave-{i}" for i in range(n)]
            x = rng.integers(0, 6, (n, m)).astype(float)
            w = rng.integers(5, 100, m).astype(float)
        elif args.csv:
            with args.csv.open(newline="", encoding="utf-8-sig") as f:
                labels, x, w = unpack(list(csv.reader(f)))
        else:
            labels, x, w = unpack(sample())
        expected = reference(x, w)
        if args.ssh or args.interrupt:
            with Worker(
                __file__, host=args.ssh, directory=args.directory
            ).connect() as peer:
                total, done = share(x, w, peer, interrupt=args.interrupt)
                print("Waves completed with the worker", done)
        else:
            total = cpu(fused())(x, w)
        np.testing.assert_array_equal(total, expected)
        rows = list(staffing(labels, total, args.crew, args.minutes))
        print(sum(row[3] > 0 for row in rows[1:]), "of", len(x), "waves over capacity")
        for row in sorted(rows[1:], key=lambda r: -r[1])[:5]:
            print(
                row[0],
                "crew lower bound",
                row[2],
                "shortfall in person-seconds",
                row[3],
            )
        if args.output:
            write(args.output, rows)
        if not (args.tune or args.device):
            return
        trials = tune(x, w, args.device)
        if args.save:
            args.save.write_text(
                json.dumps(dict(shape=x.shape, trials=trials), indent=2) + "\n"
            )
    print("Estimated search cost (nano-USD)", sum(t["search_nano_usd"] for t in trials))
    options = frontier(trials, args.deadline_ms * 10**6, args.minimum_ms * 10**6)
    print(
        "Warm runs (median ns, estimated nano-USD, schedule)",
        options or "none met the deadline",
    )


if __name__ == "__main__":
    main()
