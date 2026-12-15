"""Sixteen-band transmission and threshold classification on the same scans.

python benchmarks/spectral_filter.py --rows 262144 --repeats 7 --save spectral.json
Add --gpu 0:0 for OpenCL on an authorized double-precision device. Uses the
local machine only. Floating-point comparisons have a guard and a decimal
tie break. The envelope inequalities are over reals, not a libm error proof.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.math import exp
from loopty.stdlib.staging import Pipeline

GRID = np.arange(1, 17, dtype=float) / 16
GUARD = 1e-13


@kernel
def direct(x: Arr[Fin[n], Real], rates: Arr[Fin[16], Real], out: Arr[Fin[n], Real]):
    for i in x.dom:
        out[i] = reduce_sum(exp(-x[i] * rates[j]) for j in rates.dom) / 16.0


@kernel
def factored(x: Arr[Fin[n], Real], out: Arr[Fin[n], Real]):
    # Every integer 0..15 has a unique binary expansion. Multiplying these
    # four binomials gives each power exactly once. Shift by one with q.
    # This form remains defined at x=0 where a geometric quotient is 0/0.
    for i in x.dom:
        q = exp(-x[i] / 16.0)
        q2 = q * q
        q4 = q2 * q2
        q8 = q4 * q4
        out[i] = q * (1.0 + q) * (1.0 + q2) * (1.0 + q4) * (1.0 + q8) / 16.0


def schedule(op, width=0):
    if not width:
        return Schedule(op)
    i = op.i
    return (
        Schedule(op, target="opencl")
        .split(i, width)
        .on_groups(i.outer)
        .on_items(i.inner)
    )


def native(op, **fixed):
    call = schedule(op).compiled()

    def evaluate(x):
        out = np.empty_like(x)
        call(x=x, out=out, **fixed)
        return out

    return evaluate


def accelerator(queue, op, n, **fixed):
    buffers = Pipeline(
        schedule(op, 64), queue, rows=n, fixed=fixed, outputs={"out": ((), np.float64)}
    )
    return lambda x: buffers(x=x)["out"]


# Pure-water absorption coefficients in inverse metres, 400:20:700 nm.
# NASA Ocean Optics Protocols vol. IV erratum, table 1.1, Pope and Fry.
# https://oceandata.sci.gsfc.nasa.gov/files/resources/docs/technical/volivch1err1.pdf
WATER = np.array(
    [
        0.00663,
        0.00454,
        0.00635,
        0.00979,
        0.0127,
        0.0204,
        0.0409,
        0.0474,
        0.0619,
        0.0896,
        0.2224,
        0.2755,
        0.3108,
        0.410,
        0.465,
        0.624,
    ]
)


def reference(x, rates):
    """Independent 16-term FP64 NumPy expression with bounded scratch."""
    out = np.empty_like(x)
    for start in range(0, len(x), 8192):
        part = slice(start, start + 8192)
        out[part] = np.exp(-x[part, None] * rates).mean(axis=1)
    return out


def geometric(x):
    q = np.exp(-x / 16)
    q2 = q * q
    q4 = q2 * q2
    return q * (1 + q) * (1 + q2) * (1 + q4) * (1 + q4 * q4) / 16


def _calibration(rates, threshold):
    rates = np.asarray(rates, dtype=float)
    if (
        rates.shape != (16,)
        or not np.isfinite(rates).all()
        or np.any(rates < 1e-10)
        or np.any(rates > 1e10)
    ):
        raise ValueError("supply 16 positive rates in [1e-10, 1e10]")
    if not 1e-8 <= threshold <= 1 - 1e-8:
        raise ValueError("use a threshold in [1e-8, 1-1e-8]")
    return rates


def _below(depth, rates, target):
    """Independent high-precision decision on exact binary64 inputs."""
    with localcontext() as ctx:
        ctx.prec = 70
        x = Decimal.from_float(float(depth))
        mean = sum((-x * Decimal.from_float(float(r))).exp() for r in rates) / 16
        return mean < Decimal.from_float(float(target))


def classify(x, values, rates, target):
    """Refine near ties instead of silently trusting an FP64 comparison."""
    decision = values < target
    for i in np.flatnonzero(np.abs(values - target) <= GUARD):
        decision[i] = _below(x[i], rates, target)
    return decision


def _inverse(rates, target):
    # Positive coefficients give a strictly decreasing continuous mean.
    # At -log(target)/min(rates) even the slowest component is at target.
    # First get a tight bracket cheaply. Then move to adjacent floats on
    # opposite sides using 70-digit decisions. Re-bracket if FP64 evaluation
    # rounded close enough to put both endpoints on the same side.
    lo, hi = 0.0, 2 * -math.log(target) / min(rates)
    for _ in range(120):
        mid = lo + (hi - lo) * 0.5
        if mid == lo or mid == hi:
            break
        value = math.fsum(math.exp(-mid * r) for r in rates) / 16
        if value < target:
            hi = mid
        else:
            lo = mid
    step = hi - lo
    while _below(lo, rates, target):
        lo = max(0.0, lo - step)
        step *= 2
    while not _below(hi, rates, target):
        hi += step
        step *= 2
    while True:
        mid = lo + (hi - lo) * 0.5
        if mid == lo or mid == hi:
            return hi
        if _below(mid, rates, target):
            hi = mid
        else:
            lo = mid


def inverse(rates, target=0.5):
    """First passing binary64 depth under the decimal test. Use x >= cut."""
    return _inverse(_calibration(rates, target), target)


@dataclass(frozen=True)
class Envelope:
    """Bounds computed once for a positive, fixed 16-band calibration."""

    slow: float
    fast: float
    reject_until: float
    accept_from: float

    @classmethod
    def build(cls, rates, target=0.5):
        ratios = _calibration(rates, target) / GRID
        slow = math.nextafter(min(ratios), 0.0)
        fast = math.nextafter(max(ratios), math.inf)
        # For x>=0, T_grid(fast*x) <= T_actual(x) <= T_grid(slow*x).
        # x below the first cut fails even for fast absorption. At the
        # second cut it passes even for slow absorption. Guard both.
        return cls(
            slow,
            fast,
            _inverse(GRID * fast, target + GUARD),
            _inverse(GRID * slow, target - GUARD),
        )

    def masks(self, x):
        return x >= self.accept_from, x >= self.reject_until

    def evaluate(self, x, factor, target=0.5):
        # Per-ray control without amortizing the two inverse calculations.
        return (
            factor(self.slow * x) < target - GUARD,
            factor(self.fast * x) < target + GUARD,
        )


@dataclass(frozen=True)
class Table:
    """Uniform-grid linear interpolation with a real-arithmetic error bound."""

    values: np.ndarray
    limit: float
    error: float

    @classmethod
    def build(cls, rates, limit, cells=4096):
        if (
            not math.isfinite(limit)
            or limit <= 0
            or type(cells) is not int
            or cells < 1
        ):
            raise ValueError("expected positive depth limit and interval count")
        rates = _calibration(rates, 0.5)
        values = reference(np.linspace(0, limit, cells + 1), rates)
        # For x>=0, 0 <= T''(x) <= mean(rates**2), so a chord
        # overestimates T by at most h² max(T'')/8 in real arithmetic.
        return cls(
            values, limit, float((limit / cells) ** 2 * np.mean(rates * rates) / 8)
        )

    def masks(self, x, target=0.5):
        cells = len(self.values) - 1
        z = np.clip(x, 0, self.limit) * (cells / self.limit)
        i = np.minimum(z.astype(np.intp), cells - 1)
        y = self.values[i]
        upper = y + (z - i) * (self.values[i + 1] - y)
        valid = (x >= 0) & (x <= self.limit)
        return (
            valid & (upper < target - GUARD),
            ~valid | (upper - self.error < target + GUARD),
        )


def fallback(x, masks, run, rates, target=0.5):
    """Evaluate only ambiguous depths via the native sum and refine ties."""
    decision, possible = masks
    unknown = possible & ~decision
    if unknown.any():
        part = x[unknown]
        decision[unknown] = classify(part, run(part), rates, target)
    return decision


def _timed(build):
    start = perf_counter_ns()
    value = build()
    return value, perf_counter_ns() - start


def study(rates, max_depth, rows, repeats, *, seed=71, queue=None, target=0.5):
    """Pair all methods on identical scans. Report setup and warm cost separately."""
    rates = _calibration(rates, target)
    setup = {}
    cut, setup["inverse"] = _timed(lambda: inverse(rates, target))
    bounds, setup["envelope"] = _timed(lambda: Envelope.build(rates, target))
    table, setup["table"] = _timed(lambda: Table.build(rates, max_depth))
    run, setup["native"] = _timed(lambda: native(direct, rates=rates))
    factor, setup["native_factor"] = _timed(lambda: native(factored))
    regress = {"numpy": lambda x: reference(x, rates), "native": run}
    grid = np.array_equal(rates, GRID)
    if grid:
        regress.update(numpy_factor=geometric, native_factor=factor)
    if queue is not None:
        regress["gpu"], setup["gpu"] = _timed(
            lambda: accelerator(queue, direct, rows, rates=rates)
        )
        if grid:
            regress["gpu_factor"], setup["gpu_factor"] = _timed(
                lambda: accelerator(queue, factored, rows)
            )
    decisions = {
        "native_decide": lambda x: classify(x, run(x), rates, target),
        "evaluate_bounds": lambda x: fallback(
            x, bounds.evaluate(x, factor, target), run, rates, target
        ),
        "cut_bounds": lambda x: fallback(x, bounds.masks(x), run, rates, target),
        "inverse": lambda x: x >= cut,
        "table": lambda x: fallback(x, table.masks(x, target), run, rates, target),
    }
    if grid:
        decisions["factor_decide"] = lambda x: classify(x, factor(x), rates, target)

    rng = np.random.default_rng(seed)

    def scan(x):
        expected = reference(x, rates)
        gold = classify(x, expected, rates, target)
        passed, possible = bounds.masks(x)
        ambiguous = int(np.count_nonzero(possible & ~passed))
        table_pass, table_possible = table.masks(x, target)
        methods = regress | decisions
        trials = {}
        for name, evaluate in methods.items():
            _, warm = _timed(lambda: evaluate(x))
            trials[name] = {"first_ns": warm, "samples_ns": []}
        a, b = bounds.evaluate(x, factor, target)
        for _ in range(repeats):
            for name in rng.permutation(list(methods)):
                fn = methods[name]
                answer, elapsed = _timed(lambda: fn(x))
                trial = trials[name]
                trial["samples_ns"].append(elapsed)
                if name in regress:
                    np.testing.assert_allclose(
                        answer, expected, rtol=1e-13, atol=1e-15, equal_nan=False
                    )
                    trial["max_abs_error"] = float(np.max(np.abs(answer - expected)))
                else:
                    trial["wrong"] = int(np.count_nonzero(answer != gold))
                    np.testing.assert_array_equal(answer, gold)
        for trial in trials.values():
            trial["median_ns"] = median(trial["samples_ns"])
        return dict(
            passing=int(gold.sum()),
            ambiguous=ambiguous,
            table_ambiguous=int(np.count_nonzero(table_possible & ~table_pass)),
            evaluated_ambiguous=int(np.count_nonzero(b & ~a)),
            refined=int(np.count_nonzero(np.abs(expected - target) <= GUARD)),
            trials=trials,
        )

    uniform = rng.uniform(0, max_depth, rows)
    boundary = rng.uniform(max(0.0, cut - 0.002), cut + 0.002, rows)
    return dict(
        rates=rates.tolist(),
        threshold=target,
        max_depth=max_depth,
        cut=cut,
        bounds=[bounds.reject_until, bounds.accept_from],
        setup_ns=setup,
        table_cells=len(table.values) - 1,
        table_error=table.error,
        uniform=scan(uniform),
        boundary=scan(boundary),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--rows", type=int, default=262144)
    p.add_argument("--repeats", type=int, default=7)
    p.add_argument("--seed", type=int, default=71)
    p.add_argument("--gpu")
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    if min(args.rows, args.repeats) < 1:
        p.error("expected positive rows and repeats")
    queue = None
    if args.gpu:
        import pyopencl as cl

        i, j = map(int, args.gpu.split(":"))
        if min(i, j) < 0:
            p.error("expected nonnegative platform and device indices")
        device = cl.get_platforms()[i].get_devices()[j]
        if not device.type & cl.device_type.GPU or not device.double_fp_config:
            p.error("expected an FP64 GPU")
        queue = cl.CommandQueue(cl.Context([device]))
    report = dict(
        seed=args.seed,
        rows=args.rows,
        repeats=args.repeats,
        guard=GUARD,
        numpy=np.__version__,
        cases={},
    )
    if queue is not None:
        report["driver"] = queue.device.driver_version
    for name, rates, unit, limit in [
        ("grid", GRID, "mm", 5),
        ("jitter", GRID * (1 + 0.01 * np.sin(np.arange(1, 17))), "mm", 5),
        ("water", WATER, "m", 50),
    ]:
        result = study(
            rates, limit, args.rows, args.repeats, seed=args.seed, queue=queue
        )
        report["cases"][name] = dict(unit=unit, **result)
        for scan in ("uniform", "boundary"):
            row = result[scan]
            print(
                name,
                scan,
                "ambiguous",
                row["ambiguous"],
                "medians (ns)",
                {k: v["median_ns"] for k, v in row["trials"].items()},
                flush=True,
            )
    if args.save:
        args.save.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
