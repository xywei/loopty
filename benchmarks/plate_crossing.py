"""Warm CPU stencil work vs hypothetical global decisions for Step 52.

python -m benchmarks.plate_crossing --sizes 128 512 --thresholds 24 12 6 \
    --intervals 4 16 64 --steps 512 --repeat 3 --output plate.json

Compares times to identify a tick, without returning the state at that tick.
No communication delay, disk checkpoint or inter-process work is simulated.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import numpy as np
from examples.steps.step_52 import plan, reference

POLICIES = (
    "sample",
    "periodic-replay",
    "adaptive-replay",
    "batched-local",
    "adaptive-local",
)


def initial(size, case):
    if size < 24 or case not in ("center", "two"):
        raise ValueError("choose at least 24 rows and a center or two case")
    a = np.zeros((size, size))
    i = size // 2
    a[i - 1 : i + 2, i - 1 : i + 2] = 80
    if case == "two":
        j = size // 4
        a[j - 2 : j + 3, j - 2 : j + 3] = 48
    return a


def spectral(field, tick):
    """Apply the Dirichlet heat propagator via odd extensions and two FFTs per axis."""

    def sine(a, axis):
        zeros = np.take(a, [0], axis=axis) * 0
        odd = np.concatenate((zeros, a, zeros, -np.flip(a, axis=axis)), axis=axis)
        return np.take(
            -0.5 * np.fft.fft(odd, axis=axis).imag,
            np.arange(1, a.shape[axis] + 1),
            axis=axis,
        )

    def transform(a):
        return sine(sine(a, 1), 0)

    h, w = field.shape
    rows = np.cos(np.pi * np.arange(1, h - 1) / (h - 1))
    cols = np.cos(np.pi * np.arange(1, w - 1) / (w - 1))
    eigen = 0.5 + 0.25 * (rows[:, None] + cols[None, :])
    modes = transform(field[1:-1, 1:-1])
    out = np.zeros_like(field)
    out[1:-1, 1:-1] = transform(modes * eigen**tick) * (4 / ((h - 1) * (w - 1)))
    return out


@dataclass(frozen=True)
class Observation:
    first: int | None
    ticks: int
    checks: int
    scans: int
    replay: int


def predict(width, before, peak, goal, cap):
    """Extrapolate the reciprocal peak, capped by the interval budget."""
    if not 0 < goal < peak < before:
        return min(2 * width, cap)
    ahead = width * ((peak - goal) / goal) * (before / (before - peak))
    return max(1, round(min(ahead, cap)))


class Engine:
    """One checkpoint and two scratch fields. Calls write the entire interior."""

    def __init__(self, source, compiled):
        self.fields = [np.zeros_like(source) for _ in range(3)]
        self.calls = {
            (i, j): compiled.prepare(old=x, new=y)
            for i, x in enumerate(self.fields)
            for j, y in enumerate(self.fields)
            if i != j
        }
        self.source = source
        self.peak = float(source.max())
        self.cut = len(source) // 2

    def reset(self):
        np.copyto(self.fields[0], self.source)

    def measure(self, method, cap, goal, limit):
        """Start after reset(). Tick zero is a shared input observation."""
        if self.peak <= goal:
            return Observation(0, 0, 0, 0, 0)
        adaptive = method.startswith("adaptive")
        local = method.endswith("local")
        width = 1 if adaptive else cap
        lo = slot = checks = scans = replay = 0
        prev = self.peak
        while lo < limit:
            width = min(width, limit - lo)
            hi = lo + width
            # Keep slot untouched in replay policies. Alternate the other
            # two buffers so a checkpoint costs no whole-grid copy.
            cursor = slot
            a, b = (i for i in range(3) if i != slot)
            last_a = last_b = lo
            for tick in range(lo + 1, hi + 1):
                self.calls[cursor, a]()
                cursor, a, b = a, b, a
                if local:
                    # Each strip independently records its latest violation.
                    # Its own peak need not be monotone as heat crosses the cut.
                    x = self.fields[cursor]
                    top = float(x[: self.cut].max())
                    bottom = float(x[self.cut :].max())
                    if top > goal:
                        last_a = tick
                    if bottom > goal:
                        last_b = tick
            checks += 1
            scans += width if local else 1
            peak = max(top, bottom) if local else float(self.fields[cursor].max())
            if peak <= goal:
                if local:
                    first = max(last_a, last_b) + 1
                elif method in ("sample", "every"):
                    first = hi
                else:
                    # Invariant: lo is hot, hi is cool. Only the lower
                    # endpoint's field is needed to test another midpoint.
                    right = hi
                    while right - lo > 1:
                        mid = (lo + right) // 2
                        cursor = slot
                        a, b = (i for i in range(3) if i != slot)
                        for _ in range(mid - lo):
                            self.calls[cursor, a]()
                            cursor, a, b = a, b, a
                        replay += mid - lo
                        checks += 1
                        scans += 1
                        if self.fields[cursor].max() <= goal:
                            right = mid
                        else:
                            lo, slot = mid, cursor
                    first = right
                return Observation(first, hi + replay, checks, scans, replay)
            if adaptive:
                width = predict(width, prev, peak, goal, cap)
            lo, slot, prev = hi, cursor, peak
        return Observation(None, limit, checks, scans, replay)


def validate(engine, goal, limit):
    """Check the entire discrete trajectory through its first crossing."""
    engine.reset()
    a = engine.source
    peak = engine.peak
    for t in range(limit + 1):
        if t:
            engine.calls[(t - 1) % 2, t % 2]()
            a = reference(a, 1)
            if a.max() > peak:
                raise ArithmeticError("floating point peak increased")
            peak = float(a.max())
            np.testing.assert_array_equal(engine.fields[t % 2], a)
        if peak <= goal or t == limit:
            break
    error = None
    if len(a) <= 128:
        independent = spectral(engine.source, t)
        np.testing.assert_allclose(independent, a, rtol=1e-11, atol=1e-11)
        error = float(np.abs(a - independent).max())
    return (t if peak <= goal else None), error


def experiment(engine, goal, steps, intervals, repeat):
    first, error = validate(engine, goal, steps)
    variants = [("every", 1), *((p, k) for k in intervals for p in POLICIES)]
    times = {v: [] for v in variants}
    counts = {}
    rng = np.random.default_rng(52)
    for trial in range(repeat + 1):
        for i in rng.permutation(len(variants)):
            v = method, interval = variants[i]
            engine.reset()
            start = perf_counter_ns()
            observed = engine.measure(method, interval, goal, steps)
            elapsed = perf_counter_ns() - start
            expected = first
            if method == "sample" and first is not None:
                expected = min(steps, ((first + interval - 1) // interval) * interval)
            if observed.first != expected or observed != counts.setdefault(v, observed):
                raise AssertionError((v, observed, expected))
            if trial:
                times[v].append(elapsed)
    rows = []
    for (method, interval), obs in counts.items():
        row = dict(method=method, interval=interval, **asdict(obs))
        row.update(
            extra_ticks=obs.ticks - (steps if first is None else first),
            median_ns=median(times[method, interval]),
            samples_ns=times[method, interval],
        )
        rows.append(row)
    rows.sort(key=lambda r: (r["interval"], r["method"]))
    return dict(threshold=goal, reference=first, spectral_max_error=error, rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[128, 512])
    parser.add_argument(
        "--cases", nargs="+", choices=("center", "two"), default=["center", "two"]
    )
    parser.add_argument("--intervals", nargs="+", type=int, default=[4, 16, 64])
    parser.add_argument("--thresholds", nargs="+", type=float, default=[24, 12, 6])
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.intervals + [args.steps, args.repeat]) < 1 or min(args.sizes) < 24:
        parser.error("positive intervals, steps and repeats and sizes >=24 required")
    if any(not math.isfinite(x) or x < 0 for x in args.thresholds):
        parser.error("expected finite nonnegative thresholds")
    if len(set(args.intervals)) != len(args.intervals):
        parser.error("intervals must be unique")
    compiled = plan().compiled()
    results = []
    for n in args.sizes:
        for case in args.cases:
            engine = Engine(initial(n, case), compiled)
            for goal in args.thresholds:
                result = experiment(
                    engine, goal, args.steps, args.intervals, args.repeat
                )
                results.append(dict(size=n, case=case, **result))
    report = json.dumps(
        dict(
            python=platform.python_version(),
            numpy=np.__version__,
            machine=platform.machine(),
            steps=args.steps,
            repeat=args.repeat,
            results=results,
        ),
        indent=2,
        allow_nan=False,
    )
    if args.output:
        args.output.write_text(report + "\n")
    else:
        print(report)


if __name__ == "__main__":
    main()
