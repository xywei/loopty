"""sensor calibration. Calibrate simultaneous sensor readings.

Save this file and run python sensor_calibration.py with Loopty, Lanky, NumPy and
a C compiler. Add --source to inspect the C. Add --trace to generate
and test an additional Python program using the optional Pytato package.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, library
from loopty.backends.executor import emit_code


# 1. Start with ordinary array arithmetic. Rows are times, columns are
# sensors. gain and bias have one entry per sensor. Broadcasting means
# the same three entries apply to every row. The operators work on both
# NumPy and symbolic arrays, so this formula needs no calls on xp.
def volts(xp, raw, gain, bias):
    scaled = raw * gain
    return scaled + bias


def readings():
    # A 12-bit converter supplies integers from 0 through 4095. The
    # device stores gains and offsets as integer multiples of 1/1024.
    return dict(
        raw=np.array([[0.0, 12.0, 8.0], [512.0, 1024.0, 2048.0], [4095.0, 7.0, 1.0]]),
        gain=np.array([1.0, 2.0, 3.0]) / 1024,
        bias=np.array([0.0, -8.0, 4.0]) / 1024,
    )


# 2. Spell out the same formula once per output. This version accepts
# different numbers of times (m) and sensors (n). Keeping both operations
# in one assignment lets the schedule select a fused implementation.
@kernel
def calibrate(
    raw: Arr[Fin[m], Fin[n], Real],
    gain: Arr[Fin[n], Real],
    bias: Arr[Fin[n], Real],
    result: Arr[Fin[m], Fin[n], Real],
):
    for i, j in result.dom:
        result[i, j] = raw[i, j] * gain[j] + bias[j]


# 3. A fused multiply-add (FMA) rounds once, after the addition. This
# declaration pairs the C symbol with its intended scalar expression.
# Loopty can decide whether the expression matches. The target symbol's
# behavior remains a separate assumption with a declared error allowance.
@library(c="fma", within=1e-14)
def fused(value: Real, factor: Real, offset: Real) -> Real:
    return value * factor + offset


def schedule():
    k = calibrate
    plan = Schedule(k).implement(k.result, using=fused, inputs=(k.raw, k.gain, k.bias))
    # 4. Split time into pairs. Time i belongs to pair i//2 at position
    # i%2. Three rows give two complete positions and one final position.
    # Only existing rows run. All writes have distinct (i,j) coordinates.
    return plan.split(k.i, 2)


def walkthrough():
    plan = schedule()
    for i in (1, 2):
        yield plan.explain(point={"i": i, "j": 1}, sizes={"m": 3, "n": 3})


def implementation():
    facts = {f.kind: f.status.value for f in schedule().facts()}
    return {
        "Formula match": f"{facts['implementation-match']} by substituting the reads.",
        "C library agreement": f"{facts['implementation']} for the selected symbol.",
    }


def check(data, *, source=False):
    # 5. For these sensor settings the product numerator is at most
    # 4095*3. After adding the bias its magnitude is at most 4095*3+8.
    # Each intermediate divided by 1024 is exactly representable as a
    # binary double. Both rounding orders must agree on these readings.
    expected = volts(np, **data)
    plan = schedule()
    out = np.empty_like(expected)
    for candidate in (Schedule(calibrate), plan):
        out.fill(np.nan)
        candidate.compiled()(**data, result=out)
        np.testing.assert_array_equal(out, expected)
    if source:
        print(emit_code(plan))
    print("Calibrated volts", out)
    for fact in plan.facts():
        print(fact.kind, fact.status.value)
    return out


def trace(data):
    # 6. Optional alternative. Run the exact array function on symbolic
    # placeholders to get a Python program specialized to these shapes.
    # It has separate multiplication and addition kernels. Inspect and
    # execute the generated program here. The explicit FMA schedule above
    # belongs to the one-assignment version and remains an independent test.
    from lanky.check import import_path

    from loopty.ir.xp import program_source

    code = program_source(volts, **data)
    print(code)
    with TemporaryDirectory() as directory:
        path = Path(directory) / "sensor_program.py"
        path.write_text(code)
        program = import_path(str(path)).volts
        expected = volts(np, **data)
        out = np.full_like(expected, np.nan)
        Schedule(program).compiled()(**data, result=out)
        np.testing.assert_array_equal(out, expected)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="store_true")
    parser.add_argument("--trace", action="store_true")
    args = parser.parse_args()
    data = readings()
    check(data, source=args.source)
    if args.trace:
        trace(data)
