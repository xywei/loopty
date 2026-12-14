"""Measure cold construction of a family of unrolled Newton iterations.

Run from a checkout: python -m benchmarks.cold_schedule --statements 3 32 64 110

Use the same script and installed dependencies at each revision. Each count
includes initialization and runs in a new process with an empty cache. Times
exclude Python startup, imports, source generation and output verification.
Compilation includes creation of the checked C callable. The first call
is reported separately in case a backend defers any work until invocation.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def source(statements: int) -> str:
    if statements < 1:
        raise ValueError("at least one statement is required")
    return (
        """from __future__ import annotations
from lanky.prelude import Real
from loopty import Arr, Fin, kernel

@kernel
def newton(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):
    for i in y.dom:
        y[i] = 1.0
"""
        + "        y[i] = 0.5 * (y[i] + x[i] / y[i])\n" * (statements - 1)
    )


def measure(count: int, *, smoke: bool = False) -> dict:
    import numpy as np
    from lanky.check import import_path

    from loopty import Schedule

    with TemporaryDirectory() as work:
        path = Path(work) / "unrolled.py"
        path.write_text(source(count))
        newton = import_path(path).newton
        x = np.array([0.25, 1.0, 2.0, 9.0])
        y = np.empty_like(x)
        clock = (lambda: 0.0) if smoke else perf_counter
        start = clock()
        schedule = Schedule(newton, target="c")
        scheduled = clock()
        run = schedule.compiled()
        compiled = clock()
        run(x=x, y=y)
        finished = clock()
        reference = np.ones_like(x)
        for _ in range(count - 1):
            reference = 0.5 * (reference + x / reference)
        np.testing.assert_allclose(y, reference, rtol=1e-14, atol=0)
        if schedule.cached or len(schedule.term.stmts) != count:
            raise RuntimeError(
                "expected the requested statement count and a cold build"
            )
        result = dict(statements=count, verified=True)
        if not smoke:
            result.update(
                schedule_seconds=scheduled - start,
                compile_seconds=compiled - scheduled,
                first_call_seconds=finished - compiled,
            )
        return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--statements", type=int, nargs="+", default=[3])
    parser.add_argument(
        "--smoke", action="store_true", help="three statements, untimed"
    )
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker is not None:
        print(json.dumps(measure(args.worker, smoke=args.smoke)), flush=True)
    else:
        for size in [3] if args.smoke else args.statements:
            with TemporaryDirectory() as cache:
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--worker",
                        str(size),
                        *(["--smoke"] if args.smoke else []),
                    ],
                    check=True,
                    env=dict(
                        os.environ,
                        LOOPTY_BUILD_CACHE="off",
                        XDG_CACHE_HOME=cache,
                        CCACHE_DISABLE="1",
                    ),
                )
