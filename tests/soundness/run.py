"""Random kernels from the command line: ``python tests/soundness/run.py``.

    python tests/soundness/run.py --seeds 0:200 --jobs 4
    python tests/soundness/run.py --seeds 0:2000 --methods split,fuse --steps 4
    python tests/soundness/run.py --seeds 0:100 --opencl

Each seed is one kernel. It is compared as it stands, and then after some of the
steps of each method. The run ends with the counts for each method and exits
with 1 if a result was wrong; ``known.py`` has the wrong results that have an
issue, which are only counted. ``--broken`` also prints errors that are no refusals.
"""

from __future__ import annotations

import argparse
import collections
import json
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

if __name__ == "__main__":
    sys.path[:0] = [str(up) for up in Path(__file__).resolve().parents[1:3]]

from loopty.verify.random_kernels.families import FITS, family_of, kernel_of
from loopty.verify.random_kernels.kernels import parts
from soundness.check import check, open_queue, report, smallest
from soundness.known import known
from soundness.transforms import DEVICE, STEPS, steps_for


def trials(seed: int, methods: list[str], each: int, target: str):
    """The kernel of ``seed`` and the ``(method, step)`` pairs it is tried with."""
    source = kernel_of(seed)
    rng = random.Random(seed)
    names = parts(source)
    found = []
    fits = FITS.get(family_of(seed), methods)
    for method in methods:
        if method not in fits:
            continue
        steps = steps_for(method, names, rng, target)
        most = 4 * each if method.endswith(" loops") else each
        found += [(method, step) for step in rng.sample(steps, min(most, len(steps)))]
    return source, found


def _work(options: argparse.Namespace) -> None:
    """One worker: a line of JSON before and after each trial."""
    queue = open_queue() if options.opencl else None
    first, last, stride = options.work
    end = time.monotonic() + options.seconds
    for seed in range(first, last, stride):
        print(json.dumps({"seed": seed, "method": "compiled", "step": "s"}), flush=True)
        source, found = trials(
            seed, options.methods, options.steps, "opencl" if queue else "c"
        )
        plainly = check(source, "s", queue)
        for method, step in [("compiled", "s"), *found]:
            if time.monotonic() > end:
                return
            if step == "s":
                outcome = plainly
                if method != "compiled":
                    continue
            elif plainly.kind != "agrees":
                break
            else:
                started = {"seed": seed, "method": method, "step": step}
                print(json.dumps(started), flush=True)
                outcome = check(source, step, queue)
            text, kind = "", outcome.kind
            if kind == "wrong" and known(step, source):
                kind = "known"
            if kind == "wrong" or options.broken and kind == "broken":
                small = smallest(source, step, queue, kind)
                text = report(small, step, check(small, step, queue))
            print(json.dumps({
                "seed": seed, "method": method, "step": step, "kind": kind,
                "detail": outcome.detail, "text": text,
            }), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", default="0:50", help="first:last")
    parser.add_argument("--methods", default="", help="comma separated; all without it")
    parser.add_argument("--steps", type=int, default=1, help="steps for each method")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--seconds", type=float, default=3000)
    parser.add_argument("--opencl", action="store_true")
    parser.add_argument("--broken", action="store_true")
    parser.add_argument("--json", default="", help="write every outcome here")
    parser.add_argument("--work", default="", help=argparse.SUPPRESS)
    options = parser.parse_args()
    table = DEVICE if options.opencl else STEPS
    options.methods = [m for m in options.methods.split(",") if m] or sorted(table)
    if options.work:
        options.work = [int(part) for part in options.work.split(":")]
        _work(options)
        return 0
    first, last = map(int, options.seeds.split(":"))
    # files, not pipes: a worker does not wait for this process to read
    outputs = [tempfile.TemporaryFile("w+") for _ in range(options.jobs)]
    workers = [
        subprocess.Popen(
            [sys.executable, __file__, *sys.argv[1:],
             "--work", f"{first + job}:{last}:{options.jobs}"],
            stdout=output,
        )
        for job, output in enumerate(outputs)
    ]
    counts = collections.defaultdict(collections.Counter)
    rows, shown = [], 0
    for worker, output in zip(workers, outputs, strict=True):
        worker.wait()
        output.seek(0)
        lines = [json.loads(line) for line in output if line.startswith("{")]
        done = [row for row in lines if "kind" in row]
        if worker.returncode:
            row = {"method": "compiled", **(lines[-1] if lines else {})}
            row["text"] = f" died with {worker.returncode} at step {row.get('step')}"
            row["kind"] = "wrong"
            done.append(row)
        rows += done
    for row in rows:
        counts[row["method"]][row["kind"]] += 1
        if row["text"]:
            shown += row["kind"] == "wrong"
            print(f"seed {row.get('seed')}{row['text']}")
    if options.json:
        Path(options.json).write_text("\n".join(map(json.dumps, rows)))
    kinds = ("agrees", "refused", "broken", "known", "wrong")
    print(f"{'method':20}" + "".join(f"{kind:>9}" for kind in kinds))
    for method in sorted(counts):
        print(f"{method:20}" + "".join(f"{counts[method][k]:9}" for k in kinds))
    print(f"{len({row.get('seed') for row in rows})} kernels, {shown} wrong")
    return 1 if shown else 0


if __name__ == "__main__":
    sys.exit(main())
