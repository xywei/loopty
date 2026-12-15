"""Freeze the pilot's winning cap before testing independent initial fields.

python -m benchmarks.plate_holdout --output holdout.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
from examples.steps.step_52 import plan

from benchmarks.plate_crossing import Engine, experiment


def cases(seed=780451):
    # Deliberate distribution shift from centered 3x3 patches. Heights
    # and positions vary. Overlap takes the larger initial excess.
    rng = np.random.default_rng(seed)
    for i in range(24):
        x = np.zeros((128, 128))
        for _ in range(int(rng.integers(1, 6))):
            a, b = rng.integers(1, 122, size=2)
            h, w = rng.integers(2, 7, size=2)
            patch = x[a : a + h, b : b + w]
            np.maximum(patch, rng.uniform(40.0, 90.0), out=patch)
        yield i, x, float(rng.uniform(8.0, 25.0))


def comparison(results, baseline, seed=5204):
    # Pair by field. Never treat repeated timings of one field as new plates.
    def cost(case, method):
        return next(v["median_ns"] for v in case["rows"] if v["method"] == method)

    ratios = np.array([cost(r, baseline) / cost(r, "adaptive-replay") for r in results])
    draws = np.random.default_rng(seed).choice(
        ratios, (10000, len(ratios)), replace=True
    )
    ci = np.percentile(np.median(draws, axis=1), [2.5, 97.5])
    return dict(
        median=float(np.median(ratios)),
        interval=ci.tolist(),
        wins=int((ratios > 1).sum()),
        pairs=len(ratios),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--seed", type=int, default=780451)
    args = cli.parse_args()
    compiled = plan().compiled()
    results = []
    for i, x, goal in cases(args.seed):
        record = experiment(Engine(x, compiled), goal, 512, [4], 7)
        results.append(dict(field=i, **record))
    summary = {
        k: comparison(results, k) for k in ("every", "periodic-replay", "batched-local")
    }
    print(summary)
    args.output.write_text(
        json.dumps(
            dict(seed=args.seed, summary=summary, results=results),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
