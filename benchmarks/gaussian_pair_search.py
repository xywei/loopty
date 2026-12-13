"""Compare automatic Gaussian pair schedules at equal measurement budgets.

Run python -m benchmarks.gaussian_pair_search --budgets 4 6 [--platform profile.json].
Each line reports one independent search. Existing uses the supplied profile
when available, without rewriting. Tree adds factoring in enumeration order.
Work ranks that same space by estimated operations. Ranked uses the supplied
profile for the factored space and is skipped without a profile. All modes
check accuracy on the same small example, separate from the timed inputs.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from lanky.check import import_path

from benchmarks.experiments.egraphs import RewriteSearch
from benchmarks.experiments.search import search


def compare(*, budgets=(4, 6), platform=None, seed=17, **shape):
    bench = import_path(str(Path(__file__).with_name("gaussian_pair_rewrite.py")))
    rewrite = RewriteSearch(bench.pairs.y, (bench.combine,))
    modes = {
        "existing": {"platform": platform},
        "tree": {"rewrite": rewrite},
        "work": {"rewrite": rewrite, "rank_by_work": True},
    }
    if platform is not None:
        modes["ranked"] = {"rewrite": rewrite, "platform": platform}

    for i, budget in enumerate(budgets):
        if budget < 1:
            raise ValueError("budgets must be positive")
        # Reverse the order to vary which search pays one-time startup costs.
        for mode in reversed(modes) if i % 2 else modes:
            inputs = bench.fixture(seed=seed, **shape)
            accuracy_inputs = bench.fixture(seed=seed)
            start = time.monotonic()
            result = search(
                bench.pairs,
                inputs=inputs,
                accuracy_inputs=accuracy_inputs,
                seed=seed,
                budget=budget,
                **modes[mode],
            )
            elapsed = time.monotonic() - start
            report = result.to_json()
            del report["state"], report["platform"]
            # Compiler diagnostics can contain machine-specific paths.
            for drop in report["dropped"]:
                drop.pop("reason", None)
            yield dict(mode=mode, budget=budget, elapsed=elapsed, **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--platform")
    parser.add_argument("--budgets", nargs="+", type=int, default=[4, 6])
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--elements", type=int, default=4096)
    parser.add_argument("--neighbors", type=int, default=8)
    parser.add_argument("--nodes", type=int, default=6)
    parser.add_argument("--classes", type=int, default=4)
    parser.add_argument("--columns", type=int, default=3)
    for report in compare(**vars(parser.parse_args())):
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
