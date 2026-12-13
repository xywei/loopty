"""Compare guarded QBX rewrites to the source and check scalar search coverage.

The single-layer integrand uses complex division and a nested reduction. A
conditional theorem can be tried as an explicit schedule without asserting
its hypothesis throughout an e-graph.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from lanky.check import import_path

from benchmarks.experiments.egraphs import RewriteSearch, propose
from benchmarks.experiments.search import search
from loopty import Schedule


def compare(panels):
    example = Path(__file__).resolve().parents[1] / "examples/layer_potential.py"
    layer = import_path(str(example))
    fn = layer.single_layer
    curve = layer.starfish(panels)
    inputs = layer.arguments(curve, "inside", layer.density(curve["y"]))
    small = layer.example_inputs()["single_layer"]
    check = {name: value[:3].copy() for name, value in small.items()}
    claims = (layer.conjugate_form, layer.log_of_the_modulus)
    proposal = propose(Schedule(fn), RewriteSearch(fn.out, claims))

    def both(schedule):
        return schedule.rewrite(fn.out, by=claims)

    def tiled(schedule):
        return (
            both(schedule)
            .split(fn.t, 16)
            .tag(fn.t.inner, "ilp")
            .split(fn.s, 256)
            .prioritize(fn.s.outer, fn.t.inner)
        )

    frontier = search(
        fn,
        inputs=inputs,
        accuracy_inputs=check,
        precompute=False,
        minimum_rewrite="tested",
        schedules={
            "conjugate": lambda s: s.rewrite(fn.out, by=claims[0]),
            "log": lambda s: s.rewrite(fn.out, by=claims[1]),
            "both": both,
            "tiled": tiled,
        },
        seed=17,
        budget=5,
    )
    report = frontier.to_json()
    del report["state"]
    report["scalar_proposal"] = proposal is not None
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panels", type=int, default=30)
    args = parser.parse_args()
    if args.panels <= 0:
        parser.error("panels must be positive")
    print(json.dumps(compare(args.panels)))
