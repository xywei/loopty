"""Compare table storage, substitution and tiled consumption on the C target.

A stored table has one writer per cell. Before timing, check coverage of
reads, write uniqueness, input lifetime and cast order from the schedule's
ledger. These are whole tables, so there is no rotating window or modulo
reuse. The row reduction has just one output loop and splits it into tiles.
Gaussian pairs tile the element and node loops together.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from lanky.check import import_path
from lanky.ledger import STATUS_STRENGTH, Ledger, Status

from benchmarks.experiments.egraphs import RewriteSearch, propose
from benchmarks.experiments.search import recipe_of
from benchmarks.experiments.timing import prepare, timed
from loopty import Schedule
from loopty.verify.proof_gate import proof_gate


def workload(name, rows, columns, tile):
    """Build three placements of the same replayed mathematical term."""
    here = Path(__file__).resolve().parent
    if name == "weighted_rows":
        bench = import_path(str(here / "egraph_search.py"))
        fn = bench.weighted_rows
        base = Schedule(fn, target="c")
        replay = propose(base, RewriteSearch(fn.y, (bench.collect,)))
        if replay is None:
            raise RuntimeError("no factoring replay for weighted_rows")
        table = replay.precompute(fn.y, over=(fn.j,), name="U")
        recompute = table.substitute(table.U)
        tiled = table.split(fn.i, tile)
        data = bench.fixture(fn, rows, columns)
        check = bench.fixture(fn, 5, 7)
        expected = data["x"] @ (data["a"] + data["b"])
        storage = "U"
    elif name == "pairs":
        bench = import_path(str(here / "gaussian_pair_rewrite.py"))
        fn = bench.pairs
        base = Schedule(fn, target="c")
        table = bench.replay(base).precompute(fn.y, over=(fn.cls, fn.q, fn.s), name="G")
        recompute = table.substitute(table.G)
        tiled = table.tile(fn.e, fn.q, tile, 2)
        data = bench.fixture(elements=rows, columns=columns)
        check = bench.fixture()
        expected = bench.reference(**data)
        storage = "G"
    else:
        raise ValueError(name)
    plans = dict(precomputed=table, recomputed=recompute, tiled=tiled)
    return plans, storage, base.example(**check), check, data, expected


def verify_rows(name, facts):
    """Require effective evidence for every applicable placement obligation."""
    required = {
        ("precompute", kind)
        for kind in (
            "rewrite",
            "in-bounds",
            "single-assignment",
            "definedness",
            "monotone",
        )
    }
    if name == "recomputed":
        required.add(("recompute", "rewrite"))
    if name == "tiled":
        required.update({("cast", "bijective"), ("cast", "monotone")})
    ledger = Ledger(facts)
    seen = set()
    for fact in facts:
        key = (fact.id.partition(":")[0], fact.kind)
        if key in required:
            strength = ledger.support(fact).effective
            if STATUS_STRENGTH[strength] < STATUS_STRENGTH[Status.DECIDED]:
                raise ValueError(f"{name}: {key} only {strength.value}")
            seen.add(key)
    if missing := required - seen:
        raise ValueError(f"{name}: missing storage or order evidence {sorted(missing)}")
    return sorted(f"{step}.{kind}" for step, kind in seen)


def checked_calls(name, rows, columns, tile):
    plans, storage, base, check, data, expected = workload(name, rows, columns, tile)
    baseline = base.facts()
    calls = {}
    records = {}
    for placement, schedule in plans.items():
        reason, weakest, facts = proof_gate(
            schedule.example(**check), baseline, minimum="tested"
        )
        if reason:
            raise ValueError(f"{placement}: {reason}")
        checks = verify_rows(placement, facts)
        keeps_table = placement != "recomputed"
        logical = storage in dict(schedule.term.temporaries)
        physical = storage in schedule.kernel.default_entrypoint.temporary_variables
        if logical != keeps_table or physical != keeps_table:
            raise ValueError(f"{placement}: unexpected table allocation for {storage}")
        artifact, _ = schedule.artifact_facts(check)
        if artifact.status is Status.REFUTED:
            raise ValueError(artifact.statement)
        prepared = prepare(schedule, data)
        output = prepared.results()["y"]
        np.testing.assert_allclose(output, expected, atol=1e-12, rtol=1e-12)
        records[placement] = dict(
            recipe=recipe_of(schedule),
            decided=checks,
            weakest=weakest,
            artifact=artifact.status.value,
            first_call_s=prepared.first_call_seconds,
            max_abs_error=float(np.max(np.abs(output - expected))),
        )
        calls[placement] = prepared
    return calls, records


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", choices=("weighted_rows", "pairs"), default="weighted_rows"
    )
    parser.add_argument("--rows", type=int, default=4096)
    parser.add_argument("--columns", type=int, default=16)
    parser.add_argument("--tile", type=int, default=8)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--repeat", type=int, default=7)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    if min(args.rows, args.columns, args.tile, args.rounds, args.repeat) < 1:
        parser.error("all sizes and repetition counts must be positive")
    calls, records = checked_calls(args.only, args.rows, args.columns, args.tile)
    if not args.check_only:
        times = timed(
            calls,
            resets={k: v.reset for k, v in calls.items()},
            rounds=args.rounds,
            repeat=args.repeat,
            seed=17,
        )
        for placement, timing in times.items():
            records[placement]["warm_wall"] = timing.to_json()
    print(json.dumps(dict(parameters=vars(args), candidates=records)))
