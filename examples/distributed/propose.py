"""Check a proposed reordering of the exchange using the original events."""

import json
import sys

from examples.distributed.exchange import MATCHES, exchange

from loopty.pipeline.execution import ExecutionPlan
from loopty.stdlib.progress import check_progress


def reorder(positions):
    source = exchange(early_wait=True)
    if (
        not isinstance(positions, list)
        or not all(type(i) is int for i in positions)
        or sorted(positions) != list(range(1, len(source.events) + 1))
    ):
        raise ValueError("expected a permutation of event positions")
    ordered = sorted(zip(positions, source.events, strict=True))
    candidate = source.transform(
        lambda plan: ExecutionPlan(tuple(e for _, e in ordered), plan.syncs)
    )
    check_progress(candidate, MATCHES).require()
    return candidate


if __name__ == "__main__":
    plan = reorder(json.load(sys.stdin))
    for rank in ("0", "1"):
        print(rank, *(e.name for e in plan.events if e.agent == rank))
