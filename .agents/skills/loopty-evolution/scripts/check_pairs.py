"""Replay pairs of independent execution plan edits against one parent."""

import argparse
import json
from dataclasses import asdict
from importlib import import_module
from itertools import combinations, islice
from math import comb

from loopty.stdlib.contracts import compare_orders


def report(base, edits, budget):
    if type(budget) is not int or budget < 0:
        raise ValueError("expected a nonnegative comparison budget")
    base.check().require()
    rows = []
    for a, b in islice(combinations(sorted(edits), 2), budget):
        result = compare_orders(base, edits[a], edits[b])
        rows.append(
            dict(
                names=[a, b],
                commutes=result.commutes,
                individually_valid=result.individually_valid,
                routes=[
                    dict(
                        order=names,
                        failed_step=trial.failed_step,
                        refusal=trial.refusal,
                    )
                    for names, trial in (
                        ([a, b], result.forward),
                        ([b, a], result.reverse),
                    )
                ],
            )
        )
    return dict(
        events=[asdict(e) for e in base.events],
        reference=[asdict(e) for e in base.reference],
        syncs=[asdict(s) for s in base.syncs],
        edits=sorted(edits),
        comparisons=rows,
        untried=comb(len(edits), 2) - len(rows),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", help="trusted Python module with base and edits")
    parser.add_argument("--budget", type=int, required=True)
    args = parser.parse_args()
    proposal = import_module(args.module)
    print(json.dumps(report(proposal.base, proposal.edits, args.budget), indent=2))
