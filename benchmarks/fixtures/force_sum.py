"""force sum. Sum opposing forces in a fixed logical order.

Run python force_sum.py for a CPU check. Add --ssh office to share
the four patches with a configured worker running this same file.
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse
from fractions import Fraction
from operator import add

import numpy as np
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel
from loopty.pipeline.instructions import Group
from loopty.stdlib.batches import Batch
from loopty.stdlib.collectives import reduce
from loopty.stdlib.observations import ErrorBudget

# 1. Signed pressures on four half-square-meter patches of a test object.
# The two largest forces cancel. We deliberately choose the other forces
# at the resolution limit of a double to stress the summation rule.
PATCHES = Group("patches", ("a", "b", "c", "d"))
PRESSURE = np.array([2.0, 2.0**-53, -2.0, 2.0**-53])
REFERENCE = sum(Fraction(float(x)) / 2 for x in PRESSURE)


@kernel
def forces(pressure: Arr[Fin[n], Real], force: Arr[Fin[n], Real]):
    for i in force.dom:
        force[i] = pressure[i] * 0.5


# 2. Each force depends only on its own patch. A worker may number its
# local patch slice from zero. Splitting the iteration into pairs changes
# no arithmetic. Multiplication by one half is exact for these inputs.
def plan():
    return Schedule(forces).split(forces.i, 2)


def worker():
    call = plan().compiled()

    def run(pressure):
        out = np.empty_like(pressure)
        call(pressure=pressure, force=out)
        return out

    return run


def walkthrough():
    for i in (0, 1, 3):
        yield plan().explain(point={"i": i}, sizes={"n": 4})


# 3. The order belongs to the patches, independently of machine names.
# The coordinator performs these additions. No worker needs to log into
# another worker. A tree requires separate permission to change parentheses.
def order(tree=False):
    return reduce(PATCHES, add, tree=tree, reassociate=tree)


def timelines():
    yield "Left fold", order().protocol
    yield "Balanced tree", order(True).protocol


def check(peer=None):
    functions = {"here": worker()}
    cuts = (0, 4)
    if peer is not None:
        functions["there"] = lambda x: peer.call("run", x)
        cuts = (0, 1, 4)
    batch = Batch(Group("machines", tuple(functions)), cuts)
    data = batch.run(PRESSURE, functions)
    np.testing.assert_array_equal(data, PRESSURE / 2)

    # 4. Feed the patches in reverse order to test arrival independence.
    # The first two results are reproducible but both miss the target.
    parts = dict(zip(PATCHES.members, map(float, data), strict=True))
    budget = ErrorBudget()
    for tree in (False, True):
        op = order(tree)
        got = op.evaluate(parts)["a"]
        print("Tree" if tree else "Left fold", got)
        assert not budget(got, REFERENCE).equal

    # 5. Convert each force to its exact rational value BEFORE any additions.
    # Integer numerators with a common denominator add associatively. We
    # may now use either grouping and require zero error for these samples.
    exact = [(key, Fraction(x)) for key, x in reversed(parts.items())]
    answer = order(True).gather(exact, reference=REFERENCE, budget=budget)
    assert answer == order().gather(exact, reference=REFERENCE, budget=budget)
    print("Exact force in newtons", float(answer))
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssh")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        from loopty.stdlib.workers import serve

        serve(__file__, {"run": worker()})
    elif args.ssh:
        from loopty.stdlib.workers import Worker

        with Worker(__file__, host=args.ssh).connect() as remote:
            check(remote)
    else:
        check()
