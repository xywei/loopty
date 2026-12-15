"""sparse scan · Propagate a signal on a graph.

Install Loopty, Lanky and NumPy and run python sparse_scan.py.
Use python sparse_scan.py --compiled to also check C code (needs a C compiler).
"""

# ruff: noqa: F821
from __future__ import annotations

import argparse

import numpy as np
from lanky.prelude import Nat, Real

from loopty import Arr, Fin, Rows, Schedule, kernel, program, reduce_sum


# 1. Each vertex receives a weighted sum of signals from its neighbors.
# Fin[n] means 0 to n-1. The number of edges in row i is count[i].
# Entries of source are valid vertex IDs. Writing Fin[n] as the element
# type lets Loopty check x[source[i,j]] even when the graph is unknown.
@kernel
def propagate(
    count: Arr[Fin[n], Nat],
    source: Arr[Fin[n], Fin[count], Fin[n]],
    weight: Arr[Fin[n], Fin[count], Real],
    x: Arr[Fin[n], Real],
    y: Arr[Fin[n], Real],
):
    for i in y.dom:
        y[i] = reduce_sum(weight[i, j] * x[source[i, j]] for j in weight.dom[i])


# 2. Apply the same rule twice. A vertex needs its neighbors' old values.
# Store the entire first result before reading any neighbors for step two.
@program
def twice(count, source, weight, x, y):
    middle = Arr.zeros_like(x)
    propagate(count, source, weight, x, middle)
    propagate(count, source, weight, middle, y)


# 3. How should we store rows of different lengths? Lay them end to end.
# A prefix sum, also called a scan, gives the start of each row. The
# annotation records the initial value and the update as postconditions.
@kernel
def scan(
    count: Arr[Fin[n], Nat],
    offsets: Arr[Fin[n + 1], Nat],
) -> (offsets[0] == 0) & all(offsets[i + 1] == offsets[i] + count[i] for i in Fin[n]):
    offsets[0] = 0
    for i in count.dom:
        offsets[i + 1] = offsets[i] + count[i]


# A small network with one isolated receiver. Vertex 1 gets a quarter of
# vertex 0's signal and three quarters of vertex 2's. Empty sums give zero.
COUNT = np.array([1, 2, 0, 1], dtype=np.int64)
SOURCE = np.array([1, 0, 2, 1], dtype=np.int32)
WEIGHT = np.array([1.0, 0.25, 0.75, 1.0])
SIGNAL = np.array([4.0, 8.0, 12.0, 16.0])


def blocked():
    # 4. Visit vertices in pairs. The unique address of row i becomes
    # (i // 2, i % 2). This preserves each row's internal summation order.
    # Only independent output rows are grouped. The scan has a different
    # dependency, so it must keep its earlier offset available to the next.
    return Schedule(propagate).split(propagate.i, 2)


def evidence():
    gather = next(
        f for f in propagate.facts() if f.kind == "in-bounds" and f.decided_by == "type"
    )
    recurrence = next(f for f in scan.facts() if f.kind == "postcondition")
    return gather, recurrence


def run(*, compiled=False):
    # 5. The reference makes the sparse matrix explicit so you can read
    # the edges off the page. A real graph needs only the lists above.
    matrix = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.25, 0.0, 0.75, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
        ]
    )
    # Nat is checked on entry, even for slots the scan will overwrite.
    offsets = np.zeros(len(COUNT) + 1, dtype=np.int64)
    scan(count=Arr.from_numpy(COUNT), offsets=Arr.from_numpy(offsets))
    np.testing.assert_array_equal(offsets[1:], np.cumsum(COUNT))
    print("Offsets", offsets)
    y = np.empty_like(SIGNAL)
    for operation, plan, expected in (
        (propagate, blocked(), matrix @ SIGNAL),
        (twice, Schedule(twice), matrix @ (matrix @ SIGNAL)),
    ):
        inputs = dict(
            count=Arr.from_numpy(COUNT),
            source=Arr.ragged(COUNT, values=SOURCE, dtype=np.int64),
            weight=Arr.ragged(COUNT, values=WEIGHT),
            x=Arr.from_numpy(SIGNAL),
            y=Arr.from_numpy(y),
        )
        y.fill(np.nan)
        operation(**inputs)
        np.testing.assert_array_equal(y, expected)
        if compiled:
            # Use the offsets from the scan for BOTH ragged arrays. The
            # host code uses 32-bit indices here. Check before narrowing.
            call = plan.compiled()
            dtype = call.offsets_dtypes["source"]
            if offsets[-1] > np.iinfo(dtype).max:
                raise OverflowError("graph too large for these offsets")
            starts = offsets.astype(dtype)
            y.fill(np.nan)
            call(
                count=COUNT,
                source=Rows(SOURCE, offsets=starts),
                weight=Rows(WEIGHT, offsets=starts),
                x=SIGNAL,
                y=y,
            )
            np.testing.assert_array_equal(y, expected)
        print(operation, y)
    return y


def walkthrough():
    for i in (1, 2, 3):
        yield blocked().explain(of=propagate.y, point={"i": i}, sizes={"n": 4})
    yield Schedule(scan).explain(
        of=scan.offsets.writes[-1], point={"i": 2}, sizes={"n": 4}
    )


def implementation():
    gather, recurrence = evidence()
    return {
        "Indirect read": gather.statement,
        "Row starts": f"{recurrence.statement} ({recurrence.status.value})",
        "Stored weights": f"{COUNT.sum()} edges among {len(COUNT) ** 2} pairs.",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--compiled", action="store_true")
    run(compiled=parser.parse_args().compiled)
    for fact in evidence():
        print(fact.status.value, fact.decided_by, fact.statement)
