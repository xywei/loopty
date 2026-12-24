"""A sum that is stored in the array it reads, and when it reads it (#854).

``t[0] = reduce_sum(t[0] * x[p] for p in Fin[n])`` reads ``t[0]`` once for each term, so
not at all where ``n`` is 0. A read of a cell that nothing wrote has to stay refuted.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.ledger import Status

from loopty import Schedule
from loopty.verify.typing import decided_facts
from soundness.planted_facts import load

SOURCE = """
@kernel
def f(x: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
    t: Arr[Fin[1], Real]
    for i in Fin[{written}]:
        t[0] = 2.0
    {update}
    for j in y.dom:
        for i in Fin[n]:
            y[j] = t[0]
"""


def kernel_of(written: str, update: str):
    source = SOURCE.format(written=written, update=update)
    return load(source.replace(" in Fin[n]", " in x.dom"))  # plain Python runs this


def of_t(knl):
    """The fact that every cell of ``t`` is written before it is read."""
    (fact,) = [
        fact for fact in decided_facts(knl.term)
        if fact.kind == "definedness" and fact.provenance["array"] == "t"
    ]
    return fact


SUM = "t[0] = reduce_sum(t[0] * x[p] for p in Fin[n])"
RIGHT = {
    "a sum": SUM,
    "in a loop": f"for j in y.dom:\n        {SUM}",
    "a sum in a sum": (
        "t[0] = reduce_sum(reduce_sum(t[0] * x[q] for q in Fin[n]) for p in Fin[n])"
    ),
    "two sums": f"{SUM} + reduce_sum(t[0] for p in Fin[n])",
}


@pytest.mark.parametrize("update", RIGHT.values(), ids=RIGHT)
def test_a_sum_without_terms_reads_nothing(update: str) -> None:
    knl = kernel_of("n", update)
    fact = of_t(knl)
    assert fact.status is Status.DECIDED, fact.provenance
    run = Schedule(knl, target="c").compiled()
    for size in range(4):
        x = np.arange(size) - 4.0
        want, got = np.full(2, 7.0), np.full(2, 7.0)
        knl(x=x, y=want)
        run(x=x, y=got)
        assert got.tolist() == want.tolist()


#: Loops of the write, the update, and the smallest sizes where it reads too early.
WRONG = {
    "never written": ("0", SUM, {"n": 1}),
    "not written at n = 1": ("n - 1", SUM, {"n": 1}),
    "also read outside the sum": ("n", SUM.replace("= ", "= t[0] + ", 1), {"n": 0}),
    "added to": ("n", SUM.replace("=", "+=", 1), {"n": 0}),
    "a factor outside the sum": ("n", f"{SUM} * t[0]", {"n": 0}),
    "a sum that is longer": (
        "n", "t[0] = reduce_sum(t[0] for p in Fin[n + 1])", {"n": 0},
    ),
    "the other sum is longer": (
        "n", f"{SUM} + reduce_sum(t[0] for q in Fin[m])", {"m": 1, "n": 0},
    ),
    "read in the outer sum": (
        "n",
        "t[0] = reduce_sum(reduce_sum(t[0] for q in Fin[n]) + t[0] for p in Fin[m])",
        {"m": 1, "n": 0},
    ),
    "read by the condition of the sum": (
        "n - 1",
        "t[0] = reduce_sum(t[0] * x[p] for p in Fin[n] if t[0] > 0.0 and p > 0)",
        None,
    ),
}


@pytest.mark.parametrize(("written", "update", "sizes"), WRONG.values(), ids=WRONG)
def test_a_cell_that_nothing_wrote_stays_refuted(
    written: str, update: str, sizes: dict[str, int] | None
) -> None:
    fact = of_t(kernel_of(written, update))
    assert fact.status is Status.REFUTED
    said = fact.provenance["reason"]
    assert "before any statement writes it" in said
    if sizes is not None:
        assert ", ".join(f"{name}={size}" for name, size in sizes.items()) in said


def test_a_sum_over_nothing_in_a_later_loop_reads_nothing() -> None:
    """The first round of ``j`` reads what the first loop wrote, or nothing (#844)."""
    knl = load("""
@kernel
def f(a: Arr[Fin[n], Real], y: Arr[Fin[m], Real]):
    t: Arr[Fin[1], Real]
    for i in Fin[n]:
        t[0] = 2.0
    for j in Fin[m]:
        y[j] = 1.0
        t[0] = reduce_sum((t[0] * a[p] for p in Fin[n]))
""".replace(" in Fin[n]", " in a.dom").replace(" in Fin[m]", " in y.dom"))
    assert of_t(knl).status is Status.DECIDED
