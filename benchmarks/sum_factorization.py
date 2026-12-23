"""Rectangular tensor contraction with an explicit two-pass identity.

For A(m,n), B(n,m) and U(n,m), the dense expression for A U Bᵀ evaluates
m² n² summands. Keeping V = U Bᵀ uses n² cells and changes the work to
2 m n² summands. A scalar rewrite inside a sum cannot introduce
this intermediate. Here the claim names both contractions and the schedule
specifies which one to store.

Run ``python -m benchmarks.sum_factorization`` to check both C schedules
against NumPy and inspect the prerequisites of the generated Lean goal.
Pass ``--search --size 32`` to discover the two-pass schedule automatically
and report JSON for both C candidates. Search times square matrices and
checks accuracy separately on a small rectangular fixture. Replay its
recipes with ``from lanky.known import two_passes``.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
from lanky import claim
from lanky.prelude import Fin, Fn, Nat, Real

from loopty import Arr, Schedule, kernel, reduce_sum
from loopty.verify.proof_gate import proof_gate


@claim
def two_passes(
    m: Nat,
    n: Nat,
    A: Fn[Fin[m], Fin[n], Real],  # noqa: F821
    B: Fn[Fin[n], Fin[m], Real],  # noqa: F821
    U: Fn[Fin[n], Fin[m], Real],  # noqa: F821
    i: Fin[m],  # noqa: F821
    j: Fin[n],  # noqa: F821
) -> sum(
    A[i, r] * B[j, s] * U[r, s]  # noqa: F821
    for r in Fin[n]  # noqa: F821
    for s in Fin[m]  # noqa: F821
) == sum(
    A[i, r] * sum(B[j, s] * U[r, s] for s in Fin[m])  # noqa: F821
    for r in Fin[n]  # noqa: F821
):
    """Distribute each A[i, r] across the inner sum over s."""


@kernel
def dense(
    A: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    B: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    U: Arr[Fin[n], Fin[m], Real],  # noqa: F821
    Y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in Y.dom:
        Y[i, j] = reduce_sum(
            A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j]
        )


def factored():
    """Replay the named reduction identity and keep the inner contraction."""
    return Schedule(dense, target="c").rewrite(dense.Y, by=two_passes, keep=("V",))


def fixture(m=3, n=4):
    rng = np.random.default_rng(17)
    return dict(
        A=rng.normal(size=(m, n)),
        B=rng.normal(size=(n, m)),
        U=rng.normal(size=(n, m)),
        Y=np.zeros((m, n)),
    )


def search_report(size, *, timing=None, clock=None):
    """Compare the dense kernel and the automatically retained contraction."""
    from benchmarks.experiments.egraphs import ContractionSearch
    from benchmarks.experiments.search import search

    check = fixture()
    frontier = search(
        dense,
        inputs=fixture(size, size),
        accuracy_inputs=check,
        rewrite=ContractionSearch(dense.Y),
        precompute=False,
        middle=False,
        budget=2,
        timing=timing,
        clock=clock,
    )
    report = frontier.to_json()
    del report["state"]
    report["accuracy_shape"] = list(check["Y"].shape)
    report["recipe_import"] = "from lanky.known import two_passes"
    return report


def check_explicit():
    args = fixture()
    expected = args["A"] @ args["U"] @ args["B"].T
    schedule = factored()
    for candidate in (Schedule(dense), schedule):
        args["Y"].fill(np.nan)
        candidate.compiled()(**args)
        np.testing.assert_allclose(args["Y"], expected, rtol=1e-13, atol=1e-13)
        print(candidate, "agrees with NumPy")
    reason, strength, facts = proof_gate(
        schedule.example(**args),
        Schedule(dense).example(**args).facts(),
        minimum="tested",
    )
    if reason:
        raise ValueError(reason)
    (row,) = [f for f in facts if f.kind == "rewrite"]
    goal = row.term.lean_obligation()
    if goal.declined:
        raise ValueError(goal.declined)
    print("Effective structural rewrite evidence", strength)
    print("Lean goal prerequisites", goal.rests_on)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--search", action="store_true", help="discover and time both schedules"
    )
    parser.add_argument(
        "--size", type=int, default=32, help="square matrix size for search"
    )
    options = parser.parse_args()
    if options.size < 1:
        parser.error("--size must be positive")
    if options.search:
        report = search_report(options.size)
        print(json.dumps(report))
        if len(report["points"]) != 2:
            raise SystemExit("search did not measure both schedules")
    else:
        check_explicit()
