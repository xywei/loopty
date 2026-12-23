"""Reduction sizes need not occur in the output statement domain."""

from __future__ import annotations

import numpy as np
from lanky import claim
from lanky.ledger import Status
from lanky.prelude import Fn, Int, Nat, Real
from lanky.terms import Comparison, Var

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.verify.proof_gate import proof_gate
from loopty.verify.rewriting import Condition, _decided_by_isl


@claim
def two_passes(
    p: Nat,
    q: Nat,
    A: Fn[Fin[p], Real],  # noqa: F821
    B: Fn[Fin[q], Real],  # noqa: F821
    U: Fn[Fin[p], Fin[q], Real],  # noqa: F821
) -> sum(
    A[r] * B[s] * U[r, s]  # noqa: F821
    for r in Fin[p]  # noqa: F821
    for s in Fin[q]  # noqa: F821
) == sum(
    A[r] * sum(B[s] * U[r, s] for s in Fin[q])  # noqa: F821
    for r in Fin[p]  # noqa: F821
):
    """Distribute each A[r] across the inner sum over s."""


@kernel
def dense(
    A: Arr[Fin[m], Fin[p], Real],  # noqa: F821
    B: Arr[Fin[n], Fin[q], Real],  # noqa: F821
    U: Arr[Fin[p], Fin[q], Real],  # noqa: F821
    Y: Arr[Fin[m], Fin[n], Real],  # noqa: F821
):
    for i, j in Y.dom:
        Y[i, j] = reduce_sum(
            A[i, r] * B[j, s] * U[r, s] for r in A.dom[i] for s in B.dom[j]
        )


def test_reduction_sizes_are_nonnegative_even_outside_the_sum():
    base = Schedule(dense)
    factored = base.rewrite(dense.Y, by=two_passes, keep=("V",))
    rng = np.random.default_rng(17)
    args = dict(
        A=rng.normal(size=(3, 5)),
        B=rng.normal(size=(4, 2)),
        U=rng.normal(size=(5, 2)),
        Y=np.zeros((3, 4)),
    )
    reason, _, facts = proof_gate(
        factored.example(**args), base.facts(), minimum="tested"
    )
    assert reason is None, reason
    (condition,) = [f for f in facts if f.kind == "rewrite-condition"]
    assert condition.status is Status.DECIDED
    assert condition.decided_by == "isl"
    assert condition.provenance["condition"] == "p >= 0 and q >= 0"
    (row,) = [f for f in facts if f.kind == "rewrite"]
    goal = row.term.lean_obligation()
    assert two_passes.fact_id in goal.rests_on
    factored.compiled()(**args)
    np.testing.assert_allclose(args["Y"], args["A"] @ args["U"] @ args["B"].T)


@kernel
def signed(k: Int, y: Arr[Fin[n], Real]):  # noqa: F821
    for i in y.dom:
        if k < 0:
            y[i] = 1.0


def test_reduction_sizes_may_be_zero_or_unrelated_and_signed_scalars_negative():
    def holds(fn, claim):
        (stmt,) = fn.term.stmts
        condition = Condition("t", "h", claim, "index", (), stmt.id)
        return _decided_by_isl(condition, fn.term)[0]

    assert holds(dense, Comparison(Var("p"), ">", 0)) is False
    assert holds(dense, Comparison(Var("p"), "<=", Var("q"))) is False
    assert holds(signed, Comparison(Var("k"), ">=", 0)) is False
