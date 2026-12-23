"""A total mathematical family can stand for a physical array only at its cells."""

# ruff: noqa: F821
from __future__ import annotations

from lanky import Fn, Nat, Real, claim
from lanky.ledger import Status

from loopty import Arr, Fin, Where, kernel
from loopty.verify.dataflow import APPLIED


@claim
def beyond_triangle(
    n: Nat,
    R: Fn[Nat, Nat, Real],
    zero: all(R(a)(b) == 0 for a in Fin[n + 1] for b in Fin[n + 1] if a + b <= n),
) -> all(R(a)(b) == R(a)(b) for a in Fin[n + 2] for b in Fin[n + 2] if a + b <= n + 1):
    pass


@claim
def inside_triangle(
    n: Nat,
    R: Fn[Nat, Nat, Real],
    zero: all(R(a)(b) == 0 for a in Fin[n + 1] for b in Fin[n + 1] if a + b <= n),
) -> all(R(a)(b) == R(a)(b) for a in Fin[n + 2] for b in Fin[n + 2] if a + b <= n):
    pass


@kernel(uses=[inside_triangle, beyond_triangle])
def zero_triangle(
    R: Arr[Where[a : Fin[n + 1], b : Fin[n + 1], a + b <= n], Real],
) -> all(R[a, b] == 0 for a in Fin[n + 1] for b in Fin[n + 1] if a + b <= n):
    for a in R.dom:
        for b in R.dom[a]:
            R[a, b] = 0.0


def test_a_logically_true_equality_names_a_physical_cell_only_on_the_smaller_triangle():
    by_id = {
        r.provenance["theorem"]: r for r in zero_triangle.facts() if r.kind == APPLIED
    }
    invalid = by_id[beyond_triangle.fact_id]
    assert invalid.status is Status.ASSUMED, invalid.provenance
    assert "outside its declared domain" in invalid.provenance["unapplied"]
    assert "R[" in invalid.provenance["unapplied"]

    valid = by_id[inside_triangle.fact_id]
    assert valid.status is Status.DECIDED, valid.provenance
    obligation = valid.term.lean_obligation()
    assert [part.name for part in obligation.parts] == ["applied", "applied_bounds_1"]


@claim
def row_order(
    n: Nat,
    m: Nat,
    F: Fn[Fin[n], Fin[m + 1], Real],
    same: all(F(a)(j + 1) == F(a)(j) for a in Fin[n] for j in Fin[m]),
) -> all(F(a)(i) == F(a)(j) for a in Fin[n] for i in Fin[m + 1] for j in Fin[m + 1]):
    pass


@kernel(uses=[row_order])
def copy_along_rows(
    X: Arr[Fin[n], Fin[m], Real],
    R: Arr[Fin[n], Fin[m + 1], Real],
) -> (
    all(R[a, 0] == 0.0 for a in Fin[n])
    & all(R[a, j + 1] == R[a, j] for a in Fin[n] for j in Fin[m])
    & all(R[a, i] == R[a, j] for a in Fin[n] for i in Fin[m + 1] for j in Fin[m + 1])
):
    for a in X.dom:
        R[a, 0] = 0.0
        for j in X.dom[a]:
            R[a, j + 1] = R[a, j]


def test_a_theorem_over_two_axes_decides_the_missing_row_conjunct():
    (post,) = [
        f for f in copy_along_rows.facts()
        if f.kind in {"postcondition", "real-postcondition"}
        and row_order.fact_id in f.rests_on
    ]
    assert post.status is Status.DECIDED, post.provenance
    assert row_order.fact_id in post.rests_on


def test_the_same_claim_cannot_bind_its_two_index_family_to_one_axis():
    from dataclasses import replace

    from lanky.terms import conjuncts

    from loopty.verify.dataflow import theorem_instances
    from loopty.verify.hypotheses import Hypothesis

    term = copy_along_rows.term
    one_axis = tuple(
        (name, replace(typ, axes=typ.axes[:1], ragged=typ.ragged[:1]))
        if name == "R"
        else (name, typ)
        for name, typ in term.params
    )
    premise = Hypothesis(conjuncts(term.post)[1], "the stored recurrence")
    assert theorem_instances(term, [row_order], [premise], ())
    assert not theorem_instances(
        replace(term, params=one_axis), [row_order], [premise], ()
    )
