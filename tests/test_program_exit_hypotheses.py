"""Postconditions of completed calls remain available until an operand changes."""

# ruff: noqa: F821
from __future__ import annotations

from lanky import Int
from lanky.ledger import Status

from loopty import Arr, Fin, kernel, program


@kernel
def scatter_then_clear(p: Arr[Fin[n], Fin[n]], y: Arr[Fin[n], Int]) -> all(
    y[i] == 0 for i in Fin[n]
):
    for i in p.dom:
        y[p[i]] += 1
    for i in y.dom:
        y[i] = 0


@kernel
def put_one(y: Arr[Fin[n], Int]):
    for i in y.dom:
        y[i] = 1


@program
def finish(p, y) -> all(y[i] == 0 for i in Fin[n]):
    scatter_then_clear(p, y)


@program
def overwritten(p, y) -> all(y[i] == 0 for i in Fin[n]):
    scatter_then_clear(p, y)
    put_one(y)


def test_exit_claim_uses_the_scatter_callees_postcondition_and_trace():
    (post,) = [f for f in finish.facts() if f.kind == "postcondition"]
    assert post.status is Status.DECIDED, post.provenance
    assert any(f.startswith("postcondition-in-scope:") for f in post.rests_on)
    assert any(f.startswith("trace-faithful:") for f in post.rests_on)
    assert "postcondition of scatter_then_clear" in str(post.provenance["used"])
    assert not overwritten.term.exit_hypotheses
    (wrong,) = [f for f in overwritten.facts() if f.kind == "postcondition"]
    assert wrong.status is Status.REFUTED


@kernel
def write_interior(y: Arr[Fin[n], Int]):
    for i in y.dom:
        if i > 0:
            y[i] = 3


@kernel
def copy_all(source: Arr[Fin[n], Int], output: Arr[Fin[n], Int]):
    for i in source.dom:
        output[i] = source[i]


@program
def zero_boundary(output) -> all(output[i] == 0 for i in Fin[n] if i == 0):
    field = Arr.zeros_like(output)
    write_interior(field)
    copy_all(field, output)


def test_a_partial_write_preserves_the_initialized_boundary_at_exit():
    (post,) = [f for f in zero_boundary.facts() if f.kind == "postcondition"]
    assert post.status is Status.DECIDED, post.provenance
    (zero,) = [f for f in zero_boundary.facts() if f.kind == "unchanged-zeros"]
    assert zero.id in post.rests_on
    assert zero.provenance["writers"] == ["write_interior.S0"]
