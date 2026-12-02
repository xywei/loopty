# ruff: noqa: F821 -- annotations use Lanky's symbolic binders
from __future__ import annotations

from lanky import Fn, Int, Nat, Real, claim
from lanky.ledger import Status

from loopty import Arr, Fin, kernel, program


@claim
def unit_step(
    n: Nat,
    f: Fn[Fin[n + 1], Int],
    recurrence: all(f(i + 1) == f(i) + 1 for i in Fin[n]),
) -> all(f(i) + 1 <= f(i + 1) for i in Fin[n]):
    pass


@claim
def strict_growth(
    n: Nat, f: Fn[Fin[n + 1], Int], adjacent: all(f(i) + 1 <= f(i + 1) for i in Fin[n])
) -> all(f(a) + 1 <= f(b) for a in Fin[n + 1] for b in Fin[n + 1] if a < b):
    pass


@kernel(uses=[strict_growth])
def consecutive_cells(x: Arr[Fin[n], Int], off: Arr[Fin[n + 1], Int]) -> all(
    off[i] + 1 <= off[i + 1] for i in Fin[n]
):
    off[0] = 0
    for i in x.dom:
        off[i + 1] = off[i] + 1


@kernel(uses=[strict_growth, unit_step])
def chained(x: Arr[Fin[n], Int], off: Arr[Fin[n + 1], Int]) -> all(
    off[i + 1] == off[i] + 1 for i in Fin[n]
) & all(off[a] + 1 <= off[b] for a in Fin[n + 1] for b in Fin[n + 1] if a < b):
    off[0] = 0
    for i in x.dom:
        off[i + 1] = off[i] + 1


def test_an_integer_family_conclusion_can_contain_arithmetic():
    (row,) = [r for r in consecutive_cells.facts() if r.kind == "by-theorem"]
    assert row.status is Status.DECIDED
    assert "off[a] + 1 <= off[b]" in row.statement
    assert strict_growth.fact_id in row.rests_on


def test_one_theorems_conclusion_supplies_the_next_premise_in_either_order():
    (post,) = [r for r in chained.facts() if r.kind == "postcondition"]
    assert post.status is Status.DECIDED, post.provenance
    assert {unit_step.fact_id, strict_growth.fact_id} <= set(post.rests_on)


@claim
def no_integral_half(k: Int, reflexive: k == k) -> 2 * k != 1:
    pass


@kernel
def put_real(s: Real, y: Arr[Fin[1], Real]) -> s == s:
    for i in y.dom:
        y[i] = s


@kernel
def put_integer(s: Int, y: Arr[Fin[1], Int]) -> s == s:
    for i in y.dom:
        y[i] = s


def test_a_program_cannot_instantiate_an_integer_theorem_at_its_real_scalar():
    @program(uses=[no_integral_half])
    def real_path(s, y, z):
        put_real(s, y)
        put_real(s, z)

    @program(uses=[no_integral_half])
    def integral_path(s, y, z):
        put_integer(s, y)
        put_integer(s, z)

    def cites(prog):
        return any(
            no_integral_half.fact_id in h.rests_on
            for h in prog.term.scopes[-1].hypotheses
        )

    assert cites(integral_path)
    assert not cites(real_path)
