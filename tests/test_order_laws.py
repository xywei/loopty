import pytest
from examples.reshape_layouts import transpose as k
from examples.stencil_skew import jacobi

from loopty import Schedule
from loopty.schedule.order import compare_order
from loopty.stdlib.transforms import compose


def test_commuting_splits_and_inverse():
    s = Schedule(k)

    def rows(plan):
        return plan.split(k.i, 4)

    def cols(plan):
        return plan.split(k.j, 8)

    a, b = compose(rows, cols)(s), compose(cols, rows)(s)
    assert a.history != b.history
    assert compare_order(a, b).equal
    assert compare_order(a, s).equal
    assert compare_order(s.interchange(k.j, k.i).interchange(k.i, k.j), s).equal


def test_concrete_counterexample():
    s = Schedule(k)
    result = compare_order(s, s.interchange(k.j, k.i))
    assert not result.equal
    w = result.witness
    assert w.side == "left"
    a, b = w.first[1], w.second[1]
    assert 0 <= a["i"] < b["i"] < w.parameters["n"]
    assert 0 <= b["j"] < a["j"] < w.parameters["m"]


def test_incomparable():
    s = Schedule(k)
    with pytest.raises(ValueError, match="same source"):
        compare_order(s, Schedule(jacobi))
    with pytest.raises(ValueError, match="untagged"):
        compare_order(s, s.tag({k.i: "ilp"}))


def test_law_checks_exactly_the_selected_relation():
    from functools import partial

    from examples.fusion import burgers_rhs as p

    from loopty.schedule.slots import compare_slots
    from loopty.stdlib.transforms import law

    base = Schedule(p).fuse(p.flux.j, p.divergence.i, shift=1)

    def three(s):
        return s.contract(p.f, lambda j: j % 3)

    def four(s):
        return s.contract(p.f, lambda j: j % 4)

    def also_three(s):
        return s.contract(p.f, lambda j: (j + 3) % 3)

    by_slot = partial(compare_slots, array=p.f)
    same_slots = law(three, four, by=by_slot)
    assert law(three, four, by=compare_order)(base).equal
    assert law(three, also_three, by=by_slot)(base).equal
    difference = same_slots(base)
    assert not difference.equal
    w = difference.witness
    assert w.kind == "write"
    j = w.instance[1]["j"]
    assert w.cell == (j,)
    assert 0 <= j < w.parameters["n"]
    assert w.left == (j % 3,)
    assert w.right == (j % 4,)
    assert w.left != w.right
    assert same_slots(base.assume(p.n <= 3)).equal
    assert not same_slots(base.assume(p.n <= 4)).equal
    with pytest.raises(ValueError, match="same source term and domain"):
        by_slot(three(base), four(base.assume(p.n <= 3)))


def test_slot_coordinates_include_rank_and_require_windows():
    from examples.fusion import burgers_rhs as p
    from examples.fusion import fused

    from loopty.schedule.slots import compare_slots

    flat = fused.contract(p.f, lambda j: j % 3)
    shaped = fused.contract(p.f, lambda j: (j % 3, 0))
    with pytest.raises(ValueError, match="a window"):
        compare_slots(flat, fused, array=p.f)
    w = compare_slots(flat, shaped, array=p.f).witness
    assert w.right == (*w.left, 0)


def test_law_preserves_refusals_and_accepts_custom_relations():
    from loopty import IllegalCast
    from loopty.stdlib.transforms import law

    def tile(s):
        return s.tile(jacobi.t, jacobi.i, 8, 8)

    checked = law(compose(), tile, by=compare_order)
    with pytest.raises(IllegalCast) as error:
        checked(Schedule(jacobi))
    assert error.value.instances
    with pytest.raises(ValueError, match="different source"):
        law(compose(), lambda s: Schedule(k), by=lambda a, b: True)(Schedule(jacobi))
    assert law(compose(), compose(), by=lambda a, b: a is b)(Schedule(k))
