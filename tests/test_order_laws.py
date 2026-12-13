import pytest
from examples.reshape_layouts import transpose as k
from examples.stencil_skew import jacobi

from loopty import Schedule
from loopty.order import compare_order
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
