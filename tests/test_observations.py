from dataclasses import replace
from fractions import Fraction
from functools import partial

import numpy as np
import pytest
from lanky.ledger import Fact, Status

from loopty.stdlib.observations import (
    compare,
    compare_outputs,
    compare_rational,
    dependencies,
)


def test_conditional_proof_tracks_actual_assumptions():
    assumed = Fact("shape", "assumption", "n divisible by 8")
    lemma = Fact(
        "groups", "claim", "full groups", status=Status.PROVED, rests_on=("shape",)
    )
    theorem = Fact("tile", "claim", "legal", status=Status.PROVED, rests_on=("groups",))
    other = replace(assumed, id="elsewhere")
    trace = dependencies([assumed, lemma, theorem, other], "tile")
    assert trace.fact.status is Status.PROVED
    assert trace.support.effective is Status.ASSUMED
    assert trace.support.under == ("shape",)
    assert trace.path_to("shape") == ("tile", "groups", "shape")
    assert trace.reached == (theorem, lemma, assumed)
    with pytest.raises(KeyError):
        trace.path_to("elsewhere")
    checked = dependencies(
        [replace(assumed, status=Status.PROVED), lemma, theorem], "tile"
    )
    assert checked.support.effective is Status.PROVED
    assert checked.support.under == ()


def test_missing_circular_and_refuted_support():
    a = Fact("a", "claim", "a", status=Status.PROVED, rests_on=("b", "external"))
    b = replace(a, id="b", rests_on=("a", "external"))
    trace = dependencies([a, b], "a")
    assert trace.missing == ("external",)
    assert trace.path_to("external") == ("a", "external")
    assert set(trace.support.under) == {"a", "b", "external"}
    bad = replace(b, status=Status.REFUTED, rests_on=())
    assert dependencies([a, bad], "a").support.effective is Status.REFUTED
    with pytest.raises(KeyError):
        dependencies([], "unknown")


def test_schedule_assumptions_and_independent_observations():
    from examples.fusion import burgers_rhs as p

    from loopty import Schedule
    from loopty.schedule.order import compare_order
    from loopty.schedule.slots import compare_slots

    base = Schedule(p)

    def fuse(s):
        return s.fuse(p.flux.j, p.divergence.i, shift=1)

    def windows(s):
        return compare(
            s.contract(p.f, lambda j: j % 3),
            s.contract(p.f, lambda j: j % 4),
            order=compare_order,
            slots=partial(compare_slots, array=p.f),
        )

    report = windows(fuse(base))
    assert report.results["order"].equal
    assert report.results["slots"].witness.left != report.results["slots"].witness.right
    assert not report.equal
    restricted = fuse(base.assume(p.n <= 3))
    assert windows(restricted).equal
    facts = restricted.facts()
    decision = next(f for f in facts if f.kind == "monotone")
    premise = next(f for f in facts if f.kind == "assumption")
    assert premise.id in dependencies(facts, decision.id).support.under


def test_math_and_floating_point_observations_disagree():
    def left(x, y, z):
        return (x + y) + z

    def right(x, y, z):
        return x + (y + z)

    point = (10**16, -(10**16), 1)

    def run(f):
        return np.array([f(*map(float, point))])

    report = compare(
        left,
        right,
        rational=partial(compare_rational, points=(point,)),
        fp64=lambda a, b: compare_outputs(run(a), run(b), exactness="exact"),
    )
    assert report.results["rational"].equal
    assert report.results["fp64"].witness.at == (0,)
    assert not report.equal
    w = compare_rational(lambda x: x / 3, lambda x: 0, points=[(0,), (1,)]).witness
    assert w.left == Fraction(1, 3) and w.at == (1,)


def test_invalid_rational_evidence():
    with pytest.raises(TypeError, match="integers or fractions"):
        compare_rational(float, float, points=[(1,)])
    with pytest.raises(TypeError, match="integers or fractions"):
        compare_rational(float, float, points=[(1.0,)])
    with pytest.raises(ValueError, match="nonempty"):
        compare_rational(int, int, points=[])


def test_numerical_semantics_and_metadata():
    exact = partial(compare_outputs, exactness="exact")
    assert not exact(-0.0, 0.0).equal
    assert exact(np.nan, np.nan).equal
    assert exact([], [[]]).witness.at == "shape"
    assert exact([], np.array([], dtype=int)).witness.at == "dtype"
    assert compare_outputs(1.0 + 1e-13, 1.0, exactness="reassoc").equal
    with pytest.raises(ValueError, match="exactness"):
        compare_outputs(1, 1, exactness="other")
    with pytest.raises(TypeError, match="numeric"):
        exact("a", "a")


def test_composition_requires_explicit_checks_and_results():
    with pytest.raises(ValueError, match="at least one"):
        compare(1, 2)
    with pytest.raises(TypeError, match="boolean"):
        compare(1, 1, accidental=lambda a, b: True)
