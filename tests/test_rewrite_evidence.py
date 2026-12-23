"""The configured evidence floor applies to every cited rewrite."""

from types import SimpleNamespace

import pytest
from lanky.ledger import Fact, Status

from loopty.verify.proof_gate import proof_gate


def _fact(name, kind, status, *, rests_on=(), **details):
    return Fact(
        id=name,
        statement=name,
        kind=kind,
        status=status,
        rests_on=rests_on,
        provenance=details,
    )


def _schedule(facts, *names):
    def step(name):
        claim = SimpleNamespace(fact_id=name)
        return SimpleNamespace(identity=SimpleNamespace(fact_id=name, theorem=claim))

    change = SimpleNamespace(steps=tuple(map(step, names)))
    return SimpleNamespace(facts=lambda: facts, rewrites=(change,))


@pytest.mark.parametrize("rows", [0, 1])
def test_each_application_needs_its_own_evidence(rows):
    claim = _fact("a", "claim", Status.PROVED)
    equality = _fact("eq", "rewrite", Status.PROVED, rests_on=("a",), theorem="a")
    schedule = _schedule([claim, *([equality] * rows)], "a", "a")
    assert proof_gate(schedule, [])[0] is None
    reason, weakest, _ = proof_gate(schedule, [], minimum="tested")
    assert "missing rewrite evidence for a" in reason
    assert weakest == "assumed"


def test_structural_row_must_track_all_cited_claims():
    claims = [_fact(name, "claim", Status.PROVED) for name in ("a", "b")]

    def check(rests):
        row = _fact("eq", "rewrite", Status.PROVED, rests_on=rests, theorems=["a", "b"])
        schedule = _schedule([*claims, row], "a", "b")
        return proof_gate(schedule, [], minimum="proved")[0]

    assert check(("a", "b")) is None
    assert "missing rewrite evidence for b" in check(("a",))


def test_missing_and_refuted_prerequisites():
    claim = _fact("a", "claim", Status.PROVED, rests_on=("reading",))
    equality = _fact("eq", "rewrite", Status.PROVED, rests_on=("a",), theorem="a")
    facts = [claim, equality]
    schedule = _schedule(facts, "a")
    reason, weakest, _ = proof_gate(schedule, [], minimum="tested")
    assert "below tested" in reason
    assert weakest == "assumed"
    facts.append(_fact("reading", "faithful", Status.REFUTED, reason="mismatch"))
    reason, weakest, _ = proof_gate(schedule, [], minimum="tested")
    assert reason == "refuted: mismatch"
    assert weakest == "refuted"
