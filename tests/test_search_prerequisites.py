"""Explain why a proof can have weaker effective evidence in search."""

from types import SimpleNamespace

from lanky.ledger import Fact, Status

from loopty.verify.proof_gate import proof_gate


def test_proved_rewrite_names_the_limiting_reading():
    reading = Fact(
        id="faithful:collect",
        kind="faithful",
        statement="the annotations agree with the term",
        status=Status.TESTED,
        decided_by="python",
    )
    claim = Fact(
        id="claim:collect",
        kind="claim",
        statement="distributivity",
        status=Status.PROVED,
        decided_by="lean",
        rests_on=(reading.id,),
    )
    rewrite = Fact(
        id="rewrite:y",
        kind="rewrite",
        statement="factor y",
        status=Status.PROVED,
        decided_by="lean",
        rests_on=(claim.id,),
    )
    facts = [rewrite, claim, reading]
    schedule = SimpleNamespace(facts=lambda: facts)
    reason, weakest, _ = proof_gate(schedule, [], minimum="proved")
    assert weakest == "tested"
    assert reason.startswith("rewrite evidence tested below proved: factor y")
    assert "rewrite proved by lean" in reason
    assert "prerequisite faithful:collect is tested" in reason
    assert proof_gate(schedule, [], minimum="tested")[0] is None

    facts.pop()
    reason, weakest, _ = proof_gate(schedule, [], minimum="proved")
    assert weakest == "assumed"
    assert "unresolved prerequisite faithful:collect" in reason
