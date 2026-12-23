"""A structural identity changes the reduction nest and keeps its evidence."""

from pathlib import Path

import numpy as np
from lanky.check import import_path
from lanky.ledger import Status

from loopty import Schedule
from loopty.verify.proof_gate import proof_gate

demo = import_path(
    Path(__file__).resolve().parents[1] / "benchmarks/sum_factorization.py"
)


def test_rectangular_contraction():
    dense = Schedule(demo.dense)
    factored = demo.factored()
    assert factored.traced is dense.traced
    (change,) = factored.rewrites
    (kept,) = change.kept
    assert (kept.name, kept.spelled) == ("V", ("r", "j"))
    assert [len(s.expr.inames) for s in dense.term.stmts] == [2]
    assert [len(s.expr.inames) for s in factored.term.stmts] == [1, 1]
    # Replay both compiled schedules on different rectangular shapes to catch
    # a kept array indexed by the output row instead of the outer binder.
    calls = [s.compiled() for s in (dense, factored)]
    for m, n in ((3, 5), (6, 2), (1, 3)):
        args = demo.fixture(m, n)
        expected = args["A"] @ args["U"] @ args["B"].T
        for call in calls:
            args["Y"].fill(np.nan)
            call(**args)
            np.testing.assert_allclose(args["Y"], expected, atol=1e-13, rtol=1e-13)


def test_factored_lean_goal_uses_the_claim_and_both_assignments():
    args = demo.fixture()
    reason, _, facts = proof_gate(
        demo.factored().example(**args),
        Schedule(demo.dense).example(**args).facts(),
        minimum="tested",
    )
    assert reason is None, reason
    (row,) = [f for f in facts if f.kind == "rewrite"]
    writes = {f.provenance["array"]: f for f in facts if f.kind == "single-assignment"}
    assert set(writes) == {"V", "Y"}
    assert all(f.status is Status.DECIDED for f in writes.values())
    prerequisites = {demo.two_passes.fact_id, *(f.id for f in writes.values())}
    assert prerequisites <= set(row.rests_on)
    goal = row.term.lean_obligation()
    assert not goal.declined, goal.declined
    assert prerequisites <= set(goal.rests_on)
    (part,) = goal.parts
    (citation,) = part.citations
    assert citation.source is demo.two_passes
    assert citation.hypothesis in {hint.hypothesis for hint in part.hints.rewrites}
