"""Read by a type checker: a claim is refused where a decided fact is needed.

Each marked line has to be an error, since ``--warn-unused-ignores`` reports a mark
that hides none.
"""

from loopty.schedule.schedule import Schedule
from loopty.verify.decided import Claim, DecidedFact, require_decided
from loopty.verify.oracle import settle
from loopty.verify.proof_gate import proof_gate
from loopty.verify.typing import refuted_text


def gates(claim: Claim, schedule: Schedule) -> None:
    require_decided([claim])  # type: ignore[list-item]
    refuted_text([claim])  # type: ignore[list-item]
    proof_gate(schedule, [claim])  # type: ignore[list-item]
    print(claim.status)  # type: ignore[attr-defined]


def decided(claim: Claim, schedule: Schedule) -> None:
    fact: DecidedFact = settle(claim)
    require_decided([fact])
    refuted_text([fact])
    proof_gate(schedule, [fact])
    print(fact.status, fact.outcome, fact.undecided)
