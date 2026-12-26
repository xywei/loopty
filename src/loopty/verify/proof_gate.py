"""Check a schedule's rewrite evidence against its source assumptions."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.verify.decided import DecidedFact

#: The rows of a derivation step (:mod:`loopty.schedule.streaming`), which the gate
_DERIVATION_KINDS = ("derivation", "derivation-decided")


def proof_gate(
    schedule: Any, baseline: Sequence[DecidedFact], *, minimum: str | None = None
) -> tuple[str | None, str, list[DecidedFact]]:
    """Why the ledger drops ``schedule`` or ``None``, its weakest status, its facts.

    ``minimum`` holds for each rewrite and each derivation step, with what it rests on.
    That includes the steps ``loopty.derive`` took before the kernel was scheduled:
    what is known of their numbers has to reach ``minimum`` too.
    """
    from lanky.ledger import STATUS_STRENGTH, Ledger, Status

    from loopty.verify.decided import (
        Claim,
        DecidedFact,
        about_the_numbers,
        require_decided,
    )
    from loopty.verify.oracle import IslQuestion, settle

    checked_baseline = list(baseline)
    for item in checked_baseline:
        if isinstance(item, Claim) or (
            not isinstance(item, DecidedFact)
            and getattr(item, "status", None) is Status.ASSUMED
            and isinstance(getattr(item, "term", None), IslQuestion)
        ):
            require_decided((item,))
    raw_facts = schedule.facts()
    for item in raw_facts:
        if isinstance(item, Claim):
            require_decided((item,))
    facts = [settle(fact) for fact in raw_facts]
    if minimum is not None:
        from lanky.check import establish

        # Account for the cited claims, including their faithful readings.
        known_ids = {fact.id for fact in facts}
        claims = [
            step.identity.theorem
            for change in getattr(schedule, "rewrites", ())
            for step in change.steps
        ]
        # and the library fact(s) a derivation step's row applies
        # (loopty.schedule.streaming)
        from loopty.schedule.streaming import cited_facts_for

        for rows in getattr(schedule, "__dict__", {}).get("_rewrites", ()):
            step = getattr(rows, "step", None)
            claims.extend(cited_facts_for(step))
        for claim in claims:
            if claim.fact_id not in known_ids:
                reading = claim.faithful_fact()
                facts.extend(
                    (settle(reading), settle(establish(claim.fact(reading))))
                )
                known_ids.add(claim.fact_id)
        if minimum != "tested":
            facts = [
                settle(establish(f))
                if f.kind == "rewrite" and f.status is Status.TESTED
                else f
                for f in facts
            ]
    ledger = Ledger(facts)
    derived = {
        fact.id
        for fact in getattr(schedule, "__dict__", {}).get("_derivation_facts", ())
        if about_the_numbers(fact)
    }
    known = {
        (fact.kind, fact.statement)
        for fact in checked_baseline
        if fact.status is Status.ASSUMED
    }
    weakest = Status.CERTIFIED
    for fact in facts:
        if fact.status is Status.REFUTED:
            reason = fact.provenance.get("reason") or fact.statement
            return f"refuted: {reason}", "refuted", facts
    if minimum is not None:
        # A missing equality row cannot pass the minimum vacuously. Structural
        required = Counter(
            step.identity.fact_id
            for change in getattr(schedule, "rewrites", ())
            for step in change.steps
        )
        for fact in ledger:
            if fact.kind != "rewrite":
                continue
            cited = fact.provenance.get("theorems", (fact.provenance.get("theorem"),))
            required.subtract(name for name in cited if name in fact.rests_on)
        missing = list(required.elements())
        if missing:
            return (
                f"missing rewrite evidence for {', '.join(missing)}",
                "assumed",
                facts,
            )
    for fact in facts:
        own = fact.kind in (
            "rewrite",
            "tabulation-bound",
            "tabulation-table",
            *_DERIVATION_KINDS,
        ) or (minimum is not None and fact.id in derived)
        if not own:
            continue
        support = ledger.support(fact)
        effective = support.effective
        if STATUS_STRENGTH[effective] < STATUS_STRENGTH[weakest]:
            weakest = effective
        if minimum is not None and (
            fact.kind in ("rewrite", *_DERIVATION_KINDS) or fact.id in derived
        ):
            if STATUS_STRENGTH[effective] < STATUS_STRENGTH[Status(minimum)]:
                word = "rewrite" if fact.kind == "rewrite" else "derivation"
                reason = (
                    f"{word} evidence {effective.value} below {minimum}: "
                    f"{fact.statement}"
                )
                if fact.status is not effective:
                    # Explain the ledger's verdict without changing it. A Lean
                    # proof may still rest on a tested Python annotation reading.
                    via = f" by {fact.decided_by}" if fact.decided_by else ""
                    reason += f" (rewrite {fact.status.value}{via}"
                    if support.under:
                        reason += f", unresolved prerequisite {support.under[0]}"
                    else:
                        pending = list(fact.rests_on)
                        seen = set()
                        while pending:
                            key = pending.pop()
                            if key in seen:
                                continue
                            seen.add(key)
                            prerequisite = ledger[key]
                            if prerequisite.status is effective:
                                reason += f", prerequisite {key} is {effective.value}"
                                break
                            pending.extend(prerequisite.rests_on)
                    reason += ")"
                return reason, effective.value, facts
        if fact.kind == "rewrite" and fact.id.startswith(("precompute:", "recompute:")):
            if STATUS_STRENGTH[effective] < STATUS_STRENGTH[Status.DECIDED]:
                return (
                    f"the equality of an exact step is worth {effective.value}, below "
                    f"decided: {fact.statement}",
                    effective.value,
                    facts,
                )
        if fact.kind == "tabulation-bound":
            reached = fact.provenance.get("goal_reached")
            if (
                STATUS_STRENGTH[fact.status] < STATUS_STRENGTH[Status.TESTED]
                or not reached
            ):
                return (
                    f"a tabulation bound is {fact.status.value} with "
                    f"{reached or 0} points reached: {fact.statement}",
                    fact.status.value,
                    facts,
                )
    new = [
        fact
        for fact in facts
        if fact.status is Status.ASSUMED and (fact.kind, fact.statement) not in known
    ]
    if new:
        listed = "; ".join(fact.statement for fact in new[:3])
        return f"assumed where the kernel as written is not: {listed}", "assumed", facts
    text = weakest.value if weakest is not Status.CERTIFIED else "-"
    return None, text, facts
