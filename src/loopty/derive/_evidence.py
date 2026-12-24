"""What a derivation step may say it knows, read from the facts it carries.

A step has the status of its weakest fact about the numbers. That isl found the
indexing in range is a fact of its own, and it says nothing of an identity or of an
error bound. A step with no fact about the numbers is ``assumed``.

This module imports lanky only inside its functions, as the rest of the startup
path of ``loopty.derive`` does.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

__all__ = [
    "Checked",
    "bound_fact",
    "in_words",
    "refuted_facts",
    "shown",
    "weakest_evidence",
]


def _strength(status: Any, heuristic: bool) -> tuple[int, bool]:
    from lanky.ledger import STATUS_STRENGTH

    return STATUS_STRENGTH[status], not heuristic


def _ledger(facts: Iterable[Any]) -> Any:
    """A ledger of ``facts``, which keeps the weaker of two with one name."""
    from lanky.ledger import Ledger

    kept: dict[str, Any] = {}
    for fact in facts:
        other = kept.get(fact.id)
        if other is None or _strength(fact.status, fact.is_heuristic) < _strength(
            other.status, other.is_heuristic
        ):
            kept[fact.id] = fact
    return Ledger(list(kept.values()))


def weakest_evidence(
    facts: Sequence[Any], *, among: Iterable[Any] | None = None
) -> tuple[str, bool]:
    """The status of the weakest fact about the numbers, and whether it is heuristic.

    Each fact counts for what it rests on (``Ledger.support``). What a fact rests on
    is looked up in ``among``, which is ``facts`` where it is not given. Without a
    fact about the numbers the answer is ``assumed``.
    """
    from lanky.ledger import Status

    from loopty.verify.decided import about_the_numbers

    said = [fact for fact in facts if about_the_numbers(fact)]
    if not said:
        return Status.ASSUMED.value, False
    ledger = _ledger(facts if among is None else among)
    support = [ledger.support(fact) for fact in said]
    weakest = min(support, key=lambda s: _strength(s.effective, s.heuristic))
    return weakest.effective.value, weakest.heuristic


def shown(status: str, heuristic: bool = False) -> bool:
    """Whether ``status`` is ``decided`` or more, and by no heuristic."""
    return status in ("decided", "proved", "certified") and not heuristic


def in_words(status: str, heuristic: bool = False) -> str:
    """``status`` as lanky prints it: ``decided (heuristic)`` for SymPy's word."""
    return f"{status} (heuristic)" if heuristic else status


#: The kinds of fact that say how far a derived kernel may be from the original.
_BOUNDS = frozenset(
    {
        "chebyshev-economization-bound",
        "derive-bound",
        "regime-uniform-error",
        "sparse-pack",
    }
)


def bound_fact(facts: Iterable[Any]) -> Any | None:
    """The fact that says an error bound, where a step has one."""
    return next(
        (fact for fact in facts if getattr(fact, "kind", "") in _BOUNDS), None
    )


def refuted_facts(facts: Iterable[Any]) -> tuple[Any, ...]:
    """The facts among ``facts`` that a check found false."""
    from lanky.ledger import Status

    return tuple(f for f in facts if getattr(f, "status", None) is Status.REFUTED)


class Checked:
    """What the results of ``loopty.derive`` say of their own ``ledger_facts``.

    ``verified`` is read off the facts and is never stored, so it cannot say more than
    they do.
    """

    @property
    def refuted_count(self) -> int:
        """How many checks failed. An assumed result has none, and is not verified."""
        return len(refuted_facts(self.ledger_facts))  # type: ignore[attr-defined]

    @property
    def verified(self) -> bool:
        """Whether a check that ran covers the claim, and every check passed.

        The claim is what the kernel computes. It is covered if the weakest fact about
        the numbers, with what it rests on, is ``tested`` or more. A comparison on a
        few drawn inputs is enough, so this is no proof. A bounded approximation also
        claims its error bound, and needs a fact of its own for it. An ``assumed``
        claim gives False, and so does a refuted fact: ``refuted_count`` tells the two
        apart.

        This says nothing of the indexing, which isl decides in facts of its own, nor
        of the rounding error that an exact or accuracy-rescue result states in
        ``max_error_bound``, which is from the literature.
        """
        facts = self.ledger_facts  # type: ignore[attr-defined]
        if refuted_facts(facts):
            return False
        if weakest_evidence(facts)[0] in ("assumed", "refuted"):
            return False
        tier = str(getattr(self, "tier", "")).replace("_", "").lower()
        return tier != "boundedapprox" or bound_fact(facts) is not None
