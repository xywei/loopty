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
    "bound_fact",
    "in_words",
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
