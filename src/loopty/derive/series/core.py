"""Core constants, result/refusal types, ISL checks, and helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from loopty.derive._evidence import Checked

# {{{ Constants & core result / refusal types

_EULER_GAMMA = 0.577215664901532860606512090082402431
_INV_SQRT_PI = 1.0 / math.sqrt(math.pi)
_DEFAULT_TINY = 1e-30

SoundnessTierName = Literal["EXACT", "ACCURACY_RESCUE", "BOUNDED_APPROX"]


class SeriesRefusal(ValueError):
    """Raised when a mathematical derivation transform is unsound or unverified."""


@dataclass(frozen=True)
class SeriesDerivationResult(Checked):
    """Structured result and verification evidence from a ``series`` transform.

    Attributes:
        kernel: Derived Loopty ``@kernel`` (or primary kernel).
        tier: Soundness classification (``"EXACT"``, ``"ACCURACY_RESCUE"``, or
            ``"BOUNDED_APPROX"``).
        verified: Read off :attr:`ledger_facts`. True only if a check that ran covers
            the claim and none failed (:class:`~loopty.derive._evidence.Checked`).
            False for an assumed claim, with :attr:`refuted_count` 0.
        max_error_bound: The approximation error the transform claims (``0.0`` for exact
            algebraic identities and accuracy rescues). It is a bound, or an estimate
            from samples, as the facts say.
        ledger_facts: Tuple of ``lanky.ledger.Fact`` obligations (ISL + derivation).
        expr: Optional inline scalar expression builder usable inside ``@kernel`` bodies
            or directly on Python/NumPy scalars.
        metadata: Transform-specific structured details (steps, degrees, guards, etc.).
    """

    kernel: Any
    tier: SoundnessTierName
    max_error_bound: float
    ledger_facts: tuple[Any, ...]
    expr: Callable[..., Any] | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        from loopty.backends.fast_math import mark_rounding_step

        mark_rounding_step(self.kernel, self.tier, self.kernel.term.name)

    def schedule(self, target: str = "c") -> Any:
        """Create a :class:`loopty.Schedule` for :attr:`kernel`."""
        from loopty import Schedule

        return Schedule(self.kernel, target=target)

    def run(self, **kwargs: Any) -> dict[str, Any]:
        """Compile and run :attr:`kernel` via Loopty's native C executor."""
        from loopty.backends.executor import LoopyExecutor

        return LoopyExecutor().run(self.kernel, **kwargs)


def _verify_kernel_isl(
    knl: Any,
    *,
    extra_facts: Sequence[Any] = (),
) -> tuple[Any, ...]:
    """The decided facts of ``knl`` with ``extra_facts``.

    A kernel with a refuted fact is refused.
    """
    from loopty.verify.typing import decided_facts, refuted_text

    isl_facts = decided_facts(knl.term)
    details = refuted_text(isl_facts)
    if details:
        raise SeriesRefusal(
            f"the derived kernel {knl.term.name!r} failed ISL verification: {details}"
        )
    return (*isl_facts, *extra_facts)


def _make_fact(
    fact_id: str,
    kind: str,
    statement: str,
    *,
    status_name: str = "assumed",
    decided_by: str | None = None,
    reason: str = "from the literature, and nothing here checks it",
    provenance: Mapping[str, Any] | None = None,
    owner: str = "loopty.derive.series",
) -> Any:
    """Create a ``lanky.ledger.Fact`` lazily.

    Without a ``status_name`` nothing checked the statement: the fact is ``assumed``,
    for the ``reason``. A stronger one names what ``decided_by`` it.
    """
    from lanky.ledger import Fact, Status

    status = Status(status_name)
    if status is Status.ASSUMED:
        statement = f"{statement}: assumed, {reason}"
        provenance = {**(provenance or {}), "reason": reason}
    return Fact(
        id=fact_id,
        kind=kind,
        statement=statement,
        status=status,
        decided_by=decided_by,
        provenance=dict(provenance or {}),
        owner=owner,
    )


def _kernel_fact(owner: str, statement: str) -> Any:
    """That a kernel does what a check of its formulas was about: nobody compared it."""
    return _make_fact(
        f"derive:series:{owner}",
        "derive-transform",
        statement,
        reason="the kernel itself was not run and compared",
        owner=owner,
    )


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise SeriesRefusal(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_tol(tol: float) -> float:
    if (
        isinstance(tol, bool)
        or not isinstance(tol, int | float)
        or not math.isfinite(tol)
        or tol <= 0.0
    ):
        raise SeriesRefusal(f"tol must be a finite positive float, got {tol!r}")
    return float(tol)


def _run_loopy_kernel(knl: Any, **kwargs: Any) -> dict[str, Any]:
    """Lazy wrapper around :class:`loopty.backends.executor.LoopyExecutor`."""
    from loopty.backends.executor import LoopyExecutor

    return LoopyExecutor().run(knl, **kwargs)
