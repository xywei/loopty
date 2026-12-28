"""Core types, soundness tiers, evidence, and ISL verification helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from lanky.ledger import Fact, Status, fact_id

from loopty import Kernel, Schedule
from loopty.derive._core import DerivationRefusal
from loopty.derive._evidence import Checked
from loopty.schedule.batch_lift import TermKernel
from loopty.verify.decided import DecidedFact, known_facts
from loopty.verify.typing import decided_facts, refuted_text


class SoundnessTier(StrEnum):
    """Formal soundness classification for ``loopty.derive`` rewrites."""

    EXACT = "Exact"
    ACCURACY_RESCUE = "AccuracyRescue"
    EXACT_ACCURACY_RESCUE = "Exact+AccuracyRescue"
    BOUNDED_APPROX = "BoundedApprox"


@dataclass(frozen=True)
class TransformEvidence(Checked):
    """What a ``loopty.derive`` pass claims, and the facts of what was checked.

    ``verified`` and ``refuted_count`` are read off ``ledger_facts``
    (:class:`~loopty.derive._evidence.Checked`). An assumed claim is not verified.
    """

    name: str
    tier: str
    max_error_bound: float | None
    ledger_facts: tuple[Any, ...]
    summary: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


class _BoundCompiled:
    """Thin callable binding static transform parameters onto a compiled kernel."""

    def __init__(
        self,
        compiled: Any,
        bound_args: Mapping[str, Any],
        post_hook: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        self.compiled = compiled
        self.bound_args = dict(bound_args)
        self.post_hook = post_hook

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        merged = {**self.bound_args, **kwargs}
        res = self.compiled(*args, **merged)
        if self.post_hook is not None:
            self.post_hook(merged)
        return res


@dataclass(frozen=True)
class DerivedKernel:
    """Result of a mathematical derivation: compiled-ready kernel + evidence."""

    kernel: Kernel | TermKernel
    evidence: TransformEvidence
    source_kernel: Kernel | TermKernel | None = None
    aux: dict[str, Any] = field(default_factory=dict)
    bound_args: dict[str, Any] = field(default_factory=dict)
    post_hook: Callable[[dict[str, Any]], None] | None = None

    def __post_init__(self) -> None:
        from loopty.backends.fast_math import mark_rounding_step

        mark_rounding_step(self.kernel, self.evidence.tier, self.evidence.name)

    def schedule(self, target: str = "c") -> Schedule:
        """Hand the derived kernel off to :class:`~loopty.Schedule`."""
        return Schedule(self.kernel, target=target)

    def compile(
        self, target: str = "c", *, bind_defaults: bool = True, **kwargs: Any
    ) -> Any:
        """Compile the derived kernel on ``target``.

        When ``bind_defaults=True`` and ``bound_args`` or ``post_hook`` is set,
        returns a callable wrapper supplying static tables/constants and any
        adaptive Stage-2 fallback hook while allowing callers to override kwargs.
        """
        compiled = self.schedule(target=target).compile(**kwargs)
        if bind_defaults and (self.bound_args or self.post_hook is not None):
            return _BoundCompiled(compiled, self.bound_args, self.post_hook)
        return compiled

    def facts(self) -> list[Fact]:
        """The derived kernel's obligations, decided by isl where isl can."""
        return decided_facts(self.kernel.term)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        merged = {**self.bound_args, **kwargs}
        res = self.kernel(*args, **merged)
        if self.post_hook is not None:
            self.post_hook(merged)
        return res


def _unwrap_kernel(obj: Any) -> Kernel | TermKernel | None:
    """Extract a ``Kernel``/``TermKernel`` from a direct kernel or builder."""
    if isinstance(obj, (Kernel, TermKernel)):
        return obj
    if hasattr(obj, "kernel") and isinstance(obj.kernel, (Kernel, TermKernel)):
        return obj.kernel
    return None


def _make_fact(
    kind: str,
    label: str,
    statement: str,
    *,
    status: Status = Status.ASSUMED,
    decided_by: str | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> Fact:
    """The fact of ``kind`` and ``label`` that says ``statement``.

    Without a ``status`` nothing checked it, and it is assumed from the literature. A
    stronger one names what ``decided_by`` it.
    """
    fid = fact_id(kind, label)
    said = {"label": label, **(provenance or {})}
    if status is Status.ASSUMED:
        said["reason"] = "from the literature, and nothing here checks it"
        statement = f"{statement}: assumed, {said['reason']}"
    return Fact(
        id=fid,
        kind=kind,
        statement=statement,
        status=status,
        decided_by=decided_by,
        provenance=said,
    )


def _isl_facts_checked(
    knl: Kernel | TermKernel, *, cache: bool = True
) -> tuple[DecidedFact, ...]:
    """The decided facts of ``knl``, which is refused when one is refuted.

    With ``cache`` they are kept by the content of the kernel's term.
    """
    facts = known_facts(knl.term) if cache else tuple(decided_facts(knl.term))
    details = refuted_text(facts)
    if details:
        raise DerivationRefusal(
            f"the derived kernel {knl.term.name!r} failed ISL verification: {details}"
        )
    return facts
