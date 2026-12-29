# ruff: noqa: F821
"""Shared dimensions, evidence types, ISL checks, and Derivation adapter."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

from loopty import Schedule, dims
from loopty.derive._evidence import Checked
from loopty.verify.typing import decided_facts, refuted_text

N, M, K, P = dims("N M K P")


# =========================================================================
# Shared evidence, result wrapper, ISL verifier, and Derivation adapter
# =========================================================================


@dataclass(frozen=True)
class TransformEvidence(Checked):
    """Structured soundness and verification evidence for a Wave F derivation.

    Attributes
    ----------
    name:
        Canonical transform name (e.g. ``"low_rank_update"``).
    tier:
        Soundness tier: ``"Exact"``, ``"AccuracyRescue"``, or ``"BoundedApprox"``.
    verified:
        Read off ``ledger_facts``. True only if a check that ran covers the claim and
        none failed (:class:`~loopty.derive._evidence.Checked`). An ``assumed`` claim
        gives False, with a ``refuted_count`` of 0.
    max_error_bound:
        The approximation error the transform claims (``0.0`` for ``"Exact"``
        or ``"AccuracyRescue"`` over exact reals; finite positive float for
        ``"BoundedApprox"``).
    ledger_facts:
        Tuple of :class:`lanky.ledger.Fact` records: what is known of the
        mathematics, ``assumed`` where it is taken from the literature, and the ISL
        domain and bounds facts.
    summary:
        Human-readable summary of the mathematical rewrite.
    metadata:
        Extra structured properties (e.g. complexity, mode, parameters).
    """

    name: str
    tier: str
    max_error_bound: float | None = None
    ledger_facts: tuple[Any, ...] = ()
    summary: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)
    lanky_known_refs: tuple[str, ...] = ()


@dataclass(frozen=True)
class DerivedKernel:
    """Result of a standalone Wave F derivation.

    Supports attribute access (``res.kernel``, ``res.evidence``,
    ``res.auxiliary``), 2-tuple unpacking (``kern, ev = fn(...)``), direct
    native execution (``res(...)``), and one-line handoff to
    :class:`~loopty.schedule.Schedule` via :meth:`schedule` / :meth:`compile`.
    """

    kernel: Any
    evidence: TransformEvidence
    auxiliary: Mapping[str, Any] = field(default_factory=dict)

    @property
    def lanky_known_refs(self) -> tuple[str, ...]:
        """Canonical ``lanky.known`` theorem references backing this derivation."""
        return self.evidence.lanky_known_refs

    def __post_init__(self) -> None:
        from loopty.backends.fast_math import mark_rounding_step

        mark_rounding_step(self.kernel, self.evidence.tier, self.evidence.name)

    def __iter__(self) -> Iterator[Any]:
        yield self.kernel
        yield self.evidence

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.kernel(*args, **kwargs)

    def schedule(self, *args: Any, **kwargs: Any) -> Schedule:
        """Create a :class:`~loopty.schedule.Schedule` for the derived kernel."""
        sched = Schedule(self.kernel, *args, **kwargs)
        sched._derivation_facts = self.evidence.ledger_facts
        return sched

    def compile(self, *args: Any, **kwargs: Any) -> Any:
        """Compile the derived kernel via :meth:`Schedule.compiled`."""
        return self.schedule().compiled(*args, **kwargs)

    def verify_isl(self) -> tuple[Any, ...]:
        """Re-run :class:`~loopty.verify.oracle.IslOracle` and assert ``0 REFUTED``."""
        checked = tuple(decided_facts(self.kernel.term))
        details = refuted_text(checked)
        if details:
            raise RuntimeError(
                f"ISL verification failed for {self.evidence.name}: {details}"
            )
        return checked


def _build_evidence(
    kern: Any,
    *,
    name: str,
    tier: str,
    statement: str,
    max_error_bound: float | None = 0.0,
    summary: str = "",
    metadata: Mapping[str, Any] | None = None,
    extra_kernels: tuple[Any, ...] = (),
    claims: tuple[Any, ...] = (),
    lanky_known_refs: Sequence[str] = (),
) -> TransformEvidence:
    """Check the indexing of ``kern`` (and any ``extra_kernels``) with isl, and write
    down what is known of the mathematics.

    Nothing here checks ``statement``, so it is ``assumed`` from the literature.
    ``claims`` are the facts of a transform that did check something, and take its
    place.
    """
    from lanky.ledger import Fact, Status

    from loopty.derive.accuracy import _resolve_lanky_known_refs

    known_refs, known_fact_ids = (
        _resolve_lanky_known_refs(*lanky_known_refs)
        if lanky_known_refs
        else ((), {})
    )
    meta_dict = dict(metadata or {})
    if known_refs:
        meta_dict.setdefault("lanky_known_refs", known_refs)
        if known_fact_ids:
            meta_dict.setdefault("lanky_known_fact_ids", known_fact_ids)

    isl_facts: list[Any] = []
    for k in (kern, *extra_kernels):
        checked = decided_facts(k.term)
        details = refuted_text(checked)
        if details:
            raise RuntimeError(
                f"{name} produced a kernel ({k.term.name}) with refuted ISL "
                f"obligations: {details}"
            )
        isl_facts.extend(checked)

    reason = "from the literature, and nothing here checks it"
    if not claims:
        claims = (
            Fact(
                id=f"derive:{name}:{kern.term.name}",
                kind=f"derive.{tier.lower()}",
                statement=f"{statement}: assumed, {reason}",
                status=Status.ASSUMED,
                decided_by=None,
                provenance={
                    "tier": tier,
                    "max_error_bound": max_error_bound,
                    **meta_dict,
                    "reason": reason,
                },
                owner=kern.term.name,
            ),
        )
    all_facts = (*claims, *isl_facts)
    return TransformEvidence(
        name=name,
        tier=tier,
        max_error_bound=max_error_bound,
        ledger_facts=all_facts,
        summary=summary or statement,
        metadata=meta_dict,
        lanky_known_refs=known_refs,
    )


def _adapt_derivation_method(fn: Callable[..., DerivedKernel]) -> Callable[..., Any]:
    """Wrap a standalone Wave F transform as a ``Derivation`` extension method.

    When invoked on a ``loopty.derive.Derivation`` instance (once Wave A lands),
    records a ``DerivationStep`` via ``_with_step`` and returns the updated
    ``Derivation``. When invoked directly on a ``Kernel`` or ``None``, returns
    the :class:`DerivedKernel`.
    """

    def method(self_or_kernel: Any, *args: Any, **kwargs: Any) -> Any:
        if hasattr(self_or_kernel, "_with_step") and hasattr(
            self_or_kernel, "kernel"
        ):
            res = fn(self_or_kernel.kernel, *args, **kwargs)
            ev = res.evidence
            try:
                from loopty.derive._core import (
                    DerivationStep,
                    ErrorBound,
                    SoundnessTier,
                )
                from loopty.derive._evidence import bound_fact, weakest_evidence

                tier_map = {
                    "Exact": SoundnessTier.EXACT,
                    "AccuracyRescue": SoundnessTier.ACCURACY_RESCUE,
                    "BoundedApprox": SoundnessTier.BOUNDED_APPROX,
                }
                s_tier = tier_map.get(ev.tier, SoundnessTier.EXACT)
                own = bound_fact(ev.ledger_facts)
                eb = (
                    ErrorBound(
                        max_abs=float(ev.max_error_bound or 0.0),
                        domain=str(ev.metadata.get("domain", "")),
                        notes=ev.summary,
                        evidence="assumed" if own is None else own.status.value,
                    )
                    if s_tier is SoundnessTier.BOUNDED_APPROX
                    else None
                )
                step = DerivationStep(
                    name=ev.name,
                    tier=s_tier,
                    target=res.kernel.term.name,
                    axis=None,
                    proof_mode="algebraic",
                    status=weakest_evidence(ev.ledger_facts)[0],
                    summary=ev.summary,
                    facts=ev.ledger_facts,
                    error_bound=eb,
                    metadata=dict(ev.metadata),
                )
                return self_or_kernel._with_step(
                    res.kernel.term,
                    step,
                    qualname_suffix=ev.name,
                    extra_metadata=dict(res.auxiliary),
                )
            except ImportError:
                return res
        return fn(self_or_kernel, *args, **kwargs)

    method.__name__ = fn.__name__
    method.__doc__ = fn.__doc__
    return method
