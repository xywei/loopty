"""Core derivation framework for ``loopty.derive``.

Provides the 3-layer mathematical derivation abstraction:

    Textbook ``@kernel`` -> ``loopty.derive`` -> ``Schedule`` -> Compiled

Heavy dependencies (``islpy``, ``loopy``, ``numpy``, ``sympy``, ``lanky``) remain
strictly lazy so importing ``loopty`` or ``loopty.derive`` preserves Loopty's
zero-heavy-import startup boundary.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    from loopty.schedule import Schedule
    from loopty.term import Term

__all__ = [
    "Derivation",
    "DerivationError",
    "DerivationRefusal",
    "DerivationReport",
    "DerivationStep",
    "ErrorBound",
    "SoundnessTier",
    "derive",
    "register_derivation_method",
]


class SoundnessTier(StrEnum):
    """Mathematical soundness classification for a derivation rewrite step.

    - ``EXACT``: Algebraic / real-number identity (exact over ``Real``/``Complex``,
      differing in floating point only by rounding order).
    - ``ACCURACY_RESCUE``: Exact real identity specifically chosen to cure a
      floating-point catastrophe (cancellation, overflow, parasitic instability).
    - ``BOUNDED_APPROX``: Controlled mathematical approximation carrying a
      mandatory certified interval error bound over a declared domain.
    """

    EXACT = "EXACT"
    ACCURACY_RESCUE = "ACCURACY_RESCUE"
    BOUNDED_APPROX = "BOUNDED_APPROX"


_TIER_SEVERITY: Mapping[SoundnessTier, int] = {
    SoundnessTier.EXACT: 0,
    SoundnessTier.ACCURACY_RESCUE: 1,
    SoundnessTier.BOUNDED_APPROX: 2,
}


class DerivationError(TypeError):
    """Base error raised when a mathematical derivation step cannot be applied."""

    def __init__(self, message: str, *, fact: Any = None) -> None:
        super().__init__(message)
        self.fact = fact


class DerivationRefusal(DerivationError):
    """Refusal of an unsound, unstable, or unverified derivation transform."""


@dataclass(frozen=True)
class ErrorBound:
    """Certified error bound required for ``SoundnessTier.BOUNDED_APPROX`` steps."""

    max_abs: float | None = None
    max_rel: float | None = None
    domain: str = ""
    norm: str = "linf"
    notes: str = ""

    def __post_init__(self) -> None:
        if self.max_abs is None and self.max_rel is None:
            raise DerivationRefusal(
                "ErrorBound requires at least one finite non-negative bound "
                "(max_abs or max_rel)"
            )
        for label, val in (("max_abs", self.max_abs), ("max_rel", self.max_rel)):
            if val is not None:
                if (
                    isinstance(val, bool)
                    or not isinstance(val, int | float)
                    or not math.isfinite(val)
                    or val < 0.0
                ):
                    raise DerivationRefusal(
                        f"ErrorBound.{label} must be a finite non-negative float, "
                        f"got {val!r}"
                    )


@dataclass(frozen=True)
class DerivationStep:
    """Immutable audit record of one mathematical rewrite applied to a kernel."""

    name: str
    tier: SoundnessTier
    target: str
    axis: str | None
    proof_mode: Literal["cas", "lean", "isl", "algebraic"]
    status: str
    summary: str
    facts: tuple[Any, ...] = ()
    error_bound: ErrorBound | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.tier is SoundnessTier.BOUNDED_APPROX:
            if self.error_bound is None:
                raise DerivationRefusal(
                    f"derivation step {self.name!r} has tier=BOUNDED_APPROX "
                    "and must supply a certified ErrorBound"
                )


@dataclass(frozen=True)
class DerivationReport:
    """Summary of all mathematical derivation steps and proof obligations."""

    kernel_name: str
    origin_name: str
    steps: tuple[DerivationStep, ...]
    facts: tuple[Any, ...]
    error_bounds: tuple[ErrorBound, ...]
    soundness_tier: SoundnessTier
    refuted_count: int
    all_proved: bool

    def summary(self) -> str:
        lines = [
            f"DerivationReport({self.origin_name} -> {self.kernel_name})",
            f"  soundness_tier: {self.soundness_tier.value}",
            f"  steps: {len(self.steps)}, facts: {len(self.facts)}, "
            f"refuted: {self.refuted_count}",
        ]
        for idx, step in enumerate(self.steps, start=1):
            eb = ""
            if step.error_bound is not None:
                parts = []
                if step.error_bound.max_abs is not None:
                    parts.append(f"max_abs<={step.error_bound.max_abs:.2e}")
                if step.error_bound.max_rel is not None:
                    parts.append(f"max_rel<={step.error_bound.max_rel:.2e}")
                eb = f" [{', '.join(parts)}]"
            lines.append(
                f"  {idx}. [{step.tier.value}] {step.name}({step.target}"
                + (f", axis={step.axis}" if step.axis else "")
                + f") via {step.proof_mode}: {step.status}{eb}"
            )
        return "\n".join(lines)


# Extension registry allowing modular derivation waves (accuracy, approx, tricks,
# pde_recurrence) to register methods cleanly on Derivation without circular
# imports or monolithic files.
_EXTENSION_METHODS: dict[str, Callable[..., Any]] = {}


def register_derivation_method(
    name: str,
    fn: Callable[..., Any] | None = None,
) -> Any:
    """Register an extension method ``name`` onto :class:`Derivation`.

    Can be used directly ``register_derivation_method("foo", impl)`` or as a
    decorator ``@register_derivation_method("foo")``.
    """

    def _attach(func: Callable[..., Any]) -> Callable[..., Any]:
        _EXTENSION_METHODS[name] = func
        setattr(Derivation, name, func)
        return func

    if fn is not None:
        return _attach(fn)
    return _attach


def _extract_term_and_origin(
    obj: Any,
) -> tuple[Any, Term, Any, tuple[DerivationStep, ...], tuple[Any, ...]]:
    """Unwrap a ``Kernel``, ``TermKernel``, ``Schedule``, or ``Derivation``."""
    if isinstance(obj, Derivation):
        return (obj._kernel, obj._term, obj._origin, obj._steps, obj._facts)
    if type(obj).__name__ == "Schedule" and type(obj).__module__.startswith("loopty"):
        src = obj._source
        return (src, obj._term, getattr(src, "_origin", src), (), tuple(obj.facts()))
    term = getattr(obj, "term", None)
    if term is None:
        trace_fn = getattr(obj, "trace", None)
        if callable(trace_fn):
            term = trace_fn()
    if term is None:
        raise TypeError(
            f"derive() expects a Loopty @kernel, Schedule, or Derivation, "
            f"got {type(obj).__name__}"
        )
    origin = getattr(obj, "_origin", obj)
    return (obj, term, origin, (), ())


def _count_refuted(facts: Sequence[Any]) -> int:
    count = 0
    for f in facts:
        status = getattr(f, "status", None)
        val = getattr(status, "value", status)
        if val == "refuted":
            count += 1
    return count


def _overall_tier(steps: Sequence[DerivationStep]) -> SoundnessTier:
    if not steps:
        return SoundnessTier.EXACT
    return max((s.tier for s in steps), key=lambda t: _TIER_SEVERITY[t])


class Derivation:
    """Immutable fluent mathematical derivation over a Loopty ``@kernel``.

    Records every algebraic/analytical rewrite with its :class:`SoundnessTier`,
    proof status (``0 REFUTED``), and ledger :class:`~lanky.ledger.Fact` rows,
    and hands off cleanly to :class:`~loopty.schedule.Schedule` via
    :meth:`schedule`.
    """

    def __init__(
        self,
        kernel: Any,
        *,
        _term: Term | None = None,
        _origin: Any = None,
        _steps: tuple[DerivationStep, ...] = (),
        _facts: tuple[Any, ...] = (),
        _metadata: Mapping[str, Any] | None = None,
    ) -> None:
        if _term is None:
            k_obj, term, origin, steps, facts = _extract_term_and_origin(kernel)
            self._kernel: Any = k_obj
            self._term: Term = term
            self._origin: Any = origin if _origin is None else _origin
            self._steps: tuple[DerivationStep, ...] = _steps or steps
            self._facts: tuple[Any, ...] = _facts or facts
        else:
            self._kernel = kernel
            self._term = _term
            self._origin = kernel if _origin is None else _origin
            self._steps = tuple(_steps)
            self._facts = tuple(_facts)
        self._metadata: dict[str, Any] = dict(_metadata or {})

    @property
    def kernel(self) -> Any:
        """The derived :class:`~loopty.kernel.Kernel` / :class:`TermKernel`."""
        return self._kernel

    @property
    def origin(self) -> Any:
        """The original textbook ``@kernel`` that started this derivation."""
        return self._origin

    @property
    def term(self) -> Term:
        """The derived :class:`~loopty.term.Term` IR."""
        return self._term

    @property
    def steps(self) -> tuple[DerivationStep, ...]:
        """Ordered sequence of applied :class:`DerivationStep` records."""
        return self._steps

    @property
    def facts(self) -> tuple[Any, ...]:
        """All ledger :class:`~lanky.ledger.Fact` objects accumulated so far."""
        return self._facts

    @property
    def soundness_tier(self) -> SoundnessTier:
        """Weakest (most permissive) :class:`SoundnessTier` across all steps."""
        return _overall_tier(self._steps)

    @property
    def metadata(self) -> dict[str, Any]:
        """Copy of auxiliary derivation metadata (e.g. generated buffer names)."""
        return dict(self._metadata)

    def report(self) -> DerivationReport:
        """Build a :class:`DerivationReport` summarizing all steps and proofs."""
        refuted = _count_refuted(self._facts)
        error_bounds = tuple(
            s.error_bound for s in self._steps if s.error_bound is not None
        )
        origin_name = getattr(
            self._origin,
            "__name__",
            getattr(self._origin, "qualname", self._term.name),
        )
        all_proved = refuted == 0 and all(
            s.status in ("decided", "proved", "certified") for s in self._steps
        )
        return DerivationReport(
            kernel_name=self._term.name,
            origin_name=str(origin_name),
            steps=self._steps,
            facts=self._facts,
            error_bounds=error_bounds,
            soundness_tier=self.soundness_tier,
            refuted_count=refuted,
            all_proved=all_proved,
        )

    def _with_step(
        self,
        new_term: Term,
        step: DerivationStep,
        *,
        qualname_suffix: str,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> Derivation:
        """Return a new :class:`Derivation` after verifying ``new_term``."""
        from lanky.ledger import Status

        from loopty._schedule.batch_lift import TermKernel
        from loopty.oracle import IslOracle
        from loopty.typing import facts_for

        checked = facts_for(new_term, IslOracle())
        refuted = [f for f in checked if f.status == Status.REFUTED]
        if refuted:
            details = "; ".join(f"{f.id}: {f.statement}" for f in refuted)
            raise DerivationRefusal(
                f"{step.name} failed ISL verification on derived term "
                f"{new_term.name!r}: {details}",
                fact=refuted[0],
            )

        origin_qual = getattr(
            self._kernel,
            "qualname",
            getattr(self._kernel, "__name__", new_term.name),
        )
        new_kernel = TermKernel(
            new_term,
            origin=self._origin,
            qualname=f"{origin_qual}.{qualname_suffix}",
            where=getattr(self._origin, "where", new_term.where),
            module=getattr(self._origin, "module", ""),
        )
        new_facts = (*self._facts, *step.facts)
        new_steps = (*self._steps, step)
        new_meta = {**self._metadata, **(extra_metadata or {})}
        out = Derivation(
            new_kernel,
            _term=new_term,
            _origin=self._origin,
            _steps=new_steps,
            _facts=new_facts,
            _metadata=new_meta,
        )
        new_kernel._derivation_facts = new_facts
        new_kernel._derivation_report = out.report()
        return out

    def schedule(
        self,
        target: str | None = None,
        sizes: dict[str, int] | None = None,
        *,
        _layouts: dict[str, str] | None = None,
    ) -> Schedule:
        """Hand off the derived kernel to :class:`~loopty.schedule.Schedule`.

        Preserves all accumulated derivation facts and the
        :class:`DerivationReport` on the returned :class:`Schedule` so
        ``sched.facts()``, ``sched.derivation_report``, ``sched.precision(...)``,
        and ``trace_precision(sched, ...)`` all observe them.
        """
        from loopty._schedule.batch_lift import TermKernel
        from loopty.schedule import Schedule as ScheduleCls

        report = self.report()
        kern = self._kernel
        if not isinstance(kern, TermKernel) and self._facts:
            kern = TermKernel(
                self._term,
                origin=self._origin,
                qualname=getattr(
                    kern, "qualname", getattr(kern, "__name__", self._term.name)
                ),
                where=getattr(kern, "where", self._term.where),
                module=getattr(kern, "module", ""),
            )
        if isinstance(kern, TermKernel):
            kern._derivation_facts = self._facts
            kern._derivation_report = report

        sched = ScheduleCls(
            kern,
            target=target,
            sizes=sizes,
            _layouts=_layouts,
        )
        sched._derivation_facts = self._facts
        sched._derivation_report = report
        return sched

    # ------------------------------------------------------------------
    # Algebraic structure transforms integrated onto Derivation
    # ------------------------------------------------------------------

    def split_complex(self) -> Derivation:
        """Lower complex arrays and arithmetic into real-split SoA ``(re, im)``."""
        from loopty._schedule.algebraic import _split_complex_term

        split_term, meta = _split_complex_term(self._term)
        step = DerivationStep(
            name="split_complex",
            tier=SoundnessTier.EXACT,
            target="*",
            axis=None,
            proof_mode="algebraic",
            status="decided",
            summary=(
                f"split complex symbols {sorted(meta.split_map)} into real-split "
                "SoA (re, im) buffers"
            ),
            facts=(meta.fact,) if meta.fact is not None else (),
            metadata={"split_map": dict(meta.split_map)},
        )
        return self._with_step(
            split_term,
            step,
            qualname_suffix="split_complex()",
            extra_metadata={"split_complex_meta": meta},
        )

    def fold_symmetric(
        self,
        axis: Any,
        *,
        parity: str = "even_odd",
        matrix: Any = None,
        rtol: float | None = None,
        atol: float | None = None,
    ) -> Derivation:
        """Fold a symmetric contraction along ``axis`` into even/odd halves."""
        from loopty._schedule.algebraic import _fold_symmetric_term
        from loopty.handles import Loop

        if isinstance(axis, str):
            axis_name = axis
        elif isinstance(axis, Loop):
            axis_name = (
                axis.made
                if axis.made is not None
                else (axis.binder.name if axis.binder is not None else str(axis))
            )
        else:
            axis_name = getattr(axis, "name", str(axis))

        folded_term, guards, fact = _fold_symmetric_term(
            self._term,
            axis_name,
            parity=parity,
            matrix=matrix,
            rtol=rtol,
            atol=atol,
        )
        step = DerivationStep(
            name="fold_symmetric",
            tier=SoundnessTier.EXACT,
            target="*",
            axis=axis_name,
            proof_mode="algebraic",
            status="decided",
            summary=(
                f"folded symmetric contraction along {axis_name!r} (parity={parity!r})"
            ),
            facts=(fact,),
            metadata={"parity": parity, "guards": guards},
        )
        return self._with_step(
            folded_term,
            step,
            qualname_suffix=f"fold_symmetric({axis_name})",
            extra_metadata={"symmetry_guards": guards},
        )

    # ------------------------------------------------------------------
    # Family 1: Verified Recurrence, Horner, Estrin, Paterson-Stockmeyer, Clenshaw
    # ------------------------------------------------------------------

    def to_recurrence(
        self,
        target: str | Any,
        axis: str | Any,
        *,
        family: Any = None,
        direction: Literal["up", "down", "auto"] = "auto",
        verify: Literal["cas", "lean"] = "cas",
        domain: Mapping[str, Any] | tuple[float, float] | None = None,
    ) -> Derivation:
        """Lower a closed-form indexed family into a verified recurrence."""
        from loopty.derive.recurrence import apply_to_recurrence

        return apply_to_recurrence(
            self,
            target,
            axis,
            family=family,
            direction=direction,
            verify=verify,
            domain=domain,
        )

    def horner(
        self,
        target: str | Any,
        axis: str | Any,
        *,
        verify: Literal["cas", "lean"] = "cas",
    ) -> Derivation:
        """Lower a polynomial sum ``sum_d c_d * x**d`` into Horner's rule."""
        from loopty.derive.recurrence import apply_horner

        return apply_horner(self, target, axis, verify=verify)

    def estrin(
        self,
        target: str | Any,
        axis: str | Any,
        *,
        verify: Literal["cas", "lean"] = "cas",
    ) -> Derivation:
        """Lower a polynomial sum ``sum_d c_d * x**d`` into Estrin's tree."""
        from loopty.derive.recurrence import apply_estrin

        return apply_estrin(self, target, axis, verify=verify)

    def paterson_stockmeyer(
        self,
        target: str | Any,
        axis: str | Any,
        *,
        block_size: int | None = None,
        verify: Literal["cas", "lean"] = "cas",
    ) -> Derivation:
        """Lower a polynomial sum via Paterson-Stockmeyer baby-step/giant-step."""
        from loopty.derive.recurrence import apply_paterson_stockmeyer

        return apply_paterson_stockmeyer(
            self, target, axis, block_size=block_size, verify=verify
        )

    def clenshaw(
        self,
        target: str | Any,
        axis: str | Any,
        *,
        family: Any = None,
        verify: Literal["cas", "lean"] = "cas",
    ) -> Derivation:
        """Lower ``sum_k c_k * phi_k(x)`` via backward Clenshaw evaluation."""
        from loopty.derive.recurrence import ChebyshevT, apply_clenshaw

        fam = ChebyshevT if family is None else family
        return apply_clenshaw(self, target, axis, family=fam, verify=verify)

    def __repr__(self) -> str:
        return (
            f"Derivation({self._term.name!r}, steps={len(self._steps)}, "
            f"tier={self.soundness_tier.value})"
        )


def derive(kernel: Any) -> Derivation:
    """Wrap a Loopty ``@kernel``, ``Schedule``, or ``Derivation`` for derivation."""
    if isinstance(kernel, Derivation):
        return kernel
    return Derivation(kernel)
