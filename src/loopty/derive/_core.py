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
    from loopty.ir.term import Term
    from loopty.schedule import Schedule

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
      mandatory error bound over a declared domain.

    A tier says what kind of rewrite a step is. It is no evidence that the step is
    right: :attr:`DerivationStep.status` says what is known of that.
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
    """Error bound required for ``SoundnessTier.BOUNDED_APPROX`` steps.

    ``evidence`` is the lanky status of the number: ``decided`` where interval or
    exact arithmetic settled it, ``tested`` where it is the largest error seen at
    sample points, an estimate and no bound, and ``assumed`` where nothing here
    checked it, as for a bound taken from the literature.
    """

    max_abs: float | None = None
    max_rel: float | None = None
    domain: str = ""
    norm: str = "linf"
    notes: str = ""
    #: What ``max_abs`` is a multiple of, where it is no absolute number.
    per: str = ""
    #: What is known of the number, as a lanky status.
    evidence: str = "assumed"

    def text(self) -> str:
        """The bound in one line, with what is known of it."""
        parts = []
        relation = "~" if self.evidence == "tested" else "<="
        if self.max_abs is not None:
            per = f" * {self.per}" if self.per else ""
            parts.append(f"max_abs{relation}{self.max_abs:.2e}{per}")
        if self.max_rel is not None:
            parts.append(f"max_rel{relation}{self.max_rel:.2e}")
        word = "estimated" if self.evidence == "tested" else self.evidence
        return f"{', '.join(parts)} ({word})"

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
    """Immutable audit record of one mathematical rewrite applied to a kernel.

    ``status`` is what the step's ``facts`` support, whatever is passed for it: the
    status of the weakest fact about the numbers, and ``assumed`` without one. A
    lower status that is passed stays. ``heuristic`` is whether that evidence is the
    word of a simplifier such as SymPy. A word that is no lanky status stays as it
    is, and ``audit()`` refuses it.
    """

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
    heuristic: bool = False

    @property
    def evidence(self) -> str:
        """The status in words, such as ``tested`` or ``decided (heuristic)``."""
        from loopty.derive._evidence import in_words

        return in_words(self.status, self.heuristic)

    def __post_init__(self) -> None:
        self._settle_status()
        if self.tier is SoundnessTier.BOUNDED_APPROX:
            if self.error_bound is None:
                raise DerivationRefusal(
                    f"derivation step {self.name!r} has tier=BOUNDED_APPROX "
                    "and must supply an ErrorBound"
                )

    def _settle_status(self) -> None:
        """Lower ``status`` to what the facts support."""
        from lanky.ledger import STATUS_STRENGTH, Status

        from loopty.derive._evidence import weakest_evidence

        try:
            said = Status(self.status)
        except ValueError:
            return
        known, heuristic = weakest_evidence(self.facts)
        have = STATUS_STRENGTH[Status(known)]
        if have < STATUS_STRENGTH[said]:
            object.__setattr__(self, "status", known)
            object.__setattr__(self, "heuristic", heuristic)
        elif have == STATUS_STRENGTH[said]:
            object.__setattr__(self, "heuristic", self.heuristic or heuristic)


@dataclass(frozen=True)
class DerivationReport:
    """Summary of all mathematical derivation steps and proof obligations.

    ``all_proved`` is whether every step, every fact and what they rest on is
    ``decided`` or more, and by no heuristic. It follows the weakest link. One step
    that is tested or assumed makes it false.
    """

    kernel_name: str
    origin_name: str
    steps: tuple[DerivationStep, ...]
    facts: tuple[Any, ...]
    error_bounds: tuple[ErrorBound, ...]
    soundness_tier: SoundnessTier
    refuted_count: int
    all_proved: bool
    conditioning: Any = None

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
                eb = f" [{step.error_bound.text()}]"
            lines.append(
                f"  {idx}. [{step.tier.value}] {step.name}({step.target}"
                + (f", axis={step.axis}" if step.axis else "")
                + f") via {step.proof_mode}: {step.evidence}{eb}"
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
    # Unwrap standalone Wave B--F result wrappers (DerivedResult, DerivedKernel,
    # SeriesDerivationResult, TaylorRecurrenceResult).
    if (
        hasattr(obj, "kernel")
        and not hasattr(obj, "term")
        and not callable(getattr(obj, "trace", None))
    ):
        return _extract_term_and_origin(obj.kernel)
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


def _all_shown(steps: Sequence[DerivationStep], facts: Sequence[Any]) -> bool:
    """Whether the weakest link of ``steps`` and ``facts`` is decided or more."""
    from loopty.derive._evidence import shown, weakest_evidence
    from loopty.verify.decided import DecidedFact, _rested_on, about_the_numbers

    if _count_refuted(facts) or not all(shown(s.status, s.heuristic) for s in steps):
        return False
    if any(about_the_numbers(fact) for fact in facts):
        if not shown(*weakest_evidence(facts)):
            return False
    typed = [fact for fact in facts if isinstance(fact, DecidedFact)]
    return not _rested_on(typed, checked_by_calls=False) and all(
        shown(fact.status.value) for fact in facts if fact.kind.endswith("-cells")
    )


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
        """The derived :class:`~loopty.ir.kernel.Kernel` / :class:`TermKernel`."""
        return self._kernel

    @property
    def origin(self) -> Any:
        """The original textbook ``@kernel`` that started this derivation."""
        return self._origin

    @property
    def term(self) -> Term:
        """The derived :class:`~loopty.ir.term.Term` IR."""
        return self._term

    @property
    def steps(self) -> tuple[DerivationStep, ...]:
        """Ordered sequence of applied :class:`DerivationStep` records."""
        return self._steps

    @property
    def facts(self) -> tuple[Any, ...]:
        """All ledger :class:`~lanky.ledger.Fact` objects accumulated so far."""
        return self._facts

    # ``Schedule(derivation)`` reads these two, as it does from a derived kernel, so
    # that it says what ``derivation.schedule()`` says of the steps.
    @property
    def _derivation_facts(self) -> tuple[Any, ...]:
        return self._facts

    @property
    def _derivation_report(self) -> DerivationReport | None:
        return self.report() if self._steps else None

    @property
    def soundness_tier(self) -> SoundnessTier:
        """Weakest (most permissive) :class:`SoundnessTier` across all steps."""
        return _overall_tier(self._steps)

    @property
    def metadata(self) -> dict[str, Any]:
        """Copy of auxiliary derivation metadata (e.g. generated buffer names)."""
        return dict(self._metadata)

    @property
    def lanky_known_refs(self) -> tuple[str, ...]:
        """Deduplicated ``lanky.known`` theorem references across all steps."""
        refs: list[str] = []
        seen: set[str] = set()
        for step in self._steps:
            sources: list[Any] = [step.metadata.get("lanky_known_refs", ())]
            ev = step.metadata.get("evidence")
            if ev is not None:
                sources.append(getattr(ev, "lanky_known_refs", ()))
            for fact in step.facts:
                prov = getattr(fact, "provenance", None)
                if isinstance(prov, Mapping):
                    sources.append(prov.get("lanky_known_refs", ()))
            for group in sources:
                for ref in group:
                    if isinstance(ref, str) and ref not in seen:
                        seen.add(ref)
                        refs.append(ref)
        return tuple(refs)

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
        return DerivationReport(
            kernel_name=self._term.name,
            origin_name=str(origin_name),
            steps=self._steps,
            facts=self._facts,
            error_bounds=error_bounds,
            soundness_tier=self.soundness_tier,
            refuted_count=refuted,
            all_proved=_all_shown(self._steps, self._facts),
        )

    def _with_step(
        self,
        new_term: Term,
        step: DerivationStep,
        *,
        qualname_suffix: str,
        extra_metadata: Mapping[str, Any] | None = None,
        same_loops: bool = False,
    ) -> Derivation:
        """Return a new :class:`Derivation` after verifying ``new_term``.

        With ``same_loops`` each statement stores what an old one stored, at the
        same loops, and is checked against it. A term that was checked against
        the one it comes from is not checked again. The step then has a fact of
        what isl found of the indexing, and one of what a comparison of the two
        kernels on drawn inputs says of the numbers.
        """
        from dataclasses import replace as replaced_step

        from loopty.derive.accuracy import _cells_fact, _values_fact
        from loopty.schedule.helpers import IllegalCast
        from loopty.schedule.rewrites import (
            derived,
            evidence_of,
            made_kernel,
            replaced,
            rewritten,
        )

        if evidence_of(new_term) is None:
            old = self._term
            try:
                if same_loops:
                    record = replaced(old, new_term, step.name, step.summary)
                    rewritten(old, new_term, record)
                else:
                    derived(new_term, old, by=step.name)
            except IllegalCast as exc:
                raise DerivationRefusal(str(exc), fact=exc.fact) from exc
            if same_loops:
                said = {
                    "term": None,
                    "where": new_term.where or "<derive>",
                    "owner": new_term.name,
                }
                step = replaced_step(
                    step,
                    facts=(
                        *step.facts,
                        _cells_fact(step.name, old, new_term, said),
                        _values_fact(step.name, old, new_term, step.summary, {}, said),
                    ),
                )

        origin_qual = getattr(
            self._kernel,
            "qualname",
            getattr(self._kernel, "__name__", new_term.name),
        )
        new_kernel = made_kernel(
            new_term,
            self._origin,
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
        from loopty.schedule import Schedule as ScheduleCls
        from loopty.schedule.batch_lift import TermKernel
        from loopty.schedule.rewrites import made_kernel

        report = self.report()
        kern = self._kernel
        if not isinstance(kern, TermKernel) and self._facts:
            kern = made_kernel(
                self._term,
                kern,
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
        sched._split_complex_meta = self._metadata.get("split_complex_meta")
        return sched

    # ------------------------------------------------------------------
    # Algebraic structure transforms integrated onto Derivation
    # ------------------------------------------------------------------

    def split_complex(self) -> Derivation:
        """Lower complex arrays and arithmetic into real-split SoA ``(re, im)``."""
        from loopty.schedule.split_complex import _split_complex_term

        split_term, meta = _split_complex_term(self._term)
        step = DerivationStep(
            name="split_complex",
            tier=SoundnessTier.EXACT,
            target="*",
            axis=None,
            proof_mode="algebraic",
            status=meta.fact.status.value,
            summary=(
                f"split complex symbols {sorted(meta.split_map)} into real-split "
                "SoA (re, im) buffers"
            ),
            facts=(meta.cells, meta.fact),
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
        from loopty.derive._evidence import weakest_evidence
        from loopty.ir.handles import Loop
        from loopty.schedule.algebraic import _fold_symmetric_term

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

        folded_term, guards, facts = _fold_symmetric_term(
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
            status=weakest_evidence(facts)[0],
            summary=(
                f"folded symmetric contraction along {axis_name!r} (parity={parity!r})"
            ),
            facts=facts,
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
        """Lower a closed-form indexed family into a recurrence."""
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

    def compensated_sum(
        self,
        target: str | Any = None,
        *,
        method: Literal["kahan", "neumaier", "klein"] = "neumaier",
        n_est: int = 1024,
    ) -> Derivation:
        """Rewrite ``reduce_sum`` via Kahan, Neumaier, or Klein summation."""
        from loopty.derive._dispatch import dispatch_compensated_sum

        return dispatch_compensated_sum(
            self, target, method=method, n_est=n_est
        )

    # ------------------------------------------------------------------
    # The verbs
    # ------------------------------------------------------------------

    def evaluate(
        self,
        target: Any = None,
        axis: Any = None,
        *,
        method: str = "horner",
        **kwargs: Any,
    ) -> Derivation:
        """Evaluate polynomials, recurrences, CFs, or interpolants stably.

        Supported ``method`` values: ``"horner"``, ``"estrin"``,
        ``"paterson_stockmeyer"``, ``"horner_with_derivs"``, ``"clenshaw"``,
        ``"goertzel"``, ``"lentz"`` / ``"continued_fraction"``,
        ``"barycentric"``, ``"decasteljau"``.
        """
        from loopty.derive._dispatch import dispatch_evaluate

        return dispatch_evaluate(self, target, axis, method=method, **kwargs)

    def recurrence(
        self,
        target: Any = None,
        axis: Any = None,
        *,
        family: Any = None,
        solver: str = "auto",
        direction: Literal["up", "down", "auto"] | None = None,
        verify: Literal["cas", "lean"] = "cas",
        domain: Mapping[str, Any] | tuple[float, float] | None = None,
        **kwargs: Any,
    ) -> Derivation:
        """Lower a closed-form family or PDE Green function into a recurrence.

        Supported ``solver`` values: ``"auto"``, ``"up"``, ``"down"`` /
        ``"miller"``, ``"olver"``, ``"pde_taylor"``.
        """
        from loopty.derive._dispatch import dispatch_recurrence

        return dispatch_recurrence(
            self,
            target,
            axis,
            family=family,
            solver=solver,
            direction=direction,
            verify=verify,
            domain=domain,
            **kwargs,
        )

    def stabilize(
        self,
        target: Any = None,
        *,
        method: str = "auto",
        **kwargs: Any,
    ) -> Derivation:
        """Apply Tier 2 numerical-accuracy and floating-point rescues.

        Supported ``method`` values: ``"auto"``, ``"cancellation"``,
        ``"kahan_fma"`` / ``"kahan_diff_of_products"``, ``"compensated_sum"``
        (or ``"kahan"``/``"neumaier"``/``"klein"``), ``"dot2"`` /
        ``"compensated_dot"``, ``"cody_waite"``, ``"double_double"``,
        ``"shewchuk"``, ``"log_semiring"``, ``"qr"`` / ``"qr_least_squares"``,
        ``"welford"``, ``"online_softmax"``, ``"erfcx"``, ``"kahan_angle"``,
        ``"kahan_heron"``, ``"stable_givens"``, ``"equilibrate"``.
        """
        from loopty.derive._dispatch import dispatch_stabilize

        return dispatch_stabilize(self, target, method=method, **kwargs)

    def approximate(
        self,
        target: Any = None,
        tol: float | None = None,
        *,
        method: str = "auto",
        **kwargs: Any,
    ) -> Derivation:
        """Apply bounded approximations or strength-reduction rewrites.

        ``tol`` is mandatory for bounded approximation methods (``"minimax"``,
        ``"economize"``, ``"pade"``, ``"newton"``, ``"halley"``, ``"stitch"``,
        ``"sparsify"`` with non-structural mode). Also supports Tier 1
        ``"base_change"``, ``"strength_reduce"``, and ``"sparsify"`` with
        ``mode="structural"``.
        """
        from loopty.derive._dispatch import dispatch_approximate

        return dispatch_approximate(self, target, tol, method=method, **kwargs)

    def factor(
        self,
        target: Any = None,
        *,
        method: str = "symmetric",
        **kwargs: Any,
    ) -> Derivation:
        """Exploit algebraic, bilinear, spectral, or precision-slicing factorizations.

        Supported ``method`` values: ``"symmetric"``, ``"complex_split"``,
        ``"gauss_3m"``, ``"winograd"``, ``"karatsuba"``, ``"butterfly"``,
        ``"real_fft"``, ``"two_real_fft"``, ``"dct_via_fft"``, ``"bluestein"``,
        ``"wavelet_lifting"``, ``"christoffel_darboux"``,
        ``"addition_theorem"``, ``"ozaki"``, ``"regge_racah"``.
        """
        from loopty.derive._dispatch import dispatch_factor

        return dispatch_factor(self, target, method=method, **kwargs)

    def accelerate(
        self,
        target: Any = None,
        *,
        method: str = "auto",
        **kwargs: Any,
    ) -> Derivation:
        """Accelerate slowly convergent series, sums, or lattice sums.

        Supported ``method`` values: ``"auto"`` (``"levin_u"``), ``"euler"``,
        ``"aitken"``, ``"wynn"``, ``"levin_u"``, ``"richardson"``,
        ``"euler_maclaurin"``, ``"poisson_ewald"``.
        """
        from loopty.derive._dispatch import dispatch_accelerate

        return dispatch_accelerate(self, target, method=method, **kwargs)

    def reduce_domain(
        self,
        target: Any = None,
        *,
        rule: str = "kummer",
        **kwargs: Any,
    ) -> Derivation:
        """Apply functional domain-reduction and range-reduction identities.

        Supported ``rule`` values: ``"kummer"``, ``"pfaff"``, ``"euler_2f1"``,
        ``"mobius"``, ``"gamma_reflection"``, ``"gamma_duplication"``,
        ``"agm"``, ``"carlson"``, ``"exp_scale"``, ``"cody_waite"``.
        """
        from loopty.derive._dispatch import dispatch_reduce_domain

        return dispatch_reduce_domain(self, target, rule=rule, **kwargs)

    def solve_structured(
        self,
        target: Any = None,
        *,
        structure: str = "low_rank",
        **kwargs: Any,
    ) -> Derivation:
        """Lower dense linear algebra into structure-exploiting fast solvers.

        Supported ``structure`` values: ``"low_rank"``, ``"woodbury"``,
        ``"sherman_morrison"``, ``"cyclic_tridiag"``, ``"broyden"``,
        ``"broyden_inverse"``, ``"lbfgs"``, ``"toeplitz"``, ``"vandermonde"``,
        ``"cyclic_reduction"``, ``"householder"``, ``"iterative_refine"``.
        """
        from loopty.derive._dispatch import dispatch_solve_structured

        return dispatch_solve_structured(
            self, target, structure=structure, **kwargs
        )

    def integrate(
        self,
        target: Any = None,
        *,
        method: str = "de_tanh_sinh",
        **kwargs: Any,
    ) -> Derivation:
        """Derive quadrature, singular-integral, or structure-preserving ODE kernels.

        Supported ``method`` values: ``"de_tanh_sinh"``, ``"golub_welsch"``,
        ``"filon"``, ``"levin"``, ``"singularity_subtract"``, ``"verlet"``,
        ``"strang"``, ``"yoshida4"``, ``"adi"``, ``"phase_amplitude"``.
        """
        from loopty.derive._dispatch import dispatch_integrate

        return dispatch_integrate(self, target, method=method, **kwargs)

    def parallelize_math(
        self,
        target: Any = None,
        *,
        method: str = "counter_rng",
        **kwargs: Any,
    ) -> Derivation:
        """Replace sequential/branchy math with SIMD/GPU-parallel primitives.

        Supported ``method`` values: ``"counter_rng"``, ``"sobol_gray"``,
        ``"sorting_network"``, ``"branchless_bsearch"``, ``"morton_encode"``,
        ``"morton_decode"``, ``"montgomery"``, ``"bit_reversal"``.
        """
        from loopty.derive._dispatch import dispatch_parallelize_math

        return dispatch_parallelize_math(self, target, method=method, **kwargs)

    # ------------------------------------------------------------------
    # Pipe Composition & Uniform Inspection / Audit
    # ------------------------------------------------------------------

    def __or__(self, rule: Any) -> Derivation:
        """Apply a pipeable :class:`~loopty.derive.rules.Rule` or ``RulePipeline``."""
        apply_fn = getattr(rule, "apply", None)
        if callable(apply_fn):
            return apply_fn(self)
        return NotImplemented

    def explain(self) -> str:
        """Return a clean tabular summary of all applied derivation steps."""
        from loopty.derive._dispatch import explain_derivation

        return explain_derivation(self)

    def audit(
        self,
        *,
        check_conditioning: bool = False,
        dynamic_range_warn: float = 1e8,
        dynamic_range_fail: float | None = None,
        check_dead_columns: bool = False,
        check_dead_rows: bool = False,
        dtype: Any | None = None,
    ) -> DerivationReport:
        """Assert ``0 REFUTED`` facts, error bounds, and optional conditioning.

        A step that is only tested or assumed passes. ``all_proved`` of the report
        says whether there is one, and ``explain()`` names it.
        """
        from loopty.derive._dispatch import audit_derivation

        return audit_derivation(
            self,
            check_conditioning=check_conditioning,
            dynamic_range_warn=dynamic_range_warn,
            dynamic_range_fail=dynamic_range_fail,
            check_dead_columns=check_dead_columns,
            check_dead_rows=check_dead_rows,
            dtype=dtype,
        )

    def __repr__(self) -> str:
        return (
            f"Derivation({self._term.name!r}, steps={len(self._steps)}, "
            f"tier={self.soundness_tier.value})"
        )


class _DeriveCallable:
    """Callable entrypoint for ``loopty.derive(kernel)`` that also exposes the
    ``loopty.derive`` package attributes so ``import loopty.derive.<sub> as x``
    and ``loopty.derive(kernel)`` work seamlessly side by side.
    """

    __name__ = "derive"
    __qualname__ = "derive"
    __module__ = "loopty.derive"

    def __call__(self, kernel: Any) -> Derivation:
        """Wrap a Loopty ``@kernel``, ``Schedule``, or ``Derivation`` for derivation."""
        if isinstance(kernel, Derivation):
            return kernel
        return Derivation(kernel)

    def __getattr__(self, name: str) -> Any:
        import importlib

        mod = importlib.import_module("loopty.derive")
        return getattr(mod, name)

    def __dir__(self) -> list[str]:
        import importlib

        mod = importlib.import_module("loopty.derive")
        return sorted({*dir(type(self)), *dir(mod)})

    def __repr__(self) -> str:
        return "<function loopty.derive>"


derive: Any = _DeriveCallable()
