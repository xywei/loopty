# SPDX-License-Identifier: MIT
"""Soundness-gated ``Schedule -> LIR`` lowering routed through ``LIRTarget``.

Connects Loopty's checked polyhedral :class:`~loopty.schedule.Schedule`
representation to the structured :class:`~loopty.ir.lir.LIRKernel` dialect via
``loopy -> LIRTarget`` (:func:`~loopty.backends.lir_target.compose.lower_loopy_to_lir`)
followed by :func:`~loopty.ir.lir.optimize_lir`, while enforcing the exact same
S2 soundness gates (:func:`~loopty.verify.decided.check_basis`,
:func:`~loopty.verify.proof_gate.proof_gate`, ``strict_soundness`` / ``waive``)
and optional L2 Lean certification (:meth:`Schedule.certify`).

Pure :class:`~loopty.ir.lir.LIRKernel`, :class:`~loopty.ir.term.Term`, and
:class:`LIRScheduleSpec` inputs lower with **zero** ``loopy`` imports.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loopty.ir.lir import (
    LIRKernel,
    lower_term_to_lir,
    lower_transformed_term_to_lir,
    optimize_lir,
    verify_lir,
)

if TYPE_CHECKING:
    from loopty.ir.term import Term

__all__ = [
    "LIRScheduleSpec",
    "lower_schedule_to_lir",
]


@dataclass(frozen=True)
class LIRScheduleSpec:
    """Zero-``loopy`` polyhedral schedule snapshot for :func:`lower_schedule_to_lir`.

    Holds a lightweight polyhedral snapshot for zero-``loopy`` subprocesses and
    standalone AOT specs that never construct a ``loopy``-backed ``Schedule``.
    """

    term: Term
    layout_coords: Mapping[str, tuple[str, ...]]
    order: tuple[str, ...]
    domains: Mapping[str, Any]
    reindex: Any | None = None
    origin_stmt_ids: tuple[str, ...] | None = None
    origin_coords: Mapping[str, tuple[str, ...]] | None = None
    ordered_stmt_ids: tuple[str, ...] | None = None
    tags: Mapping[str, str] = field(default_factory=dict)
    windows: Mapping[str, Any] = field(default_factory=dict)
    gone: frozenset[str] = frozenset()
    sums: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    reduction_splits: tuple[tuple[str, str, str, int], ...] = ()
    _assumptions: tuple[Any, ...] = ()
    _waivers: Mapping[str, str] = field(default_factory=dict)
    _strict_soundness: bool | None = None


def _check_schedule_soundness(
    schedule: Any,
    *,
    checked_by_calls: bool,
    strict_soundness: bool | None,
    minimum_proof: str | None,
    certify: bool,
) -> bool:
    """Enforce S2 ``check_basis``, ``proof_gate``, and optional L2 ``certify()``.

    Returns ``True`` iff ``certify=True`` and Lean actually executed and
    certified at least one transformation step.
    """
    from loopty.verify.decided import check_basis, known_facts

    basis = check_basis(
        schedule,
        checked_by_calls=checked_by_calls,
        strict_soundness=strict_soundness,
    )
    from lanky.ledger import Status

    refuted_open = [f for f in basis.open if f.status is Status.REFUTED]
    if refuted_open:
        first = refuted_open[0]
        kind_note = (
            "out-of-bounds array access"
            if first.kind == "in-bounds"
            else first.kind
        )
        raise ValueError(
            f"Refused LIR lowering for {basis.name!r}: {kind_note} "
            f"({first.statement}; {first.id})"
        )

    if hasattr(schedule, "facts") and callable(schedule.facts):
        from loopty.ir.term import Term
        from loopty.verify.proof_gate import proof_gate

        raw_traced = getattr(schedule, "_traced", None)
        traced = (
            raw_traced
            if isinstance(raw_traced, Term)
            else getattr(schedule, "term", None)
        )
        assumed = tuple(getattr(schedule, "_assumptions", ()) or ())
        baseline = (
            list(known_facts(traced, assumed)) if isinstance(traced, Term) else []
        )
        # Explicit Schedule.assume(...) size preconditions are checked at runtime
        # on every compiled call; include them in baseline so proof_gate does not
        # confuse them with unproved rewrite/derivation assumptions.
        baseline.extend(
            f
            for f in schedule.facts()
            if getattr(f, "kind", None) == "assumption"
            and getattr(f, "status", None) is Status.ASSUMED
        )
        reason, weakest, _facts = proof_gate(
            schedule, baseline, minimum=minimum_proof
        )
        if reason is not None:
            name = getattr(getattr(schedule, "term", None), "name", repr(schedule))
            raise ValueError(
                f"proof_gate refused LIR lowering for {name!r} "
                f"(weakest={weakest}): {reason}"
            )

    lean_proved = False
    if certify:
        from loopty.schedule.certificate.certify import lean_proved_certificate

        if not hasattr(schedule, "certify") or not callable(schedule.certify):
            raise TypeError(
                f"certify=True requires a Schedule with .certify(); "
                f"got {type(schedule).__name__}"
            )
        cert = schedule.certify()
        is_certified = getattr(cert, "certified", None)
        if is_certified is None:
            is_certified = bool(cert)
        if not is_certified:
            steps = getattr(cert, "steps", ())
            uncertified = [
                st for st in steps if not getattr(st, "certified", False)
            ]
            details = "; ".join(str(st) for st in uncertified) or str(cert)
            raise RuntimeError(
                f"L2 Lean certification did not certify every step: {details}"
            )
        lean_proved = lean_proved_certificate(cert)
    return lean_proved


def _lower_schedule_to_lir_with_cert(
    schedule: Any,
    *,
    check_soundness: bool = True,
    checked_by_calls: bool = False,
    strict_soundness: bool | None = None,
    minimum_proof: str | None = None,
    certify: bool = False,
) -> tuple[LIRKernel, bool]:
    """Lower ``schedule`` to :class:`LIRKernel` and report if Lean proved >= 1 step."""
    if isinstance(schedule, LIRKernel):
        errors = verify_lir(schedule)
        if errors:
            from loopty.backends.lir_emitters import LIRVerificationError

            raise LIRVerificationError(schedule.name, errors)
        return schedule, False

    # Unwrap unified LIR-backed Schedule (non-polyhedral @kernel(non_polyhedral=True)).
    lir_sched = getattr(schedule, "_lir_schedule", None)
    if lir_sched is not None and isinstance(
        getattr(lir_sched, "kernel", None), LIRKernel
    ):
        lir_kernel = lir_sched.kernel
        errors = verify_lir(lir_kernel)
        if errors:
            from loopty.backends.lir_emitters import LIRVerificationError

            raise LIRVerificationError(lir_kernel.name, errors)
        return lir_kernel, False

    lean_proved = False
    if check_soundness:
        lean_proved = _check_schedule_soundness(
            schedule,
            checked_by_calls=checked_by_calls,
            strict_soundness=strict_soundness,
            minimum_proof=minimum_proof,
            certify=certify,
        )

    if isinstance(schedule, LIRScheduleSpec):
        lir_kernel = lower_transformed_term_to_lir(
            schedule.term,
            layout_coords=schedule.layout_coords,
            order=schedule.order,
            domains=schedule.domains,
            reindex=schedule.reindex,
            origin_stmt_ids=schedule.origin_stmt_ids,
            origin_coords=schedule.origin_coords,
            ordered_stmt_ids=schedule.ordered_stmt_ids,
            tags=schedule.tags,
            windows=schedule.windows,
            gone=schedule.gone,
            sums=schedule.sums,
            reduction_splits=schedule.reduction_splits,
        )
    elif (
        hasattr(schedule, "_term")
        and hasattr(schedule, "_layout")
        and hasattr(schedule, "_order")
        and hasattr(schedule, "_domains")
    ):
        try:
            from loopty.backends.lir_target.compose import lower_loopy_to_lir

            lir_kernel = lower_loopy_to_lir(schedule, verify=True)
            lir_kernel = optimize_lir(lir_kernel)
        except ModuleNotFoundError as exc:
            if exc.name and (exc.name == "loopy" or exc.name.startswith("loopy.")):
                layout = schedule._layout
                origin_layout = getattr(schedule, "_origin_layout", None)
                lir_kernel = lower_transformed_term_to_lir(
                    schedule._term,
                    layout_coords=layout.coords,
                    order=schedule._order,
                    domains=schedule._domains,
                    reindex=getattr(schedule, "_reindex", None),
                    origin_stmt_ids=(
                        origin_layout.stmt_ids
                        if origin_layout is not None
                        else layout.stmt_ids
                    ),
                    origin_coords=(
                        origin_layout.coords
                        if origin_layout is not None
                        else layout.coords
                    ),
                    ordered_stmt_ids=layout.ordered_stmt_ids,
                    tags=getattr(schedule, "_tags", {}),
                    windows=getattr(schedule, "_windows", {}),
                    gone=getattr(schedule, "_gone", ()),
                    sums=getattr(schedule, "_sums", {}),
                )
            else:
                raise
    elif hasattr(schedule, "term"):
        lir_kernel = lower_term_to_lir(schedule.term)
    else:
        from loopty.ir.term import Term

        if isinstance(schedule, Term):
            lir_kernel = lower_term_to_lir(schedule)
        else:
            raise TypeError(
                "lower_schedule_to_lir expects a Schedule, LIRScheduleSpec, "
                f"LIRKernel, @kernel, or Term; got {type(schedule).__name__}"
            )

    errors = verify_lir(lir_kernel)
    if errors:
        from loopty.backends.lir_emitters import LIRVerificationError

        raise LIRVerificationError(lir_kernel.name, errors)
    return lir_kernel, lean_proved


def lower_schedule_to_lir(
    schedule: Any,
    *,
    check_soundness: bool = True,
    checked_by_calls: bool = False,
    strict_soundness: bool | None = None,
    minimum_proof: str | None = None,
    certify: bool = False,
) -> LIRKernel:
    """Lower a checked :class:`~loopty.schedule.Schedule` to :class:`LIRKernel`.

    Routes transformed polyhedral :class:`~loopty.schedule.Schedule` objects
    directly through ``loopy -> LIRTarget``
    (:func:`~loopty.backends.lir_target.compose.lower_loopy_to_lir`) so
    ``substitute``, ``fuse(..., shift=...)``, ``split``, ``tile``,
    ``interchange``, ``reorder``, ``skew``, ``window``/``contract``,
    ``expand_reduction``, and ``tile_sums`` all receive exact ISL domain
    guards, followed by :func:`~loopty.ir.lir.optimize_lir`.

    Enforces the exact same soundness gates as the ``loopy`` backend:

    1. S2 :func:`~loopty.verify.decided.check_basis` (honoring ``strict_soundness``,
       ``Schedule.waive()``, and ambient ``waive()``).
    2. :func:`~loopty.verify.proof_gate.proof_gate` (rejecting any refuted fact
       or insufficient rewrite/derivation evidence).
    3. Optional L2 :meth:`~loopty.schedule.Schedule.certify` all-size Lean 4
       ``omega`` check when ``certify=True``.
    4. Structural LIR verification via :func:`~loopty.ir.lir.verify_lir`.
    """
    lir_kernel, _lean_proved = _lower_schedule_to_lir_with_cert(
        schedule,
        check_soundness=check_soundness,
        checked_by_calls=checked_by_calls,
        strict_soundness=strict_soundness,
        minimum_proof=minimum_proof,
        certify=certify,
    )
    return lir_kernel
