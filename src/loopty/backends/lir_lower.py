# SPDX-License-Identifier: MIT
"""Soundness-gated ``Schedule -> LIR`` lowering with zero ``loopy`` imports.

Connects Loopty's checked polyhedral :class:`~loopty.schedule.Schedule`
representation (``Term``, coordinate layout, loop nest order, ISL domains and
reindexing map, loop tags, contracted windows, and reduction splits) directly
to the structured :class:`~loopty.ir.lir.LIRKernel` dialect while enforcing
the exact same S2 soundness gates (:func:`~loopty.verify.decided.check_basis`,
:func:`~loopty.verify.proof_gate.proof_gate`, ``strict_soundness`` /
``waive``) and optional L2 Lean certification (:meth:`Schedule.certify`).

This module imports **no** ``loopy`` and no eager ``islpy``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loopty.ir.lir import (
    LIRKernel,
    lower_term_to_lir,
    lower_transformed_term_to_lir,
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

    Holds the exact same polyhedral fields that :class:`~loopty.schedule.Schedule`
    maintains, allowing end-to-end ``ScheduleSpec -> LIR -> C99`` lowering and
    compilation in a process that never imports ``loopy``.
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


def _extract_reduction_splits(
    schedule: Any,
) -> tuple[tuple[str, str, str, int], ...]:
    """Extract ``(orig, outer, inner, factor)`` tuples for split reductions."""
    steps = getattr(schedule, "_steps", ())
    sums = getattr(schedule, "_sums", {})
    if not steps or not sums:
        return ()

    all_sum_inames: set[str] = {
        nm for inames in sums.values() for nm in inames
    }
    records = getattr(schedule, "_records", ())
    splits: list[tuple[str, str, str, int]] = []
    # Match split steps on reduction inames (which leave _layout.coords unchanged).
    for step_idx, step in enumerate(steps):
        if not isinstance(step, tuple) or len(step) < 2:
            continue
        method, args = step[0], step[1]
        if method != "split" or len(args) < 2:
            continue
        factor = args[1]
        if not isinstance(factor, int) or isinstance(factor, bool) or factor < 2:
            continue
        # Resolve loop name from handle or string.
        loop_arg = args[0]
        raw_name: str | None = None
        if isinstance(loop_arg, str):
            raw_name = loop_arg
        else:
            # Loop handle: repr is e.g. 'matmul.r' or 'matmul.r.outer'.
            rep = repr(loop_arg)
            if "." in rep:
                tail = rep.split(".", 1)[1]
                raw_name = tail.replace(".", "_")
        if raw_name is None:
            continue
        out_name = f"{raw_name}_outer"
        in_name = f"{raw_name}_inner"
        # Only treat as a reduction split if the resulting names appear in sums
        # (or were further split) and did not come from a statement coordinate split.
        rec = records[step_idx] if step_idx < len(records) else None
        if rec is not None and rec.isl_maps:
            continue
        if (
            out_name in all_sum_inames
            or in_name in all_sum_inames
            or any(nm.startswith(f"{out_name}_") for nm in all_sum_inames)
            or any(nm.startswith(f"{in_name}_") for nm in all_sum_inames)
        ):
            splits.append((raw_name, out_name, in_name, factor))
    return tuple(splits)


def _check_schedule_soundness(
    schedule: Any,
    *,
    checked_by_calls: bool,
    strict_soundness: bool | None,
    minimum_proof: str | None,
    certify: bool,
) -> None:
    """Enforce S2 ``check_basis``, ``proof_gate``, and optional L2 ``certify()``."""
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
        baseline = known_facts(traced, assumed) if isinstance(traced, Term) else ()
        reason, weakest, _facts = proof_gate(
            schedule, baseline, minimum=minimum_proof
        )
        if reason is not None:
            name = getattr(getattr(schedule, "term", None), "name", repr(schedule))
            raise ValueError(
                f"proof_gate refused LIR lowering for {name!r} "
                f"(weakest={weakest}): {reason}"
            )

    if certify:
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


def _has_nonzero_shift_fuse(schedule: Any) -> bool:
    """Return True if ``schedule`` recorded a ``fuse(..., shift!=0)`` step."""
    for step in getattr(schedule, "_steps", ()) or ():
        if not isinstance(step, tuple) or len(step) < 3 or step[0] != "fuse":
            continue
        kwargs = step[2]
        if not isinstance(kwargs, Mapping):
            continue
        shift = kwargs.get("shift", 0)
        if isinstance(shift, int) and not isinstance(shift, bool) and shift != 0:
            return True
        if isinstance(shift, (tuple, list)) and any(
            isinstance(s, int) and not isinstance(s, bool) and s != 0 for s in shift
        ):
            return True
    return False


def _refuse_unsupported_affine_schedule_for_lir(schedule: Any) -> None:
    """Refuse affine transforms that MUST be lowered via ``loopy``."""
    substituted = getattr(schedule, "_substituted", ())
    if substituted:
        raise NotImplementedError(
            f"Schedule.substitute({', '.join(map(str, substituted))}) requires "
            "loopy lowering; LIR is strictly non-polyhedral glue and never drops "
            "a producer without substituting into every consumer."
        )
    if _has_nonzero_shift_fuse(schedule):
        raise NotImplementedError(
            "Shifted fuse(..., shift=...) requires loopy lowering "
            "(isl.AstBuild emits exact per-statement domain guards)."
        )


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

    Consumes the schedule's actual recorded polyhedral transformations
    (``split``, ``tile``, ``interchange``, ``reorder``, ``skew``, ``affine``,
    ``fuse``, ``unroll``, ``vectorize``/``simd``, ``parallel``,
    ``expand_reduction``, ``tile_sums``/``contract``, ``substitute``) with
    **zero** ``loopy`` imports, while enforcing the exact same soundness gates
    as the ``loopy`` backend:

    1. S2 :func:`~loopty.verify.decided.check_basis` (honoring ``strict_soundness``,
       ``Schedule.waive()``, and ambient ``waive()``).
    2. :func:`~loopty.verify.proof_gate.proof_gate` (rejecting any refuted fact
       or insufficient rewrite/derivation evidence).
    3. Optional L2 :meth:`~loopty.schedule.Schedule.certify` all-size Lean 4
       ``omega`` check when ``certify=True``.
    4. Structural LIR verification via :func:`~loopty.ir.lir.verify_lir`.
    """
    if isinstance(schedule, LIRKernel):
        errors = verify_lir(schedule)
        if errors:
            from loopty.backends.lir_emitters import LIRVerificationError

            raise LIRVerificationError(schedule.name, errors)
        return schedule

    if check_soundness:
        _check_schedule_soundness(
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
        _refuse_unsupported_affine_schedule_for_lir(schedule)
        layout = schedule._layout
        origin_layout = getattr(schedule, "_origin_layout", None)
        lir_kernel = lower_transformed_term_to_lir(
            schedule._term,
            layout_coords=layout.coords,
            order=schedule._order,
            domains=schedule._domains,
            reindex=getattr(schedule, "_reindex", None),
            origin_stmt_ids=(
                origin_layout.stmt_ids if origin_layout is not None else layout.stmt_ids
            ),
            origin_coords=(
                origin_layout.coords if origin_layout is not None else layout.coords
            ),
            ordered_stmt_ids=layout.ordered_stmt_ids,
            tags=getattr(schedule, "_tags", {}),
            windows=getattr(schedule, "_windows", {}),
            gone=getattr(schedule, "_gone", ()),
            sums=getattr(schedule, "_sums", {}),
            reduction_splits=_extract_reduction_splits(schedule),
        )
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
    return lir_kernel
