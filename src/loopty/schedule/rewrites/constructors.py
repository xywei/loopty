"""Public rewrite constructors: rewritten, derived, made_kernel, and friends."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from loopty.ir.term import Term
from loopty.schedule.helpers import IllegalCast
from loopty.schedule.rewrites.check import _Check
from loopty.schedule.rewrites.types import (
    Evidence,
    Rewrite,
    _undisputed,
    evidence_of,
)

if TYPE_CHECKING:
    from loopty.schedule import Schedule

def _stamped(term: Term, evidence: Evidence) -> Term:
    term.__dict__["_rewrite_evidence"] = evidence
    return term


def rewritten(
    old: Term,
    new: Term,
    record: Rewrite | None,
    *,
    schedule: Schedule | None = None,
    recipe: tuple[str, tuple, dict] | None = None,
) -> Term:
    """``new``, made from ``old`` as ``record`` says, or a refusal.

    ``schedule`` and ``recipe``, the step as the schedule keeps it, are only
    for the words of a refusal.
    """
    if not isinstance(record, Rewrite):
        raise IllegalCast(
            f"{new.name} was made from {old.name} without a record of how; a step "
            "says where its statements come from (loopty.schedule.rewrites)"
        )
    _Check(old, new, record, schedule, recipe).run()
    assumed = (
        tuple(getattr(schedule, "_assumptions", ()) or ())
        if schedule is not None
        else ()
    )
    facts = _undisputed(new, record.step, assumed=assumed)
    return _stamped(new, Evidence(old, record, facts=facts))


def derived(
    new: Term, source: Any, by: str, *, assumed: Sequence[Any] = ()
) -> Term:
    """``new``, a kernel that computes something else than ``source``.

    ``source`` is the kernel or term it is derived from, or words for something
    that is no kernel, and ``by`` names what says how the two are related. Only
    the new term itself is checked.
    """
    if source is None or not by:
        raise IllegalCast(
            f"{new.name} has to say what it is derived from, and by what"
        )
    facts = _undisputed(new, by, assumed=assumed)
    old = source if isinstance(source, Term) else getattr(source, "term", None)
    name = getattr(source, "name", None) or getattr(source, "__name__", source)
    return _stamped(
        new,
        Evidence(old if isinstance(old, Term) else None, None, str(name), by, facts),
    )


def _checked(term: Term) -> Term:
    if evidence_of(term) is None:
        raise IllegalCast(
            f"{term.name} was made without a record; make it with rewritten() or "
            "derived() (loopty.schedule.rewrites)"
        )
    return term


def made_kernel(
    term: Term,
    origin: Any,
    suffix: str = "",
    **more: Any,
) -> Any:
    """The kernel of a term that :func:`rewritten` or :func:`derived` returned.

    The term ``origin`` itself has is a kernel already, and needs no record.
    """
    from loopty.schedule.batch_lift import TermKernel

    name = getattr(origin, "qualname", getattr(origin, "__name__", term.name))
    said: dict[str, Any] = {
        "origin": origin,
        "qualname": f"{name}.{suffix}" if suffix else name,
        "where": getattr(origin, "where", term.where),
        "module": getattr(origin, "module", ""),
        **more,
    }
    own = getattr(origin, "_term", None) is term
    if not own and origin is not None:
        import inspect as _inspect

        unbound_consts = getattr(origin, "unbound_const_params", None) or {}
        if not any(
            default is _inspect.Parameter.empty
            for _spec, default in unbound_consts.values()
        ):
            own = getattr(origin, "term", None) is term
    return TermKernel(term if own else _checked(term), **said)


def kernel_of(cls: Any, term: Term, **more: Any) -> Any:
    """A kernel of the class ``cls`` with a term that was checked."""
    return cls(_checked(term), **more)


def scheduled(schedule: Schedule, kernel: Any) -> Schedule:
    """A schedule of ``kernel``, made from the kernel ``schedule`` is for."""
    _checked(kernel.term)
    out = schedule._rebuild(
        kernel,
        target=schedule.__dict__.get("_raw_target", schedule._target),
        sizes=dict(schedule._sizes),
        layouts=dict(schedule._layouts),
        parent_source=schedule._source,
    )
    out._split_complex_meta = schedule._split_complex_meta
    out._storage_metas = schedule._storage_metas
    return out


def _rebuild_with_term(
    schedule: Schedule,
    kernel: Any,
    *,
    term: Term | None,
    target: str,
    sizes: dict[str, int],
    layouts: dict[str, str] | None = None,
    names_from: Any = None,
    parent_source: Any = None,
    force_loopy: bool = False,
    preserve_assumptions: bool = True,
) -> Schedule:
    """Authorized ``rewrites/`` choke-point for ``Schedule(..., _term=...)``."""
    out = type(schedule)(
        kernel,
        target=target,
        sizes=sizes,
        strict_soundness=getattr(schedule, "_strict_soundness", None),
        _layouts=layouts,
        _term=term,
        _names_from=names_from,
        _parent_source=parent_source,
        _force_loopy=force_loopy,
    )
    schedule._transfer_soundness_to(out, preserve_assumptions=preserve_assumptions)
    return out


def rescheduled(
    schedule: Schedule,
    term: Term,
    text: str,
    recipe: tuple[str, tuple, dict],
    *,
    names_from: Any = None,
    target: str | None = None,
) -> Schedule:
    """``schedule`` built again on ``term``, with the step ``text`` taken."""
    from loopty.schedule.helpers import _called_at

    _checked(term)
    state = schedule.__dict__
    out = _rebuild_with_term(
        schedule,
        schedule._source,
        target=state.get("_raw_target", schedule._target) if target is None else target,
        sizes=dict(schedule._sizes),
        layouts=dict(schedule._layouts),
        term=term,
        names_from=state.get("_names_from") if names_from is None else names_from,
    )
    out._first_source = schedule._first_source
    out._source_steps = schedule._source_steps
    out._traced = schedule.traced
    out._made_at = schedule._made_at
    out._examples = schedule._examples
    out._history = (*schedule._history, text)
    out._steps = (*schedule._steps, recipe)
    out._steps_at = (*schedule._steps_at, _called_at())
    out._term_steps = len(out._steps)
    out._reassoc = frozenset(schedule._reassoc)
    out._facts = tuple(schedule._facts)
    out._split_complex_meta = schedule._split_complex_meta
    out._storage_metas = schedule._storage_metas
    for name in ("_rewrites", "_precomputes", "_tabulates", "_implementations"):
        out.__dict__[name] = state.get(name, ())
    for name in ("_blocks", "_walk", "_made_by", "_expanded_aliases"):
        if name in state:
            out.__dict__[name] = state[name]
    for binder, loop in state.get("_expanded_aliases", ()):
        if loop in out._order:
            out._loops.setdefault((binder, None, ()), (loop,))
    return out


def _ensure_loopy_base(schedule: Schedule, skip: int) -> Schedule:
    """Build the eager-``loopy`` base schedule for :meth:`Schedule._ensure_loopy`."""
    return _rebuild_with_term(
        schedule,
        schedule._source if skip else schedule._first_source,
        target=schedule._raw_target,
        sizes=dict(schedule._sizes),
        layouts=dict(schedule._layouts) or None,
        term=(
            schedule._term
            if skip
            else (None if schedule._term is schedule._traced else schedule._term)
        ),
        names_from=getattr(schedule, "_names_from", None),
        parent_source=getattr(schedule, "_parent_source", None),
        force_loopy=True,
        preserve_assumptions=False,
    )


# }}}
