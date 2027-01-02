"""How far a kernel may be from its real-number meaning, said once on the kernel.

``@kernel(within=..., tie_margin=..., bounds=...)`` keeps a :class:`Tolerance`.
Each step that changes how numbers round asks :func:`keep_within` whether the claim
still holds, and each build asks :func:`check_claim`. The bounds come from
:mod:`loopty.verify.rounding_walk`. :func:`claim_facts` puts them in the ledger.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from lanky.ledger import Fact, Status, fact_id

from loopty.ir.tolerance import Tolerance
from loopty.verify.precision.spec import PrecisionBudgetError
from loopty.verify.rounding_walk import (
    Format,
    Moved,
    NoBound,
    Walked,
    format_of,
    walk,
)

__all__ = [
    "Standing",
    "Tolerance",
    "ToleranceError",
    "bounds_of",
    "check_claim",
    "check_kept_claim",
    "check_tol",
    "claim_facts",
    "fitting_precision",
    "has_claim",
    "keep_within",
    "refuse_unfollowed",
    "standing_of",
    "tolerance_report",
]


class ToleranceError(PrecisionBudgetError):
    """A step or a build that is not shown to stay inside the kernel's tolerance."""


# {{{ finding the claim

#: Steps after which the terms say all there is about how numbers round: steps on the
#: loops and the storage, and steps that leave a new term.
_FOLLOWED = frozenset({
    "affine", "alias_scratchpads", "assume", "atomic", "auto_tile", "cache_local",
    "cache_private", "contract", "expand_reduction", "fuse", "interchange",
    "materialize", "on_groups", "on_items", "pack", "parallel", "parallel_for",
    "parallel_reduce", "parallelize", "precompute", "prioritize", "quantize_storage",
    "realize", "rename", "reorder", "retarget", "rewrite", "ring_buffer",
    "set_memory", "simd", "skew", "specialize", "split", "split_reduce", "substitute",
    "swizzle_local", "tag", "tile", "tile_image", "tile_sums", "tile_waterfall",
    "unroll", "vectorize", "with_ftz", "with_host_isa", "_last_tile_apart",
    # steps on the loops of the code that a schedule becomes
    "chunk_ragged", "double_buffer", "fission", "hoist_invariant", "on_region",
    "optimize_lir", "parallelize_disjoint", "schedule_dynamic", "split_roles",
    "stage_gather",
})

#: Where an object keeps what it was made from.
_MADE_FROM = (
    "_origin_schedule", "_source", "_first_source", "_origin", "schedule", "_kernel",
    "kernel",
)


def _claimed(obj: Any) -> tuple[Any, bool]:
    """The kernel whose claim ``obj`` answers to, and whether ``obj`` runs its term.

    A kernel made from another one has a term of its own. The claim is then found,
    and nobody followed it there.
    """
    waiting, seen = [(obj, True)], set()
    while waiting:
        each, own = waiting.pop(0)
        if each is None or id(each) in seen:
            continue
        seen.add(id(each))
        # not getattr: a kernel answers an unknown name with one of its loops
        known = getattr(each, "__dict__", {})
        if known.get("_tolerance") is not None:
            return each, own
        kept = own and ("_steps" in known or "_origin_schedule" in known)
        waiting += [
            (known.get(name), kept and name in ("_origin_schedule", "_source"))
            for name in _MADE_FROM
        ]
    return None, False


def has_claim(obj: Any) -> bool:
    """Whether a kernel under ``obj`` states a tolerance."""
    return _claimed(obj)[0] is not None


def bounds_of(obj: Any) -> dict[str, tuple[float, float]] | None:
    """The ranges the kernel of ``obj`` states, for steps that take ``bounds=``."""
    kernel, _own = _claimed(obj)
    return dict(kernel._tolerance.bounds) or None if kernel is not None else None


# }}}


# {{{ what is known of it


@dataclass(frozen=True)
class Standing:
    """What is known of a claim for one kernel or schedule."""

    tolerance: Tolerance
    name: str
    where: str
    #: Why no bound is known, or ``""``.
    unknown: str = ""
    found: Walked | None = None

    @property
    def worst(self) -> tuple[str, Moved] | None:
        """The real output that rounding moves most."""
        outputs = self.found.outputs if self.found is not None else {}
        return max(outputs.items(), key=lambda item: item[1].off, default=None)

    def over(self) -> Iterator[tuple[str, str, str]]:
        """Each part of the claim that is not shown: its kind, why, and what to do."""
        claim = self.tolerance
        if self.found is None:
            for kind in ("within", "tie-margin"):
                if getattr(claim, kind.replace("-", "_")) is not None:
                    yield kind, self.unknown, ""
            return
        worst = self.worst
        if claim.within is not None:
            if worst is None:
                yield (
                    "within",
                    f"{self.name} writes no real number, so within= says nothing of it",
                    "State tie_margin= alone",
                )
            elif worst[1].off > Fraction(claim.within):
                yield (
                    "within",
                    f"{worst[0]} may be {_show(worst[1].off)} from its real value, "
                    f"and the claim is within={claim.within:g}",
                    "Keep more digits, or claim a larger within=",
                )
        for choice in self.found.choices:
            if claim.tie_margin is None:
                yield (
                    "tie-margin",
                    f"rounding can turn {choice.text} where the two sides are "
                    f"{_show(choice.off)} apart or less, and the kernel does not say "
                    "what is right there",
                    f"Say that either answer is, with tie_margin={_show(choice.off)} "
                    "or more",
                )
            elif choice.off > Fraction(claim.tie_margin):
                yield (
                    "tie-margin",
                    f"rounding can turn {choice.text} where the two sides are "
                    f"{_show(choice.off)} apart, and the claim is "
                    f"tie_margin={claim.tie_margin:g}",
                    "Keep more digits, or claim a larger tie_margin=",
                )


def standing_of(obj: Any, target: str | None = None) -> Standing | None:
    """What is known of the claim of ``obj``, or ``None`` where it states none.

    ``target`` is what a kernel without a schedule is built for.
    """
    kernel, own = _claimed(obj)
    if kernel is None:
        return None
    claim = kernel._tolerance
    first = kernel._origin if kernel._origin is not None else kernel
    name, where = first.qualname, kernel.where
    try:
        if kernel.non_polyhedral:
            raise NoBound(f"{name} is not polyhedral, and its rounding is not followed")
        if not own:
            raise NoBound(
                "it runs a kernel that was made from "
                f"{name}, and the claim was not followed into that one"
            )
        found = _walked(obj, kernel, claim, target)
    except NoBound as why:
        return Standing(claim, name, where, unknown=str(why))
    return Standing(claim, name, where, found=found)


def _walked(
    obj: Any, kernel: Any, claim: Tolerance, target: str | None
) -> Walked:
    known = getattr(obj, "__dict__", {})
    for each in (obj, known.get("_origin_schedule")):
        for step in getattr(each, "__dict__", {}).get("_steps", ()):
            if step[0] not in _FOLLOWED:
                raise NoBound(f"the step {step[0]}() is not followed")
    schedule = known.get("_origin_schedule") or obj
    term = kernel.term if schedule is kernel else schedule._term
    origin = kernel._origin if kernel._origin is not None else kernel
    written = (kernel if origin.is_generic else origin).term
    formats: dict[str, Format | None] = {}
    for name, typ in written.params:
        formats[name] = _format_or_none(typ)
    state = getattr(schedule, "__dict__", {})
    bounds = {
        name: (Fraction(low), Fraction(high))
        for name, (low, high) in claim.bounds.items()
    }
    runtime = state.get("_precision_runtime")
    stored_as = {
        name: format_of(spec) for name, spec in (runtime[1] if runtime else {}).items()
    }
    target = str(target or state.get("_target", "c"))
    held = (state, known)
    hints = {hint.name: hint for each in held for hint in each.get("_quirks", ())}
    flushes = any(each.get("_ftz_enabled") for each in held)
    for name, hint in hints.items():
        if name == "c_ftz_daz":
            flushes = True
        elif not hint.is_exact:
            raise NoBound(f"the compiler hint {name} changes how operations round")
    return walk(
        term, bounds, written_as=formats, stored_as=stored_as,
        stored=_stored(state.get("_storage_metas", ()), bounds, formats),
        sizes=[_isl_text(each) for each in state.get("_assumptions", ())],
        target=target,
        # OpenCL lets a device read such numbers as zero
        flushes=flushes or target.startswith("opencl"),
    )


def _format_or_none(typ: Any) -> Format | None:
    from loopty.ir.contract import native_storage
    from loopty.ir.term import ArrType

    dtype = native_storage(typ.dtype if isinstance(typ, ArrType) else typ)
    return format_of(dtype) if dtype is not None and dtype.kind == "f" else None


def _isl_text(condition: Any) -> str:
    from loopty.ir.size_conditions import SizeCondition

    return SizeCondition(condition).constraint()


def _stored(
    metas: Any,
    bounds: Mapping[str, tuple[Fraction, Fraction]],
    formats: Mapping[str, Format | None],
) -> dict[str, tuple[Moved, str | None]]:
    """The numbers ``quantize_storage`` keeps, as the kernel reads them back."""
    found: dict[str, tuple[Moved, str | None]] = {}
    for meta in metas:
        if meta.array not in bounds:
            raise NoBound(
                f"nothing says how large {meta.array} can be. Say it once, in "
                f"@kernel(bounds={{{meta.array!r}: (low, high)}})"
            )
        low, high = bounds[meta.array]
        at, held = format_of(meta.compute), format_of(meta.dtype)
        kept, *factor = meta.names
        most = max(abs(low), abs(high))
        off, source = Fraction(0), formats.get(meta.array)
        if source is not None and held.u > source.u:
            off = held.u * most + held.smallest
        most += off
        off += meta.farthest(most)
        found[kept] = (
            Moved(low, high, off, most, at, low >= 0), factor[0] if factor else None
        )
    return found


# }}}


# {{{ refusing


def _show(value: Fraction) -> str:
    """A bound with two digits, rounded up."""
    if not value:
        return "0"
    text = f"{float(value):.1e}"
    if Fraction(text) < value:
        digits, power = text.split("e")
        text = f"{Fraction(digits) + Fraction(1, 10):.1f}e{power}"
    return text


def keep_within(after: Any, before: Any, step: str) -> Any:
    """``after``, or a refusal that names ``step`` where it breaks the claim."""
    if not has_claim(after):
        return after
    now = standing_of(after)
    assert now is not None
    for kind, why, fix in now.over():
        if now.found is None:
            raise ToleranceError(
                f"{step} is refused: {now.name} states a tolerance ({now.where}), and "
                f"its rounding has no known bound: {why}"
            )
        earlier = standing_of(before)
        assert earlier is not None
        already = {each[0]: each[1] for each in earlier.over()}
        if kind in already:
            said = f"Without this step the claim is not shown either: {already[kind]}"
        elif kind == "within" and now.worst and earlier.worst:
            said = f"Before this step it was at most {_show(earlier.worst[1].off)}"
        else:
            held = earlier.found.choices if earlier.found is not None else ()
            reach = max((each.off for each in held), default=Fraction(0))
            said = f"Before this step it was {_show(reach)}"
        raise ToleranceError(
            f"{step} spends more than {now.name} allows ({now.where}): {why}. "
            f"{said}.{f' {fix}.' if fix else ''}"
        )
    return after


def refuse_unfollowed(obj: Any, step: str) -> None:
    """Refuse ``step`` on a kernel with a claim: nobody bounds what it computes."""
    kernel, _own = _claimed(obj)
    if kernel is not None:
        raise ToleranceError(
            f"{step} is refused: {kernel.qualname} states a tolerance "
            f"({kernel.where}), and no bound is known for what this step computes. "
            "Use precision() or quantize_storage(), or leave within= and tie_margin= "
            "out of the kernel"
        )


def check_claim(obj: Any, target: str | None = None) -> None:
    """Refuse to build ``obj`` where its claim is not shown and nobody waived it."""
    standing = standing_of(obj, target)
    if standing is None:
        return
    from loopty.verify.decided import held_waivers

    waived = {
        **held_waivers(),
        **(getattr(obj, "__dict__", {}).get("_waivers") or {}),
    }
    for kind, why, fix in standing.over():
        name = _id(standing, kind)
        if name not in waived:
            raise ToleranceError(
                f"{standing.name} is not shown to keep its tolerance "
                f"({standing.where}): {why}.{f' {fix}.' if fix else ''} To build it "
                f"anyway, accept the claim by name: waive({name!r}, reason=...)"
            )


def check_kept_claim(facts: Any, waived: Mapping[str, str]) -> None:
    """Refuse code built earlier under a waiver of a claim that is no longer there."""
    from loopty.verify.decided import held_waivers

    for fact in facts:
        if fact.kind in ("within", "tie-margin") and fact.id not in {
            **held_waivers(), **waived
        }:
            raise ToleranceError(
                f"{fact.owner} is not shown to keep its tolerance ({fact.where}): "
                f"{fact.provenance.get('reason', '')}. To build it anyway, accept the "
                f"claim by name: waive({fact.id!r}, reason=...)"
            )


def check_tol(obj: Any, tol: float | None, step: str) -> None:
    """Refuse a ``tol=`` that allows more than the kernel's ``within``."""
    if tol is None:
        return
    standing = standing_of(obj)
    if standing is None or standing.worst is None or standing.tolerance.within is None:
        return
    name, value = standing.worst
    within = Fraction(standing.tolerance.within)
    if value.size and Fraction(tol) * value.size > within:
        raise ToleranceError(
            f"{step} allows more than {standing.name} claims ({standing.where}): "
            f"tol is relative to the size of the terms, up to {_show(value.size)} in "
            f"{name}, and the claim is within={standing.tolerance.within:g}. Leave "
            f"tol out, or pass tol={float(within / value.size) * 0.99:.1e} or less"
        )


def fitting_precision(schedule: Any, take: Any) -> Any:
    """``schedule`` in the narrowest precision that keeps the claim.

    ``take(spec, accum)`` takes the step for one choice.
    """
    refused = None
    for spec, accum in (
        ("fp16_fp32acc", "fp32"), ("fp32", "fp32"), ("fp32", "fp64"), ("fp64", "fp64"),
    ):
        try:
            return take(spec, accum)
        except PrecisionBudgetError as why:
            refused = why
    assert refused is not None
    raise refused


# }}}


# {{{ the ledger


def _id(standing: Standing, kind: str) -> str:
    return fact_id(kind, standing.name)


def claim_facts(obj: Any) -> tuple[Fact, ...]:
    """The rows of the claim: what is claimed, and what rounding does at most."""
    standing = standing_of(obj)
    if standing is None:
        return ()
    claim, open_parts = standing.tolerance, {}
    for kind, why, _fix in standing.over():
        open_parts.setdefault(kind, why)
    ranges = ", ".join(
        f"{name} in [{low:g}, {high:g}]" for name, (low, high) in claim.bounds.items()
    )
    given = f" for {ranges}" if ranges else ""
    rows = []
    if claim.within is not None:
        worst = standing.worst
        shown = (
            f": rounding moves {worst[0]} by at most {_show(worst[1].off)}"
            if worst else ""
        )
        rows.append((
            "within",
            f"each real number {standing.name} writes is within {claim.within:g} of "
            f"its real value, or of one that a tie allows{given}{shown}",
            worst[1].off if worst else None,
        ))
    if claim.tie_margin is not None or "tie-margin" in open_parts:
        choices = standing.found.choices if standing.found else ()
        reach = max((each.off for each in choices), default=Fraction(0))
        margin = claim.tie_margin
        stated = (
            f"in {standing.name} two numbers at most {margin:g} apart are a tie, and "
            "either answer is right. Further apart the answer is fixed"
            if margin is not None
            else f"{standing.name} does not say what is right at a tie"
        )
        if standing.found is not None:
            stated += (
                f"{given}: rounding turns no comparison, argmin or argmax whose sides "
                f"are more than {_show(reach)} apart"
            )
        rows.append(("tie-margin", stated, reach))
    return tuple(
        Fact(
            id=_id(standing, kind), kind=kind, statement=statement,
            status=Status.ASSUMED if kind in open_parts else Status.DECIDED,
            decided_by="" if kind in open_parts else "rounding-intervals",
            where=standing.where, owner=standing.name,
            provenance={
                **({} if bound is None else {"bound": float(bound)}),
                "premises": (
                    "the inputs are finite and in their ranges, which no call checks; "
                    "each operation rounds to nearest; no fast math; one condition "
                    "has one answer in one iteration"
                ),
                **(
                    {"reason": open_parts[kind], "undecided_cause": "too hard"}
                    if kind in open_parts else {}
                ),
            },
        )
        for kind, statement, bound in rows
    )


def tolerance_report(schedule: Any) -> str:
    """The claim, and what rounding does at most, as written and as scheduled."""
    now = standing_of(schedule)
    kernel, _own = _claimed(schedule)
    if now is None:
        return (
            "No tolerance is stated. Say how far a result may be from its real value "
            "with @kernel(within=...), and what is a tie with @kernel(tie_margin=...)"
        )
    origin = kernel._origin if kernel._origin is not None else kernel
    first = standing_of(kernel if origin.is_generic else origin)
    assert first is not None
    claim = now.tolerance
    lines = [f"{now.name} ({now.where})"]
    row = "{:<44}{:>12}{:>12}{:>12}".format
    lines.append(row("", "allowed", "as written", "now"))

    def limit(value: float | None) -> str:
        return "not stated" if value is None else f"{value:g}"

    def each(standing: Standing) -> tuple[dict[str, Fraction], dict[str, Fraction]]:
        found = standing.found
        if found is None:
            return {}, {}
        return (
            {name: value.off for name, value in found.outputs.items()},
            {choice.text: choice.off for choice in found.choices},
        )

    for k, (title, allowed) in enumerate((
        ("{}: distance to the real value", claim.within),
        ("{}: can turn within", claim.tie_margin),
    )):
        before, after = each(first)[k], each(now)[k]
        for name in {**before, **after}:
            shown = title.format(name)
            lines.append(row(
                shown if len(shown) <= 43 else f"{shown[:40]}...", limit(allowed),
                *(
                    _show(found[name]) if name in found else "-"
                    for found in (before, after)
                ),
            ))
    for kind, why, fix in now.over():
        lines.append(f"{kind} is not shown: {why}.{f' {fix}.' if fix else ''}")
    return "\n".join(lines)


# }}}
