"""What the stages of a pipeline need of a call, checked before the pipeline runs.

A stage states its conditions over its own sizes. The pipeline says what those sizes
are, so each condition becomes one of the pipeline's sizes. Some then hold at every
call. Isl proves these once, and the others are checked at each call.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

from loopty.backends.call_assumptions import Assumption, CallAssumptions
from loopty.pipeline.expr import eval_dim_expr

__all__ = ["check_pipeline_call", "pipeline_assumptions"]


@dataclass(frozen=True)
class _StageChecks:
    """What one stage needs, and what the pipeline gives for its sizes."""

    label: str
    schedule: Any
    types: Mapping[str, Any]
    #: A stage's size or integer parameter, in the pipeline's sizes.
    sizes: Mapping[str, str]
    loops: tuple[Any, ...]
    #: The conditions that do not hold at every call.
    open: tuple[Any, ...]
    proved: tuple[Any, ...]
    #: The stage's arrays whose values are checked, with the caller's array.
    values: tuple[tuple[str, Any, Any], ...]
    #: The stage's ``Fin`` and ``Nat`` numbers, which are checked too.
    numbers: tuple[tuple[str, Any], ...]
    #: The stage's arrays with a sort that says something, and nobody checks.
    unchecked: tuple[tuple[str, Any, str], ...]


_KEPT: WeakKeyDictionary[Any, tuple[_StageChecks, ...]] = WeakKeyDictionary()


def _stage_checks(pipeline: Any) -> tuple[_StageChecks, ...]:
    """The checks of every stage, made once for a pipeline."""
    kept = _KEPT.get(pipeline)
    if kept is None:
        kept = tuple(_checks_of(pipeline, flat) for flat in pipeline._flat_stages)
        _KEPT[pipeline] = kept
    return kept


def _checks_of(pipeline: Any, flat: Any) -> _StageChecks:
    from loopty.backends.call_assumptions import (
        _assumed_by,
        _bound_of,
        _says_values,
    )
    from loopty.ir.size_conditions import assumed
    from loopty.ir.term import ArrType
    from loopty.pipeline.arena.views import _binding_target

    schedule = flat.stage.schedule
    types = dict(flat.term.params)
    sizes = {
        name: str(length)
        for name, length in pipeline._stage_size_maps.get(flat.index, {}).items()
    }
    written = {name for each in pipeline._flat_stages for name in each.written_buffers}
    values, numbers, unchecked = [], [], []
    for name, typ in types.items():
        binding = flat.resolved_args[name]
        target = _binding_target(binding)[0]
        if not isinstance(typ, ArrType):
            sizes.setdefault(name, str(binding) if target is None else target)
            if _bound_of(typ) is not None or _says_values("", typ).endswith("0"):
                numbers.append((name, typ))
            continue
        if target not in flat.read_buffers:
            continue
        if any(typ.ragged):
            unchecked.append((name, target, "a pipeline does not check ragged rows"))
        elif not _says_values("", typ.dtype):
            continue
        elif target in written:
            unchecked.append((name, target, "a stage writes it"))
        elif isinstance(binding, str) and target != binding.strip():
            unchecked.append((name, target, f"the stage reads {binding!r}"))
        else:
            values.append((name, typ, binding))
    always, sometimes = [], []
    lengths = _lengths(pipeline)
    for condition in assumed(flat.term, _assumed_by(schedule)):
        held = _always_holds(condition.text, sizes, flat.loop_stack, lengths)
        (always if held else sometimes).append(condition)
    return _StageChecks(
        label=flat.stage.name or flat.term.name,
        schedule=schedule,
        types=types,
        sizes=sizes,
        loops=flat.loop_stack,
        open=tuple(sometimes),
        proved=tuple(always),
        values=tuple(values),
        numbers=tuple(numbers),
        unchecked=tuple(unchecked),
    )


def _lengths(pipeline: Any) -> set[str]:
    """The sizes that are the length of an array of every call: never negative."""
    return {
        str(axis)
        for name in pipeline.inputs
        if not pipeline._buffer_is_scalar.get(name, False)
        for axis in pipeline._buffer_shapes.get(name, ())
        if str(axis).isidentifier()
    }


def _always_holds(
    text: str, sizes: Mapping[str, str], loops: tuple[Any, ...], lengths: set[str]
) -> bool:
    """Whether isl proves ``text`` for every call, given what ``sizes`` are."""
    import islpy as isl

    from loopty.verify.check_reading import Unreadable, sizes_passing

    try:
        holds = sizes_passing(text, values=sizes)
        calls = isl.Set.universe(holds.get_space())
        facts = [f"{name} >= 0" for name in sorted(lengths)]
        facts += [f"0 <= {loop.var} < {loop.count}" for loop in loops]
        for fact in facts:
            known = sizes_passing(fact)
            calls = calls.align_params(known.get_space())
            calls = calls.intersect(known.align_params(calls.get_space()))
    except (Unreadable, isl.Error):
        return False
    return bool(calls.is_subset(holds.align_params(calls.get_space())))


def _rounds(count: Any, sizes: Mapping[str, int]) -> int:
    """How often a loop runs. A last round on its own has the count ``(K > 0)``."""
    once = re.fullmatch(r"\((.+) > 0\)", str(count))
    return int(_rounds(once[1], sizes) > 0) if once else eval_dim_expr(count, sizes)


def _steps(stage: _StageChecks, sizes: Mapping[str, int]) -> Iterator[dict[str, int]]:
    """The pipeline's sizes at each step of the loops around ``stage``."""
    counts = [_rounds(loop.count, sizes) for loop in stage.loops]
    used = " ".join([*stage.sizes.values(), *(str(b) for _, _, b in stage.values)])
    if any(count <= 0 for count in counts):
        return  # the stage does not run
    if not any(loop.var in used for loop in stage.loops):
        yield dict(sizes)
        return
    for at in itertools.product(*map(range, counts)):
        names = (loop.var for loop in stage.loops)
        yield {**sizes, **dict(zip(names, at, strict=True))}


def check_pipeline_call(
    pipeline: Any, arguments: Mapping[str, Any], sizes: Mapping[str, int]
) -> None:
    """Refuse a call that breaks a condition of a stage, or shares written arrays."""
    from loopty.backends.call_assumptions import _host
    from loopty.ir.contract import disjoint_arguments, stored_array

    supplied = {name: _host(value) for name, value in arguments.items()}
    disjoint_arguments(supplied, pipeline.outputs)
    for name, stored in pipeline._buffer_dtypes.items():
        # an integer that its storage does not hold is refused as such
        if stored.kind in "iu" and supplied.get(name) is not None:
            if name not in pipeline.outputs:
                supplied[name] = stored_array(name, supplied[name], stored)
    for stage in _stage_checks(pipeline):
        if not (stage.open or stage.values or stage.numbers):
            continue
        for at in _steps(stage, sizes):
            _check_stage(pipeline, stage, supplied, at)


def _check_stage(
    pipeline: Any,
    stage: _StageChecks,
    supplied: Mapping[str, Any],
    at: Mapping[str, int],
) -> None:
    from loopty.backends.call_assumptions import check_values
    from loopty.ir.contract import scalar_parameters
    from loopty.ir.size_conditions import check_size_conditions

    given = {}
    for name, length in stage.sizes.items():
        try:
            given[name] = eval_dim_expr(length, at)
        except ValueError:
            continue  # a number that is no size; a condition on it is refused below
    try:
        check_size_conditions(stage.label, stage.open, given)
    except ValueError as exc:
        raise ValueError(f"pipeline {pipeline.name}, stage {exc}") from None
    for name, sort in stage.numbers:
        if name not in given:
            raise ValueError(
                f"pipeline {pipeline.name}, stage {stage.label}: the call does not "
                f"say what {name} is, so it cannot be checked"
            )
        scalar_parameters({name: sort}, {name: given[name]}, given)
    for name, typ, binding in stage.values:
        value = _part(binding, supplied, typ, given, at)
        if value is None:
            continue
        shown = binding if isinstance(binding, str) else binding.buffer
        try:
            check_values({shown: typ}, {shown: value}, given)
        except ValueError as exc:
            raise ValueError(
                f"pipeline {pipeline.name}, stage {stage.label}, {name}: {exc}"
            ) from None


def _part(
    binding: Any,
    supplied: Mapping[str, Any],
    typ: Any,
    given: Mapping[str, int],
    at: Mapping[str, int],
) -> Any:
    """What a stage reads of the caller's array, or ``None`` if it was not given."""
    import math

    import numpy as np

    from loopty.ir.expr import eval_expr
    from loopty.pipeline.arena.types import IndexView, ReshapeView

    buffer = binding.strip() if isinstance(binding, str) else binding.buffer
    if supplied.get(buffer) is None:
        return None  # an output that the pipeline allocates
    value = np.asarray(supplied[buffer])
    if isinstance(binding, str):
        return value
    if isinstance(binding, IndexView):
        return value[eval_dim_expr(binding.index, at)]
    extents = [int(eval_expr(axis, dict(given))) for axis in typ.axes]
    if isinstance(binding, ReshapeView):
        return value.reshape(extents)
    start = eval_dim_expr(binding.offset or 0, at)
    return value.reshape(-1)[start : start + math.prod(extents)].reshape(extents)


def pipeline_assumptions(pipeline: Any, entry: str) -> CallAssumptions:
    """:func:`~loopty.backends.call_assumptions.assumptions_of` a pipeline."""
    from loopty.backends.call_assumptions import (
        _NOT_IN_JS,
        _bounds_rows,
        _number_rows,
        _says_values,
        check_size_condition,
    )

    unseen = {
        "c": "the source has no check for a C caller",
        "cuda": "the driver does not read arrays that are on the device",
        "js": _NOT_IN_JS,
    }.get(entry)
    rows = []
    for stage in _stage_checks(pipeline):

        def row(
            says: str, kind: str, by: Any, why: str, label: str = stage.label
        ) -> None:
            rows.append(Assumption(f"{label}: {says}", kind, by, why))

        for condition in stage.proved:
            why = "isl, for sizes that are not negative"
            row(condition.text, "size", "proved", why)
        for condition in stage.open:
            means = ", ".join(
                f"{name} is {stage.sizes[name]}"
                for name in sorted(condition.names)
                if stage.sizes.get(name, name) != name
            )
            says = condition.text + (f", where {means}" if means else "")
            if entry in ("c", "js"):
                row(says, "size", "promised", str(unseen))
            else:
                why = check_size_condition(condition, entry=entry)
                row(says, "size", "checked", why)
        for name, typ, binding in stage.values:
            shown = binding if isinstance(binding, str) else binding.buffer
            says = _says_values(f"every {name}[...]", typ.dtype)
            says += "" if shown == name else f", where {name} is {shown}"
            row(says, "values", "promised" if unseen else "checked", unseen or "tested")
        for name, sort in stage.numbers:
            says = _says_values(name, sort)
            row(says, "values", "promised" if unseen else "checked", unseen or "tested")
        for name, target, why in stage.unchecked:
            typ = stage.types[name]
            says = _says_values(f"every {name}[...]", typ.dtype)
            says = says or f"the rows of {name}"
            row(f"{says}, where {name} is {target}", "values", "promised", why)
        # a pipeline runs no check of a stage's undecided access
        for each in _bounds_rows(stage.schedule, "js", False):
            why = each.why if each.why.startswith("waived") else "nobody decided it"
            row(each.says, "bounds", "promised", why)
        for each in _number_rows(stage.schedule):
            row(each.says, each.kind, each.by, each.why)
    for name in pipeline.outputs:
        says = f"{name} shares no storage with another argument"
        by, why = ("promised", unseen) if unseen else ("checked", "tested")
        rows.append(Assumption(says, "aliasing", by, why))

    def check(arguments: Mapping[str, Any]) -> None:
        check_pipeline_call(pipeline, arguments, pipeline.call_sizes(arguments))

    return CallAssumptions(pipeline.name, entry, tuple(rows), check)
