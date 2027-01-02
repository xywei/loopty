"""What the stages of a pipeline need of a call, checked before the pipeline runs.

A stage states its conditions over its own sizes. The pipeline says what those sizes
are, so each condition becomes one of the pipeline's sizes. Some then hold at every
call. Isl proves these once, and the others are checked at each call.
"""

from __future__ import annotations

import ast
import itertools
import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from typing import Any
from weakref import WeakKeyDictionary

from loopty.backends.call_assumptions import Assumption, CallAssumptions
from loopty.pipeline.expr import eval_dim_expr

__all__ = [
    "check_pipeline_call",
    "passed_twice",
    "pipeline_assumptions",
    "reads_every_value",
]


@dataclass(frozen=True)
class _StageChecks:
    """What one stage needs, and what the pipeline gives for its sizes."""

    label: str
    schedule: Any
    types: Mapping[str, Any]
    #: A stage's size or integer parameter, in the pipeline's sizes.
    sizes: Mapping[str, str]
    #: Those of ``sizes`` that are lengths. The start of a view may use them.
    lengths: frozenset[str]
    #: What the pipeline passes for each argument.
    passed: Mapping[str, Any]
    loops: tuple[Any, ...]
    #: The conditions that do not hold at every call.
    open: tuple[Any, ...]
    proved: tuple[Any, ...]
    #: The stage's arrays whose values are checked, with the caller's array.
    values: tuple[tuple[str, Any, Any], ...]
    #: The stage's arrays that start inside a caller's or a stage's array.
    parts: tuple[tuple[str, Any, Any], ...]
    #: The size of each array of the pipeline that ``parts`` names.
    shapes: Mapping[str, tuple[Any, ...]]
    #: The stage's ``Fin`` and ``Nat`` numbers, which are checked too.
    numbers: tuple[tuple[str, Any], ...]
    #: The stage's arrays with a sort that says something, and nobody checks.
    unchecked: tuple[tuple[str, Any, str], ...]
    #: Whether a check depends on the loops around the stage, and whether the first
    #: and last rounds of these then decide for the others.
    moves: bool = False
    ends_decide: bool = False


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
    lengths_of_it = frozenset(sizes)
    written = _written(pipeline)
    values, parts, numbers, unchecked = [], [], [], []
    for name, typ in types.items():
        binding = flat.resolved_args[name]
        target = _binding_target(binding)[0]
        if not isinstance(typ, ArrType):
            sizes.setdefault(name, str(binding) if target is None else target)
            if _bound_of(typ) is not None or _says_values("", typ).endswith("0"):
                numbers.append((name, typ))
            continue
        if _start_of(binding) is not None:
            if target in pipeline._buffer_shapes and not any(typ.ragged):
                parts.append((name, typ, binding))
            else:
                why = "the pipeline does not know how long it is"
                unchecked.append((name, _shown(binding), why))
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
    made = _StageChecks(
        label=flat.stage.name or flat.term.name,
        schedule=schedule,
        types=types,
        sizes=sizes,
        lengths=lengths_of_it,
        passed=dict(flat.resolved_args),
        loops=flat.loop_stack,
        open=tuple(sometimes),
        proved=tuple(always),
        values=tuple(values),
        parts=tuple(parts),
        shapes={
            _binding_target(binding)[0]: pipeline._buffer_shapes[
                _binding_target(binding)[0]
            ]
            for _, _, binding in parts
        },
        numbers=tuple(numbers),
        unchecked=tuple(unchecked),
    )
    return replace(made, **_how_it_moves(made))


def _written(pipeline: Any) -> set[str]:
    return {name for each in pipeline._flat_stages for name in each.written_buffers}


def _start_of(binding: Any) -> str | None:
    """Where a part of an array starts, as text, or ``None`` for a whole array."""
    from loopty.pipeline.arena.types import IndexView
    from loopty.pipeline.arena.views import _binding_target

    start = (
        binding.index
        if isinstance(binding, IndexView)
        else _binding_target(binding)[1]
    )
    return None if start is None else str(start)


def _shown(binding: Any) -> str:
    """What the pipeline passes for an array of a stage, as an engineer writes it."""
    from loopty.pipeline.arena.types import IndexView

    if not hasattr(binding, "buffer"):
        return str(binding).strip()
    start = _start_of(binding)
    if isinstance(binding, IndexView):
        return f"{binding.buffer}[{start}]"
    return binding.buffer if start is None else f"{binding.buffer} + {start}"


def _how_it_moves(stage: _StageChecks) -> dict[str, bool]:
    """``moves`` and ``ends_decide`` of a stage.

    Something that grows or falls evenly with each loop, such as ``t*n + s``, is
    smallest and largest at a first or last round. So these rounds decide whether it
    stays between two limits that do not change.
    """
    from loopty.ir.description import variables_in
    from loopty.ir.visitor import expr_vars

    loops = {loop.var for loop in stage.loops}
    moving = {
        name: text
        for name, text in stage.sizes.items()
        if loops & set(re.findall(r"\w+", text))
    }
    # a start may use a size of the stage, which then may move too
    starts = [str(_start_of(binding)) for _, _, binding in stage.parts]
    values_move = any(
        (loops | moving.keys()) & set(re.findall(r"\w+", str(_start_of(binding))))
        for _, _, binding in stage.values
    )
    used = (loops | moving.keys()) & set(re.findall(r"\w+", " ".join(starts)))
    limits: set[str] = set()
    for condition in stage.open:
        limits |= condition.names
    for name, typ in stage.types.items():
        if hasattr(typ, "shape_terms"):
            limits |= variables_in(typ.shape_terms)
            typ = typ.dtype
        elif name not in moving:
            continue
        bound = _bound(typ)
        limits |= set() if bound is None or isinstance(bound, int) else expr_vars(bound)
    return {
        "moves": bool(moving) or bool(used) or values_move,
        "ends_decide": not values_move
        and not limits & moving.keys()
        and not moving.keys() & stage.lengths
        and all(
            _degree(text, loop) <= 1 for text in (*moving.values(), *starts)
            for loop in loops
        ),
    }


def _bound(sort: Any) -> Any:
    from loopty.backends.call_assumptions import _bound_of

    return _bound_of(sort)


def _degree(text: str, name: str) -> int:
    """How often ``name`` is multiplied with itself in ``text``. 2 means not known."""

    def degree(node: ast.AST) -> int:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add | ast.Sub):
            return max(degree(node.left), degree(node.right))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            return degree(node.left) + degree(node.right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return degree(node.operand)
        if isinstance(node, ast.Name):
            return int(node.id == name)
        inside = {each.id for each in ast.walk(node) if isinstance(each, ast.Name)}
        return 2 if name in inside else 0

    try:
        return degree(ast.parse(text.strip(), mode="eval").body)
    except SyntaxError:
        return 2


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


def reads_every_value(pipeline: Any) -> bool:
    """Whether a call checks the values of every array that the stages rely on."""
    return not any(stage.unchecked for stage in _stage_checks(pipeline))


def passed_twice(pipeline: Any) -> Iterator[tuple[str, str, str, str]]:
    """Each stage, its written and its other argument that get one array, and that.

    The facts of a stage take its arguments to be apart. A check of the call cannot
    see this, and parts of one array may well be apart.
    """
    from loopty.pipeline.arena.views import _binding_target, _stage_rw_params

    for flat in pipeline._flat_stages:
        passed = {
            name: target
            for name, binding in flat.resolved_args.items()
            if (target := _binding_target(binding)[0]) in pipeline._buffer_shapes
        }
        _, written = _stage_rw_params(flat.term)
        label = flat.stage.name or flat.term.name
        seen: set[frozenset[str]] = set()
        for one in sorted(written & passed.keys()):
            for other, target in passed.items():
                pair = frozenset((one, other))
                if other != one and target == passed[one] and pair not in seen:
                    seen.add(pair)
                    yield label, one, other, str(target)


def _rounds(count: Any, sizes: Mapping[str, int]) -> int:
    """How often a loop runs. A last round on its own has the count ``(K > 0)``."""
    once = re.fullmatch(r"\((.+) > 0\)", str(count))
    return int(_rounds(once[1], sizes) > 0) if once else eval_dim_expr(count, sizes)


def _steps(stage: _StageChecks, sizes: Mapping[str, int]) -> Iterator[dict[str, int]]:
    """The pipeline's sizes at each step of the loops around ``stage``."""
    counts = [_rounds(loop.count, sizes) for loop in stage.loops]
    if any(count <= 0 for count in counts):
        return  # the stage does not run
    if not stage.moves:
        yield dict(sizes)
        return
    rounds = [
        sorted({0, count - 1}) if stage.ends_decide else range(count)
        for count in counts
    ]
    for at in itertools.product(*rounds):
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
        if not (stage.open or stage.values or stage.parts or stage.numbers):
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
    # a view may use the lengths of the stage, which then mean what the stage means
    names = {**at, **{own: given[own] for own in stage.lengths if own in given}}
    for name, typ, binding in stage.parts:
        _check_part(pipeline, stage, name, typ, binding, given, at, names)
    for name, typ, binding in stage.values:
        value = _part(binding, supplied, typ, given, names)
        if value is None:
            continue
        shown = binding if isinstance(binding, str) else binding.buffer
        try:
            check_values({shown: typ}, {shown: value}, given)
        except ValueError as exc:
            raise ValueError(
                f"pipeline {pipeline.name}, stage {stage.label}, {name}: {exc}"
            ) from None


def _check_part(
    pipeline: Any,
    stage: _StageChecks,
    name: str,
    typ: Any,
    binding: Any,
    given: Mapping[str, int],
    at: Mapping[str, int],
    names: Mapping[str, int],
) -> None:
    """Refuse a call where a stage uses entries past either end of an array."""
    from loopty.ir.expr import eval_expr
    from loopty.pipeline.arena.types import IndexView, SubView
    from loopty.pipeline.arena.views import _binding_target

    buffer = str(_binding_target(binding)[0])
    where = f"pipeline {pipeline.name}, stage {stage.label}: {name} is "
    where += _shown(binding)
    try:
        shape = [eval_dim_expr(axis, at) for axis in stage.shapes[buffer]]
        need = math.prod(int(eval_expr(axis, dict(given))) for axis in typ.axes)
        # as in the C code, only a view may use the lengths of the stage
        view = isinstance(binding, IndexView | SubView)
        start = eval_dim_expr(_start_of(binding), names if view else at)
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError(
            f"{where}, and the call does not say where that is, so it cannot be "
            f"checked: {exc}"
        ) from None
    if isinstance(binding, IndexView):
        start *= math.prod(shape[1:])
    if need and not 0 <= start <= math.prod(shape) - need:
        rounds = "".join(f", at {loop.var} = {at[loop.var]}" for loop in stage.loops
                         if loop.var in at)
        raise ValueError(
            f"{where}, which is entries {start} to {start + need - 1}{rounds}, and "
            f"{buffer} has entries 0 to {math.prod(shape) - 1}"
        )


def _part(
    binding: Any,
    supplied: Mapping[str, Any],
    typ: Any,
    given: Mapping[str, int],
    names: Mapping[str, int],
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
        return value[eval_dim_expr(binding.index, names)]
    extents = [int(eval_expr(axis, dict(given))) for axis in typ.axes]
    if isinstance(binding, ReshapeView):
        return value.reshape(extents)
    start = eval_dim_expr(binding.offset or 0, names)
    return value.reshape(-1)[start : start + math.prod(extents)].reshape(extents)


def _numbers_of(
    pipeline: Any, stage: _StageChecks
) -> Iterator[tuple[str, Any, str | None]]:
    """The ranges stated for a stage, with the name of the caller's array, if any.

    A number written into the pipeline has no row if it is in its range.
    """
    from loopty.backends.call_assumptions import _number_bounds
    from loopty.pipeline.arena.views import _binding_target

    written = _written(pipeline)
    for name, bounds in _number_bounds(stage.schedule):
        target, _, number = _binding_target(stage.passed[name])
        if target is None:
            inside = bounds.low <= number <= bounds.high
            if inside and not (number and abs(number) < (bounds.smallest or 0)):
                continue
        yield name, bounds, None if target in written else target


def _check_numbers_of(
    pipeline: Any, stage: _StageChecks, arguments: Mapping[str, Any]
) -> None:
    """Refuse numbers of the caller outside the ranges stated for a stage."""
    from loopty.backends.call_assumptions import _check_range

    for name, bounds, buffer in _numbers_of(pipeline, stage):
        if buffer is None:
            continue
        shown = _shown(stage.passed[name])
        _check_range(
            f"pipeline {pipeline.name}, stage {stage.label}",
            name,
            bounds,
            arguments.get(buffer),
            stage.schedule,
            "" if shown == name else f", where {name} is {shown}",
        )


def pipeline_assumptions(pipeline: Any, entry: str) -> CallAssumptions:
    """:func:`~loopty.backends.call_assumptions.assumptions_of` a pipeline."""
    from loopty.backends.call_assumptions import (
        _NOT_IN_JS,
        _bounds_rows,
        _says_numbers,
        _says_values,
        check_size_condition,
    )
    from loopty.pipeline.arena.views import _validate_views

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
            shown = _shown(binding)
            says = _says_values(f"every {name}[...]", typ.dtype)
            says += "" if shown == name else f", where {name} is {shown}"
            row(says, "values", "promised" if unseen else "checked", unseen or "tested")
        for name, _, binding in stage.parts:
            says = f"{name} stays inside its array, where {name} is {_shown(binding)}"
            row(says, "bounds", "promised" if unseen else "checked", unseen or "tested")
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
        for name, bounds, buffer in _numbers_of(pipeline, stage):
            shown = _shown(stage.passed[name])
            says = _says_numbers(name, bounds, types_of=stage.schedule)
            says += "" if shown == name else f", where {name} is {shown}"
            why = f"from {bounds.said_by}"
            why += "" if buffer else ", and check() does not read it"
            row(says, "numbers", "promised", why)
    for label, one, other, array in passed_twice(pipeline):
        says = f"{label}: {one} and {other} are parts of {array} that do not overlap"
        rows.append(Assumption(says, "aliasing", "promised", "nobody compares them"))
    for name in pipeline.outputs:
        says = f"{name} shares no storage with another argument"
        by, why = ("promised", unseen) if unseen else ("checked", "tested")
        rows.append(Assumption(says, "aliasing", by, why))

    def check(arguments: Mapping[str, Any]) -> None:
        sizes = pipeline.call_sizes(arguments)
        _validate_views(pipeline, sizes)
        check_pipeline_call(pipeline, arguments, sizes)
        for stage in _stage_checks(pipeline):
            _check_numbers_of(pipeline, stage, arguments)

    return CallAssumptions(pipeline.name, entry, tuple(rows), check)
