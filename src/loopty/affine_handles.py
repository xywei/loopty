"""Translate scoped coordinate maps to the existing affine cast and description."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import islpy as isl
import pymbolic.primitives as p
from pymbolic.mapper.dependency import DependencyMapper
from pymbolic.mapper.substitutor import substitute

from loopty.description import MapText, _fresh_stem, describe
from loopty.handles import (
    Array,
    Call,
    Loop,
    LoopExpression,
    Root,
    SizeExpression,
    Statement,
    _call_statements,
)
from loopty.idx import is_affine, isl_expr


def statements(schedule, selector, text):
    if isinstance(selector, Statement):
        schedule._own(selector, text)
        if selector.id not in schedule._layout.coords or selector.id in schedule._gone:
            raise ValueError(f"{text}: {selector} is no longer scheduled")
        return (selector.id,)
    if isinstance(selector, Array):
        schedule._own(selector, text)
        writers = [
            s
            for s in selector.writes
            if s.id in schedule._layout.coords and s.id not in schedule._gone
        ]
        if len(writers) != 1:
            choices = ", ".join(f"{s.path} ({s.where})" for s in writers)
            raise ValueError(
                f"{selector} has {len(writers)} scheduled writes"
                + (f"; choose one of {choices}" if choices else "")
            )
        return (writers[0].id,)
    if isinstance(selector, Call):
        schedule._own(selector, text)
        within = _call_statements(schedule.term, selector._labels)
        ids = [
            s.id
            for s in schedule.term.stmts
            if s.id in within
            and s.id in schedule._layout.coords
            and s.id not in schedule._gone
        ]
        if not ids:
            raise ValueError(f"{text}: {selector} has no scheduled statements")
        return ids
    raise TypeError(
        f"{text}: each statement map needs a call, written array or one of its writes"
    )


_statements = statements


def _piece(schedule, coordinates, text):
    if not coordinates:
        raise ValueError(f"{text}: the coordinate map is empty")
    outputs = []
    expressions = []
    resolved = {}
    sizes = set()
    taken = set()
    for output, value in coordinates.items():
        if not isinstance(output, Loop):
            raise TypeError(f"{text}: an output coordinate needs a scoped loop handle")
        schedule._own(output, text)
        new = (
            output.made
            and not output.part
            and ((None, output.made, ()) not in schedule._loops)
        )
        name = output.made if new else schedule._loop(output, text)
        if not new:
            taken.add(name)
        if name in outputs:
            raise ValueError(f"{text}: two output handles name loop {name}")
        outputs.append(name)

        if isinstance(value, Loop):
            value = LoopExpression.from_loop(value)
        if isinstance(value, LoopExpression | SizeExpression):
            schedule._own(Root(value._index, ()), text)
            expr = value.expression
            handles = value.loops if isinstance(value, LoopExpression) else {}
            resolved.update(
                (path, schedule._loop(handle, text)) for path, handle in handles.items()
            )
            sizes.update(
                v.name for v in DependencyMapper()(expr) if v.name not in handles
            )
        elif isinstance(value, int) and not isinstance(value, bool):
            expr = value
        else:
            raise TypeError(
                f"{text}: {output} needs an integer or a loop or size expression"
            )
        if not is_affine(expr):
            raise ValueError(f"{text}: {value!r} is not a quasi-affine coordinate")
        expressions.append(expr)

    taken.update(resolved.values())
    if not taken or not taken <= set(schedule.order):
        raise ValueError(
            f"{text}: coordinates must take at least one current statement loop"
        )
    inputs = tuple(name for name in schedule.order if name in taken)
    params = tuple(name for name in schedule.term.sizes if name in sizes)
    if sizes != set(params):
        raise ValueError(f"{text}: unknown size in a coordinate")
    # Neutral names allow a new coordinate to keep an old name and a size to
    # be named a0 or an isl keyword. The independent description names sizes
    # by their original variables and retains the equations the author gave.
    a, b = _fresh_stem("a", sizes), _fresh_stem("b", sizes)
    inames = [f"{a}{n}" for n in range(len(inputs))]
    onames = [f"{b}{n}" for n in range(len(outputs))]
    pnames = [f"param{n}" for n in range(len(params))]
    loops = {
        path: p.Variable(inames[inputs.index(name)]) for path, name in resolved.items()
    }
    parameters = {
        name: p.Variable(alias) for name, alias in zip(params, pnames, strict=True)
    }

    def constraints(names):
        return tuple(
            f"{out} = {isl_expr(substitute(expr, names))}"
            for out, expr in zip(onames, expressions, strict=True)
        )

    head = f"[{', '.join(pnames)}] -> " if params else ""
    piece = isl.Map(
        f"{head}{{ [{', '.join(inames)}] -> [{', '.join(onames)}]"
        f" : {' and '.join(constraints(loops | parameters))} }}"
    )
    for kind, names in (
        (isl.dim_type.param, params),
        (isl.dim_type.in_, inputs),
        (isl.dim_type.out, outputs),
    ):
        for pos, name in enumerate(names):
            piece = piece.set_dim_name(kind, pos, name)
    return describe(piece, MapText(inputs, tuple(outputs), constraints(loops), (a, b)))


def scoped_map(schedule: Any, mapping: Mapping) -> tuple:
    # Copy the two mapping levels. Subsequent edits to the caller's dictionary
    # cannot change the recorded spelling or the recipe replayed on a new target.
    recipe = {k: dict(v) if isinstance(v, Mapping) else v for k, v in mapping.items()}
    text = f"affine({recipe!r})"
    if not recipe or not any(isinstance(value, Mapping) for value in recipe.values()):
        return _piece(schedule, recipe, text), None, text, recipe
    pieces = {}
    joint = None
    for selector, coordinates in recipe.items():
        if not isinstance(coordinates, Mapping):
            raise TypeError(
                f"{text}: give a coordinate map for every statement selector"
            )
        piece = _piece(schedule, coordinates, text)
        for sid in _statements(schedule, selector, text):
            if sid in pieces:
                raise ValueError(
                    f"{text}: {schedule._stmt_shown(sid)} is given two maps"
                )
            pieces[sid] = piece
            named = piece.set_tuple_name(
                isl.dim_type.in_, schedule._lowering.insn_ids[sid]
            )
            joint = named.to_union_map() if joint is None else joint.union(named)
    return joint, pieces, text, recipe
