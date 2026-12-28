"""Shared helpers, index-sort classification, and fact-id builders for typing rules."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

import islpy as isl
from lanky.ledger import fact_id
from lanky.prelude import FinType, Nat
from lanky.terms import render, structurally_equal

from loopty.ir import flow
from loopty.ir.expr import CALL_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.source import Named
from loopty.ir.term import ArrType, Term
from loopty.verify.decided import why_not


def _align_both(first: Any, second: Any) -> tuple[Any, Any]:
    """Give two isl objects the union of their parameters, so they can be compared."""
    second = second.align_params(first.get_space())
    first = first.align_params(second.get_space())
    return first, second


def instance_labels(term: Term) -> tuple[str, ...]:
    """Names of the coordinates of the padded instance space, for a witness."""
    depth = flow.instance_space_depth(term)
    return ("s", *[f"d{k}" for k in range(depth)])


def render_instance(term: Term, coordinates: Sequence[int]) -> str:
    """Render one padded instance tuple as a message names an instance."""
    from loopty.ir.source import instances_text

    if not coordinates:
        return "[]"
    index = int(coordinates[0])
    if not 0 <= index < len(term.stmts):
        return "(" + ", ".join(str(c) for c in coordinates) + ")"
    stmt = term.stmts[index]
    at = {
        iname: int(coordinates[k + 1])
        for k, iname in enumerate(stmt.inames)
        if k + 1 < len(coordinates)
    }
    (said,) = instances_text(_names(term), (stmt.id, at))
    return said


_INTRINSIC_INDEX_BOUNDS: dict[str, int] = {
    "clz32": 33,
    "popcount32": 33,
    "clz64": 65,
    "popcount64": 65,
    "subgroup_lane_id": 32,
}


def _index_type(expr: Any, types: dict[str, Any]) -> Any:
    """The index type of a value used as a subscript, when its type says one."""
    if isinstance(expr, SUBSCRIPT_TYPES) and isinstance(expr.aggregate, VAR_TYPES):
        declared = types.get(expr.aggregate.name)
        if isinstance(declared, ArrType):
            return declared.dtype
        return None
    if isinstance(expr, VAR_TYPES):
        declared = types.get(expr.name)
        return declared if isinstance(declared, FinType) else None
    if isinstance(expr, CALL_TYPES) and isinstance(expr.function, VAR_TYPES):
        bound = _INTRINSIC_INDEX_BOUNDS.get(expr.function.name)
        if bound is not None:
            return FinType(bound)
        if expr.function.name in ("clz", "popcount") and len(expr.parameters) == 1:
            arg = expr.parameters[0]
            if isinstance(arg, SUBSCRIPT_TYPES) and isinstance(
                arg.aggregate, VAR_TYPES
            ):
                declared = types.get(arg.aggregate.name)
                if isinstance(declared, ArrType):
                    from loopty.ir.contract import compiled_storage

                    dt = compiled_storage(declared.dtype)
                    if dt is not None and dt.kind in "iu":
                        return FinType(8 * dt.itemsize + 1)
    return None


def _typed_by(indices: Sequence[Any], types: dict[str, Any]) -> list[str]:
    """The arrays whose element sorts the by-type rule reads for ``indices``."""
    out: list[str] = []
    for index in indices:
        if isinstance(index, SUBSCRIPT_TYPES) and isinstance(
            index.aggregate, VAR_TYPES
        ):
            name = index.aggregate.name
            if isinstance(types.get(name), ArrType) and name not in out:
                out.append(name)
    return out


def _by_type_rests_on(
    places: Sequence[Sequence[Any]],
    types: dict[str, Any],
    sorts: Mapping[str, tuple[str, ...]],
    layouts: Mapping[str, tuple[str, ...]],
) -> tuple[str, ...]:
    """What a fact decided by type through the indices of ``places`` rests on."""
    names = list(
        dict.fromkeys(name for indices in places for name in _typed_by(indices, types))
    )
    return tuple(
        dict.fromkeys(
            [
                *(sort_id for name in names for sort_id in sorts.get(name, ())),
                *(layout_id for name in names for layout_id in layouts.get(name, ())),
            ]
        )
    )


def _within(bound: Any, size: Any) -> bool:
    """Whether every point of ``Fin[bound]`` is a point of ``Fin[size]``."""
    if structurally_equal(bound, size):
        return True
    if isinstance(bound, int) and isinstance(size, int):
        return not isinstance(bound, bool) and bound <= size
    try:
        small = flow.expr_text(bound, None, None)
        large = flow.expr_text(size, None, None)
        names = sorted(
            set(re.findall(r"[A-Za-z_]\w*", f"{small} {large}")) - {"floor", "mod"}
        )
        outside = isl.Set(f"[{', '.join(names)}] -> {{ : {small} > {large} }}")
        return bool(flow.assume_sizes(outside, names).is_empty())
    except Exception:  # noqa: BLE001 - not decided here, then
        return False


def _sort_reason(index: Any, declared: FinType, size: Any) -> str:
    """Why ``index`` of sort ``declared`` indexes an axis of ``size``, in words."""
    if structurally_equal(declared.bound, size):
        return f"{render(index)} : {declared}"
    return f"{render(index)} : {declared}, inside Fin({render(size)})"


def _justified_by_type(
    indices: Sequence[Any], arrtype: ArrType, types: dict[str, Any]
) -> str | None:
    """Explain why every index is in bounds by type, or return ``None``."""
    reasons = []
    for axis, index in enumerate(indices):
        if axis >= len(arrtype.axes) or arrtype.ragged[axis]:
            return None
        declared = _index_type(index, types)
        if not isinstance(declared, FinType):
            return None
        if not _within(declared.bound, arrtype.axes[axis]):
            return None
        reasons.append(_sort_reason(index, declared, arrtype.axes[axis]))
    return ", ".join(reasons) if reasons else None


def _access_text(array: str, indices: Sequence[Any]) -> str:
    """``val[r, j]``: an access as the ledger writes it."""
    return f"{array}[{', '.join(render(i) for i in indices)}]"


def _listed(items: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    if len(items) < 3:
        return " and ".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _names(term: Term) -> Named:
    """``term``'s statements as a message names them: ``y[r] = ... (f.py:3)``."""
    from loopty.ir.handles import statement_names

    return statement_names(term)


def _unnarrowed(
    stmt: Any, wide: bool = True, masks: Sequence[tuple[str, str]] = ()
) -> dict[str, Any]:
    """The provenance of a fact stated over a domain its guard left wide."""
    entries = list(stmt.unnarrowed) if wide else []
    entries += [mask for mask in masks if mask not in entries]
    if not entries:
        return {}
    return {
        "unnarrowed": [{"conjunct": conjunct, "why": why} for conjunct, why in entries]
    }


def _unasked(exc: Exception, not_affine: str) -> dict[str, str]:
    """Why a rule has no question for isl; ``not_affine`` says so where that is why."""
    why = why_not(exc)
    if isinstance(exc, flow.NonAffine):
        why["reason"] = not_affine
    return why


def _is_widened(relation: isl.Map, indices: Sequence[Any]) -> bool:
    """Whether the access map was widened to every cell rather than computed."""
    try:
        return not relation.range().is_bounded()
    except Exception:  # noqa: BLE001 - not known to be exact, then
        return True


def _fin_sort(typ: Any) -> FinType | None:
    """The ``Fin[m]`` element sort of an array type, or ``None``."""
    if isinstance(typ, ArrType) and isinstance(typ.dtype, FinType):
        return typ.dtype
    return None


def _element_sort_id(
    stmt: Any, owner: str, *, module: str | None, line: int | None
) -> str:
    """The id of the element-sort fact of one write, by statement and cell."""
    written = stmt.assignee
    return fact_id(
        "element-sort",
        owner,
        module=module,
        line=line,
        detail=f"{stmt.id}:{_access_text(written.array, written.indices)}",
    )


def _element_sort_ids(
    term: Term, owner: str, *, module: str | None, line: int | None,
    naturals: bool = False,
) -> dict[str, tuple[str, ...]]:
    """The element-sort fact ids of the writes into each array, by array."""
    types = term.array_types
    out: dict[str, list[str]] = {}
    for stmt in term.stmts:
        array = stmt.assignee.array
        typ = types.get(array)
        natural = naturals and getattr(typ, "dtype", None) is Nat
        if _fin_sort(typ) is None and not natural:
            continue
        out.setdefault(array, []).append(
            _element_sort_id(stmt, owner, module=module, line=line)
        )
    return {array: tuple(ids) for array, ids in out.items()}


def postcondition_id(
    owner: str, *, module: str | None = None, line: int | None = None
) -> str:
    """The id of the fact a kernel's return annotation becomes."""
    return fact_id("postcondition", owner, module=module, line=line)


def restatement_id(
    owner: str,
    callee: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> str:
    """The id of a program's restatement of a callee's postcondition."""
    return fact_id(
        "postcondition-in-scope", owner, module=module, line=line, detail=callee
    )


def requirement_id(
    owner: str,
    call: str,
    kind: str,
    param: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> str:
    """The id of a program's requirement on the array a call passes for ``param``."""
    return fact_id(
        "requirement",
        owner,
        module=module,
        line=line,
        detail=f"{call}:{kind}:{param}",
    )


def definedness_id(
    owner: str,
    array: str,
    call: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> str:
    """The id of the fact that a call reads only cells of ``array`` stored before it."""
    return fact_id(
        "definedness", owner, module=module, line=line, detail=f"{array}:{call}"
    )


def _integral(sort: Any) -> bool:
    """Whether the points of ``sort`` are integers, which isl can compare."""
    from loopty.ir.contract import integral_sort

    return integral_sort(sort)


def _in_cells(indices: Sequence[Any], arrtype: ArrType) -> Any:
    """``0 <= i_k < n_k`` for every index: the access is a cell the array has."""
    from lanky.terms import Comparison, LogicalAnd

    parts = []
    for index, axis in zip(indices, arrtype.axes, strict=False):
        parts.append(Comparison(0, "<=", index))
        parts.append(Comparison(index, "<", axis))
    if len(indices) != len(arrtype.axes) or not parts:
        return None
    return LogicalAnd(tuple(parts))
