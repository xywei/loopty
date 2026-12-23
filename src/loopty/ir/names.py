"""The names of isl dimensions: the invariant loopty keeps, and how they change."""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Mapping
from typing import Any

import islpy as isl
import numpy as np
import pymbolic.primitives as prim

__all__ = [
    "NamingError",
    "check_names",
    "rename",
]


class NamingError(ValueError):
    """An isl object loopty built breaks the invariants of :func:`check_names`."""


def _kinds(obj: Any) -> tuple[tuple[Any, str], ...]:
    """The dimension types of ``obj`` besides its parameters, and their names."""
    if isinstance(obj, isl.Map | isl.BasicMap):
        return ((isl.dim_type.in_, "in dimension"), (isl.dim_type.out, "out dimension"))
    return ((isl.dim_type.set, "set dimension"),)


def check_names(
    obj: Any,
    what: str = "",
    positional: Collection[Any] = (),
    meant: Collection[str] = (),
) -> Any:
    """``obj``, once every dimension of it has a name of its own; see the module."""
    kinds = ((isl.dim_type.param, "parameter"), *_kinds(obj))
    seen_names: set[str] = set()
    has_problem = False
    for kind, _shown in kinds:
        if kind in positional and kind != isl.dim_type.param:
            continue
        is_param = kind == isl.dim_type.param
        for position in range(obj.dim(kind)):
            name = obj.get_dim_name(kind, position)
            if name is None or name in seen_names or (not is_param and name in meant):
                has_problem = True
                break
            seen_names.add(name)
        if has_problem:
            break
    if not has_problem:
        return obj
    seen: list[tuple[str, str]] = []
    unnamed: list[str] = []
    for kind, shown in kinds:
        if kind in positional and kind != isl.dim_type.param:
            continue
        for position in range(obj.dim(kind)):
            name = obj.get_dim_name(kind, position)
            if name is None:
                unnamed.append(f"{shown} {position}")
            else:
                seen.append((name, shown))
    counts = Counter(name for name, _kind in seen)
    clashes = sorted(name for name, count in counts.items() if count > 1)
    taken = sorted(
        {name for name, shown in seen if shown != "parameter" and name in meant}
        - set(clashes)
    )
    about = f"{what}, " if what else ""
    problems = []
    if unnamed:
        problems.append(
            f"the {', '.join(unnamed)} {'has' if len(unnamed) == 1 else 'have'} "
            "no name (isl reads a tuple variable spelled like a parameter as "
            "that parameter, and names the dimension nothing)"
        )
    for name in clashes:
        kinds_of = sorted({shown for seen_name, shown in seen if seen_name == name})
        problems.append(
            f"{name} names more than one dimension ({', '.join(kinds_of)})"
        )
    for name in taken:
        problems.append(
            f"{name} names a dimension and is meant as a parameter too (isl "
            "reads a name its text gives as a tuple variable as that variable "
            "wherever it stands, and the parameter is lost)"
        )
    raise NamingError(
        f"{about}{obj}: {'; and '.join(problems)}. Every dimension loopty builds "
        "has a name of its own, which no parameter has (loopty.ir.names); this "
        "one does not, which is a bug of loopty's: please report it with the "
        "kernel"
    )


def rename(
    obj: Any,
    names: Mapping[str, str] | None = None,
    exprs: Mapping[str, Any] | None = None,
    what: str = "a set renamed",
) -> Any:
    """``obj`` with dimensions renamed and parameters replaced, all at once."""
    names = dict(names or {})
    exprs = dict(exprs or {})
    kinds = (isl.dim_type.param, *(kind for kind, _shown in _kinds(obj)))
    # The placeholders are named clear of every name the object has and every
    # name it is given, so that none of them is found for another dimension.
    spelled = {
        obj.get_dim_name(kind, position)
        for kind in kinds
        for position in range(obj.dim(kind))
    }
    spelled = {name for name in (*spelled, *names.values()) if name}
    stem = "__loopty_moved"
    while any(name.startswith(stem) for name in spelled):
        stem += "_"
    moved: list[tuple[str, Any, str]] = []
    for kind in kinds:
        for position in range(obj.dim(kind)):
            original = obj.get_dim_name(kind, position)
            if original in names or original in exprs:
                placeholder = f"{stem}_{len(moved)}"
                obj = obj.set_dim_name(kind, position, placeholder)
                moved.append((placeholder, kind, original))
    replaced: list[tuple[str, Any]] = []
    for placeholder, kind, original in moved:
        if original not in names:
            replaced.append((placeholder, exprs[original]))
            continue
        target = names[original]
        present = set(obj.get_var_names(isl.dim_type.param))
        if target in present and kind == isl.dim_type.param:
            replaced.append((placeholder, prim.Variable(target)))
            continue
        position = obj.find_dim_by_name(kind, placeholder)
        obj = obj.set_dim_name(kind, position, target)
    for placeholder, value in replaced:
        obj = _replace(obj, placeholder, value)
    return check_names(obj, what)


def _replace(obj: Any, name: str, value: Any) -> Any:
    """``obj`` with its parameter ``name`` replaced by ``value``; see :func:`rename`."""
    position = obj.find_dim_by_name(isl.dim_type.param, name)
    if isinstance(value, int | np.integer) and not isinstance(value, bool | np.bool_):
        obj = obj.fix_val(isl.dim_type.param, position, int(value))
        return obj.project_out(isl.dim_type.param, position, 1)
    from loopty.ir.flow import free_names

    text = _isl_text(value)
    params = [name, *sorted(free_names(text) - {name})]
    kind = isl.BasicSet if isinstance(obj, isl.BasicSet) else isl.Set
    constraint = kind(f"[{', '.join(params)}] -> {{ : {name} = {text} }}")
    obj = obj.align_params(constraint.get_space())
    constraint = constraint.align_params(obj.get_space())
    obj = obj.intersect_params(constraint)
    position = obj.find_dim_by_name(isl.dim_type.param, name)
    return obj.project_out(isl.dim_type.param, position, 1)


def _isl_text(value: Any) -> str:
    """``value`` in isl's syntax, or a refusal: a domain holds integers only."""
    from loopty.ir.compose import _isl_text as text

    return text(value)
