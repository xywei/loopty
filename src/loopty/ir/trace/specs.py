"""Type annotation normalization, ragged resolution, and term-building helpers."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import islpy as isl
import numpy as np
from lanky.prelude import FinType, Refined, SumType
from lanky.terms import Var

try:
    from lanky.terms import Dim as _DIM_TYPE
except ImportError:  # lanky < 0.8.0
    _DIM_TYPE = None  # type: ignore[assignment,misc]

from loopty.ir.arr import ArrSpec, Ragged, RaggedSpec
from loopty.ir.description import fast_init_args as init_args
from loopty.ir.domain import Polyhedron, Union, index_domain
from loopty.ir.expr import (
    ADD_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    VAR_TYPES,
)
from loopty.ir.flow import is_isl_keyword
from loopty.ir.source import statement_text
from loopty.ir.term import ArrType, Binder, Stmt, Term
from loopty.ir.trace.guards import _free_size_names
from loopty.ir.trace.messages import TraceError, _shown
from loopty.ir.trace.proxies import _subscript
from loopty.ir.trace.reductions import _nodes, accesses_in, reductions_in

if TYPE_CHECKING:
    from loopty.ir.trace.proxies import SymArr
    from loopty.ir.trace.tracer import Tracer


def _variable_names(expr: Any) -> frozenset[str]:
    """The names of the variables ``expr`` mentions, its arrays' included."""
    return frozenset(
        node.name for node in _nodes(expr) if isinstance(node, VAR_TYPES)
    )


def _table_name(values: Any, frame: Any) -> str | None:
    """The name ``frame`` holds ``values`` by: a global, a local, a closure variable."""
    for scope in (frame.f_globals, frame.f_locals):
        for name, value in scope.items():
            if value is values and name.isidentifier():
                return name
    return None


def _isl_keyword_message(kernel: str, names: Sequence[str]) -> str:
    """Why sizes or integral scalars named like isl's keywords are refused."""
    listed = ", ".join(names)
    return (
        f"{kernel} names sizes or integral scalars as isl's keywords: {listed}. "
        "loopty states every loop's domain, and every guard on the loops, to "
        "isl as text, whose reader takes exists, and, or, implies, not, infty, "
        "infinity, nan, min, max, rat, true, false, ceild, floord, mod, ceil "
        "and floor as its own whatever their case, and fails on such a name "
        "with a syntax error. Rename them in the kernel (a size in its "
        "annotations, a scalar in its signature); a loop variable of such a "
        "name is renamed in the term"
    )


def _axis_size(axis: Any) -> Any:
    """The size term of one written axis (``Fin[n]``, an int, or a term)."""
    if isinstance(axis, FinType):
        return axis.bound
    if isinstance(axis, int | EXPR_NODE_TYPES):
        return axis
    bound = getattr(axis, "bound", None)
    if bound is not None:
        return bound
    raise TraceError(f"not an index type: {axis!r}")


def _builtin_name(value: Any) -> str | None:
    """The name of Python's builtin that an annotation read as ``value``, if any."""
    try:
        from lanky.terms import BUILTIN_OVERRIDES
    except ImportError:  # a lanky without them
        return None
    for builtin, meant in BUILTIN_OVERRIDES.items():
        if value is meant:
            return builtin
    return None


def _is_dim(value: Any) -> bool:
    """Whether ``value`` is a ``lanky.Dim`` symbolic dimension token."""
    return _DIM_TYPE is not None and isinstance(value, _DIM_TYPE)


def _normalize_dim(expr: Any) -> Any:
    """Lower ``Dim(name)`` tokens to plain ``Var(name)`` inside traced types."""
    if _DIM_TYPE is None:
        return expr
    if isinstance(expr, _DIM_TYPE):
        return Var(expr.name)
    if isinstance(expr, FinType):
        new_bound = _normalize_dim(expr.bound)
        if new_bound is not expr.bound:
            return type(expr)(new_bound)
        return expr
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        new_args = tuple(
            tuple(_normalize_dim(item) for item in arg)
            if isinstance(arg, tuple)
            else _normalize_dim(arg)
            for arg in args
        )
        changed = any(
            (
                len(na) != len(a)
                or any(x is not y for x, y in zip(na, a, strict=True))
                if isinstance(a, tuple) and isinstance(na, tuple)
                else na is not a
            )
            for na, a in zip(new_args, args, strict=True)
        )
        if changed:
            return type(expr)(*new_args)
    return expr


def _ragged_spec(axis: Any) -> RaggedSpec | None:
    """Return a :class:`~loopty.ir.arr.RaggedSpec` when ``axis`` writes ``Ragged[...]``.
    """
    if axis is Ragged:
        return RaggedSpec(family=None, explicit=False)
    if isinstance(axis, RaggedSpec):
        return axis
    return None


def _ragged_family_name(
    spec: RaggedSpec,
    parameters: Mapping[str, Any],
    param_name: str,
) -> tuple[str, str | None]:
    """Resolve ``spec`` to ``(family_name, explicit_offsets_param_or_None)``."""
    if spec.family is None:
        base = f"ragged_{param_name or 'rows'}"
        while base in parameters or is_isl_keyword(base):
            base = f"{base}_"
        return base, None
    if spec.explicit and isinstance(parameters.get(spec.family), ArrSpec):
        base = f"ragged_{spec.family}"
        while base in parameters or is_isl_keyword(base):
            base = f"{base}_"
        return base, spec.family
    family = spec.family
    if family in parameters or is_isl_keyword(family):
        family = f"ragged_{family}"
        while family in parameters or is_isl_keyword(family):
            family = f"{family}_"
    return family, None


def explicit_ragged_offsets(
    parameters: Mapping[str, Any],
) -> tuple[tuple[str, str], ...]:
    """Explicit ``(family, offsets_param)`` pairs declared via ``Ragged[starts]``."""
    out: dict[str, str] = {}
    for pname, ann in parameters.items():
        if not isinstance(ann, ArrSpec):
            continue
        for axis in ann.axes:
            spec = _ragged_spec(axis)
            if spec is None:
                continue
            family, explicit = _ragged_family_name(spec, parameters, pname)
            if explicit is not None:
                out.setdefault(family, explicit)
    return tuple(out.items())


def array_type(
    spec: ArrSpec, parameters: Mapping[str, Any], name: str = ""
) -> ArrType:
    """Read an ``Arr[...]`` annotation as an :class:`~loopty.ir.term.ArrType`."""
    if _is_dim(spec.dtype):
        at = f" of {name}" if name else ""
        raise TypeError(
            f"the type{at}, {spec!r}, uses Dim({spec.dtype.name!r}) as an element "
            f"sort; write Fin[{spec.dtype.name}] for an index element type or Real"
        )
    if spec.dtype is Ragged or isinstance(spec.dtype, RaggedSpec):
        at = f" of {name}" if name else ""
        raise TraceError(
            f"the type{at}, {spec!r}, uses {spec.dtype!r} as an element sort; "
            "write Arr[Fin[n], Ragged, Real] with an element sort last"
        )
    dtype = _normalize_dim(spec.dtype)
    if any(isinstance(axis, Polyhedron | Union | SumType) for axis in spec.axes):
        at = f" of {name}" if name else ""
        try:
            domain = index_domain(spec.axes)
        except TypeError as exc:
            raise TraceError(f"the type{at}, {spec!r}: {exc}") from exc
        return ArrType((), dtype, (), domain, spec.layout)
    axes_list: list[Any] = []
    ragged: list[bool] = []
    for position, axis in enumerate(spec.axes):
        rspec = _ragged_spec(axis)
        if rspec is not None:
            family, explicit = _ragged_family_name(rspec, parameters, name)
            if explicit is not None:
                off_spec = parameters[explicit]
                if len(off_spec.axes) != 1:
                    at = f" of {name}" if name else ""
                    raise TraceError(
                        f"the type{at}, {spec!r}, uses {explicit} as row offsets, "
                        f"which has {len(off_spec.axes)} axes: CSR offsets are "
                        "one-dimensional"
                    )
            axes_list.append(Var(family))
            ragged.append(True)
            continue
        size = _normalize_dim(_axis_size(axis))
        if not isinstance(size, int | np.integer | EXPR_NODE_TYPES):
            at = f" of {name}" if name else ""
            builtin = _builtin_name(size)
            if builtin is not None:
                raise TraceError(
                    f"the type{at} has the size {builtin}, which is neither a "
                    f"name nor a number: an annotation reads {builtin} as "
                    "Python's own, as it reads abs, all, any, max, min and sum. "
                    "Rename the size"
                )
            raise TraceError(
                f"the type{at}, {spec!r}, has the size {size!r}, which is "
                "neither a name nor a number: the annotation reads a name that "
                "the kernel's module or Python already gives a meaning (abs, "
                "all, any, max, min, sum, or a function, a class or a module "
                "the file defines or imports) as that meaning. Rename the size"
            )
        axes_list.append(size)
        named = isinstance(size, VAR_TYPES) and size.name in parameters
        counts = parameters.get(size.name) if named else None
        ragged.append(
            bool(position >= 1 and named and isinstance(counts, ArrSpec))
        )
    axes = tuple(axes_list)
    _refuse_unbuilt_ragged(spec, axes, ragged, parameters, name)
    return ArrType(axes=axes, dtype=dtype, ragged=tuple(ragged))


def _refuse_unbuilt_ragged(
    spec: ArrSpec,
    axes: Sequence[Any],
    ragged: Sequence[bool],
    parameters: Mapping[str, Any],
    name: str,
) -> None:
    """Refuse a ragged type that no array is built as and nothing lowers."""
    if not any(ragged):
        return
    at = f" of {name}" if name else ""
    axis = list(ragged).index(True)
    if len(axes) != 2 or axis != 1 or sum(ragged) != 1:
        raise TraceError(
            f"the type{at}, {spec!r}, is ragged in axis {axis} of {len(axes)}: "
            "only a two-axis ragged array (row, fiber) is built and lowered "
            "today, as Arr.ragged builds it, so write the array as one, such "
            "as Arr[Fin[n], Fin[cnt], Real] beside cnt: Arr[Fin[n], Nat] or "
            "Arr[Fin[n], Ragged, Real], and index the rows of any other axis by hand"
        )
    counts_name = axes[axis].name
    counts = parameters.get(counts_name)
    if isinstance(counts, ArrSpec) and len(counts.axes) != 1:
        raise TraceError(
            f"the type{at}, {spec!r}, has the rows counted by {counts_name}, "
            f"which has {len(counts.axes)} axes: a ragged array's counts are "
            "one count per row, an array of one axis, as Arr.ragged takes them"
        )


def returned_sort(annotation: Any) -> Any:
    """The sort a rule returns, from its return annotation, or ``None``."""
    from lanky.prelude import Sort

    if isinstance(annotation, Refined) and _is_sort(annotation.base):
        return annotation.base
    if isinstance(annotation, Sort | FinType):
        return annotation
    if isinstance(annotation, type) and issubclass(annotation, np.generic):
        return annotation
    return None


def _is_sort(value: Any) -> bool:
    """Whether ``value`` is a sort a rule may return."""
    from lanky.prelude import Sort

    return isinstance(value, Sort | FinType) or (
        isinstance(value, type) and issubclass(value, np.generic)
    )


def result_name(parameters: Mapping[str, Any]) -> str:
    """The name of the one-cell array a rule's value is written into: ``result``."""
    names = set(parameters)
    for typ in parameters.values():
        if isinstance(typ, ArrType):
            names.update(_free_size_names((*typ.shape_terms, _fin_bound_of(typ.dtype))))
        else:
            names.update(_free_size_names([_fin_bound_of(typ)]))
    name = "result"
    suffix = 0
    while name in names:
        name = f"result_{suffix}"
        suffix += 1
    return name


def _returning(
    function: Any,
    arguments: Sequence[Any],
    kwarguments: Mapping[str, Any] = (),
) -> tuple[Any, int | None]:
    """Call ``function`` and return its value with the line it returned it at."""
    code = getattr(function, "__code__", None)
    line: list[int | None] = [None]
    previous = sys.getprofile()

    def profile(frame: Any, event: str, arg: Any) -> Any:
        if event == "return" and frame.f_code is code:
            line[0] = frame.f_lineno
        if previous is not None:
            return previous(frame, event, arg)
        return None

    sys.setprofile(profile)
    try:
        value = function(*arguments, **dict(kwarguments))
    finally:
        sys.setprofile(previous)
    return value, line[0]


def _explicit_dim_names(expr: Any) -> frozenset[str]:
    """Return names of explicit ``Dim`` nodes appearing in ``expr``."""
    if _DIM_TYPE is None:
        return frozenset()
    out: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, _DIM_TYPE):
            out.add(node.name)
        elif isinstance(node, FinType):
            walk(node.bound)
        elif isinstance(node, Polyhedron):
            for _bname, bbound in node.binders:
                walk(bbound)
            for cond in node.constraints:
                walk(cond)
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                walk(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                walk(item)

    walk(expr)
    return frozenset(out)


def _plain_size_expr(expr: Any) -> Any:
    """Rebuild an affine size expression out of plain lanky.ir nodes."""
    from lanky.ir import Add, FloorDiv, Product, Remainder, Var

    if isinstance(expr, int) and not isinstance(expr, bool):
        return expr
    if isinstance(expr, np.integer) and not isinstance(expr, bool | np.bool_):
        return int(expr)
    if isinstance(expr, Var | VAR_TYPES):
        return Var(expr.name)
    if isinstance(expr, ADD_TYPES):
        return Add(tuple(_plain_size_expr(c) for c in expr.children))
    if isinstance(expr, PRODUCT_TYPES):
        return Product(tuple(_plain_size_expr(c) for c in expr.children))
    if isinstance(expr, FLOORDIV_TYPES):
        return FloorDiv(
            _plain_size_expr(expr.numerator), _plain_size_expr(expr.denominator)
        )
    if isinstance(expr, REMAINDER_TYPES):
        return Remainder(
            _plain_size_expr(expr.numerator), _plain_size_expr(expr.denominator)
        )
    return expr


def _proposition_of(annotation: Any) -> Any:
    """The postcondition carried by a return annotation, or ``None``."""
    from lanky.ir import LogicalAnd

    if annotation is None:
        return None
    if isinstance(annotation, Refined):
        props = tuple(annotation.props)
        if not props:
            return None
        return props[0] if len(props) == 1 else LogicalAnd(props)
    if isinstance(annotation, EXPR_NODE_TYPES):
        return annotation
    return None


def _bound_only_sizes(stmts: Sequence[Stmt], known: set[str]) -> set[str]:
    """The sizes that stand in the bound of a loop or a sum and in no array type."""
    found: set[str] = set()
    for stmt in stmts:
        sums = reductions_in((stmt.assignee, stmt.expr, stmt.guard))
        bound = {*stmt.inames, *(name for red in sums for name in red.inames)}
        for part in (stmt, *sums):
            names = part.domain.get_var_names(isl.dim_type.param)
            found.update(name for name in names if name not in bound)
    return found - known


def _refuse_written_lengths(term: Term) -> None:
    """Refuse a kernel that writes the layout of a row whose length it reads."""
    lengths = term.lengths_read
    if not lengths:
        return
    from loopty.ir.flow import _bound_rows

    rows = _bound_rows(term)
    written = {stmt.assignee.array for stmt in term.stmts}
    for name in sorted(lengths):
        counts, row = rows[name]
        layout = {counts, term.offsets_of(counts)} & written
        if layout:
            raise TraceError(
                f"{term.name} reads the length of row {_shown(row)} of the ragged "
                f"family {counts} as a size, and writes "
                f"{' and '.join(sorted(layout))}, which lay that row out: the "
                "length would no longer be the one its loops run to. Write the "
                "layout in a kernel of its own, before this one"
            )
        # The length is computed again where it is read, from the row as the
        # arrays then hold it: `size = val.dom[p[i]].size; p[i] = 0` would
        # read the row p[i] chooses after the write, where Python read it
        # before.
        selectors = {access.array for access in accesses_in(row)} & written
        if selectors:
            raise TraceError(
                f"{term.name} reads the length of row {_shown(row)} of the ragged "
                f"family {counts} as a size, and writes "
                f"{' and '.join(sorted(selectors))}, which chooses that row: the "
                "length is computed where it is used, from what the row's index "
                "reads then. Write the index in a kernel of its own, before this "
                "one, or take the length of a row a loop variable names"
            )


def _binders_of(tracer: Tracer) -> tuple[Binder, ...]:
    """The loops of the source the trace entered, as the term names them."""
    used: set[str] = set()
    summed: dict[str, Stmt] = {}
    for stmt in tracer.stmts:
        used.update(stmt.inames)
        for reduction in reductions_in(stmt.expr):
            for name in reduction.inames:
                used.add(name)
                summed.setdefault(name, stmt)
    out = list(
        dict.fromkeys(
            record for record in tracer.binder_records if record.name in used
        )
    )
    seen = {record.name for record in out}
    # a call's record follows those of the calls made inside it, so the
    # first call that lists a statement is the innermost it is in
    scopes: dict[str, tuple[str, ...]] = {}
    for call in tracer.calls:
        for stmt_id in call.statements:
            scopes.setdefault(stmt_id, (*call.within, call.label))
    for name, stmt in summed.items():
        if name not in seen:
            seen.add(name)
            out.append(
                Binder(name, name, stmt.where, sum=True, scope=scopes.get(stmt.id, ()))
            )
    return tuple(out)


def _fin_bound_of(sort: Any) -> Any:
    """The bound of a ``Fin`` sort, or ``0`` for any other, which names no size."""
    if isinstance(sort, Refined):
        return _fin_bound_of(sort.base)
    return sort.bound if isinstance(sort, FinType) else 0


def check_unbound_fin_bounds(
    owner: str,
    params: Sequence[tuple[str, Any]],
    *,
    const_names: Sequence[str] = (),
    extra_arrays: Sequence[tuple[str, Any]] = (),
    written_arrays: Iterable[str] = (),
) -> None:
    """Reject any ``Fin[d]`` input-element, local, or scalar bound with an unbound size.

    A size symbol in ``Fin[d]`` is bound if it is:
    - a free size name in the shape/domain of any array parameter,
    - a scalar parameter name, or
    - a ``Const`` parameter name.

    Written output array parameters (e.g. a prefix-scan producer whose output
    element sort ``Fin[nnz + 1]`` names a downstream buffer size unified at
    composition time) are exempt because their pre-call contents are not
    trusted as unchecked input indices.
    """
    written = frozenset(written_arrays)
    bound_sizes: set[str] = set(const_names)
    for pname, ptyp in params:
        if isinstance(ptyp, ArrType):
            bound_sizes |= _free_size_names(ptyp.shape_terms)
        elif isinstance(ptyp, ArrSpec):
            for ax in ptyp.axes:
                if _ragged_spec(ax) is not None:
                    continue
                try:
                    bound_sizes |= _free_size_names([_normalize_dim(_axis_size(ax))])
                except TraceError:
                    pass
        else:
            bound_sizes.add(pname)

    for is_extra, (pname, ptyp) in (
        *((False, item) for item in params),
        *((True, item) for item in extra_arrays),
    ):
        if not is_extra and isinstance(ptyp, (ArrType, ArrSpec)) and pname in written:
            continue
        if isinstance(ptyp, ArrType):
            elem_sort = ptyp.dtype
            where_label = f"array parameter {pname!r} element type"
        elif isinstance(ptyp, ArrSpec):
            elem_sort = _normalize_dim(ptyp.dtype)
            where_label = f"array parameter {pname!r} element type"
        else:
            elem_sort = _normalize_dim(ptyp)
            where_label = f"scalar parameter {pname!r}"

        fin_bound = _fin_bound_of(elem_sort)
        if isinstance(fin_bound, int) and fin_bound == 0:
            continue
        needed = _free_size_names([_normalize_dim(fin_bound)])
        unbound = sorted(needed - bound_sizes)
        if unbound:
            sym_list = ", ".join(repr(s) for s in unbound)
            plural = "s" if len(unbound) > 1 else ""
            raise TraceError(
                f"{owner}: {where_label} {elem_sort} references unbound size "
                f"parameter{plural} {sym_list} not bound by any array shape, "
                f"scalar parameter, or Const. Bind {unbound[0]!r} in an array "
                "dimension or scalar parameter, or use a constant bound "
                "(e.g. Fin[8])."
            )


def _returned(
    tracer: Tracer,
    name: str,
    function: Any,
    value: Any,
    result: SymArr | None,
    line: int | None,
    annotation: Any,
) -> None:
    """Record what a body returned: a rule's value, or nothing at all."""
    if tracer.loops:
        # A return inside a loop; refused by the caller of this, by the loop.
        return
    code = getattr(function, "__code__", None)
    file = os.path.basename(code.co_filename) if code is not None else "<kernel>"
    if result is None:
        if value is None:
            return
        declared = (
            ""
            if annotation is None
            else f", and what follows its -> is {_shown(annotation)}, a claim about "
            "its parameters"
        )
        raise TraceError(
            f"{name} returns {_shown(value)}{declared}. A kernel's results are "
            "what it writes into its parameters, and one that returns a value "
            "instead is a rule, which declares the sort of the value: "
            f"def {name}(...) -> Real:, and writes none of its parameters"
        )
    where = f"{file}:{line}" if line is not None else f"{file}"
    if value is None:
        raise TraceError(
            f"{name} is declared to return {_shown(result.type.dtype)}, and its "
            "body returns nothing: a rule returns its value, return reduce_sum(...) "
            "say. A kernel that writes its parameters declares no sort after ->"
        )
    if tracer.stmts:
        first = tracer.stmts[0]
        raise TraceError(
            f"{name} returns a value and writes "
            f"{_shown(_subscript(first.assignee.array, first.assignee.indices))} "
            f"at {first.where}. A rule, a kernel that returns its value, writes "
            "none of its parameters, so that a call of it is a value where it is "
            "made; return the value, or write it into a parameter and return "
            "nothing"
        )
    text = (
        statement_text(code.co_filename, line)
        if code is not None and line is not None
        else ""
    )
    result._store((0,), value, where, text)
