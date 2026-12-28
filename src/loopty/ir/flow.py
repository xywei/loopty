"""Footprints and the dependence relation."""

from __future__ import annotations

import functools
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.terms import Extremum

from loopty.ir.description import (
    Description,
    Disjunct,
    describe,
    description_of,
    variables_in,
)
from loopty.ir.description import fast_init_args as init_args
from loopty.ir.expr import (
    ADD_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
    LOGICAL_AND_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
    structural_value_key,
)
from loopty.ir.idx import Reflections
from loopty.ir.names import check_names
from loopty.ir.term import (
    Access,
    ArrType,
    FiberSelector,
    Reduction,
    Stmt,
    Term,
    commuting_op,
    count_param_names,
)

__all__ = [
    "Footprint",
    "LayoutRead",
    "assume_sizes",
    "bounds_dimension",
    "ISL_KEYWORDS",
    "NonAffine",
    "cell_set",
    "counts_families",
    "dependences",
    "free_names",
    "domain_set",
    "expr_text",
    "footprints",
    "instance_domain",
    "instance_space_depth",
    "is_isl_keyword",
    "layout_reads",
    "loops_outside",
    "pad_map",
    "ragged_bound_params",
    "schedule_of",
    "size_names",
]


class NonAffine(ValueError):
    """Raised when a term has to be reflected but the caller forbade it."""


def expr_text(
    expr: Any,
    rename: Mapping[str, str] | None = None,
    reflected: dict[str, Any] | None = None,
    table: Reflections | None = None,
) -> str:
    """Render ``expr`` in isl's input syntax, reflecting what is not affine."""
    rename = rename or {}
    if isinstance(expr, bool):  # pragma: no cover - a bool is not an index
        return "1" if expr else "0"
    if isinstance(expr, int):
        return str(expr)
    if isinstance(expr, VAR_TYPES):
        return rename.get(expr.name, expr.name)
    if isinstance(expr, Extremum | prim.Min | prim.Max):
        if isinstance(expr, Extremum):
            operation, arguments = expr.function, expr.arguments
        else:
            operation = "min" if isinstance(expr, prim.Min) else "max"
            arguments = expr.children
        parts = [expr_text(arg, rename, reflected, table) for arg in arguments]
        return f"{operation}({', '.join(parts)})"
    if isinstance(expr, ADD_TYPES):
        parts = [expr_text(c, rename, reflected, table) for c in expr.children]
        return "(" + " + ".join(parts) + ")"
    if isinstance(expr, PRODUCT_TYPES):
        constants = [c for c in expr.children if isinstance(c, int)]
        others = [c for c in expr.children if not isinstance(c, int)]
        if len(others) <= 1:
            parts = [str(c) for c in constants] + [
                expr_text(c, rename, reflected, table) for c in others
            ]
            return "(" + " * ".join(parts) + ")"
    elif isinstance(expr, FLOORDIV_TYPES | REMAINDER_TYPES):
        denominator = expr.denominator
        if isinstance(denominator, int) and denominator > 0:
            numerator = expr_text(expr.numerator, rename, reflected, table)
            if isinstance(expr, FLOORDIV_TYPES):
                return f"floord({numerator}, {denominator})"
            return f"(({numerator}) % {denominator})"
    if reflected is None:
        raise NonAffine(f"{expr!r} is not quasi-affine and may not be reflected here")
    name = (table if table is not None else Reflections()).symbol(expr)
    reflected[name] = expr
    return name


#: Words that may appear in isl text without being a parameter.
_ISL_WORDS = frozenset(
    {
        "floord", "exists", "and", "or", "not",
        "min", "max", "mod", "implies", "false", "true",
    }
)

#: The words isl's reader takes as its own whatever their case
#: (``check_keywords`` in isl's ``isl_stream.c``): a dimension or a parameter
#: of one of these names is read as the keyword, and the text fails with a
#: syntax error (``call to isl_set_read_from_str failed``).
ISL_KEYWORDS = frozenset(
    """
    exists and or implies not infty infinity nan min max rat true false ceild
    floord mod ceil floor
    """.split()
)


def is_isl_keyword(name: str) -> bool:
    """Whether isl's reader takes ``name`` as a keyword (:data:`ISL_KEYWORDS`)."""
    return name.lower() in ISL_KEYWORDS


_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z_0-9]*")


@functools.lru_cache(maxsize=2048)
def _free_names_frozen(text: str) -> frozenset[str]:
    return frozenset(_IDENT_RE.findall(text)) - _ISL_WORDS


def holds_over(guard: Any, inames: Sequence[str], domain: isl.Set) -> bool:
    """Whether every point of ``domain`` meets ``guard``, as far as isl can state it.

    It does not where values decide the condition, and then a statement under it
    may leave its cell as it was.
    """
    if guard is None:
        return True
    if isinstance(guard, LOGICAL_AND_TYPES):
        return all(holds_over(part, inames, domain) for part in guard.children)
    if not isinstance(guard, COMPARISON_TYPES):
        return False
    try:
        left, right = (
            expr_text(side, None, None) for side in (guard.left, guard.right)
        )
    except (NonAffine, ValueError):
        return False
    sizes = ", ".join(sorted(free_names(f"{left} {right}") - {*inames}))
    relation = "=" if guard.operator == "==" else guard.operator
    loops = ", ".join(inames)
    held = isl.Set(f"[{sizes}] -> {{ [{loops}] : {left} {relation} {right} }}")
    return bool(domain.is_subset(held))


def free_names(text: str) -> set[str]:
    """The identifiers an isl constraint mentions."""
    return set(_free_names_frozen(text))


def _linear_coeffs(
    expr: Any, rename: Mapping[str, str] | None = None
) -> tuple[int, tuple[tuple[str, int], ...]] | None:
    """Return ``(const, sorted ((var, coeff), ...))`` if ``expr`` is affine linear."""
    coeffs: dict[str, int] = {}

    def walk(node: Any, scale: int) -> int | None:
        if type(node) is int:
            return node * scale
        if isinstance(node, VAR_TYPES):
            name = rename.get(node.name, node.name) if rename else node.name
            coeffs[name] = coeffs.get(name, 0) + scale
            return 0
        if isinstance(node, ADD_TYPES):
            total = 0
            for child in node.children:
                part = walk(child, scale)
                if part is None:
                    return None
                total += part
            return total
        if isinstance(node, PRODUCT_TYPES):
            factor = scale
            other = None
            for child in node.children:
                if type(child) is int:
                    factor *= child
                elif other is None:
                    other = child
                else:
                    return None
            return factor if other is None else walk(other, factor)
        return None

    const = walk(expr, 1)
    if const is None:
        return None
    items = tuple(sorted((k, v) for k, v in coeffs.items() if v != 0))
    return const, items


def _alloc_set_space(
    ctx: Any, params: Sequence[str], dims: Sequence[str]
) -> isl.Space:
    dt_p, dt_s = isl.dim_type.param, isl.dim_type.set
    space = isl.Space.set_alloc(ctx, len(params), len(dims))
    for i, name in enumerate(params):
        space = space.set_dim_name(dt_p, i, name)
    for i, name in enumerate(dims):
        space = space.set_dim_name(dt_s, i, name)
    return space


def _alloc_map_space(
    ctx: Any,
    params: Sequence[str],
    in_dims: Sequence[str],
    out_dims: Sequence[str],
) -> isl.Space:
    dt_p, dt_in, dt_out = isl.dim_type.param, isl.dim_type.in_, isl.dim_type.out
    space = isl.Space.alloc(ctx, len(params), len(in_dims), len(out_dims))
    for i, name in enumerate(params):
        space = space.set_dim_name(dt_p, i, name)
    for i, name in enumerate(in_dims):
        space = space.set_dim_name(dt_in, i, name)
    for i, name in enumerate(out_dims):
        if name:
            space = space.set_dim_name(dt_out, i, name)
    return space


def _build_nonneg_params(ctx: Any, names: tuple[str, ...]) -> isl.Set:
    space = _alloc_set_space(ctx, names, ())
    ls = isl.LocalSpace.from_space(space)
    bset = isl.BasicSet.universe(space)
    dt_p = isl.dim_type.param
    for i in range(len(names)):
        bset = bset.add_constraint(
            isl.Constraint.inequality_alloc(ls).set_coefficient_val(dt_p, i, 1)
        )
    return isl.Set.from_basic_set(bset)


@functools.lru_cache(maxsize=512)
def _nonneg_params_cached(names: tuple[str, ...]) -> isl.Set:
    return _build_nonneg_params(isl.DEFAULT_CONTEXT, names)


@functools.lru_cache(maxsize=2048)
def _domain_set_linear(
    names: tuple[str, ...],
    params: tuple[str, ...],
    nonneg: tuple[str, ...],
    bounds: tuple[tuple[int, tuple[tuple[str, int], ...]], ...],
) -> isl.Set:
    space = _alloc_set_space(isl.DEFAULT_CONTEXT, params, names)
    ls = isl.LocalSpace.from_space(space)
    bset = isl.BasicSet.universe(space)
    dt_p, dt_s = isl.dim_type.param, isl.dim_type.set
    param_idx = {name: i for i, name in enumerate(params)}
    dim_idx = {name: i for i, name in enumerate(names)}
    for k, (const, coeffs) in enumerate(bounds):
        # 0 <= dim_k
        bset = bset.add_constraint(
            isl.Constraint.inequality_alloc(ls).set_coefficient_val(dt_s, k, 1)
        )
        # dim_k < const + sum(c * v)  <=>  (const - 1) + sum(c * v) - dim_k >= 0
        c_ub = isl.Constraint.inequality_alloc(ls).set_constant_val(const - 1)
        dim_coeffs = {k: -1}
        for vname, coeff in coeffs:
            if vname in dim_idx:
                idx = dim_idx[vname]
                dim_coeffs[idx] = dim_coeffs.get(idx, 0) + coeff
            else:
                c_ub = c_ub.set_coefficient_val(dt_p, param_idx[vname], coeff)
        for idx, coeff in dim_coeffs.items():
            if coeff:
                c_ub = c_ub.set_coefficient_val(dt_s, idx, coeff)
        bset = bset.add_constraint(c_ub)
    for name in nonneg:
        bset = bset.add_constraint(
            isl.Constraint.inequality_alloc(ls).set_coefficient_val(
                dt_p, param_idx[name], 1
            )
        )
    return isl.Set.from_basic_set(bset)


@functools.lru_cache(maxsize=2048)
def _domain_set_parsed(text: str) -> isl.Set:
    return isl.Set(text)


@functools.lru_cache(maxsize=64)
def _universe_cells(ndim: int) -> isl.Set:
    space = _alloc_set_space(isl.DEFAULT_CONTEXT, (), [f"a{k}" for k in range(ndim)])
    return isl.Set.from_basic_set(isl.BasicSet.universe(space))


@functools.lru_cache(maxsize=2048)
def _access_base_linear(
    names: tuple[str, ...],
    params: tuple[str, ...],
    axes: tuple[tuple[int, tuple[tuple[str, int], ...]] | None, ...],
) -> isl.Map:
    space = _alloc_map_space(
        isl.DEFAULT_CONTEXT, params, names, ("",) * len(axes)
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    dt_p, dt_in, dt_out = isl.dim_type.param, isl.dim_type.in_, isl.dim_type.out
    param_idx = {name: i for i, name in enumerate(params)}
    in_idx = {name: i for i, name in enumerate(names)}
    for k, spec in enumerate(axes):
        if spec is None:
            continue
        const, coeffs = spec
        c = isl.Constraint.equality_alloc(ls).set_coefficient_val(dt_out, k, -1)
        if const:
            c = c.set_constant_val(const)
        for vname, coeff in coeffs:
            if vname in in_idx:
                c = c.set_coefficient_val(dt_in, in_idx[vname], coeff)
            else:
                c = c.set_coefficient_val(dt_p, param_idx[vname], coeff)
        bmap = bmap.add_constraint(c)
    return isl.Map.from_basic_map(bmap)


@functools.lru_cache(maxsize=2048)
def _access_base_parsed(text: str) -> isl.Map:
    return isl.Map(text)


@functools.lru_cache(maxsize=1024)
def _schedule_piece_map(
    depth: int, n_inames: int, order: tuple[int, ...]
) -> isl.Map:
    space = _alloc_map_space(
        isl.DEFAULT_CONTEXT, (), _instance_dims(depth), ("",) * (2 * depth + 1)
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    dt_in, dt_out = isl.dim_type.in_, isl.dim_type.out
    for k in range(depth):
        p_val = order[k] if k < len(order) else 0
        c_p = isl.Constraint.equality_alloc(ls).set_coefficient_val(dt_out, 2 * k, 1)
        if p_val:
            c_p = c_p.set_constant_val(-p_val)
        bmap = bmap.add_constraint(c_p)
        c_d = isl.Constraint.equality_alloc(ls).set_coefficient_val(
            dt_out, 2 * k + 1, 1
        )
        if k < n_inames:
            c_d = c_d.set_coefficient_val(dt_in, k + 1, -1)
        bmap = bmap.add_constraint(c_d)
    p_last = order[depth] if depth < len(order) else 0
    c_last = isl.Constraint.equality_alloc(ls).set_coefficient_val(
        dt_out, 2 * depth, 1
    )
    if p_last:
        c_last = c_last.set_constant_val(-p_last)
    bmap = bmap.add_constraint(c_last)
    return isl.Map.from_basic_map(bmap)


def _assemble(
    dims: Sequence[str],
    constraints: Sequence[str],
    params: Sequence[str],
    nonneg: Collection[str],
) -> str:
    """The isl text of a set, given its dimensions, constraints and parameters."""
    unique = list(dict.fromkeys(params))
    head = f"[{', '.join(unique)}] -> " if unique else ""
    body = ", ".join(dims)
    pieces = [*constraints, *[f"{name} >= 0" for name in unique if name in nonneg]]
    if not pieces:
        return f"{head}{{ [{body}] }}"
    return f"{head}{{ [{body}] : {' and '.join(pieces)} }}"


def size_names(term: Term) -> frozenset[str]:
    """The parameter names of ``term`` that stand for an extent or a count."""
    cached = term.__dict__.get("_flow_size_names")
    if cached is not None:
        return cached
    scalars = {name for name, typ in term.params if not isinstance(typ, ArrType)}
    out: set[str] = set(term.sizes)
    for _, typ in (*term.params, *term.temporaries):
        if isinstance(typ, ArrType):
            out |= _names_in(typ.shape_terms)
            out |= _names_in(_fin_bound(typ.dtype))
        else:
            out |= _names_in(_fin_bound(typ))
    for stmt in term.stmts:
        out |= set(stmt.domain.get_var_names(isl.dim_type.param))
        for reduction in _reductions_in(stmt.expr):
            out |= set(reduction.domain.get_var_names(isl.dim_type.param))
    result = frozenset(out - scalars)
    term.__dict__["_flow_size_names"] = result
    return result


def _fin_bound(sort: Any) -> Any:
    """The bound of a ``Fin`` sort, a refinement's included, or ``None``."""
    from lanky.prelude import FinType, Refined

    base = sort.base if isinstance(sort, Refined) else sort
    return base.bound if isinstance(base, FinType) else None


_names_in = variables_in


def _reductions_in(expr: Any) -> tuple[Any, ...]:
    """The reductions of an expression. Imported late: trace imports this module."""
    from loopty.ir.trace import reductions_in  # noqa: PLC0415

    return reductions_in(expr)


def assume_sizes(obj: Any, names: Collection[str] | None = None) -> Any:
    """Constrain the size parameters of ``obj`` to be non-negative."""
    present = tuple(obj.get_var_names(isl.dim_type.param))
    if names is not None:
        present = tuple(name for name in present if name in names)
    if not present:
        return obj
    ctx = obj.get_ctx()
    param_set = (
        _nonneg_params_cached(present)
        if ctx == isl.DEFAULT_CONTEXT
        else _build_nonneg_params(ctx, present)
    )
    return obj.intersect_params(param_set)


def domain_set(
    inames: Sequence[str],
    bounds: Sequence[Any],
    params: Sequence[str] = (),
    constraints: Sequence[str] = (),
    names: Sequence[str] | None = None,
    reflections: Reflections | None = None,
) -> isl.Set:
    """The isl set ``{ [i0, ...] : 0 <= i0 < b0 and ... }`` of a loop nest."""
    if names is None:
        names = tuple(inames)
    rename = dict(zip(inames, names, strict=True))
    table = reflections
    if table is None:
        reserved = {*inames, *names, *params, *_names_in(list(bounds))}
        for piece in constraints:
            reserved |= free_names(piece)
        table = Reflections(reserved)
    reflected: dict[str, Any] = {}
    bound_pieces: list[str] = []
    bound_lins: list[tuple[int, tuple[tuple[str, int], ...]] | None] = []
    # A bound may name the loops outside its own, and nothing else of the
    # nest: any other name in it is a size, a parameter of the set, which a
    # loop of that name would take for itself (loopty.ir.names).
    meant: set[str] = set(params)
    for position, (name, bound) in enumerate(zip(names, bounds, strict=True)):
        before_ref = len(reflected)
        text = expr_text(bound, rename, reflected, table)
        meant |= _free_names_frozen(text) - set(names[:position])
        bound_pieces.append(f"0 <= {name} < {text}")
        if not constraints:
            if len(reflected) > before_ref:
                bound_lins.append((0, ((text, 1),)))
            else:
                bound_lins.append(_linear_coeffs(bound, rename))
    pieces = [*constraints, *bound_pieces]
    free: set[str] = set()
    for piece in pieces:
        free |= _free_names_frozen(piece)
    names_t = tuple(names)
    names_set = set(names_t)
    unique_params = tuple(dict.fromkeys([*sorted(free - names_set), *params]))
    sized: set[str] = set(params) | set(reflected)
    for piece in bound_pieces:
        sized |= _free_names_frozen(piece)
    nonneg = sized - names_set
    nonneg_t = tuple(p for p in unique_params if p in nonneg)
    can_direct = (
        not constraints
        and all(lin is not None for lin in bound_lins)
        and len(names_set) == len(names_t)
        and not (names_set & set(unique_params))
        and not any(is_isl_keyword(n) for n in (*names_t, *unique_params))
    )
    if can_direct:
        raw = _domain_set_linear(
            names_t, unique_params, nonneg_t, tuple(bound_lins)  # type: ignore[arg-type]
        )
        if meant & names_set:
            out = check_names(
                raw.copy(), f"the loops over {', '.join(names_t)}", meant=meant
            )
        else:
            out = raw.copy()
    else:
        text = _assemble(list(names_t), pieces, unique_params, nonneg)
        raw = _domain_set_parsed(text)
        out = check_names(
            raw.copy(),
            f"the loops over {', '.join(names_t)}",
            meant=meant,
        )
    # The text isl was given, kept on the set for a fact Lean checks
    # (loopty.ir.description): the constraints, the sizes taken non-negative, in
    # the order _assemble writes them, and what each reflected parameter is.
    return describe(
        out,
        Description(
            dims=names_t,
            names=tuple(inames),
            disjuncts=(Disjunct(tuple(pieces), nonneg_t),),
            reflected=tuple(
                (name, expr.then if isinstance(expr, FiberSelector) else expr)
                for name, expr in table.items() if name in free
            ),
            fibers=tuple(sorted(
                (name, inames.index(axis)) for name, axis in table.fibers
                if name in free and axis in inames
            )),
        ),
    )


def cell_set(
    arrtype: ArrType,
    indices: Sequence[Any] | None = None,
    names: Sequence[str] | None = None,
    reflections: Reflections | None = None,
) -> isl.Set:
    """The isl set of cells an array has."""
    if arrtype.domain is not None:
        # The domain names its own dimensions when none are given, none of
        # them one of its sizes (see loopty.ir.domain.dimension_names).
        return arrtype.domain.isl_set(None if names is None else tuple(names))
    if names is None:
        from loopty.ir.domain import dimension_names

        # Nor a name the access's indices use: a ragged row's bound is
        # cnt[e] with e the access's index, written in the access's loops,
        # and a loop called a0 would otherwise read as the cell's first
        # coordinate where the bound is read back (loopty.ir.description).
        avoid = _names_in(arrtype.axes) | _names_in(tuple(indices or ()))
        names = dimension_names(len(arrtype.axes), avoid)
    bounds: list[Any] = []
    for axis, (size, ragged) in enumerate(
        zip(arrtype.axes, arrtype.ragged, strict=True)
    ):
        if not ragged:
            bounds.append(size)
            continue
        counts = size.name if isinstance(size, VAR_TYPES) else size
        row: Any
        from lanky.ir import Subscript, Var

        if indices is not None and axis >= 1:
            row = indices[axis - 1]
        else:
            row = Var(names[axis - 1]) if axis >= 1 else 0
        bounds.append(Subscript(Var(str(counts)), row))
    return domain_set(
        tuple(names), bounds, names=tuple(names), reflections=reflections
    )


# {{{ the padded instance space


def instance_space_depth(term: Term) -> int:
    """How many loop dimensions the padded instance space needs.

    A statement's ``order`` can be longer than its loops ask, in a phase cut from a
    deeper term. Its last entries still say which of two statements runs first.
    """
    return max(
        (max(len(stmt.inames), len(stmt.order) - 1) for stmt in term.stmts),
        default=0,
    )


def _instance_dims(depth: int) -> list[str]:
    """The dimension names of the padded instance space."""
    return ["s", *[f"d{k}" for k in range(depth)]]


@functools.lru_cache(maxsize=1024)
def pad_map(n_inames: int, index: int, depth: int) -> isl.Map:
    """The map from a statement's own iteration space to the instance space."""
    space = _alloc_map_space(
        isl.DEFAULT_CONTEXT,
        (),
        [f"i{k}" for k in range(n_inames)],
        _instance_dims(depth),
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    dt_in, dt_out = isl.dim_type.in_, isl.dim_type.out
    c_s = isl.Constraint.equality_alloc(ls).set_coefficient_val(dt_out, 0, 1)
    if index:
        c_s = c_s.set_constant_val(-index)
    bmap = bmap.add_constraint(c_s)
    for k in range(depth):
        c = isl.Constraint.equality_alloc(ls).set_coefficient_val(dt_out, k + 1, 1)
        if k < n_inames:
            c = c.set_coefficient_val(dt_in, k, -1)
        bmap = bmap.add_constraint(c)
    return isl.Map.from_basic_map(bmap)


def _align(obj: Any, space: isl.Space) -> Any:
    """Give ``obj`` the parameters of ``space``, so that isl will combine them."""
    return obj.align_params(space.params())


def instance_domain(stmt: Stmt, index: int, depth: int) -> isl.Set:
    """A statement's instances as points of the padded instance space."""
    pad = _align(pad_map(len(stmt.inames), index, depth), stmt.domain.get_space())
    return stmt.domain.apply(pad)


# }}}


# {{{ footprints


def index_coordinates(
    indices: Sequence[Any], distinct: Collection[str], inames: Sequence[str]
) -> tuple[tuple[str | None, ...], tuple[Any, ...]]:
    """Coordinates proving equality for reads of the same injective array."""
    sources: list[str | None] = []
    coordinates = []
    for index in indices:
        if isinstance(index, Access):
            name, at = index.array, index.indices
        elif isinstance(index, SUBSCRIPT_TYPES) and isinstance(
            index.aggregate, VAR_TYPES
        ):
            name, at = index.aggregate.name, index.index_tuple
        else:
            name, at = None, ()
        if name in distinct and all(
            isinstance(k, int) or (isinstance(k, VAR_TYPES) and k.name in inames)
            for k in at
        ):
            sources.append(name)
            coordinates.extend(at)
        else:
            sources.append(None)
            coordinates.append(index)
    return tuple(sources) if any(sources) else (), tuple(coordinates)


@dataclass(frozen=True)
class Footprint:
    """What one statement does to one array, as a map instance -> cell."""

    stmt: str
    index: int
    array: str
    kind: str
    relation: isl.Map
    index_arrays: tuple[str | None, ...] = ()
    input_cells: isl.Map | None = None

    @property
    def equality_coordinates(self) -> isl.Map:
        """The coordinates whose equality decides a collision with this same access."""
        return self.relation if self.input_cells is None else self.input_cells

    def sharing(self, other: Footprint) -> isl.Map:
        """Instance pairs that can reach the same output cell."""
        if self.input_cells is not None and self.index_arrays == other.index_arrays:
            assert other.input_cells is not None
            return self.input_cells.apply_range(other.input_cells.reverse())
        return self.relation.apply_range(other.relation.reverse())

    @property
    def touches_memory(self) -> bool:
        """Whether this footprint writes, hence can carry a dependence."""
        return self.kind in ("write", "acc")


def access_relation(
    inames: Sequence[str],
    domain: isl.Set,
    indices: Sequence[Any],
) -> isl.Map:
    """The map from the points of ``domain`` to the cells one access reaches."""
    names = tuple(inames)
    per_axis: list[str | None] = []
    lin_axes: list[tuple[int, tuple[tuple[str, int], ...]] | None] = []
    all_linear = True
    for index in indices:
        lin = _linear_coeffs(index)
        if lin is not None:
            lin_axes.append(lin)
            per_axis.append(None)  # computed only if needed for label/fallback
            continue
        try:
            text = expr_text(index, None, None)
        except NonAffine:
            per_axis.append(None)
            lin_axes.append(None)
        else:
            per_axis.append(text)
            lin_axes.append(None)
            all_linear = False
    if all(
        t is None and lin is None for t, lin in zip(per_axis, lin_axes, strict=True)
    ):
        cells = _universe_cells(len(indices))
        return isl.Map.from_domain_and_range(domain, _align(cells, domain.get_space()))
    names_set = set(names)
    if all_linear and len(names_set) == len(names) and not any(
        is_isl_keyword(n) for n in names
    ):
        free: set[str] = set()
        for lin in lin_axes:
            if lin is not None:
                for vname, _ in lin[1]:
                    free.add(vname)
        params_t = tuple(sorted(free - names_set))
        if not any(is_isl_keyword(p) for p in params_t):
            relation = _access_base_linear(names, params_t, tuple(lin_axes))
            return check_names(
                relation.intersect_domain(_align(domain, relation.get_space())),
                f"the access over {', '.join(names)}",
                positional=(isl.dim_type.out,),
            )
    # Fallback for quasi-affine (floord/mod/min/max) or non-standard names.
    full_axis: list[str | None] = []
    for index, text, lin in zip(indices, per_axis, lin_axes, strict=True):
        if text is not None:
            full_axis.append(text)
        elif lin is not None:
            full_axis.append(expr_text(index, None, None))
        else:
            full_axis.append(None)
    source = ", ".join(names)
    free = set()
    for text in full_axis:
        if text is not None:
            free |= _free_names_frozen(text)
    params = sorted(free - names_set)
    head = f"[{', '.join(params)}] -> " if params else ""
    if all(text is not None for text in full_axis):
        relation = _access_base_parsed(
            f"{head}{{ [{source}] -> [{', '.join(full_axis)}] }}"  # type: ignore[arg-type]
        )
        label = f"the access [{', '.join(full_axis)}] over {', '.join(names)}"  # type: ignore[arg-type]
    else:
        used = names_set | set(params)
        out_dims: list[str] = []
        constraints: list[str] = []
        for k, text in enumerate(full_axis):
            dim = f"a{k}"
            while dim in used:
                dim = f"{dim}_"
            used.add(dim)
            out_dims.append(dim)
            if text is not None:
                constraints.append(f"{dim} = {text}")
        cond = " and ".join(constraints)
        relation = _access_base_parsed(
            f"{head}{{ [{source}] -> [{', '.join(out_dims)}] : {cond} }}"
        )
        shown = ", ".join(t if t is not None else "*" for t in full_axis)
        label = f"the access [{shown}] over {', '.join(names)}"
    # The loops are named, and the cells positional (loopty.ir.names).
    return check_names(
        relation.intersect_domain(_align(domain, relation.get_space())),
        label,
        positional=(isl.dim_type.out,),
    )


#: One entry of :func:`statement_accesses`: array, indices, kind, inames, domain.
_Access = tuple[str, tuple[Any, ...], str, tuple[str, ...], isl.Set]


def statement_accesses(stmt: Stmt, term: Term) -> tuple[_Access, ...]:
    """Every cell family a statement touches, with the domain it touches it over."""
    cache = term.__dict__.get("_flow_stmt_accesses")
    if cache is None:
        cache = {}
        term.__dict__["_flow_stmt_accesses"] = cache
    key = id(stmt)
    hit = cache.get(key)
    if hit is not None and hit[0] is stmt:
        return hit[1]
    result = tuple(_with_layout_reads(stmt, term))
    cache[key] = (stmt, result)
    return result


def source_accesses(stmt: Stmt, term: Term) -> tuple[_Access, ...]:
    """The accesses of :func:`statement_accesses` that the source spells."""
    cache = term.__dict__.get("_flow_source_accesses")
    if cache is None:
        cache = {}
        term.__dict__["_flow_source_accesses"] = cache
    key = id(stmt)
    hit = cache.get(key)
    if hit is not None and hit[0] is stmt:
        return hit[1]

    from loopty.ir.trace import accesses_in, reductions_in

    out: list[_Access] = []
    written = stmt.assignee
    kind = "acc" if stmt.kind == "accumulate" else "write"
    if stmt.kind != "evaluate":
        out.append((written.array, written.indices, kind, stmt.inames, stmt.domain))
    # The right-hand side first, so that the order the rules see is the order
    # the source reads in; then the assignee's own subscripts and the guard.
    guard_domain = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
    guards = (
        tuple(stmt.path) if stmt.path else ((stmt.guard, guard_domain),)
    )
    for source, domain in (
        (stmt.expr, stmt.domain),
        (tuple(written.indices), stmt.domain),
        *guards,
    ):
        if source is None:
            continue
        for access in accesses_in(source, into_reductions=False):
            # The right-hand side's read of the accumulated cell is already
            # covered by the "acc" footprint; a read of another cell of the same
            # array is not, and dropping it would lose a dependence. The guard's
            # read of that same cell is kept even so: it happens over the
            # un-narrowed loop domain, which the "acc" footprint does not cover.
            if (
                source is stmt.expr
                and stmt.kind == "accumulate"
                and access.array == written.array
                and structural_value_key(access.indices)
                == structural_value_key(written.indices)
            ):
                continue
            out.append((access.array, access.indices, "read", stmt.inames, domain))
        for reduction in reductions_in(source):
            inames = (*stmt.inames, *reduction.inames)
            for access in accesses_in(reduction.body, into_reductions=False):
                out.append(
                    (access.array, access.indices, "read", inames, reduction.domain)
                )
    result = tuple(out)
    cache[key] = (stmt, result)
    return result


def reading_accesses(stmt: Stmt, term: Term) -> tuple[_Access, ...]:
    """The accesses of :func:`statement_accesses` that read, where they do.

    An update reads the cell it writes, so it is listed as ``"acc"`` over the
    statement's own domain. In ``t[0] = reduce_sum(t[0] * x[p] for p in Fin[n])``
    only the terms of the sum read ``t[0]``. They are listed as reads over the range
    of the sum, and there are none where it is empty, so the ``"acc"`` is no read.
    """
    return tuple(
        access
        for access in statement_accesses(stmt, term)
        if access[2] == "read"
        or (access[2] == "acc" and not _reads_only_in_reductions(stmt))
    )


def _reads_only_in_reductions(stmt: Stmt) -> bool:
    """Whether every read of the cell an update writes is in the body of a reduction."""
    from lanky.terms import structurally_equal

    from loopty.ir.trace import accesses_in, reductions_in

    written = stmt.assignee

    def reads(source: Any, *, into_reductions: bool) -> bool:
        return any(
            access.array == written.array
            and structurally_equal(access.indices, written.indices)
            for access in accesses_in(source, into_reductions=into_reductions)
        )

    if reads(stmt.expr, into_reductions=False):
        return False
    # The condition of a reduction can be read at more points than its body.
    if any(
        reads(reduction.clause, into_reductions=True)
        for reduction in reductions_in(stmt.expr)
        if reduction.clause is not None
    ):
        return False
    return reads(stmt.expr, into_reductions=True)


@dataclass(frozen=True)
class LayoutRead:
    """One read the layout of a ragged array makes, which the source never spells."""

    read: _Access
    part: str
    row: Any
    access: _Access | None = None
    loops: tuple[str, ...] = ()


def layout_reads(stmt: Stmt, term: Term) -> tuple[LayoutRead, ...]:
    """Every read the layout of a ragged array makes in ``stmt``, and why."""
    out: list[LayoutRead] = []
    for access in source_accesses(stmt, term):
        for read in _index_reads(term, access):
            out.append(LayoutRead(read, "start", read[1][0], access=access))
    out.extend(_bound_reads(stmt, term))
    out.extend(_length_reads(stmt, term))
    return tuple(out)


def _index_reads(term: Term, access: _Access) -> tuple[_Access, ...]:
    """The read of the offsets that one access makes through its flat index."""
    array, indices, _kind, inames, domain = access
    typ = term.array_types.get(array)
    if not isinstance(typ, ArrType):
        return ()
    axis = next((k for k, flag in enumerate(typ.ragged) if flag), None)
    if axis is None or axis == 0 or axis > len(indices):
        return ()
    counts = typ.axes[axis]
    if not isinstance(counts, VAR_TYPES):
        return ()
    offsets = term.offsets_of(counts.name)
    if offsets is None:
        return ()
    return ((offsets, (indices[axis - 1],), "read", inames, domain),)


def counts_families(term: Term) -> tuple[str, ...]:
    """The counts name of every ragged parameter, in signature order."""
    names: list[str] = []
    for _name, typ in term.params:
        if not isinstance(typ, ArrType):
            continue
        for size, ragged in zip(typ.axes, typ.ragged, strict=True):
            if ragged and isinstance(size, VAR_TYPES) and size.name not in names:
                names.append(size.name)
    return tuple(names)


def _counts_subscript(
    expr: Any, families: Collection[str], inames: Collection[str]
) -> tuple[str, str] | None:
    """``(counts, iname)`` if ``expr`` is ``cnt[r]`` for a counts array and iname."""
    if not isinstance(expr, SUBSCRIPT_TYPES):
        return None
    if not isinstance(expr.aggregate, VAR_TYPES):
        return None
    if expr.aggregate.name not in families:
        return None
    index = expr.index
    if isinstance(index, tuple):
        if len(index) != 1:
            return None
        index = index[0]
    if not isinstance(index, VAR_TYPES) or index.name not in inames:
        return None
    return (expr.aggregate.name, index.name)


def ragged_bound_params(term: Term) -> dict[str, tuple[str, str]]:
    """Domain parameters standing for a ragged bound: name -> ``(counts, iname)``."""
    families = counts_families(term)
    inames = {iname for stmt in term.stmts for iname in stmt.inames}
    out: dict[str, tuple[str, str]] = {}
    for counts in families:
        for stmt in term.stmts:
            for iname in stmt.inames:
                for param in count_param_names(counts, iname):
                    out.setdefault(param, (counts, iname))
    for symbol, expr in term.reflected:
        pair = _counts_subscript(expr, families, inames)
        if pair is not None:
            out.setdefault(symbol, pair)
    return out


def bounds_dimension(domain: isl.Set, position: int, param: int) -> bool:
    """Does parameter ``param`` bound set dimension ``position`` of ``domain``?"""
    found = False

    def visit_basic_set(basic_set: isl.BasicSet) -> None:
        nonlocal found
        for constraint in basic_set.get_constraints():
            if constraint.get_coefficient_val(isl.dim_type.set, position).is_zero():
                continue
            if not constraint.get_coefficient_val(
                isl.dim_type.param, param
            ).is_zero():
                found = True
                return

    domain.foreach_basic_set(visit_basic_set)
    return found


def loops_outside(domain: isl.Set, keep: int) -> isl.Set:
    """``domain`` over its first ``keep`` dimensions, whatever the loops inside do."""
    total = domain.dim(isl.dim_type.set)
    if keep >= total:
        return domain
    inner = total - keep
    dropped = domain.drop_constraints_involving_dims(
        isl.dim_type.set, keep, inner
    ).project_out(isl.dim_type.set, keep, inner)
    if dropped.is_bounded():
        # the same loops as loopty wrote them: the constraints of the outer
        # loops alone (loopty.ir.description)
        described = description_of(domain)
        if described is not None:
            describe(dropped, described.outside(keep))
        return dropped
    return domain.project_out(isl.dim_type.set, keep, inner)


def _bound_rows(term: Term) -> dict[str, tuple[str, Any]]:
    """Domain parameters that stand for the length of a row: name -> ``(counts, row)``.
    """
    families = counts_families(term)
    out: dict[str, tuple[str, Any]] = {
        param: (counts, prim.Variable(iname))
        for param, (counts, iname) in ragged_bound_params(term).items()
    }
    for symbol, expr in term.reflected:
        if symbol in out or not isinstance(expr, SUBSCRIPT_TYPES):
            continue
        if not isinstance(expr.aggregate, VAR_TYPES):
            continue
        if expr.aggregate.name not in families:
            continue
        index = expr.index
        if isinstance(index, tuple):
            if len(index) != 1:
                continue
            index = index[0]
        out[symbol] = (expr.aggregate.name, index)
    return out


def _bounded_domains(stmt: Stmt) -> list[tuple[isl.Set, tuple[str | None, ...], int]]:
    """The domains a ragged bound can occur in, with names and a first loop."""
    from loopty.ir.trace import reductions_in

    loops = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
    out: list[tuple[isl.Set, tuple[str | None, ...], int]] = [
        (loops, tuple(stmt.inames), 0)
    ]
    for source in (stmt.expr, tuple(stmt.assignee.indices), stmt.guard):
        if source is None:
            continue
        for reduction in reductions_in(source):
            summed = (
                reduction.domain
                if reduction.loop_domain is None
                else reduction.loop_domain
            )
            names: tuple[str | None, ...] = (*stmt.inames, *reduction.inames)
            n_dim = summed.dim(isl.dim_type.set)
            if len(names) != n_dim:
                lead = n_dim - len(reduction.inames)
                names = (*(None,) * max(lead, 0), *reduction.inames)[-n_dim:]
            out.append((summed, names, n_dim - len(reduction.inames)))
    return out


def _bound_reads(stmt: Stmt, term: Term) -> list[LayoutRead]:
    """The reads the bounds of the ragged loops of ``stmt`` make."""
    rows = _bound_rows(term)
    lowered = ragged_bound_params(term)
    params = dict(term.params)
    base = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
    per_row: dict[tuple[str, str], tuple[Any, list[str]]] = {}
    elsewhere: list[tuple[str, Any, tuple[str, ...], isl.Set, list[str]]] = []
    for domain, names, first in _bounded_domains(stmt):
        for param_position, param in enumerate(
            domain.get_var_names(isl.dim_type.param)
        ):
            row_of = rows.get(param)
            if row_of is None:
                continue
            bounded = [
                position
                for position in range(first, len(names))
                if bounds_dimension(domain, position, param_position)
            ]
            if not bounded:
                continue
            loops = [name for name in (names[k] for k in bounded) if name is not None]
            counts, row = row_of
            pair = lowered.get(param)
            if pair is not None and pair[1] in stmt.inames:
                _, seen = per_row.setdefault(pair, (row, []))
                seen.extend(name for name in loops if name not in seen)
                continue
            start = bounded[0]
            inames = tuple(name or f"i{k}" for k, name in enumerate(names[:start]))
            elsewhere.append(
                (counts, row, inames, loops_outside(domain, start), loops)
            )
    out: list[LayoutRead] = []
    for (counts, iname), (row, loops) in per_row.items():
        depth = stmt.inames.index(iname) + 1
        read_over = (tuple(stmt.inames[:depth]), loops_outside(base, depth))
        out.extend(_row_length_reads(term, params, counts, row, read_over, loops))
    for counts, row, inames, domain, loops in elsewhere:
        out.extend(
            _row_length_reads(term, params, counts, row, (inames, domain), loops)
        )
    from loopty.ir.trace import accesses_in

    for site in direct_bounds(stmt, term):
        for access in accesses_in(site.value):
            read = (access.array, access.indices, "read", site.inames, site.domain)
            row = access.indices[0] if len(access.indices) == 1 else access.indices
            out.append(LayoutRead(read, "extent", row, loops=site.loops))
    return out


@dataclass(frozen=True)
class DirectBound:
    """A data bound, its value, and the outer loops in which it is read."""

    name: str
    value: Any
    inames: tuple[str, ...]
    domain: isl.Set
    loops: tuple[str, ...]
    guard: Any


def direct_bounds(stmt: Stmt, term: Term) -> list[DirectBound]:
    """Reflected accesses in explicit Fin bounds, at the entry to their loop."""
    expressions = term.explicit_data_bounds
    if not expressions:
        return []
    out = []
    for domain, names, first in _bounded_domains(stmt):
        for position, name in enumerate(domain.get_var_names(isl.dim_type.param)):
            if name not in expressions:
                continue
            bounded = [
                k for k in range(first, len(names))
                if bounds_dimension(domain, k, position)
            ]
            described = description_of(domain)
            axes = (
                [axis for selector, axis in described.fibers
                 if selector == name and first <= axis < len(names)]
                if described is not None else []
            )
            bounded = sorted(set(bounded).union(axes))
            if not bounded:
                continue
            start = bounded[0]
            inames = tuple(n for n in names[:start] if n is not None)
            guard = stmt.guard if start >= len(stmt.inames) else None
            outer = loops_outside(domain, start)
            if axes:
                # The selector is read before the conditions on its value are
                # known, even when no iteration of this row will run.
                before = description_of(outer)
                outer = outer.drop_constraints_involving_dims(
                    isl.dim_type.param, position, 1
                )
                if before is not None:
                    describe(outer, before.without_selector(name))
            if guard is not None and len(inames) == len(stmt.inames):
                outer = outer.intersect(stmt.domain.align_params(outer.get_space()))
            out.append(DirectBound(
                name, expressions[name], inames, outer,
                tuple(n for k in bounded if (n := names[k]) is not None), guard,
            ))
    return out


def _row_length_reads(
    term: Term,
    params: Mapping[str, Any],
    counts: str,
    row: Any,
    read_over: tuple[tuple[str, ...], isl.Set],
    loops: Sequence[str],
    *,
    logical: bool = False,
) -> list[LayoutRead]:
    """The reads computing the length of row ``row``, over ``read_over``."""
    from loopty.ir.trace import accesses_in

    inames, domain = read_over
    bounded = tuple(loops)
    if isinstance(params.get(counts), ArrType):
        out = [
            LayoutRead(
                (counts, (row,), "read", inames, domain), "length", row, loops=bounded
            )
        ]
        for access in accesses_in(row):
            if isinstance(params.get(access.array), ArrType):
                read = (access.array, access.indices, "read", inames, domain)
                out.append(LayoutRead(read, "row", row, loops=bounded))
        return out
    offsets = term.offsets_of(counts)
    if offsets is None:
        if not logical:
            return []
        read = (counts, (row,), "read", inames, domain)
        return [LayoutRead(read, "length", row, loops=bounded)]
    return [
        LayoutRead(
            (offsets, (index,), "read", inames, domain), part, row, loops=bounded
        )
        for part, index in (("start", row), ("end", row + 1))
    ]


def _with_layout_reads(stmt: Stmt, term: Term) -> list[_Access]:
    """The source's accesses, each ragged one followed by its offsets read, and then the
    reads the ragged loops' bounds make."""
    from lanky.terms import structurally_equal

    out: list[_Access] = []

    def add(read: _Access) -> None:
        if not any(
            seen[0] == read[0]
            and seen[2] == read[2]
            and seen[3] == read[3]
            and seen[4] is read[4]
            and structurally_equal(seen[1], read[1])
            for seen in out
        ):
            out.append(read)

    for access in source_accesses(stmt, term):
        out.append(access)
        for read in _index_reads(term, access):
            add(read)
    for layout in (*_bound_reads(stmt, term), *_length_reads(stmt, term)):
        add(layout.read)
    return out


def _length_reads(
    stmt: Stmt, term: Term, *, logical: bool = False
) -> list[LayoutRead]:
    """The reads a row's length makes where the body reads it as a value."""
    lengths = term.lengths_read
    if not lengths:
        return []
    from loopty.ir.trace import accesses_in, reductions_in

    rows = _bound_rows(term)
    params = dict(term.params)
    guard_domain = stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
    guards = tuple(stmt.path) if stmt.path else ((stmt.guard, guard_domain),)
    out: list[LayoutRead] = []
    for source, domain in (
        (stmt.expr, stmt.domain),
        (tuple(stmt.assignee.indices), stmt.domain),
        *guards,
    ):
        if source is None:
            continue
        sites = [(tuple(stmt.inames), domain, _lengths_in(source, lengths))]
        for reduction in reductions_in(source):
            sites.append((
                (*stmt.inames, *reduction.inames),
                reduction.domain,
                _lengths_in(reduction.body, lengths),
            ))
        for inames, at, named in sites:
            for name in named:
                counts, row = rows[name]
                for layout in _row_length_reads(
                    term, params, counts, row, (inames, at), (), logical=logical
                ):
                    part = "size-row" if layout.part == "row" else "size"
                    out.append(replace(layout, part=part))
                if isinstance(params.get(counts), ArrType):
                    continue  # the counts' reads list the row's own
                for access in accesses_in(row):
                    if isinstance(params.get(access.array), ArrType):
                        read = (access.array, access.indices, "read", inames, at)
                        out.append(LayoutRead(read, "size-row", row))
    return out


def implicit_rows(term: Term) -> dict[str, ArrType]:
    """The rows of each family whose offsets the kernel does not declare."""
    from lanky.prelude import Nat

    params = dict(term.params)
    out: dict[str, ArrType] = {}
    for _name, typ in term.params:
        if not isinstance(typ, ArrType) or typ.domain is not None:
            continue
        if len(typ.axes) < 2 or not typ.ragged[1]:
            continue
        family = typ.axes[1]
        if not isinstance(family, VAR_TYPES) or family.name in out:
            continue
        if family.name in params or term.offsets_of(family.name) is not None:
            continue
        out[family.name] = ArrType(axes=(typ.axes[0],), dtype=Nat, ragged=(False,))
    return out


def row_selections(stmt: Stmt, term: Term) -> tuple[LayoutRead, ...]:
    """The rows ``stmt`` takes the length of through offsets nobody declares."""
    implicit = implicit_rows(term)
    if not implicit:
        return ()
    return tuple(
        replace(layout, part="rows")
        for layout in _length_reads(stmt, term, logical=True)
        if layout.part == "size" and layout.read[0] in implicit
    )


def _lengths_in(expr: Any, lengths: Collection[str]) -> list[str]:
    """The row lengths ``expr`` reads as values, outside any sum in it."""
    out: list[str] = []

    def walk(node: Any) -> None:
        if isinstance(node, Reduction):
            return
        if isinstance(node, VAR_TYPES):
            if node.name in lengths and node.name not in out:
                out.append(node.name)
            return
        if isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                walk(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                walk(item)

    walk(expr)
    return out


# }}}


@functools.lru_cache(maxsize=512)
def _lift(n_inames: int, n_prefix: int) -> isl.Map:
    """``{ [i0, i1, i2] -> [i0, i1] }``: a statement's instance to a loop prefix."""
    space = _alloc_map_space(
        isl.DEFAULT_CONTEXT,
        (),
        [f"i{k}" for k in range(n_inames)],
        [f"i{k}" for k in range(n_prefix)],
    )
    ls = isl.LocalSpace.from_space(space)
    bmap = isl.BasicMap.universe(space)
    dt_in, dt_out = isl.dim_type.in_, isl.dim_type.out
    for k in range(n_prefix):
        bmap = bmap.add_constraint(
            isl.Constraint.equality_alloc(ls)
            .set_coefficient_val(dt_out, k, 1)
            .set_coefficient_val(dt_in, k, -1)
        )
    return isl.Map.from_basic_map(bmap)


def fiber_parameters(term: Term, domain: isl.Set) -> tuple[str, ...]:
    """Parameters whose selected row may differ at a different instance."""
    lengths = term.lengths_read
    return tuple(
        name for name, value in term.reflected
        if (isinstance(value, FiberSelector) or name in lengths)
        and domain.find_dim_by_name(isl.dim_type.param, name) >= 0
    )


def independent_fibers(term: Term, domain: isl.Set) -> isl.Set:
    """Allow a distinct selector for each instance in a dependence comparison."""
    for name in fiber_parameters(term, domain):
        position = domain.find_dim_by_name(isl.dim_type.param, name)
        domain = domain.project_out(isl.dim_type.param, position, 1)
    return domain


def footprints(term: Term) -> tuple[Footprint, ...]:
    """Every read, write and accumulation of every statement in ``term``."""
    cached = term.__dict__.get("_flow_footprints")
    if cached is not None:
        return cached
    depth = instance_space_depth(term)
    out: list[Footprint] = []
    for index, stmt in enumerate(term.stmts):
        pad = _align(pad_map(len(stmt.inames), index, depth), stmt.domain.get_space())
        into_instances = pad.reverse()
        for array, indices, kind, inames, domain in statement_accesses(stmt, term):
            domain = independent_fibers(term, domain)

            def padded(at: Sequence[Any]) -> isl.Map:
                relation = access_relation(inames, domain, at)
                extra = len(inames) - len(stmt.inames)
                if extra > 0:
                    relation = relation.project_out(
                        isl.dim_type.in_, len(stmt.inames), extra
                    )
                elif extra < 0:
                    lift = _lift(len(stmt.inames), len(inames))
                    lift = _align(lift, relation.get_space())
                    relation = lift.apply_range(_align(relation, lift.get_space()))
                relation = _align(relation, into_instances.get_space())
                return into_instances.apply_range(relation)

            sources, at = index_coordinates(indices, term.distinct_inputs, inames)
            scope_vars = tuple(prim.Variable(name) for name in term.scope_of(array))
            logical_indices = (*scope_vars, *indices) if scope_vars else indices
            logical_at = (*scope_vars, *at) if scope_vars else at
            input_cells = padded(logical_at) if sources else None
            out.append(
                Footprint(
                    stmt.id,
                    index,
                    array,
                    kind,
                    padded(logical_indices),
                    sources,
                    input_cells,
                )
            )
    result = tuple(out)
    term.__dict__["_flow_footprints"] = result
    return result


# }}}


# {{{ definedness


@dataclass(frozen=True)
class Definedness:
    """Whether the cells some statements read of an array are cells others store."""

    ok: bool | None
    witness: tuple[int, ...] | None = None
    parameters: tuple[tuple[str, int], ...] = ()
    reader: str = ""
    detail: str = ""
    read: Any = None
    stored: Any = None
    zeros: Any = None


def definedness(
    term: Term,
    array: str,
    writers: Sequence[Stmt],
    readers: Sequence[Stmt],
    own: Sequence[Stmt] = (),
    zeros: Sequence[Stmt] = (),
) -> Definedness:
    """Are the cells of ``array`` that ``readers`` read cells ``writers`` store?"""
    from lanky.terms import Comparison, Subscript, Var, render

    from loopty.ir.domain import dimension_names
    from loopty.ir.handles import statement_names

    named = statement_names(term)
    arrtype = term.array_types[array]
    scope = term.scope_of(array)
    scope_vars = tuple(prim.Variable(iname) for iname in scope)
    # one name per axis, the axes of a domain's points included, none a size
    avoid = _names_in(arrtype.shape_terms)
    names = dimension_names(len(scope) + arrtype.ndim, avoid)
    if scope:
        base_cells = cell_set(arrtype, names=names[len(scope) :])
        universe = base_cells.insert_dims(isl.dim_type.set, 0, len(scope))
        for k, dim in enumerate(names[: len(scope)]):
            universe = universe.set_dim_name(isl.dim_type.set, k, dim)
    else:
        universe = cell_set(arrtype, names=names)
    #: What cannot be listed, in words: every read, and every write.
    unlisted_reads: dict[str, list[str]] = {}
    unlisted_writes: list[str] = []
    #: The statements whose stores cannot be listed.
    blind: list[str] = []
    flags = {
        render(Comparison(Subscript(Var(flag), 0), "==", 0)) for flag, _ in term.checks
    }

    def unstated(stmt: Stmt) -> list[str]:
        """The conjuncts of the statement's guard isl cannot state, but flags."""
        return [
            conjunct for conjunct, _ in stmt.unnarrowed if conjunct not in flags
        ]

    def unlisted(stmt: Stmt, writing: bool, why: str) -> None:
        if writing:
            unlisted_writes.append(why)
            if stmt.id not in blind:
                blind.append(stmt.id)
        else:
            unlisted_reads.setdefault(stmt.id, []).append(why)

    def cells(stmt: Stmt, kinds: tuple[str, ...], writing: bool) -> isl.Set | None:
        out: isl.Set | None = None
        for name, indices, kind, inames, domain in statement_accesses(stmt, term):
            if name != array or kind not in kinds:
                continue
            try:
                for index in indices:
                    expr_text(index, None, None)
            except NonAffine:
                shown = ", ".join(str(index) for index in indices)
                unlisted(
                    stmt,
                    writing,
                    f"{named(stmt.id)} {'stores' if writing else 'reads'} "
                    f"{array}[{shown}], whose index is not affine",
                )
                if writing:
                    continue
            if fiber_parameters(term, domain):
                unlisted(
                    stmt, writing, f"{named(stmt.id)} selects a row at each instance"
                )
                if writing:
                    continue
                domain = independent_fibers(term, domain)
            guard = unstated(stmt)
            if guard:
                unlisted(
                    stmt,
                    writing,
                    f"{named(stmt.id)} {'stores' if writing else 'reads'} {array} "
                    f"under a guard isl cannot state ({', '.join(guard)})",
                )
                if writing:
                    continue
            logical = (*scope_vars, *indices) if scope_vars else indices
            reached = access_relation(inames, domain, logical).range()
            for k, dim in enumerate(names):
                reached = reached.set_dim_name(isl.dim_type.set, k, dim)
            reached = _align(reached, universe.get_space())
            reached = reached.intersect(_align(universe, reached.get_space()))
            out = reached if out is None else _union(out, reached)
        return out

    def stores(stmts: Sequence[Stmt]) -> isl.Set:
        out = universe.subtract(universe)
        for stmt in stmts:
            found = cells(stmt, ("write", "acc"), writing=True)
            if found is not None:
                out = _union(out, found)
        return out

    stored = stores(writers)
    who = named.listed(stmt.id for stmt in writers)
    # What the readers' own call stores, which may come before a read: no
    # witness of a cell nothing stored. One of them that cannot be listed
    # leaves every cell outside the stored ones unknown.
    theirs = stores(own)
    zeroed = stores(zeros)
    mine = named.listed((other.id for other in own), "or")
    read = universe.subtract(universe)
    seen: list[tuple[Stmt, isl.Set]] = []
    for stmt in readers:
        found = cells(stmt, ("read", "acc"), writing=False)
        if found is None:
            continue
        read = _union(read, found)
        outside = found.subtract(_align(stored, found.get_space()))
        if outside.is_empty():
            continue
        # Given the zeros, a cell outside the stored ones is a zero or what a
        # write isl cannot list stored, both defined, and only a read listed
        # wider than it is made leaves the cells it reads them at unknown.
        unknown = (
            unlisted_reads.get(stmt.id, [])
            if zeros
            else [
                *(why for whys in unlisted_reads.values() for why in whys),
                *unlisted_writes,
            ]
        )
        if unknown:
            return Definedness(None, detail="; ".join(dict.fromkeys(unknown)))
        unstored = outside.subtract(_align(theirs, outside.get_space()))
        if zeros:
            unstored = unstored.subtract(_align(zeroed, unstored.get_space()))
            if unstored.is_empty():
                seen.append((stmt, outside))
                continue
            if unlisted_writes:
                return Definedness(
                    None, detail="; ".join(dict.fromkeys(unlisted_writes))
                )
        elif unstored.is_empty():
            return Definedness(
                None,
                detail=(
                    f"{named(stmt.id)} reads cells of {array} that {who} does not "
                    f"store and that {mine} stores, before the read or after it, which "
                    "is not asked"
                ),
            )
        witness, parameters = _sampled(unstored)
        at = ", ".join(f"{name}={value}" for name, value in parameters)
        cell = ", ".join(str(value) for value in witness)
        return Definedness(
            False,
            witness=witness,
            parameters=parameters,
            reader=stmt.id,
            detail=(
                f"{named(stmt.id)} reads {array}[{cell}], which {who} does not store"
                + (f", nor {mine}" if own else "")
                + (f", nor the zeros {array} was made with" if zeros else "")
                + (f" (at {at})" if at else "")
            ),
        )
    if seen:
        parts: list[str] = []
        for stmt, outside in seen:
            certain = outside.subtract(_align(theirs, outside.get_space()))
            maybe = outside.intersect(_align(theirs, outside.get_space()))
            if not certain.is_empty():
                parts.append(
                    f"{named(stmt.id)} reads the zeros at "
                    f"{cells_text(certain, array, universe)}"
                    + (
                        f", unless {named.listed(blind, 'or')} stored them, which isl "
                        "cannot list"
                        if blind
                        else ""
                    )
                )
            if not maybe.is_empty():
                first = named.listed([*blind, *(o.id for o in own)], "or")
                parts.append(
                    f"{named(stmt.id)} reads {cells_text(maybe, array, universe)}, the "
                    f"zeros there unless {first} stored them before the read, "
                    "which is not asked"
                )
        found_zeros = universe.subtract(universe)
        for _stmt, outside in seen:
            found_zeros = _union(found_zeros, outside)
        return Definedness(
            True,
            detail="; ".join(parts),
            read=read.coalesce(),
            stored=_union(_align(stored, read.get_space()), zeroed).coalesce(),
            zeros=found_zeros.coalesce(),
        )
    return Definedness(
        True,
        detail=f"every cell of {array} read is one {who} stores",
        read=read.coalesce(),
        stored=_align(stored, read.get_space()).coalesce(),
    )


def _union(first: isl.Set, second: isl.Set) -> isl.Set:
    """The union of two sets of cells, over the parameters of both."""
    return _align(first, second.get_space()).union(_align(second, first.get_space()))


def _sampled(cells: isl.Set) -> tuple[tuple[int, ...], tuple[tuple[str, int], ...]]:
    """One cell of a non-empty set, and the sizes it is one at, sampled once."""
    point = cells.sample_point()
    witness = tuple(
        point.get_coordinate_val(isl.dim_type.set, k).to_python()
        for k in range(cells.dim(isl.dim_type.set))
    )
    parameters = tuple(
        (
            cells.get_dim_name(isl.dim_type.param, k),
            point.get_coordinate_val(isl.dim_type.param, k).to_python(),
        )
        for k in range(cells.dim(isl.dim_type.param))
    )
    return witness, parameters


def cells_text(cells: isl.Set, array: str, within: isl.Set | None = None) -> str:
    """The cells of ``array`` in ``cells``, in words: ``f[0] and f[n - 1]``."""
    pieces = cells.coalesce().get_basic_sets()
    rendered = [_piece_text(piece, array) for piece in pieces]
    if not pieces or any(text is None for text in rendered):
        return f"the cells {cells} of {array}"
    shown = [text for text in rendered if text is not None]
    drop = False
    if within is not None:
        loose = cells.subtract(cells)
        for _cell, _when, piece in shown:
            loose = _union(loose, isl.Set.from_basic_set(piece))
        loose = loose.intersect(_align(within, loose.get_space()))
        drop = bool(loose.is_equal(_align(cells, loose.get_space())))
    texts = [
        cell + ("" if drop or not when else f" when {', '.join(when)}")
        for cell, when, _piece in shown
    ]
    if len(texts) == 1:
        return texts[0]
    if all(" for " not in text and " when " not in text for text in texts):
        return ", ".join(texts[:-1]) + f" and {texts[-1]}"
    return "; ".join(texts)


def _piece_text(
    piece: isl.BasicSet, array: str
) -> tuple[str, list[str], isl.BasicSet] | None:
    """One piece of :func:`cells_text`: the cells, the conditions on the sizes
    alone, and the piece without those, or ``None`` where isl needs a quotient."""
    if piece.dim(isl.dim_type.div):
        return None
    dims = [
        piece.get_dim_name(isl.dim_type.set, k)
        for k in range(piece.dim(isl.dim_type.set))
    ]
    params = [
        piece.get_dim_name(isl.dim_type.param, k)
        for k in range(piece.dim(isl.dim_type.param))
    ]
    fixed: dict[int, str] = {}
    ranges: list[tuple[list[tuple[str, int]], list[tuple[str, int]], int, bool]] = []
    when: list[str] = []
    loose = isl.BasicSet.universe(piece.get_space())
    for constraint in piece.get_constraints():
        on = [
            (
                dims[k],
                int(constraint.get_coefficient_val(isl.dim_type.set, k).to_python()),
            )
            for k in range(len(dims))
        ]
        on = [(name, coefficient) for name, coefficient in on if coefficient]
        by = [
            (
                params[k],
                int(constraint.get_coefficient_val(isl.dim_type.param, k).to_python()),
            )
            for k in range(len(params))
        ]
        by = [(name, coefficient) for name, coefficient in by if coefficient]
        constant = int(constraint.get_constant_val().to_python())
        equality = bool(constraint.is_equality())
        if not on and not by:
            if constant < 0 or (equality and constant):
                return None
            continue
        if not on:
            when.append(_constraint_text(by, [], constant, equality))
            continue
        loose = loose.add_constraint(constraint)
        if equality and len(on) == 1 and abs(on[0][1]) == 1:
            k = dims.index(on[0][0])
            if k not in fixed:
                sign = on[0][1]
                fixed[k] = _affine_text(
                    [(name, -sign * value) for name, value in by], -sign * constant
                )
                continue
        ranges.append((on, by, constant, equality))
    for on, _by, _constant, _equality in ranges:
        if any(dims.index(name) in fixed for name, _ in on):
            return None
    cell = f"{array}[{', '.join(fixed.get(k, dim) for k, dim in enumerate(dims))}]"
    if ranges:
        cell += " for " + ", ".join(_ranges_text(ranges))
    return cell, when, loose


def _ranges_text(
    ranges: Sequence[tuple[list[tuple[str, int]], list[tuple[str, int]], int, bool]],
) -> list[str]:
    """The constraints of a piece on its dimensions, a lower and an upper
    bound of one expression written as one range (``2 <= a0 <= n - 1``)."""
    bounds: dict[tuple, list[list[str]]] = {}
    texts: list[str] = []
    for on, by, constant, equality in ranges:
        if equality:
            texts.append(_constraint_text(on, by, constant, True))
            continue
        sign = 1 if on[0][1] > 0 else -1
        key = tuple((name, sign * value) for name, value in on)
        rest = _affine_text(
            [(name, -sign * value) for name, value in by], -sign * constant
        )
        lower, upper = bounds.setdefault(key, [[], []])
        # sign * (on + by + constant) >= 0 when sign is 1, and <= 0 otherwise.
        (lower if sign > 0 else upper).append(rest)
    for key, (lower, upper) in bounds.items():
        middle = _affine_text(list(key), 0)
        if len(lower) == 1 and len(upper) == 1:
            texts.append(f"{lower[0]} <= {middle} <= {upper[0]}")
            continue
        texts.extend(f"{middle} >= {bound}" for bound in lower)
        texts.extend(f"{middle} <= {bound}" for bound in upper)
    return texts


def _constraint_text(
    on: Sequence[tuple[str, int]],
    by: Sequence[tuple[str, int]],
    constant: int,
    equality: bool,
) -> str:
    """``on + by + constant >= 0`` (or ``= 0``), ``on`` on the left with its
    first coefficient positive: ``a0 <= n - 1``; with no ``on``, ``by`` is
    on the left: ``n >= 3``."""
    left_terms = list(on) if on else list(by)
    right_terms = list(by) if on else []
    sign = 1 if left_terms[0][1] > 0 else -1
    left = _affine_text([(name, sign * value) for name, value in left_terms], 0)
    right = _affine_text(
        [(name, -sign * value) for name, value in right_terms], -sign * constant
    )
    relation = "=" if equality else (">=" if sign > 0 else "<=")
    return f"{left} {relation} {right}"


def _affine_text(terms: Sequence[tuple[str, int]], constant: int) -> str:
    """``n - 1``, ``2*a0``, ``0``: an affine expression as loopty prints one."""
    parts: list[str] = []
    for name, value in terms:
        if not value:
            continue
        body = name if abs(value) == 1 else f"{abs(value)}*{name}"
        if not parts:
            parts.append(body if value > 0 else f"-{body}")
        else:
            parts.append(f"+ {body}" if value > 0 else f"- {body}")
    if not parts:
        return str(constant)
    if constant:
        parts.append(f"+ {constant}" if constant > 0 else f"- {-constant}")
    return " ".join(parts)


# }}}


# {{{ order and dependences


def schedule_of(term: Term) -> isl.Map:
    """The source schedule: instance -> logical time, as a 2d+1 vector."""
    cached = term.__dict__.get("_flow_schedule_of")
    if cached is not None:
        return cached
    depth = instance_space_depth(term)
    union: isl.Map | None = None
    for index, stmt in enumerate(term.stmts):
        order = tuple(stmt.order) if stmt.order else (0,) * (len(stmt.inames) + 1)
        piece = _schedule_piece_map(depth, len(stmt.inames), order)
        instances = independent_fibers(term, instance_domain(stmt, index, depth))
        piece = piece.intersect_domain(_align(instances, piece.get_space()))
        if union is None:
            union = piece
        else:
            union = union.union(_align(piece, union.get_space()))
    if union is None:
        dims_str = ", ".join(_instance_dims(0))
        nothing = isl.Set(f"{{ [{dims_str}] : 1 = 0 }}")
        union = isl.Map(f"{{ [{dims_str}] -> [0] }}").intersect_domain(nothing)
    term.__dict__["_flow_schedule_of"] = union
    return union


def program_order(term: Term) -> isl.Map:
    """Pairs of instances that the source order runs one strictly before the other."""
    cached = term.__dict__.get("_flow_program_order")
    if cached is not None:
        return cached
    schedule = schedule_of(term).coalesce()
    lex = isl.Map.lex_lt(schedule.get_space().range())
    result = schedule.apply_range(_align(lex, schedule.get_space())).apply_range(
        schedule.reverse()
    )
    term.__dict__["_flow_program_order"] = result
    return result


def _access_families(
    accesses: tuple[Footprint, ...], updates: Mapping[str, str]
) -> list[Footprint]:
    """Merge accesses that use the same collision rule in dependences()."""
    groups: dict[tuple, list[Footprint]] = {}
    for access in accesses:
        key = (
            access.array,
            access.kind,
            access.index_arrays,
            updates.get(access.stmt) if access.kind == "acc" else None,
        )
        groups.setdefault(key, []).append(access)
    result = []
    for group in groups.values():
        head = group[0]
        if len(group) == 1:
            result.append(head)
            continue
        relation = head.relation
        inputs = head.input_cells
        for other in group[1:]:
            relation = relation.union(other.relation)
            if inputs is not None:
                assert other.input_cells is not None
                inputs = inputs.union(other.input_cells)
        result.append(
            replace(
                head,
                relation=relation.coalesce(),
                input_cells=inputs.coalesce() if inputs is not None else None,
            )
        )
    return result


def dependences(term: Term) -> isl.Map:
    """The dependence relation of ``term``, defined from its footprints."""
    cached = term.__dict__.get("_flow_dependences")
    if cached is not None:
        return cached
    before = program_order(term)
    updates = {
        stmt.id: op
        for stmt in term.stmts
        if (op := commuting_op(stmt, term)) is not None
    }
    prints = _access_families(footprints(term), updates)
    deps: isl.Map | None = None
    for first in prints:
        for second in prints:
            if first.array != second.array:
                continue
            if not (first.touches_memory or second.touches_memory):
                continue
            if (
                first.kind == second.kind == "acc"
                and (first_op := updates.get(first.stmt)) is not None
                and updates.get(second.stmt) == first_op
            ):
                continue
            shared = first.sharing(second)
            pairs = shared.intersect(_align(before, shared.get_space()))
            if pairs.is_empty():
                continue
            if deps is None:
                deps = pairs
            else:
                deps = deps.union(_align(pairs, deps.get_space()))
    if deps is None:
        empty = before.copy()
        deps = empty.subtract(empty)
    term.__dict__["_flow_dependences"] = deps
    return deps


# }}}
