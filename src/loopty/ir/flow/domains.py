"""ISL expression formatting, domain/cell sets, and padded instance spaces."""

from __future__ import annotations

import functools
import re
from collections.abc import (
    Collection,
    Mapping,
    Sequence,
)
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.terms import Extremum

from loopty.ir.description import (
    Description,
    Disjunct,
    describe,
    variables_in,
)
from loopty.ir.expr import (
    ADD_TYPES,
    COMPARISON_TYPES,
    FLOORDIV_TYPES,
    LOGICAL_AND_TYPES,
    PRODUCT_TYPES,
    REMAINDER_TYPES,
    VAR_TYPES,
)
from loopty.ir.idx import Reflections
from loopty.ir.names import check_names
from loopty.ir.term import (
    ArrType,
    FiberSelector,
    Stmt,
    Term,
)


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


def extent_constraints(term: Term) -> tuple[tuple[Any, str, frozenset[str]], ...]:
    """Non-negativity constraints for declared parameter array extents.

    Returns ``(expr, isl_text, free_names)`` tuples. Every non-ragged parameter
    array axis ``Fin[e]`` must have ``e >= 0`` on every valid invocation (e.g.
    ``Fin[n - K]`` constrains ``n - K >= 0`` so ISL counterexamples never
    exhibit negative-length arrays).
    """
    cached = term.__dict__.get("_flow_extent_constraints")
    if cached is not None:
        return cached
    sizes = size_names(term)
    reflected_names = frozenset(name for name, _expr in term.reflected)
    seen: set[str] = set()
    out: list[tuple[Any, str, frozenset[str]]] = []
    for _name, typ in term.params:
        if not isinstance(typ, ArrType):
            continue
        for size, ragged in zip(typ.axes, typ.ragged, strict=True):
            if ragged or isinstance(size, int):
                continue
            if isinstance(size, VAR_TYPES) and size.name in sizes:
                continue
            try:
                text = expr_text(size, None, None)
            except (NonAffine, ValueError):
                continue
            if text in seen:
                continue
            fnames = _free_names_frozen(text)
            if not fnames or (fnames & reflected_names):
                continue
            if any(is_isl_keyword(nm) for nm in fnames):
                continue
            seen.add(text)
            out.append((size, text, fnames))
    result = tuple(out)
    term.__dict__["_flow_extent_constraints"] = result
    return result


def assume_extents(obj: Any, term: Term) -> Any:
    """Constrain ``obj``'s parameters so every declared array extent is ``>= 0``."""
    constraints = extent_constraints(term)
    if not constraints:
        return obj
    present = tuple(obj.get_var_names(isl.dim_type.param))
    if not present:
        return obj
    present_set = frozenset(present)
    texts = [
        text
        for _expr, text, fnames in constraints
        if fnames <= present_set
    ]
    if not texts:
        return obj
    ctx = obj.get_ctx()
    cond = " and ".join(f"({t}) >= 0" for t in texts)
    param_set = isl.Set.read_from_str(
        ctx, f"[{', '.join(present)}] -> {{ : {cond} }}"
    )
    return obj.intersect_params(param_set)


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
