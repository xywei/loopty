"""Footprints and the dependence relation.

The type of a statement is its domain (an isl set) plus three isl maps from
statement instances to array cells: ``reads``, ``writes`` and ``accs``
(accumulations). Dependences are not declared, they are *defined* from the
footprints: two instances depend on each other when they touch the same cell,
at least one of them writes it, and the source order runs one before the other.
isl's own flow analysis is a faster way to get the same relation, but it is a
hint; keeping the definition here in one place is what lets a certifier recheck
a schedule against the definition rather than against a cached answer.

Three modelling decisions live in this module.

*The instance space is padded and statement-tagged.* Every statement instance is
a point ``[s, d0, ..., d_{D-1}]`` where ``s`` is the statement's index in source
order, ``d_k`` is its ``k``-th enclosing iname, and the dimensions past its own
depth are pinned to zero. Statements therefore all live in one isl space, so a
dependence relation and a schedule are plain :class:`islpy.Map` objects rather
than union maps, and the oracle's ``is_monotone`` can take them unchanged. The
price is that a witness is a padded tuple, which
:func:`loopty.typing.render_instance` turns back into an instance of a
statement, ``y[r] += ... (spmv.py:114) at r=2, j=0``.

*Time is the 2d+1 vector.* The source schedule maps an instance to
``[p0, d0, p1, d1, ..., pD]``, alternating the position of the enclosing block
in its parent with the iname at that level. Two statements in the same loop nest
are then correctly interleaved, and statements in sequence are correctly
ordered, which a schedule of the form "statement index first" would get wrong.

*Ragged bounds become reflected parameters.* The domain of a loop over
``val.dom[r]`` is ``{[r, j] : 0 <= r < n and 0 <= j < cnt[r]}``, and ``cnt[r]``
is an array read, which Presburger arithmetic cannot express. It is reflected as
a fresh isl parameter named after the term (``nl_cnt_r``, the convention
:func:`loopty.idx.to_set` already uses), so the domain becomes
``[n, nl_cnt_r] -> {[r, j] : 0 <= r < n and 0 <= j < nl_cnt_r}``. isl answers
its questions for *every* value of a parameter, so a subset or emptiness verdict
proved this way is a proof schema over all counts, which is exactly the
per-generic-row statement wanted, and it is sound because it can only widen.
The parameter does not hide the array it comes from: the read of ``cnt[r]`` that
computes it is an access of the statement like any other
(:func:`layout_reads`), so a statement that writes the counts is ordered
against the rows they bound.

The allocation of those names is a table and not a function of the term, because
the readable spelling is not injective: ``cnt[r]`` and ``cnt*r`` both read
``nl_cnt_r``, and a kernel is free to declare a size of that name. One
:class:`loopty.idx.Reflections` per term keys the parameter on the *term* and
suffixes the name when it is taken, so two different bounds are never silently
asserted equal, and it is shared by every set built about that term, so the
statement domain, the reduction domain and the cell set of an in-bounds
obligation all call ``cnt[r]`` by the same parameter. The table travels on
:attr:`loopty.term.Term.reflected`.

The limit of that choice is worth stating, and is stated again in the README's
status list, because it is the one place where loopty knows less than a reader
might assume. Because the parameter is named after the *term*, ``cnt[r]`` and
``cnt[r + 1]`` are unrelated parameters: nothing here knows that counts are
non-negative, that they sum to the offsets, or that ``off`` is monotone.

The visible consequence is the flat CSR layout. An access written against flat
storage, ``val[off[r] + j]``, is not quasi-affine (``off[r]`` is an array read)
and its element type does not bound it either, so :mod:`loopty.typing` states
the obligation and reports it **ASSUMED**, with the reason in its provenance.
It is not ``DECIDED`` in the kernel's own ledger, and it must not be:
deciding it needs the scan kernel's postcondition as a hypothesis, and the
kernel alone has none. Widening the reflected parameter until isl could answer
would turn "unknown" into "proved", which is the one failure mode a ledger
exists to prevent. The ragged form, ``val[r, j]`` over ``0 <= j < cnt[r]``,
*is* decided, because raggedness is in the type there rather than in the
arithmetic; that is the form the demos and the tracer use.

A program has the hypothesis. Where the kernel is called after the scan, the
scan's postcondition holds, and :mod:`loopty.hypotheses` asks isl the
question with every cell it reads as a parameter of its own, ``off[r]``,
``off[r + 1]`` and ``cnt[r]``, and the recurrence instantiated at them, which
is an affine constraint between those parameters:
:func:`loopty.typing.scoped_in_bounds_facts` decides the flat access there,
as a fact of the program's resting on the postcondition.

Within one kernel, the formulation that keeps those relations, ``off[r] <= a
< off[r + 1]`` with the offsets constrained by the scan recurrence, is not
needed for in-bounds or disjointness on the ragged form, which is all the
typing rules of a kernel ask for, as long as the kernel leaves its layout as
the contract checked it. One that writes its counts or its offsets can move a
row out of the buffer or onto another, and the ragged form's facts about it
rest on a layout fact (:func:`loopty.typing.layout_facts`). That fact is
decided for an offset written back as the counts lay it out, and for one
written as a value of the loop variables and the sizes, which isl can compare
with the one start every count vector agrees on, ``off[0] = 0``. Any other
write is asked in the monotone-offsets formulation, by induction over the
run: the offsets nondecreasing by the counts and inside the buffer, which the
contract checks on entry, are hypotheses about the cells a write reads, and
isl decides whether the write keeps them (#103). A write that keeps every row
inside the buffer and apart in that order is decided; one isl cannot show
does is left ``assumed``, and a native run that moves a row past the end or
onto another refutes it (:func:`loopty.faithful.layout_fact`). A kernel
whose rows move while it writes the family's arrays is left ``assumed`` too,
since the cells ``[r, j]`` this module compares are one cell of the buffer
each only while no row moves, and so is one that writes a row's length
inside a loop the length bounds.

*Distinct parameters are distinct storage.* :func:`dependences` compares
footprints array by array and reports nothing between two differently named
arrays, so the whole dependence relation, and every legality verdict derived
from it, rests on the assumption that two parameters never name overlapping
memory. That is an assumption about the *call*, not about the term: a kernel
reading ``x[i - 1]`` and writing ``y[i]`` carries no dependence and may tag
``i`` parallel, and the same kernel called with ``x is y`` is a race. The
assumption is therefore enforced where calls happen rather than left implicit:
:mod:`loopty.contract` detects overlapping storage among distinct array
arguments with ``numpy.shares_memory`` and raises ``ValueError`` naming both,
and :class:`loopty.executor.LoopyExecutor` and
:meth:`loopty.kernel.Kernel.__call__` both ask it before running anything.
Without that check the condition is invisible: the differential test copies each
argument on its own, which destroys the alias and makes the two runs agree.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.terms import Extremum, init_args

from loopty.description import Description, Disjunct, describe, description_of
from loopty.idx import Reflections
from loopty.names import check_names
from loopty.term import (
    Access,
    ArrType,
    FiberSelector,
    Reduction,
    Stmt,
    Term,
    commutes,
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
    """Render ``expr`` in isl's input syntax, reflecting what is not affine.

    ``rename`` maps variable names to isl dimension names, which is how an
    iname ``r`` becomes the dimension ``d0`` of the padded instance space.
    ``reflected`` collects the parameters this rendering used for non-affine
    terms (an array read such as ``cnt[r]``, a product of two unknowns); the
    parameter is looked up by the term *before* renaming, so the same term
    always reflects to the same parameter. Passing ``reflected=None`` refuses to
    widen and raises :class:`NonAffine` instead.

    ``table`` is the :class:`~loopty.idx.Reflections` that allocates those
    parameters. It is what makes the allocation collision-free and shared across
    every set built for one term; callers that hold a term pass its table.
    Without one, each rendering allocates in a table of its own, which is right
    for a single set standing alone and wrong for a set that has to be compared
    with another.
    """
    rename = rename or {}
    if isinstance(expr, bool):  # pragma: no cover - a bool is not an index
        return "1" if expr else "0"
    if isinstance(expr, int):
        return str(expr)
    if isinstance(expr, prim.Variable):
        return rename.get(expr.name, expr.name)
    if isinstance(expr, Extremum | prim.Min | prim.Max):
        if isinstance(expr, Extremum):
            operation, arguments = expr.function, expr.arguments
        else:
            operation = "min" if isinstance(expr, prim.Min) else "max"
            arguments = expr.children
        parts = [expr_text(arg, rename, reflected, table) for arg in arguments]
        return f"{operation}({', '.join(parts)})"
    if isinstance(expr, prim.Sum):
        parts = [expr_text(c, rename, reflected, table) for c in expr.children]
        return "(" + " + ".join(parts) + ")"
    if isinstance(expr, prim.Product):
        constants = [c for c in expr.children if isinstance(c, int)]
        others = [c for c in expr.children if not isinstance(c, int)]
        if len(others) <= 1:
            parts = [str(c) for c in constants] + [
                expr_text(c, rename, reflected, table) for c in others
            ]
            return "(" + " * ".join(parts) + ")"
    elif isinstance(expr, prim.FloorDiv | prim.Remainder):
        denominator = expr.denominator
        if isinstance(denominator, int) and denominator > 0:
            numerator = expr_text(expr.numerator, rename, reflected, table)
            if isinstance(expr, prim.FloorDiv):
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


def free_names(text: str) -> set[str]:
    """The identifiers an isl constraint mentions.

    Parameters are read back off the rendered text rather than off the term,
    because a term that was reflected contributes its fresh parameter and *not*
    the names inside it: once ``cnt[r]`` has become ``nl_cnt_r``, ``cnt`` is no
    longer part of the set.
    """
    return set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", text)) - _ISL_WORDS


def _assemble(
    dims: Sequence[str],
    constraints: Sequence[str],
    params: Sequence[str],
    nonneg: Collection[str],
) -> str:
    """The isl text of a set, given its dimensions, constraints and parameters.

    A parameter that stands for an extent or a count is non-negative, and isl
    has to be told: a parameter otherwise ranges over all the integers, and an
    obligation as ordinary as ``off[0]`` being in bounds would be refuted at a
    negative size. ``nonneg`` names exactly those parameters. Nothing else about
    them is assumed, in particular no relation between two of them.

    Not every parameter qualifies. A guard brings its own names into a domain,
    and a signed scalar is a perfectly ordinary thing to guard on:
    ``if a < 0:`` with ``a : Int`` would make the domain empty if ``a``
    were assumed non-negative here, and an empty domain discharges every
    obligation over it vacuously. Which is why the caller says which names are
    sizes rather than this function assuming all of them are.
    """
    unique = list(dict.fromkeys(params))
    head = f"[{', '.join(unique)}] -> " if unique else ""
    body = ", ".join(dims)
    pieces = [*constraints, *[f"{name} >= 0" for name in unique if name in nonneg]]
    if not pieces:
        return f"{head}{{ [{body}] }}"
    return f"{head}{{ [{body}] : {' and '.join(pieces)} }}"


def size_names(term: Term) -> frozenset[str]:
    """The parameter names of ``term`` that stand for an extent or a count.

    An array axis extent (``n`` in ``Arr[Fin[n], Real]``), the free sizes the
    term records, and the parameter a ragged bound reflects to (``nl_cnt_r``,
    which stands for ``cnt[r]`` and is therefore a number of cells) are all
    non-negative, and :func:`assume_sizes` may say so. So is a name the bound
    of a ``Fin`` sort mentions, an array's element sort or a scalar's: ``nnz``
    in ``off: Arr[Fin[n + 1], Fin[nnz + 1]]`` is the size of the buffer the
    offsets point into, a size like any other, even when no axis of the
    kernel's is that long, and the value ``0`` written into ``off[0]`` is a
    point of ``Fin[nnz + 1]`` for every such size.

    A scalar the kernel takes as a parameter is not one of those. ``a : Int`` is
    signed, and a guard ``if a < 0:`` puts it among the parameters of a
    statement's domain; assuming it non-negative would make that domain empty
    and turn every obligation over it into a vacuous truth. Scalar parameters
    are therefore excluded by name, whatever a derived object's parameter list
    happens to contain.
    """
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
    return frozenset(out - scalars)


def _fin_bound(sort: Any) -> Any:
    """The bound of a ``Fin`` sort, a refinement's included, or ``None``."""
    from lanky.prelude import FinType, Refined

    base = sort.base if isinstance(sort, Refined) else sort
    return base.bound if isinstance(base, FinType) else None


def _names_in(expr: Any) -> set[str]:
    """Every variable name occurring in a size term, or a tuple of them."""
    if isinstance(expr, prim.Variable):
        return {expr.name}
    if isinstance(expr, prim.ExpressionNode):
        out: set[str] = set()
        for arg in init_args(expr):
            out |= _names_in(arg)
        return out
    if isinstance(expr, tuple | list):
        out = set()
        for item in expr:
            out |= _names_in(item)
        return out
    return set()


def _reductions_in(expr: Any) -> tuple[Any, ...]:
    """The reductions of an expression. Imported late: trace imports this module."""
    from loopty.trace import reductions_in  # noqa: PLC0415

    return reductions_in(expr)


def assume_sizes(obj: Any, names: Collection[str] | None = None) -> Any:
    """Constrain the size parameters of ``obj`` to be non-negative.

    The same assumption :func:`_assemble` builds into a set it writes, applied
    to a set or map that isl derived (the range of an access map, say), whose
    parameters arrived by alignment and carry no constraints of their own.
    Without it a question is answered for negative array sizes too, and
    ``off[0]`` is "refuted" at ``n = -1``.

    ``names`` says which parameters are sizes; :func:`size_names` computes it
    from a term. With ``names`` omitted every parameter is taken to be one,
    which is right for an object whose parameters all came from array shapes and
    wrong for one that a guard contributed to, so a caller holding a term should
    pass it.
    """
    present = list(obj.get_var_names(isl.dim_type.param))
    if names is not None:
        present = [name for name in present if name in names]
    if not present:
        return obj
    head = "[" + ", ".join(present) + "] -> "
    body = " and ".join(f"{name} >= 0" for name in present)
    return obj.intersect_params(isl.Set(f"{head}{{ : {body} }}"))


def domain_set(
    inames: Sequence[str],
    bounds: Sequence[Any],
    params: Sequence[str] = (),
    constraints: Sequence[str] = (),
    names: Sequence[str] | None = None,
    reflections: Reflections | None = None,
) -> isl.Set:
    """The isl set ``{ [i0, ...] : 0 <= i0 < b0 and ... }`` of a loop nest.

    ``bounds`` are the exclusive upper bounds as terms, outermost first, and may
    mention the enclosing inames (a triangular loop) or reflect a ragged count.
    ``names`` overrides the isl dimension names, which the padded instance space
    needs; the terms are renamed to match.

    Only the names a *bound* contributes are assumed non-negative, along with
    the parameters a ragged bound reflects to and any ``params`` the caller
    names. A name that reaches the set through ``constraints`` alone comes from
    a guard, and a guard may perfectly well be ``a < 0`` on a signed scalar;
    assuming that name non-negative would empty the domain. See
    :func:`_assemble`.

    ``reflections`` is the term's parameter table for non-affine bounds; see
    :func:`expr_text`. A caller that builds more than one set about the same
    term has to pass one, or two sets will call two different things by the same
    name, or one thing by two names.
    """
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
    # A bound may name the loops outside its own, and nothing else of the
    # nest: any other name in it is a size, a parameter of the set, which a
    # loop of that name would take for itself (loopty.names).
    meant: set[str] = set(params)
    for position, (name, bound) in enumerate(zip(names, bounds, strict=True)):
        text = expr_text(bound, rename, reflected, table)
        meant |= free_names(text) - set(names[:position])
        bound_pieces.append(f"0 <= {name} < {text}")
    pieces = [*constraints, *bound_pieces]
    free: set[str] = set()
    for piece in pieces:
        free |= free_names(piece)
    parameters = [*sorted(free - set(names)), *params]
    sized: set[str] = set(params) | set(reflected)
    for piece in bound_pieces:
        sized |= free_names(piece)
    nonneg = sized - set(names)
    out = check_names(
        isl.Set(_assemble(list(names), pieces, parameters, nonneg)),
        f"the loops over {', '.join(names)}",
        meant=meant,
    )
    # The text isl was given, kept on the set for a fact Lean checks
    # (loopty.description): the constraints, the sizes taken non-negative, in
    # the order _assemble writes them, and what each reflected parameter is.
    return describe(
        out,
        Description(
            dims=tuple(names),
            names=tuple(inames),
            disjuncts=(
                Disjunct(
                    tuple(pieces),
                    tuple(name for name in dict.fromkeys(parameters) if name in nonneg),
                ),
            ),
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
    """The isl set of cells an array has.

    A dense axis contributes ``0 <= a_k < size``. A ragged axis contributes
    ``0 <= a_k < cnt[e]`` where ``cnt`` is the counts array named by the axis
    and ``e`` is the index expression the access uses for the axis before it, so
    that the bound of the fiber is the bound of *that row*. With ``indices``
    omitted the row index is the cell coordinate itself, which is not affine and
    reflects to one parameter for the whole array: a coarser set, used where a
    footprint only has to be sound.

    ``reflections`` has to be the term's table whenever the result is going to
    be compared with something else isl built (an in-bounds obligation compares
    it with the range of an access map). Both sides must call ``cnt[r]`` by the
    same parameter, or the comparison is between two unrelated unknowns.

    An array over a polyhedral domain has the domain's points as its cells,
    exactly (:mod:`loopty.domain`), and not the box around them: that is what
    makes ``L[i, i]`` of the lower triangle out of bounds although the box
    has the cell.
    """
    if arrtype.domain is not None:
        # The domain names its own dimensions when none are given, none of
        # them one of its sizes (see loopty.domain.dimension_names).
        return arrtype.domain.isl_set(None if names is None else tuple(names))
    if names is None:
        from loopty.domain import dimension_names

        # Nor a name the access's indices use: a ragged row's bound is
        # cnt[e] with e the access's index, written in the access's loops,
        # and a loop called a0 would otherwise read as the cell's first
        # coordinate where the bound is read back (loopty.description).
        avoid = _names_in(arrtype.axes) | _names_in(tuple(indices or ()))
        names = dimension_names(len(arrtype.axes), avoid)
    bounds: list[Any] = []
    for axis, (size, ragged) in enumerate(
        zip(arrtype.axes, arrtype.ragged, strict=True)
    ):
        if not ragged:
            bounds.append(size)
            continue
        counts = size.name if isinstance(size, prim.Variable) else size
        row: Any
        if indices is not None and axis >= 1:
            row = indices[axis - 1]
        else:
            row = prim.Variable(names[axis - 1]) if axis >= 1 else 0
        bounds.append(prim.Subscript(prim.Variable(str(counts)), row))
    return domain_set(
        tuple(names), bounds, names=tuple(names), reflections=reflections
    )


# {{{ the padded instance space


def instance_space_depth(term: Term) -> int:
    """How many loop dimensions the padded instance space needs."""
    return max((len(stmt.inames) for stmt in term.stmts), default=0)


def _instance_dims(depth: int) -> list[str]:
    """The dimension names of the padded instance space."""
    return ["s", *[f"d{k}" for k in range(depth)]]


def pad_map(n_inames: int, index: int, depth: int) -> isl.Map:
    """The map from a statement's own iteration space to the instance space.

    ``{ [r, j] -> [s, d0, d1, d2] : s = 1 and d0 = r and d1 = j and d2 = 0 }``:
    the statement index goes in front, the inames keep their order, and the
    unused dimensions are pinned so that the image is a set of points and not a
    slab.
    """
    source = ", ".join(f"i{k}" for k in range(n_inames))
    dims = _instance_dims(depth)
    constraints = [f"s = {index}"]
    for k in range(depth):
        constraints.append(f"d{k} = i{k}" if k < n_inames else f"d{k} = 0")
    target = ", ".join(dims)
    where = " and ".join(constraints)
    return isl.Map(f"{{ [{source}] -> [{target}] : {where} }}")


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
    """Coordinates proving equality for reads of the same injective array.

    Keep the name for each indirect axis. A comparison can substitute these
    coordinates only when both arrays at that axis are the very same array.
    Accept direct loop coordinates and literals, whose value is exact.
    """
    sources: list[str | None] = []
    coordinates = []
    for index in indices:
        if isinstance(index, Access):
            name, at = index.array, index.indices
        elif isinstance(index, prim.Subscript) and isinstance(
            index.aggregate, prim.Variable
        ):
            name, at = index.aggregate.name, index.index_tuple
        else:
            name, at = None, ()
        if name in distinct and all(
            isinstance(k, int) or (isinstance(k, prim.Variable) and k.name in inames)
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
    """What one statement does to one array, as a map instance -> cell.

    ``kind`` is ``"read"``, ``"write"`` or ``"acc"``. An accumulation both reads
    and writes its cell, and is recorded once as ``acc`` rather than twice, so
    that a rule about reassociation can find it.
    """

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
    """The map from the points of ``domain`` to the cells one access reaches.

    ``inames`` names the dimensions of ``domain``, which are the enclosing loop
    variables and, for an access inside a reduction, the reduction's own. When
    every index is quasi-affine the map is exact. When one is not (the archetype
    is the indirection ``x[col[r, j]]``) the access is widened to every cell,
    which is the sound direction for a dependence: more pairs are reported,
    never fewer, and an in-bounds obligation over such an access is left to a
    rule that can read the index's *type* instead.
    """
    names = tuple(inames)
    source = ", ".join(names)
    per_axis: list[str | None] = []
    for index in indices:
        try:
            per_axis.append(expr_text(index, None, None))
        except NonAffine:
            per_axis.append(None)
    if all(text is None for text in per_axis):
        cells = isl.Set(f"{{ [{', '.join(f'a{k}' for k in range(len(indices)))}] }}")
        return isl.Map.from_domain_and_range(domain, _align(cells, domain.get_space()))
    free: set[str] = set()
    for text in per_axis:
        if text is not None:
            free |= free_names(text)
    params = sorted(free - set(names))
    head = f"[{', '.join(params)}] -> " if params else ""
    if all(text is not None for text in per_axis):
        relation = isl.Map(f"{head}{{ [{source}] -> [{', '.join(per_axis)}] }}")
        label = f"the access [{', '.join(per_axis)}] over {', '.join(names)}"
    else:
        used = set(names) | set(params)
        out_dims: list[str] = []
        constraints: list[str] = []
        for k, text in enumerate(per_axis):
            dim = f"a{k}"
            while dim in used:
                dim = f"{dim}_"
            used.add(dim)
            out_dims.append(dim)
            if text is not None:
                constraints.append(f"{dim} = {text}")
        cond = " and ".join(constraints)
        relation = isl.Map(
            f"{head}{{ [{source}] -> [{', '.join(out_dims)}] : {cond} }}"
        )
        shown = ", ".join(t if t is not None else "*" for t in per_axis)
        label = f"the access [{shown}] over {', '.join(names)}"
    # The loops are named, and the cells positional (loopty.names).
    return check_names(
        relation.intersect_domain(_align(domain, relation.get_space())),
        label,
        positional=(isl.dim_type.out,),
    )


#: One entry of :func:`statement_accesses`: array, indices, kind, inames, domain.
_Access = tuple[str, tuple[Any, ...], str, tuple[str, ...], isl.Set]


def statement_accesses(stmt: Stmt, term: Term) -> tuple[_Access, ...]:
    """Every cell family a statement touches, with the domain it touches it over.

    Each entry is ``(array, indices, kind, inames, domain)``, where ``inames``
    name the dimensions of ``domain``. An access written directly in the
    statement ranges over the statement's own domain; an access inside a
    reduction ranges over the reduction's domain, which carries the enclosing
    inames as its outer dimensions and the reduction's binders as its inner
    ones. Keeping the two apart is what makes ``val[r, j]`` an obligation about
    ``j`` in the row's count rather than about an unconstrained ``j``. The read
    of a ragged loop's bound ranges over the loop nest up to its row, the
    statement's first few inames, because it happens once per row (see
    :func:`layout_reads`).

    A statement evaluates three expressions, and all three are read: the
    right-hand side, the *subscripts of the assignee*, and the guard.

    * ``y[col[i + 1]] = v`` reads ``col[i + 1]`` to find the cell of ``y`` it
      writes. Recording only the write leaves that read with no in-bounds
      obligation, while the write itself is discharged *by type* from ``col``'s
      element sort, so a kernel reading past the end of ``col`` would be
      reported clean.
    * ``if flag[i] != 0:`` reads ``flag[i]`` to decide whether the write
      happens. Recording only the write loses the RAW dependence on an earlier
      statement that writes ``flag``, so a reordering could let the predicate
      observe the old value, and leaves the guard's own access unbounded.

    The guard's reads are stated where the body makes them, and not over
    ``domain``. Each condition of a statement's path is asked where the ones
    before it held (:attr:`loopty.term.Stmt.path`): ``if i > 0 and x[i - 1] >
    0:`` reads ``x[i - 1]`` only where ``i > 0``, while ``if (i + 1 < n) &
    (flag[i + 1] != 0):`` reads ``flag[n]`` at ``i = n - 1``, since ``&`` is
    eager: stating that read over the narrowed domain would prove it in bounds
    by the very condition that does not protect it. A guard with no path, of
    a term written by hand, is read over ``loop_domain``, the loop nest before
    the guard narrowed it.

    Two more reads belong to none of the three expressions: the layout's, which
    is why ``term`` is needed at all. A ragged ``val: Arr[Fin[n], Fin[cnt],
    Real]`` is stored flat, so ``val[r, j]`` is ``val[off[r] + j]`` once
    lowered, and a loop over ``val.dom[r]`` runs to ``cnt[r]``, which the
    lowered kernel reads once per row. See :func:`layout_reads` for when those
    reads are listed and why.

    This is the one collector: :mod:`loopty.typing` states its in-bounds
    obligations from it, :func:`footprints` builds the dependence relation from
    it, :func:`loopty.schedule._accesses` checks casts against it and
    :mod:`loopty.lower` derives an instruction's dependencies from it. An
    omission here is an omission everywhere, which is the point: it used to be
    possible for four collectors to disagree about what a statement reads, and
    the offsets read and the bound's read were, for a while, known to the
    lowering alone.
    """
    return tuple(_with_layout_reads(stmt, term))


def source_accesses(stmt: Stmt, term: Term) -> tuple[_Access, ...]:
    """The accesses of :func:`statement_accesses` that the source spells.

    Everything but the reads the layout of a ragged array adds (see
    :func:`layout_reads`). Rules ask :func:`statement_accesses`; this is for
    saying where an access came from.
    """
    from lanky.terms import structurally_equal

    from loopty.trace import accesses_in, reductions_in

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
                and structurally_equal(access.indices, written.indices)
            ):
                continue
            out.append((access.array, access.indices, "read", stmt.inames, domain))
        for reduction in reductions_in(source):
            inames = (*stmt.inames, *reduction.inames)
            for access in accesses_in(reduction.body, into_reductions=False):
                out.append(
                    (access.array, access.indices, "read", inames, reduction.domain)
                )
    return tuple(out)


# {{{ the reads a ragged layout makes


@dataclass(frozen=True)
class LayoutRead:
    """One read the layout of a ragged array makes, which the source never spells.

    ``read`` is the entry :func:`statement_accesses` lists for it. ``part`` says
    what the cell it reads is to row ``row``: ``"start"``, where the row starts
    in flat storage (``off[r]``), ``"end"``, where it ends (``off[r + 1]``),
    ``"length"``, how many entries it has (``cnt[r]``), or ``"row"``, a read
    the row expression itself makes (``p[i]`` in ``cnt[p[i]]``); ``"size"``
    and ``"size-row"`` are the same where the body reads the length as a
    value, ``val.dom[r].size`` (:func:`_length_reads`). A read a
    ragged access is flattened through names that access, as
    :func:`source_accesses` lists it, in ``access``; a read a loop's bound is
    computed from names the loops it bounds in ``loops``, by the names the term
    gives them.
    """

    read: _Access
    part: str
    row: Any
    access: _Access | None = None
    loops: tuple[str, ...] = ()


def layout_reads(stmt: Stmt, term: Term) -> tuple[LayoutRead, ...]:
    """Every read the layout of a ragged array makes in ``stmt``, and why.

    A ragged ``val: Arr[Fin[n], Fin[cnt], Real]`` is a flat buffer, and the
    lowered kernel reads two things to use it that the body never names:

    * **The start of a row**, for every access to ``val[r, j]``, read or
      written: the flat index is ``off[r] + j``, so the access reads
      ``off[r]`` (:func:`_index_reads`).
    * **The length of a row**, for every loop over ``val.dom[r]``, a ``for`` or
      a reduction's generator: the loop runs to a scalar lowering assigns once
      per row, ``cnt[r]`` when the counts are a parameter, which they always
      are in a traced kernel, and ``off[r + 1] - off[r]`` in a term built by
      hand whose counts are not. A loop over the fiber of any other row,
      ``val.dom[r - 1]`` or ``val.dom[p[i]]``, reads that row's length where
      it starts, and whatever the row expression reads (:func:`_bound_reads`).

    ``off[r + 1]`` is therefore listed only where a row's length is computed
    from the offsets. The flat index does not read it, and neither does
    anything else in a kernel whose counts are a parameter, so listing it there
    would order a write of the offsets against a read the code never makes.

    Listing these reads is what makes the layout's uses visible to every rule
    and not only to the lowering. A statement that writes ``off`` or ``cnt`` is
    ordered against one that indexes through them or loops over their rows, in
    the dependence relation and so in every cast's legality check; and each
    read is an in-bounds obligation of its own, which is where counts or
    offsets declared a cell short are caught. The native run and the term
    interpreter read the same arrays, the ones the kernel declares
    (:func:`loopty.term.declared_layout`), so a kernel that writes them means
    one thing however it runs.

    Nothing is listed for offsets the kernel does not declare
    (:meth:`loopty.term.Term.offsets_of`). Lowering then adds them as an
    argument of ``n + 1`` cells that nothing in the body can name, so there is
    no writer to order against, and the row index being in bounds of ``val``'s
    first axis, which ``val[r, j]``'s own obligation states, keeps the reads in
    bounds. Nor is anything listed for a ragged axis that is not bounded by a
    counts name, which lowering refuses on its own.
    """
    out: list[LayoutRead] = []
    for access in source_accesses(stmt, term):
        for read in _index_reads(term, access):
            out.append(LayoutRead(read, "start", read[1][0], access=access))
    out.extend(_bound_reads(stmt, term))
    out.extend(_length_reads(stmt, term))
    return tuple(out)


def _index_reads(term: Term, access: _Access) -> tuple[_Access, ...]:
    """The read of the offsets that one access makes through its flat index.

    For ``val[r, j]`` of a ragged ``val`` flattened through ``off``, that is
    ``off[r]``, a read over the domain of the access, whatever its kind: a
    write to ``val[r, j]`` goes through ``off[r]`` just as a read does. This is
    the read :func:`loopty.lower.lower_generic` indexes through.
    """
    array, indices, _kind, inames, domain = access
    typ = term.array_types.get(array)
    if not isinstance(typ, ArrType):
        return ()
    axis = next((k for k, flag in enumerate(typ.ragged) if flag), None)
    if axis is None or axis == 0 or axis > len(indices):
        return ()
    counts = typ.axes[axis]
    if not isinstance(counts, prim.Variable):
        return ()
    offsets = term.offsets_of(counts.name)
    if offsets is None:
        return ()
    return ((offsets, (indices[axis - 1],), "read", inames, domain),)


def counts_families(term: Term) -> tuple[str, ...]:
    """The counts name of every ragged parameter, in signature order.

    ``cnt`` for ``val: Arr[Fin[n], Fin[cnt], Real]``. A ragged axis whose bound
    is not a bare name has no counts family, and is skipped here; lowering
    refuses it, with the reason.
    """
    names: list[str] = []
    for _name, typ in term.params:
        if not isinstance(typ, ArrType):
            continue
        for size, ragged in zip(typ.axes, typ.ragged, strict=True):
            if ragged and isinstance(size, prim.Variable) and size.name not in names:
                names.append(size.name)
    return tuple(names)


def _counts_subscript(
    expr: Any, families: Collection[str], inames: Collection[str]
) -> tuple[str, str] | None:
    """``(counts, iname)`` if ``expr`` is ``cnt[r]`` for a counts array and iname."""
    if not isinstance(expr, prim.Subscript):
        return None
    if not isinstance(expr.aggregate, prim.Variable):
        return None
    if expr.aggregate.name not in families:
        return None
    index = expr.index
    if isinstance(index, tuple):
        if len(index) != 1:
            return None
        index = index[0]
    if not isinstance(index, prim.Variable) or index.name not in inames:
        return None
    return (expr.aggregate.name, index.name)


def ragged_bound_params(term: Term) -> dict[str, tuple[str, str]]:
    """Domain parameters standing for a ragged bound: name -> ``(counts, iname)``.

    ``nl_cnt_r`` stands for ``cnt[r]``, the length of row ``r`` of the arrays
    laid out over ``cnt``, with ``r`` a loop variable of a statement. Those are
    the bounds lowering can assign in a scalar temporary inside the loop over
    the row, which is why :func:`layout_reads` states their read once per row.

    Two sources, because a term reaches here two ways. A term written by hand
    spells the parameter, ``cnt_r`` or ``nl_cnt_r``, and is recognized by
    :func:`loopty.term.count_param_names`. A traced term records what it
    allocated on :attr:`loopty.term.Term.reflected`, and a parameter there is a
    ragged bound when the term it stands for is a counts array subscripted by
    a loop variable. The second source is what keeps a parameter that had to be
    suffixed (because the readable spelling was taken) recognizable as the row
    length it is, instead of being declared as a size argument nobody passes.
    """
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
    """Does parameter ``param`` bound set dimension ``position`` of ``domain``?

    Read off the constraints rather than inferred by projecting: a constraint
    that mentions both the dimension and the parameter is one in which the
    parameter helps bound it, and nothing else counts. Projecting the other
    dimensions out instead would answer yes far too often, because eliminating
    a dimension leaves behind what its own existence implied. For the spmv
    reduction over ``[r, j]`` with ``0 <= j < nl_cnt_r``, projecting ``j`` out
    leaves ``nl_cnt_r >= 1``, which would make the *row* loop look as if its
    bound came from data.
    """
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
    """``domain`` over its first ``keep`` dimensions, whatever the loops inside do.

    Where something runs once per iteration of the outer loops, as the read of
    a ragged loop's bound does, it runs whether or not the inner loops have an
    iteration. So the constraints that mention an inner dimension are dropped
    before the inner dimensions are projected out: projecting ``j`` out of
    ``0 <= j < cnt_r`` alone would leave ``cnt_r >= 1`` behind, and a row with
    no entries reads its length all the same. The constraints on the outer
    dimensions and on the parameters alone are kept. When dropping leaves a
    dimension unbounded (a bound written through an inner loop, ``0 <= r <= j <
    n``, which no loop a person writes has) the plain projection is used, which
    bounds the same loops. :func:`loopty.lower._outer_part` is the lowering's
    variant, which also drops the constraints on the parameters alone.
    """
    total = domain.dim(isl.dim_type.set)
    if keep >= total:
        return domain
    inner = total - keep
    dropped = domain.drop_constraints_involving_dims(
        isl.dim_type.set, keep, inner
    ).project_out(isl.dim_type.set, keep, inner)
    if dropped.is_bounded():
        # the same loops as loopty wrote them: the constraints of the outer
        # loops alone (loopty.description)
        described = description_of(domain)
        if described is not None:
            describe(dropped, described.outside(keep))
        return dropped
    return domain.project_out(isl.dim_type.set, keep, inner)


def _bound_rows(term: Term) -> dict[str, tuple[str, Any]]:
    """Domain parameters that stand for the length of a row: name -> ``(counts, row)``.

    Every parameter :func:`ragged_bound_params` recognizes, with its loop
    variable as the row, and every parameter the term reflected for a counts
    array subscripted by any one index, ``cnt[r - 1]`` or ``cnt[p[i]]``: a
    bound lowering cannot assign, since no loop has that row as its variable,
    and one the native run reads all the same.
    """
    families = counts_families(term)
    out: dict[str, tuple[str, Any]] = {
        param: (counts, prim.Variable(iname))
        for param, (counts, iname) in ragged_bound_params(term).items()
    }
    for symbol, expr in term.reflected:
        if symbol in out or not isinstance(expr, prim.Subscript):
            continue
        if not isinstance(expr.aggregate, prim.Variable):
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
    """The domains a ragged bound can occur in, with names and a first loop.

    Each is ``(domain, names, first)``, and the bounds of a domain are looked
    for from dimension ``first`` on. The statement's loop nest comes first,
    over its loop variables and before a guard narrowed it (``loop_domain``,
    since the loops run whatever the guard says), from ``0``.
    Then the domain of every reduction it evaluates, in the right-hand side,
    the assignee's subscripts or the guard, over the loop variables and then
    the reduction's binders, from the first binder, since a bound of a loop
    variable there is the statement's own again, and before the statement's
    guard or the sum's clause narrowed it (its ``loop_domain``), for the same
    reason. A dimension whose name cannot be told is ``None``.
    """
    from loopty.trace import reductions_in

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
    """The reads the bounds of the ragged loops of ``stmt`` make.

    For each parameter of the statement's domain, or of a reduction's, that
    stands for the length of a row (:func:`_bound_rows`): ``cnt[e]`` when the
    counts are a parameter, which they always are in a traced kernel, together
    with whatever ``e`` reads itself (``p[i]`` in ``cnt[p[i]]``), or ``off[e]``
    and ``off[e + 1]`` when only the offsets are.

    Where the read happens depends on who computes the bound. The length of
    row ``r`` of a loop variable ``r`` (:func:`ragged_bound_params`) is
    assigned by lowering once per row, in the loop over ``r`` and outside any
    loop inside it or any guard, whether or not the row has entries, so the
    read is stated over the loop nest up to ``r``: :func:`loops_outside` of
    the statement's ``loop_domain``. Any other bound is read where the loop it
    bounds starts, once per iteration of the loops around that one, which are
    the dimensions of the domain before the first one it bounds.
    """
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
    from loopty.trace import accesses_in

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
    """The reads computing the length of row ``row``, over ``read_over``.

    No read for a family whose offsets the kernel does not declare, which no
    array of the term holds; with ``logical``, ``fam[row]``, the row itself
    over the family's rows (:func:`row_selections`).
    """
    from loopty.trace import accesses_in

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
    """The source's accesses, each ragged one followed by its offsets read,
    and then the reads the ragged loops' bounds make.

    A layout read already listed over the same domain is not listed twice:
    ``val[r, j]`` and ``col[r, j]`` in one reduction share their offsets, a
    statement may read ``off[r]`` or ``cnt[r]`` itself, and two reductions over
    ``val.dom[r]`` share their bound. Over a different domain it is kept,
    because that is a different set of instances reading it.
    """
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
    """The reads a row's length makes where the body reads it as a value.

    ``val.dom[r].size`` (:attr:`loopty.term.Term.lengths_read`) is computed
    where the statement reads it, as the loop's bound is computed where the
    loop starts: ``cnt[r]`` when the counts are a parameter, or ``off[r]``
    and ``off[r + 1]`` when only the offsets are (:func:`_row_length_reads`),
    and whatever the row expression reads itself (``p[i]`` in
    ``val.dom[p[i]]``). It is read over the domain of the expression it is
    in: the statement's for its value and subscripts, the points each
    condition of its path is asked at for its guard, and a sum's domain for a
    sum's term. With ``logical``, a family whose offsets the kernel does not
    declare reads ``fam[r]`` too, the row it takes the length of
    (:func:`row_selections`).
    """
    lengths = term.lengths_read
    if not lengths:
        return []
    from loopty.trace import accesses_in, reductions_in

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
    """The rows of each family whose offsets the kernel does not declare.

    ``{"grp": Arr[Fin[n], Nat]}`` for ``val: Arr[Fin[n], Ragged("grp"),
    Real]``: one cell for each row. Lowering adds the offsets of such a family
    as an argument of ``n + 1`` cells that nothing in the body can name
    (:meth:`loopty.term.Term.offsets_of`), so the length of row ``r`` reads
    cells ``r`` and ``r + 1`` of an array no fact is about; the row being one
    of the ``n`` is what keeps both in bounds, and this is the array a fact
    about the row is stated over (:func:`row_selections`).
    """
    from lanky.prelude import Nat

    params = dict(term.params)
    out: dict[str, ArrType] = {}
    for _name, typ in term.params:
        if not isinstance(typ, ArrType) or typ.domain is not None:
            continue
        if len(typ.axes) < 2 or not typ.ragged[1]:
            continue
        family = typ.axes[1]
        if not isinstance(family, prim.Variable) or family.name in out:
            continue
        if family.name in params or term.offsets_of(family.name) is not None:
            continue
        out[family.name] = ArrType(axes=(typ.axes[0],), dtype=Nat, ragged=(False,))
    return out


def row_selections(stmt: Stmt, term: Term) -> tuple[LayoutRead, ...]:
    """The rows ``stmt`` takes the length of through offsets nobody declares.

    ``val.dom[r + 1].size`` of a family whose offsets the kernel does not
    declare (:func:`implicit_rows`) is ``off[r + 2] - off[r + 1]`` once
    lowered, of an argument the term cannot name: so no read of it is listed
    (:func:`layout_reads`), and nothing else states that row ``r + 1`` is one
    of the family's, which an access ``val[r + 1, j]`` would. Each is
    ``fam[r + 1]`` here, a read of the row over the family's rows, for
    :func:`loopty.typing.in_bounds_facts` to state that obligation, and for
    no other rule: no array of that name is read or written.
    """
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
        if isinstance(node, prim.Variable):
            if node.name in lengths and node.name not in out:
                out.append(node.name)
            return
        if isinstance(node, prim.ExpressionNode):
            for arg in init_args(node):
                walk(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                walk(item)

    walk(expr)
    return out


# }}}


def _lift(n_inames: int, n_prefix: int) -> isl.Map:
    """``{ [i0, i1, i2] -> [i0, i1] }``: a statement's instance to a loop prefix."""
    source = ", ".join(f"i{k}" for k in range(n_inames))
    target = ", ".join(f"i{k}" for k in range(n_prefix))
    return isl.Map(f"{{ [{source}] -> [{target}] }}")


def fiber_parameters(term: Term, domain: isl.Set) -> tuple[str, ...]:
    """Parameters whose selected row may differ at a different instance.

    A row's length the body reads as a value, ``val.dom[r].size``
    (:attr:`loopty.term.Term.lengths_read`), is one too: a guard on it, ``if
    val.dom[r].size == 0:``, is a constraint on that one row's length, and
    one parameter for every row would leave out the pairs of instances
    whose rows have different lengths.
    """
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
    """Every read, write and accumulation of every statement in ``term``.

    Reads are read off the right-hand side, which is where the tracer left them:
    an array reference in an expression is a pymbolic subscript, and the
    assignee is the statement's :class:`~loopty.term.Access`. Relations are in
    the padded instance space, so footprints of different statements compose;
    the dimensions a reduction adds are projected out, because a reduction is
    part of one statement instance and not a set of instances of its own.

    A read stated over fewer loops than the statement has, the bound of a
    ragged loop read once per row, is a read of every instance in that row:
    each of them runs after the bound is read, so a writer of the counts has
    to be ordered against all of them, which can only add pairs. The instances
    are the statement's, since the order the pairs are intersected with is
    defined on those alone.
    """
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
    return tuple(out)


# }}}


# {{{ definedness


@dataclass(frozen=True)
class Definedness:
    """Whether the cells some statements read of an array are cells others store.

    ``ok`` is ``True`` when isl shows that every cell read is a cell
    stored, and ``False`` when it shows one that is not, and that nothing
    else the question was told of stores either: ``witness`` is that cell,
    ``parameters`` the sizes it is one at, and ``reader`` the statement that
    reads it. ``None`` means it cannot tell: a read whose index is not
    affine reaches cells nobody can list, a read under a guard isl cannot
    state is listed where the guard may not hold, and a write whose index is
    not affine, or under such a guard, stores cells nobody can list either,
    so none of them counts as stored; and a cell the reader's own call
    stores may have been stored before the read or after it. ``detail`` says
    which, in words, or names the cell. ``read`` and ``stored`` are the two
    sets of cells when ``ok`` is ``True``, the question isl answered.
    ``zeros`` is the set of cells read that no writer stores, when the
    question was given the statements that zeroed the array, which stored
    them, and a read reaches one (``None`` otherwise); ``stored`` then
    includes what the zeroing stored, and ``detail`` lists the cells each
    reader reads the zeros at.
    """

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
    """Are the cells of ``array`` that ``readers`` read cells ``writers`` store?

    The question a program's intermediate is asked: its consumer reads only
    cells its producer wrote, or the zeros it was made with; see
    :func:`loopty.typing.definedness_facts`, and
    :meth:`loopty.schedule.Schedule.substitute`, which asks it without the
    zeros, since computing the array where it is read leaves none. It is
    an isl subset question between two sets of cells, the cells every read
    reaches, over the domain the read is made in (a guard's over the loops
    before the guard narrows them, a sum's over the sum's), and the cells
    every write stores; a read is taken to reach only cells the array has,
    which the in-bounds facts are about. A read is over-approximated when
    its index is not affine, or when it is made under a guard isl cannot
    state (its domain is then the loops the guard does not narrow, and the
    guard's own reads are listed wherever the guards around it may be
    false), which can only make the answer ``None``; a write that cannot be
    listed counts for nothing, which can only make it ``None`` too, so
    ``True`` and ``False`` are both exact. The flag of a checked point a
    program puts before a call (``term.checks``) is the one such guard that
    is left out: wherever it is set, the program stops, and no statement
    after it runs, reader or writer.

    ``zeros`` are the statements that zeroed the array where the program
    made it (``f = Arr.zeros_like(u)``, see :mod:`loopty.compose`), before
    any of ``writers`` ran. A cell they store counts as stored, and the
    answer is ``True`` where a read reaches one that ``writers`` do not
    store, with the cells in ``zeros`` of the answer and listed in its
    ``detail`` (``rhs[i] = ... (composition.py:74) reads the zeros at f[0]
    and f[n - 1]``, each statement named by its text and line,
    :class:`loopty.source.Named`): a
    program may mean them, as the boundary of a stencil, and the cells say
    where it reads them. So the read has to be listed exactly, and one
    that is over-approximated still leaves the answer ``None`` there. A
    write that cannot be listed may have stored some of those cells, and
    the detail says so. ``False`` is then a cell no writer stores and the
    zeros do not either, which for an array ``Arr.zeros_like`` made, whose
    zeroing stores every cell, isl never shows.

    ``own`` are the statements that store into the array in the call the
    readers belong to, which may store a cell before it is read there
    (``f[0] = ...``, then ``... f[0] ...``) or after. Whether they did is
    not asked: they count for nothing towards ``True``, and a cell they
    store, or may store, is no witness of ``False``, which is then a cell
    that nothing stores before the read, so that the read sees the zeros.
    Given ``zeros``, such a cell holds the zeros or what they stored, and
    the detail says that it is one or the other.
    """
    from lanky.terms import Comparison, Subscript, Var, render

    from loopty.domain import dimension_names
    from loopty.handles import statement_names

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
    """The cells of ``array`` in ``cells``, in words: ``f[0] and f[n - 1]``.

    Each piece of the set is one cell where the sizes fix its coordinates
    (``f[n - 1]``), and the cells of a range otherwise, named by the set's
    dimensions (``f[a0] for 2 <= a0 <= n - 1, 2*a0 >= n``). A condition on
    the sizes alone is said (``f[0] when n >= 5``), unless ``within``, the
    cells the array has, leaves the same cells out without it: ``f[n - 1]``
    is the last cell for every size the array has one. A piece isl writes
    with a quotient or a remainder is given in isl's own words.
    """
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
    """The source schedule: instance -> logical time, as a 2d+1 vector.

    ``[p0, d0, p1, d1, ..., pD]`` where ``p_k`` is the position of the block the
    statement sits in at depth ``k`` (its ``order`` path, recorded by the
    tracer) and ``d_k`` is the iname at that depth. Lexicographic order on these
    vectors is the order in which plain Python ran the body, which is the order
    every legality question is asked against.
    """
    depth = instance_space_depth(term)
    dims = _instance_dims(depth)
    union: isl.Map | None = None
    for index, stmt in enumerate(term.stmts):
        order = stmt.order or (0,) * (len(stmt.inames) + 1)
        time: list[str] = []
        for k in range(depth):
            time.append(str(order[k]) if k < len(order) else "0")
            time.append(f"d{k}" if k < len(stmt.inames) else "0")
        time.append(str(order[depth]) if depth < len(order) else "0")
        piece = isl.Map(
            f"{{ [{', '.join(dims)}] -> [{', '.join(time)}] }}"
        )
        instances = independent_fibers(term, instance_domain(stmt, index, depth))
        piece = piece.intersect_domain(_align(instances, piece.get_space()))
        if union is None:
            union = piece
        else:
            union = union.union(_align(piece, union.get_space()))
    if union is None:
        dims = ", ".join(_instance_dims(0))
        nothing = isl.Set(f"{{ [{dims}] : 1 = 0 }}")
        return isl.Map(f"{{ [{dims}] -> [0] }}").intersect_domain(nothing)
    return union


def program_order(term: Term) -> isl.Map:
    """Pairs of instances that the source order runs one strictly before the other."""
    # Sibling statements often share one domain and differ only by their
    # position. Merge that family before forming pairs. Otherwise each access
    # comparison intersects the product of all statement pieces.
    schedule = schedule_of(term).coalesce()
    lex = isl.Map.lex_lt(schedule.get_space().range())
    return schedule.apply_range(_align(lex, schedule.get_space())).apply_range(
        schedule.reverse()
    )


def _access_families(
    accesses: tuple[Footprint, ...], updates: set[str]
) -> list[Footprint]:
    """Merge accesses that use the same collision rule in dependences().

    Sharing composes a relation with the reverse of another. Both operations
    distribute over union. Keep the statement id within each instance point,
    and use a representative only for properties shared by the whole family.
    """
    groups: dict[tuple, list[Footprint]] = {}
    for access in accesses:
        key = (
            access.array,
            access.kind,
            access.index_arrays,
            access.kind == "acc" and access.stmt in updates,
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
    """The dependence relation of ``term``, defined from its footprints.

    A pair of instances is a dependence when they touch the same cell of the
    same array, at least one of them writes it (RAW, WAR, WAW, and accumulation
    against anything), and the source order runs the first before the second.
    The relation is a plain map in the padded instance space, so the oracle can
    ask whether a proposed schedule is monotone on it without further surgery.

    "The same array" is by name. Two differently named parameters are taken to
    be disjoint storage, which is an assumption about how the kernel is called;
    :mod:`loopty.contract` enforces it at every executor and native entry point,
    and the module docstring says why it cannot be left implicit.

    Two updates of one cell, ``y[cell[c, j]] += v`` and another, are no
    dependence when both commute (:func:`loopty.term.commutes`): either
    order gives the sum, to the class of the accumulation. That two of them
    do not run at the same time, unless they are atomic, is a separate
    question, which a schedule asks (:meth:`loopty.schedule.Schedule.atomic`).
    """
    before = program_order(term)
    updates = {stmt.id for stmt in term.stmts if commutes(stmt, term)}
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
                and first.stmt in updates
                and second.stmt in updates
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
        return empty.subtract(empty)
    return deps


# }}}
