"""Typing rules: from a term to a list of facts.

Nothing here decides anything. The rules read a :class:`~loopty.term.Term` and
*state* the obligations it generates, as lanky facts, which the oracles then try
from the strongest trust class down. That separation is the point of the design:
a rule is a short, readable statement of what has to hold, and the only thing
trusted to answer it is an oracle that says how much it should be trusted.

The rules are these.

*In bounds, one per access.* When the index expression is quasi-affine the
obligation is an isl subset: the cells the access reaches, over the domain it
runs on, are cells the array has. When the index is an array read whose element
*type* is the index type of the axis it indexes, there is nothing to decide:
``col: Arr[Fin[n], Fin[cnt], Fin[m]]`` says every entry of ``col`` is a point of
``Fin[m]``, so ``x[col[r, j]]`` with ``x: Arr[Fin[m], Real]`` is in bounds by
type, recorded ``DECIDED`` with ``decided_by="type"`` and no oracle call. An
access that is neither is left ``ASSUMED`` with its reason, because widening a
non-affine index into a parameter would let isl *refute* an obligation that is
merely unknown.

*Element sorts, one per write.* The by-type rule rests on every cell of
``col`` being a point of ``Fin[m]``, which the contract checks when the kernel
is called. A kernel that writes into such an array has to keep it so, or
``perm[i] = i + 1`` followed by ``x[perm[j]]`` reads past the end of ``x``
under an in-bounds fact decided by type. So every write into an array whose
element sort is ``Fin[m]`` owes the fact that the value written is a point of
``Fin[m]`` (kind ``element-sort``): isl decides it where the value is
quasi-affine, refuting it with the instance that writes outside; the type
decides it where the value is itself read from an array of that element sort;
and it is ``assumed`` otherwise. An in-bounds fact decided by type through an
array the kernel writes rests on the element-sort facts of every write into
that array (lanky's ``rests_on``), so the ledger counts them in what it is
worth.

*A layout the kernel rewrites.* The in-bounds fact of a ragged access
``val[r, j]`` is decided against the length of row ``r``, and the disjoint
writes and the dependences of ``val`` are computed over ``[r, j]``. Both hold
of the flat buffer only while the offsets lay every row out inside it and
apart from the others, which the contract checks when the call starts. A
kernel that writes the counts or the offsets its ragged arrays are read
through can break that during the run: a row moved past the end of the buffer,
or two rows moved onto the same cells. Such a kernel gets one ``layout`` fact
per counts family it rewrites (:func:`layout_facts`). isl decides it where the
kernel writes only the offsets, each as the counts lay it out
(``off[r + 1] = off[r] + cnt[r]``) or as a value of its loop variables and the
sizes alone, of which only ``off[0] = 0`` is right whatever the counts, and
refutes it with an instance that writes another. Any other write, a count, a
start read from another array, one under a guard isl cannot state, is asked
by induction over the run: the rows in order (each starting no earlier than
the row before it ends, inside the buffer), which the contract checks when
the call starts, kept by every write wherever they held before it. A write
isl cannot show keeps them leaves the fact ``assumed`` with the reason, and
the kernel's native runs may refute it (:func:`loopty.faithful.layout_fact`):
one that reads a row off its buffer, or leaves two rows on one cell. The
order is not asked where what rests on the layout needs more than it: in a
kernel that writes the offsets and an array of the family, whose cells
``[r, j]`` are one cell of the buffer each only while no row moves, and in
one that writes a row's length inside a loop the length bounds, whose
entries' in-bounds facts are against the length the loop read. The
in-bounds and disjoint-writes facts of the family's ragged arrays rest on it,
as does a fact decided by type through an index read from one of them
(``x[col[r, j]]``), and the ``monotone`` casts of a schedule of the kernel
(:mod:`loopty.schedule`). The ledger then shows them decided under the
layout, and worth no more than it.

*Write disjointness.* Distinct instances of a statement must write distinct
cells, or the loop cannot be run in parallel and the order of the writes is
part of the result. The obligation is the emptiness of the set of pairs of
distinct instances whose writes collide, which isl decides and, when it fails,
witnesses with the two instances. A write through a cell read from an array,
``y[perm[i]] = x[i]``, is a write of any cell to isl, which would refute the
claim with two instances that write no common cell, so the kernel's native
runs decide it instead (:func:`loopty.faithful.collision_fact`). An update,
``y[cell[c, k]] += v``, whose instances can add to one cell owes no distinct
writes: either order of two of its updates gives the sum, and what it owes
is the class of the sum, as a reduction does (:func:`accumulating`).

*Ordering.* The dependence relation is defined from the footprints
(:mod:`loopty.flow`), and the source order has to run every dependence forward
in time. That is the same monotonicity question a schedule has to answer, asked
of the order the body was written in, so the ledger records the baseline that
every later cast is compared against.

*Reduction exactness.* Every reduction, and every update whose instances
can add to one cell, states the exactness class of its accumulation.
``reassoc`` says the sum may be reassociated, which is what licenses a
reduction tree or atomics, and which fixes the tolerance a differential
test is allowed to use. The class is read off the term, so the fact
is ``DECIDED`` by the type rather than by an oracle.

*The postcondition.* The return annotation of a kernel is a claim about its
parameters once the kernel has run. It is emitted as a fact whose term is an
:class:`AfterCall`, and stays ``ASSUMED`` here; a kernel tests it against its
native runs (:func:`loopty.faithful.postcondition_fact`), where it is
``tested``, and that is the status a program's facts that rest on it count.

*What travels into a program.* A program's term records what each call's
contract checks of an array an earlier call wrote, decided under what held at
the call or checked when the program runs (:class:`loopty.term.Requirement`),
and :func:`requirement_facts` states each; a decided one rests on the facts
of the hypotheses it used. :func:`scoped_in_bounds_facts` decides, under
those hypotheses, an in-bounds fact a callee's own term leaves ``assumed``:
a flat ``val[off[r] + j]`` after the call that wrote ``off``.

The in-bounds, disjointness and ordering facts are stated over statement
domains, and a guard narrows a domain only where isl can state it. A conjunct
it cannot (one that reads an array, compares with ``!=``, or compares with a
``Real`` scalar, which isl would read as an integer) leaves the domain wider
than the instances that write, and each such fact lists those conjuncts, with
the reason, under ``unnarrowed`` in its provenance: proved, it holds for the
instances that write too; refuted, its witness may be an instance the guard
masks.

Every id is built by :func:`lanky.ledger.fact_id`: the rule's kind, the
kernel's definition (``module`` and ``line`` as well as ``owner``, which
:class:`loopty.kernel.Kernel` passes), and what the fact is about, as in
``in-bounds:spmv.spmv@102:S0:read:x[col[r, j]]``. A term checked with no
kernel behind it leaves the module and the line out.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any

import islpy as isl
import pymbolic.primitives as prim
from lanky.ledger import Fact, Status, fact_id
from lanky.prelude import FinType, Nat
from lanky.terms import Var, init_args, render, structurally_equal

from loopty import flow
from loopty.obligations import (
    Stated,
    argument_obligation,
    disjoint_writes_obligation,
    distinct_arguments_obligation,
    element_sort_obligation,
    in_bounds_obligation,
    mixed_in_bounds_obligation,
    offset_in_bounds_obligation,
    ordering_obligation,
)
from loopty.oracle import Empty, Monotone, Subset
from loopty.source import Named
from loopty.term import Argument, ArrType, FiberSelector, Term, commutes
from loopty.trace import accesses_in, reductions_in

__all__ = [
    "AfterCall",
    "call_facts",
    "element_sort_facts",
    "facts_for",
    "in_bounds_facts",
    "instance_labels",
    "kernel_definedness_facts",
    "layout_fact_ids",
    "layout_facts",
    "ordering_facts",
    "postcondition_facts",
    "postcondition_id",
    "postcondition_statement",
    "reduction_facts",
    "render_instance",
    "requirement_facts",
    "requirement_id",
    "restatement_id",
    "scoped_in_bounds_facts",
    "write_disjointness_facts",
]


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
    """Render one padded instance tuple as a message names an instance.

    ``y[r] += val[r, j] * x[col[r, j]] (spmv.py:114) at r=2, j=0``: the
    statement by its text and line, and the instance by the source's loops
    (:func:`loopty.source.instances_text`); a statement of a term written by
    hand, which has no text, by its id, ``S1[r=2, j=0]``.

    A witness comes back from isl as a tuple of integers in the padded instance
    space, whose first coordinate is the statement's index. Turning it back into
    the statement's own inames is what makes a rejected schedule's explanation
    about the source rather than about the encoding.
    """
    from loopty.source import instances_text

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


# {{{ in bounds


def _index_type(expr: Any, types: dict[str, Any]) -> Any:
    """The index type of a value used as a subscript, when its type says one.

    ``col[r, j]`` has the element type of ``col``; a scalar parameter has its
    own annotation. Anything else has no type-level bound, and the obligation
    goes to isl instead.
    """
    if isinstance(expr, prim.Subscript) and isinstance(expr.aggregate, prim.Variable):
        declared = types.get(expr.aggregate.name)
        if isinstance(declared, ArrType):
            return declared.dtype
        return None
    if isinstance(expr, prim.Variable):
        declared = types.get(expr.name)
        return declared if isinstance(declared, FinType) else None
    return None


def _typed_by(indices: Sequence[Any], types: dict[str, Any]) -> list[str]:
    """The arrays whose element sorts the by-type rule reads for ``indices``.

    ``col`` for ``x[col[r, j]]``; a scalar parameter of a ``Fin`` sort is a
    value of the call, which no statement writes, and is not listed.
    """
    out: list[str] = []
    for index in indices:
        if isinstance(index, prim.Subscript) and isinstance(
            index.aggregate, prim.Variable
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
    """What a fact decided by type through the indices of ``places`` rests on.

    For every array an index is read from (:func:`_typed_by`), the
    element-sort facts of the writes into it, since the type says what the
    contract checked when the call started and those facts say the term keeps
    it so, and then the layout fact of a ragged one whose layout the term
    rewrites, since the element is read from a cell of a row that the layout
    is to keep inside its buffer (:func:`layout_facts`).
    """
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
    """Whether every point of ``Fin[bound]`` is a point of ``Fin[size]``.

    The same bound, or two whose difference ``size - bound`` is never
    negative: two numbers, ``Fin[120]`` inside ``Fin[240]``, or two affine
    bounds over the sizes, ``Fin[n]`` inside ``Fin[n + 1]``, which isl decides
    for every size that is not negative. Anything else is not decided here.
    """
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
    """Explain why every index is in bounds by type, or return ``None``.

    The rule is the index-type homomorphism doing its job: a value of type
    ``Fin[m]`` is a point of ``Fin[m]``, so indexing an axis of size ``m`` with
    it needs no proof, and nor does indexing a longer axis, whose points
    include every point of ``Fin[m]`` (:func:`_within`: ``Fin[120]`` into an
    axis of 240). Every axis has to be justified this way for the access to
    skip the oracle, and a ragged axis never is, because its bound depends on
    the row and no element type can state that.
    """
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


def _fiber_access(
    inames: tuple[str, ...], domain: isl.Set, indices: tuple[Any, ...],
    cells: isl.Set, selectors: dict[str, Any],
) -> isl.Map | None:
    """Read one instance's immutable selector at the same point as its fiber.

    Only a successful subset proof uses this identification. A different
    selector or an unproved access remains eligible for a concrete check.
    Dependence maps between different iterations keep their usual widening.
    """
    here = [
        (name, selectors[name]) for name in domain.get_var_names(isl.dim_type.param)
        if name in selectors
    ]
    if not here:
        return None
    coordinates = tuple(
        next((Var(name) for name, expr in here if structurally_equal(expr, index)),
             index)
        for index in indices
    )
    relation = flow.access_relation(inames, domain, coordinates)
    reached, available = _align_both(relation.range(), cells)
    return relation if reached.is_subset(available) else None


def in_bounds_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None,
    include_temporaries: bool = False,
) -> list[Fact]:
    """One fact per array access: the cells it reaches are cells the array has.

    The fact's id names the access, ``S1:read:x[r - 1]``, and not the domain it
    runs over, while the collector can list one access over several: the body's
    and the guard's, a reduction's, and the reads a ragged layout makes (the
    offsets a ragged access reads through, the bound of a ragged loop). The
    ledger keeps one fact per id, so two facts for one access would leave the
    later in place of the earlier, whatever the earlier said: ``x[r - 1]``
    read directly and again in a sum over ``q < r`` would be reported in
    bounds from the sum, where ``r >= 1``, with the direct read of ``x[-1]``
    gone from the ledger. The domains of one access are therefore gathered
    into one obligation, about the union of the cells they reach.

    A read a ragged layout makes is an access the source never writes, so its
    fact says what it serves: ``off[r], the start of row r that val[r, j] is
    flattened through, is in bounds ...``, or ``cnt[r], the length of row r
    that bounds the loop over j, is in bounds ...``, and ``layout`` in its
    provenance says the same. Without that a refuted one names a read nobody
    can find in the kernel.

    A fact decided by type through an array the term writes rests on the
    element-sort facts of the writes into it (:func:`element_sort_facts`):
    the type says what the contract checked when the call started, and those
    facts say the term keeps it so. The fact of an access to a ragged array
    whose layout the term rewrites rests on that layout's fact
    (:func:`layout_facts`), since it is decided against the row, and so does
    a fact decided by type through an index read from such an array
    (``x[col[r, j]]``), since the element is read from a cell of the row.

    A read of a constant table (:mod:`loopty.table`) is an access like any
    other, decided over the table's shape.

    The terms of a sum over a ``Fin`` of a number, which the trace adds up
    one by one (:attr:`loopty.term.Stmt.unrolled`), make one access each:
    ``reduce_sum(Ft[3 * x + d, k, c] * ... for d in Fin[3])`` reads
    ``Ft[3*x + 0, k, c]``, ``Ft[3*x + 1, k, c]`` and ``Ft[3*x + 2, k, c]``.
    Those are gathered into the access the source writes, with one fact,
    ``Ft[3*x + d, k, c] is in bounds for every d in Fin(3) and every instance
    of Fe[x, ...] = reduce_sum(...) (hexahedra.py:207)``, about the cells all
    three reach (:func:`_gathered_over_unrolled`).

    A fact names the statement as a message does, by its text and line
    (:class:`loopty.source.Named`); its id names it by the term's id, which
    stays the same when a line moves.
    """
    from loopty.table import table_type

    types = dict(term.params)
    if include_temporaries:
        types.update(term.temporaries)
    else:
        types.update(
            (name, typ) for name, typ in term.temporaries if typ.layout is not None
        )
    types.update(
        (name, table_type(values, for_indices=True)) for name, values in term.tables
    )
    # The rows of a family whose offsets nobody declares, which a row's length
    # read as a size selects from (flow.row_selections).
    implicit = flow.implicit_rows(term)
    types.update(
        (family, typ) for family, typ in implicit.items() if family not in types
    )
    sizes = flow.size_names(term)
    sorts = _element_sort_ids(term, owner, module=module, line=line)
    layouts = layout_fact_ids(
        term, owner, module=module, line=line, need="layout-in-bounds"
    )
    # One table for the whole term: the cells an array has and the cells an
    # access reaches are two isl sets that get compared, so both have to call
    # ``cnt[r]`` by the parameter the statement domains already use.
    reflections = term.reflections
    written = {stmt.assignee.array for stmt in term.stmts}
    selectors = {
        name: expr.then for name, expr in term.reflected
        if isinstance(expr, FiberSelector)
        and all(access.array not in written for access in accesses_in(expr))
    }
    families = _rewritten_layouts(term)
    stmt_name = _names(term)
    facts: list[Fact] = []
    for stmt in term.stmts:
        listed: dict[
            tuple[str, str, str],
            list[tuple[tuple[Any, ...], tuple[str, ...], isl.Set]],
        ] = {}
        selected = flow.row_selections(stmt, term) if implicit else ()
        for array, indices, kind, inames, domain in (
            *flow.statement_accesses(stmt, term),
            *(layout.read for layout in selected),
        ):
            if not isinstance(types.get(array), ArrType) or array == term.result:
                # A rule's result is the one cell its value is written into,
                # which the rule's body never names.
                continue
            text = _access_text(array, indices)
            listed.setdefault((array, kind, text), []).append(
                (tuple(indices), inames, domain)
            )
        roles = _layout_roles(stmt, term)
        listed, over = _gathered_over_unrolled(stmt, listed, types, roles, sizes)
        masked = _masked_reads(stmt)
        for (array, kind, text), places in listed.items():
            arrtype = types[array]
            indices = places[0][0]
            unrolled = over.get((array, kind, text))
            each = "" if unrolled is None else " for every {} in Fin({})".format(
                *unrolled
            )
            # "for every d in Fin(3) and every instance of y[i] = ... (f.py:3)":
            # the binder first, which a table that cuts the row keeps on screen
            instances = (
                f"{each}{' and' if each else ' for'} every instance of "
                f"{stmt_name(stmt.id)}"
            )
            identifier = fact_id(
                "in-bounds",
                owner,
                module=module,
                line=line,
                detail=f"{stmt.id}:{kind}:{text}",
            )
            role = roles.get((array, kind, text))
            subject = text if role is None else f"{text}, {role},"
            layout = {} if role is None else {"layout": role}
            behind = None
            for _indices, inames, domain in places if families else ():
                behind = _read_behind(term, stmt, array, inames, domain, families)
                if behind is not None:
                    break
            if behind is not None:
                facts.append(
                    Fact(
                        id=identifier,
                        kind="in-bounds",
                        statement=f"{subject} is in bounds{instances}",
                        term=None,
                        status=Status.ASSUMED,
                        provenance={"reason": behind, **layout},
                        where=stmt.where,
                        owner=owner,
                        rests_on=layouts.get(array, ()),
                    )
                )
                continue
            reasons = [
                _justified_by_type(place[0], arrtype, types) for place in places
            ]
            reason = reasons[0] if None not in reasons else None
            if reason is not None:
                rests_on = _by_type_rests_on(
                    [place[0] for place in places], types, sorts, layouts
                )
                rests_on += layouts.get(array, ())
                facts.append(
                    Fact(
                        id=identifier,
                        kind="in-bounds",
                        statement=f"{subject} is in bounds by type ({reason})",
                        term=None,
                        status=Status.DECIDED,
                        decided_by="type",
                        provenance={
                            "rule": "index type",
                            "reason": reason,
                            **layout,
                        },
                        where=stmt.where,
                        owner=owner,
                        rests_on=rests_on,
                    )
                )
                continue
            mixed = _mixed_fact(
                term,
                stmt,
                places,
                arrtype,
                types,
                identifier=identifier,
                subject=subject,
                text=text,
                array=array,
                owner=owner,
                layout=layout,
                rests_on=(
                    *_by_type_rests_on(
                        [place[0] for place in places], types, sorts, layouts
                    ),
                    *layouts.get(array, ()),
                ),
            )
            if mixed is not None:
                facts.append(mixed)
                continue
            offset = _offset_fact(
                term,
                stmt,
                places,
                arrtype,
                types,
                identifier=identifier,
                subject=subject,
                text=text,
                array=array,
                owner=owner,
                layout=layout,
                sorts=sorts,
                layouts=layouts,
            )
            if offset is not None:
                facts.append(offset)
                continue
            from loopty._isl_quota import isl_quota

            try:
                with isl_quota(label="typing.in_bounds_facts"):
                    widened = False
                    reached = None
                    described = flow.cell_set(
                        arrtype, indices, reflections=reflections
                    )
                    for place_indices, inames, domain in places:
                        relation = flow.access_relation(
                            inames, domain, place_indices
                        )
                        if (
                            selectors
                            and arrtype.domain is not None
                            and _is_widened(relation, place_indices)
                        ):
                            matched = _fiber_access(
                                inames, domain, place_indices, described, selectors
                            )
                            if matched is not None:
                                relation = matched
                        widened = widened or _is_widened(relation, place_indices)
                        part = relation.range()
                        if reached is not None:
                            reached, part = _align_both(reached, part)
                            part = reached.union(part).coalesce()
                        reached = part
                    reached, cells = _align_both(reached, described)
                    reached = flow.assume_sizes(reached, sizes)
                    cells = flow.assume_sizes(cells, sizes)
            except Exception as exc:  # noqa: BLE001 - an unstatable rule is ASSUMED
                facts.append(
                    Fact(
                        id=identifier,
                        kind="in-bounds",
                        statement=f"{subject} is in bounds{each}",
                        term=None,
                        status=Status.ASSUMED,
                        provenance={"reason": f"no isl form: {exc}", **layout},
                        where=stmt.where,
                        owner=owner,
                    )
                )
                continue
            if widened:
                facts.append(
                    Fact(
                        id=identifier,
                        kind="in-bounds",
                        statement=f"{subject} is in bounds{each}",
                        term=None,
                        status=Status.ASSUMED,
                        provenance={
                            "reason": (
                                "the index is not quasi-affine and its type does "
                                "not bound it, so isl is not asked"
                            ),
                            **layout,
                        },
                        where=stmt.where,
                        owner=owner,
                    )
                )
                continue
            exact = _exact_guard_places(stmt)
            wide = any(id(place[2]) not in exact for place in places)
            masks = masked.get((array, text), ())
            facts.append(
                Fact(
                    id=identifier,
                    kind="in-bounds",
                    statement=f"{subject} is in bounds{instances}",
                    term=Subset(
                        reached,
                        cells,
                        description=f"cells {text} reaches are cells {array} has",
                        labels=tuple(f"a{k}" for k in range(len(indices))),
                        lean=Stated(
                            partial(
                                in_bounds_obligation,
                                term,
                                tuple(places),
                                described,
                                array,
                                text,
                            )
                        ),
                    ),
                    status=Status.ASSUMED,
                    provenance={
                        "access": text,
                        "statement": stmt.id,
                        **layout,
                        **_unnarrowed(stmt, wide=wide, masks=masks),
                    },
                    where=stmt.where,
                    owner=owner,
                    rests_on=layouts.get(array, ()),
                )
            )
    return facts


def _gathered_over_unrolled(
    stmt: Any,
    listed: dict[tuple[str, str, str], list[Any]],
    types: dict[str, Any],
    roles: Mapping[tuple[str, str, str], str],
    sizes: Any,
) -> tuple[dict[tuple[str, str, str], list[Any]], dict[tuple[str, str, str], Any]]:
    """``listed`` with the accesses of an unrolled sum's terms gathered into one.

    ``listed`` is :func:`in_bounds_facts`'s, each access of ``stmt`` by
    ``(array, kind, text)`` with the places it is made at. Where the
    statement adds up the terms of a sum over a ``Fin`` of a number
    (:attr:`loopty.term.Stmt.unrolled`), say ``(d, 3)``, the accesses of one
    array that differ only in integers, which run as ``a * d + b`` over ``d =
    0, 1, 2`` in the order the terms were added (``Ft[3*x + 0, k, c]``,
    ``Ft[3*x + 1, k, c]``, ``Ft[3*x + 2, k, c]``; ``G[0 + d, ...]``, ``G[3 +
    d, ...]``, ``G[6 + d, ...]`` over ``x``), are one access, ``Ft[3*x + d,
    k, c]`` or ``G[3*x + d, ...]``, as the source writes it, made at all
    their places. Returned with ``(binder, count)`` for each access so
    gathered, by its key.

    Only accesses to a dense array whose indices isl reads are gathered.
    One decided by type, through a ragged row or through an element of an
    index array keeps its fact, whose reason is its own, and so does a group
    whose binder names something the access already reads.
    """
    if not stmt.unrolled:
        return listed, {}
    groups: dict[tuple[str, str, str], list[tuple[Any, Any, list[int]]]] = {}
    for key, places in listed.items():
        array, kind, _ = key
        arrtype = types[array]
        indices = places[0][0]
        if (
            any(arrtype.ragged)
            or key in roles
            or len({_access_text(array, place[0]) for place in places}) != 1
            or any(_justified_by_type(place[0], arrtype, types) for place in places)
            or _mixed_axes(indices, arrtype, types) is not None
        ):
            continue
        leaves: list[int] = []
        holed = _holed(tuple(indices), leaves)
        if not leaves:
            continue
        groups.setdefault((array, kind, _access_text(array, holed)), []).append(
            (key, holed, leaves)
        )
    taken = {*stmt.inames, *(str(size) for size in sizes)}
    gathered: dict[tuple[str, str, str], tuple[tuple[str, str, str], Any]] = {}
    over: dict[tuple[str, str, str], Any] = {}
    for (array, kind, skeleton), members in groups.items():
        names = taken | set(re.findall(r"[A-Za-z_][A-Za-z_0-9]*", skeleton))
        for binder, count in stmt.unrolled:
            if len(members) != count or count < 2 or binder in names:
                continue
            forms = _progression([leaves for _, _, leaves in members])
            if forms is None:
                continue
            indices = _filled(members[0][1], forms, binder)
            merged = (array, kind, _access_text(array, indices))
            for key, _, _ in members:
                gathered[key] = (merged, members[0][0])
            over[merged] = (binder, count)
            break
    if not gathered:
        return listed, {}
    out: dict[tuple[str, str, str], list[Any]] = {}
    for key, places in listed.items():
        if key not in gathered:
            out[key] = places
            continue
        merged, _first = gathered[key]
        out.setdefault(merged, []).extend(places)
    return out, over


def _holed(expr: Any, leaves: list[int]) -> Any:
    """``expr`` with each integer in it a hole, the integers appended to ``leaves``."""
    if isinstance(expr, bool):
        return expr
    if isinstance(expr, int):
        leaves.append(expr)
        return prim.Variable(f"_hole{len(leaves) - 1}")
    if isinstance(expr, tuple):
        return tuple(_holed(item, leaves) for item in expr)
    if isinstance(expr, prim.ExpressionNode) and not isinstance(expr, prim.Variable):
        return type(expr)(*(_holed(arg, leaves) for arg in init_args(expr)))
    return expr


def _progression(lists: Sequence[Sequence[int]]) -> list[tuple[int, int]] | None:
    """Each position's ``(a, b)``: its integers are ``a * v + b``, ``v = 0, 1, ...``.

    ``None`` where a position's do not, or where none moves. Tried in the
    order given, the order the terms were added, and then sorted.
    """
    for order in (list(lists), sorted(lists)):
        forms = []
        for position in range(len(order[0])):
            values = [leaves[position] for leaves in order]
            step, start = values[1] - values[0], values[0]
            if any(value != step * v + start for v, value in enumerate(values)):
                break
            forms.append((step, start))
        else:
            if any(step for step, _ in forms):
                return forms
    return None


def _filled(holed: Any, forms: Sequence[tuple[int, int]], binder: str) -> Any:
    """``holed`` with each hole ``a * binder + b``, as :func:`_progression` read it."""
    if isinstance(holed, prim.Variable) and holed.name.startswith("_hole"):
        step, start = forms[int(holed.name.removeprefix("_hole"))]
        if not step:
            return start
        var = prim.Variable(binder)
        moved = var if step == 1 else prim.Product((step, var))
        return moved if not start else prim.Sum((moved, start))
    if isinstance(holed, tuple):
        return tuple(_filled(item, forms, binder) for item in holed)
    if isinstance(holed, prim.ExpressionNode) and not isinstance(holed, prim.Variable):
        return type(holed)(*(_filled(arg, forms, binder) for arg in init_args(holed)))
    return holed


def _mixed_axes(
    indices: Sequence[Any], arrtype: ArrType, types: dict[str, Any]
) -> tuple[list[tuple[int, Any, str]], list[int]] | None:
    """The axes of an access in bounds by type, and the affine others; ``None`` else.

    ``X[cell[c, i], d]``: the first axis is indexed by an element of ``cell``,
    whose sort ``Fin[nv]`` is the axis's (or lies inside it, :func:`_within`),
    and the second by an affine
    expression isl reads. Each typed axis comes as
    ``(axis, the index's sort bound, the reason)``. An array with a ragged
    axis, whose bound is the row's, is left to the rules that read rows, and
    an access with no typed axis, or one typed on every axis, to the others.
    """
    if any(arrtype.ragged) or arrtype.domain is not None:
        return None
    if len(indices) != len(arrtype.axes):
        return None
    typed: list[tuple[int, Any, str]] = []
    affine: list[int] = []
    for axis, index in enumerate(indices):
        declared = _index_type(index, types)
        if isinstance(declared, FinType) and _within(
            declared.bound, arrtype.axes[axis]
        ):
            reason = _sort_reason(index, declared, arrtype.axes[axis])
            typed.append((axis, declared.bound, reason))
            continue
        try:
            flow.expr_text(index, None, None)
        except (flow.NonAffine, ValueError):
            return None
        affine.append(axis)
    if not typed or not affine:
        return None
    return typed, affine


def _mixed_fact(
    term: Term,
    stmt: Any,
    places: Sequence[tuple[tuple[Any, ...], tuple[str, ...], Any]],
    arrtype: ArrType,
    types: dict[str, Any],
    *,
    identifier: str,
    subject: str,
    text: str,
    array: str,
    owner: str,
    layout: dict[str, Any],
    rests_on: tuple[str, ...],
) -> Fact | None:
    """The in-bounds fact of an access with mixed subscripts, or ``None``.

    The axes indexed by a value of their own sort are in bounds by type, and
    isl decides the affine others, over the cells the access reaches there
    (see :func:`_mixed_axes`). The fact rests on what a fact decided by type
    rests on, the element-sort facts of the arrays its indices are read
    from. Lean states the whole access, with what the type says of each
    typed index as a hypothesis (:func:`loopty.obligations.mixed_in_bounds_obligation`).

    An access a statement makes twice over one domain, ``x[0, 0]`` read for
    two entries of a Jacobian once a called kernel is inlined, is one place;
    an access over several domains is left to the rules after this one.
    """
    places = _distinct_places(places)
    if len(places) != 1:
        return None
    (place_indices, inames, domain) = places[0]
    found = _mixed_axes(place_indices, arrtype, types)
    if found is None:
        return None
    typed, affine = found
    sizes = flow.size_names(term)
    kept = tuple(place_indices[axis] for axis in affine)
    virtual = ArrType(
        axes=tuple(arrtype.axes[axis] for axis in affine),
        dtype=arrtype.dtype,
        ragged=(False,) * len(affine),
    )
    try:
        relation = flow.access_relation(inames, domain, kept)
        described = flow.cell_set(virtual, kept, reflections=term.reflections)
        reached, cells = _align_both(relation.range(), described)
        reached = flow.assume_sizes(reached, sizes)
        cells = flow.assume_sizes(cells, sizes)
    except Exception:  # noqa: BLE001 - left to the rules after this one
        return None
    reason = ", ".join(said for _axis, _bound, said in typed)
    return Fact(
        id=identifier,
        kind="in-bounds",
        statement=(
            f"{subject} is in bounds for every instance of "
            f"{_names(term)(stmt.id)} ({reason}, by type)"
        ),
        term=Subset(
            reached,
            cells,
            description=(
                f"cells {text} reaches on its affine axes are cells {array} has"
            ),
            labels=tuple(f"a{axis}" for axis in affine),
            lean=Stated(
                partial(
                    mixed_in_bounds_obligation,
                    term,
                    places[0],
                    tuple((axis, bound) for axis, bound, _said in typed),
                    flow.cell_set(arrtype, place_indices, reflections=term.reflections),
                    text,
                )
            ),
        ),
        status=Status.ASSUMED,
        provenance={
            "access": text,
            "statement": stmt.id,
            "rule": "index type and isl",
            "by_type": reason,
            **layout,
        },
        where=stmt.where,
        owner=owner,
        rests_on=rests_on,
    )


def _cell_bounds(
    cell: Any, types: dict[str, Any]
) -> tuple[Any, Any, str, str | None] | None:
    """What a cell of an index array holds by its sort: ``(low, high, said, name)``.

    ``high`` is excluded. ``Fin[m]`` holds ``0 .. m - 1``, which the contract
    checks when the call starts and the element-sort facts of the writes keep
    (``name`` is the array, whose facts the fact rests on). A numpy integer
    sort holds its dtype's range, which a native array of that dtype cannot
    leave, written or not (``name`` is ``None``). Anything else, ``None``.
    """
    import numpy as np

    from loopty.contract import _base_sort

    if not (
        isinstance(cell, prim.Subscript) and isinstance(cell.aggregate, prim.Variable)
    ):
        return None
    name = cell.aggregate.name
    declared = types.get(name)
    if not isinstance(declared, ArrType):
        return None
    sort = _base_sort(declared.dtype)
    if isinstance(sort, FinType):
        return 0, sort.bound, f"{render(cell)} : {sort}", name
    try:
        dtype = np.dtype(sort)
    except TypeError:
        return None
    if dtype.kind not in "iu":
        return None
    info = np.iinfo(dtype)
    return int(info.min), int(info.max) + 1, f"{render(cell)} : {dtype}", None


def _offset_fact(
    term: Term,
    stmt: Any,
    places: Sequence[tuple[tuple[Any, ...], tuple[str, ...], Any]],
    arrtype: ArrType,
    types: dict[str, Any],
    *,
    identifier: str,
    subject: str,
    text: str,
    array: str,
    owner: str,
    layout: dict[str, Any],
    sorts: Mapping[str, tuple[str, ...]],
    layouts: Mapping[str, tuple[str, ...]],
) -> Fact | None:
    """The in-bounds fact of an access that does arithmetic on index cells, or ``None``.

    ``x[idx[i] + 1]`` with ``idx`` of ``Fin[m]`` elements reaches the cells
    ``1 .. m``: each cell an index reads becomes a dimension of the points,
    over the range its sort gives it (:func:`_cell_bounds`), and isl decides
    the access over those points, as it does an affine one. That holds
    natively only where the index arithmetic does not wrap in the numpy
    integer it is computed in, which a call checks at its sizes
    (:func:`loopty.refusal.subscript_spans`). The fact rests on the
    element-sort facts of the ``Fin`` arrays read, as a fact decided by type
    does. An array with a ragged axis or a domain, an access over several
    domains, and an index with arithmetic isl does not read even then, are
    left to the rules after this one.
    """
    from loopty.idx import Reflections

    if any(arrtype.ragged) or arrtype.domain is not None or layout:
        return None
    places = _distinct_places(places)
    if len(places) != 1:
        return None
    (place_indices, inames, domain) = places[0]
    if len(place_indices) != len(arrtype.axes):
        return None
    sizes = flow.size_names(term)
    try:
        taken = {
            *inames,
            *domain.get_var_names(isl.dim_type.param),
            *sizes,
            *(name for name, _ in term.params),
        }
        table = Reflections(reserved=taken)
        reflected: dict[str, Any] = {}
        texts = [
            flow.expr_text(index, None, reflected, table) for index in place_indices
        ]
        if not reflected or any(
            structurally_equal(index, cell)
            for index in place_indices
            for cell in reflected.values()
        ):
            # No arithmetic on a cell, or an index that is a cell alone, which
            # the rules by type state as they always have.
            return None
        bounds = []
        for name, cell in reflected.items():
            found = _cell_bounds(cell, types)
            if found is None:
                return None
            low, high, said, written_name = found
            bounds.append((name, cell, low, high, said, written_name))
        constraints = []
        for name, _cell, low, high, _said, _written in bounds:
            low_text = flow.expr_text(low, None, None)
            high_text = flow.expr_text(high, None, None)
            constraints.append(f"{low_text} <= {name} < {high_text}")
        dims = [*inames, *(name for name, *_ in bounds)]
        free: set[str] = set()
        for piece in (*texts, *constraints):
            free |= flow.free_names(piece)
        params = sorted(free - set(dims))
        head = f"[{', '.join(params)}] -> " if params else ""
        relation = isl.Map(
            f"{head}{{ [{', '.join(dims)}] -> [{', '.join(texts)}] : "
            f"{' and '.join(constraints)} }}"
        )
        extended = domain.add_dims(isl.dim_type.set, len(bounds))
        for k, (name, *_rest) in enumerate(bounds):
            extended = extended.set_dim_name(
                isl.dim_type.set, len(inames) + k, name
            )
        relation = relation.intersect_domain(
            flow._align(extended, relation.get_space())
        )
        described = flow.cell_set(arrtype, place_indices, reflections=term.reflections)
        reached, cells = _align_both(relation.range(), described)
        reached = flow.assume_sizes(reached, sizes)
        cells = flow.assume_sizes(cells, sizes)
        if not reached.is_bounded():
            return None
        known = {
            *sizes,
            *(name for name, typ in term.params if not isinstance(typ, ArrType)),
        } - {name for name, _expr in term.reflected}
        if any(
            name not in known
            for found in (reached, cells)
            for name in found.get_var_names(isl.dim_type.param)
        ):
            # A row's length or another value read from the data: the
            # obligation is left to the rules that read rows.
            return None
    except Exception:  # noqa: BLE001 - left to the rules after this one
        return None
    reason = ", ".join(said for *_rest, said, _written in bounds)
    rested = [written for *_rest, written in bounds if written is not None]
    rests_on = tuple(
        dict.fromkeys(
            [
                *(sort_id for name in rested for sort_id in sorts.get(name, ())),
                *(layout_id for name in rested for layout_id in layouts.get(name, ())),
                *layouts.get(array, ()),
            ]
        )
    )
    return Fact(
        id=identifier,
        kind="in-bounds",
        statement=(
            f"{subject} is in bounds for every instance of "
            f"{_names(term)(stmt.id)} ({reason}, by type and isl)"
        ),
        term=Subset(
            reached,
            cells,
            description=f"cells {text} reaches, its cells in their sorts, are "
            f"cells {array} has",
            labels=tuple(f"a{k}" for k in range(len(place_indices))),
            lean=Stated(
                partial(
                    offset_in_bounds_obligation,
                    term,
                    places[0],
                    tuple((cell, low, high) for _n, cell, low, high, *_ in bounds),
                    described,
                    text,
                )
            ),
        ),
        status=Status.ASSUMED,
        provenance={
            "access": text,
            "statement": stmt.id,
            "rule": "index type and isl",
            "by_type": reason,
            **layout,
        },
        where=stmt.where,
        owner=owner,
        rests_on=rests_on,
    )


def _distinct_places(
    places: Sequence[tuple[tuple[Any, ...], tuple[str, ...], Any]],
) -> list[tuple[tuple[Any, ...], tuple[str, ...], Any]]:
    """``places`` without repeats: one access text over the same loops and domain.

    The places of one access are gathered by its text, so their indices print
    alike; two of them are one place when their loops are the same and isl
    finds their domains equal.
    """
    distinct: list[tuple[tuple[Any, ...], tuple[str, ...], Any]] = []
    for place in places:
        _indices, inames, domain = place
        repeated = False
        for _seen, seen_inames, seen_domain in distinct:
            if tuple(inames) != tuple(seen_inames):
                continue
            try:
                repeated = bool(domain.is_equal(seen_domain))
            except Exception:  # noqa: BLE001 - spaces isl cannot compare differ
                repeated = False
            if repeated:
                break
        if not repeated:
            distinct.append(place)
    return distinct


def _access_text(array: str, indices: Sequence[Any]) -> str:
    """``val[r, j]``: an access as the ledger writes it."""
    return f"{array}[{', '.join(render(i) for i in indices)}]"


def _layout_roles(stmt: Any, term: Term) -> dict[tuple[str, str, str], str]:
    """What each read a ragged layout makes is to the accesses and loops it serves.

    Keyed as :func:`in_bounds_facts` keys an access, ``(array, kind, text)``.
    The value reads ``the start of row r that val[r, j] is flattened through``
    for a read the flat index makes, ``the length of row r that bounds the loop
    over j`` for a ragged loop's bound read from the counts, and ``the end of
    row r whose length bounds the loop over j`` for one computed from the
    offsets (:func:`loopty.flow.layout_reads`). A read that is several of those
    gets one clause each, joined, and opens with ``read directly and as`` when
    the statement also spells the read itself.
    """
    spelled = {
        (array, kind, _access_text(array, indices))
        for array, indices, kind, _inames, _domain in flow.source_accesses(
            stmt, term
        )
    }
    served: dict[tuple[str, str, str], dict[tuple[str, str, str], list[str]]] = {}
    for layout in (*flow.layout_reads(stmt, term), *flow.row_selections(stmt, term)):
        array, indices, kind, _inames, _domain = layout.read
        key = (array, kind, _access_text(array, indices))
        if layout.access is not None:
            how = "index"
            users = [_access_text(layout.access[0], layout.access[1])]
        else:
            how = "bound"
            users = list(layout.loops)
        clause = served.setdefault(key, {}).setdefault(
            (how, layout.part, render(layout.row)), []
        )
        clause.extend(user for user in users if user not in clause)
    out: dict[tuple[str, str, str], str] = {}
    for key, clauses in served.items():
        role = _listed(
            [
                _layout_clause(how, part, row, users)
                for (how, part, row), users in clauses.items()
            ]
        )
        out[key] = f"read directly and as {role}" if key in spelled else role
    return out


def _layout_clause(how: str, part: str, row: str, users: Sequence[str]) -> str:
    """One clause of :func:`_layout_roles`: what a layout read is to its users."""
    if how == "index":
        verb = "is" if len(users) == 1 else "are"
        spelled = _listed(users)
        return f"the {part} of row {row} that {spelled} {verb} flattened through"
    loops = (
        "a loop"
        if not users
        else f"the loop over {users[0]}"
        if len(users) == 1
        else f"the loops over {_listed(users)}"
    )
    if part == "extent":
        return f"a value read to bound {loops}"
    if part == "size":
        return f"a read for the length of row {row}, which the body reads as a size"
    if part == "size-row":
        return f"the index of row {row}, whose length the body reads as a size"
    if part == "rows":
        return (
            f"row {row} of the ragged family, whose length the body reads as a "
            "size from offsets the lowering adds"
        )
    if part == "length":
        return f"the length of row {row} that bounds {loops}"
    if part == "row":
        return f"the index of the row whose length bounds {loops}"
    return f"the {part} of row {row} whose length bounds {loops}"


def _listed(items: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    if len(items) < 3:
        return " and ".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _names(term: Term) -> Named:
    """``term``'s statements as a message names them: ``y[r] = ... (f.py:3)``.

    By the source's text and line, and a statement loopty adds by what it
    is (:class:`loopty.source.Named`); a call and an array by their paths.
    """
    from loopty.handles import statement_names

    return statement_names(term)


def _unnarrowed(
    stmt: Any, wide: bool = True, masks: Sequence[tuple[str, str]] = ()
) -> dict[str, Any]:
    """The provenance of a fact stated over a domain its guard left wide.

    A guard conjunct isl cannot state (:attr:`loopty.term.Stmt.unnarrowed`)
    does not narrow the statement's domain, so the domain over-approximates
    the instances that write, and a fact about it is about instances the guard
    masks as well. Proved, it holds for the instances that write all the same;
    refuted, its witness may be one of the masked ones. The fact records which
    conjuncts were left out, and why, under ``unnarrowed``.

    A read in a sum's term that the generator's clause masks is the same
    case, one level down: the sum's domain holds the points the clause's
    unstated part excludes (:attr:`loopty.term.Reduction.unnarrowed`), where
    the term reads nothing. ``masks`` are those conjuncts, of every sum around
    the read (:func:`_masked_reads`), and are listed after the statement's,
    which ``wide`` says apply.
    """
    entries = list(stmt.unnarrowed) if wide else []
    entries += [mask for mask in masks if mask not in entries]
    if not entries:
        return {}
    return {
        "unnarrowed": [{"conjunct": conjunct, "why": why} for conjunct, why in entries]
    }


def _masked_reads(stmt: Any) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """The reads a sum's masked term makes in ``stmt``, with the conjuncts masking each.

    By ``(array, text)``, as :func:`in_bounds_facts` names an access. A sum
    whose generator's clause has a part its domain cannot state keeps the
    part in its term, ``t if c else 0`` (:class:`loopty.trace.Masked`), and
    ``t`` reads only where ``c`` holds; a sum nested in such a term is under
    the outer mask too. The condition's own reads are made at every point of
    the sum's domain, which is where the fact is stated, and are not masked
    by it: a read the condition makes is left out, as a guard's own read is
    (:func:`_exact_guard_places`).
    """
    from loopty.term import Reduction
    from loopty.trace import Masked, _index_tuple

    masked: dict[tuple[str, str], list[tuple[str, str]]] = {}
    plain: set[tuple[str, str]] = set()

    def visit(node: Any, masks: tuple[tuple[str, str], ...]) -> None:
        if isinstance(node, Reduction):
            body = node.body
            if isinstance(body, Masked) and node.unnarrowed:
                inner = (*masks, *node.unnarrowed)
                for access in accesses_in(body.condition, into_reductions=False):
                    text = _access_text(access.array, access.indices)
                    plain.add((access.array, text))
                visit(body.condition, masks)
                visit(body.then, inner)
                return
            visit(body, masks)
            return
        if isinstance(node, prim.Subscript) and isinstance(
            node.aggregate, prim.Variable
        ):
            if masks:
                name = node.aggregate.name
                key = (name, _access_text(name, _index_tuple(node.index)))
                known = masked.setdefault(key, [])
                known.extend(mask for mask in masks if mask not in known)
            visit(node.index, masks)
            return
        if isinstance(node, prim.ExpressionNode):
            for arg in init_args(node):
                visit(arg, masks)
        elif isinstance(node, tuple | list):
            for item in node:
                visit(item, masks)

    for source in (stmt.expr, tuple(stmt.assignee.indices), stmt.guard):
        if source is not None:
            visit(source, ())
    return {key: masks for key, masks in masked.items() if key not in plain}


def _exact_guard_places(stmt: Any) -> set[int]:
    """The domains a guard of ``stmt`` is read over that hold no masked point, by id.

    A condition of the statement's path is asked where the ones before it
    held, and read over the loop nest narrowed by those isl states
    (:attr:`loopty.term.Stmt.path`): that is where it is asked, unless a
    condition before it has a conjunct the statement lists as unnarrowed.
    ``if flag[i] > 0.0:`` reads ``flag[i]`` at every point of the loops,
    which is its domain, whatever the statement's own domain leaves wide.
    A guard with no path, of a term written by hand, is read over the loop
    nest, which is where it is asked.
    """
    from loopty.trace import _shown

    exact = {id(stmt.loop_domain)} if stmt.loop_domain is not None else set()
    unstated = {conjunct for conjunct, _why in stmt.unnarrowed}
    widened = False
    for condition, domain in stmt.path:
        if not widened:
            exact.add(id(domain))
        widened = widened or any(
            _shown(part) in unstated for part in _conjuncts_of(condition)
        )
    return exact


def _conjuncts_of(condition: Any) -> list[Any]:
    """The conjuncts of a path condition, as the statement lists unnarrowed ones."""
    if isinstance(condition, prim.LogicalAnd):
        return [part for child in condition.children for part in _conjuncts_of(child)]
    return [condition]


def _is_widened(relation: isl.Map, indices: Sequence[Any]) -> bool:
    """Whether the access map was widened to every cell rather than computed.

    :func:`loopty.flow.access_relation` widens a non-affine index, which is the
    right answer for a dependence and the wrong one for an obligation: isl would
    happily refute a claim about a cell the access never reaches. The widened map
    is recognizable because its range is unbounded.
    """
    try:
        return not relation.range().is_bounded()
    except Exception:  # pragma: no cover - isl always answers this
        return False


# }}}


# {{{ element sorts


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


def element_sort_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None,
    naturals: bool = False,
) -> list[Fact]:
    """One fact per finite-index store, also natural-number stores when requested.

    The value written is a point of the sort, which is what keeps the by-type
    rule for an index read from the array sound once the kernel has written
    it (see the module docstring). isl decides it when the value is
    quasi-affine: the instances that write a value outside the sort are none,
    and a refutation names one, at the sizes it was read off at. A value read
    from an array of the same element sort, or a scalar of that sort, is a
    point of it by type, and the fact rests on the element-sort facts of the
    writes into that array, and on its layout fact when the term rewrites the
    layout of its rows (:func:`layout_facts`). Anything else is ``assumed``,
    with the reason.
    """
    types = dict(term.params)
    types.update(term.temporaries)
    sizes = flow.size_names(term)
    reflections = term.reflections
    sorts = _element_sort_ids(term, owner, module=module, line=line, naturals=naturals)
    layouts = layout_fact_ids(term, owner, module=module, line=line)
    stmt_name = _names(term)
    facts: list[Fact] = []
    for stmt in term.stmts:
        written = stmt.assignee
        typ = types.get(written.array)
        sort = _fin_sort(typ)
        if sort is None:
            if not naturals or getattr(typ, "dtype", None) is not Nat:
                continue
            sort = Nat
        cell = _access_text(written.array, written.indices)
        value = stmt.expr
        shown = render(value)
        identifier = _element_sort_id(stmt, owner, module=module, line=line)
        if written.array == term.result:
            statement = f"the value {term.name} returns, {shown}, is a point of {sort}"
        elif not stmt.text:
            statement = (
                f"the value {stmt.id} writes into {cell}, {shown}, is a point of "
                f"{sort}"
            )
        elif "..." in stmt.text:
            # the text keeps what it writes into, and the value where it is whole
            statement = (
                f"the value {stmt_name(stmt.id)} writes, {shown}, is a point of "
                f"{sort}"
            )
        else:
            statement = f"the value {stmt_name(stmt.id)} writes is a point of {sort}"
        common = {
            "statement": stmt.id,
            "array": written.array,
            "value": shown,
            "sort": str(sort),
        }
        # Nat cells use signed 64-bit native storage. A proof in unbounded
        # integers must also keep a computed result representable there.
        bound = 1 << 63 if sort is Nat else sort.bound
        virtual = ArrType(axes=(bound,), dtype=sort, ragged=(False,))
        reason = _justified_by_type((value,), virtual, types)
        if sort is Nat:
            value_sort = _index_type(value, types)
            if isinstance(value, prim.Variable):
                value_sort = types.get(value.name)
            if value_sort is Nat or isinstance(value_sort, FinType):
                reason = f"{shown} : {value_sort}"
        if reason is not None:
            facts.append(
                Fact(
                    id=identifier,
                    kind="element-sort",
                    statement=f"{statement} by type ({reason})",
                    term=None,
                    status=Status.DECIDED,
                    decided_by="type",
                    provenance={**common, "rule": "index type", "reason": reason},
                    where=stmt.where,
                    owner=owner,
                    rests_on=_by_type_rests_on([(value,)], types, sorts, layouts),
                )
            )
            continue
        try:
            relation = flow.access_relation(stmt.inames, stmt.domain, (value,))
            if _is_widened(relation, (value,)):
                raise flow.NonAffine("widened")
            described = flow.cell_set(virtual, (value,), reflections=reflections)
            relation, points = _align_both(relation, described)
            outside = relation.intersect_range(points.complement()).domain()
            outside = flow.assume_sizes(outside, sizes)
        except Exception as exc:  # noqa: BLE001 - an unstatable rule is ASSUMED
            why = (
                "the value is not quasi-affine and its type does not say it is "
                f"a point of {sort}, so isl is not asked"
                if isinstance(exc, flow.NonAffine)
                else f"no isl form: {exc}"
            )
            facts.append(
                Fact(
                    id=identifier,
                    kind="element-sort",
                    statement=statement,
                    term=None,
                    status=Status.ASSUMED,
                    provenance={**common, "reason": why},
                    where=stmt.where,
                    owner=owner,
                )
            )
            continue
        facts.append(
            Fact(
                id=identifier,
                kind="element-sort",
                statement=statement,
                term=Empty(
                    outside,
                    description=(
                        f"instances of {stmt_name(stmt.id)} writing a value "
                        f"outside {sort} into {written.array}"
                    ),
                    labels=tuple(stmt.inames),
                    lean=Stated(
                        partial(element_sort_obligation, term, stmt, described, sort)
                    ),
                ),
                status=Status.ASSUMED,
                provenance={**common, **_unnarrowed(stmt)},
                where=stmt.where,
                owner=owner,
            )
        )
    return facts


def _settled_stores(source: Term, facts: Sequence[Fact]) -> dict[str, Fact]:
    """Writes proved for their actual arithmetic and all their dependencies."""
    from loopty.oracle import IslOracle
    from loopty.promotion import Promotion, _weak_integers

    promotion = Promotion(source)
    oracle = IslOracle()
    justified: dict[str, Fact] = {}
    remaining = []
    for fact in facts:
        value = source.stmt(fact.provenance["statement"]).expr
        # isl's integer question describes exact arithmetic. Arithmetic on a
        # NumPy scalar can wrap even when its operands fit. A direct cell or
        # scalar copy introduces no such arithmetic.
        if not isinstance(value, (prim.Variable, prim.Subscript)) and (
            not _weak_integers(promotion.types(value)[0])
        ):
            continue
        if oracle.can_establish(fact):
            fact = oracle.establish(fact) or fact
        if fact.status in (Status.DECIDED, Status.PROVED):
            remaining.append(fact)
    # An index copy can depend on other writes. An assumed dependency, an
    # unverified layout, or a cycle is insufficient to drop a checked point.
    while remaining:
        ready = [fact for fact in remaining if justified.keys() >= set(fact.rests_on)]
        if not ready:
            break
        justified.update((fact.id, fact) for fact in ready)
        remaining = [fact for fact in remaining if fact.id not in justified]
    return justified


def established_element_writes(kernel: Any, array: str) -> tuple[Fact, ...]:
    """All stores on which this array's preservation relies, including copies."""
    source = kernel.term
    facts = element_sort_facts(
        source, kernel.qualname, module=kernel.module, line=kernel.line,
        naturals=True,
    )
    writes = [fact for fact in facts if fact.provenance["array"] == array]
    if not writes:
        return ()
    settled = _settled_stores(source, facts)
    if any(fact.id not in settled for fact in writes):
        return ()
    needed = {fact.id for fact in writes}
    # _settled_stores inserted dependencies before the facts using them.
    for fact in reversed(settled.values()):
        if fact.id in needed:
            needed.update(fact.rests_on)
    return tuple(fact for fact in settled.values() if fact.id in needed)


def _published_stores(term: Term, owner: str, **key: Any) -> list[Fact]:
    """Finite sort obligations and proved preservation of native Nat arrays."""
    facts = element_sort_facts(term, owner, naturals=True, **key)
    natural = [fact for fact in facts if fact.provenance["sort"] == str(Nat)]
    if not natural:
        return facts
    settled = _settled_stores(term, facts)
    # A natural-number invariant covers the whole array. A source with an
    # unestablished store (including a wrapping scan) cannot supply it.
    incomplete = {f.provenance["array"] for f in natural if f.id not in settled}
    return [
        settled.get(fact.id, fact) if fact.provenance["sort"] == str(Nat) else fact
        for fact in facts if fact.provenance["array"] not in incomplete
    ]


# }}}


# {{{ a layout the term rewrites


def _rewritten_layouts(term: Term) -> dict[str, dict[str, Any]]:
    """Every counts family whose layout the term writes, with what writes it.

    For each, by counts name: ``arrays``, the ragged arrays laid out over the
    family; ``layout``, the arrays their rows are read through, the counts
    when they are an array of the term and the offsets it declares
    (:meth:`loopty.term.Term.offsets_of`); ``written``, those of them the
    term writes; and ``statements``, the statements that write them.
    """
    types = term.array_types
    families: dict[str, list[str]] = {}
    for name, typ in types.items():
        if not isinstance(typ, ArrType) or typ.domain is not None:
            continue
        for size, ragged in zip(typ.axes, typ.ragged, strict=True):
            if ragged and isinstance(size, prim.Variable):
                families.setdefault(size.name, []).append(name)
    out: dict[str, dict[str, Any]] = {}
    for counts, arrays in families.items():
        layout = [counts] if isinstance(types.get(counts), ArrType) else []
        offsets = term.offsets_of(counts)
        if offsets is not None and offsets not in layout:
            layout.append(offsets)
        writers = [stmt for stmt in term.stmts if stmt.assignee.array in layout]
        if not writers:
            continue
        assigned = {stmt.assignee.array for stmt in writers}
        written = [name for name in layout if name in assigned]
        out[counts] = {
            "arrays": arrays,
            "layout": layout,
            "written": written,
            "statements": writers,
        }
    return out


def layout_fact_ids(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None,
    need: str | None = None
) -> dict[str, tuple[str, ...]]:
    """Dependencies of logical accesses on ragged or declared physical layouts.

    By array, for every ragged array laid out over a family the term
    rewrites (see :func:`layout_facts`); an array not listed rests on none.
    """
    kinds = (need,) if need else ("layout-in-bounds", "layout-one-for-one")
    out = {
        name: tuple(
            f.id for f in typ.layout.facts() if f.kind in kinds
        )
        for name, typ in (*term.params, *term.temporaries)
        if isinstance(typ, ArrType) and typ.layout is not None
    }
    for counts, family in _rewritten_layouts(term).items():
        identifier = fact_id("layout", owner, module=module, line=line, detail=counts)
        for array in family["arrays"]:
            out[array] = (*out.get(array, ()), identifier)
    return out


def layout_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """One fact per counts family whose layout the term rewrites.

    It states what the facts about the family's ragged arrays take for
    granted once the term has written the counts or the offsets they are read
    through: that every row stays inside the buffer and apart from the
    others, as the contract checked when the call started. A term that only
    reads its layout has none.

    Where the family's rows are as long as a counts array of one axis that the
    term reads and does not write, and the term writes only the offsets, the
    fact is decided (#86). The contract checks on entry that the offsets start
    at 0 and have the counts as their differences, so
    ``off[q] = off[q - 1] + cnt[q - 1]`` stores the value the cell already
    holds, and so does ``off[0] = 0``: if every write is one of those, every
    write leaves the offsets as they were, by induction over the run, and the
    rows stay where the contract found them. A start written without reading
    anything, a value of the loop variables and the sizes, is the start the
    counts give its row only at row 0, where it is 0: the counts are data, and
    the start of row ``q`` is the sum of the counts before it, which some
    counts make another value. So the fact is the isl question whether any
    instance writes such a start elsewhere, and a witness is an instance that
    moves a row: a negative start is a row before the buffer; a positive one,
    with a count of 1 in that row alone, a row past the end of a buffer of one
    cell; and 0 at another row, with a count of 1 in it and in row 0, two rows
    on cell 0. The last offset, ``off[n]``, starts no row: a row is as long as
    its count says, natively and compiled, so a write there moves nothing.

    Any other write (the counts themselves, a start read from another array,
    a value under a guard isl cannot state), and a family with no counts
    array, whose rows are as long as the differences of its offsets, is asked
    by induction over the run (:func:`_layout_by_induction`, #103): the rows
    in order hold when the call starts, and the fact is decided when isl
    shows that every write keeps them so where they held before it. Where it
    cannot, or where the facts resting on the layout need more than the
    order (rows that move under writes of the family's arrays, a length
    written inside a loop it bounds), the fact stays ``assumed``, with both
    reasons, and the facts that rest on it say so in the ledger; a kernel's
    native runs may still refute it (:func:`loopty.faithful.layout_fact`).
    """
    facts: list[Fact] = []
    stmt_name = _names(term)
    for counts, family in _rewritten_layouts(term).items():
        arrays = _listed(family["arrays"])
        written = _listed(family["written"])
        writers = [stmt.id for stmt in family["statements"]]
        said = stmt_name.listed(writers)
        write = "writes" if len(set(map(stmt_name, writers))) == 1 else "write"
        provenance: dict[str, Any] = {
            "counts": counts,
            "arrays": list(family["arrays"]),
            "layout": list(family["layout"]),
            "written": list(family["written"]),
            "statements": writers,
        }
        question = _row_starts_question(term, counts, family)
        if isinstance(question, str):
            invariant = "ordered"
            induced = _layout_by_induction(term, counts, family)
            if isinstance(induced, str) and counts in term.array_types:
                apart = _layout_by_induction(term, counts, family, apart=True)
                if not isinstance(apart, str):
                    induced = apart
                    invariant = "apart"
            if isinstance(induced, str):
                provenance["reason"] = (
                    f"{said} {write} {written}, which the rows of "
                    f"{arrays} are read through. Their accesses are in bounds "
                    "against the length of their row, and their cells are told "
                    "apart as [r, j], which holds of the flat buffer while every "
                    "row lies inside it and apart from the others, as the "
                    "contract checks when the call starts; nothing states what "
                    f"the kernel writes there during the run: {question}; and "
                    f"{induced}"
                )
            else:
                question, rule, ordered = induced
                provenance["rule"] = rule
                provenance[invariant] = ordered
        else:
            question, restated, fixed = question
            provenance["rule"] = _row_starts_rule(
                term.offsets_of(counts) or "",
                counts,
                [stmt_name(stmt_id) for stmt_id in restated],
                [stmt_name(stmt_id) for stmt_id in fixed],
            )
            provenance["restated"] = restated
            provenance["fixed"] = fixed
        # In a program, the offsets a call reads rows through after an
        # earlier call wrote them are a requirement of that call, decided or
        # checked there (loopty.compose); the rows lie as the counts say
        # wherever they are read on the strength of those too.
        offsets = term.offsets_of(counts)
        checked = tuple(
            requirement_id(
                owner,
                requirement.call,
                requirement.kind,
                requirement.param,
                module=module,
                line=line,
            )
            for requirement in term.requirements
            if (requirement.kind, requirement.array) in {
                ("layout", offsets), ("counts", counts)
            }
        )
        if counts in term.deferred_counts:
            provenance["deferred_counts"] = (
                f"{counts} is checked against the stored lengths at its first ragged "
                "call, after the program writes it"
            )
        if offsets in term.deferred_offsets:
            provenance["deferred"] = (
                f"{offsets} is written before any call reads rows through it, so "
                "the program's contract does not compare it with the rows' own "
                "offsets when it starts; the calls that read through it after a "
                "write require it, and this fact rests on those requirements"
            )
        facts.append(
            Fact(
                id=fact_id("layout", owner, module=module, line=line, detail=counts),
                kind="layout",
                statement=(
                    f"the rows of {arrays} stay inside their buffers and apart "
                    f"while {said} {write} {written}"
                ),
                term=None if isinstance(question, str) else question,
                status=Status.ASSUMED,
                provenance=provenance,
                where=family["statements"][0].where,
                owner=owner,
                rests_on=checked,
            )
        )
    return facts


def _row_starts_rule(
    offsets: str, counts: str, restated: Sequence[str], fixed: Sequence[str]
) -> str:
    """What a decided layout fact rests on, in words."""
    def verb(ids: Sequence[str]) -> str:
        return "writes" if len(ids) == 1 else "write"

    parts = []
    if restated:
        parts.append(
            f"{_listed(restated)} {verb(restated)} {offsets}[q] = "
            f"{offsets}[q - 1] + {counts}[q - 1] at 1 <= q <= the number of "
            "rows, the value the contract checked there, which leaves the "
            "offsets as they were"
        )
    if fixed:
        parts.append(
            f"{_listed(fixed)} {verb(fixed)} a start that reads no array, "
            f"which is the start the counts give its row only for "
            f"{offsets}[0] = 0"
        )
    return (
        "; ".join(parts)
        + f", and nothing writes {counts}: the rows stay as the contract "
        "checked them if no instance writes another start"
    )


def _row_starts_question(
    term: Term, counts: str, family: Mapping[str, Any]
) -> tuple[Empty, list[str], list[str]] | str:
    """The question that decides a family's layout fact, or why there is none.

    See :func:`layout_facts`. The question is an :class:`Empty` of the
    instances that write a start of a row without reading anything, other
    than 0 at row 0, over the loop variables of the one statement that
    writes such starts, or the padded instance space for several. A write
    that restates the start from the counts adds nothing to it. With the
    restated and the fixed statements, by id. The counts and the offsets
    have to be arguments, which the contract checks on entry, and the counts
    an array of one axis, whose length is the number of rows.
    """
    types = term.array_types
    counts_type = types.get(counts)
    if not isinstance(counts_type, ArrType):
        return (
            f"the rows are as long as the offsets say, {counts} being no "
            "array of the kernel, and no rule follows their differences"
        )
    if len(counts_type.axes) != 1:
        # The rows are the cells of the counts, laid out one after another,
        # and the start of row q is not the start of the q-th row of the first
        # axis: the question below counts the rows by that axis alone.
        return (
            f"{counts} has {len(counts_type.axes)} axes, and the rule follows "
            "the starts of the rows of a counts array with one"
        )
    stmt_name = _names(term)
    if counts in family["written"]:
        writers = [s.id for s in family["statements"] if s.assignee.array == counts]
        verb = "writes" if len(writers) == 1 else "write"
        return (
            f"{stmt_name.listed(writers)} {verb} {counts}, the lengths of the "
            "rows, and no rule follows what a row's new length reaches"
        )
    offsets = term.offsets_of(counts)
    unchecked = [
        name
        for name in (counts, offsets)
        if name is not None and name not in term.param_names
    ]
    if unchecked:
        # A program's own array starts as zeros, not as the contract checked.
        return (
            f"{_listed(unchecked)} {'is' if len(unchecked) == 1 else 'are'} "
            "no argument, so the contract checks nothing about them on entry"
        )
    try:
        rows = flow.expr_text(counts_type.axes[0], None, None)
    except Exception:  # noqa: BLE001 - said as the reason
        return f"the number of rows, {render(counts_type.axes[0])}, is not affine"
    sizes = flow.size_names(term)
    allowed = set(sizes) - set(dict(term.reflected))
    depth = flow.instance_space_depth(term)
    restated: list[str] = []
    fixed: list[tuple[int, Any, isl.Set]] = []
    for index, stmt in enumerate(term.stmts):
        if not any(stmt is writer for writer in family["statements"]):
            continue
        if _restates_start(stmt, offsets, counts, rows, sizes):
            restated.append(stmt.id)
            continue
        instances = _fixed_starts(stmt, rows, allowed)
        if instances is None:
            cell = _access_text(stmt.assignee.array, stmt.assignee.indices)
            return (
                f"{stmt_name(stmt.id)} writes {cell} = {render(stmt.expr)}, which "
                f"is neither the start the counts give the row, {offsets}[q - 1] "
                f"+ {counts}[q - 1] at q >= 1, nor a value of the loop "
                "variables and the sizes alone"
            )
        fixed.append((index, stmt, instances))
    if len(fixed) == 1 and fixed[0][1].inames:
        # One statement: its instances in its own loop variables, which is
        # how a witness reads best, ``[r=1]``.
        ((_index, stmt, found),) = fixed
        labels: tuple[str, ...] = tuple(stmt.inames)
    else:
        labels = instance_labels(term)
        found = isl.Set(f"{{ [{', '.join(labels)}] : 1 = 0 }}")
        for index, stmt, instances in fixed:
            pad = flow.pad_map(len(stmt.inames), index, depth)
            piece = instances.apply(pad.align_params(instances.get_space()))
            found, piece = _align_both(found, piece)
            found = found.union(piece)
    ids = [stmt.id for _index, stmt, _instances in fixed]
    from loopty.obligations import Stated, row_starts_obligation

    question = Empty(
        flow.assume_sizes(found, sizes),
        description=(
            f"instances of {stmt_name.listed(ids) or 'no statement'} that write into "
            f"{offsets} the start of a row which the counts in {counts} can "
            "put elsewhere (the start of row q is the sum of the counts before "
            "it, and only row 0 starts at 0 whatever they are)"
        ),
        labels=labels,
        # Lean's statement: every write stores the value its cell holds where
        # the contract's invariant holds, the induction step (#186)
        lean=Stated(
            partial(
                row_starts_obligation,
                term,
                offsets,
                counts,
                counts_type.axes[0],
                tuple(
                    stmt
                    for stmt in term.stmts
                    if any(stmt is writer for writer in family["statements"])
                ),
            )
        ),
    )
    return question, restated, ids


def _restates_start(
    stmt: Any, offsets: str | None, counts: str, rows: str, sizes: Any
) -> bool:
    """Whether ``stmt`` writes ``off[q] = off[q - 1] + cnt[q - 1]``, ``1 <= q <= n``.

    The two reads are told by their arrays and their indices are compared
    with ``q - 1`` by isl, over the statement's domain, so ``off[r + 1] =
    cnt[r] + off[r]`` is one. ``rows`` is the number of rows, as isl text.
    """
    if offsets is None or stmt.kind != "assign" or len(stmt.assignee.indices) != 1:
        return False
    (cell,) = stmt.assignee.indices
    value = stmt.expr
    if not isinstance(value, prim.Sum) or len(value.children) != 2:
        return False
    reads: dict[str, Any] = {}
    for child in value.children:
        if not (
            isinstance(child, prim.Subscript)
            and isinstance(child.aggregate, prim.Variable)
        ):
            return False
        index = child.index
        indices = index if isinstance(index, tuple) else (index,)
        if len(indices) != 1:
            return False
        reads[child.aggregate.name] = indices[0]
    if set(reads) != {offsets, counts}:
        return False
    try:
        before = flow.access_relation(stmt.inames, stmt.domain, (cell - 1,))
        if _is_widened(before, (cell,)):
            return False
        for name in (offsets, counts):
            read = flow.access_relation(stmt.inames, stmt.domain, (reads[name],))
            left, right = _align_both(before, read)
            if _is_widened(read, (reads[name],)) or not left.is_equal(right):
                return False
        cells = flow.access_relation(stmt.inames, stmt.domain, (cell,))
        names = sorted(flow.free_names(rows))
        inside = isl.Set(
            f"[{', '.join(names)}] -> {{ [q] : 1 <= q <= {rows} }}"
        )
        cells, inside = _align_both(cells, inside)
        outside = flow.assume_sizes(
            cells.intersect_range(inside.complement()).domain(), sizes
        )
        return bool(outside.is_empty())
    except Exception:  # noqa: BLE001 - not the shape, then
        return False


def _fixed_starts(stmt: Any, rows: str, allowed: set[str]) -> isl.Set | None:
    """The instances of ``stmt`` that write a start of a row other than 0 at 0.

    Over the statement's own iteration space, or ``None`` when ``stmt`` is
    not a write of a value that reads nothing: its domain, its cell and its
    value have to be affine in its loop variables and the sizes, with no
    reflected bound and no scalar, and its guard has to be stated whole, so
    that every instance in the set does write.
    """
    from loopty.trace import accesses_in

    if stmt.kind != "assign" or stmt.unnarrowed or len(stmt.assignee.indices) != 1:
        return None
    (cell,) = stmt.assignee.indices
    if accesses_in((cell, stmt.expr)):
        return None
    if not set(stmt.domain.get_var_names(isl.dim_type.param)) <= allowed:
        return None
    try:
        relation = flow.access_relation(stmt.inames, stmt.domain, (cell, stmt.expr))
    except Exception:  # noqa: BLE001 - not affine
        return None
    if _is_widened(relation, (cell, stmt.expr)):
        return None
    if not set(relation.get_var_names(isl.dim_type.param)) <= allowed:
        return None
    names = sorted(flow.free_names(rows))
    elsewhere = isl.Set(
        f"[{', '.join(names)}] -> {{ [q, v] : 0 <= q < {rows} and "
        "(q > 0 or v < 0 or v > 0) }"
    )
    relation, elsewhere = _align_both(relation, elsewhere)
    return relation.intersect_range(elsewhere).domain()


#: What a layout fact decided by induction over the run rests on, in words.
_INDUCTION_RULE = (
    "every write keeps the rows of {arrays} in order inside the buffer: "
    "{laid}, which the contract checks when the call starts, and which isl "
    "shows each of {writers} leaves true where it held before the write, so "
    "it holds throughout the run; rows so laid out are inside the buffer and "
    "apart"
)


def _beyond_the_order(
    term: Term, lengths: str, offsets: str | None, family: Mapping[str, Any]
) -> str | None:
    """Why the rows in order would not carry what rests on the layout, if so.

    The order keeps every row inside the buffer and apart from the others at
    every point of the run, which is what the layout fact states and what an
    access needs to be inside the buffer. Two kinds of fact rest on the
    layout for more than that:

    * The disjoint writes and the dependences of a ragged array tell its
      cells apart as ``[r, j]``, which is one cell of the buffer each only
      while every row keeps its start. A kernel that writes the offsets and
      an array of the family can write ``val[r + 1, 0]`` on the cell it
      wrote as ``val[r, 0]``: row ``r`` emptied, ``cnt[r] = 0``, and row
      ``r + 1`` moved onto its start, ``off[r + 1] = off[r] + cnt[r]``, with
      the rows in order all the while, and the disjoint writes of the
      statement were decided.
    * A loop over a row reads the row's length once, when it starts, natively
      and compiled, and the in-bounds facts of the row's entries are stated
      against that reading. A write of the length inside such a loop can
      shorten the row under it, and the loop then reads entries past the
      row's end, which the native run refuses (``cnt[r] = 0`` inside ``for j
      in val.dom[r]``), with the rows in order all the while.

    So the layout is not asked by induction for such a kernel, and its fact
    stays ``assumed``. ``lengths`` is the array the rows' lengths are read
    from: the counts, or the offsets of a family with none. Returns the
    reason, or ``None``.
    """
    from loopty.trace import accesses_in

    def verb(ids: Sequence[str]) -> str:
        return "writes" if len(ids) == 1 else "write"

    statements = family["statements"]
    arrays = list(family["arrays"])
    stmt_name = _names(term)
    if offsets is not None:
        movers = [stmt.id for stmt in statements if stmt.assignee.array == offsets]
        stored = [
            name
            for name in arrays
            if any(stmt.assignee.array == name for stmt in term.stmts)
        ]
        if movers and stored:
            writers = [stmt.id for stmt in term.stmts if stmt.assignee.array in stored]
            return (
                f"{stmt_name.listed(movers)} {verb(movers)} {offsets}, which can "
                f"move a row of {_listed(arrays)}, and {stmt_name.listed(writers)} "
                f"{verb(writers)} "
                f"{_listed(stored)}, whose disjoint writes and dependences tell "
                "its cells apart as [r, j]: one cell of the buffer each only "
                "while every row keeps its start, which the rows in order do not "
                "say"
            )
    reads = {
        name: {access.array for access in accesses_in(expr)}
        for name, expr in term.reflected
    }
    for stmt in statements:
        if stmt.assignee.array != lengths:
            continue
        # The loops around the write, before a guard narrowed them.
        nest = stmt.domain if stmt.loop_domain is None else stmt.loop_domain
        bounds = [
            name
            for index, name in enumerate(nest.get_var_names(isl.dim_type.param))
            if lengths in reads.get(name, ())
            and any(
                flow.bounds_dimension(nest, position, index)
                for position in range(nest.dim(isl.dim_type.set))
            )
        ]
        if bounds:
            return (
                f"{stmt_name(stmt.id)} writes {lengths} inside a loop over a row, "
                "which runs "
                f"to the length it read as {_listed(bounds)} when it started: the "
                "in-bounds facts of the row's entries are stated against that "
                "reading, which a write that shortens the row leaves behind, and "
                "which the rows in order do not keep"
            )
    return None


def _read_behind(
    term: Term,
    stmt: Any,
    array: str,
    inames: Sequence[str],
    domain: isl.Set,
    families: Mapping[str, Mapping[str, Any]],
) -> str | None:
    """Why an access is stated against a row length a write left behind, if it is.

    A loop over a row reads the row's length once, when it starts, natively
    and compiled, and the term names that reading by one parameter
    (``nl_cnt_r``), which the in-bounds facts of the row's entries are
    stated against. A statement inside the loop that writes the cell the
    length was read from changes the length under the loop: from the next
    read on, the native run checks an entry against the length the write
    left, and refuses ``val[r, 1]`` once ``cnt[r] = 0`` emptied the row,
    while isl, asked against the reading, decided it (#144). The length at
    the read is no parameter isl can read, so such an access's fact is left
    ``assumed``, with the reason this returns.

    The reading that counts is the innermost loop of the access's own
    (``inames`` over ``domain``, the statement's loops and the binders of a
    sum it is in) that the length bounds. A sum or an inner loop over the
    row reads the length again where it starts, after any write in the loops
    around it, so a write is counted only where it shares that loop with
    the access. And only where isl shows it can reach the cell the length is
    read from, or cannot say: ``cnt[r + 1] = 0`` inside the loop over row
    ``r`` changes a length that row ``r + 1``'s loop reads when it starts.
    """
    from loopty.trace import accesses_in

    reflected = dict(term.reflected)
    own = tuple(inames) == tuple(stmt.inames) and stmt.loop_domain is not None
    nest = stmt.loop_domain if own else domain
    loops = len(stmt.inames)
    for family in families.values():
        if array not in family["arrays"]:
            continue
        for index, name in enumerate(nest.get_var_names(isl.dim_type.param)):
            if name not in reflected:
                continue
            read = [
                access
                for access in accesses_in(reflected[name])
                if access.array in family["layout"]
            ]
            depths = [
                depth
                for depth in range(nest.dim(isl.dim_type.set))
                if flow.bounds_dimension(nest, depth, index)
            ]
            if not read or not depths or depths[-1] >= loops:
                continue
            around = tuple(stmt.inames[: depths[-1] + 1])
            for writer in family["statements"]:
                if tuple(writer.inames[: len(around)]) != around:
                    continue
                if not _may_write_a_read(writer, read):
                    continue
                stmt_name = _names(term)
                return (
                    f"{stmt_name(writer.id)} writes {writer.assignee.array} inside "
                    f"the loop over {around[-1]}, which read the length of the row "
                    f"as {name} when it started: from the write on, "
                    f"{stmt_name(stmt.id)} reads "
                    "the row against the length the write left, which isl cannot "
                    "read, and not against that reading"
                )
    return None


def _may_write_a_read(writer: Any, reads: Sequence[Any]) -> bool:
    """Can ``writer`` write a cell one of ``reads`` reads, at its own instance?

    Each read's indices name the loops around the write (the row's), so
    both are maps from the writer's instances, and the write reaches the
    read's cell where the two meet. An index isl cannot state reaches every
    cell (:func:`loopty.flow.access_relation`), so the answer errs towards
    a write.
    """
    for read in reads:
        if read.array != writer.assignee.array:
            continue
        try:
            written = flow.access_relation(
                writer.inames, writer.domain, tuple(writer.assignee.indices)
            )
            cell = flow.access_relation(
                writer.inames, writer.domain, tuple(read.indices)
            )
            written, cell = _align_both(written, cell)
            if not written.intersect(cell).is_empty():
                return True
        except Exception:  # noqa: BLE001 - what isl cannot say may be written
            return True
    return False


def _layout_by_induction(
    term: Term, counts: str, family: Mapping[str, Any], *, apart: bool = False,
) -> tuple[Empty, str, list[str]] | str:
    """The question that decides a layout by induction over the run, or why not.

    A write of a start that reads another array (``off[r] = s[r]``), or of
    a count, has no value the contract checked, and no isl question about
    the write alone says where it leaves the rows. The rows stay inside the
    buffer and apart while they stay *in order*: each row's start no less
    than the end of the row before it, every row inside the buffer, and no
    count negative. That holds when the call starts, where the contract
    checks that the offsets are the counts' prefix sums and the buffer is
    as long as the last of them; so it holds throughout the run if every
    write leaves it true where it held before the write. That is one isl
    question per statement that writes the offsets or the counts
    (:func:`loopty.hypotheses.discharge`): the order before the write, as
    hypotheses over the cells the claim reads, ``off[r]`` and ``cnt[r - 1]``
    each an isl parameter of its own, together with the element sorts of
    the arrays nothing writes and the statement's guard, and the order
    after it, at the cell written, as the claim. The buffer's length is a
    parameter too, since nothing in the term names it.

    A family with no counts array has rows as long as the differences of
    its offsets, and the order is their monotonicity, inside the buffer.

    The facts that rest on the layout take two more things for granted than
    the order gives, and a kernel that can break them is not asked
    (:func:`_beyond_the_order`): the cells of a ragged array the kernel
    writes are told apart as ``[r, j]``, which stays one cell of the buffer
    each only while no row moves; and a loop over a row runs to the length
    it read when it started, which the in-bounds facts of the row's entries
    are stated against, and which a row shortened inside the loop leaves
    behind.

    Returns the question, an :class:`Empty` of the instances whose write
    breaks the order where it held, empty when every write keeps it; the
    rule in words; and the statements, by id. A statement whose question
    isl does not decide makes the fact ``assumed``: the reason names it,
    with the room the hypotheses leave, which is no refutation, since the
    order is more than the rows' staying apart, and the state before the
    write is one the order allows and not one the run is known to reach.
    """
    from lanky.prelude import Refined
    from lanky.terms import (
        Comparison,
        Forall,
        LogicalAnd,
        LogicalNot,
        LogicalOr,
        Subscript,
        Var,
    )

    from loopty.contract import integral_sort
    from loopty.hypotheses import discharge
    from loopty.term import Hypothesis
    from loopty.trace import accesses_in

    types = term.array_types
    arrays = list(family["arrays"])
    counts_type = types.get(counts)
    offsets = term.offsets_of(counts)
    by_counts = isinstance(counts_type, ArrType)
    if by_counts:
        if len(counts_type.axes) != 1:
            return (
                f"{counts} has {len(counts_type.axes)} axes, and the order of the "
                "rows is stated of a counts array with one"
            )
        rows = counts_type.axes[0]
    else:
        if offsets is None:
            return "nothing names the offsets of the rows"
        rows = types[arrays[0]].axes[0]
    unchecked = [
        name
        for name in ((counts if by_counts else None), offsets)
        if name is not None and name not in term.param_names
    ]
    if unchecked:
        return (
            f"{_listed(unchecked)} {'is' if len(unchecked) == 1 else 'are'} no "
            "argument, so the contract checks nothing about them on entry"
        )
    sizes = flow.size_names(term)
    written = {stmt.assignee.array for stmt in term.stmts}
    beyond = _beyond_the_order(term, counts if by_counts else offsets, offsets, family)
    if beyond is not None:
        return beyond
    taken = {
        *term.param_names,
        *sizes,
        *types,
        *(name for name, _ in term.reflected),
        *(name for stmt in term.stmts for name in stmt.inames),
    }

    def fresh(stem: str) -> str:
        name, suffix = stem, 2
        while name in taken:
            name = f"{stem}_{suffix}"
            suffix += 1
        taken.add(name)
        return name

    # A family whose offsets are its arrays' own: nothing in the term names
    # them, and nothing writes them, but the order is about them all the same.
    starts = offsets if offsets is not None else fresh(f"{arrays[0]}_off")
    buffer = Var(fresh(f"{arrays[0]}_cells"))
    q = Var(fresh("q"))
    verb = "is" if len(arrays) == 1 else "are"
    named = (
        f"{buffer.name} the cells of the buffer"
        if offsets is not None
        else f"{starts} the offsets {_listed(arrays)} {verb} stored by and "
        f"{buffer.name} the cells of its buffer"
    )

    def at(array: str, index: Any) -> Any:
        return Subscript(Var(array), index)

    def below(left: Any, right: Any) -> Any:
        return Comparison(left, "<=", right)

    def rows_of(bound: Any) -> Any:
        return FinType(bound)

    off = starts
    p = Var(fresh("other_row")) if apart else None

    def disjoint(start: Any, length: Any, other: Any) -> Any:
        return LogicalOr((
            Comparison(length, "==", 0), Comparison(at(counts, other), "==", 0),
            below(start + length, at(off, other)),
            below(at(off, other) + at(counts, other), start),
        ))

    if apart:
        assert by_counts and p is not None
        laid = f"the rows are in the buffer and each distinct pair is disjoint, {named}"
        order = LogicalAnd((
            Forall(((q, rows_of(rows)),), below(0, at(off, q))),
            Forall(((q, rows_of(rows)),), below(0, at(counts, q))),
            Forall(((q, rows_of(rows)),), below(at(off, q) + at(counts, q), buffer)),
            Forall(((q, rows_of(rows)), (p, rows_of(rows))),
                   disjoint(at(off, q), at(counts, q), p), Comparison(q, "!=", p)),
        ))
    elif by_counts:
        laid = (
            f"{off}[q] + {counts}[q] <= {off}[q + 1] for every row q but the "
            f"last, and 0 <= {off}[q], 0 <= {counts}[q] and {off}[q] + "
            f"{counts}[q] <= {buffer.name} for every row, {named}"
        )
        order = LogicalAnd(
            (
                Forall(
                    ((q, rows_of(rows - 1)),),
                    below(at(off, q) + at(counts, q), at(off, q + 1)),
                ),
                Forall(
                    ((q, rows_of(rows)),), below(at(off, q) + at(counts, q), buffer)
                ),
                Forall(((q, rows_of(rows)),), below(0, at(off, q))),
                Forall(((q, rows_of(rows)),), below(0, at(counts, q))),
            )
        )
    else:
        laid = (
            f"{off}[q] <= {off}[q + 1] for every row q, and 0 <= {off}[q] <= "
            f"{buffer.name} for every q up to the number of rows, {named}"
        )
        order = LogicalAnd(
            (
                Forall(((q, rows_of(rows)),), below(at(off, q), at(off, q + 1))),
                Forall(((q, rows_of(rows + 1)),), below(at(off, q), buffer)),
                Forall(((q, rows_of(rows + 1)),), below(0, at(off, q))),
            )
        )
    before = Hypothesis(
        claim=order,
        source=f"the rows of {_listed(arrays)} "
               f"{'apart' if apart else 'in order'} inside the buffer before the write",
    )
    sorts: list[Hypothesis] = []
    for name, typ in types.items():
        if name in written or name in (starts, counts) or any(typ.ragged):
            continue
        if name not in term.param_names:
            # A program's temporary: no contract checked its type on entry.
            continue
        if typ.domain is not None or not integral_sort(typ.dtype):
            continue
        sort = typ.dtype.base if isinstance(typ.dtype, Refined) else typ.dtype
        binders = tuple(
            (Var(fresh(f"c{k}")), FinType(axis)) for k, axis in enumerate(typ.axes)
        )
        index = tuple(var for var, _ in binders)
        cell = at(name, index[0] if len(index) == 1 else index)
        if isinstance(sort, FinType):
            body = LogicalAnd((below(0, cell), Comparison(cell, "<", sort.bound)))
        else:
            if getattr(sort, "name", None) != "Nat":
                continue
            body = below(0, cell)
        sorts.append(
            Hypothesis(
                claim=Forall(binders, body) if binders else body,
                source=f"the type of {name}, which the contract checks when the "
                "call starts and nothing writes",
            )
        )
    integral = {
        name
        for name, typ in types.items()
        if integral_sort(getattr(typ, "dtype", None))
    } | {starts}
    scalars = {
        name
        for name, sort in term.params
        if not isinstance(sort, ArrType) and integral_sort(sort)
    }
    known = {*sizes, *scalars, buffer.name}
    if apart:
        known.add(p.name)

    def unless(*conditions: Any) -> Any:
        return lambda claim: LogicalOr((*conditions, claim))

    questions: list[tuple[int, Any, Any]] = []
    #: Each statement's question as discharge stated it, for Lean.
    stated: list[tuple[str, Any]] = []
    writers: list[str] = []
    stmt_name = _names(term)
    for index, stmt in enumerate(term.stmts):
        if not any(stmt is writer for writer in family["statements"]):
            continue
        writers.append(stmt.id)
        cell_text = _access_text(stmt.assignee.array, stmt.assignee.indices)
        if len(stmt.assignee.indices) != 1:
            return (
                f"{stmt_name(stmt.id)} writes {cell_text}, which has more than "
                "one index"
            )
        (c,) = stmt.assignee.indices
        v = stmt.expr
        inside = unless(Comparison(c, "<", 0), Comparison(c, ">=", rows))
        if apart:
            start = v if stmt.assignee.array == starts else at(off, c)
            length = v if stmt.assignee.array == counts else at(counts, c)
            parts = [
                inside(below(0, start)), inside(below(0, length)),
                inside(below(start + length, buffer)),
            ]
            # With a short fixed row domain, use the actual row coordinates.
            # At a symbolic index, isl treats off[p] and off[1] as separate
            # parameters even in a branch where p = 1.
            others = range(rows) if isinstance(rows, int) and 0 <= rows <= 16 else (p,)
            for other in others:
                parts.append(inside(unless(
                    Comparison(other, "<", 0), Comparison(other, ">=", rows),
                    Comparison(other, "==", c),
                )(disjoint(start, length, other))))
        elif stmt.assignee.array == starts and by_counts:
            parts = [
                inside(below(0, v)),
                inside(below(v + at(counts, c), buffer)),
                unless(Comparison(c, "<", 0), Comparison(c + 1, ">=", rows))(
                    below(v + at(counts, c), at(off, c + 1))
                ),
                unless(Comparison(c, "<", 1), Comparison(c, ">=", rows))(
                    below(at(off, c - 1) + at(counts, c - 1), v)
                ),
            ]
        elif stmt.assignee.array == starts:
            up_to = unless(Comparison(c, "<", 0), Comparison(c, ">", rows))
            parts = [
                up_to(below(0, v)),
                up_to(below(v, buffer)),
                inside(below(v, at(off, c + 1))),
                unless(Comparison(c, "<", 1), Comparison(c, ">", rows))(
                    below(at(off, c - 1), v)
                ),
            ]
        else:
            parts = [
                inside(below(0, v)),
                inside(below(at(off, c) + v, buffer)),
                unless(Comparison(c, "<", 0), Comparison(c + 1, ">=", rows))(
                    below(at(off, c) + v, at(off, c + 1))
                ),
            ]
        claim: Any = LogicalAnd(tuple(parts))
        if stmt.guard is not None:
            # The guard is about this instance, so it is the claim's
            # antecedent, read toward the safe side where isl cannot state it.
            claim = LogicalOr((LogicalNot(stmt.guard), claim))
        params = set(stmt.domain.get_var_names(isl.dim_type.param))
        # A bound read from an array the term writes is the value its loop
        # read, which need not be the cell's value at the write.
        reflected = {
            name: expr
            for name, expr in term.reflected
            if name in params
            and not ({access.array for access in accesses_in(expr)} & written)
        }
        outcome = discharge(
            stmt.domain,
            claim,
            [before, *sorts],
            integral=integral,
            known=known | params,
            nonneg={*sizes, buffer.name},
            reflected=reflected,
            description=(
                f"instances of {stmt_name(stmt.id)} whose write of {cell_text} "
                f"breaks the {'disjointness' if apart else 'order'} "
                f"of the rows of {_listed(arrays)} where it held"
            ),
        )
        if not outcome.decided:
            reason = outcome.reason
            if outcome.unstated:
                shown = list(outcome.unstated[:3])
                reason += "; isl cannot state " + "; ".join(shown)
            return (
                f"by induction over the run, {stmt_name(stmt.id)} writes "
                f"{cell_text} = "
                f"{render(v)}, and the rows in order before it leave room for a "
                f"write out of order: {reason}"
            )
        questions.append((index, stmt, outcome.question.obj))
        stated.append((stmt.id, outcome.question))
    if len(questions) == 1 and questions[0][1].inames:
        ((_index, stmt, found),) = questions
        labels: tuple[str, ...] = tuple(stmt.inames)
    else:
        labels = instance_labels(term)
        depth = flow.instance_space_depth(term)
        found = None
        for index, stmt, piece in questions:
            pad = flow.pad_map(len(stmt.inames), index, depth)
            piece = piece.apply(pad.align_params(piece.get_space()))
            if found is None:
                found = piece
            else:
                found, piece = _align_both(found, piece)
                found = found.union(piece)
    from loopty.obligations import Stated, merged_obligation

    question = Empty(
        flow.assume_sizes(found, {*sizes, buffer.name}),
        description=(
            f"instances of {stmt_name.listed(writers)} whose write breaks the "
            f"{'disjointness' if apart else 'order'} of the "
            f"rows of {_listed(arrays)} where it held"
        ),
        labels=labels,
        # Lean's statement: each write keeps the order where it held, as isl
        # decided it under that order, the induction step (#186)
        lean=Stated(partial(merged_obligation, tuple(stated))),
    )
    rule = _INDUCTION_RULE.format(
        arrays=_listed(arrays), laid=laid, writers=stmt_name.listed(writers)
    )
    if apart:
        rule = (
            f"each of {stmt_name.listed(writers)} preserves pairwise disjoint row "
            f"intervals and their buffer bounds for {_listed(arrays)}; the contract "
            "establishes the initial layout"
        )
    return question, rule, writers


# }}}


# {{{ write disjointness, ordering, exactness, postcondition


def write_disjointness_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """One fact per writing statement: distinct instances write distinct cells.

    The cells of a ragged array are ``[r, j]``, which are distinct cells of
    its buffer while its layout keeps the rows apart; the fact of a ragged
    array whose layout the term rewrites rests on that layout's fact.

    An update, ``y[cell[c, j]] += v`` (:attr:`loopty.term.Stmt.exactness`),
    whose instances may add to one cell owes none: that is what an
    accumulation is for, and what it owes instead is the class of the sum
    (:func:`reduction_facts`). Whether two of them may run at the same time
    is a schedule's question (:meth:`loopty.schedule.Schedule.atomic`). An
    update isl shows writes a cell of its own at every instance, ``y[i] +=
    a * x[i]``, accumulates nothing across instances, and owes its distinct
    writes as an assignment does (:func:`accumulating`).

    A write through a subscript isl cannot read, ``y[perm[i]] = x[i]``, is
    widened to every cell of the array (:func:`loopty.flow.access_relation`),
    over which isl would refute the claim with two instances that write no
    common cell. Its fact is not isl's: it is left ``assumed`` here, with
    ``native`` in its provenance, and the kernel's native runs decide it
    (:func:`loopty.faithful.collision_fact`), refuting it with two instances
    that write one cell on an input, the example inputs first.
    """
    labels = instance_labels(term)
    sizes = flow.size_names(term)
    layouts = layout_fact_ids(
        term, owner, module=module, line=line, need="layout-one-for-one"
    )
    by_statement = {stmt.id: stmt for stmt in term.stmts}
    sums = accumulating(term)
    stmt_name = _names(term)
    facts: list[Fact] = []
    for footprint in flow.footprints(term):
        if not footprint.touches_memory or footprint.array == term.result:
            continue
        stmt = by_statement[footprint.stmt]
        if footprint.kind == "acc" and stmt.id in sums:
            continue
        identifier = fact_id(
            "disjoint-writes",
            owner,
            module=module,
            line=line,
            detail=f"{stmt.id}:{footprint.array}",
        )
        statement = (
            f"distinct instances of {stmt_name(stmt.id)} write distinct cells of "
            f"{footprint.array}"
        )
        relation = footprint.equality_coordinates
        if _is_widened(relation, stmt.assignee.indices):
            subscript = _access_text(footprint.array, stmt.assignee.indices)
            facts.append(
                Fact(
                    id=identifier,
                    kind="disjoint-writes",
                    statement=statement,
                    term=None,
                    status=Status.ASSUMED,
                    provenance={
                        "statement": stmt.id,
                        "array": footprint.array,
                        "kind": footprint.kind,
                        "native": True,
                        "reason": (
                            f"the cell {subscript} is read from an array, which "
                            "isl cannot follow, so the kernel's native runs "
                            "decide it"
                        ),
                        **_unnarrowed(stmt),
                    },
                    where=stmt.where,
                    owner=owner,
                    rests_on=layouts.get(footprint.array, ()),
                )
            )
            continue
        identity = isl.Map.identity(relation.get_space().domain().map_from_set())
        collisions = flow.assume_sizes(
            relation.apply_range(relation.reverse()).subtract(
                identity.align_params(relation.get_space())
            ),
            sizes,
        )
        if not collisions.is_empty() and flow.fiber_parameters(term, stmt.domain):
            facts.append(Fact(
                id=identifier, kind="disjoint-writes", statement=statement,
                term=None, status=Status.ASSUMED, where=stmt.where, owner=owner,
                provenance={
                    "statement": stmt.id, "array": footprint.array,
                    "kind": footprint.kind, "native": True,
                    "reason": "different instances can select different rows; "
                              "native writes check whether their cells coincide",
                },
                rests_on=layouts.get(footprint.array, ()),
            ))
            continue
        if footprint.input_cells is not None and collisions.is_empty():
            facts.append(Fact(
                id=identifier, kind="disjoint-writes", statement=statement,
                term=Empty(collisions, description=statement, labels=labels),
                status=Status.DECIDED, decided_by="type",
                provenance={
                    "statement": stmt.id, "array": footprint.array,
                    "kind": footprint.kind,
                    "distinct_indices": tuple(
                        name for name in footprint.index_arrays if name
                    ),
                },
                where=stmt.where, owner=owner,
                rests_on=layouts.get(footprint.array, ()),
            ))
            continue
        facts.append(
            Fact(
                id=identifier,
                kind="disjoint-writes",
                statement=statement,
                term=Empty(
                    collisions,
                    description=(
                        f"pairs of instances of {stmt_name(stmt.id)} writing the "
                        "same cell"
                    ),
                    labels=labels,
                    lean=Stated(
                        partial(
                            disjoint_writes_obligation,
                            term,
                            stmt,
                            footprint.array,
                            tuple(stmt.assignee.indices),
                        )
                    ),
                ),
                status=Status.ASSUMED,
                provenance={
                    "statement": stmt.id,
                    "array": footprint.array,
                    "kind": footprint.kind,
                    **_unnarrowed(stmt),
                },
                where=stmt.where,
                owner=owner,
                rests_on=layouts.get(footprint.array, ()),
            )
        )
    return facts


def accumulating(term: Term) -> dict[str, tuple[str, ...]]:
    """The updates whose instances may add to one cell, and the loops they sum over.

    An update (:attr:`loopty.term.Stmt.exactness`) is an accumulation when
    two of its instances can update one cell: always, as isl reads it, when
    the cell is read from an array, ``y[cell[c, k]]``, which isl cannot
    follow; and where isl finds two that do, ``y[r]`` over ``r`` and ``j``.
    The loops the sum runs over are those the cell does not name, ``j`` for
    ``y[r]``, or all of the statement's when it names every one or is read
    from an array. An update that writes a cell of its own at every
    instance, ``y[i] += a * x[i]``, is not one, and is not listed.
    """
    sizes = flow.size_names(term)
    by_statement = {stmt.id: stmt for stmt in term.stmts}
    out: dict[str, tuple[str, ...]] = {}
    for footprint in flow.footprints(term):
        stmt = by_statement[footprint.stmt]
        if footprint.kind != "acc" or (
            stmt.exactness is None and stmt.kind != "accumulate"
        ):
            continue
        indices = tuple(stmt.assignee.indices)
        relation = footprint.equality_coordinates
        if _is_widened(relation, indices):
            out[stmt.id] = tuple(stmt.inames)
            continue
        identity = isl.Map.identity(relation.get_space().domain().map_from_set())
        collisions = flow.assume_sizes(
            relation.apply_range(relation.reverse()).subtract(
                identity.align_params(relation.get_space())
            ),
            sizes,
        )
        if collisions.is_empty():
            continue
        named = flow._names_in(indices)
        over = tuple(name for name in stmt.inames if name not in named)
        out[stmt.id] = over or tuple(stmt.inames)
    return out


def kernel_definedness_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """One fact per array a kernel reads only where it wrote it before.

    A kernel may read what an array held when it was called, as ``jacobi``
    reads its first time level, and nothing is owed about it. One that reads
    an array only at cells an earlier instance of its own wrote (``scan``
    reads ``off[r]`` after ``off[0] = 0`` or the row before it stored it) has
    a property the ledger records when isl shows it: every cell read was
    written by the kernel before the read, in the source order. That is the
    ∀∃ fact a later step builds on, a postcondition read off the term or a
    buffer computed where it is read, and the one whose witness, the instance
    that wrote the cell, isl gives as ``lexmax`` and Lean checks piece by
    piece (:func:`loopty.obligations.defined_obligation`).

    So the fact appears only where isl shows it: a kernel that reads what the
    array held before is no failure, and gets none. A read or a write isl
    cannot list (an index that is not affine, the length of a ragged row)
    leaves the array without one too. A program's arrays are its
    :func:`definedness_facts`'.

    A kernel's scratch (``Scratch[...]``, :attr:`loopty.term.Term.scratch`)
    holds nothing when it is called, so its fact is owed: a read that no
    earlier write precedes is refuted, with the read.
    """
    if term.scopes or set(dict(term.temporaries)) - set(term.scratch):
        return []
    if term.temporaries:
        import dataclasses

        term = dataclasses.replace(
            term, params=(*term.params, *term.temporaries), temporaries=()
        )
    from loopty.obligations import defined_obligation, stated_writers, written_before

    facts: list[Fact] = []
    arrays = list(dict.fromkeys(stmt.assignee.array for stmt in term.stmts))
    for array in arrays:
        # a write under a guard isl cannot state may not have stored the cell
        # its domain says, so it witnesses nothing (stated_writers)
        writers = stated_writers(
            term, [stmt for stmt in term.stmts if stmt.assignee.array == array]
        )
        if not writers:
            continue
        places = [
            (stmt, tuple(indices), inames, domain)
            for stmt in term.stmts
            for name, indices, kind, inames, domain in flow.statement_accesses(
                stmt, term
            )
            if name == array and kind in ("read", "acc")
        ]
        if not places:
            continue
        try:
            found = written_before(
                term, array, writers, places, owed=array in term.scratch
            )
        except Exception:  # noqa: BLE001 - a question isl cannot be asked owes nothing
            found = None
        if found is None:
            continue
        question, relations = found
        readers = list(dict.fromkeys(stmt.id for stmt, *_ in places))
        statement = _defined_text(
            _names(term), array, readers, [writer.id for writer in writers]
        )
        facts.append(
            Fact(
                id=fact_id(
                    "definedness", owner, module=module, line=line, detail=array
                ),
                kind="definedness",
                statement=statement,
                term=Empty(
                    question,
                    description=(
                        f"reads of {array} that no earlier write of it precedes"
                    ),
                    explain=partial(
                        _unwritten_read, _names(term), array, tuple(places), question
                    ),
                    lean=Stated(
                        partial(
                            defined_obligation,
                            term,
                            array,
                            tuple(writers),
                            tuple(places),
                            tuple(tuple(per) for per in relations),
                        )
                    ),
                ),
                status=Status.ASSUMED,
                provenance={
                    "array": array,
                    "readers": readers,
                    "writers": [writer.id for writer in writers],
                },
                where=places[0][0].where,
                owner=owner,
            )
        )
    return facts


def _unwritten_read(
    named: Named, array: str, places: Sequence[tuple], question: Any, verdict: Any
) -> str:
    """``t[0] is read by y[i] = t[i] + x[i] (f.py:3) at i=0 before any statement
    writes it (at n=1)``: the cell, the read and its instance, in words.

    ``question`` is :func:`loopty.obligations.written_before`'s union of the
    reads no write precedes, one set ``read{k}`` per place; the witness is a
    point of the first of them that is not empty, as the oracle samples it.
    The empty string, and the oracle's own words, where the witness cannot be
    put so.
    """
    import islpy as isl
    from lanky.terms import evaluate

    from loopty.oracle import _at_text

    witness = getattr(verdict, "witness", None)
    if not isinstance(witness, tuple) or not isinstance(question, isl.UnionSet):
        return ""
    sets = question.get_set_list()
    found = next(
        (
            piece
            for piece in (sets.get_at(k) for k in range(sets.n_set()))
            if not piece.is_empty()
        ),
        None,
    )
    name = found.get_tuple_name() if found is not None else None
    if not name or not name.startswith("read") or not name[4:].isdigit():
        return ""
    stmt, indices, inames, _ = places[int(name[4:])]
    if len(inames) != len(witness):
        return ""
    values = dict(zip(inames, witness, strict=True))
    values.update(getattr(verdict, "parameters", None) or {})
    try:
        cell = ", ".join(str(int(evaluate(index, values))) for index in indices)
    except Exception:  # noqa: BLE001 - words, never a failure
        return ""
    spelled = dict(zip(stmt.inames, stmt.spelled or stmt.inames, strict=False))
    at = ", ".join(
        f"{spelled.get(loop, loop)}={value}"
        for loop, value in zip(inames, witness, strict=True)
    )
    sizes = _at_text(getattr(verdict, "parameters", None)).removeprefix(" at ")
    sizes = f" (at {sizes.strip('[]')})" if sizes else ""
    return (
        f"{array}[{cell}] is read by {named(stmt.id)} at {at} before any statement "
        f"writes it{sizes}"
    )


def _defined_text(
    named: Named, array: str, readers: Sequence[str], writers: Sequence[str]
) -> str:
    """``every cell of off that b reads was written before the read, by a or itself``.

    A definedness fact's statement: the readers, and the writers each named
    once, a reader that writes the cells it reads as ``itself``.
    """
    verb = "reads" if len(readers) == 1 else "read"
    alone = readers[0] if len(readers) == 1 else None
    by = list(dict.fromkeys(named(writer) for writer in writers if writer != alone))
    if alone in writers:
        by.append("itself")
    if len(by) > 2:
        by = [", ".join(by[:-1]), by[-1]]
    return (
        f"every cell of {array} that {named.listed(readers)} {verb} was written "
        f"before the read, by {' or '.join(by)}"
    )


def ordering_facts(
    term: Term,
    owner: str,
    where: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> list[Fact]:
    """One fact: the order the body was written in respects its own dependences.

    The dependence relation is *defined* from the footprints, so this is not a
    tautology about a cached analysis: it is the statement that the schedule the
    source implies is legal for the relation the source generates, which is the
    baseline a transformation is later checked against.
    """
    if not term.stmts:
        return []
    identifier = fact_id("ordering", owner, module=module, line=line)
    try:
        sizes = flow.size_names(term)
        schedule = flow.assume_sizes(flow.schedule_of(term), sizes)
        deps = flow.assume_sizes(flow.dependences(term), sizes)
    except Exception as exc:  # noqa: BLE001 - a term we cannot analyse is ASSUMED
        return [
            Fact(
                id=identifier,
                kind="ordering",
                statement="the source order runs every dependence forward in time",
                term=None,
                status=Status.ASSUMED,
                provenance={"reason": f"no dependence relation: {exc}"},
                where=where,
                owner=owner,
            )
        ]
    # A statement whose guard is only partly stated contributes dependences
    # from instances that write nothing; see _unnarrowed.
    provenance: dict[str, Any] = {"dependences": str(deps)}
    stmt_name = _names(term)
    wide = {
        stmt_name(stmt.id): _unnarrowed(stmt)["unnarrowed"]
        for stmt in term.stmts
        if stmt.unnarrowed
    }
    if wide:
        provenance["unnarrowed"] = wide
    return [
        Fact(
            id=identifier,
            kind="ordering",
            statement="the source order runs every dependence forward in time",
            term=Monotone(
                schedule,
                deps,
                description="the source schedule is monotone on the dependences",
                labels=instance_labels(term),
                lean=Stated(partial(ordering_obligation, term)),
            ),
            status=Status.ASSUMED,
            provenance=provenance,
            where=where,
            owner=owner,
        )
    ]


def reduction_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """One fact per reduction: the exactness class its accumulation is allowed.

    And one per update whose instances may add to one cell, ``y[cell[c, j]]
    += v`` (:func:`accumulating`): those instances are the terms of a sum,
    in the order the source runs them, over the loops the cell does not
    name, and the class is the one :func:`loopty.trace.update_exactness`
    reads off what they add.

    The sums in the terms of a sum over a ``Fin`` of a number, which the
    trace adds up one by one (:attr:`loopty.term.Stmt.unrolled`), are one
    fact where their facts say the same: ``the accumulation into grad[x, e,
    k, j, i] over c is approx for every d in Fin(3)``, where the trace has
    three sums over ``c``, one for each ``d``.
    """
    facts: list[Fact] = []
    sums = accumulating(term)
    for stmt in term.stmts:
        start = len(facts)
        if stmt.id in sums:
            target = _access_text(stmt.assignee.array, stmt.assignee.indices)
            loops = sums[stmt.id]
            over = f" over {', '.join(loops)}" if loops else ""
            facts.append(
                Fact(
                    id=fact_id(
                        "exactness",
                        owner,
                        module=module,
                        line=line,
                        detail=f"{stmt.id}:update",
                    ),
                    kind="exactness",
                    statement=(
                        f"the accumulation into {target}{over} is {stmt.exactness}"
                    ),
                    term=None,
                    status=Status.DECIDED,
                    decided_by="type",
                    provenance={
                        "exactness": stmt.exactness,
                        "op": "update",
                        "inames": list(loops),
                        "commutes": commutes(stmt, term),
                    },
                    where=stmt.where,
                    owner=owner,
                )
            )
        for position, reduction in enumerate(reductions_in(stmt.expr)):
            written = stmt.assignee
            indices = ", ".join(render(i) for i in written.indices)
            target = f"{written.array}[{indices}]"
            if written.array == term.result:
                target = f"the value {term.name} returns"
            what = (
                "the accumulation into"
                if reduction.op == "sum"
                else f"the {_EXTREME_WORDS[reduction.op]} stored in"
            )
            facts.append(
                Fact(
                    id=fact_id(
                        "exactness",
                        owner,
                        module=module,
                        line=line,
                        detail=f"{stmt.id}:{position}",
                    ),
                    kind="exactness",
                    statement=(
                        f"{what} {target} over "
                        f"{', '.join(reduction.inames)} is {reduction.exactness}"
                    ),
                    term=None,
                    status=Status.DECIDED,
                    decided_by="type",
                    provenance={
                        "exactness": reduction.exactness,
                        "op": reduction.op,
                        "inames": list(reduction.inames),
                    },
                    where=stmt.where,
                    owner=owner,
                )
            )
            if reduction.op in _EXTREME_WORDS:
                facts.append(
                    nonempty_fact(
                        stmt, reduction, position, target, owner,
                        sizes=term.sizes, module=module, line=line,
                    )
                )
        facts[start:] = _once_over_unrolled(stmt, facts[start:])
    return facts


#: The word a row uses for a reduction that is not a sum, by its operation.
_EXTREME_WORDS = {
    "max": "maximum",
    "min": "minimum",
    "argmin": "argmin",
    "argmax": "argmax",
}


def nonempty_fact(
    stmt: Any,
    reduction: Any,
    position: int,
    target: str,
    owner: str,
    *,
    sizes: Collection[str] = (),
    module: str | None = None,
    line: int | None = None,
) -> Fact:
    """``the maximum stored in m[i] over j has a term at every instance``, by isl.

    A maximum of nothing has no value, and the compiled one would be the
    ``-inf`` loopy starts it from, so the domain of ``reduce_max`` must have
    a point at every instance of the loops around it
    (:attr:`loopty.term.Reduction.outer`). The tracer refused the kernel
    where it has not; this row asks isl again, over the sets the term holds:
    the instances, less the projection of the reduction's domain onto them,
    where the kernel's ``sizes`` are not negative. ``decided`` when that is
    empty, ``refuted`` with an instance otherwise, and ``assumed`` for a
    term written by hand with no instances recorded.
    """
    word = _EXTREME_WORDS[reduction.op]
    over = ", ".join(reduction.inames)
    statement = (
        f"the {word} stored in {target} over {over} has a term at every "
        "instance, so it has a value"
    )
    identifier = fact_id(
        "nonempty", owner, module=module, line=line, detail=f"{stmt.id}:{position}"
    )
    outer = reduction.outer
    if outer is None:
        return Fact(
            id=identifier,
            kind="nonempty",
            statement=statement,
            term=None,
            status=Status.ASSUMED,
            decided_by=None,
            provenance={"reason": "the term records no instances to ask isl about"},
            where=stmt.where,
            owner=owner,
        )
    count = outer.dim(isl.dim_type.set)
    reached = reduction.domain.project_out(
        isl.dim_type.set, count, reduction.domain.dim(isl.dim_type.set) - count
    )
    reached = reached.align_params(outer.get_space())
    instances = outer.align_params(reached.get_space())
    empty = instances.subtract(reached)
    for k in range(empty.dim(isl.dim_type.param)):
        name = empty.get_dim_name(isl.dim_type.param, k)
        if name in sizes:
            empty = empty.lower_bound_val(isl.dim_type.param, k, 0)
    provenance = {
        "op": reduction.op,
        "instances": str(outer),
        "domain": str(reduction.domain),
    }
    if empty.is_empty():
        return Fact(
            id=identifier,
            kind="nonempty",
            statement=statement,
            term=None,
            status=Status.DECIDED,
            decided_by="isl",
            provenance=provenance,
            where=stmt.where,
            owner=owner,
        )
    point = empty.sample_point()
    return Fact(
        id=identifier,
        kind="nonempty",
        statement=statement,
        term=None,
        status=Status.REFUTED,
        decided_by="isl",
        provenance={
            **provenance,
            "reason": f"the domain of the {word} is empty at {point}",
        },
        where=stmt.where,
        owner=owner,
    )


def _once_over_unrolled(stmt: Any, facts: list[Fact]) -> list[Fact]:
    """A statement's exactness facts, those of an unrolled sum's terms as one.

    Where the statement adds up the terms of a sum over a ``Fin`` of
    ``count`` (:attr:`loopty.term.Stmt.unrolled`), ``count`` facts that say
    the same are the one claim the source writes, made for each point: the
    first stands for them, ``for every d in Fin(3)``.
    """
    if not stmt.unrolled:
        return facts
    alike: dict[str, list[int]] = {}
    for k, fact in enumerate(facts):
        alike.setdefault(fact.statement, []).append(k)
    out = list(facts)
    gone: set[int] = set()
    for positions in alike.values():
        unrolled = [
            (binder, count)
            for binder, count in stmt.unrolled
            if count == len(positions) and count >= 2
        ]
        if len(unrolled) != 1:
            continue
        binder, count = unrolled[0]
        first = facts[positions[0]]
        out[positions[0]] = dataclasses.replace(
            first,
            statement=f"{first.statement} for every {binder} in Fin({count})",
            provenance={**first.provenance, "unrolled": [binder, count]},
        )
        gone.update(positions[1:])
    return [fact for k, fact in enumerate(out) if k not in gone]


def postcondition_id(
    owner: str, *, module: str | None = None, line: int | None = None
) -> str:
    """The id of the fact a kernel's return annotation becomes.

    One builder for it, because a program names the fact of each kernel it
    calls by this id (see :meth:`loopty.kernel.Program.facts`), and an id that
    drifted from the kernel's own would name a fact the ledger does not hold.
    It is keyed by the kernel's definition, ``owner`` with ``module`` and
    ``line`` (see :func:`lanky.ledger.fact_id`), so two kernels of one name
    in two modules have two ids: ``postcondition:spmv.scan@69``.
    """
    return fact_id("postcondition", owner, module=module, line=line)


@dataclass(frozen=True)
class AfterCall:
    """A kernel's postcondition as the term of a fact: a claim about a call.

    ``claim`` names the kernel's parameters, which have values only once a
    call has passed them and the body has run, so it is no closed
    proposition, and an oracle that samples or proves closed propositions
    has nothing to bind its names to. Wrapped, it is offered to no oracle,
    and the fact's status is what running the kernel established
    (:func:`loopty.faithful.postcondition_fact`). It prints as the claim.
    """

    kernel: str
    claim: Any

    def __str__(self) -> str:
        return render(self.claim)


class RestatedPostcondition(AfterCall):
    """The callee owns the proof of a postcondition restated at its call."""

    def lean_obligation(self) -> Any:
        from lanky.obligations import Obligation

        return Obligation(
            declined=(
                f"this row restates the postcondition of {self.kernel} at its call. "
                f"See the postcondition row of {self.kernel} for its proof status"
            )
        )


def postcondition_statement(term: Term, claim: Any) -> str:
    """A postcondition as the ledger says it, and the tolerance its reals are taken to.

    See :mod:`loopty.reals`.
    """
    from loopty.reals import statement

    return statement(term, claim)


def postcondition_facts(
    term: Term,
    owner: str,
    where: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> list[Fact]:
    """The return annotation as a fact, ``assumed`` until a run tests it."""
    if term.post is None:
        return []
    return [
        Fact(
            id=postcondition_id(owner, module=module, line=line),
            kind="postcondition",
            statement=postcondition_statement(term, term.post),
            term=AfterCall(term.name, term.post),
            status=Status.ASSUMED,
            provenance={"kernel": term.name},
            where=where,
            owner=owner,
        )
    ]


def restatement_id(
    owner: str,
    callee: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> str:
    """The id of a program's restatement of a callee's postcondition.

    ``owner``, ``module`` and ``line`` are the program's definition and
    ``callee`` the callee's (``spmv.scan@69``), so two callees of one name
    get a restatement each. One builder, because a requirement the
    postcondition decides rests on the restatement by this id
    (:mod:`loopty.compose`).
    """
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
    """The id of a program's requirement on the array a call passes for ``param``.

    ``requirement:spmv.solve@115:gather:element:perm``: the program's
    definition, the call's label, what is required (``element``, ``nat`` or
    ``layout``) and the callee's parameter.
    """
    return fact_id(
        "requirement",
        owner,
        module=module,
        line=line,
        detail=f"{call}:{kind}:{param}",
    )


def _rests_on(hypotheses: Sequence[Any]) -> tuple[str, ...]:
    """The facts a set of hypotheses rests on, each once, in order."""
    return tuple(
        dict.fromkeys(fact for hypothesis in hypotheses for fact in hypothesis.rests_on)
    )


def requirement_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """One fact per requirement of a program's term.

    A requirement isl decided under the hypotheses that held at its call has
    the question it decided as its term, an :class:`~loopty.oracle.Empty`
    over the points at which a cell would break it where the hypotheses it
    used hold, for the isl oracle to answer again, and rests on the facts
    those hypotheses rest on: a callee's postcondition restated in the
    program, a theorem the program cites. One isl did not decide is a
    checked point of the compiled program, and stays ``assumed``, with the
    reason and the check in its provenance.
    """
    facts: list[Fact] = []
    for requirement in term.requirements:
        identifier = requirement_id(
            owner,
            requirement.call,
            requirement.kind,
            requirement.param,
            module=module,
            line=line,
        )
        provenance: dict[str, Any] = {
            "label": (
                f"{owner}.{requirement.call}: {requirement.kind} {requirement.param}"
            ),
            "call": requirement.call,
            "kernel": requirement.kernel,
            "param": requirement.param,
            "array": requirement.array,
            "requirement": requirement.kind,
            "writer": requirement.writer,
            "offered": [hypothesis.source for hypothesis in requirement.offered],
        }
        if requirement.flag is not None:
            provenance["runtime_check"] = True
            provenance["passed_runtime_checks"] = [identifier]
        if requirement.decided:
            provenance["used"] = [h.source for h in requirement.used]
            statement = requirement.statement
            if requirement.flag is not None:
                # Decided under a fact no run bore out: checked all the same.
                provenance["reason"] = requirement.reason
                provenance["checked"] = (
                    f"the compiled program checks {requirement.array} before "
                    f"{requirement.call} and stops there if a cell fails: "
                    f"{requirement.message}"
                )
                statement = f"{statement} (checked when it runs)"
            facts.append(
                Fact(
                    id=identifier,
                    kind="requirement",
                    statement=statement,
                    term=requirement.question,
                    status=Status.ASSUMED,
                    provenance=provenance,
                    where=requirement.where,
                    owner=owner,
                    rests_on=_rests_on(requirement.used),
                )
            )
            continue
        provenance["reason"] = requirement.reason
        provenance["checked"] = (
            f"the compiled program checks {requirement.array} before "
            f"{requirement.call} and stops there if a cell fails: "
            f"{requirement.message}"
        )
        facts.append(
            Fact(
                id=identifier,
                kind="requirement",
                statement=f"{requirement.statement} (checked when it runs)",
                term=None,
                status=Status.ASSUMED,
                provenance=provenance,
                where=requirement.where,
                owner=owner,
            )
        )
    return facts


def definedness_id(
    owner: str,
    array: str,
    call: str,
    *,
    module: str | None = None,
    line: int | None = None,
) -> str:
    """The id of the fact that a call reads only cells of ``array`` stored before it.

    ``definedness:composition.burgers_rhs@76:f:divergence``: the program's
    definition, the array it made and the label of the call that reads it.
    """
    return fact_id(
        "definedness", owner, module=module, line=line, detail=f"{array}:{call}"
    )


def definedness_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """Whether each edge through an array a program makes carries what is read.

    An array the program makes (``f = Arr.zeros_like(u)``) and that one call
    writes and a later call reads is an internal edge of the program: the
    writer produces it, the reader consumes it, and nobody outside sees it.
    For each call that reads such an array after some call wrote it, one
    fact asks the question :func:`loopty.flow.definedness` answers: is each
    cell it reads one the calls before it stored, or one of the zeros the
    program made the array with? The zeroing stores every cell when the
    program makes the array, so the zeros are stored as much as anything a
    call stores, and a program may mean them: zero padding at a boundary
    is read as the program wrote it, natively and compiled.

    When isl shows it, the fact is the subset question, for the isl oracle
    to decide. Where a call reads zeros no call before it stored, the fact
    says so in its statement (``... or one of the zeros f was made with``),
    and its reason lists the cells (``rhs[i] = ... (composition.py:74) reads
    the zeros at f[0] and f[n - 1]``), so the ledger shows where the zeros
    are read and a reader of it can tell padding that is meant from a
    producer that stores too little. Where no call does, the statement is
    the stricter one, every cell read was stored by a call before it, which
    is what lets a schedule compute the array where it is read instead
    (:meth:`loopty.schedule.Schedule.substitute`, whose own ``definedness``
    fact keeps that claim, since the zeros would not be there). It is
    ``refuted`` by isl only for a cell the call reads that neither a call
    before it nor the zeroing stored, and that the call does not store
    itself, which for an array ``Arr.zeros_like`` made isl never shows.
    When a read is not affine, or is made under a guard isl cannot state,
    and may reach a cell no call stored, the fact stays ``assumed``, with
    the reason: such a read is listed where it may not be made, so the
    cells it is listed at are not cells it is shown to read the zeros at.
    A cell a write isl cannot list, or the reading call itself, may have
    stored before the read is a zero or what that write stored, and the
    reason says it is one or the other. The flags of the checked points,
    which the program's own statements set, are no edge, and the guard they
    put on every later statement is no such guard, since no statement runs
    where one is set.
    """
    flags = dict(term.checks)
    facts: list[Fact] = []
    for array, _typ in term.temporaries:
        if array in flags:
            continue
        writers: list[Any] = []
        calls: list[str] = []
        for scope in term.scopes:
            stmts = [term.stmt(stmt_id) for stmt_id in scope.statements]
            reading = [
                stmt
                for stmt in stmts
                if any(
                    name == array and kind in ("read", "acc")
                    for name, _indices, kind, _inames, _domain in (
                        flow.statement_accesses(stmt, term)
                    )
                )
            ]
            wrote = [stmt for stmt in stmts if stmt.assignee.array == array]
            if reading and writers:
                facts.append(
                    _definedness_fact(
                        term, owner, array, scope, writers, calls, reading, wrote,
                        module=module, line=line,
                    )
                )
            if wrote:
                writers.extend(wrote)
                if scope.call not in calls:
                    calls.append(scope.call)
    return facts


def _definedness_fact(
    term: Term,
    owner: str,
    array: str,
    scope: Any,
    writers: Sequence[Any],
    calls: Sequence[str],
    reading: Sequence[Any],
    own: Sequence[Any],
    *,
    module: str | None,
    line: int | None,
) -> Fact:
    """One fact of :func:`definedness_facts`: one call reading one array.

    ``own`` are the call's statements that store into the array, whose
    cells may have been stored before the call reads them (see
    :func:`loopty.flow.definedness`). The statement that zeroes the array
    where the program made it, ``f.zeros``, stores every cell before any
    call runs.
    """
    zeros = [stmt for stmt in term.stmts if stmt.id == f"{array}.zeros"]
    verdict = flow.definedness(term, array, writers, reading, own, zeros)
    stored_by = " or ".join(calls)
    provenance: dict[str, Any] = {
        "array": array,
        "call": scope.call,
        "writers": list(calls),
        "detail": verdict.detail,
    }
    identifier = definedness_id(owner, array, scope.call, module=module, line=line)
    statement = (
        f"every cell of {array} that {scope.call} reads, {stored_by} stored before it"
    )
    if verdict.ok is True:
        dims = term.array_types[array].ndim
        description = (
            f"cells of {array} that {scope.call} reads are cells {stored_by} stored"
        )
        if verdict.zeros is not None:
            statement = (
                f"every cell of {array} that {scope.call} reads is one {stored_by} "
                f"stored before it or one of the zeros {array} was made with"
            )
            description += f" or zeros {array} was made with"
            provenance["reason"] = verdict.detail
        return Fact(
            id=identifier,
            kind="definedness",
            statement=statement,
            term=Subset(
                verdict.read,
                verdict.stored,
                description,
                tuple(f"a{k}" for k in range(dims)),
                lean=_program_definedness_statement(
                    term,
                    array,
                    writers,
                    reading,
                    zeros if verdict.zeros is not None else (),
                ),
            ),
            status=Status.ASSUMED,
            provenance=provenance,
            where=scope.where,
            owner=owner,
        )
    if verdict.ok is False:
        cell = ", ".join(str(value) for value in verdict.witness or ())
        at = ", ".join(f"{name}={value}" for name, value in verdict.parameters)
        provenance["witness"] = verdict.witness
        provenance["witness_text"] = f"{array}[{cell}]" + (f" at {at}" if at else "")
        provenance["witness_params"] = dict(verdict.parameters)
        provenance["reason"] = (
            f"{verdict.detail}, so the read is of a cell nothing stored before "
            f"it: have {stored_by} store every cell {scope.call} reads"
        )
        return Fact(
            id=identifier,
            kind="definedness",
            statement=statement,
            term=None,
            status=Status.REFUTED,
            decided_by="isl",
            provenance=provenance,
            where=scope.where,
            owner=owner,
        )
    provenance["reason"] = verdict.detail
    return Fact(
        id=identifier,
        kind="definedness",
        statement=statement,
        term=None,
        status=Status.ASSUMED,
        provenance=provenance,
        where=scope.where,
        owner=owner,
    )


def _program_definedness_statement(
    term: Term,
    array: str,
    writers: Sequence[Any],
    reading: Sequence[Any],
    zeros: Sequence[Any],
) -> Any:
    """How Lean states a program's definedness fact, or ``None`` where it cannot.

    As a kernel's (:func:`kernel_definedness_facts`): every read of the call
    is of a cell some statement that stores it wrote before, the writers'
    calls and, where the claim says so, the zeros the program made the array
    with. isl's last writer is the witness; a read or a write it cannot list
    leaves the fact to isl.
    """
    from loopty.obligations import defined_obligation, stated_writers, written_before

    places = [
        (stmt, tuple(indices), inames, domain)
        for stmt in reading
        for name, indices, kind, inames, domain in flow.statement_accesses(stmt, term)
        if name == array and kind in ("read", "acc")
    ]
    # a write isl cannot list counts for nothing, as flow.definedness counts it
    stores = tuple(stated_writers(term, (*zeros, *writers)))
    try:
        found = written_before(term, array, stores, places)
    except Exception:  # noqa: BLE001 - a question isl cannot be asked is isl's
        found = None
    if found is None:
        return None
    return Stated(
        partial(
            defined_obligation,
            term,
            array,
            tuple(stores),
            tuple(places),
            tuple(tuple(per) for per in found[1]),
        )
    )


def scoped_in_bounds_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """In-bounds facts of a program's calls that hold where the calls are made.

    A callee's in-bounds fact of an access whose index is not quasi-affine,
    and which no type bounds, is ``assumed`` in the callee's own ledger: a
    flat ``val[off[r] + j]`` is in bounds only for some ``off``. In a
    program, the call is made where the hypotheses of its
    :class:`~loopty.term.Scope` hold, the postcondition of the call that
    wrote ``off`` and the callee's own argument types among them, and those
    may decide it: ``off[r] + j < off[r] + cnt[r] == off[r + 1] <= nnz``,
    through the cells ``off[r]``, ``off[r + 1]`` and ``cnt[r]``
    (:func:`loopty.hypotheses.discharge`). Such an access gets a fact of the
    program's, keyed by the program's statement, resting on the facts the
    hypotheses it used rest on. One the hypotheses do not decide gets none;
    the callee's own fact says what is known of it.

    An access to a ragged array, or one read at several domains, is left to
    the callee's facts.
    """
    from loopty.hypotheses import discharge

    types = dict(term.params)
    types.update(term.temporaries)
    by_id = {stmt.id: stmt for stmt in term.stmts}
    sizes = flow.size_names(term)
    reflected = dict(term.reflected)
    integral = {
        name
        for name, typ in types.items()
        if isinstance(typ, ArrType) and _integral(typ.dtype)
    }
    known = set(term.sizes) | {
        name
        for name, typ in term.params
        if not isinstance(typ, ArrType) and _integral(typ)
    }
    guarded = {
        requirement_id(owner, req.call, req.kind, req.param, module=module, line=line)
        for req in term.requirements
        if req.flag is not None
    }
    stmt_name = _names(term)
    facts: list[Fact] = []
    for scope in term.scopes:
        for stmt_id in scope.statements:
            stmt = by_id.get(stmt_id)
            if stmt is None:
                continue
            listed: dict[tuple[str, str, str], list[Any]] = {}
            for array, indices, kind, inames, domain in flow.statement_accesses(
                stmt, term
            ):
                arrtype = types.get(array)
                if not isinstance(arrtype, ArrType) or any(arrtype.ragged):
                    continue
                if arrtype.domain is not None:
                    continue
                text = _access_text(array, indices)
                listed.setdefault((array, kind, text), []).append(
                    (tuple(indices), inames, domain)
                )
            for (array, kind, text), places in listed.items():
                if len(places) != 1:
                    continue
                ((indices, inames, domain),) = places
                arrtype = types[array]
                if _justified_by_type(indices, arrtype, types) is not None:
                    continue
                try:
                    relation = flow.access_relation(inames, domain, indices)
                except Exception:  # noqa: BLE001 - not a question to ask, then
                    continue
                if not _is_widened(relation, indices):
                    continue
                goal = _in_cells(indices, arrtype)
                if goal is None:
                    continue
                params = set(domain.get_var_names(isl.dim_type.param))
                outcome = discharge(
                    domain,
                    goal,
                    scope.hypotheses,
                    integral=integral,
                    known=known,
                    nonneg=set(sizes),
                    reflected={k: v for k, v in reflected.items() if k in params},
                    description=(
                        f"instances of {stmt_name(stmt.id)} at which {text} leaves "
                        f"{array} where the hypotheses used hold"
                    ),
                )
                if not outcome.decided:
                    continue
                facts.append(
                    Fact(
                        id=fact_id(
                            "in-bounds",
                            owner,
                            module=module,
                            line=line,
                            detail=f"{stmt.id}:{kind}:{text}",
                        ),
                        kind="in-bounds",
                        statement=(
                            f"{_access_text(array, stmt_name.spelled(stmt, *indices))} "
                            "is "
                            f"in bounds for every instance of {stmt_name(stmt.id)}, "
                            f"where {scope.call} is called at {scope.where}"
                        ),
                        term=outcome.question,
                        status=Status.ASSUMED,
                        provenance={
                            "access": text,
                            "statement": stmt.id,
                            "call": scope.call,
                            "passed_runtime_checks": [
                                item for item in _rests_on(outcome.used)
                                if item in guarded
                            ],
                            "used": [h.source for h in outcome.used],
                        },
                        where=stmt.where,
                        owner=owner,
                        rests_on=_rests_on(outcome.used),
                    )
                )
    return facts


# {{{ calls of other kernels


def call_facts(
    term: Term, owner: str, *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """What each call of another kernel in the body owes, at every point it is made.

    A call inside the body is inlined (:mod:`loopty.calls`), so the callee's
    reads and writes are the caller's statements, with facts of their own.
    What is left is what the callee's contract checks of a call natively,
    which the inlined term relies on, and what the call leaves behind:

    * a row passed, ``A[i]``, is in bounds: its indices are a point of the
      leading axes of ``A``, wherever the call is made (kind ``in-bounds``);
    * every cell read to compute an argument when the call is made, of a
      scalar's value or of a row's indices (``p[i]`` of ``A[p[i]]``), is in
      bounds, whether the callee uses the parameter or not;
    * the cells a gather picks, ``u[cell[c]]``, are in bounds, by the type of
      the indices where they are of the sort of ``u``'s axis;
    * a scalar of an integral sort is a point of it, ``j`` of ``Fin(3)``
      (kind ``argument``);
    * two rows of one array passed share no cell where the callee writes
      either, since its contract refuses two such parameters that share
      storage (kind ``distinct-arguments``); two it only reads may be one;
    * the callee's postcondition holds of what the call passed, after each
      call: a restatement in the caller's names, decided by the call and
      resting on the callee's own postcondition fact (kind
      ``postcondition-in-scope``), as a program restates its callees'.

    isl decides the first four where the indices and values are quasi-affine,
    over the points of the call (:attr:`loopty.term.Call.domain`); each is
    stated for Lean from loopty's own description of the call
    (:mod:`loopty.obligations`). A call made where those points cannot be
    stated leaves them ``assumed``, with the reason.
    """
    facts: list[Fact] = []
    for call in term.calls:
        facts.extend(_call_facts(term, call, owner, module=module, line=line))
    return facts


def _call_facts(
    term: Term, call: Any, owner: str, *, module: str | None, line: int | None
) -> list[Fact]:
    """The facts of one call; see :func:`call_facts`."""
    from loopty.table import table_type

    types = dict(term.params)
    types.update(term.temporaries)
    types.update((name, table_type(values)) for name, values in term.tables)
    sorts = _element_sort_ids(term, owner, module=module, line=line)
    layouts = layout_fact_ids(term, owner, module=module, line=line)
    key = {"module": module, "line": line}
    at = f"wherever {call.label} is called at {call.where}"
    common = {"call": call.label, "callee": call.callee, **_call_unnarrowed(call)}
    facts: list[Fact] = []

    def assumed(identifier: str, kind: str, statement: str, reason: str) -> Fact:
        return Fact(
            id=identifier,
            kind=kind,
            statement=statement,
            term=None,
            status=Status.ASSUMED,
            provenance={**common, "reason": reason},
            where=call.where,
            owner=owner,
        )

    def row_fact(argument: Any, what: str) -> Fact | None:
        array = argument.array
        arrtype = types.get(array)
        if not isinstance(arrtype, ArrType):
            return None
        prefix = tuple(argument.prefix)
        text = _access_text(array, prefix)
        identifier = fact_id(
            "in-bounds", owner, detail=f"{call.label}:{argument.param}:{text}", **key
        )
        statement = f"{text}, {what}, is in bounds {at}"
        if call.unknown:
            return assumed(identifier, "in-bounds", statement, call.unknown)
        virtual = ArrType(
            axes=tuple(arrtype.axes[: len(prefix)]),
            dtype=arrtype.dtype,
            ragged=tuple(arrtype.ragged[: len(prefix)]),
            domain=(
                arrtype.domain.leading(len(prefix))
                if arrtype.domain is not None else None
            ),
        )
        reason = _justified_by_type(prefix, virtual, types)
        if reason is not None:
            return Fact(
                id=identifier,
                kind="in-bounds",
                statement=f"{text}, {what}, is in bounds by type ({reason})",
                term=None,
                status=Status.DECIDED,
                decided_by="type",
                provenance={**common, "rule": "index type", "reason": reason},
                where=call.where,
                owner=owner,
                rests_on=_by_type_rests_on([prefix], types, sorts, layouts),
            )
        try:
            relation = flow.access_relation(call.inames, call.domain, prefix)
            if _is_widened(relation, prefix):
                raise flow.NonAffine("widened")
            described = flow.cell_set(virtual, prefix, reflections=term.reflections)
            reached, cells = _align_both(relation.range(), described)
            sizes = flow.size_names(term)
            reached = flow.assume_sizes(reached, sizes)
            cells = flow.assume_sizes(cells, sizes)
        except Exception as exc:  # noqa: BLE001 - an unstatable rule is ASSUMED
            why = (
                "the index is not quasi-affine and its type does not bound it, "
                "so isl is not asked"
                if isinstance(exc, flow.NonAffine)
                else f"no isl form: {exc}"
            )
            return assumed(identifier, "in-bounds", statement, why)
        return Fact(
            id=identifier,
            kind="in-bounds",
            statement=statement,
            term=Subset(
                reached,
                cells,
                description=f"rows {text} reaches are rows {array} has",
                labels=tuple(f"a{k}" for k in range(len(prefix))),
                lean=Stated(
                    partial(
                        in_bounds_obligation,
                        term,
                        ((prefix, tuple(call.inames), call.domain),),
                        described,
                        array,
                        text,
                    )
                ),
            ),
            status=Status.ASSUMED,
            provenance={**common, "access": text},
            where=call.where,
            owner=owner,
        )

    rows: dict[str, list[Any]] = {}
    # One fact for an index row however many gathers read through it, which
    # names them all: X[cell[c]] and Y[cell[c]] read cell[c] once each.
    indices: dict[str, tuple[Any, list[str]]] = {}
    for argument in call.arguments:
        index = argument.index
        if argument.kind == "gather" and index.kind == "row":
            text = _access_text(index.array, index.prefix)
            indices.setdefault(text, (index, []))[1].append(argument.param)
    def read_facts(param: str, expr: Any, what: str) -> None:
        """Every cell read to compute ``expr`` when the call is made, in bounds.

        Natively an argument is computed when the call is made, every read
        of it, whether the callee uses the parameter or not; inlined, a read
        the callee never reaches is not in the term. So each is a fact of
        the call: of a scalar's value, and of the indices of a row, ``p[i]``
        of ``A[p[i]]``, whose row is in bounds by ``p``'s type wherever
        ``p[i]`` is.
        """
        for array, indices, summed in _reads_of(expr):
            read = Argument(param, "row", "", array, indices)
            if summed:
                text = _access_text(array, indices)
                facts.append(
                    assumed(
                        fact_id(
                            "in-bounds",
                            owner,
                            detail=f"{call.label}:{param}:{text}",
                            **key,
                        ),
                        "in-bounds",
                        f"{text}, {what}, is in bounds {at}",
                        "it is read inside a sum the value computes, whose "
                        "points the call's facts do not state",
                    )
                )
                continue
            fact = row_fact(read, what)
            if fact is not None:
                facts.append(fact)

    for index, params in indices.values():
        what = f"the indices of the cells passed as {_listed(params)}"
        fact = row_fact(
            Argument(params[0], "row", index.spelled, index.array, index.prefix),
            what,
        )
        if fact is not None:
            facts.append(fact)
        read_facts(params[0], index.prefix, f"read for {what}")
    for argument in call.arguments:
        if argument.kind == "row":
            what = f"the row passed to {call.callee} as {argument.param}"
            fact = row_fact(argument, what)
            if fact is not None:
                facts.append(fact)
            read_facts(argument.param, argument.prefix, f"read for {what}")
            rows.setdefault(argument.array, []).append(argument)
        elif argument.kind == "gather":
            facts.append(_gather_fact(term, call, argument, types, sorts, layouts,
                                      owner, at, common, key))
        elif argument.kind == "scalar":
            fact = _argument_fact(term, call, argument, types, sorts, layouts,
                                  owner, at, common, key)
            if fact is not None:
                facts.append(fact)
            read_facts(
                argument.param,
                argument.value,
                f"read for the value passed to {call.callee} as {argument.param}",
            )
    for array, sharing in rows.items():
        for first_position, first in enumerate(sharing):
            for second in sharing[first_position + 1 :]:
                if not (first.written or second.written):
                    # two rows the callee only reads may be one row: reads
                    # do not race, and its contract lets them share storage
                    continue
                facts.append(
                    _distinct_fact(term, call, array, first, second, owner, at,
                                   common, key)
                )
    if call.post is not None:
        facts.append(
            Fact(
                id=fact_id(
                    "postcondition-in-scope",
                    owner,
                    detail=f"{call.label}:{call.definition}",
                    **key,
                ),
                kind="postcondition-in-scope",
                statement=(
                    f"after each call {_call_text(call)} at {call.where}: "
                    f"{postcondition_statement(term, call.post)}"
                ),
                term=RestatedPostcondition(call.callee, call.post),
                status=Status.DECIDED,
                decided_by="call",
                provenance={
                    **common,
                    "rule": (
                        f"every call of {call.callee} leaves its postcondition "
                        "true of what it was passed, so it holds after each "
                        f"call {owner} makes, at every point it makes it"
                    ),
                },
                where=call.where,
                owner=owner,
                rests_on=(call.postcondition,) if call.postcondition else (),
            )
        )
    return facts


def _reads_of(expr: Any, summed: bool = False) -> list[tuple[str, tuple, bool]]:
    """Every array read in ``expr``: the array, the indices, and whether in a sum.

    ``x[col[r, 0]]`` reads ``x`` at ``col[r, 0]`` and ``col`` at ``(r, 0)``.
    """
    out: list[tuple[str, tuple, bool]] = []
    aggregate = getattr(expr, "aggregate", None)
    if isinstance(expr, prim.Subscript) and isinstance(aggregate, prim.Variable):
        index = expr.index if isinstance(expr.index, tuple) else (expr.index,)
        out.append((aggregate.name, tuple(index), summed))
        for part in index:
            out.extend(_reads_of(part, summed))
    elif hasattr(expr, "binders") and isinstance(expr, prim.ExpressionNode):
        out.extend(_reads_of(expr.body, True))
        out.extend(_reads_of(getattr(expr, "guard", None), True))
    elif isinstance(expr, prim.ExpressionNode):
        for arg in init_args(expr):
            out.extend(_reads_of(arg, summed))
    elif isinstance(expr, tuple | list):
        for item in expr:
            out.extend(_reads_of(item, summed))
    return out


def _call_text(call: Any) -> str:
    """A call as the body wrote it, ``element(X[cell[c]], Y[cell[c]], M[c])``."""
    return f"{call.callee}({', '.join(a.spelled for a in call.arguments)})"


def _call_unnarrowed(call: Any) -> dict[str, Any]:
    """The provenance of a call's facts whose guard isl could not state whole."""
    if not call.unnarrowed:
        return {}
    return {
        "unnarrowed": [
            {"conjunct": conjunct, "why": why} for conjunct, why in call.unnarrowed
        ]
    }


def _gather_fact(
    term: Term,
    call: Any,
    argument: Any,
    types: dict[str, Any],
    sorts: Mapping[str, tuple[str, ...]],
    layouts: Mapping[str, tuple[str, ...]],
    owner: str,
    at: str,
    common: dict[str, Any],
    key: dict[str, Any],
) -> Fact:
    """The cells a gather picks are cells of its array: by the indices' type.

    Natively ``u[cell[c]]`` reads every cell the row ``cell[c]`` names when
    the call is made, so each of them is owed, whether the callee reads it
    or not. An index of the sort of ``u``'s first axis is a point of it,
    which the contract and the element-sort facts of the writes into the
    index array keep; another is left ``assumed``.
    """
    index = argument.index
    source = types.get(argument.array)
    shown = argument.spelled
    identifier = fact_id(
        "in-bounds", owner, detail=f"{call.label}:{argument.param}:{shown}", **key
    )
    passed = f"the cells {shown} picks, passed as {argument.param}, are in bounds"
    statement = f"{passed} {at}"
    index_type = types.get(index.array)
    sort = index_type.dtype if isinstance(index_type, ArrType) else None
    if (
        isinstance(source, ArrType)
        and isinstance(sort, FinType)
        and source.axes
        and not source.ragged[0]
        and structurally_equal(sort.bound, source.axes[0])
    ):
        reason = f"the entries of {index.array} : {sort}"
        return Fact(
            id=identifier,
            kind="in-bounds",
            statement=f"{passed} by type ({reason})",
            term=None,
            status=Status.DECIDED,
            decided_by="type",
            provenance={**common, "rule": "index type", "reason": reason},
            where=call.where,
            owner=owner,
            rests_on=(*sorts.get(index.array, ()), *layouts.get(index.array, ())),
        )
    return Fact(
        id=identifier,
        kind="in-bounds",
        statement=statement,
        term=None,
        status=Status.ASSUMED,
        provenance={
            **common,
            "reason": (
                f"the entries of {index.array} are {sort}, and not points of the "
                f"first axis of {argument.array}, so nothing bounds them"
            ),
        },
        where=call.where,
        owner=owner,
    )


def _argument_fact(
    term: Term,
    call: Any,
    argument: Any,
    types: dict[str, Any],
    sorts: Mapping[str, tuple[str, ...]],
    layouts: Mapping[str, tuple[str, ...]],
    owner: str,
    at: str,
    common: dict[str, Any],
    key: dict[str, Any],
) -> Fact | None:
    """A scalar of an integral sort is a point of it, wherever the call is made.

    ``Fin[m]`` asks ``0 <= v < m`` and ``Nat`` asks ``0 <= v``, in the
    caller's names; ``Int``, and a sort that is not integral, ask nothing the
    trace has not checked. A value read from an array of the sort, or a
    scalar of it, is one by type.
    """
    from lanky.prelude import Refined

    sort = argument.sort
    base = sort.base if isinstance(sort, Refined) else sort
    natural = getattr(base, "name", None) == "Nat"
    if not (isinstance(base, FinType) or natural):
        return None
    value = argument.value
    shown = render(value) if isinstance(value, prim.ExpressionNode) else repr(value)
    identifier = fact_id(
        "argument", owner, detail=f"{call.label}:{argument.param}", **key
    )
    passed = (
        f"{shown}, passed to {call.callee} as {argument.param}, is a point of {base}"
    )
    statement = f"{passed} {at}"
    common = {**common, "param": argument.param, "value": shown, "sort": str(base)}

    def assumed(reason: str) -> Fact:
        return Fact(
            id=identifier,
            kind="argument",
            statement=statement,
            term=None,
            status=Status.ASSUMED,
            provenance={**common, "reason": reason},
            where=call.where,
            owner=owner,
        )

    if argument.unfixed:
        return assumed(
            f"the sort names {', '.join(argument.unfixed)}, which nothing the "
            "call passes fixes"
        )
    if isinstance(base, FinType):
        virtual = ArrType(axes=(base.bound,), dtype=base, ragged=(False,))
        reason = _justified_by_type((value,), virtual, types)
        if reason is not None:
            return Fact(
                id=identifier,
                kind="argument",
                statement=f"{passed} by type ({reason})",
                term=None,
                status=Status.DECIDED,
                decided_by="type",
                provenance={**common, "rule": "index type", "reason": reason},
                where=call.where,
                owner=owner,
                rests_on=_by_type_rests_on([(value,)], types, sorts, layouts),
            )
    if call.unknown:
        return assumed(call.unknown)
    try:
        relation = flow.access_relation(call.inames, call.domain, (value,))
        if _is_widened(relation, (value,)):
            raise flow.NonAffine("widened")
        if isinstance(base, FinType):
            points = flow.cell_set(
                ArrType(axes=(base.bound,), dtype=base, ragged=(False,)),
                (value,),
                reflections=term.reflections,
            )
        else:
            points = isl.Set("{ [a0] : a0 >= 0 }")
        relation, points = _align_both(relation, points)
        outside = relation.intersect_range(points.complement()).domain()
        outside = flow.assume_sizes(outside, flow.size_names(term))
    except Exception as exc:  # noqa: BLE001 - an unstatable rule is ASSUMED
        return assumed(
            f"the value is not quasi-affine and its type does not say it is a "
            f"point of {base}, so isl is not asked"
            if isinstance(exc, flow.NonAffine)
            else f"no isl form: {exc}"
        )
    return Fact(
        id=identifier,
        kind="argument",
        statement=statement,
        term=Empty(
            outside,
            description=(
                f"points at which {call.label} is given a {argument.param} outside "
                f"{base}"
            ),
            labels=tuple(call.inames),
            lean=Stated(partial(argument_obligation, term, call, value, base)),
        ),
        status=Status.ASSUMED,
        provenance=common,
        where=call.where,
        owner=owner,
    )


def _distinct_fact(
    term: Term,
    call: Any,
    array: str,
    first: Any,
    second: Any,
    owner: str,
    at: str,
    common: dict[str, Any],
    key: dict[str, Any],
) -> Fact:
    """Two rows of one array passed to one call, one of them written, share no cell.

    Natively the callee's contract refuses two array parameters that share
    storage where it writes either, so the rows' indices differ at every
    point the call is made at,
    on the axes both fix: isl decides the emptiness of the points where they
    agree, and refutes it with one.
    """
    shared = min(len(first.prefix), len(second.prefix))
    identifier = fact_id(
        "distinct-arguments",
        owner,
        detail=f"{call.label}:{first.param}:{second.param}",
        **key,
    )
    statement = (
        f"{first.spelled} and {second.spelled}, passed to {call.callee} as "
        f"{first.param} and {second.param}, share no cell of {array} {at}"
    )
    provenance = {**common, "array": array}
    if call.unknown:
        return Fact(
            id=identifier,
            kind="distinct-arguments",
            statement=statement,
            term=None,
            status=Status.ASSUMED,
            provenance={**provenance, "reason": call.unknown},
            where=call.where,
            owner=owner,
        )
    pairs = list(zip(first.prefix[:shared], second.prefix[:shared], strict=True))
    try:
        left = flow.access_relation(call.inames, call.domain, [p for p, _ in pairs])
        right = flow.access_relation(call.inames, call.domain, [q for _, q in pairs])
        if _is_widened(left, pairs) or _is_widened(right, pairs):
            raise flow.NonAffine("widened")
        left, right = _align_both(left, right)
        agree = left.intersect(right).domain()
        agree = flow.assume_sizes(agree, flow.size_names(term))
    except Exception as exc:  # noqa: BLE001 - an unstatable rule is ASSUMED
        return Fact(
            id=identifier,
            kind="distinct-arguments",
            statement=statement,
            term=None,
            status=Status.ASSUMED,
            provenance={
                **provenance,
                "reason": (
                    "an index of the rows is not quasi-affine, so isl is not asked"
                    if isinstance(exc, flow.NonAffine)
                    else f"no isl form: {exc}"
                ),
            },
            where=call.where,
            owner=owner,
        )
    return Fact(
        id=identifier,
        kind="distinct-arguments",
        statement=statement,
        term=Empty(
            agree,
            description=(
                f"points at which {first.spelled} and {second.spelled} are one row"
            ),
            labels=tuple(call.inames),
            lean=Stated(
                partial(distinct_arguments_obligation, term, call, tuple(pairs))
            ),
        ),
        status=Status.ASSUMED,
        provenance=provenance,
        where=call.where,
        owner=owner,
    )


# }}}


def _integral(sort: Any) -> bool:
    """Whether the points of ``sort`` are integers, which isl can compare."""
    from loopty.contract import integral_sort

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


# }}}


def evaluation_bounds(
    term: Term, owner: str = "", *, module: str | None = None, line: int | None = None
) -> list[Fact]:
    """The reads Python made in discarded conditions, over their pre-branch paths."""
    if not term.evaluations:
        return []
    observed = dataclasses.replace(
        term, stmts=term.evaluations, evaluations=(),
        params=(*term.params, *term.temporaries), temporaries=(),
    )
    return in_bounds_facts(observed, owner or term.name, module=module, line=line)


def facts_for(
    term: Term,
    owner: str = "",
    where: str = "",
    *,
    module: str | None = None,
    line: int | None = None,
) -> list[Fact]:
    """Every obligation ``term`` owes, in the order the rules generate them.

    ``owner`` is the decorated object's qualified name, which the ledger prints;
    ``where`` is the kernel's own ``file:line``, used by the facts that belong
    to the kernel as a whole rather than to one statement. ``module`` and
    ``line`` complete the kernel's definition, the module its file's path
    gives it and the line it is defined at, and every id is keyed by all
    three (:func:`lanky.ledger.fact_id`), so the ids are stable across runs
    and two kernels of one name in two modules do not share them.
    """
    owner = owner or term.name
    key = {"module": module, "line": line}
    if term.scratch and not term.scopes and not (
        set(dict(term.temporaries)) - set(term.scratch)
    ):
        # a kernel's scratch owes what an array of its own owes: its accesses
        # in bounds, its writes distinct, and every read written before
        import dataclasses

        term = dataclasses.replace(
            term, params=(*term.params, *term.temporaries), temporaries=()
        )
    declared = dict.fromkeys(
        typ.layout
        for _, typ in (*term.params, *term.temporaries)
        if isinstance(typ, ArrType) and typ.layout is not None
    )
    return [
        *(fact for layout in declared for fact in layout.facts()
          if fact.kind in ("layout-in-bounds", "layout-one-for-one")),
        *in_bounds_facts(term, owner, include_temporaries=True, **key),
        *evaluation_bounds(term, owner, **key),
        *_published_stores(term, owner, **key),
        *layout_facts(term, owner, **key),
        *write_disjointness_facts(term, owner, **key),
        *kernel_definedness_facts(term, owner, **key),
        *ordering_facts(term, owner, where, **key),
        *reduction_facts(term, owner, **key),
        *postcondition_facts(term, owner, where, **key),
        *call_facts(term, owner, **key),
    ]
