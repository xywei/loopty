"""Expression keeping, table-sum hoisting, and term replacement helpers."""

from __future__ import annotations

import dataclasses
import itertools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import pymbolic.primitives as prim
from lanky.terms import Subscript, Var, init_args, render
from lanky.terms import Sum as LankySum

from loopty.ir.expr import EXPR_NODE_TYPES, PRODUCT_TYPES, SUBSCRIPT_TYPES, VAR_TYPES
from loopty.ir.term import ArrType, Reduction, Stmt, Term, sequenced

from .identities import (
    IllegalRewrite,
    Match,
    _as_kernel,
    _base,
    _bound_of,
    _names,
    _stored_class,
    _sum_domain,
)
from .rewrite import Kept, Rewritten


def _fold(exprs: Sequence[Any], binder: str) -> Any:
    """The one term ``exprs`` are at ``binder = 0, 1, ...``, or ``None``."""
    from loopty.verify.hypotheses import structural_key

    count = len(exprs)
    variable = Var(binder)

    def visit(items: list[Any]) -> Any:
        first = items[0]
        if all(isinstance(item, bool) for item in items):
            return first if len(set(items)) == 1 else _NO_FOLD
        if all(isinstance(item, int) and not isinstance(item, bool) for item in items):
            if len(set(items)) == 1:
                return first
            if items == list(range(count)):
                return variable
            return _NO_FOLD
        if all(isinstance(item, tuple) for item in items):
            if len({len(item) for item in items}) != 1:
                return _NO_FOLD
            out = tuple(visit([item[k] for item in items]) for k in range(len(first)))
            return _NO_FOLD if any(part is _NO_FOLD for part in out) else out
        if all(isinstance(item, EXPR_NODE_TYPES) for item in items):
            if len({type(item) for item in items}) != 1:
                return _NO_FOLD
            args = [init_args(item) for item in items]
            out = visit([tuple(arg) for arg in args])
            if out is _NO_FOLD:
                return _NO_FOLD
            return type(first)(*out)
        keys = {structural_key(item) for item in items}
        return first if len(keys) == 1 else _NO_FOLD

    found = visit(list(exprs))
    return None if found is _NO_FOLD else found


#: What :func:`_fold` returns inside where the terms do not fold.
_NO_FOLD = object()


def _chain(expr: Any, depth: int) -> list[Any] | None:
    """The sums nested in ``expr``, outermost first, each a factor of the one outs..."""
    out = []
    node = expr
    while isinstance(node, LankySum) and len(out) < depth:
        out.append(node)
        inner = [
            factor for factor in _factors(node.body) if isinstance(factor, LankySum)
        ]
        if len(inner) != 1:
            break
        node = inner[0]
    return out if len(out) >= depth else None


def _factors(expr: Any) -> list[Any]:
    """The factors of a product, nested products flattened; ``[expr]`` otherwise."""
    if isinstance(expr, PRODUCT_TYPES):
        return [f for child in expr.children for f in _factors(child)]
    return [expr]


def _replaced_node(expr: Any, old: Any, new: Any) -> Any:
    """``expr`` with the node ``old``, that object, replaced by ``new``."""
    if expr is old:
        return new
    if isinstance(expr, LankySum):
        body = _replaced_node(expr.body, old, new)
        return expr if body is expr.body else LankySum(expr.binders, body, expr.guard)
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        items = tuple(_replaced_node(arg, old, new) for arg in args)
        if all(a is b for a, b in zip(items, args, strict=True)):
            return expr
        return type(expr)(*items)
    if isinstance(expr, tuple):
        items = tuple(_replaced_node(item, old, new) for item in expr)
        return expr if all(a is b for a, b in zip(items, expr, strict=True)) else items
    return expr


def _kept_indices(
    inner: LankySum, loops: Sequence[str], summed: Sequence[str] = ()
) -> list[str] | None:
    """The loops a kept sum is stored over, in the order the passes run."""
    from loopty.verify.hypotheses import _names as names_of

    ((binder, _sort),) = inner.binders
    free = [name for name in loops if name in names_of(inner.body)]
    cells = [
        factor
        for factor in _factors(inner.body)
        if isinstance(factor, SUBSCRIPT_TYPES)
        and isinstance(factor.aggregate, VAR_TYPES)
        and binder.name in names_of(factor.index)
    ]
    if not cells:
        return free or None
    # the data the pass runs along: the cell that reads the most of the sums'
    # binders, w[x, d, e, c, b, a] beside Fr[d, i, a]
    binders = {*summed, binder.name}
    cell = max(
        cells,
        key=lambda found: (
            len(names_of(found.index) & binders),
            len(_index_tuple(found)),
        ),
    )
    indices = _index_tuple(cell)
    placed: list[str] = []
    for index in indices:
        if isinstance(index, VAR_TYPES):
            placed.append(index.name)
        elif not (isinstance(index, int) and not isinstance(index, bool)):
            return None
    others = [name for name in free if name not in placed]
    if binder.name in placed and len(others) == 1:
        placed[placed.index(binder.name)] = others[0]
        others = []
    placed = [name for name in placed if name != binder.name]
    out = [*placed, *others]
    return out if all(name in loops for name in out) else None


def _index_tuple(cell: prim.Subscript) -> tuple[Any, ...]:
    index = cell.index
    return index if isinstance(index, tuple) else (index,)


def _extent(name: str, stmt: Stmt, term: Term, bounds: Mapping[str, Any]) -> Any:
    """The extent of a loop of a kept array: a sum's bound, or an axis the loop in..."""
    if name in bounds:
        return bounds[name]
    types = term.array_types
    accesses = [stmt.assignee]
    for access in accesses:
        typ = types.get(access.array)
        if not isinstance(typ, ArrType) or typ.domain is not None:
            continue
        for position, index in enumerate(access.indices):
            if isinstance(index, VAR_TYPES) and index.name == name:
                return typ.axes[position]
    return None


def _fresh_name(stem: str, taken: set[str]) -> str:
    from loopty.verify.hypotheses import _fresh

    name = stem if stem not in taken else _fresh(stem, taken)
    taken.add(name)
    return name


def keep_term(rewritten: Rewritten, keep: Any, text: str, at: str) -> Rewritten:
    """The rewrite with the sums its right side nests stored, ``keep=("r_pass", ....."""
    from loopty.ir.flow import domain_set
    from loopty.ir.term import Access, Binder, Callsite
    from loopty.verify.hypotheses import substitute

    names = (keep,) if isinstance(keep, str) else tuple(keep)
    term = rewritten.after
    taken = _taken(term)
    for name in names:
        if not isinstance(name, str) or not name.isidentifier():
            raise IllegalRewrite(
                f"{text}: keep= names the arrays the nested sums are stored in, "
                f"and {name!r} is no name"
            )
        if name in taken or names.count(name) > 1:
            raise IllegalRewrite(
                f"{text}: keep= names a new array, and {term.name} has a {name} already"
            )
    taken |= set(names)
    by_stmt: dict[str, list[Match]] = {}
    for match in rewritten.matches:
        by_stmt.setdefault(match.stmt, []).append(match)
    if len(by_stmt) != 1:
        raise IllegalRewrite(
            f"{text}: keep= stores the sums of one statement's rewrite, and the "
            f"rewrite changed {len(by_stmt)}"
        )
    ((stmt_id, matches),) = by_stmt.items()
    stmt = term.stmt(stmt_id)
    original = rewritten.before.stmt(stmt_id)
    # sums of tables, each computed once, where the right sides are no one nest
    conditional = any(
        condition.kind != "index" for match in matches for condition in match.conditions
    )
    if conditional or not _one_chain(stmt, matches, len(names)):
        sums = _table_sums(rewritten, stmt_id)
        if sums is not None and len(sums) >= len(names):
            return _keep_sums(rewritten, stmt_id, names, sums, taken, text, at)
    theorem = matches[0].identity.name
    folded, generic = None, matches[0].replaced
    if len(matches) > 1:
        generic = None
        for binder, count in stmt.unrolled:
            if count != len(matches):
                continue
            folded = _fresh_name(binder, taken)
            generic = _fold([match.replaced for match in matches], folded)
            if generic is not None:
                break
        if generic is None:
            raise IllegalRewrite(
                f"{text}: the {len(matches)} matches of {theorem} do not come "
                "from one written-out sum, so keep= has no one nest to store "
                "each sum in; rewrite without keep="
            )
    if _chain(generic, len(names) + 1) is None:
        raise IllegalRewrite(
            f"{text}: {theorem} nests fewer sums than keep= stores plus one; "
            f"keep= names the inner ones, innermost first, and names "
            f"{len(names)}"
        )
    loops = [*stmt.inames, *([folded] if folded else [])]
    spelled = dict(zip(stmt.inames, stmt.spelled or stmt.inames, strict=False))
    bounds: dict[str, Any] = {}
    if folded:
        bounds[folded] = len(matches)
        spelled[folded] = next(
            binder for binder, count in stmt.unrolled if count == len(matches)
        )
    for found in _chain(generic, len(names) + 1) or ():
        for var, sort in found.binders:
            bounds[var.name] = _base(sort).bound
            spelled.setdefault(var.name, var.name)
    exactness = _stored_class(rewritten.before, original)
    element = term.array_types[stmt.assignee.array].dtype
    where = at or stmt.where
    new_stmts: list[Stmt] = []
    kept: list[Kept] = []
    binders: list[Any] = []
    callsites: list[Any] = []
    temporaries: list[tuple[str, ArrType]] = []
    outer = generic
    for depth, name in enumerate(names):
        chain = _chain(outer, len(names) + 1 - depth)
        if chain is None:
            raise IllegalRewrite(f"{text}: the sums {theorem} nests do not nest here")
        inner = chain[-1]
        open_loops = [
            *loops,
            *(var.name for found in chain[:-1] for var, _ in found.binders),
        ]
        indices = _kept_indices(
            inner,
            open_loops,
            [var.name for found in chain for var, _ in found.binders],
        )
        if indices is None:
            raise IllegalRewrite(
                f"{text}: the sum keep= stores in {name} reads names that are no "
                "loops of the statement, so it has no cells to be stored in"
            )
        shape = []
        for index in indices:
            extent = _extent(index, original, rewritten.before, bounds)
            if extent is None:
                raise IllegalRewrite(
                    f"{text}: the loop {spelled.get(index, index)} of {name} has "
                    "no extent loopty can read off the statement"
                )
            shape.append(extent)
        fresh = {
            index: _fresh_name(spelled.get(index, index), taken) for index in indices
        }
        ((binder_var, binder_sort),) = inner.binders
        summed = _fresh_name(binder_var.name, taken)
        body = substitute(
            inner.body,
            {
                **{old: Var(new) for old, new in fresh.items()},
                binder_var.name: Var(summed),
            },
        )
        inames = tuple(fresh[index] for index in indices)
        stmt_new = Stmt(
            id=_fresh_name(f"{stmt.id}_{name}", taken),
            inames=inames,
            domain=domain_set(
                inames,
                tuple(shape),
                reflections=term.reflections,
            ),
            assignee=Access(name, tuple(Var(iname) for iname in inames)),
            expr=0,
            kind="assign",
            guard=None,
            where=where,
            # a block of its own, before the rewritten statement's
            order=(-1 - depth, *([0] * len(inames))),
            text=(
                f"{name}[{', '.join(spelled.get(i, i) for i in indices)}] = "
                "reduce_sum(...)"
            ),
            spelled=tuple(spelled.get(index, index) for index in indices),
        )
        expr = _as_kernel(
            LankySum(((Var(summed), binder_sort),), body, None),
            stmt_new,
            (),
            exactness,
            term,
        )
        new_stmts.append(dataclasses.replace(stmt_new, expr=expr))
        temporaries.append(
            (
                name,
                ArrType(axes=tuple(shape), dtype=element, ragged=(False,) * len(shape)),
            )
        )
        kept.append(Kept(name, stmt_new.id, inames, stmt_new.spelled, tuple(shape)))
        for index, iname in zip(indices, inames, strict=True):
            binders.append(
                Binder(iname, spelled.get(index, index), where, scope=(name,))
            )
        binders.append(Binder(summed, binder_var.name, where, sum=True, scope=(name,)))
        callsites.append(Callsite((name,), name, where))
        from lanky.ir import Subscript

        cell = Subscript(Var(name), tuple(Var(index) for index in indices))
        outer = _replaced_node(outer, inner, cell)
    # A theorem can spell the surviving reduction differently from its
    if (
        len(names) == len(matches) == 1
        and matches[0].old is original.expr
        and isinstance(original.expr, Reduction)
        and len(original.expr.inames) == 2
        and isinstance(outer, LankySum)
        and len(outer.binders) == 1
        and outer.guard is None
    ):
        ((axis, sort),) = outer.binders
        name = original.expr.inames[0]
        if name not in _names(outer):
            body = substitute(outer.body, {axis.name: Var(name)})
            outer = LankySum(((Var(name), sort),), body, None)
    # the rewritten statement reads the outermost kept array where it summed
    expr = stmt.expr
    for position, match in enumerate(matches):
        here = outer if folded is None else substitute(outer, {folded: position})
        new = _as_kernel(here, stmt, match.within, exactness, term)
        expr = _replaced_identity(expr, match.new, new)
    ordered: list[Stmt] = []
    for other in term.stmts:
        if other.id == stmt_id:
            ordered.extend(new_stmts)
            ordered.append(dataclasses.replace(stmt, expr=expr))
        else:
            ordered.append(other)
    after = dataclasses.replace(
        term,
        stmts=_renumbered(ordered),
        temporaries=(*term.temporaries, *temporaries),
        binders=(*_binders(term), *binders),
        callsites=(*term.callsites, *callsites),
    )
    return dataclasses.replace(rewritten, after=after, kept=tuple(kept))


def kept_reads(term: Term, rewritten: Rewritten) -> dict[str, set[str]]:
    """What the sums ``keep=`` stores read, by the statement they stand before."""
    from loopty.ir.trace import accesses_in

    ours = {stmt.id for stmt in term.stmts}
    out: dict[str, set[str]] = {}
    reads: set[str] = set()
    for stmt in rewritten.after.stmts:
        if stmt.id not in ours:
            reads |= {access.array for access in accesses_in(stmt.expr)}
        elif reads:
            out[stmt.id], reads = reads, set()
    return out


def _one_chain(stmt: Stmt, matches: Sequence[Match], kept: int) -> bool:
    """Whether the matches are one theorem's nest of sums, as ``keep=`` stores pas..."""
    if len({id(match.identity) for match in matches}) != 1:
        return False
    generic = matches[0].replaced
    if len(matches) > 1:
        generic = None
        for binder, count in stmt.unrolled:
            if count == len(matches):
                generic = _fold([match.replaced for match in matches], binder)
                if generic is not None:
                    break
    return generic is not None and _chain(generic, kept + 1) is not None


@dataclass(frozen=True, eq=False)
class _TableSum:
    """The sums of tables of a rewritten statement that are one sum at other indices."""

    template: Any
    binders: tuple[str, ...]
    bounds: tuple[Any, ...]
    exactness: str
    occurrences: tuple[tuple[Reduction, tuple[Any, ...]], ...]
    axes: tuple[Any, ...]


def _table_sums(rewritten: Rewritten, stmt_id: str) -> list[_TableSum] | None:
    """The sums the theorems' right sides add that read only tables, in order."""
    from loopty.ir.trace import reductions_in
    from loopty.verify.hypotheses import structural_key

    after = rewritten.after
    stmt = after.stmt(stmt_id)
    old = {id(found) for found in reductions_in(rewritten.before.stmt(stmt_id).expr)}
    written = {other.assignee.array for other in after.stmts}
    written |= {name for name, _ in after.temporaries}
    types = after.array_types
    groups: dict[Any, dict[str, Any]] = {}
    for found in reductions_in(stmt.expr):
        if id(found) in old or found.op != "sum" or reductions_in(found.body):
            continue
        shape = _templated(found, written, types)
        if shape is None:
            continue
        template, arguments, axes = shape
        bounds = tuple(_bound_of(found, iname) for iname in found.inames)
        if any(bound is None for bound in bounds):
            continue
        key = (
            structural_key(template),
            tuple(render(bound) for bound in bounds),
            found.exactness,
        )
        group = groups.setdefault(
            key,
            {
                "template": template,
                "bounds": bounds,
                "exactness": found.exactness,
                "occurrences": [],
                "axes": axes,
            },
        )
        group["occurrences"].append((found, arguments))
    if not groups:
        return None
    return [
        _TableSum(
            template=group["template"],
            binders=tuple(f"_b{k}" for k in range(len(group["bounds"]))),
            bounds=group["bounds"],
            exactness=group["exactness"],
            occurrences=tuple(group["occurrences"]),
            axes=group["axes"],
        )
        for group in groups.values()
    ]


def _templated(
    found: Reduction, written: set[str], types: Mapping[str, Any]
) -> tuple[Any, tuple[Any, ...], tuple[Any, ...]] | None:
    """A sum's body as a template: binders ``_b*``, the other indices ``_p*``."""
    from loopty.verify.hypotheses import structural_key, substitute

    binders = {iname: Var(f"_b{k}") for k, iname in enumerate(found.inames)}
    parameters: dict[Any, int] = {}
    arguments: list[Any] = []
    axes: list[Any] = []
    failed = False

    def visit(node: Any) -> Any:
        nonlocal failed
        if isinstance(node, SUBSCRIPT_TYPES) and isinstance(
            node.aggregate, VAR_TYPES
        ):
            name = node.aggregate.name
            typ = types.get(name)
            if name in written or not isinstance(typ, ArrType) or typ.domain:
                failed = True
                return node
            index = _index_tuple(node)
            out = []
            for position, item in enumerate(index):
                if _names(item) & set(binders):
                    if _names(item) - set(binders):
                        # T[q + i]: a binder and a name of the loops around
                        # it in one index, which no parameter stands for
                        failed = True
                        return node
                    out.append(substitute(item, binders))
                    continue
                key = structural_key(item)
                if key not in parameters:
                    parameters[key] = len(arguments)
                    arguments.append(item)
                    axes.append(typ.axes[position])
                elif structural_key(axes[parameters[key]]) != structural_key(
                    typ.axes[position]
                ):
                    failed = True
                    return node
                out.append(Var(f"_p{parameters[key]}"))
            return Subscript(node.aggregate, tuple(out) if len(out) > 1 else out[0])
        if isinstance(node, VAR_TYPES):
            failed = True
            return node
        if isinstance(node, EXPR_NODE_TYPES):
            args = init_args(node)
            return type(node)(*(visit(arg) for arg in args))
        if isinstance(node, tuple):
            return tuple(visit(item) for item in node)
        return node

    template = visit(found.body)
    if failed or not arguments:
        return None
    return template, tuple(arguments), tuple(axes)


def _keep_sums(
    rewritten: Rewritten,
    stmt_id: str,
    names: Sequence[str],
    sums: Sequence[_TableSum],
    taken: set[str],
    text: str,
    at: str,
) -> Rewritten:
    """The rewrite with its first sums of tables each computed once, by name."""
    from loopty.ir.flow import domain_set
    from loopty.ir.term import Access, Binder, Callsite
    from loopty.verify.hypotheses import substitute

    term = rewritten.after
    stmt = term.stmt(stmt_id)
    spelled = dict(zip(stmt.inames, stmt.spelled or stmt.inames, strict=False))
    where = at or stmt.where
    new_stmts: list[Stmt] = []
    kept: list[Kept] = []
    binders: list[Any] = []
    callsites: list[Any] = []
    temporaries: list[tuple[str, ArrType]] = []
    expr = stmt.expr
    for depth, (name, found) in enumerate(zip(names, sums, strict=False)):
        occurrence, first = found.occurrences[0]
        # each loop as the source names the index it stands for, at its first
        stems = [
            spelled.get(item.name, item.name)
            if isinstance(item, VAR_TYPES)
            else None
            for item in first
        ]
        used = {*stems, *occurrence.inames}
        spare = (
            stem
            for stem in itertools.chain(
                "pqxyzuvw",
                (f"{letter}{k}" for k in itertools.count(1) for letter in "pqxyzuvw"),
            )
            if stem not in used
        )
        stems = [stem if stem is not None else next(spare) for stem in stems]
        loops = [_fresh_name(stem, taken) for stem in stems]
        sums_spelled = [*occurrence.inames]
        summed = [_fresh_name(stem, taken) for stem in sums_spelled]
        renaming = {f"_p{k}": Var(loop) for k, loop in enumerate(loops)}
        for binder, new in zip(found.binders, summed, strict=True):
            renaming[binder] = Var(new)
        body = substitute(found.template, renaming)
        inames = tuple(loops)
        stmt_new = Stmt(
            id=_fresh_name(f"{stmt.id}_{name}", taken),
            inames=inames,
            domain=domain_set(inames, found.axes, reflections=term.reflections),
            assignee=Access(name, tuple(Var(loop) for loop in loops)),
            expr=0,
            kind="assign",
            guard=None,
            where=where,
            order=(-1 - depth, *([0] * len(inames))),
            text=f"{name}[{', '.join(stems)}] = reduce_sum(...)",
            spelled=tuple(stems),
        )
        domain = _sum_domain(
            stmt_new, (), tuple(zip(summed, found.bounds, strict=True)), term
        )
        new_stmts.append(
            dataclasses.replace(
                stmt_new,
                expr=Reduction("sum", tuple(summed), domain, body, found.exactness),
            )
        )
        temporaries.append(
            (
                name,
                ArrType(
                    axes=tuple(found.axes),
                    dtype=_kept_dtype(new_stmts[-1].expr, term),
                    ragged=(False,) * len(found.axes),
                ),
            )
        )
        kept.append(Kept(name, stmt_new.id, inames, tuple(stems), tuple(found.axes)))
        for loop, stem in zip(loops, stems, strict=True):
            binders.append(Binder(loop, stem, where, scope=(name,)))
        for new, stem in zip(summed, sums_spelled, strict=True):
            binders.append(Binder(new, stem, where, sum=True, scope=(name,)))
        callsites.append(Callsite((name,), name, where))
        for occurrence, arguments in found.occurrences:
            cell = Subscript(
                Var(name), arguments if len(arguments) > 1 else arguments[0]
            )
            expr = _replaced_identity(expr, occurrence, cell)
    ordered: list[Stmt] = []
    for other in term.stmts:
        if other.id == stmt_id:
            ordered.extend(new_stmts)
            ordered.append(dataclasses.replace(stmt, expr=expr))
        else:
            ordered.append(other)
    after = dataclasses.replace(
        term,
        stmts=_renumbered(ordered),
        temporaries=(*term.temporaries, *temporaries),
        binders=(*_binders(term), *binders),
        callsites=(*term.callsites, *callsites),
    )
    return dataclasses.replace(rewritten, after=after, kept=tuple(kept), tables=True)


def _kept_dtype(reduction: Reduction, term: Term) -> Any:
    """Store the whole reduction in the type the lowering computes it in."""
    from lanky.prelude import Complex, Real

    from loopty.ir.contract import compiled_storage
    from loopty.ir.promotion import Promotion

    _native, dtype = Promotion(term).types(reduction)
    if dtype is None:
        raise IllegalRewrite(
            "keep= cannot determine the sum's computed type; leave this sum "
            "in the expression instead of storing it"
        )
    # Keep common source spellings without inheriting a table's refinements
    # or finite-index bounds: the reduction need not satisfy those bounds.
    for typ in term.array_types.values():
        if typ.dtype in (Real, Complex) and compiled_storage(typ.dtype) == dtype:
            return typ.dtype
    return dtype


def _taken(term: Term) -> set[str]:
    """Every name ``term`` uses: arrays, sizes, loops and the binders of its sums."""
    from loopty.ir.trace import reductions_in

    out = {name for name, _ in (*term.params, *term.temporaries, *term.tables)}
    out |= set(term.sizes) | {name for name, _ in term.reflected}
    for stmt in term.stmts:
        out |= set(stmt.inames)
        out.add(stmt.id)
        for reduction in reductions_in(stmt.expr):
            out |= set(reduction.inames)
    for binder in term.binders:
        out.add(binder.name)
    return out


def _binders(term: Term) -> tuple[Any, ...]:
    from loopty.ir.handles import binders_of

    return binders_of(term)


def _replaced_identity(expr: Any, old: Any, new: Any) -> Any:
    """``expr``, a statement's term, with the node ``old`` replaced by ``new``."""
    if expr is old:
        return new
    if isinstance(expr, Reduction):
        body = _replaced_identity(expr.body, old, new)
        return expr if body is expr.body else dataclasses.replace(expr, body=body)
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        items = tuple(_replaced_identity(arg, old, new) for arg in args)
        if all(a is b for a, b in zip(items, args, strict=True)):
            return expr
        return type(expr)(*items)
    if isinstance(expr, tuple):
        items = tuple(_replaced_identity(item, old, new) for item in expr)
        return expr if all(a is b for a, b in zip(items, expr, strict=True)) else items
    return expr


def _renumbered(stmts: Sequence[Stmt]) -> tuple[Stmt, ...]:
    """The statements in sequence at the top of the loop tree, in this order."""
    out: list[Stmt] = []
    block = -1
    previous = None
    for stmt in stmts:
        first = stmt.order[0] if stmt.order else None
        if previous is None or first != previous or first is None:
            block += 1
        previous = first
        order = (block, *stmt.order[1:]) if stmt.order else (block,)
        out.append(dataclasses.replace(stmt, order=order))
    return sequenced(out)


def into_term(rewritten: Rewritten, target: Any, source: Any, text: str) -> Rewritten:
    """The rewrite with a kernel the file has as what the schedule compiles."""
    from loopty.ir.kernel import Kernel

    if not isinstance(target, Kernel):
        raise IllegalRewrite(
            f"{text}: into= names a kernel the file has, which computes what "
            f"the kernel computes, and {target!r} is not one"
        )
    term = target.term
    kernel = rewritten.before
    mine = [(name, _arity_of(typ)) for name, typ in kernel.params]
    theirs = [(name, _arity_of(typ)) for name, typ in term.params]
    if mine != theirs:
        want = ", ".join(name for name, _ in kernel.params)
        got = ", ".join(name for name, _ in term.params)
        raise IllegalRewrite(
            f"{text}: {target.__name__} takes ({got}), and the schedule's program "
            f"takes what {kernel.name} takes, ({want}), each array of as many "
            "axes"
        )
    return dataclasses.replace(rewritten, after=term, into=target)


def _arity_of(typ: Any) -> int | None:
    return typ.ndim if isinstance(typ, ArrType) else None
