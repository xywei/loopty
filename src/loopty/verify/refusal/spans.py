"""Subscript spans, wrapping conditions, access checks, and loop/cell ranges."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.terms import Abs

from loopty.ir.expr import (
    CALL_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    IF_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    QUOTIENT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.term import Access, ArrType, Reduction, Stmt, Term
from loopty.verify.isl_quota import IslQuotaExceeded, isl_quota

from .core import (
    _CONVERTING,
    _CallRefusal,
    _said,
    walk,
)
from .overflow import (
    _integer_span,
    _operands,
    _shown,
    _summed_points,
    _written,
)


def _access_facts(term: Term) -> list[Any]:
    """Include discarded conditions with the writes their index sorts depend on."""
    from dataclasses import replace

    from loopty.verify.typing import in_bounds_facts

    if term.evaluations:
        term = replace(term, stmts=(*term.stmts, *term.evaluations), evaluations=())
    return in_bounds_facts(term, term.name, include_temporaries=True)


def access_check_sizes(term: Term) -> tuple[isl.Set, ...] | None:
    """Project the ledger's possible out-of-bounds accesses onto call parameters."""
    from lanky.ledger import Status

    from loopty.verify.oracle import Empty, Subset

    doubtful = []
    try:
        with isl_quota(label="refusal.access_check_sizes"):
            facts = _access_facts(term)
    except IslQuotaExceeded:
        return None
    for fact in facts:
        if fact.rests_on:
            # A type or layout that the term writes can change during this call.
            return None
        if fact.status is Status.DECIDED:
            continue
        if isinstance(fact.term, Subset):
            objs: tuple[Any, ...] = (fact.term.small, fact.term.large)
            ctx = fact.term.small.get_ctx()
        elif isinstance(fact.term, Empty):
            objs = (fact.term.obj,)
            ctx = fact.term.obj.get_ctx()
        else:
            return None
        try:
            with isl_quota(ctx, label="refusal.access_check_sizes", objects=objs):
                outside = (
                    fact.term.small.subtract(fact.term.large)
                    if isinstance(fact.term, Subset)
                    else fact.term.obj
                )
                if not outside.is_empty():
                    doubtful.append(outside.params())
        except IslQuotaExceeded:
            return None
    return tuple(doubtful)


def _check_access_values(term: Term, sizes: Mapping[str, int]) -> bool:
    """Whether a call at ``sizes`` checks its accesses on the argument values."""
    possible = term.access_check_sizes
    if possible is None:
        return True
    if wrapping_spans(term, sizes, first=True):
        return True
    for outside in possible:
        try:
            with isl_quota(
                outside.get_ctx(),
                label="refusal.check_access_values",
                objects=(outside,),
            ):
                for position, name in enumerate(
                    outside.get_var_names(isl.dim_type.param)
                ):
                    if name in sizes:
                        value = isl.Val.read_from_str(
                            outside.get_ctx(), str(sizes[name])
                        )
                        outside = outside.fix_val(isl.dim_type.param, position, value)
                if not outside.is_empty():
                    return True
        except IslQuotaExceeded:
            return True
    return False


def undecided_accesses(term: Term, sizes: Mapping[str, int]) -> list[str]:
    """The accesses a call at ``sizes`` checks on its values, as the ledger says them.
    """
    from lanky.ledger import Status

    from loopty.verify.oracle import Empty, Subset

    found: list[str] = []
    try:
        with isl_quota(label="refusal.undecided_accesses"):
            facts = _access_facts(term)
    except IslQuotaExceeded:
        return found
    for fact in facts:
        if fact.rests_on or fact.status is Status.DECIDED:
            continue
        if isinstance(fact.term, Subset):
            objs: tuple[Any, ...] = (fact.term.small, fact.term.large)
            ctx = fact.term.small.get_ctx()
        elif isinstance(fact.term, Empty):
            objs = (fact.term.obj,)
            ctx = fact.term.obj.get_ctx()
        else:
            found.append(fact.statement)
            continue
        try:
            with isl_quota(ctx, label="refusal.undecided_accesses", objects=objs):
                outside = (
                    fact.term.small.subtract(fact.term.large).params()
                    if isinstance(fact.term, Subset)
                    else fact.term.obj.params()
                )
                for position, name in enumerate(
                    outside.get_var_names(isl.dim_type.param)
                ):
                    if name in sizes:
                        value = isl.Val.read_from_str(
                            outside.get_ctx(), str(sizes[name])
                        )
                        outside = outside.fix_val(isl.dim_type.param, position, value)
                if not outside.is_empty():
                    found.append(fact.statement)
        except IslQuotaExceeded:
            found.append(fact.statement)
    return found


def resting_accesses(term: Term) -> tuple[list[str], list[str]]:
    """The accesses whose in-bounds fact rests on what ``term`` writes, said in words.
    """
    from lanky.ledger import fact_id

    from loopty.ir.term import ArrType
    from loopty.verify.typing import _element_sort_ids, _rewritten_layouts

    owner = term.name
    meaning: dict[str, tuple[str, tuple[str, ...]]] = {}
    sorts = _element_sort_ids(term, owner, module=None, line=None, naturals=True)
    for array, identifiers in sorts.items():
        for identifier in identifiers:
            meaning[identifier] = (
                f"the element sort of {array}, which {owner} writes",
                (array,),
            )
    for counts, family in _rewritten_layouts(term).items():
        identifier = fact_id("layout", owner, module=None, line=None, detail=counts)
        written = tuple(family["written"])
        meaning[identifier] = (
            f"the layout of the rows counted by {counts}, which {owner} rewrites "
            f"by writing {_listed(written)}",
            written,
        )
    for name, typ in (*term.params, *term.temporaries):
        if isinstance(typ, ArrType) and typ.layout is not None:
            for fact in typ.layout.facts():
                meaning.setdefault(fact.id, (f"the declared layout of {name}", ()))
    found: list[str] = []
    names: list[str] = []
    for fact in _access_facts(term):
        if not fact.rests_on:
            continue
        subject, cut, _rest = fact.statement.partition(" is in bounds")
        if not cut:
            subject = fact.statement
        reasons: list[str] = []
        for identifier in fact.rests_on:
            reason, written = meaning.get(identifier, (f"the fact {identifier}", ()))
            if reason not in reasons:
                reasons.append(reason)
            names.extend(name for name in written if name not in names)
        said = f"{subject} rests on {' and on '.join(reasons)}"
        if said not in found:
            found.append(said)
    return found, names


def _listed(names: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    if len(names) < 2:
        return "".join(names)
    return f"{', '.join(names[:-1])} and {names[-1]}"


# {{{ index arithmetic in a numpy integer, bounded at the sizes


class Span(NamedTuple):
    """Index arithmetic computed natively in a numpy integer, to bound at each size."""

    expr: Any
    dtypes: tuple[np.dtype, ...]
    points: isl.Set | None
    stmt: Stmt
    why: str | None = None
    #: Whether the arithmetic is a sum's ``if`` clause's, for
    #: :func:`condition_spans`.
    of_sum: bool = False


def subscript_spans(term: Term) -> tuple[Span, ...]:
    """The index arithmetic of ``term`` whose wrap-around isl's facts do not see."""
    from lanky.terms import init_args

    from loopty.ir.flow import statement_accesses
    from loopty.ir.promotion import Promotion

    promotion = Promotion(term)
    numpy_scalars = {
        name
        for name in promotion.scalars
        if any(
            isinstance(sample, np.integer)
            for sample in promotion.types(prim.Variable(name))[0] or ()
        )
    }
    in_subscripts: list[Span] = []
    in_conditions: list[Span] = []

    def add(node: Any, points: isl.Set, stmt: Stmt, into: list[Span]) -> None:
        _add_spans(promotion, node, points, stmt, into)

    def visit(
        expr: Any, points: isl.Set, stmt: Stmt, into: list[Span] | None
    ) -> None:
        # ``into`` is where an operation here goes: the subscripts' list,
        # the conditions', or nowhere for a value the access does not read.
        if expr is None:
            return
        if isinstance(expr, Reduction):
            if expr.clause is not None:
                # The clause is asked over the sum's points before it.
                summed = (
                    expr.loop_domain if expr.loop_domain is not None
                    else expr.domain
                )
                visit(expr.clause, summed, stmt, in_conditions)
            elif (
                expr.loop_domain is not None
                and _clause_possible(expr, stmt)
                and numpy_scalars.intersection(
                    expr.domain.get_var_names(isl.dim_type.param)
                )
                and not _traced(term)
            ):
                in_conditions.append(Span(
                    None, (), None, stmt,
                    why="the if clause of a sum in it reads an integer scalar, "
                    "and the term does not keep the clause's arithmetic to "
                    "bound it, so the call checks it on its values at every "
                    "size",
                ))
            visit(expr.body, expr.domain, stmt, into)
            return
        if isinstance(expr, Access | SUBSCRIPT_TYPES):
            # Each nested access has its own entry in statement_accesses.
            return
        if isinstance(expr, IF_TYPES):
            visit(
                expr.condition, points, stmt,
                in_conditions if into is None else into,
            )
            visit(expr.then, points, stmt, into)
            visit(expr.else_, points, stmt, into)
            return
        if isinstance(expr, tuple | list):
            for item in expr:
                visit(item, points, stmt, into)
            return
        if not isinstance(expr, EXPR_NODE_TYPES):
            return
        if into is not None and (
            isinstance(expr, (*_CONVERTING, Abs)) or _abs_call(expr)
        ):
            add(expr, points, stmt, into)
        for arg in init_args(expr):
            visit(arg, points, stmt, into)

    # Discarded conditions are evaluated by Python even when lowering omits
    # them. Their in-bounds facts also count in mathematical integers.
    try:
        with isl_quota(label="refusal.subscript_spans"):
            for stmt in (*term.stmts, *term.evaluations):
                loops = (
                    stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
                )
                # Use the same access domains as the in-bounds facts. In particular,
                # Fin[cnt[s + 1]] and val.dom[s + 1] read cnt before entering the
                # loop, even when its body has no points and never mentions cnt.
                for _array, indices, _kind, _inames, points in statement_accesses(
                    stmt, term
                ):
                    visit(indices, points, stmt, in_subscripts)
                visit(stmt.expr, stmt.domain, stmt, None)
                if stmt.path:
                    for condition, points in stmt.path:
                        visit(condition, points, stmt, in_conditions)
                else:
                    visit(stmt.guard, loops, stmt, in_conditions)
    except IslQuotaExceeded:
        if term.stmts:
            return (
                Span(
                    None,
                    (),
                    None,
                    term.stmts[0],
                    why="ISL operation quota exceeded while collecting subscript spans",
                ),
            )
        return ()
    if not in_subscripts:
        # No index arithmetic is computed in a numpy integer: the term's
        # conditions are asked as before this check existed.
        return ()
    return (*in_subscripts, *in_conditions)


def _add_spans(
    promotion: Any, node: Any, points: isl.Set | None, stmt: Stmt, into: list[Span]
) -> None:
    """Add a :class:`Span` for ``node``, and for each prefix numpy computes first."""
    if isinstance(node, _CONVERTING):
        operands = _operands(node)
        steps = promotion.steps(node)
        prefixes = []
        for position in range(1, len(operands)):
            prefix = node
            if position < len(operands) - 1:
                prefix = type(node)(operands[: position + 1])
            native = (
                steps[position - 1].native
                if position - 1 < len(steps)
                else promotion.types(node)[0]
            )
            prefixes.append((prefix, native))
    else:
        prefixes = [(node, promotion.types(node)[0])]
    for prefix, native in prefixes:
        dtypes = tuple(
            dict.fromkeys(
                sample.dtype
                for sample in native or ()
                if isinstance(sample, np.integer)
            )
        )
        if dtypes:
            into.append(Span(prefix, dtypes, points, stmt))


def _traced(term: Term) -> bool:
    """Whether ``term`` came of a trace, which keeps every sum's ``if`` clause."""
    return all(stmt.text for stmt in term.stmts)


def _abs_call(expr: Any) -> bool:
    """Whether ``expr`` is Python's ``abs`` of one value, as the trace keeps it."""
    return (
        isinstance(expr, CALL_TYPES)
        and isinstance(expr.function, VAR_TYPES)
        and expr.function.name == "abs"
        and len(expr.parameters) == 1
    )


def _clause_possible(reduction: Reduction, stmt: Stmt) -> bool:
    """Whether a sum's own ``if`` clause may have narrowed its points."""
    if stmt.guard is None or stmt.path:
        return True
    return _summed_points(reduction, stmt) is not reduction.loop_domain


def wrapping_spans(
    term: Term, sizes: Mapping[str, int], *, first: bool = False
) -> list[str]:
    """Why each span of ``term`` may wrap at ``sizes``; empty where none can."""
    found: list[str] = []
    for span in term.subscript_spans:
        why = _span_fault(term, span, sizes)
        if why is not None and why not in found:
            # A guard and the subscript it protects often spell one sum.
            found.append(why)
            if first:
                break
    return found


def _span_fault(
    term: Term,
    span: Span,
    sizes: Mapping[str, int],
    *,
    consequence: str = "the facts would not hold",
) -> str | None:
    """Why ``span`` may leave a dtype it is computed in at ``sizes``, or ``None``."""
    stmt = span.stmt
    if span.why is not None:
        return f"{_said(term, stmt.id)}: {span.why}"
    expr = span.expr
    leaves: dict[int, tuple[int, int]] = {}
    variables: set[str] = set()
    cells: list[tuple[Any, str]] = []

    def collect(node: Any) -> None:
        if isinstance(node, np.integer | bool) or type(node) is int:
            if not isinstance(node, int):
                leaves[id(node)] = int(node), int(node)
            return
        if isinstance(node, VAR_TYPES):
            variables.add(node.name)
            return
        if isinstance(node, CALL_TYPES):
            # A call's function, ``abs``, is not a value it reads.
            collect(node.parameters)
            return
        if isinstance(node, Access):
            cells.append((node, node.array))
            return
        if isinstance(node, SUBSCRIPT_TYPES):
            name = (
                node.aggregate.name
                if isinstance(node.aggregate, VAR_TYPES)
                else None
            )
            cells.append((node, name))
            return
        if isinstance(node, tuple | list):
            for item in node:
                collect(item)
            return
        if isinstance(node, EXPR_NODE_TYPES):
            from lanky.terms import init_args

            for arg in init_args(node):
                collect(arg)

    collect(expr)
    written = f"{_written(expr)} at {stmt.where}"
    ranges: dict[str, tuple[int, int]] = {}
    loops = _loop_ranges(span.points, sizes, variables)
    if loops is None:
        return None  # the arithmetic is computed at no point at these sizes
    for name in sorted(variables):
        if name in loops:
            ranges[name] = loops[name]
        elif name in sizes:
            ranges[name] = int(sizes[name]), int(sizes[name])
        else:
            return (
                f"{written} is computed in {_dtypes(span.dtypes)}, and nothing "
                f"bounds {name} at these sizes"
            )
    blame: list[tuple[str, str]] = []
    for node, name in cells:
        found = _cell_range(term, name, sizes)
        if found is None:
            return (
                f"{written} is computed in {_dtypes(span.dtypes)}, and nothing "
                f"bounds {_shown(node)}"
            )
        (low, high), described, fix = found
        leaves[id(node)] = low, high
        blame.append((f"{_shown(node)} ranges over {described}", fix))
    value = _integer_span(expr, ranges, leaves=leaves)
    if value is None:
        return (
            f"{written} is computed in {_dtypes(span.dtypes)}, and loopty "
            "cannot bound its value"
        )
    for dtype in span.dtypes:
        info = np.iinfo(dtype)
        if int(info.min) <= value[0] and value[1] <= int(info.max):
            continue
        reasons = [said for said, _fix in blame]
        fixes = [fix for _said_, fix in blame if fix]
        for name in sorted(variables):
            if name in sizes and name not in loops and name in _numpy_scalars(term):
                reasons.append(f"{name} is {sizes[name]}")
                sort = dict(term.params).get(name)
                if _narrow(sort):
                    fixes.append(
                        f"declare {name} as Int, which a call passes as an int64"
                    )
        because = f" ({'; '.join(reasons)})" if reasons else ""
        fix = (
            ". " + _capital("; or ".join(dict.fromkeys(fixes)))
            if fixes
            else ""
        )
        return (
            f"{written} is computed in {dtype} and may reach {value[0]} to "
            f"{value[1]} at these sizes{because}, past what {dtype} holds: "
            f"numpy would wrap it there, and {consequence}{fix}"
        )
    return None


class WrappedCondition(_CallRefusal):
    """A condition isl states exactly wraps natively, and the runs would differ."""


def condition_spans(term: Term) -> tuple[Span, ...]:
    """The arithmetic of the conditions isl states, computed in a numpy integer."""
    from loopty.ir.promotion import Promotion

    promotion = Promotion(term)
    found: list[Span] = []

    def operations(expr: Any, points: isl.Set | None, stmt: Stmt) -> None:
        from lanky.terms import init_args

        if isinstance(expr, Access | SUBSCRIPT_TYPES | Reduction):
            return
        if isinstance(expr, tuple | list):
            for item in expr:
                operations(item, points, stmt)
            return
        if not isinstance(expr, EXPR_NODE_TYPES):
            return
        if isinstance(expr, (*_CONVERTING, Abs)) or _abs_call(expr):
            _add_spans(promotion, expr, points, stmt, found)
        for arg in init_args(expr):
            operations(arg, points, stmt)

    def condition(expr: Any, points: isl.Set | None, stmt: Stmt) -> None:
        if isinstance(expr, COMPARISON_TYPES):
            if expr.operator != "!=" and not _reads_an_array(expr):
                operations((expr.left, expr.right), points, stmt)
            return
        if isinstance(expr, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
            for child in expr.children:
                condition(child, points, stmt)
            return
        if isinstance(expr, LOGICAL_NOT_TYPES):
            condition(expr.child, points, stmt)

    try:
        with isl_quota(label="refusal.condition_spans"):
            for stmt in (*term.stmts, *term.evaluations):
                loops = (
                    stmt.loop_domain if stmt.loop_domain is not None else stmt.domain
                )
                if stmt.path:
                    for asked, points in stmt.path:
                        condition(asked, points, stmt)
                else:
                    condition(stmt.guard, loops, stmt)
            guards = len(found)
            for stmt in (*term.stmts, *term.evaluations):
                for node in walk(stmt.expr):
                    if isinstance(node, Reduction) and node.clause is not None:
                        summed = (
                            node.loop_domain
                            if node.loop_domain is not None
                            else node.domain
                        )
                        condition(node.clause, summed, stmt)
    except IslQuotaExceeded:
        return ()
    return (
        *found[:guards],
        *(span._replace(of_sum=True) for span in found[guards:]),
    )


def _reads_an_array(expr: Any) -> bool:
    """Whether ``expr`` reads a cell of an array, which isl does not state."""
    return any(isinstance(node, Access | SUBSCRIPT_TYPES) for node in walk(expr))


def wrapping_conditions(
    term: Term,
    sizes: Mapping[str, int],
    stmt: Stmt | None = None,
    *,
    of_sum: bool | None = None,
) -> list[tuple[str, str]]:
    """Each condition of ``term`` that may wrap at ``sizes``: its statement and why."""
    found: list[tuple[str, str]] = []
    for span in term.condition_spans:
        if stmt is not None and span.stmt.id != stmt.id:
            continue
        if of_sum is not None and span.of_sum is not of_sum:
            continue
        why = _span_fault(
            term, span, sizes,
            consequence=(
                "the native run would take the branch the wrapped value "
                "chooses, which the compiled kernel, deciding the condition "
                "by isl's exact count, does not"
            ),
        )
        if why is not None and (span.stmt.id, why) not in found:
            found.append((span.stmt.id, why))
    return found


def _refuse_wrapping_clauses(
    term: Term, stmt: Stmt, sizes: Mapping[str, int]
) -> None:
    """Raise :class:`WrappedCondition` where a sum's clause in ``stmt`` may wrap."""
    if not term.condition_spans:
        return
    found = wrapping_conditions(term, sizes, stmt, of_sum=True)
    if not found:
        return
    refusal = WrappedCondition(
        f"the compiled run of {term.name} refuses these sizes and scalars: "
        f"{found[0][1]}. The if clause of a sum is decided by isl over the "
        "points it sums, and a run that computed it natively would take "
        "other points. Values whose arithmetic stays in its dtype are run"
    )
    refusal.statement = stmt.id
    raise refusal


def _wrapped_guards(term: Term, sizes: Mapping[str, int]) -> dict[str, str]:
    """The statements whose guard may wrap at ``sizes``, each with why."""
    if not term.condition_spans:
        return {}
    found: dict[str, str] = {}
    for stmt_id, why in wrapping_conditions(term, sizes, of_sum=False):
        found.setdefault(stmt_id, why)
    return found


def _capital(text: str) -> str:
    return text[:1].upper() + text[1:]


def _dtypes(dtypes: Sequence[np.dtype]) -> str:
    return " or ".join(str(dtype) for dtype in dtypes)


def _narrow(sort: Any) -> bool:
    """Whether ``sort`` is a numpy integer narrower than 64 bits, or unsigned."""
    from loopty.ir.contract import native_storage

    try:
        stored = native_storage(sort)
    except Exception:  # noqa: BLE001 - not a sort this check knows
        return False
    return stored is not None and stored.kind in "iu" and (
        stored.itemsize < 8 or stored.kind == "u"
    )


def _numpy_scalars(term: Term) -> set[str]:
    """The integer scalars a call passes natively as numpy integers."""
    from loopty.ir.contract import native_storage

    out = set()
    for name, sort in term.params:
        if isinstance(sort, ArrType):
            continue
        try:
            stored = native_storage(sort)
        except Exception:  # noqa: BLE001 - not a sort this check knows
            continue
        if stored is not None and stored.kind in "iu":
            out.add(name)
    return out


def _loop_ranges(
    points: isl.Set | None, sizes: Mapping[str, int], names: Collection[str]
) -> dict[str, tuple[int, int]] | None:
    """The range of each loop variable of ``points`` named in ``names``, at ``sizes``.
    """
    if points is None:
        return {}
    index_limits = -(2**31), 2**31 - 1
    try:
        with isl_quota(
            points.get_ctx(), label="refusal.loop_ranges", objects=(points,)
        ):
            for k, name in reversed(
                list(enumerate(points.get_var_names(isl.dim_type.param)))
            ):
                if name in sizes:
                    value = isl.Val.read_from_str(
                        points.get_ctx(), str(int(sizes[name]))
                    )
                    points = points.fix_val(isl.dim_type.param, k, value)
                    continue
                points = points.lower_bound_val(isl.dim_type.param, k, index_limits[0])
                points = points.upper_bound_val(isl.dim_type.param, k, index_limits[1])
                last = points.dim(isl.dim_type.set)
                points = points.move_dims(
                    isl.dim_type.set, last, isl.dim_type.param, k, 1
                )
                points = points.set_dim_name(isl.dim_type.set, last, name)
            if points.is_empty():
                return None
            out: dict[str, tuple[int, int]] = {}
            for k, name in enumerate(points.get_var_names(isl.dim_type.set)):
                if name not in names:
                    continue
                low, high = points.dim_min_val(k), points.dim_max_val(k)
                if not (low.is_int() and high.is_int()):
                    continue
                out[name] = low.to_python(), high.to_python()
    except IslQuotaExceeded:
        return {}
    return out


def _cell_range(
    term: Term, name: str | None, sizes: Mapping[str, int]
) -> tuple[tuple[int, int], str, str] | None:
    """What a call knows bounds a cell of array ``name``: the range, said, and a fix."""
    from lanky.prelude import FinType
    from lanky.terms import evaluate

    from loopty.ir.contract import _base_sort, native_storage

    if name is None:
        return None
    typ = term.array_types.get(name)
    if typ is None:
        return None
    sort = typ.dtype
    try:
        stored = native_storage(sort)
    except Exception:  # noqa: BLE001 - not a sort this check knows
        stored = None
    if stored is not None and stored.kind == "b":
        return (0, 1), "a truth value", ""
    whole = None
    if stored is not None and stored.kind in "iu":
        info = np.iinfo(stored)
        whole = int(info.min), int(info.max)
    if name in {stmt.assignee.array for stmt in term.stmts}:
        if whole is None:
            return None
        return (
            whole,
            f"{stored}, since this kernel writes {name} and so its declared sort "
            "is not used",
            f"do not write {name} in this kernel, so that its declared sort "
            "bounds it",
        )
    base = _base_sort(sort)
    if isinstance(base, FinType):
        try:
            bound = int(evaluate(base.bound, dict(sizes)))
        except Exception:  # noqa: BLE001 - a bound the sizes do not fix
            bound = None
        if bound is not None:
            return (0, bound - 1), f"its element sort, 0 to {bound - 1}", ""
    if getattr(base, "name", None) == "Nat" and whole is not None:
        return (0, whole[1]), "Nat, in int64", ""
    if whole is None:
        return None
    if _narrow(sort):
        return (
            whole,
            f"{stored}, {name}'s element sort",
            f"declare {name}'s elements Fin[m] or Int, which a call reads in int64",
        )
    return whole, f"{stored}", ""


# }}}


def _rounded_address(term: Term, promotion: Any) -> bool:
    """Whether target-dependent rounding can select a different access at execution."""
    from loopty.ir.flow import statement_accesses

    writes: dict[str, list[Stmt]] = {}
    pending = [expression for _name, expression in term.reflected]
    for stmt in term.stmts:
        writes.setdefault(stmt.assignee.array, []).append(stmt)
        pending.append(stmt.guard)
        for _array, indices, _kind, _inames, _domain in statement_accesses(stmt, term):
            pending.append(indices)
    followed = set()
    while pending:
        for node in walk(pending.pop()):
            if isinstance(node, Access):
                name = node.array
            elif isinstance(node, SUBSCRIPT_TYPES) and isinstance(
                node.aggregate, VAR_TYPES
            ):
                name = node.aggregate.name
            else:
                name = None
            if name in writes and name not in followed:
                followed.add(name)
                pending.extend(stmt.expr for stmt in writes[name])
            if isinstance(node, (*_CONVERTING, QUOTIENT_TYPES, CALL_TYPES, Reduction)):
                dtype = promotion.types(node)[1]
                if dtype is None or dtype.kind in "fc":
                    return True
    return False
