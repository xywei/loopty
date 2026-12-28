"""Reduction lowering, exactness classes, and expression walkers."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from loopty.ir.trace import Tracer

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.prelude import FinType
from lanky.terms import (
    Sum,
    structurally_equal,
)

from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_AND_TYPES,
    BITWISE_NOT_TYPES,
    BITWISE_OR_TYPES,
    BITWISE_XOR_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
    IF_TYPES,
    LEFT_SHIFT_TYPES,
    LOGICAL_AND_TYPES,
    LOGICAL_NOT_TYPES,
    LOGICAL_OR_TYPES,
    POWER_TYPES,
    PRODUCT_TYPES,
    QUOTIENT_TYPES,
    REMAINDER_TYPES,
    RIGHT_SHIFT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)

try:
    from lanky.terms import Dim as _DIM_TYPE
except ImportError:  # lanky < 0.8.0
    _DIM_TYPE = None  # type: ignore[assignment,misc]

from loopty.ir.description import fast_init_args as init_args
from loopty.ir.description import variables_in
from loopty.ir.flow import (
    ISL_KEYWORDS,
    domain_set,
    expr_text,
    is_isl_keyword,
)
from loopty.ir.term import (
    Access,
    Reduction,
    subtracted,
)
from loopty.ir.trace.guards import _domain_texts, _unstated, constraints_of
from loopty.ir.trace.messages import TraceError, _domain_text, _shown


def _index_tuple(key: Any) -> tuple[Any, ...]:
    """Normalize a subscript key to a tuple of index expressions."""
    return tuple(key) if isinstance(key, tuple) else (key,)



def _nodes(expr: Any) -> Iterator[Any]:
    """Every node of an expression, outermost first, into sums and subscripts."""
    if isinstance(expr, EXPR_NODE_TYPES | Reduction | Access):
        yield expr
    if isinstance(expr, Reduction):
        yield from _nodes(expr.body)
    elif isinstance(expr, Access):
        yield from _nodes(expr.indices)
    elif isinstance(expr, EXPR_NODE_TYPES):
        for arg in init_args(expr):
            yield from _nodes(arg)
    elif isinstance(expr, tuple | list):
        for item in expr:
            yield from _nodes(item)



# {{{ reductions


def _binder_bound(domain: Any) -> Any:
    """The exclusive bound of one reduction binder's domain."""
    from loopty.ir.trace.proxies import SymDom

    if isinstance(domain, SymDom):
        return domain.bound
    if isinstance(domain, FinType):
        return domain.bound
    raise TraceError(
        f"cannot reduce over {domain!r}: iterate an array's .dom, or Fin[n]"
    )


#: The exactness classes, weakest last. Joining two classes keeps the weaker
#: one, which is what an accumulation of mixed operands is entitled to.
EXACTNESS_ORDER = ("exact", "reassoc", "approx")


def join_exactness(*classes: str) -> str:
    """The weakest of the exactness classes given; ``exact`` if there are none."""
    return max(
        (c for c in classes if c in EXACTNESS_ORDER),
        key=EXACTNESS_ORDER.index,
        default="exact",
    )


def update_operands(expr: Any, assignee: Access, guard: Any) -> tuple[Any, ...] | None:
    """What an update (``+=``, ``-=``, ``|=``, ``atomic_min``/``max``) combines."""
    from lanky.terms import Extremum

    if isinstance(expr, ADD_TYPES):
        operands = expr.children
        check_subtracted = True
    elif isinstance(expr, BITWISE_OR_TYPES):
        operands = expr.children
        check_subtracted = False
    elif isinstance(expr, Extremum) and expr.function in ("min", "max"):
        operands = expr.arguments
        check_subtracted = False
    else:
        return None
    array = assignee.array

    def is_cell(node: Any) -> bool:
        if not isinstance(node, SUBSCRIPT_TYPES | Access):
            return False
        found = accesses_in(node)
        return bool(found) and (
            found[0].array == array
            and structurally_equal(found[0].indices, assignee.indices)
        )

    def reads_array(node: Any) -> bool:
        return any(access.array == array for access in accesses_in(node))

    own = [k for k, operand in enumerate(operands) if is_cell(operand)]
    if len(own) != 1 or (check_subtracted and subtracted(expr, own[0])):
        return None
    added = tuple(operand for k, operand in enumerate(operands) if k != own[0])
    cell = operands[own[0]]
    inside = cell.indices if isinstance(cell, Access) else cell.index
    if (
        any(reads_array(operand) for operand in added)
        or reads_array(inside)
        or (guard is not None and reads_array(guard))
    ):
        return None
    return added


def update_exactness(
    expr: Any, assignee: Access, guard: Any, tracer: Tracer
) -> str | None:
    """The exactness class of an update, ``y[cell[c, j]] += v``, or ``None``."""
    added = update_operands(expr, assignee, guard)
    if added is None:
        return None
    arrtype = tracer.array_types.get(assignee.array)
    stored = "approx" if arrtype is None else _sort_exactness(arrtype.dtype)
    value = join_exactness(*(_value_exactness(operand, tracer) for operand in added))
    if stored == "exact" and value != "exact":
        return None
    return join_exactness(stored, value)


def reduction_exactness(body: Any, tracer: Tracer) -> str:
    """The exactness class of a reduction, read off what it sums."""
    return _value_exactness(body, tracer)


def _value_exactness(node: Any, tracer: Tracer) -> str:
    """The exactness class of the value of one expression."""
    if isinstance(node, bool | np.bool_ | int | np.integer):
        return "exact"
    if isinstance(node, float | complex | np.floating | np.complexfloating):
        return "approx"
    if isinstance(node, Reduction):
        return node.exactness
    if isinstance(node, Access):
        arrtype = tracer.array_types.get(node.array)
        return "approx" if arrtype is None else _sort_exactness(arrtype.dtype)
    if isinstance(node, SUBSCRIPT_TYPES):
        name = getattr(node.aggregate, "name", None)
        arrtype = tracer.array_types.get(name) if name is not None else None
        return "approx" if arrtype is None else _sort_exactness(arrtype.dtype)
    if isinstance(node, VAR_TYPES):
        if node.name in tracer.array_types:
            return _sort_exactness(tracer.array_types[node.name].dtype)
        if node.name in tracer.params:
            return _sort_exactness(tracer.params[node.name])
        return "exact"
    conversion = _conversion_dtype(node)
    if conversion is not None:
        # A scalar a called kernel is given, converted into its sort's
        # storage, np.int64(c) (loopty.ir.calls): a value of that type.
        return _sort_exactness(conversion)
    if isinstance(node, QUOTIENT_TYPES | CALL_TYPES):
        return "approx"
    if isinstance(node, POWER_TYPES):
        exponent = node.exponent
        if not (isinstance(exponent, int | np.integer) and exponent >= 0):
            return "approx"
        return _value_exactness(node.base, tracer)
    if isinstance(
        node,
        COMPARISON_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES | LOGICAL_NOT_TYPES,
    ):
        return "exact"
    from loopty.ir.trace import Masked

    if isinstance(node, Masked):
        # The zero of a masked term adds nothing, exactly, in every type.
        return _value_exactness(node.then, tracer)
    if isinstance(node, IF_TYPES):
        return join_exactness(
            _value_exactness(node.then, tracer), _value_exactness(node.else_, tracer)
        )
    if isinstance(
        node,
        ADD_TYPES
        | PRODUCT_TYPES
        | prim.Min
        | prim.Max
        | BITWISE_OR_TYPES
        | BITWISE_AND_TYPES
        | BITWISE_XOR_TYPES,
    ):
        return join_exactness(
            *(_value_exactness(child, tracer) for child in node.children)
        )
    if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
        return join_exactness(
            _value_exactness(node.shiftee, tracer),
            _value_exactness(node.shift, tracer),
        )
    if isinstance(node, BITWISE_NOT_TYPES):
        return _value_exactness(node.child, tracer)
    if isinstance(node, FLOORDIV_TYPES | REMAINDER_TYPES):
        return join_exactness(
            _value_exactness(node.numerator, tracer),
            _value_exactness(node.denominator, tracer),
        )
    return "approx"


def _conversion_dtype(node: Any) -> np.dtype | None:
    """The dtype ``node`` converts its one operand into, ``np.int64(c)``, or ``None``.
    """
    from loopty.ir.contract import CONVERSIONS

    function = getattr(node, "function", None)
    if isinstance(node, CALL_TYPES) and isinstance(function, VAR_TYPES):
        if function.name in CONVERSIONS and len(node.parameters) == 1:
            return CONVERSIONS[function.name]
        if (
            function.name == "cast"
            and len(node.parameters) == 2
            and isinstance(node.parameters[1], np.generic)
        ):
            return node.parameters[1].dtype
    return None


def _sort_exactness(dtype: Any) -> str:
    """The exactness class of one element sort, defaulting to ``approx``."""
    from lanky.prelude import exactness_of

    if isinstance(dtype, np.dtype):
        return "exact" if dtype.kind in "biu" else "approx"
    # By identity: a lanky sort may answer ``==`` with a proposition.
    if dtype is bool or dtype is int:
        return "exact"
    if dtype is float or dtype is complex:
        return "approx"
    if isinstance(dtype, type) and issubclass(dtype, np.generic):
        return "exact" if np.dtype(dtype).kind in "biu" else "approx"
    try:
        return exactness_of(dtype)
    except Exception:  # pragma: no cover - an exotic element type
        return "approx"


def lower_reductions(
    expr: Any,
    tracer: Tracer,
    enclosing: Sequence[tuple[str, Any]] = (),
    outer_guards: Sequence[Any] = (),
    where: str = "",
    captured_lets: list[Any] | None = None,
    seen_lets: set[int] | None = None,
) -> Any:
    """Replace every lanky ``Sum`` in ``expr`` by a :class:`~loopty.ir.term.Reduction`.
    """
    if isinstance(expr, Sum):
        binders = [var.name for var, _domain in expr.binders]
        bound = {*(name for name, _bound in enclosing), *binders}
        unstated = _unstated(expr.guard, tracer, bound)
        inames: list[str] = []
        bounds: list[Any] = []
        # A binder over the fiber of a polyhedral domain is bounded by the
        # domain's constraints at the fiber's prefix, as a loop over it is.
        fibers: list[Any] = []
        from loopty.ir.trace.proxies import SymDom

        for var, domain in expr.binders:
            if isinstance(domain, SymDom):
                fibers.extend(domain.constraints_for(var))
            if is_isl_keyword(var.name):
                at = f" at {where}" if where else ""
                raise TraceError(
                    f"the reduction binder {var.name!r}{at} is named like one of "
                    "isl's keywords, which its reader takes as its own whatever "
                    f"their case ({', '.join(sorted(ISL_KEYWORDS))}): the "
                    "reduction's domain is stated to isl as text, and failed "
                    "with a syntax error. Rename the binder"
                )
            if not var.name.isascii():
                at = f" at {where}" if where else ""
                raise TraceError(
                    f"the reduction binder {var.name!r}{at} is outside ASCII, and "
                    "isl, which reads the reduction's domain as text, takes ASCII "
                    "letters, digits and underscores in a name. Rename the binder"
                )
            if var.name in tracer.inames:
                raise TraceError(
                    f"the reduction binder {var.name!r} shadows the enclosing "
                    f"loop variable {var.name!r}; rename one of them"
                )
            if any(var.name == name for name, _bound in enclosing):
                raise TraceError(
                    f"the reduction binder {var.name!r} shadows the binder of "
                    "the reduction it is nested in; rename one of them"
                )
            # tracer.integers holds every loop variable so far too, and a
            # binder may reuse the name of a loop that has ended.
            sized = tracer.integers - tracer._inames
            if var.name in sized or var.name in tracer.reflections:
                at = f" at {where}" if where else ""
                raise TraceError(
                    f"the reduction binder {var.name!r}{at} is named like a size "
                    f"or an integer parameter of {tracer.name}, which the "
                    "reduction's domain is stated to isl with as well, and isl "
                    "takes the two for one dimension: a sum by j over Fin[j] "
                    "ranged over 0 <= j < j, no points, and an in-bounds fact "
                    "about it was decided over that empty domain "
                    "(loopty.ir.names). Rename the binder"
                )
            inames.append(var.name)
            bounds.append(_binder_bound(domain))
        inner = (*enclosing, *zip(inames, bounds, strict=True))
        spelled = f"the domain of the reduction over {', '.join(binders)}"
        texts = _domain_texts(fibers, tracer, bound, spelled)
        guards = (*outer_guards, expr.guard, *fibers)
        body = lower_reductions(
            expr.body,
            tracer,
            inner,
            guards,
            where,
            captured_lets=captured_lets,
            seen_lets=seen_lets,
        )
        if unstated:
            body = _masked(body, [part for part, _why in unstated], tracer)
        domain = domain_set(
            (*tracer.inames, *inames),
            (*tracer.bounds, *bounds),
            constraints=(
                *tracer.loop_constraints(),
                *texts,
                *constraints_of(tracer.guard(), tracer),
                *_binder_constraints(enclosing, tracer),
                *(
                    piece
                    for guard in outer_guards
                    for piece in constraints_of(guard, tracer, bound)
                ),
                *constraints_of(expr.guard, tracer, bound),
            ),
            reflections=tracer.reflections,
        )
        loop_domain = None
        if tracer.guard() is not None or expr.guard is not None:
            # Where the sum starts and reads its bounds: the clause is tested
            # after the range is read, so it does not narrow it, and the
            # statement's path is left out too, which only widens where an
            # if lets the sum start (Reduction.loop_domain). An outer
            # generator's clause does narrow it: the inner sum is in its
            # body, which runs only where it holds.
            loop_domain = domain_set(
                (*tracer.inames, *inames),
                (*tracer.bounds, *bounds),
                constraints=(
                    *tracer.loop_constraints(),
                    *texts,
                    *_binder_constraints(enclosing, tracer),
                    *(
                        piece
                        for guard in outer_guards
                        for piece in constraints_of(guard, tracer, bound)
                    ),
                ),
                reflections=tracer.reflections,
            )
        _refuse_clause_lengths(
            expr.guard, domain if loop_domain is None else loop_domain, tracer, where
        )
        op = _reduction_op(expr)
        if op != "sum":
            outer = _extreme_checked(
                expr,
                op,
                body,
                unstated,
                domain,
                bounds,
                tracer,
                constraints=(
                    *tracer.loop_constraints(),
                    *constraints_of(tracer.guard(), tracer),
                    *_binder_constraints(enclosing, tracer),
                    *(
                        piece
                        for guard in outer_guards
                        for piece in constraints_of(guard, tracer, bound)
                    ),
                ),
                where=where,
            )
            result: Any = Reduction(
                op,
                tuple(inames),
                domain,
                body,
                "exact",
                loop_domain=loop_domain,
                outer=outer,
                clause=expr.guard,
            )
        else:
            acc_dtype = getattr(expr, "acc_dtype", None)
            exactness = reduction_exactness(body, tracer)
            if acc_dtype is not None:
                from loopty.ir.contract import compiled_storage

                target_dt = compiled_storage(acc_dtype)
                if target_dt is not None and target_dt.kind in "fc":
                    exactness = "approx"
            result = Reduction(
                "sum",
                tuple(inames),
                domain,
                body,
                exactness,
                loop_domain=loop_domain,
                unnarrowed=tuple((_shown(part), why) for part, why in unstated),
                clause=expr.guard,
                dtype=acc_dtype,
            )
        if (
            captured_lets is not None
            and tracer.lets
            and tracer.lets.get(id(expr)) is expr
            and (seen_lets is None or id(expr) not in seen_lets)
        ):
            if seen_lets is not None:
                seen_lets.add(id(expr))
            captured_lets.append(result)
        return result
    if isinstance(expr, EXPR_NODE_TYPES):
        result = type(expr)(
            *(
                lower_reductions(
                    arg,
                    tracer,
                    enclosing,
                    outer_guards,
                    where,
                    captured_lets,
                    seen_lets,
                )
                for arg in init_args(expr)
            )
        )
        if (
            captured_lets is not None
            and tracer.lets
            and tracer.lets.get(id(expr)) is expr
            and (seen_lets is None or id(expr) not in seen_lets)
        ):
            if seen_lets is not None:
                seen_lets.add(id(expr))
            captured_lets.append(result)
        return result
    if isinstance(expr, tuple):
        return tuple(
            lower_reductions(
                item,
                tracer,
                enclosing,
                outer_guards,
                where,
                captured_lets,
                seen_lets,
            )
            for item in expr
        )
    return expr


def _reduction_op(expr: Any) -> str:
    """The operation of a lanky ``Sum`` being lowered: ``"sum"``, or an extreme's."""
    from loopty.ir.reduction import Extreme

    return expr.op if isinstance(expr, Extreme) else "sum"


def _extreme_checked(
    expr: Any,
    op: str,
    body: Any,
    unstated: Sequence[tuple[Any, str]],
    domain: isl.Set,
    bounds: Sequence[Any],
    tracer: Tracer,
    constraints: Sequence[str],
    where: str,
) -> isl.Set:
    """The instances a ``reduce_max`` or ``reduce_min`` is taken at, or a refusal."""
    word = {
        "max": "maximum",
        "min": "minimum",
        "argmin": "argmin",
        "argmax": "argmax",
    }[op]
    name = op if op in ("argmin", "argmax") else f"reduce_{op}"
    binders = [var.name for var, _ in expr.binders]
    spelled = ", ".join(
        f"{var.name} in {_extreme_domain(domain_of)}" for var, domain_of in expr.binders
    )
    if expr.guard is not None:
        spelled += f" if {_shown(expr.guard)}"
    at = f" at {where}" if where else ""
    called = f"{name}({_shown(expr.body)} for {spelled}){at}"
    kind = _extreme_kind(body, tracer)
    if kind in ("b", "c"):
        given = "truth values" if kind == "b" else "complex numbers"
        raise TraceError(
            f"{called} takes the {word} of {given}: complex numbers have no "
            "order, and the largest of truth values is any(...). Take it of "
            "integers or real numbers"
        )
    if unstated:
        parts = " and ".join(_shown(part) for part, _why in unstated)
        why = unstated[0][1]
        raise TraceError(
            f"{called} keeps only the terms where {parts}, which {why}, so its "
            f"domain cannot say which terms it has; a sum adds 0 for the others, "
            f"and a {word} has no such term. State the condition with loop "
            "variables and sizes, or give the terms it leaves out a value no "
            "other term passes, with where(...) from loopty.math"
        )
    outer = domain_set(
        tuple(tracer.inames),
        tuple(tracer.bounds),
        constraints=tuple(constraints),
        reflections=tracer.reflections,
    )
    if not tracer.finishing:
        # A run records the statement before its path is known; it is asked
        # when the term is built, under the path (Tracer.joined).
        return outer
    count = len(tracer.inames)
    reached = domain.project_out(isl.dim_type.set, count, len(binders))
    reached = reached.align_params(outer.get_space())
    outer = outer.align_params(reached.get_space())
    empty = _sizes_not_negative(outer.subtract(reached), tracer)
    if not empty.is_empty():
        point = _point_text(empty)
        keep = "if ...:"
        if len(expr.binders) == 1:
            from loopty.ir.trace.proxies import SymDom

            (_var, over), = expr.binders
            if isinstance(over, SymDom):
                keep = f"if {_domain_text(over)}.size > 0:"
            elif isinstance(over, FinType):
                keep = f"if {_shown(over.bound)} > 0:"
        raise TraceError(
            f"{called} has no term at {point}: the domain of the {word} is empty "
            f"there, and a {word} of nothing has no value. Keep the statement "
            f"where the domain has a point, under an if that says so ({keep}), "
            f"or take the {word} over a domain that has a point at every instance"
        )
    return outer


def _extreme_domain(domain: Any) -> str:
    """A reduction binder's domain as a message writes it: ``Fin[n]``, ``x.dom``."""
    from loopty.ir.trace.proxies import SymDom

    if isinstance(domain, SymDom):
        return _domain_text(domain)
    if isinstance(domain, FinType):
        return f"Fin[{_shown(domain.bound)}]"
    return _shown(domain)


def _extreme_kind(body: Any, tracer: Tracer) -> str | None:
    """``"b"``, ``"c"``, or another dtype kind of what a maximum takes, if known."""
    from loopty.ir.promotion import Promotion

    promotion = Promotion.of_sorts({**tracer.params, **tracer.array_types})
    try:
        native = promotion.types(body)[0]
    except Exception:  # noqa: BLE001 - a term promotion cannot type is not refused
        return None
    if not native:
        return None
    kinds = {np.asarray(sample).dtype.kind for sample in native}
    for kind in ("c", "b"):
        if kind in kinds:
            return kind
    return kinds.pop() if len(kinds) == 1 else None


def _sizes_not_negative(found: isl.Set, tracer: Tracer) -> isl.Set:
    """``found`` where every size of the kernel's arrays is at least zero."""
    sizes: set[str] = set()
    for typ in tracer.array_types.values():
        for term in getattr(typ, "shape_terms", ()):
            sizes |= {
                node.name
                for node in _nodes(term)
                if isinstance(node, VAR_TYPES)
            }
    for position in range(found.dim(isl.dim_type.param)):
        if found.get_dim_name(isl.dim_type.param, position) in sizes:
            found = found.lower_bound_val(isl.dim_type.param, position, 0)
    return found


def _point_text(found: isl.Set) -> str:
    """A point of ``found`` as a message gives it: ``i = 0, n = 0``."""
    nonnegative = found
    for position in range(found.dim(isl.dim_type.param)):
        nonnegative = nonnegative.lower_bound_val(isl.dim_type.param, position, 0)
    point = (nonnegative if not nonnegative.is_empty() else found).sample_point()
    parts = []
    for kind in (isl.dim_type.set, isl.dim_type.param):
        for position in range(found.dim(kind)):
            name = found.get_dim_name(kind, position)
            value = point.get_coordinate_val(kind, position).to_python()
            parts.append(f"{name} = {value}")
    return ", ".join(parts) if parts else "every instance"


def _masked(body: Any, parts: Sequence[Any], tracer: Tracer) -> Any:
    """``body`` where every one of ``parts`` holds, and zero elsewhere."""
    zero = _zero_of(body, tracer)
    if any(part is False or isinstance(part, np.bool_) and not part for part in parts):
        return zero
    from lanky.ir import LogicalAnd

    from loopty.ir.trace import Masked

    condition = parts[0] if len(parts) == 1 else LogicalAnd(tuple(parts))
    return Masked(condition, body, zero)


def _zero_of(body: Any, tracer: Tracer) -> Any:
    """A zero of the type numpy computes ``body`` in, for a masked term."""
    from loopty.ir.promotion import Promotion

    promotion = Promotion.of_sorts({**tracer.params, **tracer.array_types})
    try:
        native = promotion.types(body)[0]
    except Exception:  # noqa: BLE001 - a term promotion cannot type adds int 0
        native = None
    if not native or len(native) != 1:
        return 0
    (sample,) = native
    return type(sample)(0)


def _binder_constraints(
    enclosing: Sequence[tuple[str, Any]], tracer: Tracer
) -> tuple[str, ...]:
    """``0 <= i < bound`` for each enclosing reduction binder, as isl text."""
    reflected: dict[str, Any] = {}
    return tuple(
        f"0 <= {name} < {expr_text(bound, None, reflected, tracer.reflections)}"
        for name, bound in enclosing
    )


def accesses_in(expr: Any, into_reductions: bool = True) -> tuple[Access, ...]:
    """Every array reference in an expression, as :class:`~loopty.ir.term.Access`."""
    out: list[Access] = []

    def walk(node: Any) -> None:
        if isinstance(node, SUBSCRIPT_TYPES):
            if isinstance(node.aggregate, VAR_TYPES):
                out.append(Access(node.aggregate.name, _index_tuple(node.index)))
            walk(node.index)
            return
        if isinstance(node, Access):
            out.append(node)
            walk(node.indices)
            return
        if isinstance(node, Reduction):
            if into_reductions:
                walk(node.body)
            return
        if isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                walk(arg)
            return
        if isinstance(node, tuple | list):
            for item in node:
                walk(item)

    walk(expr)
    return tuple(out)


def reductions_in(expr: Any) -> tuple[Reduction, ...]:
    """Every reduction in an expression, outermost first."""
    out: list[Reduction] = []

    def walk(node: Any) -> None:
        if isinstance(node, Reduction):
            out.append(node)
            walk(node.body)
            return
        if isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                walk(arg)
            return
        if isinstance(node, tuple | list):
            for item in node:
                walk(item)

    walk(expr)
    return tuple(out)


# }}}




def _refuse_clause_lengths(
    clause: Any, loops: isl.Set, tracer: Tracer, where: str
) -> None:
    """Refuse a sum's ``if`` clause on a row's length that bounds none of its loops."""
    if clause is None or not tracer.lengths:
        return
    from loopty.ir.flow import bounds_dimension

    for name in sorted(variables_in(clause) & tracer.lengths):
        position = loops.find_dim_by_name(isl.dim_type.param, name)
        if position >= 0 and any(
            bounds_dimension(loops, k, position)
            for k in range(loops.dim(isl.dim_type.set))
        ):
            continue
        row = tracer.reflections.get(name)
        at = f" at {where}" if where else ""
        raise TraceError(
            f"the if clause {_shown(clause)} of a sum{at} reads the length of "
            f"a ragged row ({_shown(row)}) that bounds none of the sum's loops, "
            "which loopty reads in a clause only as a loop's bound. Test it on "
            "the statement instead: 'if val.dom[r].size > 0: out[r] = "
            "reduce_sum(...)'"
        )

