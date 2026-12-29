"""Integer overflow, store, domain-row, and conversion probe construction."""

from __future__ import annotations

import math
from collections.abc import Collection, Mapping, Sequence
from typing import Any, NamedTuple

import islpy as isl
import numpy as np
import pymbolic.primitives as prim
from lanky.terms import Abs, Extremum

from loopty.ir.expr import (
    ADD_TYPES,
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
    REMAINDER_TYPES,
    RIGHT_SHIFT_TYPES,
    SUBSCRIPT_TYPES,
    VAR_TYPES,
)
from loopty.ir.names import NamingError, check_names
from loopty.ir.term import Access, ArrType, Reduction, Stmt, Term, subtracted

from .core import (
    _CONVERTING,
    Probe,
    RefusedNatively,
    _CompiledIntegerOverflow,
    _NeedsValues,
    walk,
)


def _operation_units(
    expr: Any,
    term: Term,
    stmt: Stmt,
    promotion: Any,
    loops: isl.Set,
    *,
    index_value: bool = True,
    into: list[tuple[Probe, ...]],
) -> None:
    """The probes of the operations in ``expr``, a unit per operation, into ``into``."""
    from lanky.terms import init_args

    def visit(node: Any, points: isl.Set = loops, *, value: bool = index_value) -> None:
        _operation_units(
            node, term, stmt, promotion, points, index_value=value, into=into
        )

    if expr is None:
        return
    if isinstance(expr, Reduction):
        inner = _summed_points(expr, stmt)
        visit(expr.body, inner)
        return
    if isinstance(expr, Access):
        visit(expr.indices, value=False)
        return
    if isinstance(expr, SUBSCRIPT_TYPES):
        visit(expr.index, value=False)
        return
    if isinstance(expr, IF_TYPES):
        visit(expr.condition)
        from loopty.ir.trace import _unstated, constraints_of

        constraints = constraints_of(expr.condition)
        if constraints and not _unstated(expr.condition):
            params = loops.get_var_names(isl.dim_type.param)
            dims = loops.get_var_names(isl.dim_type.set)
            try:
                selected = isl.Set(
                    f"[{', '.join(params)}] -> {{ [{', '.join(dims)}] : "
                    f"{' and '.join(constraints)} }}"
                )
            except isl.Error:
                # A condition can name a scalar absent from this loop domain.
                selected = None
            if selected is not None:
                visit(expr.then, loops & selected)
                visit(expr.else_, loops - selected)
                return
        visit(expr.then)
        visit(expr.else_)
        return
    if isinstance(expr, tuple | list):
        for item in expr:
            visit(item)
        return
    if not isinstance(expr, EXPR_NODE_TYPES):
        return
    if isinstance(expr, _CONVERTING):
        probes = _operation_probes(
            expr, term, stmt, promotion, loops, index_value=index_value
        )
        if probes:
            into.append(probes)
    for arg in init_args(expr):
        visit(arg)


def _summed_points(reduction: Reduction, stmt: Stmt) -> isl.Set:
    """The points at which the native run computes a sum's body."""
    if stmt.path or reduction.loop_domain is None:
        # A Python if skips the entire statement, including the creation and
        # evaluation of its generator. The reduction's domain includes both
        # that path and the generator's own clauses, even when they coincide.
        return reduction.domain
    if stmt.guard is None:
        # Nothing but the clause narrowed the domain.
        return reduction.domain
    try:
        loops = reduction.loop_domain
        names = loops.get_var_names(isl.dim_type.set)
        outer = stmt.domain.get_var_names(isl.dim_type.set)
        if names[: len(outer)] != outer:
            return reduction.domain
        guarded = stmt.domain.add_dims(isl.dim_type.set, len(names) - len(outer))
        for k in range(len(outer), len(names)):
            guarded = guarded.set_dim_name(isl.dim_type.set, k, names[k])
        guarded = check_names(guarded, f"the domain of {stmt.id} over its sum's loops")
        guarded, loops = isl.align_two(guarded, loops)
        narrowed, domain = isl.align_two(loops.intersect(guarded), reduction.domain)
        if narrowed.is_equal(domain):
            # The guard alone narrowed it: there is no clause.
            return reduction.loop_domain
    except isl.Error:
        pass
    return reduction.domain


def _operands(node: Any) -> tuple[Any, ...]:
    """The operands of an operation of :data:`_CONVERTING`, in numpy's order."""
    if isinstance(node, ADD_TYPES | PRODUCT_TYPES | BITWISE_XOR_TYPES):
        return tuple(node.children)
    if isinstance(node, POWER_TYPES):
        return (node.base, node.exponent)
    if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
        return (node.shiftee, node.shift)
    return (node.numerator, node.denominator)


def _operation(
    node: Any,
    term: Term,
    stmt: Stmt,
    promotion: Any,
    loops: isl.Set,
    sizes: Mapping[str, int],
    *,
    index_value: bool,
) -> None:
    """:func:`refuse_where_native_does` of one operation, operand by operand."""
    for probe in _operation_probes(
        node, term, stmt, promotion, loops, index_value=index_value
    ):
        probe(sizes)


def _operation_probes(
    node: Any,
    term: Term,
    stmt: Stmt,
    promotion: Any,
    loops: isl.Set,
    *,
    index_value: bool,
) -> tuple[Probe, ...]:
    """What the sizes decide of one operation, operand by operand, as probes."""
    from functools import partial

    from loopty.ir.promotion import _subtrahend

    probes: list[Probe] = []
    operands = _operands(node)
    steps = promotion.steps(node)
    accumulated = promotion.types(operands[0])[0]
    for position, operand in enumerate(operands[1:], start=1):
        native = promotion.types(operand)[0]
        pairs = [(operand, native, accumulated, operands[:position])]
        if position == 1:
            pairs.append((operands[0], accumulated, native, (operand,)))
        for value, value_native, beside, others in pairs:
            if value is operand and subtracted(node, position):
                inner = _subtrahend(value)
                if inner is not None:
                    value, value_native = inner, promotion.types(inner)[0]
            dtype = _narrow_integer(beside)
            if dtype is None or not _loop_arithmetic(value, value_native):
                continue
            probes.append(
                partial(_leaves_beside, node, value, dtype, loops, term, others, stmt)
            )
        if position - 1 < len(steps):
            accumulated = steps[position - 1].native
            if (
                isinstance(
                    node, ADD_TYPES | PRODUCT_TYPES | POWER_TYPES | LEFT_SHIFT_TYPES
                )
                and _loop_arithmetic(node, accumulated)
            ):
                prefix = node
                if position < len(operands) - 1:
                    prefix = type(node)(operands[: position + 1])
                bits = 32 if index_value and promotion.index_sum(prefix) else 64
                probes.append(partial(_overflows, prefix, loops, bits, term, stmt))
    return tuple(probes)


def _leaves_beside(
    node: Any,
    value: Any,
    dtype: np.dtype,
    loops: isl.Set,
    term: Term,
    others: Sequence[Any],
    stmt: Stmt,
    sizes: Mapping[str, int],
) -> None:
    """Refuse loop arithmetic ``value`` beside a ``dtype`` where it leaves ``dtype``."""
    leaves = _leaves(value, dtype, loops, sizes, term, others, concrete=True)
    if leaves is None:
        return
    if _runtime_guard(stmt, dict(term.checks)):
        raise _NeedsValues
    raise RefusedNatively(_operation_message(node, value, dtype, leaves, stmt))


def _overflows(
    prefix: Any,
    loops: isl.Set,
    bits: int,
    term: Term,
    stmt: Stmt,
    sizes: Mapping[str, int],
) -> None:
    """Refuse loop arithmetic ``prefix`` where its value leaves a signed ``bits``."""
    named = {node.name for node in walk(prefix) if isinstance(node, VAR_TYPES)}
    for name in sorted(named & term.lengths_read):
        if loops.find_dim_by_name(isl.dim_type.param, name) < 0:
            last = loops.dim(isl.dim_type.param)
            loops = loops.add_dims(isl.dim_type.param, 1)
            loops = loops.set_dim_name(isl.dim_type.param, last, name)
    witness = _integer_overflow(prefix, loops, sizes, bits=bits)
    if witness is None:
        return
    raise _CompiledIntegerOverflow(
        _overflow_message(term, stmt, prefix, bits, witness)
    )


def _overflow_message(
    term: Term, stmt: Stmt, prefix: Any, bits: int, witness: _Witness
) -> str:
    """Why the compiled run refuses exact loop arithmetic, and the fix."""
    fix = (
        "Convert one operand to np.int64 before a value sum, "
        "or keep a loop predicate's arithmetic inside int32"
        if bits == 32 else
        "Use the native run for exact integers, or convert an "
        "operand to a real before the operation if floating-point "
        "arithmetic is intended"
    )
    written = f"{_written(prefix)} at {stmt.where}"
    if not witness.unresolved and not witness.unbounded:
        return (
            f"the compiled run of {term.name} stops before it starts: "
            f"it cannot represent {written} as a signed {bits}-bit "
            f"integer ({witness.point}). Python computes this loop "
            f"arithmetic exactly. {fix}"
        )
    if witness.unbounded:
        why = witness.point
    else:
        spelled = dict(term.reflected)
        lengths = ", ".join(
            _shown(spelled[name]) if name in spelled else name
            for name in witness.unresolved
        )
        why = (
            f"{witness.point}, a point the loops reach for some value of "
            f"{lengths}, which the call's sizes do not fix"
        )
    return (
        f"the compiled run of {term.name} stops before it starts: "
        f"it cannot show that {written} fits a signed {bits}-bit "
        f"integer ({why}). Python computes this loop arithmetic "
        "exactly, and the compiled kernel would compute it in C's type, "
        f"where it may wrap. {fix}"
    )


def _integer_span(
    expr: Any,
    variables: Mapping[str, tuple[int, int]],
    affines: Mapping[int, isl.PwAff] | None = None,
    region: isl.Set | None = None,
    leaves: Mapping[int, tuple[int, int]] | None = None,
) -> tuple[int, int] | None:
    """Enclose a Python integer expression using the ranges of its variables."""
    if leaves is not None and id(expr) in leaves:
        return leaves[id(expr)]
    if isinstance(expr, int):
        return expr, expr
    if isinstance(expr, VAR_TYPES):
        return variables.get(expr.name)
    if affines is not None and region is not None and id(expr) in affines:
        values = affines[id(expr)].intersect_domain(region)
        return values.min_val().to_python(), values.max_val().to_python()
    if isinstance(
        expr,
        COMPARISON_TYPES | LOGICAL_NOT_TYPES | LOGICAL_AND_TYPES | LOGICAL_OR_TYPES,
    ):
        # A truth value, which Python adds as 0 or 1.
        return 0, 1
    absolute = None
    if isinstance(expr, Abs):
        absolute = expr.operand
    elif (
        isinstance(expr, CALL_TYPES)
        and isinstance(expr.function, VAR_TYPES)
        and expr.function.name == "abs"
        and len(expr.parameters) == 1
    ):
        absolute = expr.parameters[0]
    if absolute is not None:
        # Python's abs keeps a Python int one (loopty.ir.promotion).
        inner = _integer_span(absolute, variables, affines, region, leaves)
        if inner is None:
            return None
        low, high = inner
        if low >= 0:
            return low, high
        if high <= 0:
            return -high, -low
        return 0, max(-low, high)
    smallest = isinstance(expr, prim.Min) or (
        isinstance(expr, Extremum) and expr.function == "min"
    )
    largest = isinstance(expr, prim.Max) or (
        isinstance(expr, Extremum) and expr.function == "max"
    )
    if smallest or largest or isinstance(expr, IF_TYPES):
        # A conditional expression is either branch, whichever the
        # condition picks.
        if isinstance(expr, IF_TYPES):
            parts = (expr.then, expr.else_)
        elif isinstance(expr, Extremum):
            parts = tuple(expr.arguments)
        else:
            parts = tuple(expr.children)
        spans = [
            _integer_span(part, variables, affines, region, leaves) for part in parts
        ]
        if not spans or any(span is None for span in spans):
            return None
        if smallest:
            return min(a for a, _ in spans), min(b for _, b in spans)
        if largest:
            return max(a for a, _ in spans), max(b for _, b in spans)
        return min(a for a, _ in spans), max(b for _, b in spans)
    if not isinstance(expr, _CONVERTING):
        return None
    operands = _operands(expr)
    current = _integer_span(operands[0], variables, affines, region, leaves)
    for operand in operands[1:]:
        right = _integer_span(operand, variables, affines, region, leaves)
        if current is None or right is None:
            return None
        low, high = current
        a, b = right
        if isinstance(expr, ADD_TYPES):
            current = low + a, high + b
        elif isinstance(expr, PRODUCT_TYPES):
            ends = (low * a, low * b, high * a, high * b)
            current = min(ends), max(ends)
        elif isinstance(expr, POWER_TYPES | LEFT_SHIFT_TYPES):
            if a < 0:
                return None
            # Beyond 64, only the sign, parity and whether |base| exceeds
            # one matter for leaving int64. Do not allocate a huge Python int
            # just to diagnose a loop-dependent exponent or shift.
            exponents = {min(x, 64 + x % 2) for x in (a, b)}
            if b > a:
                exponents.update(min(x, 64 + x % 2) for x in (a + 1, b - 1))
            bases = {low, high} | {x for x in (-1, 0, 1) if low <= x <= high}
            if isinstance(expr, POWER_TYPES):
                ends = [x ** e for x in bases for e in exponents]
            else:
                ends = [x << e for x in bases for e in exponents]
            current = min(ends), max(ends)
        elif isinstance(expr, FLOORDIV_TYPES):
            divisors = {a, b} | {x for x in (-1, 1) if a <= x <= b}
            divisors.discard(0)
            if not divisors:
                return None
            ends = [x // d for x in (low, high) for d in divisors]
            current = min(ends), max(ends)
        elif isinstance(expr, REMAINDER_TYPES):
            if a == b and low == high and a != 0:
                current = low % a, low % a
            else:
                current = min(a + 1, 0), max(b - 1, 0)
        elif isinstance(expr, RIGHT_SHIFT_TYPES) and a >= 0:
            ends = [x >> min(e, 64) for x in (low, high) for e in (a, b)]
            current = min(ends), max(ends)
        elif isinstance(expr, BITWISE_XOR_TYPES):
            if low == high and a == b:
                current = low ^ a, low ^ a
            else:
                bits = max(abs(x).bit_length() for x in (low, high, a, b))
                current = (-(1 << bits) if low < 0 or a < 0 else 0, (1 << bits) - 1)
        else:
            return None
    return current


class _Witness(NamedTuple):
    """Where :func:`_integer_overflow` finds loop arithmetic leaving its range."""

    point: str
    unresolved: tuple[str, ...] = ()
    unbounded: bool = False


def _integer_overflow(
    expr: Any, loops: isl.Set, sizes: Mapping[str, int], *, bits: int = 64
) -> _Witness | None:
    """Find a point where exact index arithmetic may leave its compiled range."""
    names = {node.name for node in walk(expr) if isinstance(node, VAR_TYPES)}
    index_limits = -(2**31), 2**31 - 1
    unresolved = tuple(
        name for name in loops.get_var_names(isl.dim_type.param) if name not in sizes
    )
    for name in unresolved:
        # A parameter no size fixes, the length of a ragged row or the binder
        # of an enclosing sum, is a value of the index type in the compiled
        # code, like the counter of a loop: a dimension of the points, over
        # every value of it, which keeps how it bounds the others.
        k = loops.find_dim_by_name(isl.dim_type.param, name)
        loops = loops.lower_bound_val(isl.dim_type.param, k, index_limits[0])
        loops = loops.upper_bound_val(isl.dim_type.param, k, index_limits[1])
        last = loops.dim(isl.dim_type.set)
        loops = loops.move_dims(isl.dim_type.set, last, isl.dim_type.param, k, 1)
        loops = loops.set_dim_name(isl.dim_type.set, last, name)
    dims = loops.get_var_names(isl.dim_type.set)
    params = loops.get_var_names(isl.dim_type.param)
    fixed = {name: (int(value), int(value)) for name, value in sizes.items()}
    positions = [i for i, name in enumerate(dims) if name in names]
    full = {**fixed, **{dims[i]: index_limits for i in positions}}

    from loopty.ir import flow

    affines: dict[int, isl.PwAff] = {}
    limit = 1 << (bits - 1)

    def span(
        ranges: Mapping[str, tuple[int, int]], region: isl.Set | None
    ) -> tuple[int, int] | None:
        return _integer_span(expr, ranges, affines, region)

    def fits(found: tuple[int, int] | None) -> bool:
        return found is not None and -limit <= found[0] and found[1] < limit

    if fits(span(full, None)):
        return None
    for k, name in enumerate(params):
        loops = loops.fix_val(isl.dim_type.param, k, int(sizes[name]))
    if unresolved:
        # The compiled loop counters are of the index type, as in ``full``.
        for k in positions:
            loops = loops.lower_bound_val(isl.dim_type.set, k, index_limits[0])
            loops = loops.upper_bound_val(isl.dim_type.set, k, index_limits[1])
    # Correlated variables can give much sharper bounds than their individual
    # ranges. In a diagonal domain i-j may be identically zero.
    known = {name: str(value) for name, value in sizes.items() if name not in dims}
    space = f"[{', '.join(params)}] -> {{ [{', '.join(dims)}] -> "
    for node in walk(expr):
        if isinstance(
            node, ADD_TYPES | PRODUCT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES
        ):
            try:
                reading = flow.expr_text(node, known)
                affines[id(node)] = isl.PwAff(space + f"[{reading}] }}")
            except (flow.NonAffine, isl.Error):
                pass
    pending = [loops]
    while pending:
        region = pending.pop()
        if region.is_empty():
            continue
        ranges = fixed.copy()
        widest = None
        width = 0
        for k in positions:
            low = region.dim_min_val(k).to_python()
            high = region.dim_max_val(k).to_python()
            ranges[dims[k]] = low, high
            if high - low > width:
                width, widest = high - low, k
        found = span(ranges, region)
        if fits(found):
            continue
        coords = ", ".join(f"{dims[k]} = {ranges[dims[k]][0]}" for k in positions)
        if found is None:
            # No bound is known; splitting the region would not find one.
            return _Witness(
                "no bound of its value over the loops is known",
                unresolved, unbounded=True,
            )
        if widest is None:
            point = f"outside int{bits} at {coords}" if coords else f"outside int{bits}"
            return _Witness(point, unresolved)
        low, high = ranges[dims[widest]]
        mid = (low + high) // 2
        pending.append(region.lower_bound_val(isl.dim_type.set, widest, mid + 1))
        pending.append(region.upper_bound_val(isl.dim_type.set, widest, mid))
    return None


def _runtime_guard(stmt: Stmt, flags: Collection[str]) -> bool:
    """Whether actual values beyond a program's checkpoint flags mask the store."""
    if not stmt.unnarrowed:
        return False
    from lanky.terms import Comparison, Subscript, Var, render

    checks = {render(Comparison(Subscript(Var(flag), 0), "==", 0)) for flag in flags}
    return any(conjunct not in checks for conjunct, _why in stmt.unnarrowed)


def _store(
    term: Term,
    stmt: Stmt,
    promotion: Any,
    sizes: Mapping[str, int],
    flags: Collection[str] = (),
    supplied: Mapping[str, Any] | None = None,
) -> None:
    """:func:`refuse_where_native_does` of the store a statement makes."""
    probe = _store_probe(term, stmt, promotion, flags)
    if probe is not None:
        probe(sizes, supplied)


def _store_probe(
    term: Term, stmt: Stmt, promotion: Any, flags: Collection[str] = ()
) -> Probe | None:
    """What the sizes and the values decide of a statement's store, or ``None``."""
    from functools import partial

    from loopty.ir.contract import native_storage

    typ = dict(term.params).get(stmt.assignee.array)
    if typ is None:
        typ = dict(term.temporaries).get(stmt.assignee.array)
    if not isinstance(typ, ArrType):
        return None
    stored = native_storage(typ.dtype)
    if stored is None or stored.kind not in "iu":
        return None
    dtype = _narrow_integer((stored.type(0),))
    value = stmt.expr
    native = promotion.types(value)[0]
    if native and stored.kind == "i" and any(
        isinstance(sample, np.integer)
        and not np.can_cast(sample.dtype, stored, casting="safe")
        for sample in native
    ):
        return partial(_stored_read_fits, term, value, stored)
    # A literal under a guard, which the trace leaves to the call's sizes: the
    # guard masks the store, and numpy converts only what is stored.
    literal = isinstance(value, int) and not isinstance(value, bool)
    if dtype is None or not (
        literal or _loop_arithmetic(value, native)
    ):
        return None
    return partial(_stored_leaves, term, stmt, value, dtype, flags)


def _stored_read_fits(
    term: Term,
    value: Any,
    stored: np.dtype,
    sizes: Mapping[str, int],
    supplied: Mapping[str, Any] | None,
) -> None:
    """Leave to the values a read copied into a narrower signed array (``_store``)."""
    if not _read_fits(term, value, stored, supplied or {}):
        raise _NeedsValues


def _stored_leaves(
    term: Term,
    stmt: Stmt,
    value: Any,
    dtype: np.dtype,
    flags: Collection[str],
    sizes: Mapping[str, int],
    supplied: Mapping[str, Any] | None,
) -> None:
    """Refuse the store of loop arithmetic where it leaves ``dtype`` (``_store``)."""
    leaves = _leaves(value, dtype, stmt.domain, sizes, term, (), concrete=True)
    if leaves is None:
        return
    if _runtime_guard(stmt, flags):
        raise _NeedsValues
    raise RefusedNatively(
        f"the compiled run of {term.name} stops before it starts: the store of "
        f"{_shown(value)} into {stmt.assignee.array} at {stmt.where} stores a "
        f"Python int into an array of {dtype}, which does not hold it, "
        f"{leaves}. numpy refuses it there ('Python integer out of bounds for "
        f"{dtype}'), so the native run stops there, and the compiled kernel "
        "would convert it as C does and store a value where the native one "
        f"has none. Give {stmt.assignee.array} a type that holds it, as an "
        f"array of Int, or keep the value inside {dtype}"
    )


def _read_fits(
    term: Term, value: Any, stored: np.dtype, supplied: Mapping[str, Any]
) -> bool:
    """Fast path for a read-only integer array copied into a signed dtype."""
    if isinstance(value, PRODUCT_TYPES) and len(value.children) == 2:
        left, right = value.children
        if isinstance(right, int) and right == 1:
            value = left
        elif isinstance(left, int) and left == 1:
            value = right
    if isinstance(value, Access):
        name = value.array
    elif (
        isinstance(value, SUBSCRIPT_TYPES) and isinstance(value.aggregate, VAR_TYPES)
    ):
        name = value.aggregate.name
    else:
        return False
    if any(stmt.assignee.array == name for stmt in term.stmts) or name not in supplied:
        return False
    source = supplied[name]
    array = source.numpy() if hasattr(source, "numpy") else np.asarray(source)
    info = np.iinfo(stored)
    return not array.size or (
        int(array.min()) >= int(info.min) and int(array.max()) <= int(info.max)
    )


def _domain_row_probes(term: Term, call: Any) -> tuple[Probe, ...]:
    """The rows ``call`` is passed that may leave their arrays, as probes."""
    from functools import partial

    from loopty.ir.flow import access_relation

    probes: list[Probe] = []
    types = dict(term.params)
    types.update(term.temporaries)
    for arg in call.arguments:
        if arg.kind != "row":
            continue
        typ = types.get(arg.array)
        if not isinstance(typ, ArrType) or typ.domain is None:
            continue
        valid = typ.domain.leading(len(arg.prefix)).isl_set()
        for points in call.paths or (call.domain,):
            reached = access_relation(call.inames, points, arg.prefix).range()
            probes.append(
                partial(_row_outside, term, call, arg, reached.subtract(valid))
            )
    return tuple(probes)


def _row_outside(
    term: Term, call: Any, arg: Any, outside: isl.Set, sizes: Mapping[str, int]
) -> None:
    """Refuse a row of a call that reaches ``outside`` its array at ``sizes``."""
    for k, name in enumerate(outside.get_var_names(isl.dim_type.param)):
        if name in sizes:
            outside = outside.fix_val(isl.dim_type.param, k, int(sizes[name]))
    if not outside.is_empty():
        raise IndexError(
            f"{term.name} cannot establish that {arg.spelled}, the row "
            f"passed to {call.callee} at {call.where}, is a row of "
            f"{arg.array} at these sizes. Iterate these axes of "
            f"{arg.array}.dom or guard the call with their constraints"
        )


def _converted(
    term: Term, call: Any, promotion: Any, sizes: Mapping[str, int]
) -> None:
    """:func:`refuse_where_native_does` of the scalars a call converts."""
    for probe in _converted_probes(term, call, promotion):
        probe(sizes)


def _converted_probes(term: Term, call: Any, promotion: Any) -> tuple[Probe, ...]:
    """The scalars ``call`` converts that its sizes decide, as probes."""
    from functools import partial

    from loopty.ir.contract import native_storage

    if call.unknown or call.unnarrowed:
        return ()
    probes: list[Probe] = []
    for argument in call.arguments:
        if argument.kind != "scalar":
            continue
        stored = native_storage(argument.sort)
        if stored is None or stored.kind not in "iu":
            continue
        dtype = _narrow_integer((stored.type(0),))
        value = argument.value
        if dtype is None or not _loop_arithmetic(value, promotion.types(value)[0]):
            continue
        probes.append(partial(_converted_leaves, term, call, argument, dtype))
    return tuple(probes)


def _converted_leaves(
    term: Term, call: Any, argument: Any, dtype: np.dtype, sizes: Mapping[str, int]
) -> None:
    """Refuse a scalar ``call`` converts where it leaves ``dtype``."""
    value = argument.value
    leaves = next(
        (
            found
            for points in call.paths or (call.domain,)
            if (found := _leaves(value, dtype, points, sizes, term, ()))
            is not None
        ),
        None,
    )
    if leaves is None:
        return
    raise RefusedNatively(
        f"the compiled run of {term.name} stops before it starts: the call "
        f"of {call.callee} at {call.where} passes {_shown(value)}, a Python "
        f"int, for its {argument.param}, which it declares {dtype}, and a "
        f"{dtype} does not hold it, {leaves}. Natively the contract of "
        f"{call.callee} converts it into a {dtype}, which numpy refuses there "
        f"('Python integer out of bounds for {dtype}'), so the native run "
        "stops there, and the compiled kernel would convert it as C does and "
        f"wrap round. Keep the value inside {dtype}, or declare "
        f"{argument.param} Int"
    )


def _narrow_integer(native: Any) -> np.dtype | None:
    """The dtype of a native type that is one numpy integer narrower than 64
    bits, or an unsigned one, of any width: what loop arithmetic can leave."""
    dtype = None
    for sample in native or ():
        if not isinstance(sample, np.integer):
            return None
        if dtype is not None and sample.dtype != dtype:
            return None
        dtype = sample.dtype
    if dtype is None or (dtype.itemsize == 8 and dtype.kind == "i"):
        return None
    return dtype


def _loop_arithmetic(expr: Any, native: Any) -> bool:
    """Whether ``expr`` is arithmetic of loop variables and sizes."""
    from loopty.ir.promotion import _weak_integers

    if isinstance(expr, bool | int | np.generic):
        return False
    return bool(native) and _weak_integers(native)


def _leaves(
    expr: Any,
    dtype: np.dtype,
    loops: isl.Set,
    sizes: Mapping[str, int],
    term: Term,
    others: Sequence[Any],
    *,
    concrete: bool = False,
) -> str | None:
    """Where the loop arithmetic ``expr`` leaves ``dtype``, at the call's sizes."""
    from lanky.terms import evaluate

    from loopty.ir import flow
    from loopty.ir.trace import accesses_in

    info = np.iinfo(dtype)
    try:
        text = flow.expr_text(expr, None, None)
        condition = f"{text} < {int(info.min)} or {text} > {int(info.max)}"
    except (flow.NonAffine, TypeError, ValueError):
        # i*i fits precisely when |i| <= floor(sqrt(max)). This gives isl an
        # affine query even for a billion-point loop, without walking it.
        if (
            isinstance(expr, PRODUCT_TYPES) and len(expr.children) == 2
            and all(isinstance(c, VAR_TYPES) for c in expr.children)
            and expr.children[0].name == expr.children[1].name
        ):
            text = expr.children[0].name
            limit = math.isqrt(int(info.max))
            condition = f"{text} < {-limit} or {text} > {limit}"
        elif concrete:
            raise _NeedsValues from None
        else:
            return None
    dims = list(loops.get_var_names(isl.dim_type.set))
    named = flow.free_names(text)
    params = sorted((named | set(loops.get_var_names(isl.dim_type.param))) - set(dims))
    if any(name not in sizes for name in params):
        if concrete:
            raise _NeedsValues
        return None
    fixed = " and ".join(f"{name} = {sizes[name]}" for name in params) or "true"
    try:
        # A size the text reads is a parameter, which a loop of its name
        # would take for itself (loopty.ir.names).
        outside = check_names(
            isl.Set(
                f"[{', '.join(params)}] -> {{ [{', '.join(dims)}] : "
                f"({condition}) "
                f"and {fixed} }}"
            ),
            f"the points where {text} leaves {dtype}",
            meant=named & set(sizes),
        )
        loops = loops.align_params(outside.get_space().params())
        outside = outside.align_params(loops.get_space().params()).intersect(loops)
        types = dict(term.params)
        for access in accesses_in(tuple(others)):
            arrtype = types.get(access.array)
            if not isinstance(arrtype, ArrType):
                continue
            relation = flow.access_relation(dims, outside, access.indices)
            cells = flow.cell_set(arrtype, access.indices, reflections=term.reflections)
            cells = cells.align_params(relation.get_space().params())
            relation = relation.align_params(cells.get_space().params())
            inside = relation.intersect_range(cells).domain()
            outside, inside = isl.align_two(outside, inside)
            outside = outside.intersect(inside)
        if outside.is_empty():
            return None
        point = outside.lexmin().sample_point()
        values = {
            name: int(point.get_coordinate_val(isl.dim_type.set, k).to_python())
            for k, name in enumerate(dims)
        }
    except NamingError:
        raise
    except (isl.Error, flow.NonAffine, ValueError):
        if concrete:
            raise _NeedsValues from None
        return None
    values.update({name: sizes[name] for name in params})
    try:
        value = str(evaluate(expr, values))
    except Exception:  # noqa: BLE001 - the point says where without it
        value = "a value outside it"
    at = ", ".join(f"{name} = {values[name]}" for name in dims)
    return f"{value} at {at}" if at else value


def _operation_message(
    node: Any, value: Any, dtype: np.dtype, leaves: str, stmt: Stmt
) -> str:
    """Why the compiled run refuses loop arithmetic beside ``dtype``, and the fix."""
    shown = _shown(value)
    bracketed = shown if isinstance(value, VAR_TYPES) else f"({shown})"
    article = "an" if dtype.name.startswith("int") else "a"
    double = " (in double beside a uint64)" if dtype == np.uint64 else ""
    return (
        f"the compiled run stops before it starts: {_written(node)} at "
        f"{stmt.where} computes the loop arithmetic {shown} with {article} "
        f"{dtype} value, whose type does not hold it, {leaves}. numpy refuses "
        f"it there ('Python integer out of bounds for {dtype}', NEP 50), so "
        "the native run stops there, and the compiled kernel would compute a "
        "value in C's type where the native one has none. Compute it in int64, "
        f"'{bracketed} * np.int64(1)', with which numpy computes in a type that "
        f"holds both{double}, as the compiled run does too, or keep it inside "
        f"{dtype}"
    )


def _shown(value: Any) -> str:
    """A term as the trace's messages print it."""
    from loopty.ir.trace import _shown as shown

    return shown(value)


def _written(value: Any) -> str:
    """A sum as the body wrote it (:func:`loopty.ir.trace._written`)."""
    from loopty.ir.trace import _written as written

    return written(value)


# }}}
