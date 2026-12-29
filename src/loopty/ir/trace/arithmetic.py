"""Trace-time arithmetic, bitwise, truth, and literal checks."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pymbolic.primitives as prim

from loopty.ir.description import fast_init_args as init_args
from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_XOR_TYPES,
    CALL_TYPES,
    COMPARISON_TYPES,
    EXPR_NODE_TYPES,
    FLOORDIV_TYPES,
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
from loopty.ir.library import refuse_library_operands
from loopty.ir.term import (
    Access,
    ArrType,
    ExplicitProduct,
    Reduction,
    subtracted,
)
from loopty.ir.trace.messages import TraceError, _shown, _written
from loopty.ir.trace.reductions import _conversion_dtype, _nodes

if TYPE_CHECKING:
    from loopty.ir.trace.proxies import SymArr


def _holds_truth(sort: Any) -> bool:
    """Whether the native run holds a value of ``sort`` as a numpy bool."""
    from loopty.ir.contract import native_storage

    return native_storage(sort) == np.dtype(np.bool_)


def _truth_valued(value: Any, params: Mapping[str, Any]) -> bool:
    """Whether a value stored into an array of truth values is one in both runs."""
    from lanky.terms import PropositionMixin

    if isinstance(value, bool | np.bool_):
        return True
    if isinstance(value, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
        return all(_truth_valued(child, params) for child in value.children)
    if isinstance(value, LOGICAL_NOT_TYPES):
        return _truth_valued(value.child, params)
    if isinstance(value, COMPARISON_TYPES | PropositionMixin):
        return True
    if (
        isinstance(value, CALL_TYPES)
        and isinstance(value.function, VAR_TYPES)
        and value.function.name == "isfinite"
    ):
        return True
    if isinstance(value, SUBSCRIPT_TYPES) and isinstance(value.aggregate, VAR_TYPES):
        typ = params.get(value.aggregate.name)
        return isinstance(typ, ArrType) and _holds_truth(typ.dtype)
    if isinstance(value, VAR_TYPES):
        sort = params.get(value.name)
        return sort is not None and not isinstance(sort, ArrType) and _holds_truth(sort)
    return False


def _untruthful_operand(value: Any, params: Mapping[str, Any]) -> Any:
    """The first operand of a connective that is not a truth value, or ``None``."""
    if isinstance(value, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
        children: tuple[Any, ...] = tuple(value.children)
    elif isinstance(value, LOGICAL_NOT_TYPES):
        children = (value.child,)
    else:
        return None
    for child in children:
        if _truth_valued(child, params):
            continue
        inner = _untruthful_operand(child, params)
        return child if inner is None else inner
    return None


def _connectives(expr: Any) -> Iterator[Any]:
    """Every ``and``, ``or`` and ``not`` in an expression, outermost first."""
    if isinstance(expr, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES | LOGICAL_NOT_TYPES):
        yield expr
    if isinstance(expr, Reduction):
        yield from _connectives(expr.body)
    elif isinstance(expr, Access):
        yield from _connectives(expr.indices)
    elif isinstance(expr, EXPR_NODE_TYPES):
        for arg in init_args(expr):
            yield from _connectives(arg)
    elif isinstance(expr, tuple | list):
        for item in expr:
            yield from _connectives(item)


def _numpy_valued(expr: Any, params: Mapping[str, Any]) -> bool:
    """Whether the native run computes ``expr`` as a numpy scalar, whatever the call."""
    from loopty.ir.contract import native_storage

    if isinstance(expr, np.generic):
        return True
    if isinstance(expr, Access):
        return isinstance(params.get(expr.array), ArrType)
    if isinstance(expr, SUBSCRIPT_TYPES):
        aggregate = expr.aggregate
        return isinstance(aggregate, VAR_TYPES) and isinstance(
            params.get(aggregate.name), ArrType
        )
    if isinstance(expr, VAR_TYPES):
        sort = params.get(expr.name)
        return (
            sort is not None
            and not isinstance(sort, ArrType)
            and native_storage(sort) is not None
        )
    if isinstance(
        expr,
        ADD_TYPES
        | PRODUCT_TYPES
        | BITWISE_XOR_TYPES
        | LOGICAL_AND_TYPES
        | LOGICAL_OR_TYPES,
    ):
        operands: tuple[Any, ...] = tuple(expr.children)
    elif isinstance(expr, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
        operands = (expr.numerator, expr.denominator)
    elif isinstance(expr, POWER_TYPES):
        operands = (expr.base, expr.exponent)
    elif isinstance(expr, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
        operands = (expr.shiftee, expr.shift)
    elif isinstance(expr, COMPARISON_TYPES):
        operands = (expr.left, expr.right)
    elif isinstance(expr, LOGICAL_NOT_TYPES):
        operands = (expr.child,)
    else:
        return False
    return any(_numpy_valued(operand, params) for operand in operands)


def _python_nots(expr: Any, params: Mapping[str, Any], truth: bool) -> Iterator[Any]:
    """Every ``~`` of a Python bool whose integer the native run computes with."""
    if isinstance(expr, LOGICAL_NOT_TYPES):
        child = expr.child
        if (
            not truth
            and _truth_valued(child, params)
            and not _numpy_valued(child, params)
        ):
            yield expr
        yield from _python_nots(child, params, truth)
    elif isinstance(expr, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
        for child in expr.children:
            yield from _python_nots(child, params, truth)
    elif isinstance(expr, Reduction):
        yield from _python_nots(expr.body, params, False)
    elif isinstance(expr, Access):
        yield from _python_nots(expr.indices, params, False)
    elif isinstance(expr, EXPR_NODE_TYPES):
        for arg in init_args(expr):
            yield from _python_nots(arg, params, False)
    elif isinstance(expr, tuple | list):
        for item in expr:
            yield from _python_nots(item, params, truth)


#: The comparison that is the complement of each, for the fix a message names.
_COMPLEMENT = {">": "<=", ">=": "<", "<": ">=", "<=": ">", "==": "!=", "!=": "=="}


def _refuse_bitwise(
    expr: Any, params: Mapping[str, Any], where: str, truth: bool = False
) -> None:
    """Refuse a connective with an operand that is not a truth value, wherever it is."""
    for node in _connectives(expr):
        operand = _untruthful_operand(node, params)
        if operand is None:
            continue
        shown = _shown(operand)
        raise TraceError(
            f"{_shown(node)} at {where} is a connective, and its operand {shown} "
            "is not a truth value. The trace reads '&', '|' and '~' as 'and', "
            "'or' and 'not', and the compiled kernel computes them so, while "
            "natively they are bitwise on an integer: 2 & 1 is 0 natively and "
            "true compiled, so the two runs would compute different things. Make "
            f"every operand a truth value ({_compared(shown)}), or write a "
            "bitwise operation as the arithmetic it is (k % 2 for k & 1, the "
            "low bit of an integer k)"
        )
    for node in _python_nots(expr, params, truth):
        child = node.child
        complement = "'i <= 0' for '~(i > 0)'"
        if isinstance(child, COMPARISON_TYPES) and child.operator in _COMPLEMENT:
            spelled = (
                f"{_shown(child.left)} {_COMPLEMENT[child.operator]} "
                f"{_shown(child.right)}"
            )
            complement = f"'{spelled}' for '~({_shown(child)})'"
        raise TraceError(
            f"{_shown(node)} at {where} is '~' of a truth value the native run "
            "computes as a Python bool, on which '~' is bitwise: ~True is -2 and "
            "~False is -1, while the trace reads it as 'not' and the compiled "
            "kernel computes 0 or 1, so the two runs would compute different "
            f"things with it. Write the complement as a comparison ({complement}, "
            "and '(i <= 0) | (i >= n)' for '~((i > 0) & (i < n))'), or, in an "
            "if, Python's 'not' for '~'"
        )


#: The bitwise operations, as written. A node is pymbolic's, or lanky's
#: subclass of it, which lanky builds so that a comparison of one is a
#: proposition.
_BITWISE: dict[Any, str] = {
    BITWISE_XOR_TYPES: "^",
    LEFT_SHIFT_TYPES: "<<",
    RIGHT_SHIFT_TYPES: ">>",
}


def _bitwise_symbol(node: Any) -> str:
    """How a bitwise node of :data:`_BITWISE`, or a subclass of one, is written."""
    return next(symbol for kind, symbol in _BITWISE.items() if isinstance(node, kind))


#: The width the compiled run shifts a Python int in: a loop variable, a size
#: or a literal is computed in 64 bits there (:mod:`loopty.ir.promotion`).
_SHIFT_WIDTH = 64


def _all_kinds(native: Any, kinds: str) -> bool:
    """Whether every sample of a native type is a numpy or Python value of ``kinds``."""
    if not native:
        return False
    return all(np.asarray(sample).dtype.kind in kinds for sample in native)


def _numpy_integer(native: Any) -> bool:
    """Whether some sample of a native type is a numpy integer or bool."""
    return bool(native) and any(
        isinstance(sample, np.integer | np.bool_) for sample in native
    )


def _refuse_arithmetic_nodes(expr: Any, promotion: Any, where: str) -> None:
    """Check every node of ``expr`` for native/compiled arithmetic mismatches."""
    differences: set[int] = set()
    for node in _nodes(expr):
        if isinstance(node, ADD_TYPES):
            _refuse_truth_sum(node, promotion, where)
            _refuse_subtracted_truth(node, where)
            differences.update(
                id(child)
                for position, child in enumerate(node.children)
                if subtracted(node, position)
            )
        elif isinstance(node, PRODUCT_TYPES):
            if id(node) not in differences:
                _refuse_truth_negation(node, promotion, where)
        elif isinstance(node, POWER_TYPES):
            _refuse_negative_power(node, promotion, where)
        elif isinstance(node, tuple(_BITWISE)):
            _refuse_bitwise_of_reals(node, promotion, where)
            _refuse_bitwise_of_mixed_signs(node, promotion, where)
            _refuse_python_shift(node, promotion, where)
        elif isinstance(node, FLOORDIV_TYPES | REMAINDER_TYPES):
            _refuse_complex_division(node, promotion, where)
            _refuse_division_by_zero(node, promotion, where)
        elif isinstance(node, QUOTIENT_TYPES):
            _refuse_division_by_zero(node, promotion, where)
        elif isinstance(node, CALL_TYPES):
            _refuse_math_domain(node, promotion, where)
            _refuse_cast_sorts(node, promotion, where)
            _refuse_integer_power_sorts(node, promotion, where)
            refuse_library_operands(node, promotion, where)
        _refuse_unheld_literal(node, promotion, where)


def _refuse_math_domain(node: prim.Call, promotion: Any, where: str) -> None:
    """Refuse a function of :mod:`loopty.math` numpy computes in half precision."""
    from loopty.ir.promotion import MATH_FUNCTIONS, _one_dtype
    from loopty.math import _PUBLIC_NAME

    function = node.function
    if not isinstance(function, VAR_TYPES) or function.name not in MATH_FUNCTIONS:
        return
    if len(node.parameters) not in (1, 2):
        return
    name = _PUBLIC_NAME.get(function.name, function.name)
    operand_types = [_one_dtype(promotion.types(p)[0]) for p in node.parameters]
    operands = [_written(p) for p in node.parameters]
    shown = f"{name}({', '.join(operands)})"
    if function.name in (
        "bit_and",
        "bit_or",
        "bit_xor",
        "lshift",
        "rshift",
        "popcount",
        "popcount32",
        "popcount64",
        "clz",
        "clz32",
        "clz64",
        "from_bf16",
    ):
        for operand, param, dtype in zip(
            operands, node.parameters, operand_types, strict=True
        ):
            _, compiled = promotion.types(param)
            effective = dtype if dtype is not None else compiled
            if effective is not None and effective.kind not in "iu":
                raise TraceError(
                    f"{shown} at {where}: loopty.math.{name} requires integer "
                    f"operands, not {effective} ({operand})"
                )
        if function.name in ("bit_and", "bit_or", "bit_xor", "lshift", "rshift"):
            samples = [
                sample
                for param in node.parameters
                for sample in promotion.types(param)[0] or ()
                if isinstance(sample, np.integer)
            ]
            unsigned64 = [
                sample
                for sample in samples
                if isinstance(sample, np.unsignedinteger)
                and sample.dtype.itemsize == 8
            ]
            signed = [
                sample for sample in samples if isinstance(sample, np.signedinteger)
            ]
            if unsigned64 and signed:
                raise TraceError(
                    f"{shown} at {where}: loopty.math.{name} mixes uint64 and "
                    f"signed integer ({signed[0].dtype}); give both operands one sign"
                )
        if function.name in ("lshift", "rshift") and len(node.parameters) == 2:
            shiftee, shift = node.parameters
            if isinstance(shift, int) and not isinstance(shift, bool):
                past = function.name == "lshift" and shift >= _SHIFT_WIDTH
                if shift < 0 or past:
                    native_shiftee = promotion.types(shiftee)[0]
                    if native_shiftee and not _numpy_integer(native_shiftee):
                        raise TraceError(
                            f"{shown} at {where}: shift of a Python int by {shift} "
                            "differs between Python and fixed-width 64-bit compiled "
                            "integers"
                        )
        return
    if function.name in ("floor", "ceil", "rint", "atan2"):
        for operand, dtype in zip(operands, operand_types, strict=True):
            if dtype is not None and dtype.kind == "c":
                raise TraceError(
                    f"{shown} at {where}: numpy.{name} requires real operands; "
                    f"write real({operand}) to use its real part"
                )
    if function.name in ("erf", "erfc", "exp1"):
        for operand, dtype in zip(operands, operand_types, strict=True):
            if dtype is not None and dtype.kind == "c":
                raise TraceError(
                    f"{shown} at {where}: loopty.math.{name} takes a real operand, "
                    f"as the C library's does; write {name}(real({operand})) to "
                    "use its real part"
                )
    if function.name == "exp2":
        for operand, dtype in zip(operands, operand_types, strict=True):
            if dtype is not None and dtype.kind == "c":
                raise TraceError(
                    f"{shown} at {where}: loopty.math.exp2 takes a real operand, "
                    "since neither C nor OpenCL has a complex exp2; write "
                    f"exp({operand} * log(2.0)) for two to a complex power, or "
                    f"exp2(real({operand})) for its real part"
                )
    if function.name == "pow" and len(node.parameters) == 2:
        from lanky.ir import Power

        _refuse_negative_power(Power(*node.parameters), promotion, where)
    result = _one_dtype(promotion.types(node)[0])
    if result is None or result.kind != "f" or result.itemsize > 2:
        return
    scaled = [
        f"1.0 * ({s})" if isinstance(p, ADD_TYPES) else f"1.0 * {s}"
        for s, p in zip(operands, node.parameters, strict=True)
    ]
    types = " and ".join(_a(dtype) for dtype in operand_types)
    raise TraceError(
        f"{shown} at {where} is a {result} natively, the type numpy computes it "
        f"in for {types}, and the compiled kernel has no {result}; "
        f"write {name}({', '.join(scaled)}) for a double"
    )


def _refuse_cast_sorts(node: prim.Call, promotion: Any, where: str) -> None:
    """Refuse casting complex operands to non-complex dtypes in :func:`cast`."""
    from loopty.ir.promotion import _one_dtype

    target = _conversion_dtype(node)
    if target is None or target.kind == "c":
        return
    operand = node.parameters[0]
    operand_dtype = _one_dtype(promotion.types(operand)[0])
    if operand_dtype is not None and operand_dtype.kind == "c":
        written = _written(operand)
        raise TraceError(
            f"cast({written}, {target}) at {where}: cannot cast complex operand "
            f"to {target}; write cast(real({written}), np.{target.name})"
        )


def _refuse_integer_power_sorts(node: prim.Call, promotion: Any, where: str) -> None:
    """Refuse ``ipow(x, n)`` of a base that is not real or a power not an integer."""
    from loopty.ir.promotion import _one_dtype

    function = node.function
    if not isinstance(function, VAR_TYPES) or function.name != "ipow":
        return
    if len(node.parameters) != 2:
        return
    base, power = node.parameters
    shown = f"ipow({_written(base)}, {_written(power)})"
    base_type = _one_dtype(promotion.types(base)[0])
    if base_type is not None and base_type.kind != "f":
        raise TraceError(
            f"{shown} at {where}: loopty.math.ipow takes a real base of a "
            f"floating type, and {_written(base)} is {_a(base_type)}; for an "
            "integer or a complex number, write x ** n"
        )
    power_type = _one_dtype(promotion.types(power)[0])
    if power_type is not None and power_type.kind not in "iu":
        raise TraceError(
            f"{shown} at {where}: loopty.math.ipow takes an integer power, and "
            f"{_written(power)} is {_a(power_type)}; x ** n is the power of a "
            "real exponent"
        )


def _a(dtype: Any) -> str:
    """``an int8``, ``a truth value``: a dtype as a sentence names one."""
    if dtype is None:
        return "its operand"
    if dtype.kind == "b":
        return "a truth value"
    name = str(dtype)
    return f"an {name}" if name[0] in "aeiou" else f"a {name}"


def _negated(expr: Any) -> Any:
    """``t`` of ``-1 * t``, which pymbolic builds ``-t`` as; ``None`` otherwise."""
    if (
        isinstance(expr, PRODUCT_TYPES)
        and not isinstance(expr, ExplicitProduct)
        and len(expr.children) == 2
    ):
        sign, operand = expr.children
        if isinstance(sign, int) and not isinstance(sign, bool) and sign == -1:
            return operand
    return None


def _refuse_truth_sum(node: prim.Sum, promotion: Any, where: str) -> None:
    """Refuse a sum numpy computes as ``or``, or a difference numpy refuses."""
    accumulated = promotion.types(node.children[0])[0]
    for position, step in enumerate(promotion.steps(node)):
        left, right = node.children[position], node.children[position + 1]
        subtrahend = _negated(right) if subtracted(node, position + 1) else None
        if subtrahend is not None:
            other = promotion.types(subtrahend)[0]
            if (
                _all_kinds(accumulated, "b")
                and _all_kinds(other, "b")
                and (_numpy_integer(accumulated) or _numpy_integer(other))
            ):
                a, b = _shown(left), _shown(subtrahend)
                raise TraceError(
                    f"{_written(node)} at {where} subtracts truth values: natively "
                    f"{a} and {b} are bools, and numpy refuses '-' of two bools "
                    "('numpy boolean subtract, the `-` operator, is not "
                    "supported'), while the compiled kernel subtracts them as the "
                    "integers 0 and 1, so the compiled run would compute a value "
                    f"where the native one has none. Write '{a} ^ {b}' for "
                    f"'xor', or '1 * {a} - {b}' for a difference"
                )
        accumulated = step.native
        if not _all_kinds(step.native, "b"):
            continue
        a, b = _shown(left), _shown(right)
        raise TraceError(
            f"{_written(node)} at {where} adds truth values: natively {a} and {b} "
            "are bools, and numpy's '+' of two bools is 'or', so True + True is "
            "True, while the compiled kernel adds them as the integers 0 and 1 "
            "and makes 2, so the two runs would compute different things. Write "
            f"'{a} | {b}' for 'or', or '1 * {a} + {b}' for a count"
        )


def _refuse_subtracted_truth(node: prim.Sum, where: str) -> None:
    """Refuse a truth value a difference subtracts, ``k[i] - True``."""
    last = len(node.children) - 1
    if not subtracted(node, last):
        return
    value = _negated(node.children[last])
    if not isinstance(value, bool | np.bool_):
        return
    left = _written(node.children[0])
    raise TraceError(
        f"{_written(node)} at {where} subtracts the truth value {value}, which "
        "numpy subtracts as the integer it is, and which pymbolic, whose nodes "
        "a kernel's terms are, takes as no operand of arithmetic, so the "
        f"compiled kernel cannot be built. Write the integer, '{left} - "
        f"{int(value)}', which both runs compute as numpy does"
    )


def _refuse_truth_negation(node: prim.Product, promotion: Any, where: str) -> None:
    """Refuse ``-b[i]`` of a numpy truth value; see :func:`_refuse_arithmetic`."""
    negated = _negated(node)
    if negated is None:
        return
    native = promotion.types(negated)[0]
    if not (_all_kinds(native, "b") and _numpy_integer(native)):
        return
    shown = _shown(negated)
    raise TraceError(
        f"{_shown(node)} at {where} negates a truth value: natively {shown} is "
        "a bool, and numpy refuses '-' of a bool ('The numpy boolean negative, "
        "the `-` operator, is not supported'), while the compiled kernel "
        "negates it as the integer 0 or 1, so the compiled run would compute a "
        f"value where the native one has none. Write '~{shown}' for 'not', "
        f"or '-(1 * {shown})' for the integer"
    )


def _refuse_bitwise_of_mixed_signs(node: Any, promotion: Any, where: str) -> None:
    """Refuse ``^``, ``<<`` or ``>>`` of a ``uint64`` and a signed integer."""
    if isinstance(node, BITWISE_XOR_TYPES):
        operands: tuple[Any, ...] = tuple(node.children)
    else:
        operands = (node.shiftee, node.shift)
    samples = [
        sample
        for operand in operands
        for sample in promotion.types(operand)[0] or ()
        if isinstance(sample, np.integer)
    ]
    unsigned = [
        sample
        for sample in samples
        if isinstance(sample, np.unsignedinteger) and sample.dtype.itemsize == 8
    ]
    signed = [sample for sample in samples if isinstance(sample, np.signedinteger)]
    if not unsigned or not signed:
        return
    symbol = _bitwise_symbol(node)
    raise TraceError(
        f"{_shown(node)} at {where} is '{symbol}' of a uint64 and a signed "
        f"integer ({signed[0].dtype}). numpy computes such a pair in double, "
        f"the one type that holds both, and has no bitwise '{symbol}' there, so "
        "it refuses it at every point, while the compiled kernel computes it "
        "in uint64. Give both operands one sign: an array of np.uint64, or of "
        "Int, Nat or np.int64"
    )


def _refuse_unheld_literal(node: Any, promotion: Any, where: str) -> None:
    """Refuse an integer literal beside a numpy integer that does not hold it."""
    from loopty.ir.promotion import _literal_of, _untyped

    if isinstance(node, ADD_TYPES | PRODUCT_TYPES | BITWISE_XOR_TYPES):
        operands: tuple[Any, ...] = tuple(node.children)
    elif isinstance(node, POWER_TYPES):
        operands = (node.base, node.exponent)
    elif isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
        operands = (node.shiftee, node.shift)
    elif isinstance(node, FLOORDIV_TYPES | REMAINDER_TYPES):
        operands = (node.numerator, node.denominator)
    else:
        return
    if _negated(node) is not None:
        return
    accumulated = promotion.types(operands[0])[0]
    steps = promotion.steps(node)
    for position, operand in enumerate(operands[1:], start=1):
        checks = [(_literal_of(operand), accumulated, False)]
        if position == 1:
            checks.append(
                (_literal_of(operands[0]), promotion.types(operand)[0], True)
            )
        for literal, beside, first in checks:
            if literal is None or isinstance(literal, np.generic) or _untyped(literal):
                continue
            # pymbolic builds u - 1 as u + -1: a difference subtracts the
            # negation of the literal it holds, and any other sum adds the
            # literal as the body wrote it (#151).
            minus = not first and subtracted(node, position)
            value = -int(literal) if minus else int(literal)
            unheld = _unheld(value, beside)
            if unheld is None:
                continue
            other = ""
            if (
                isinstance(node, ADD_TYPES)
                and not first
                and not minus
                and value < 0
                and _unheld(-value, beside) is None
            ):
                # u[i] + -1, whose difference numpy computes in u's type.
                left = _written(node.children[0])
                if isinstance(node.children[0], ADD_TYPES):
                    left = f"({left})"
                other = (
                    f", or subtract it, '{left} - {-value}', which numpy "
                    f"computes in {unheld}"
                )
            article = "an" if unheld.name.startswith("int") else "a"
            double = " (in double beside a uint64)" if unheld == np.uint64 else ""
            words = f"Python integer {value} out of bounds for {unheld}"
            fix = (
                f"Write the literal as a numpy integer, np.int64({value}), with "
                f"which numpy computes in a type that holds both{double}, as "
                "the compiled run does too"
            )
            if not -(2**63) <= value < 2**63:
                # Past int64, which no np.int64 holds either: numpy's own
                # words are C's, and a real holds it.
                words = "Python int too large to convert to C long"
                fix = (
                    f"Write the literal as a real, {_real_spelling(value)}, "
                    "with which both runs compute alike"
                )
            raise TraceError(
                f"{_written(node)} at {where} computes the integer {value} with "
                f"{article} {unheld} value, whose type does not hold it: numpy "
                f"refuses it at every point ('{words}', NEP 50), while the "
                "compiled kernel computes it in C's type, so the compiled run "
                f"would compute a value where the native one has none. {fix}"
                f"{other}"
            )
        if position - 1 < len(steps):
            accumulated = steps[position - 1].native


def _unheld(value: int, native: Any) -> np.dtype | None:
    """The dtype of a numpy integer sample of ``native`` not holding ``value``."""
    for sample in native or ():
        dtype = None
        if isinstance(sample, np.integer):
            dtype = sample.dtype
        elif isinstance(sample, np.bool_):
            dtype = np.dtype(np.int64)
        if dtype is not None:
            info = np.iinfo(dtype)
            if not int(info.min) <= value <= int(info.max):
                return dtype
    return None


def _real_spelling(value: int) -> str:
    """An integer as the real a body writes it, ``2.0 ** 63`` or ``1e+19``."""
    exponent = abs(value).bit_length() - 1
    if abs(value) == 2**exponent:
        return f"{'-' if value < 0 else ''}2.0 ** {exponent}"
    return repr(float(value))


def _refuse_unheld_store(array: SymArr, value: Any, where: str) -> None:
    """Refuse a literal stored into an integer array whose type does not hold it."""
    from loopty.ir.contract import native_storage

    if not isinstance(value, int) or isinstance(value, bool):
        return
    if array.tracer.path_guard() is not None:
        return
    stored = native_storage(array.type.dtype)
    if stored is None or stored.kind not in "iu":
        return
    info = np.iinfo(stored)
    if info.min <= value <= info.max:
        return
    raise TraceError(
        f"the store of {value} into {array.name} at {where} stores a Python int "
        f"into an array of {stored}, whose type does not hold it: numpy "
        f"refuses it at every point ('Python integer {value} out of bounds for "
        f"{stored}'), while the compiled kernel converts it as C does and "
        "wraps round, so the compiled run would store a value where the native "
        f"one has none. Give {array.name} a type that holds it, as an array of "
        f"Int, or store a value inside {stored}"
    )


def _untyped_literals_in(expr: Any, promotion: Any) -> Iterator[int]:
    """Yield integer literals past 64 bits that no step writes in a type (#140)."""
    from loopty.ir.promotion import _untyped

    def operands(node: Any) -> tuple[Any, ...] | None:
        if isinstance(node, ADD_TYPES | PRODUCT_TYPES | BITWISE_XOR_TYPES):
            return tuple(node.children)
        if isinstance(node, POWER_TYPES):
            return (node.base, node.exponent)
        if isinstance(node, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
            return (node.shiftee, node.shift)
        if isinstance(node, QUOTIENT_TYPES | FLOORDIV_TYPES | REMAINDER_TYPES):
            return (node.numerator, node.denominator)
        if isinstance(node, COMPARISON_TYPES):
            return (node.left, node.right)
        if (
            isinstance(node, CALL_TYPES)
            and isinstance(node.function, VAR_TYPES)
            and node.function.name
            in ("bit_and", "bit_or", "bit_xor", "lshift", "rshift")
            and len(node.parameters) == 2
        ):
            return tuple(node.parameters)
        return None

    def converted(node: Any, position: int) -> bool:
        if promotion.subtracts_minimum_int64(node, position):
            return True
        steps = promotion.steps(node)
        if not steps:
            return False
        if position == 0:
            return steps[0].left is not None
        return steps[position - 1].right is not None

    def visit(node: Any) -> Iterator[int]:
        if _untyped(node):
            yield node
        children = operands(node)
        if children is not None:
            for position, child in enumerate(children):
                if _untyped(child):
                    if not converted(node, position):
                        yield child
                else:
                    yield from visit(child)
            return
        if isinstance(node, Reduction):
            yield from visit(node.body)
        elif isinstance(node, Access):
            yield from visit(tuple(node.indices))
        elif isinstance(node, EXPR_NODE_TYPES):
            for arg in init_args(node):
                yield from visit(arg)
        elif isinstance(node, tuple | list):
            for item in node:
                yield from visit(item)

    yield from visit(expr)


def _refuse_negative_power(node: prim.Power, promotion: Any, where: str) -> None:
    """Refuse an integer to a negative power; see :func:`_refuse_arithmetic`."""
    exponent = node.exponent
    if not isinstance(exponent, int | np.integer) or isinstance(exponent, bool):
        return
    if exponent >= 0 or not _numpy_integer(promotion.types(node.base)[0]):
        return
    base = _shown(node.base)
    if not isinstance(node.base, VAR_TYPES | SUBSCRIPT_TYPES | Access):
        base = f"({base})"
    power = base if exponent == -1 else f"{base} ** {-exponent}"
    raise TraceError(
        f"{_shown(node)} at {where} raises an integer to a negative power. "
        "Natively numpy refuses it at every point ('Integers to negative "
        "integer powers are not allowed'), and compiled loopy's integer power "
        "inverts the base into an integer, which is 0 for every base but 1 and "
        f"-1, so the compiled run would compute a value where the native one "
        f"has none. Write '1 / {power}', a real, which both runs compute alike"
    )


def _refuse_bitwise_of_reals(node: Any, promotion: Any, where: str) -> None:
    """Refuse ``^``, ``<<`` or ``>>`` of a real; see :func:`_refuse_arithmetic`."""
    if isinstance(node, BITWISE_XOR_TYPES):
        operands: tuple[Any, ...] = tuple(node.children)
    else:
        operands = (node.shiftee, node.shift)
    symbol = _bitwise_symbol(node)
    for operand in operands:
        native, compiled = promotion.types(operand)
        real = _all_kinds(native, "fc") if native else None
        if real is None:
            real = compiled is not None and compiled.kind in "fc"
        if not real:
            continue
        raise TraceError(
            f"{_shown(node)} at {where} is '{symbol}' of {_shown(operand)}, which "
            f"is not an integer. '^', '<<' and '>>' are defined on integers and "
            "truth values only: numpy refuses them on a real natively, and C "
            "has no such operation on one. Compute them on integers, an "
            "array of Nat, Int or Fin[m], or write the arithmetic a shift "
            "stands for (k * 4 for k << 2, k // 2 for k >> 1)"
        )


def _refuse_python_shift(node: Any, promotion: Any, where: str) -> None:
    """Refuse a shift of a Python int that Python computes and C cannot."""
    if isinstance(node, BITWISE_XOR_TYPES):
        return
    shift = node.shift
    if not isinstance(shift, int) or isinstance(shift, bool):
        return
    past = isinstance(node, LEFT_SHIFT_TYPES) and shift >= _SHIFT_WIDTH
    if shift >= 0 and not past:
        return
    native = promotion.types(node.shiftee)[0]
    if not native or _numpy_integer(native):
        return
    symbol = _bitwise_symbol(node)
    opposite = ">>" if symbol == "<<" else "<<"
    shiftee = _shown(node.shiftee)
    if not isinstance(node.shiftee, VAR_TYPES):
        shiftee = f"({shiftee})"
    if past:
        raise TraceError(
            f"{_shown(node)} at {where} shifts past 64 bits. Natively "
            f"{_shown(node.shiftee)} is a Python int, which Python shifts "
            f"exactly, to {shiftee} * 2**{shift}, while the compiled kernel "
            "computes it in 64 bits, where every bit is shifted out, to 0 as "
            "numpy shifts an integer past its width, so the two runs would "
            f"compute different things. Write '{shiftee} * 2.0 ** {shift}' for "
            "the real it stands for"
        )
    raise TraceError(
        f"{_shown(node)} at {where} shifts by a negative amount. Natively "
        f"{_shown(node.shiftee)} is a Python int, and Python refuses a negative "
        "shift count ('negative shift count'), while the compiled kernel "
        "shifts it as numpy shifts an integer by a negative amount, to 0 or -1, "
        "so the compiled run would compute a value where the native one has "
        f"none. Write '{shiftee} {opposite} {-shift}' to shift the other way"
    )


def _refuse_division_by_zero(node: Any, promotion: Any, where: str) -> None:
    """Refuse a Python number divided by a literal zero."""
    divisor = node.denominator
    if not isinstance(divisor, int | float | complex):
        return
    if isinstance(divisor, np.generic):
        return
    if divisor != 0:
        return
    native = promotion.types(node.numerator)[0]
    if not native or any(isinstance(sample, np.generic) for sample in native):
        return
    if isinstance(node, FLOORDIV_TYPES):
        symbol = "//"
    elif isinstance(node, REMAINDER_TYPES):
        symbol = "%"
    else:
        symbol = "/"
    raise TraceError(
        f"{_shown(node)} at {where} divides by zero. Natively "
        f"{_shown(node.numerator)} is a Python number, and Python refuses "
        f"'{symbol}' by zero (ZeroDivisionError), while the compiled kernel "
        "computes what numpy computes for a numpy number divided by zero, 0, "
        "inf or nan, so the compiled run would compute a value where the "
        "native one has none. Divide by a value that is not zero"
    )


def _refuse_complex_division(node: Any, promotion: Any, where: str) -> None:
    """Refuse ``//`` or ``%`` of a complex value; see :func:`_refuse_arithmetic`."""
    symbol = "//" if isinstance(node, FLOORDIV_TYPES) else "%"
    for operand in (node.numerator, node.denominator):
        native, compiled = promotion.types(operand)
        if native:
            complex_ = any(np.asarray(sample).dtype.kind == "c" for sample in native)
        else:
            complex_ = compiled is not None and compiled.kind == "c"
        if not complex_:
            continue
        raise TraceError(
            f"{_shown(node)} at {where} is '{symbol}' of {_shown(operand)}, which "
            "is complex. numpy refuses '//' and '%' of a complex number natively, "
            "and C has no such operation on one. Compute them on the real and "
            "imaginary parts, which are reals"
        )


def _compared(shown: str) -> str:
    """``u[i] != 0``: the comparison that makes a number a truth value, as written."""
    simple = not any(mark in shown for mark in " +-*/%<>=&|~^(")
    return f"{shown} != 0" if simple else f"({shown}) != 0"
