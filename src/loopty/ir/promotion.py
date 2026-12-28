"""The type each operation of a term computes in, natively and compiled."""

from __future__ import annotations

import dataclasses
import functools
import operator
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pymbolic.primitives as prim
from lanky.ir import (
    Abs,
    Add,
    BitwiseXor,
    Call,
    Comparison,
    Extremum,
    FloorDiv,
    LeftShift,
    Power,
    Product,
    Quotient,
    Remainder,
    RightShift,
)

from loopty.ir.contract import (
    CONVERSIONS,
    array_storage,
    compiled_storage,
    native_storage,
)
from loopty.ir.description import fast_init_args as init_args
from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_AND_TYPES,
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
    BitwiseAnd,
    BitwiseNot,
    BitwiseOr,
    Select,
)
from loopty.ir.library import library_types
from loopty.ir.quiet import ignored_warnings
from loopty.ir.term import Access, ArrType, ExplicitProduct, Reduction, Term, subtracted
from loopty.math import FUNCTIONS as _MATH

__all__ = ["MAX_CHOICES", "Promotion", "Step"]

#: How many formulas one operation on chosen values is written as, at the most.
MAX_CHOICES = 64

#: What the native type of an expression is: one sample value of each type the
Native = tuple[Any, ...] | None

#: The operator of each arithmetic node, applied to samples.
_ARITHMETIC: dict[type, Callable[[Any, Any], Any]] = {
    Add: operator.add,
    Product: operator.mul,
    Quotient: operator.truediv,
    FloorDiv: operator.floordiv,
    Remainder: operator.mod,
    Power: operator.pow,
    BitwiseAnd: operator.and_,
    BitwiseOr: operator.or_,
    BitwiseXor: operator.xor,
    LeftShift: operator.lshift,
    RightShift: operator.rshift,
    prim.Sum: operator.add,
    prim.Product: operator.mul,
    prim.Quotient: operator.truediv,
    prim.FloorDiv: operator.floordiv,
    prim.Remainder: operator.mod,
    prim.Power: operator.pow,
    prim.BitwiseAnd: operator.and_,
    prim.BitwiseOr: operator.or_,
    prim.BitwiseXor: operator.xor,
    prim.LeftShift: operator.lshift,
    prim.RightShift: operator.rshift,
}

#: Binary bitwise math calls planned with the exact same integer promotion
_BITWISE_CALLS: dict[str, tuple[Callable[[Any, Any], Any], str, bool]] = {
    "bit_and": (operator.and_, "bounded", False),
    "bit_or": (operator.or_, "bounded", False),
    "bit_xor": (operator.xor, "bounded", False),
    "lshift": (operator.lshift, "growing", True),
    "rshift": (operator.rshift, "bounded", True),
}


#: The operations a choice between two values can be taken outside of.
_OPERATIONS_ON_CHOICES = (
    *_ARITHMETIC,
    Comparison,
    Call,
    BitwiseNot,
    prim.Comparison,
    prim.Call,
    prim.BitwiseNot,
    Abs,
)


@dataclass(frozen=True)
class Step:
    """One binary operation of a term, as the lowering has to write it."""

    left: np.dtype | None
    right: np.dtype | None
    native: Native
    compiled: np.dtype | None
    result: np.dtype | None = None
    sign: int | None = None

    @property
    def converts(self) -> bool:
        """Whether the step converts an operand or the result, or compares a sign."""
        return (
            self.left is not None
            or self.right is not None
            or self.result is not None
            or self.sign is not None
        )


def _kind(value: Any) -> tuple[np.dtype, bool] | None:
    """The dtype of a value and whether it is weak (a Python number)."""
    if isinstance(value, np.generic):
        return value.dtype, False
    if isinstance(value, bool):
        return np.dtype(np.bool_), True
    if isinstance(value, int):
        return np.dtype(np.int64), True
    if isinstance(value, float):
        return np.dtype(np.float64), True
    if isinstance(value, complex):
        return np.dtype(np.complex128), True
    return None


def _sample(dtype: np.dtype, weak: bool) -> Any:
    """A value of a type: one, as a Python number when weak."""
    if weak:
        return {"b": True, "i": 1, "u": 1, "f": 1.0, "c": 1.0 + 0j}[dtype.kind]
    return dtype.type(1)


def _apply(function: Callable[..., Any], *operands: Native) -> Native:
    """The native types of ``function`` of operands of the given native types."""
    if any(samples is None for samples in operands):
        return None
    combinations: list[tuple[Any, ...]] = [()]
    for samples in operands:
        assert samples is not None
        combinations = [(*done, sample) for done in combinations for sample in samples]
    out: list[Any] = []
    kinds: list[tuple[np.dtype, bool]] = []
    with ignored_warnings(), np.errstate(all="ignore"):
        for arguments in combinations:
            try:
                value = function(*arguments)
            except Exception:  # noqa: BLE001 - numpy refuses the operation
                return None
            kind = _kind(value)
            if kind is None:
                return None
            if kind not in kinds:
                kinds.append(kind)
                out.append(_sample(*kind))
    return tuple(out)


def _operands(expr: Any) -> tuple[Any, ...]:
    """The operands of an arithmetic node, in the order both runs take them."""
    if isinstance(
        expr,
        ADD_TYPES
        | PRODUCT_TYPES
        | BITWISE_AND_TYPES
        | BITWISE_OR_TYPES
        | BITWISE_XOR_TYPES,
    ):
        return tuple(expr.children)
    if isinstance(expr, POWER_TYPES):
        return (expr.base, expr.exponent)
    if isinstance(expr, LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES):
        return (expr.shiftee, expr.shift)
    return (expr.numerator, expr.denominator)


def _is_zero(expr: Any) -> bool:
    """Whether ``expr`` is a plain zero, or a product of plain numbers with one."""

    def plain(node: Any) -> bool:
        return isinstance(node, int | float) and not isinstance(node, np.generic)

    if isinstance(expr, PRODUCT_TYPES):
        return any(map(_is_zero, expr.children)) and all(map(plain, expr.children))
    return plain(expr) and expr == 0


def _parts(expr: Any) -> list[Any]:
    """The operands of an operation or a call, without the name of what is called."""
    if isinstance(expr, CALL_TYPES):
        return list(expr.parameters)
    out: list[Any] = []
    for part in init_args(expr):
        out.extend(part if isinstance(part, tuple) else (part,))
    return out


def _with(expr: Any, choice: Any, value: Any) -> Any:
    """``expr`` with ``value`` for ``choice``, wherever it is an operand."""
    if expr is choice:
        return value
    if isinstance(expr, tuple):
        return tuple(_with(part, choice, value) for part in expr)
    if not isinstance(expr, EXPR_NODE_TYPES) or isinstance(
        expr, VAR_TYPES | SUBSCRIPT_TYPES | Reduction
    ):
        return expr
    old = init_args(expr)
    new = tuple(_with(part, choice, value) for part in old)
    if all(a is b for a, b in zip(old, new, strict=True)):
        return expr
    return type(expr)(*new)


def closed_constant(expr: Any) -> bool:
    """Whether ``expr`` calls :mod:`loopty.math` of numbers alone, all the way down."""
    if not isinstance(expr, CALL_TYPES):
        return False

    def closed(node: Any) -> bool:
        if isinstance(node, bool | np.bool_):
            return False
        if isinstance(node, int | float):
            return True
        if isinstance(node, CALL_TYPES):
            return (
                isinstance(node.function, VAR_TYPES)
                and node.function.name in _MATH
                and all(closed(parameter) for parameter in node.parameters)
            )
        if isinstance(node, ADD_TYPES | PRODUCT_TYPES):
            return all(closed(child) for child in node.children)
        if isinstance(node, QUOTIENT_TYPES):
            return closed(node.numerator) and closed(node.denominator)
        return False

    return closed(expr)


def _one_dtype(native: Native) -> np.dtype | None:
    """The dtype of a native type, when every sample of it has the same one."""
    if not native:
        return None
    dtypes = {_kind(sample)[0] for sample in native}  # type: ignore[index]
    return dtypes.pop() if len(dtypes) == 1 else None


def _mixed(native: Native) -> bool:
    """Whether a value has one dtype for one choice in it and one for another."""
    return bool(native) and len({_kind(sample)[0] for sample in native}) > 1  # type: ignore


class _TooManyChoices(Exception):
    """An operation needs more than :data:`MAX_CHOICES` formulas."""


#: The functions of :mod:`loopty.math`, which the lowering writes in the type
MATH_FUNCTIONS = frozenset(_MATH) - {"ipow"}


def _math_compiled(
    name: str, native: Native, operand: np.dtype | None
) -> np.dtype | None:
    """The type the lowering computes a function of :mod:`loopty.math` in."""
    if operand is None:
        return None
    if operand.kind == "c":
        if name in ("real", "imag"):
            return np.dtype(np.float32 if operand.itemsize <= 8 else np.float64)
        return operand
    one = _one_dtype(native)
    if one is None and name in ("real", "imag", "conj"):
        return operand
    return one


def _precision(dtype: np.dtype) -> int:
    """The width of a floating dtype's real part in bytes, ``0`` for any other."""
    if dtype.kind == "f":
        return dtype.itemsize
    if dtype.kind == "c":
        return dtype.itemsize // 2
    return 0


#: The magnitude from which the integer literals of a sum are not index
_INDEX_LITERAL = 2**30


def _integer_literal(expr: Any) -> bool:
    """Whether ``expr`` is an integer literal, a truth value not counted."""
    return isinstance(expr, int | np.integer) and not isinstance(expr, bool | np.bool_)


def _literal_total(expr: Any) -> int:
    """The magnitude of the integer literals of a sum, the sums in it included."""
    if _integer_literal(expr):
        return abs(int(expr))
    if isinstance(expr, ADD_TYPES):
        return sum(_literal_total(child) for child in expr.children)
    return 0


def _large_literals(expr: Any) -> bool:
    """Whether the integer literals of a sum total :data:`_INDEX_LITERAL` or more."""
    return _literal_total(expr) >= _INDEX_LITERAL


def _negation(expr: Any) -> bool:
    """Whether a product is a negation, ``-i``, which pymbolic builds as ``-1 * i``."""
    return (
        isinstance(expr, PRODUCT_TYPES)
        and not isinstance(expr, ExplicitProduct)
        and len(expr.children) == 2
        and any(_integer_literal(child) and child == -1 for child in expr.children)
    )


def _subtrahend(expr: Any) -> Any:
    """``x`` of ``-1 * x``, which pymbolic builds ``-x`` and ``a - x`` with."""
    if (
        isinstance(expr, PRODUCT_TYPES)
        and not isinstance(expr, ExplicitProduct)
        and len(expr.children) == 2
    ):
        sign, operand = expr.children
        if _integer_literal(sign) and sign == -1:
            return operand
    return None


def _weak_integers(*natives: Native) -> bool:
    """Whether every sample of every native type is a Python int (or bool)."""
    return all(
        native is not None
        and all(
            isinstance(sample, int) and not isinstance(sample, np.generic)
            for sample in native
        )
        for native in natives
    )


def _c_integer(dtype: np.dtype) -> np.dtype:
    """C's integer promotion: a truth value or an integer narrower than ``int``."""
    if dtype.kind in "biu" and dtype.itemsize < 4:
        return np.dtype(np.int32)
    return dtype


def _c_result(left: np.dtype | None, right: np.dtype | None) -> np.dtype | None:
    """The type C computes an operation of two operands of these types in."""
    if left is None or right is None:
        return None
    kinds = {left.kind, right.kind}
    width = max(_precision(left), _precision(right))
    if "c" in kinds:
        return np.dtype(np.complex64 if width <= 4 else np.complex128)
    if "f" in kinds:
        if width <= 2:
            return np.dtype(np.float16)
        return np.dtype(np.float32 if width <= 4 else np.float64)
    left, right = _c_integer(left), _c_integer(right)
    if left == right:
        return left
    if (left.kind == "u") == (right.kind == "u"):
        return left if left.itemsize >= right.itemsize else right
    unsigned, signed = (left, right) if left.kind == "u" else (right, left)
    return unsigned if unsigned.itemsize >= signed.itemsize else signed


def _either(left: np.dtype | None, right: np.dtype | None) -> np.dtype | None:
    """A type that holds a value of either: float64 for an int32 and a float32."""
    found = _c_result(left, right)
    if found is not None and found.kind in "fc" and _precision(found) < 8:
        for dtype in (left, right):
            if dtype is not None and dtype.kind in "iu" and dtype.itemsize >= 4:
                return np.dtype(np.float64 if found.kind == "f" else np.complex128)
    return found


def _loopy_result(left: np.dtype | None, right: np.dtype | None) -> np.dtype | None:
    """The type loopy infers for an operation of two operands of these types."""
    if left is None or right is None:
        return None
    if {left, right} == {np.dtype(np.int32), np.dtype(np.float32)}:
        return np.dtype(np.float32)
    return np.promote_types(left, right)


def _loopy_sum(
    left: np.dtype | None, right: np.dtype | None, literals: tuple[Any, Any]
) -> np.dtype | None:
    """The type loopy infers for a sum or a product of two such operands."""
    for k, literal in enumerate(literals):
        other = (left, right)[1 - k]
        if (
            literal is not None
            and abs(int(literal)) < 1024
            and other is not None
            and other.kind not in "iu"
        ):
            return other
    return _loopy_result(left, right)


#: The integer literals loopy types, as ``int32`` or ``int64``; any other is
_LOOPY_INTEGERS = (-(2**63), 2**63)


def _untyped(literal: Any) -> bool:
    """Whether ``literal`` is a Python int loopy cannot type, past 64 bits."""
    return (
        isinstance(literal, int)
        and not isinstance(literal, bool)
        and not _LOOPY_INTEGERS[0] <= literal < _LOOPY_INTEGERS[1]
    )


def _literal_of(expr: Any) -> Any:
    """``expr`` when it is an integer literal (a truth value is not), else ``None``."""
    return expr if _integer_literal(expr) else None


def _holds(dtype: np.dtype, value: int) -> bool:
    """Whether the numpy dtype ``dtype`` holds the integer ``value``."""
    if dtype.kind in "iu":
        info = np.iinfo(dtype)
        return int(info.min) <= value <= int(info.max)
    if dtype.kind in "fc":
        try:
            float(value)
        except OverflowError:
            return False
        return True
    return False


def _strong_integer(native: Native) -> bool:
    """Whether every sample of a native type is a numpy integer (not a bool)."""
    return bool(native) and all(
        isinstance(sample, np.integer) for sample in native
    )


def _maybe_negative(literal: Any, compiled: np.dtype | None) -> bool:
    """Whether an integer operand may hold a negative value."""
    if literal is not None:
        return int(literal) < 0
    return compiled is not None and compiled.kind == "i"


def _plan(
    left: tuple[Native, np.dtype | None],
    right: tuple[Native, np.dtype | None],
    common: Native,
    native: Native,
    kind: str,
    helper: bool = False,
    literals: tuple[Any, Any] = (None, None),
) -> Step:
    """Which operands to convert so that C computes in numpy's type ``common``."""
    (_, lc), (_, rc) = left, right
    if kind == "comparison":
        return _compared(left, right, common, native, literals)
    result_of = _loopy_result if helper else _c_result
    target = _one_dtype(common)
    big = tuple(_untyped(literal) for literal in literals)
    if any(big):
        return _beyond(left, right, native, target, literals, big, result_of)
    compiled = result_of(lc, rc)
    if target is None or compiled is None:
        return Step(None, None, native, compiled)
    if target.kind in "iu":
        return _widened(left, right, native, compiled, target, kind, helper, literals)
    if target.kind not in "fc":
        return Step(None, None, native, compiled)
    if kind == "power":
        if target.kind != "f":
            return Step(None, None, native, compiled)
        to_left = target if lc != target else None
        to_right = target if rc != target else None
        result = target if to_left or to_right else compiled
        return Step(to_left, to_right, native, result)
    if compiled == target:
        return Step(None, None, native, compiled)
    assert lc is not None and rc is not None
    precision = _precision(target)
    to_left = target if lc.kind in "fc" and _precision(lc) != precision else None
    to_right = target if rc.kind in "fc" and _precision(rc) != precision else None
    after = result_of(to_left or lc, to_right or rc)
    if after != target:
        to_left = target
        if result_of(target, to_right or rc) != target:
            # An integer beside a float32 that numpy keeps weak, a loop
            to_right = target
    return Step(to_left, to_right, native, target)


def _single_quotient(step: Step, literals: tuple[Any, Any]) -> Step:
    """``1 / x`` of a float32 with its integer written as one.

    loopy writes the integer in the type the quotient is stored in, and a double
    there makes C divide in double.
    """
    single = np.dtype(np.float32)
    if step.converts or step.compiled != single or _one_dtype(step.native) != single:
        return step
    left, right = (None if each is None else single for each in literals)
    return dataclasses.replace(step, left=left, right=right)


def _beyond(
    left: tuple[Native, np.dtype | None],
    right: tuple[Native, np.dtype | None],
    native: Native,
    target: np.dtype | None,
    literals: tuple[Any, Any],
    big: tuple[bool, ...],
    result_of: Callable[[Any, Any], np.dtype | None],
) -> Step:
    """The plan for an operation with an integer literal loopy cannot type (#140)."""
    if target is None or not all(
        _holds(target, int(literal))
        for literal, beyond in zip(literals, big, strict=True)
        if beyond
    ):
        return Step(None, None, native, None)
    (_, lc), (_, rc) = left, right
    to_left = target if big[0] else None
    to_right = target if big[1] else None
    if result_of(to_left or lc, to_right or rc) != target:
        to_left = target if lc != target else to_left
        to_right = target if rc != target else to_right
    return Step(to_left, to_right, native, target)


def _widened(
    left: tuple[Native, np.dtype | None],
    right: tuple[Native, np.dtype | None],
    native: Native,
    compiled: np.dtype,
    target: np.dtype,
    kind: str,
    helper: bool,
    literals: tuple[Any, Any],
) -> Step:
    """The plan for an operation numpy computes in the integer dtype ``target``."""
    (left_native, lc), (right_native, rc) = left, right
    if compiled.kind not in "biu":
        to_left = target if lc != target else None
        to_right = target if rc != target else None
        return Step(to_left, to_right, native, target)
    assert lc is not None and rc is not None
    if _strong_integer(native):
        step = _strong(left, right, native, compiled, target, kind, helper, literals)
        if step is not None:
            return step
    narrower = compiled.itemsize < target.itemsize
    if not narrower or kind == "bounded":
        return Step(None, None, native, compiled)
    if kind == "sum" and _weak_integers(left_native, right_native):
        return Step(None, None, native, compiled)
    to_left = target if lc != target else None
    if kind == "power":
        return Step(to_left, None, native, target)
    to_right = None
    if _c_result(to_left or lc, rc) != target:
        to_right = target
    return Step(to_left, to_right, native, target)


def _strong(
    left: tuple[Native, np.dtype],
    right: tuple[Native, np.dtype],
    native: Native,
    compiled: np.dtype,
    target: np.dtype,
    kind: str,
    helper: bool,
    literals: tuple[Any, Any],
) -> Step | None:
    """The plan for an operation numpy computes in the numpy integer ``target``."""
    (_, lc), (_, rc) = left, right
    if helper:
        loopy = compiled
    elif kind in ("sum", "growing"):
        loopy = _loopy_sum(lc, rc, literals)
    else:
        loopy = _loopy_result(lc, rc)
    if compiled == target and loopy == target:
        return None
    signed_round = (
        not helper
        and compiled.kind == "u"
        and any(
            dtype.kind == "i" and _strong_integer(operand)
            for operand, dtype in (left, right)
        )
    )
    if compiled.kind == target.kind and compiled.itemsize <= target.itemsize:
        if loopy == compiled and not signed_round:
            return None
    narrow = target.itemsize < 4
    if narrow or kind == "power":
        return Step(None, None, native, target, result=target)
    convertible = all(
        literal is None or _holds(target, int(literal)) for literal in literals
    )
    if not convertible:
        return Step(None, None, native, target, result=target)
    to_left = target if lc != target else None
    to_right = target if rc != target else None
    return Step(to_left, to_right, native, target)


def _compared(
    left: tuple[Native, np.dtype | None],
    right: tuple[Native, np.dtype | None],
    common: Native,
    native: Native,
    literals: tuple[Any, Any],
) -> Step:
    """The plan for a comparison, which numpy computes exactly on integers."""
    (_, lc), (_, rc) = left, right
    big = [_untyped(literal) for literal in literals]
    types = [lc, rc]
    to: list[np.dtype | None] = [None, None]
    integral = [dtype is not None and dtype.kind in "biu" for dtype in types]
    numpys = _one_dtype(common)
    for k in range(2):
        if not big[k]:
            continue
        other = types[1 - k]
        wide = np.dtype(np.uint64)
        value = int(literals[k])
        if other is not None and other.kind in "biu":
            # A double beside an integer is 2.0 ** 65 with the literal's sign.
            to[k] = wide if _holds(wide, value) else np.dtype(np.float64)
        elif numpys is not None and numpys.kind in "fc":
            to[k] = numpys
        elif _holds(np.dtype(np.float64), value):
            to[k] = np.dtype(np.float64)
        else:
            # Past the largest double, which numpy refuses to convert it to:
            # left without a type, for the trace to refuse.
            continue
        types[k] = to[k]
        integral[k] = to[k].kind in "biu"
    if all(integral) and types[0] is not None and types[1] is not None:
        compiled = _c_result(types[0], types[1])
        sign = None
        if compiled is not None and compiled.kind == "u":
            for k in range(2):
                literal = literals[k] if not big[k] else None
                if types[k].kind == "i" and _maybe_negative(literal, types[k]):
                    sign = k
                    break
        return Step(to[0], to[1], native, np.dtype(np.bool_), sign=sign)
    if any(big):
        return Step(to[0], to[1], native, np.dtype(np.bool_))
    step = _plan(left, right, common, native, "bounded")
    return dataclasses.replace(step, compiled=np.dtype(np.bool_))


class Promotion:
    """The native and compiled types of a term's expressions, and the plan."""

    def __init__(self, term: Term) -> None:
        self.arrays: dict[str, ArrType] = term.array_types
        #: The term, whose checked points widen what they read compiled
        self.term: Term | None = term
        self.scalars: dict[str, Any] = {
            name: sort for name, sort in term.params if not isinstance(sort, ArrType)
        }
        self._types: dict[int, tuple[Native, np.dtype | None]] = {}
        self._steps: dict[int, tuple[Step, ...]] = {}
        #: Every node a memo is keyed by, kept alive so that its id stays its.
        self._seen: list[Any] = []
        self._start_choices()

    def _start_choices(self) -> None:
        #: The operations numpy computes in one type for one chosen operand and in
        #: another type for the other, each with the choice taken outside of it.
        self._outside: dict[int, prim.If | None] = {}
        #: The sums numpy adds up in one type or in another, as their terms are chosen.
        self._unsettled: set[int] = set()
        #: Whether a node holds a choice at all, asked before anything else is.
        self._choosing: dict[int, bool] = {}
        #: The same types without a choice taken outside, for :meth:`outside`.
        self._plain: Promotion | None = None

    @classmethod
    def of_sorts(cls, sorts: Mapping[str, Any]) -> Promotion:
        """The promotion of expressions over named sorts, before there is a term."""
        promotion = cls.__new__(cls)
        # A term being traced has no checked points yet: those come of
        # composing calls, so each array is stored as its sort is.
        promotion.term = None
        promotion.arrays = {
            name: typ for name, typ in sorts.items() if isinstance(typ, ArrType)
        }
        promotion.scalars = {
            name: sort for name, sort in sorts.items() if not isinstance(sort, ArrType)
        }
        promotion._types = {}
        promotion._steps = {}
        promotion._seen = []
        promotion._start_choices()
        return promotion

    def outside(self, expr: Any) -> prim.If | None:
        """``x * a if c else x * 3`` for ``x * (a if c else 3)``, where types differ.

        numpy computes ``x * a`` of a float32 and an int32 in float64 and ``x * 3`` in
        float32, so no one type is right for ``x * (a if c else 3)``. ``None`` where
        one type is, and a ``ValueError`` where too many choices are left to write.
        """
        self.types(expr)
        found = self._outside.get(id(expr))
        if found is None and id(expr) in self._outside:
            raise ValueError(
                f"numpy computes {expr} in a type that depends on which values are "
                f"chosen in it, in more than {MAX_CHOICES} ways; give both values of "
                "each choice one type, such as where(c, x[i], np.float32(0))"
            )
        return found

    def steps(self, expr: Any) -> tuple[Step, ...]:
        """The plan for one node: empty for a node that is no operation."""
        self.types(expr)
        return self._steps.get(id(expr), ())

    def of_sum(self, expr: Any) -> tuple[Step, ...]:
        """The plan for a sum, or a ``ValueError`` where no one type adds it up."""
        steps = self.steps(expr)
        if id(expr) in self._unsettled:
            raise ValueError(
                f"numpy adds up {expr} in float32 or in float64, as its terms are "
                "chosen (a plain number does not widen a float32), and compiled code "
                "has one type for the total; give both values of each choice one type, "
                "such as where(c, x[i], np.float32(0.1))"
            )
        return steps

    def subtracts_minimum_int64(self, expr: Any, position: int) -> bool:
        """Whether pymbolic folded a signed int64 subtraction into +2**63."""
        if not subtracted(expr, position):
            return False
        literal = expr.children[position]
        if type(literal) is not int or literal != 2**63:
            return False
        native, _compiled = self.types(expr)
        return bool(native) and all(isinstance(sample, np.int64) for sample in native)

    def index_sum(self, expr: Any) -> bool:
        """Whether ``expr`` is a sum the plan leaves in 32 bits as index arithmetic."""
        if not isinstance(expr, ADD_TYPES):
            return False
        steps = self.steps(expr)
        return bool(steps) and all(
            not step.converts
            and step.compiled is not None
            and step.compiled.kind in "iu"
            and step.compiled.itemsize < 8
            and _weak_integers(step.native)
            for step in steps
        )

    def types(self, expr: Any) -> tuple[Native, np.dtype | None]:
        """The native type of ``expr`` and the dtype it is computed in compiled."""
        if isinstance(expr, bool | int | float | complex | np.generic):
            return self._literal(expr)
        key = id(expr)
        if key not in self._types:
            self._seen.append(expr)
            split = self._taken_outside(expr) if self._holds_choice(expr) else expr
            if split is not expr:
                self._outside[key] = split
            self._types[key] = (
                self._compute(expr) if split is None or split is expr
                else self.types(split)
            )
        return self._types[key]

    def _depends_on_choice(self, expr: Any, native: Native) -> bool:
        """Whether numpy's type for an operation depends on a choice in its operands."""
        if isinstance(expr, COMPARISON_TYPES):
            sums = _apply(
                operator.add, self.types(expr.left)[0], self.types(expr.right)[0]
            )
            return _mixed(sums)
        if isinstance(expr, CALL_TYPES):
            return _mixed(native) and getattr(expr.function, "name", None) != "abs"
        if not isinstance(expr, tuple(_ARITHMETIC)):
            return False
        if _negation(expr) and native and all(
            _kind(sample)[0].kind == "f" for sample in native  # type: ignore[index]
        ):
            return False  # exact in the wider type
        return any(_mixed(step.native) for step in self._steps.get(id(expr), ()))

    def _holds_choice(self, expr: Any) -> bool:
        """Whether an operation is on a value that a condition chooses."""
        if not isinstance(expr, _OPERATIONS_ON_CHOICES):
            return isinstance(expr, IF_TYPES)
        if id(expr) not in self._choosing:
            self._seen.append(expr)
            self._choosing[id(expr)] = any(map(self._holds_choice, _parts(expr)))
        return self._choosing[id(expr)]

    def _taken_outside(self, expr: Any) -> Any:
        """``expr`` with choices taken outside of it, or ``None`` for too many."""
        if self._plain is self:
            return expr
        if self._plain is None:
            self._plain = Promotion.__new__(Promotion)
            self._plain.__dict__.update(self.__dict__, _types={}, _steps={})
            self._plain._start_choices()
            self._plain._plain = self._plain
        plain, formulas = self._plain, 1

        def settled(node: Any) -> Any:
            nonlocal formulas
            if not plain._depends_on_choice(node, plain.types(node)[0]):
                return node
            choice = plain._first_choice(node)
            if choice is None:
                return node
            formulas += 1
            if formulas > MAX_CHOICES:
                raise _TooManyChoices
            return Select(
                choice.condition,
                settled(_with(node, choice, choice.then)),
                settled(_with(node, choice, choice.else_)),
            )

        try:
            return settled(expr)
        except _TooManyChoices:
            return None

    def _first_choice(self, expr: Any) -> Any:
        """A choice in an operation between values of two types, or ``None``."""
        if isinstance(expr, IF_TYPES):
            native = self.types(expr)[0]
            return expr if native is not None and len(native) > 1 else None
        if not isinstance(expr, _OPERATIONS_ON_CHOICES):
            return None
        for part in _parts(expr):
            found = self._first_choice(part)
            if found is not None:
                return found
        return None


    @staticmethod
    def _literal(value: Any) -> tuple[Native, np.dtype | None]:
        """A literal is its own sample; compiled, loopy types it by its value."""
        if isinstance(value, np.generic):
            return (value,), value.dtype
        if isinstance(value, bool):
            return (value,), np.dtype(np.bool_)
        if isinstance(value, int):
            if _untyped(value):
                return (value,), None
            fits = -(2**31) <= value < 2**31
            return (value,), np.dtype(np.int32 if fits else np.int64)
        if isinstance(value, float):
            return (value,), np.dtype(np.float64)
        return (value,), np.dtype(np.complex128)

    def _element(self, name: str) -> tuple[Native, np.dtype | None]:
        """An element of an array, read natively as its sort is stored."""
        typ = self.arrays.get(name)
        if typ is None:
            return None, None
        stored = native_storage(typ.dtype)
        native = None if stored is None else (_sample(stored, False),)
        return native, array_storage(self.term, name, typ.dtype)

    def _variable(self, name: str) -> tuple[Native, np.dtype | None]:
        """A scalar argument by its sort; a loop variable or a size is an int."""
        if name in self.arrays:
            return self._element(name)
        if name not in self.scalars:
            return (1,), np.dtype(np.int32)
        sort = self.scalars[name]
        compiled = compiled_storage(sort)
        stored = native_storage(sort)
        if stored is None:
            return None, compiled
        return (_sample(stored, False),), compiled


    def _compute(self, expr: Any) -> tuple[Native, np.dtype | None]:
        if isinstance(expr, Access):
            return self._element(expr.array)
        if isinstance(expr, SUBSCRIPT_TYPES):
            if isinstance(expr.aggregate, VAR_TYPES):
                return self._element(expr.aggregate.name)
            return None, None
        if isinstance(expr, VAR_TYPES):
            return self._variable(expr.name)
        if isinstance(expr, Reduction):
            return self._summed(expr, expr.body)
        from lanky.terms import Sum as LankySum

        if isinstance(expr, LankySum):
            return self._summed(expr, expr.body)
        if isinstance(expr, Abs):
            return self._absolute(expr, expr.operand, abs)
        if isinstance(expr, Extremum):
            return self._choices(expr.arguments)
        for kind, function in _ARITHMETIC.items():
            if isinstance(expr, kind):
                return self._arithmetic(expr, function)
        if isinstance(expr, COMPARISON_TYPES):
            return self._comparison(expr)
        if isinstance(expr, LOGICAL_AND_TYPES | LOGICAL_OR_TYPES):
            function = (
                operator.and_ if isinstance(expr, LOGICAL_AND_TYPES) else operator.or_
            )
            natives = [self.types(child)[0] for child in expr.children]
            native = natives[0]
            for other in natives[1:]:
                native = _apply(function, native, other)
            return native, np.dtype(np.bool_)
        if isinstance(expr, LOGICAL_NOT_TYPES):
            native = _apply(operator.invert, self.types(expr.child)[0])
            return native, np.dtype(np.bool_)
        if isinstance(expr, IF_TYPES):
            return self._choices((expr.then, expr.else_))
        if isinstance(expr, CALL_TYPES):
            return self._call(expr)
        return None, None

    def _choices(self, expressions: Sequence[Any]) -> tuple[Native, np.dtype | None]:
        """Types a value selected from the given expressions can have."""
        native, compiled = self.types(expressions[0])
        for expression in expressions[1:]:
            other, kind = self.types(expression)
            compiled = _either(compiled, kind)
            if native is None or other is None:
                native = None
            else:
                union = list(native)
                union += [
                    sample for sample in other if _kind(sample) not in map(_kind, union)
                ]
                native = tuple(union)
        return native, compiled

    def _summed(self, expr: Any, body: Any) -> tuple[Native, np.dtype | None]:
        """A sum of ``body``: natively ``reduce_sum`` adds the terms to ``0``."""
        body_native, compiled = self.types(body)
        if getattr(expr, "op", "sum") in ("argmin", "argmax"):
            # Returns an index in Fin[n]: int64 natively and compiled.
            return (np.int64(0),), np.dtype(np.int64)
        if getattr(expr, "op", "sum") in ("max", "min"):
            # A maximum is one of its terms, in their type, natively (the fmax
            # of numpy from a weak -inf) and compiled (loopy's, in the body's).
            return body_native, compiled
        acc_dtype = getattr(expr, "dtype", None)
        if acc_dtype is None:
            acc_dtype = getattr(expr, "acc_dtype", None)
        if acc_dtype is not None:
            from loopty.ir.contract import compiled_storage

            explicit = compiled_storage(acc_dtype)
            if explicit is not None:
                native = (_sample(explicit, False),)
                if compiled is None or compiled != explicit:
                    self._steps[id(expr)] = (Step(None, explicit, native, explicit),)
                return native, explicit
        native = _apply(operator.add, (0,), body_native)
        if _mixed(native):
            settled = self._total(expr, body)
            if settled is not None and settled != compiled:
                native = (_sample(settled, False),)
                self._steps[id(expr)] = (Step(None, settled, native, settled),)
                return native, settled
            return native, compiled
        target = _one_dtype(native)
        if (
            target is not None
            and compiled is not None
            and target.kind in "iu"
            and compiled.kind in "biu"
            and compiled.itemsize < target.itemsize
        ):
            self._steps[id(expr)] = (Step(None, target, native, target),)
            return native, target
        return native, compiled

    def _total(self, expr: Any, body: Any) -> np.dtype | None:
        """The type of the total of a sum whose terms are of several types.

        ``reduce_sum`` starts at ``0``, and a plain number does not widen a float32:
        ``where(c, x[i], 0.1)`` adds in float64 up to the first float32 term, and in
        float32 from there on. The sum is then marked for :meth:`of_sum` to refuse.
        A plain zero changes no total, so the other terms settle the type. ``None``
        where the compiled type is right already, or where none is.
        """
        terms = [term for term in self._chosen(body) if not _is_zero(term)]
        totals: list[Any] = [0]
        for total in totals:  # grows while a term gives the total a new type
            for term in terms:
                for sample in _apply(operator.add, (total,), self.types(term)[0]) or ():
                    if _kind(sample) not in map(_kind, totals[1:]):
                        totals.append(sample)
        kinds = [_kind(total)[0] for total in totals[1:]]  # type: ignore[index]
        found = set(map(_precision, kinds))
        if not found or max(found) == 0 or found <= {0, 8}:
            return None  # an integer total is exact in float64
        if len(found) > 1:
            self._unsettled.add(id(expr))
            return None
        return functools.reduce(_either, (self.types(term)[1] for term in terms))

    def _chosen(self, expr: Any) -> list[Any]:
        """The values one term of a sum can be, each of them of one type."""
        expr = self._outside.get(id(expr)) or expr
        if isinstance(expr, IF_TYPES):
            return [*self._chosen(expr.then), *self._chosen(expr.else_)]
        if isinstance(expr, Extremum):
            return [value for part in expr.arguments for value in self._chosen(part)]
        if isinstance(expr, Abs):
            return self._chosen(expr.operand)
        if _negation(expr):
            sign, operand = expr.children
            return self._chosen(sign if _integer_literal(operand) else operand)
        return [expr]

    def _arithmetic(
        self, expr: Any, function: Callable[[Any, Any], Any]
    ) -> tuple[Native, np.dtype | None]:
        operands = _operands(expr)
        if isinstance(expr, POWER_TYPES):
            kind = "power"
        elif isinstance(expr, ADD_TYPES):
            kind = "growing" if _large_literals(expr) else "sum"
        elif _negation(expr):
            kind = "sum"
        elif isinstance(expr, PRODUCT_TYPES | LEFT_SHIFT_TYPES):
            kind = "growing"
        else:
            kind = "bounded"
        helper = isinstance(
            expr,
            FLOORDIV_TYPES | REMAINDER_TYPES | LEFT_SHIFT_TYPES | RIGHT_SHIFT_TYPES
            | POWER_TYPES,
        )
        accumulated = self.types(operands[0])
        literal = _literal_of(operands[0])
        steps: list[Step] = []
        for position, operand in enumerate(operands[1:], start=1):
            minus = subtracted(expr, position)
            if minus and _subtrahend(operand) is not None:
                right = self._subtracted(operand, accumulated)
            else:
                right = self.types(operand)
            literals = (literal, _literal_of(operand))
            if minus and literals[1] is not None:
                # pymbolic builds u - 1 as u + -1, and c - -32768 as c +
                native = _apply(operator.sub, accumulated[0], (-literals[1],))
            else:
                native = _apply(function, accumulated[0], right[0])
            if native is None and _subtrahend(expr) is not None:
                # pymbolic builds -u as -1 * u, which numpy refuses of an
                native = _apply(operator.neg, right[0])
            step = _plan(accumulated, right, native, native, kind, helper, literals)
            if isinstance(expr, QUOTIENT_TYPES):
                step = _single_quotient(step, literals)
            steps.append(step)
            accumulated = (step.native, step.compiled)
            literal = None
        self._steps[id(expr)] = tuple(steps)
        return accumulated

    def _subtracted(
        self, node: prim.Product, accumulated: tuple[Native, np.dtype | None]
    ) -> tuple[Native, np.dtype | None]:
        """``-1 * x`` that a :class:`~loopty.ir.term.Difference` subtracts."""
        x = _subtrahend(node)
        x_native, x_compiled = self.types(x)
        difference = _apply(operator.sub, accumulated[0], x_native)
        target = _one_dtype(difference)
        numbers = (
            x_native is not None
            and difference is not None
            and (
                all(isinstance(sample, np.generic) for sample in x_native)
                or (
                    target is not None
                    and target.kind in "fc"
                    and _weak_integers(x_native)
                )
            )
            and all(isinstance(sample, np.generic) for sample in difference)
        )
        if not numbers or target is None or x_compiled is None:
            return self.types(node)
        convert = None
        if (
            x_compiled.kind in "biu"
            and x_compiled != target
            and _one_dtype(x_native) != target
        ):
            convert = target
        computed = _c_result(np.dtype(np.int32), convert or x_compiled)
        result = None
        if computed is not None and computed.kind in "iu":
            loopy = _loopy_sum(np.dtype(np.int32), convert or x_compiled, (-1, None))
            if loopy != computed:
                # loopy takes -1 * u of a uint64 for a double, and of a
                result = computed
        native = (_sample(target, False),)
        self._seen.append(node)
        self._steps[id(node)] = (Step(None, convert, native, computed, result),)
        self._types[id(node)] = (native, computed)
        return native, computed

    def _comparison(self, expr: prim.Comparison) -> tuple[Native, np.dtype | None]:
        """A comparison is computed in the type of its operands' sum."""
        left, right = self.types(expr.left), self.types(expr.right)
        common = _apply(operator.add, left[0], right[0])
        native = _apply(operator.eq, left[0], right[0])
        literals = (_literal_of(expr.left), _literal_of(expr.right))
        step = _plan(left, right, common, native, "comparison", literals=literals)
        self._steps[id(expr)] = (step,)
        return native, np.dtype(np.bool_)

    def _absolute(
        self, expr: Any, operand: Any, function: Callable[[Any], Any]
    ) -> tuple[Native, np.dtype | None]:
        """``abs`` of ``operand``, by numpy's ``function``; of an integer, #123."""
        native, compiled = self.types(operand)
        result = _apply(function, native)
        if native and all(isinstance(sample, bool | np.bool_) for sample in native):
            return result, compiled
        if compiled is not None and compiled.kind == "c":
            width = _precision(compiled)
            return result, np.dtype(np.float32 if width <= 4 else np.float64)
        if compiled is None or compiled.kind not in "biu":
            return result, compiled
        target = _one_dtype(result)
        if (
            compiled.kind == "i"
            and _strong_integer(result)
            and target is not None
            and _c_integer(target) != target
        ):
            self._steps[id(expr)] = (Step(None, None, result, target, result=target),)
            return result, target
        return result, compiled

    def _call(self, expr: prim.Call) -> tuple[Native, np.dtype | None]:
        """A library function, by the numpy function the interpreter calls."""
        function = expr.function
        name = function.name if isinstance(function, VAR_TYPES) else None
        if closed_constant(expr):
            native, _compiled = self._call_typed(expr, name)
            if native and all(_kind(sample)[0].kind == "f" for sample in native):
                # A double, as a float literal is compiled, which a step
                # converts beside a float32 as it converts the literal.
                return (1.0,), np.dtype(np.float64)
            return native, _compiled
        return self._call_typed(expr, name)

    def _call_typed(
        self, expr: prim.Call, name: str | None
    ) -> tuple[Native, np.dtype | None]:
        from loopty.ir.interpret import _FUNCTIONS

        numpy_function = _FUNCTIONS.get(name) if name is not None else None
        if name == "subgroup_lane_id" and not expr.parameters:
            return (_sample(np.dtype(np.int32), False),), np.dtype(np.int32)
        if name == "subgroup_ballot" and len(expr.parameters) == 1:
            self.types(expr.parameters[0])
            return (_sample(np.dtype(np.uint32), False),), np.dtype(np.uint32)
        if name == "abs" and len(expr.parameters) == 1:
            # Python's abs, which keeps a Python int one, as the native run
            # calls it; numpy's would make it a strong int64.
            return self._absolute(expr, expr.parameters[0], abs)
        if name in CONVERSIONS and len(expr.parameters) == 1:
            # A scalar a called kernel converts into its sort's storage
            self.types(expr.parameters[0])
            dtype = CONVERSIONS[name]
            return (_sample(dtype, False),), dtype
        if (
            name == "cast"
            and len(expr.parameters) == 2
            and isinstance(expr.parameters[1], np.generic)
        ):
            self.types(expr.parameters[0])
            dtype = expr.parameters[1].dtype
            return (_sample(dtype, False),), dtype
        if name in _BITWISE_CALLS and len(expr.parameters) == 2:
            function, kind, helper = _BITWISE_CALLS[name]
            left_expr, right_expr = expr.parameters
            left = self.types(left_expr)
            right = self.types(right_expr)
            literals = (_literal_of(left_expr), _literal_of(right_expr))
            native = _apply(function, left[0], right[0])
            step = _plan(left, right, native, native, kind, helper, literals)
            self._steps[id(expr)] = (step,)
            return step.native, step.compiled
        operands = [self.types(parameter) for parameter in expr.parameters]
        library = library_types(name, operands)  # a function of a target's library
        if library is not None:
            return library
        native = (
            None
            if numpy_function is None
            else _apply(numpy_function, *(native for native, _ in operands))
        )
        if name in (
            "popcount",
            "popcount32",
            "popcount64",
            "clz",
            "clz32",
            "clz64",
        ) and len(operands) == 1:
            return native, (np.dtype(np.int32) if native is not None else None)
        if name == "from_bf16" and len(operands) == 1:
            return native, np.dtype(np.float32)
        if name == "isfinite" and len(operands) == 1:
            return native, (np.dtype(np.bool_) if native is not None else None)
        if name in MATH_FUNCTIONS:
            if len(operands) == 1:
                return native, _math_compiled(name, native, operands[0][1])
            return native, _one_dtype(native)
        widths = [
            _precision(compiled)
            for _, compiled in operands
            if compiled is not None and compiled.kind in "fc"
        ]
        if not widths or any(compiled is None for _, compiled in operands):
            return native, None
        return native, np.dtype(np.float32 if max(widths) <= 4 else np.float64)


#: Functions whose value is one of their arguments, up to its sign.
_CHOICES = frozenset({"abs", "fmax", "fmin", "max", "maximum", "min", "minimum"})


def _is_number(expr: Any, value: int) -> bool:
    """Whether ``expr`` is the literal ``value``, of any type."""
    return isinstance(expr, int | float | np.number) and expr == value


def roundings_to_half(
    promotion: Promotion, expr: Any, stored: bool = False, half: Any = np.float16
) -> tuple[str, ...]:
    """The roundings to ``float16`` that numpy does in ``expr`` and a GPU does not.

    The CUDA and OpenCL code loads ``float16`` elements as ``float32`` and computes
    in ``float32``. A single operation that is ``stored`` in ``float16`` right away
    is left out: rounding first to 24 bits, which is twice the 11 of ``float16`` and
    two more, does not change the number.
    """
    found: set[str] = set()

    def is_half(node: Any) -> bool:
        native, compiled = promotion.types(node)
        return (_one_dtype(native) or compiled) == half

    def visit(node: Any, stored: bool) -> None:
        if isinstance(node, Reduction):
            if node.op == "sum" and is_half(node):
                found.add("each partial sum")
            visit(node.body, stored and node.op in ("max", "min"))
            visit(node.clause, False)
        elif isinstance(node, IF_TYPES):
            visit(node.condition, False)
            visit(node.then, stored)
            visit(node.else_, stored)
        elif isinstance(node, CALL_TYPES):
            chooses = getattr(node.function, "name", None) in _CHOICES
            if not chooses and not stored and is_half(node):
                found.add("each intermediate result")
            for parameter in node.parameters:
                visit(parameter, stored and chooses)
        elif _negation(node):
            visit(_subtrahend(node), stored)
        elif isinstance(node, tuple(_ARITHMETIC)):
            operands = _operands(node)
            if isinstance(node, ADD_TYPES):
                operands = [each for each in operands if not _is_number(each, 0)]
            if is_half(node) and len(operands) > (2 if stored else 1):
                found.add(
                    "each product"
                    if isinstance(node, PRODUCT_TYPES)
                    else "each intermediate result"
                )
            for operand in operands:
                visit(operand, False)
        elif isinstance(node, EXPR_NODE_TYPES) and not isinstance(
            node, SUBSCRIPT_TYPES | Access
        ):
            for part in init_args(node):
                visit(part, False)
        elif isinstance(node, tuple | list):
            for part in node:
                visit(part, False)

    visit(expr, stored)
    if "each intermediate result" in found:
        found.discard("each product")
    order = ("each product", "each intermediate result", "each partial sum")
    return tuple(words for words in order if words in found)


def statements_left_in_float32(
    term: Term, unrounded: Collection[str] = ()
) -> dict[str, tuple[str, ...]]:
    """The statements of ``term`` with :func:`roundings_to_half`, and which these are.

    ``unrounded`` are the ``float16`` arrays that the code keeps in ``float32``.
    """
    promotion = Promotion(term)
    out: dict[str, tuple[str, ...]] = {}
    for stmt in term.stmts:
        name = stmt.assignee.array
        half = compiled_storage(promotion.arrays[name].dtype) == np.float16
        words = roundings_to_half(
            promotion, stmt.expr, half and name not in unrounded
        )
        native, compiled = promotion.types(stmt.expr)
        fits = (_one_dtype(native) or compiled) == np.float16 or (
            isinstance(stmt.expr, int | float) and np.float16(stmt.expr) == stmt.expr
        )
        if half and name in unrounded and not fits:
            words = (*words, "each value it stores")
        guarded = roundings_to_half(promotion, stmt.guard)
        words = tuple(dict.fromkeys((*words, *guarded)))
        if words:
            out[stmt.id] = words
    return out
