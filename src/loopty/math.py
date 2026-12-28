"""Elementary functions and complex parts, for kernel bodies."""

from __future__ import annotations

import builtins
import math as python_math
import operator
from collections.abc import Callable
from typing import Any

import numpy as np
import pymbolic.primitives as _prim
from lanky import terms
from lanky.ir import Term as _LankyTerm
from lanky.terms import Call, Elementary, Product, Quotient, Var, init_args

from loopty.ir.library import asinh, bessel_j, bessel_y, expm1, hypot, log1p

# Use plain tuples (not Python UnionType objects) so ``lanky.faithful`` can copy
# every global reached by ``@claim`` annotations without declining.
CALL_TYPES: tuple[type[Any], ...] = (Call, _prim.Call)
EXPR_NODE_TYPES: tuple[type[Any], ...] = (_LankyTerm, _prim.ExpressionNode)
PRODUCT_TYPES: tuple[type[Any], ...] = (Product, _prim.Product)
QUOTIENT_TYPES: tuple[type[Any], ...] = (Quotient, _prim.Quotient)
VAR_TYPES: tuple[type[Any], ...] = (Var, _prim.Variable)

__all__ = [
    "abs", "arccos", "arcsin", "arctan", "arctan2", "as_stated", "as_traced", "asinh",
    "bessel_j", "bessel_y", "bit_and", "bit_or", "bit_xor", "cast", "ceil", "clz",
    "clz32", "clz64",
    "conj", "cos", "cosh", "erf", "erfc", "exp", "exp1", "exp2", "expm1", "floor",
    "fmax", "fmin", "from_bf16",
    "hypot", "imag", "integer_power", "ipow", "isfinite", "let",
    "log", "log1p", "log2", "log10", "lshift", "popcount", "popcount32", "popcount64",
    "pow", "real", "rint",
    "rshift", "sin", "sinh", "sqrt", "tan", "tanh", "where",
]

def integer_power(x: Any, n: Any) -> Any:
    """``x`` to the integer power ``n``, by squaring, as loopy's C does it."""
    smallest = (
        {int(np.iinfo(n.dtype).min)}
        if isinstance(n, np.signedinteger)
        else {-(2**31), -(2**63)}
        if isinstance(n, int) and not isinstance(n, bool)
        else set()
    )
    if int(n) in smallest:
        raise ValueError(
            f"loopty.math.ipow cannot take the power {int(n)}: the compiled kernel "
            "holds it in an integer type that has no -n, and loopy's integer "
            "power computes another power there"
        )
    x = np.float64(x) if isinstance(x, float) else x
    n = int(n)
    one = x.dtype.type(1) if isinstance(x, np.generic) else 1.0
    if n == 0:
        return one
    if n < 0:
        x = one / x
        n = -n
    y = one
    while n > 1:
        if n % 2:
            y = x * y
        x = x * x
        n = n // 2
    return x * y


def _real_library(name: str, scalar: Callable[[float], float]) -> Callable[..., Any]:
    """A C library function numpy lacks, cell by cell, in numpy's type for it."""

    def native(x: Any) -> Any:
        array = np.asarray(x)
        if array.dtype.kind not in "biuf":
            raise TypeError(
                f"loopty.math.{name} takes a real operand, not a {array.dtype}; "
                f"write {name}(real(x)) for the real part of a complex one"
            )
        dtype = np.sqrt(np.zeros((), dtype=array.dtype)).dtype
        values = [scalar(float(v)) for v in array.reshape(-1)]
        out = np.array(values, dtype=np.float64).reshape(array.shape).astype(dtype)
        return out[()] if out.ndim == 0 else out

    native.__name__ = name
    native.__qualname__ = name
    native.__doc__ = f"The C library's {name}, cell by cell (Python's math.{name})."
    return native


#: The C library's error function and its complement, which numpy lacks.
erf_native = _real_library("erf", python_math.erf)
erfc_native = _real_library("erfc", python_math.erfc)

#: Euler-Mascheroni constant for the exponential integral ``E_1(x)``.
_EULER_GAMMA = 0.57721566490153286061


def _exp1_scalar(x: float) -> float:
    """Exponential integral ``E_1(x)`` for real ``x``."""
    if python_math.isnan(x) or x < 0.0:
        return python_math.nan
    if x == 0.0:
        return python_math.inf
    if x <= 1.0:
        term = x
        total = x
        for k in range(2, 23):
            term = -term * x / k
            total += term / k
        return -_EULER_GAMMA - python_math.log(x) + total
    if x > 746.0:
        return 0.0
    if x <= 2.0:
        depth = 90
    elif x <= 4.0:
        depth = 52
    elif x <= 10.0:
        depth = 32
    elif x <= 40.0:
        depth = 18
    else:
        depth = 12
    denom = x + (2 * depth + 1)
    for k in range(depth, 0, -1):
        denom = x + (2 * k - 1) - (k * k) / denom
    return python_math.exp(-x) / denom


#: Exponential integral E_1(x) without requiring scipy.
exp1_native = _real_library("exp1", _exp1_scalar)


def _check_integer_value(name: str, value: Any) -> None:
    """Refuse non-integer or boolean operands for bitwise math intrinsics."""
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "iu":
            raise TypeError(
                f"loopty.math.{name} takes integer operands, not {value.dtype}"
            )
        return
    if isinstance(value, bool | np.bool_) or not isinstance(value, int | np.integer):
        raise TypeError(
            f"loopty.math.{name} takes integer operands, not {value!r} "
            f"({type(value).__name__})"
        )


def _bitwise_binary_native(
    name: str, op: Callable[[Any, Any], Any]
) -> Callable[[Any, Any], Any]:
    """Native integer bitwise operation preserving Python/NumPy NEP 50 types."""

    def native(a: Any, b: Any) -> Any:
        _check_integer_value(name, a)
        _check_integer_value(name, b)
        return op(a, b)

    native.__name__ = f"{name}_native"
    native.__qualname__ = f"{name}_native"
    return native


bit_and_native = _bitwise_binary_native("bit_and", operator.and_)
bit_or_native = _bitwise_binary_native("bit_or", operator.or_)
bit_xor_native = _bitwise_binary_native("bit_xor", operator.xor)
lshift_native = _bitwise_binary_native("lshift", operator.lshift)
rshift_native = _bitwise_binary_native("rshift", operator.rshift)


def popcount_native(x: Any) -> Any:
    """Number of 1-bits in the fixed-width representation of integer ``x``."""
    _check_integer_value("popcount", x)
    if isinstance(x, np.ndarray):
        bits = 8 * x.dtype.itemsize
        mask = (1 << bits) - 1
        vals = [(int(v) & mask).bit_count() for v in x.reshape(-1)]
        out = np.array(vals, dtype=np.int32).reshape(x.shape)
        return out[()] if out.ndim == 0 else out
    bits = 8 * x.dtype.itemsize if isinstance(x, np.integer) else 64
    mask = (1 << bits) - 1
    return np.int32((int(x) & mask).bit_count())


def clz_native(x: Any) -> Any:
    """Count leading zero bits in the fixed-width representation of integer ``x``."""
    _check_integer_value("clz", x)
    if isinstance(x, np.ndarray):
        bits = 8 * x.dtype.itemsize
        mask = (1 << bits) - 1
        vals = [bits - (int(v) & mask).bit_length() for v in x.reshape(-1)]
        out = np.array(vals, dtype=np.int32).reshape(x.shape)
        return out[()] if out.ndim == 0 else out
    bits = 8 * x.dtype.itemsize if isinstance(x, np.integer) else 64
    mask = (1 << bits) - 1
    return np.int32(bits - (int(x) & mask).bit_length())


def _fixed_width_bit_intrinsic(name: str, bits: int, *, leading_zeros: bool):
    """Build a native fixed-width ``clz32``/``clz64``/``popcount32``/``popcount64``."""
    mask = (1 << bits) - 1

    def native(x: Any) -> Any:
        _check_integer_value(name, x)
        if isinstance(x, np.ndarray):
            if leading_zeros:
                vals = [bits - (int(v) & mask).bit_length() for v in x.reshape(-1)]
            else:
                vals = [(int(v) & mask).bit_count() for v in x.reshape(-1)]
            out = np.array(vals, dtype=np.int32).reshape(x.shape)
            return out[()] if out.ndim == 0 else out
        masked = int(x) & mask
        res = (bits - masked.bit_length()) if leading_zeros else masked.bit_count()
        return np.int32(res)

    native.__name__ = f"{name}_native"
    native.__qualname__ = f"{name}_native"
    return native


clz32_native = _fixed_width_bit_intrinsic("clz32", 32, leading_zeros=True)
clz64_native = _fixed_width_bit_intrinsic("clz64", 64, leading_zeros=True)
popcount32_native = _fixed_width_bit_intrinsic("popcount32", 32, leading_zeros=False)
popcount64_native = _fixed_width_bit_intrinsic("popcount64", 64, leading_zeros=False)


def from_bf16_native(x: Any) -> Any:
    """The float32 number whose bfloat16 bits a uint16 ``x`` holds."""
    bits = np.asarray(x)
    if bits.dtype != np.uint16:
        raise TypeError(f"from_bf16 takes the bits as a uint16, not {bits.dtype}")
    return (bits.astype(np.uint32) << np.uint32(16)).view(np.float32)[()]


def _real_part(x: Any) -> Any:
    """``numpy.real``: the real part, as a plain function a claim's check copies."""
    try:
        return x.real
    except AttributeError:
        return np.asanyarray(x).real


def _imaginary_part(x: Any) -> Any:
    """``numpy.imag``: the imaginary part, a plain function a claim's check copies."""
    try:
        return x.imag
    except AttributeError:
        return np.asanyarray(x).imag


#: The functions of this module, by the name a term's call gives each, and
#: the numpy function that computes it natively and in the interpreter.
FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sqrt": np.sqrt,
    "exp": np.exp,
    "exp2": np.exp2,
    "log": np.log,
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "sinh": np.sinh,
    "cosh": np.cosh,
    "tanh": np.tanh,
    "asin": np.arcsin,
    "acos": np.arccos,
    "atan": np.arctan,
    "atan2": np.arctan2,
    "erf": erf_native,
    "erfc": erfc_native,
    "exp1": exp1_native,
    "isfinite": np.isfinite,
    "rint": np.rint,
    "bit_and": bit_and_native,
    "bit_or": bit_or_native,
    "bit_xor": bit_xor_native,
    "lshift": lshift_native,
    "rshift": rshift_native,
    "popcount": popcount_native,
    "popcount32": popcount32_native,
    "popcount64": popcount64_native,
    "clz": clz_native,
    "clz32": clz32_native,
    "clz64": clz64_native,
    "from_bf16": from_bf16_native,
    "log2": np.log2,
    "log10": np.log10,
    "floor": np.floor,
    "ceil": np.ceil,
    "fmin": np.fmin,
    "fmax": np.fmax,
    "pow": np.power,
    "real": _real_part,
    "imag": _imaginary_part,
    "conj": np.conj,
    "ipow": integer_power,
}

_PUBLIC_NAME = {
    "asin": "arcsin", "acos": "arccos", "atan": "arctan", "atan2": "arctan2",
}


def _holds_cells(operand: Any) -> bool:
    """Whether ``operand`` is an array of cells, an :class:`~loopty.ir.arr.Arr` or a
    numpy
    array of one dimension or more, where a function of this module takes one value."""
    return hasattr(type(operand), "dom") or (
        isinstance(operand, np.ndarray) and operand.ndim > 0
    )


def _applied(name: str, value: Any, *other: Any) -> Any:
    """``name`` of ``value``: numpy's natively, a recorded call when traced."""
    operands = (value, *other)
    for operand in operands:
        if _holds_cells(operand):
            shown = _PUBLIC_NAME.get(name, name)
            cells = "x[i], y[i]" if other else "x[i]"
            raise TypeError(
                f"loopty.math.{shown} takes one value per operand, such as "
                f"{shown}({cells}), and not an array: a kernel computes cell by cell"
            )
    if not other:
        stated = _statements_function(name, value)
        if stated is None:
            stated = _loopty_statement(name, value)
        if stated is not None:
            return stated(value)
    if any(isinstance(operand, EXPR_NODE_TYPES) for operand in operands):
        return Call(Var(name), operands)
    return FUNCTIONS[name](*operands)


def _statements_function(name: str, value: Any) -> Any:
    """lanky's ``name`` where a statement's annotation is read or rerun, or ``None``."""
    if name not in getattr(terms, "ELEMENTARY_FUNCTIONS", ()):
        return None
    if isinstance(value, EXPR_NODE_TYPES):
        asked = getattr(terms, "reading_annotation", None)
    else:
        asked = getattr(terms, "rerunning", None)
    if asked is None or not asked():
        return None
    return getattr(terms, name, None)


#: The functions of this module a theorem states in lanky's: ``exp2`` and
#: ``log2``, by what each is over the real numbers (:func:`_stated_call`).
_STATED_HERE = ("exp2", "log2")


def _loopty_statement(name: str, value: Any) -> Any:
    """How a statement's annotation reads ``exp2`` or ``log2`` of a term, or ``None``.
    """
    if name not in _STATED_HERE:
        return None
    if isinstance(value, EXPR_NODE_TYPES):
        asked = getattr(terms, "reading_annotation", None)
        if asked is None or not asked():
            return None
        return lambda operand: _stated_call(name, operand)
    asked = getattr(terms, "rerunning", None)
    value_of = getattr(terms, "elementary_value", None)
    if asked is None or value_of is None or not asked():
        return None
    # As lanky evaluates the statement's term, so that the two readings of
    # the annotation round alike (lanky.faithful).
    if name == "exp2":
        return lambda y: value_of("exp", y * value_of("log", 2))
    return lambda x: value_of("log", x) / value_of("log", 2)


def _log_of_two() -> Any:
    return Elementary("log", 2)


def _stated_call(name: str, operand: Any) -> Any:
    """``exp2(y)`` as ``exp(y * log(2))``, ``log2(x)`` as ``log(x) / log(2)``."""
    if name == "exp2":
        return Elementary("exp", Product((operand, _log_of_two())))
    return Quotient(Elementary("log", operand), _log_of_two())


def _is_log_of_two(node: Any) -> bool:
    return (
        isinstance(node, Elementary)
        and node.function == "log"
        and not isinstance(node.argument, bool)
        and isinstance(node.argument, int | float)
        and node.argument == 2
    )


def _stated_back(node: Any) -> tuple[str, Any] | None:
    """``("exp2", y)`` of ``exp(y * log(2))``; ``("log2", x)`` of ``log(x) / log(2)``.
    """
    if (
        isinstance(node, Elementary)
        and node.function == "exp"
        and isinstance(node.argument, PRODUCT_TYPES)
        and len(node.argument.children) >= 2
        and _is_log_of_two(node.argument.children[-1])
    ):
        factors = node.argument.children[:-1]
        exponent = factors[0] if len(factors) == 1 else type(node.argument)(factors)
        return "exp2", exponent
    if (
        isinstance(node, QUOTIENT_TYPES)
        and _is_log_of_two(node.denominator)
        and isinstance(node.numerator, Elementary)
        and node.numerator.function == "log"
    ):
        return "log2", node.numerator.argument
    return None


def _mapped(expr: Any, leaf: Callable[[Any], Any]) -> Any:
    """``expr`` with each node ``leaf`` rewrites rewritten, and the rest as it was."""
    import dataclasses

    from loopty.ir.term import Reduction

    found = leaf(expr)
    if found is not None:
        return found
    if isinstance(expr, Reduction):
        body = _mapped(expr.body, leaf)
        return expr if body is expr.body else dataclasses.replace(expr, body=body)
    if isinstance(expr, tuple):
        mapped = tuple(_mapped(item, leaf) for item in expr)
        same = all(a is b for a, b in zip(mapped, expr, strict=True))
        return expr if same else mapped
    if isinstance(expr, EXPR_NODE_TYPES):
        args = init_args(expr)
        mapped = tuple(_mapped(arg, leaf) for arg in args)
        if all(a is b for a, b in zip(mapped, args, strict=True)):
            return expr
        return type(expr)(*mapped)
    return expr


def as_traced(expr: Any) -> Any:
    """``expr`` with lanky's functions of this module's names as a kernel's calls."""
    def leaf(node: Any) -> Any:
        back = _stated_back(node)
        if back is not None:
            name, operand = back
            return Call(Var(name), (as_traced(operand),))
        if isinstance(node, Elementary) and node.function in FUNCTIONS:
            return Call(Var(node.function), (as_traced(node.argument),))
        return None

    return _mapped(expr, leaf)


def as_stated(expr: Any) -> Any:
    """``expr`` with this module's calls as lanky's functions, as a theorem states them.
    """
    stated = getattr(terms, "ELEMENTARY_FUNCTIONS", ())

    def leaf(node: Any) -> Any:
        if (
            isinstance(node, CALL_TYPES)
            and isinstance(node.function, VAR_TYPES)
            and node.function.name in FUNCTIONS
            and len(node.parameters) == 1
        ):
            name = node.function.name
            if name in stated:
                return terms.Elementary(name, as_stated(node.parameters[0]))
            if name in _STATED_HERE:
                return _stated_call(name, as_stated(node.parameters[0]))
        return None

    return _mapped(expr, leaf)


def abs(x: Any) -> Any:
    """Absolute value of one cell, with the same trace as Python's builtin."""
    if _holds_cells(x):
        raise TypeError("loopty.math.abs takes one cell, such as abs(x[i])")
    return builtins.abs(x)


def sqrt(x: Any) -> Any:
    """The square root, ``numpy.sqrt``: of a negative real it is ``nan``."""
    return _applied("sqrt", x)


def exp(x: Any) -> Any:
    """The exponential, ``numpy.exp``."""
    return _applied("exp", x)


def log(x: Any) -> Any:
    """The natural logarithm, ``numpy.log``; of a complex number, the principal one."""
    return _applied("log", x)


def exp2(x: Any) -> Any:
    """Two to the power ``x``, ``numpy.exp2``; compiled, the target's ``exp2``."""
    return _applied("exp2", x)


def sin(x: Any) -> Any:
    """The sine, ``numpy.sin``."""
    return _applied("sin", x)


def cos(x: Any) -> Any:
    """The cosine, ``numpy.cos``."""
    return _applied("cos", x)


def erf(x: Any) -> Any:
    """The error function, the C library's ``erf``, of a real operand."""
    return _applied("erf", x)


def erfc(x: Any) -> Any:
    """The complementary error function ``1 - erf(x)``, the C library's ``erfc``."""
    return _applied("erfc", x)


def tan(x: Any) -> Any:
    """Scalar ``numpy.tan`` in a kernel body."""
    return _applied("tan", x)


def sinh(x: Any) -> Any:
    """Scalar ``numpy.sinh`` in a kernel body."""
    return _applied("sinh", x)


def cosh(x: Any) -> Any:
    """Scalar ``numpy.cosh`` in a kernel body."""
    return _applied("cosh", x)


def tanh(x: Any) -> Any:
    """Scalar ``numpy.tanh`` in a kernel body."""
    return _applied("tanh", x)


def arcsin(x: Any) -> Any:
    """Scalar ``numpy.arcsin`` in a kernel body."""
    return _applied("asin", x)


def arccos(x: Any) -> Any:
    """Scalar ``numpy.arccos`` in a kernel body."""
    return _applied("acos", x)


def arctan(x: Any) -> Any:
    """Scalar ``numpy.arctan`` in a kernel body."""
    return _applied("atan", x)


def arctan2(x: Any, y: Any) -> Any:
    """Scalar ``numpy.arctan2`` in a kernel body."""
    return _applied("atan2", x, y)


def log2(x: Any) -> Any:
    """Scalar ``numpy.log2`` in a kernel body."""
    return _applied("log2", x)


def log10(x: Any) -> Any:
    """Scalar ``numpy.log10`` in a kernel body."""
    return _applied("log10", x)


def floor(x: Any) -> Any:
    """Scalar ``numpy.floor`` in a kernel body."""
    return _applied("floor", x)


def ceil(x: Any) -> Any:
    """Scalar ``numpy.ceil`` in a kernel body."""
    return _applied("ceil", x)


def fmin(x: Any, y: Any) -> Any:
    """Scalar ``numpy.fmin`` in a kernel body.

    Where both numbers are zero, the sign of the result is not fixed: numpy returns
    ``0.0`` or ``-0.0`` for ``fmin(-0.0, 0.0)`` depending on the CPU, and compiled
    code may return the other one.
    """
    return _applied("fmin", x, y)


def fmax(x: Any, y: Any) -> Any:
    """Scalar ``numpy.fmax`` in a kernel body.

    Where both numbers are zero, the sign of the result is not fixed, as in
    :func:`fmin`.
    """
    return _applied("fmax", x, y)


def pow(x: Any, y: Any) -> Any:
    """Scalar ``numpy.power`` in a kernel body."""
    return _applied("pow", x, y)


def real(x: Any) -> Any:
    """The real part, ``numpy.real``: of a number that is not complex, itself."""
    return _applied("real", x)


def imag(x: Any) -> Any:
    """The imaginary part, ``numpy.imag``: of a number that is not complex, ``0``."""
    return _applied("imag", x)


def conj(x: Any) -> Any:
    """The complex conjugate, ``numpy.conj``: of a real number, itself."""
    return _applied("conj", x)


def ipow(x: Any, n: Any) -> Any:
    """``x`` to the integer power ``n``, multiplied out as loopy does it."""
    from loopty.ir.arr import Arr

    for value, what in ((x, "x"), (n, "n")):
        if isinstance(value, Arr) or isinstance(value, np.ndarray) and value.ndim:
            raise TypeError(
                f"loopty.math.ipow takes one value for {what}, such as "
                "ipow(x[i], k), and not an array: a kernel computes cell by cell"
            )
    if isinstance(n, float | np.floating | complex | np.complexfloating) or (
        isinstance(n, bool | np.bool_)
    ):
        raise TypeError(
            f"loopty.math.ipow takes an integer power, not {n!r}; x ** n is the "
            "power of a real exponent"
        )
    if isinstance(x, bool | int | np.integer | np.bool_) or (
        isinstance(x, complex | np.complexfloating)
    ):
        raise TypeError(
            f"loopty.math.ipow takes a real base of a floating type, not {x!r}: "
            "for an integer or a complex number, write x ** n"
        )
    if isinstance(x, EXPR_NODE_TYPES) or isinstance(n, EXPR_NODE_TYPES):
        return Call(Var("ipow"), (x, n))
    return integer_power(x, n)


def where(condition: Any, then: Any, otherwise: Any) -> Any:
    """``then`` where ``condition`` holds and ``otherwise`` where it does not."""
    from loopty.ir.arr import Arr

    named = ((condition, "condition"), (then, "then"), (otherwise, "otherwise"))
    for value, what in named:
        if isinstance(value, Arr) or isinstance(value, np.ndarray) and value.ndim:
            raise TypeError(
                f"loopty.math.where takes one value for its {what}, such as "
                "where(x[i] > 0, x[i], 0.0), and not an array: a kernel "
                "computes cell by cell"
            )
    if isinstance(condition, EXPR_NODE_TYPES):
        from loopty.ir.trace import Chosen

        return Chosen(condition, then, otherwise)
    return then if condition else otherwise


def _applied_bitwise(name: str, *operands: Any) -> Any:
    """Apply an integer bitwise intrinsic natively or build a traced call."""
    for operand in operands:
        if _holds_cells(operand):
            cells = "a[i], b[i]" if len(operands) == 2 else "a[i]"
            raise TypeError(
                f"loopty.math.{name} takes one value per operand, such as "
                f"{name}({cells}), and not an array: a kernel computes cell by cell"
            )
        if not isinstance(operand, EXPR_NODE_TYPES):
            _check_integer_value(name, operand)
    if any(isinstance(operand, EXPR_NODE_TYPES) for operand in operands):
        return Call(Var(name), operands)
    return FUNCTIONS[name](*operands)


def bit_and(a: Any, b: Any) -> Any:
    """Bitwise AND of two integers (``a & b`` in C99 / OpenCL C)."""
    return _applied_bitwise("bit_and", a, b)


def bit_or(a: Any, b: Any) -> Any:
    """Bitwise OR of two integers (``a | b`` in C99 / OpenCL C)."""
    return _applied_bitwise("bit_or", a, b)


def bit_xor(a: Any, b: Any) -> Any:
    """Bitwise XOR of two integers (``a ^ b`` in C99 / OpenCL C)."""
    return _applied_bitwise("bit_xor", a, b)


def lshift(a: Any, k: Any) -> Any:
    """Bitwise left shift of integer ``a`` by ``k`` bits."""
    return _applied_bitwise("lshift", a, k)


def rshift(a: Any, k: Any) -> Any:
    """Bitwise right shift of integer ``a`` by ``k`` bits."""
    return _applied_bitwise("rshift", a, k)


def popcount(a: Any) -> Any:
    """Population count (number of 1-bits) of fixed-width integer ``a``."""
    return _applied_bitwise("popcount", a)


def popcount32(a: Any) -> Any:
    """32-bit population count (``0..32``) of integer ``a``."""
    return _applied_bitwise("popcount32", a)


def popcount64(a: Any) -> Any:
    """64-bit population count (``0..64``) of integer ``a``."""
    return _applied_bitwise("popcount64", a)


def clz(a: Any) -> Any:
    """Count leading zero bits of fixed-width integer ``a`` (width when ``a == 0``)."""
    return _applied_bitwise("clz", a)


def clz32(a: Any) -> Any:
    """Count leading zero bits of 32-bit integer ``a`` (``32`` when ``a == 0``)."""
    return _applied_bitwise("clz32", a)


def clz64(a: Any) -> Any:
    """Count leading zero bits of 64-bit integer ``a`` (``64`` when ``a == 0``)."""
    return _applied_bitwise("clz64", a)


def from_bf16(bits: Any) -> Any:
    """The float32 number that the 16 bits of a bfloat16 mean, given as a uint16."""
    return _applied_bitwise("from_bf16", bits)


def isfinite(x: Any) -> Any:
    """Boolean finiteness predicate (C99 / OpenCL ``isfinite``)."""
    return _applied("isfinite", x)


def rint(x: Any) -> Any:
    """Round ``x`` to nearest integer (ties to even; C99 / OpenCL ``rint``)."""
    return _applied("rint", x)


def exp1(x: Any) -> Any:
    """Exponential integral ``E_1(x)`` for ``x > 0`` (< 1e-14 in float64)."""
    return _applied("exp1", x)


def _normalize_cast_dtype(dtype: Any) -> np.dtype:
    """Resolve ``dtype`` for :func:`cast` into a compiled :class:`numpy.dtype`."""
    from loopty.ir.contract import CONVERSIONS, conversion_name

    if isinstance(dtype, np.generic):
        resolved = dtype.dtype
    elif dtype is bool:
        resolved = np.dtype(np.bool_)
    elif dtype is int:
        resolved = np.dtype(np.int64)
    elif dtype is float:
        resolved = np.dtype(np.float64)
    elif dtype is complex:
        resolved = np.dtype(np.complex128)
    else:
        try:
            resolved = np.dtype(dtype)
        except Exception as exc:
            raise TypeError(
                f"loopty.math.cast expects a numpy or builtin scalar dtype, "
                f"got {dtype!r}"
            ) from exc
    if conversion_name(resolved) not in CONVERSIONS:
        supported = ", ".join(sorted(dt.name for dt in CONVERSIONS.values()))
        raise TypeError(
            f"loopty.math.cast does not support target dtype {resolved!r}; "
            f"supported dtypes: {supported}"
        )
    return resolved


def cast(x: Any, dtype: Any) -> Any:
    """Explicitly cast one scalar value or traced expression to ``dtype``."""
    from loopty.ir.contract import convert_scalar

    if _holds_cells(x):
        raise TypeError(
            "loopty.math.cast takes one value, such as cast(x[i], np.int32), "
            "and not an array: a kernel computes cell by cell"
        )
    target = _normalize_cast_dtype(dtype)
    if isinstance(x, EXPR_NODE_TYPES):
        return Call(Var("cast"), (x, target.type(0)))
    if np.iscomplexobj(x) and target.kind != "c":
        raise TypeError(
            f"loopty.math.cast cannot cast a complex value to {target}; "
            f"write cast(real(x), np.{target.name})"
        )
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    if target.kind == "b":
        return np.bool_(x)
    if isinstance(x, int) and not isinstance(x, bool) and target.kind in "iu":
        if -(2**63) <= x < 2**63:
            x = np.int64(x)
        elif 0 <= x < 2**64:
            x = np.uint64(x)
    return convert_scalar(target, x)


def let(x: Any) -> Any:
    """Bind a scalar value so lowering evaluates it once into a private temporary."""
    if _holds_cells(x):
        raise TypeError(
            "loopty.let takes a scalar value, such as let(reduce_sum(...)) "
            "or let(x[i] * y[i]), and not an array: a kernel computes cell by cell"
        )
    if isinstance(x, EXPR_NODE_TYPES):
        from loopty.ir.trace import current_tracer

        tracer = current_tracer()
        if tracer is not None:
            tracer.note_let(x)
    return x
