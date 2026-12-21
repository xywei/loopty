"""Elementary functions and complex parts, for kernel bodies.

::

    from loopty.math import log, real, sqrt

    @kernel
    def single_layer(z, c, y, w, out):
        for t in out.dom:
            out[t] = reduce_sum(w[s] * real(log(c[t] - y[s])) for s in y.dom)

Each function is numpy's when the body runs natively, on the numbers it is
given, and a call the trace records when the body is traced, which the term
interpreter evaluates with the same numpy function and the lowering writes as
the target's library function: ``sqrt`` and ``log`` of a double, ``csqrt``
and ``clog`` of a complex number on the C target, ``cdouble_sqrt`` and
``cdouble_log`` on OpenCL. So a kernel that uses them runs, traces, checks and
compiles as any other, and its compiled run is compared with its native run.

The type of each result is numpy's, as for every other operation
(:mod:`loopty.promotion`): ``sqrt`` of a ``float32`` is single precision,
``sqrt(k[i])`` of an integer ``k`` a double, which the lowering computes as
``sqrt((double) k[i])``, ``real`` and ``imag`` of a ``complex128`` doubles,
and ``real``, ``imag`` and ``conj`` of a number that is not complex the number
itself, ``0`` and the number, each in numpy's type. One numpy computes in a
type the compiled kernel has none of is refused when the body is traced:
``sqrt`` of an ``int8`` or of a truth value is a ``float16`` natively, and the
trace names ``sqrt(1.0 * k[i])``, a double.

A function of a value is what these take, ``sqrt(x[i])``; an array whole,
``sqrt(x)``, is refused natively as it is when traced.

A theorem may call them too, directly or through a helper the kernel calls:
``ratio(alpha, beta)``, which a kernel's body computes with ``conj`` and
``real``, is in a theorem's annotation the same expression over the
theorem's variables, in lanky's own functions (:class:`lanky.terms.Elementary`),
which every oracle reads: ``conj(alpha)`` there is the conjugate, and not a
family named ``conj``; where lanky runs the annotation again at numbers, the
numbers are Python's, as lanky computes them. A kernel's own annotations,
its postcondition, keep the kernel's spelling (:func:`as_traced`), which is
what its body's trace compares them with, and :func:`as_stated` puts a
kernel's term in a theorem's.

``erf`` and ``erfc`` are the error function and its complement, which the
C library and OpenCL C have and numpy has not: natively they are Python's
``math.erf`` and ``math.erfc``, which call the C library's, cell by cell, in
the floating type numpy computes ``sqrt`` of the operand in; compiled they
are the target's ``erf`` and ``erfc`` (``erff`` of a ``float32``). They take
a real operand: of a complex number there is no library function, and the
trace refuses it.

``exp2(x)`` is two to the power ``x``, numpy's ``exp2`` natively and the
target's ``exp2`` compiled (``exp2f`` of a ``float32`` on the C target),
which is how a GPU computes an exponential: ``exp(x)`` is ``exp2(x *
log2(e))``, the claim :data:`loopty.stdlib.identities.exp_as_exp2` a schedule cites to
rewrite one into the other. It takes a real operand; of a complex one there
is no library function, and the trace refuses it. A theorem states it as
``exp(x * log(2))`` and ``log2(x)`` as ``log(x) / log(2)``, which is what each
is over the real numbers, so that Lean can read them (:func:`as_stated`),
and a theorem's ``exp(y * log(2))`` and ``log(x) / log(2)`` are the two
calls again in a kernel (:func:`as_traced`).

``where(c, a, b)`` is ``a`` where the condition ``c`` holds and ``b`` where it
does not, numpy's ``where`` of one cell. It chooses a value and branches
nothing: traced, it is a select the term keeps as it is, which C computes
with ``?:`` (only the chosen side), where an ``if`` on data runs the body
once more per condition and a body with many is refused (``MAX_RUNS``).
Natively both sides are computed, as the arguments of any call are, so a
side that is out of its domain where it is not chosen should be given an
argument clamped into it: ``where(x <= 1, series(fmin(x, 1)), tail(fmax(x,
1)))``.

``bessel_j(n, x)`` and ``bessel_y(n, x)`` are the Bessel functions of the
first and the second kind of an integer order ``n``, and ``expm1`` and
``log1p`` are ``exp(x) - 1`` and ``log(1 + x)``, accurate where ``x`` is
small. They are functions of a target's library (:mod:`loopty.library`):
compiled, glibc's ``jn`` and ``yn`` on the C target and pyopencl's
``bessel_jn`` and ``bessel_yn`` on OpenCL, and C's and OpenCL's own
``expm1`` and ``log1p``; natively, scipy's ``jv`` and ``yv`` and numpy's
``expm1`` and ``log1p``. scipy is optional, and only the native run needs
it. They take a real argument, and the order an integer, and a statement
that calls one is compared with its native run at the ``approx`` class,
since two libraries round each their own way. ``hankel1(n, x)``, the Hankel
function of the first kind, is ``bessel_j(n, x) + 1j * bessel_y(n, x)``, in
:mod:`loopty.library`.

``abs(x)`` uses Python's scalar absolute value, including the modulus of a
complex number. For two real coordinates, ``hypot(x, y)`` computes their
Euclidean length. ``asinh(x)`` computes the inverse hyperbolic sine of a
real value. The latter two use NumPy natively and the target's library
when compiled. Their comparison class is ``approx``.

``ipow(x, n)`` is ``x`` to the integer power ``n``, multiplied out as loopy
computes an integer power: by squaring, ``x * x`` and the odd factors taken
along, rounded at every product. ``x ** n`` of a real ``x`` is numpy's, the C
library's ``pow``, which the compiled kernel calls too, so that both runs
round alike; ``ipow`` is the same multiplications in both runs, so they still
agree bit for bit, and the compiled one costs a few products where ``pow``
costs a library call. It is not ``x ** n``: the two can differ in the last
bits, which is why it has a name of its own.
"""

from __future__ import annotations

import builtins
import math as python_math
import operator
from collections.abc import Callable
from typing import Any

import numpy as np
import pymbolic.primitives as prim
from lanky import terms
from lanky.terms import Call, Elementary, Product, Quotient, Var, init_args

from loopty.library import asinh, bessel_j, bessel_y, expm1, hypot, log1p

__all__ = [
    "abs", "arccos", "arcsin", "arctan", "arctan2", "as_stated", "as_traced", "asinh",
    "bessel_j", "bessel_y", "bit_and", "bit_or", "bit_xor", "cast", "ceil", "clz",
    "conj", "cos", "cosh", "erf", "erfc", "exp", "exp1", "exp2", "expm1", "floor",
    "fmax", "fmin", "hypot", "imag", "integer_power", "ipow", "isfinite", "let",
    "log", "log1p", "log2", "log10", "lshift", "popcount", "pow", "real", "rint",
    "rshift", "sin", "sinh", "sqrt", "tan", "tanh", "where",
]

def integer_power(x: Any, n: Any) -> Any:
    """``x`` to the integer power ``n``, by squaring, as loopy's C does it.

    loopy defines ``loopy_pow_<base>_<exponent>`` for a power with an
    integer exponent (``loopy.target.c``): ``1`` at ``n == 0``; for a
    negative ``n``, ``x`` replaced by ``1 / x`` and ``n`` by ``-n``; then,
    while ``n > 1``, the odd factor multiplied into ``y`` and ``x`` squared;
    and ``x * y`` at the end. This is that loop, in ``x``'s own type, so the
    native run and the compiled one multiply the same numbers in the same
    order.

    The one power it cannot match is the smallest of the integer type the
    compiled kernel holds ``n`` in, whose negation that type does not hold:
    there loopy's ``-n`` stays negative and its loop computes another power.
    So it is refused, ``-2**31`` and ``-2**63`` of a Python integer, and the
    smallest value of a numpy one.
    """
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
    """A C library function numpy lacks, cell by cell, in numpy's type for it.

    ``scalar`` is Python's, which computes in double precision with the C
    library's function. The result is in the floating type numpy computes
    ``sqrt`` of the operand in: a double of a double or of an integer, a
    ``float32`` of a ``float32``, and a ``float16`` of an ``int8`` or a truth
    value, which the trace refuses as it refuses ``sqrt`` there. A numpy
    scalar or a Python number gives a numpy scalar, an array an array, so the
    interpreter can call it on the points of a domain at once.
    """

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
    "clz": clz_native,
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
    """Whether ``operand`` is an array of cells, an :class:`~loopty.arr.Arr` or a numpy
    array of one dimension or more, where a function of this module takes one value.

    An ``Arr`` is known by its ``dom``, not by its class: the check of a claim that
    calls ``exp2`` (:mod:`lanky.faithful`) copies what the call reaches, and a
    class of the user's that holds methods is not copied.
    """
    return hasattr(type(operand), "dom") or (
        isinstance(operand, np.ndarray) and operand.ndim > 0
    )


def _applied(name: str, value: Any, *other: Any) -> Any:
    """``name`` of ``value``: numpy's natively, a recorded call when traced.

    The call is lanky's, as every traced value is, so that it compares and
    combines like one: ``if sqrt(x[i]) > 1.5:`` is a branch, where a plain
    pymbolic call refused the comparison ("expressions don't have an order").
    """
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
    if any(isinstance(operand, prim.ExpressionNode) for operand in operands):
        return Call(Var(name), operands)
    return FUNCTIONS[name](*operands)


def _statements_function(name: str, value: Any) -> Any:
    """lanky's ``name`` where a statement's annotation is read or rerun, or ``None``.

    A theorem's annotation that calls ``conj(alpha)``, itself or through a
    helper, means the conjugate, which lanky's oracles read as
    :class:`lanky.terms.Elementary`; a kernel's body is traced outside any
    annotation, and keeps the call its lowering knows. Where lanky runs the
    annotation again at numbers, to check that its term computes what it
    computes (:mod:`lanky.faithful`), the numbers are Python's, as lanky's
    functions compute them, so that ``1 / real(0j)`` stops as Python stops
    where numpy's would be ``inf``. A lanky without the functions, or that
    cannot say whether an annotation is read, gets numpy's and the call.
    """
    if name not in getattr(terms, "ELEMENTARY_FUNCTIONS", ()):
        return None
    if isinstance(value, prim.ExpressionNode):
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

    As lanky's functions, by what each is over the real numbers:
    ``exp(y * log(2))`` and ``log(x) / log(2)`` (:func:`_stated_call`). Where
    lanky reruns the annotation at numbers, Python's. Anything else, or a
    kernel's body, gets ``None``, and the call.
    """
    if name not in _STATED_HERE:
        return None
    if isinstance(value, prim.ExpressionNode):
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

    The converse of :func:`_stated_call`, by the shape alone.
    """
    if (
        isinstance(node, Elementary)
        and node.function == "exp"
        and isinstance(node.argument, prim.Product)
        and len(node.argument.children) >= 2
        and _is_log_of_two(node.argument.children[-1])
    ):
        factors = node.argument.children[:-1]
        exponent = factors[0] if len(factors) == 1 else type(node.argument)(factors)
        return "exp2", exponent
    if (
        isinstance(node, prim.Quotient)
        and _is_log_of_two(node.denominator)
        and isinstance(node.numerator, Elementary)
        and node.numerator.function == "log"
    ):
        return "log2", node.numerator.argument
    return None


def _mapped(expr: Any, leaf: Callable[[Any], Any]) -> Any:
    """``expr`` with each node ``leaf`` rewrites rewritten, and the rest as it was.

    A kernel's sum (:class:`loopty.term.Reduction`) is no pymbolic node, and
    its body is rewritten too.
    """
    import dataclasses

    from loopty.term import Reduction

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
    if isinstance(expr, prim.ExpressionNode):
        args = init_args(expr)
        mapped = tuple(_mapped(arg, leaf) for arg in args)
        if all(a is b for a, b in zip(mapped, args, strict=True)):
            return expr
        return type(expr)(*mapped)
    return expr


def as_traced(expr: Any) -> Any:
    """``expr`` with lanky's functions of this module's names as a kernel's calls.

    A kernel's postcondition is read as an annotation, where ``sqrt(x[i])``
    is lanky's :class:`~lanky.terms.Elementary`; its body's trace records
    the call ``sqrt(x[i])``, and the two are compared, by isl's atoms and
    natively, so the postcondition is put in the trace's spelling. Anything
    else is left as it is.
    """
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

    The converse of :func:`as_traced`: a kernel's term records ``conj(alpha)``
    as a call, and a theorem the kernel cites has the conjugate, lanky's
    :class:`~lanky.terms.Elementary`, so a term is put in the theorem's
    spelling before the two are matched, and before Lean is shown it. A
    call of a function lanky has no node for, ``sin``, is left a call.
    """
    stated = getattr(terms, "ELEMENTARY_FUNCTIONS", ())

    def leaf(node: Any) -> Any:
        if (
            isinstance(node, prim.Call)
            and isinstance(node.function, prim.Variable)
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
    """Two to the power ``x``, ``numpy.exp2``; compiled, the target's ``exp2``.

    ``exp(x)`` is ``exp2(x * log2(e))``, and a GPU computes the second: its
    special-function unit has an ``exp2`` and no ``exp``. Of a real operand.
    """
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
    """The complementary error function ``1 - erf(x)``, the C library's ``erfc``.

    Computed directly, so it keeps its relative accuracy where ``erf(x)`` is
    near one: ``erfc(6.0)`` is about ``2e-17``, where ``1 - erf(6.0)`` is ``0``.
    """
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
    """Scalar ``numpy.fmin`` in a kernel body."""
    return _applied("fmin", x, y)


def fmax(x: Any, y: Any) -> Any:
    """Scalar ``numpy.fmax`` in a kernel body."""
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
    """``x`` to the integer power ``n``, multiplied out as loopy does it.

    See the module: the same products natively and compiled, where ``x **
    n`` is the C library's ``pow`` in both. ``x`` is a real number, of a
    floating type, and ``n`` an integer, a loop variable, an integral cell or
    a literal; ``ipow(x[i], k)`` and ``ipow(x[i], 3)``.
    """
    from loopty.arr import Arr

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
    if isinstance(x, prim.ExpressionNode) or isinstance(n, prim.ExpressionNode):
        return Call(Var("ipow"), (x, n))
    return integer_power(x, n)


def where(condition: Any, then: Any, otherwise: Any) -> Any:
    """``then`` where ``condition`` holds and ``otherwise`` where it does not.

    One value, chosen without branching the body: traced, the select
    ``(then if condition else otherwise)`` goes into the term as it is,
    and C computes only the side it chooses; natively ``then`` and
    ``otherwise`` were both computed before the call, as any call's
    arguments are. A condition of plain numbers chooses in Python.
    ``where(X <= 40.0, exp(-X), 0.0)``.
    """
    from loopty.arr import Arr

    named = ((condition, "condition"), (then, "then"), (otherwise, "otherwise"))
    for value, what in named:
        if isinstance(value, Arr) or isinstance(value, np.ndarray) and value.ndim:
            raise TypeError(
                f"loopty.math.where takes one value for its {what}, such as "
                "where(x[i] > 0, x[i], 0.0), and not an array: a kernel "
                "computes cell by cell"
            )
    if isinstance(condition, prim.ExpressionNode):
        from loopty.trace import Chosen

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
        if not isinstance(operand, prim.ExpressionNode):
            _check_integer_value(name, operand)
    if any(isinstance(operand, prim.ExpressionNode) for operand in operands):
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


def clz(a: Any) -> Any:
    """Count leading zero bits of fixed-width integer ``a`` (width when ``a == 0``)."""
    return _applied_bitwise("clz", a)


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
    from loopty.contract import CONVERSIONS, conversion_name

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
    """Explicitly cast one scalar value or traced expression to ``dtype``.

    Natively converts a Python or NumPy scalar to ``dtype`` (truncating floats
    toward zero and wrapping fixed-width integers in two's complement, matching
    C/OpenCL/CUDA/Wasm cast semantics). During kernel tracing, produces a typed
    conversion node lowering directly to ``(int8_t)(...)``, ``(uint8_t)(...)``,
    ``(int32_t)(...)``, ``(float)(...)``, ``(double)(...)``, etc.
    """
    from loopty.contract import convert_scalar

    if _holds_cells(x):
        raise TypeError(
            "loopty.math.cast takes one value, such as cast(x[i], np.int32), "
            "and not an array: a kernel computes cell by cell"
        )
    target = _normalize_cast_dtype(dtype)
    if isinstance(x, prim.ExpressionNode):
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
    """Bind a scalar value so lowering evaluates it once into a private temporary.

    Natively ``let(x)`` returns ``x`` unchanged. During tracing, ``x`` is
    recorded on the active tracer so that lowering hoists it into a single
    ``PRIVATE`` scalar temporary shared across uses within a statement and
    across statements in the same loop nest.
    """
    if _holds_cells(x):
        raise TypeError(
            "loopty.let takes a scalar value, such as let(reduce_sum(...)) "
            "or let(x[i] * y[i]), and not an array: a kernel computes cell by cell"
        )
    if isinstance(x, prim.ExpressionNode):
        from loopty.trace import current_tracer

        tracer = current_tracer()
        if tracer is not None:
            tracer.note_let(x)
    return x
