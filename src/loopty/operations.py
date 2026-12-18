"""Operations numpy defines for every input, written in C as numpy computes them.

C leaves some arithmetic undefined that numpy defines (note 20 in
``docs/loopy-notes.md``):

* integer ``a // b`` and ``a % b`` with ``b == 0`` divide by zero, which kills
  the process with ``SIGFPE``, where numpy gives ``0`` (#105); so does the
  smallest integer by ``-1``, which numpy gives as the smallest integer and
  ``0``. loopy's own floor division (``loopy_floor_div_*``) also overflows
  near the ends of the range, at ``a - (b + 1)`` for a large ``a``;
* floating ``a // b`` and ``a % b`` are not lowered by loopy at all (#104);
  numpy computes them with ``fmod`` and a correction toward the sign of the
  divisor, which is Python's;
* ``a << b`` and ``a >> b`` are undefined in C for a shift past the width or a
  negative one, and ``a << b`` for a negative ``a``; numpy gives ``0`` (or
  ``-1`` for a negative ``a`` shifted right) past the width (#107).

Each is a function of two operands of one type, defined in a preamble as
numpy's loops define it (``floor_div``, ``npy_remainder``, ``npy_divmod``,
``npy_lshift`` and ``npy_rshift``). They are emitted where loopy generates
code for the node, by :class:`NumpyArithmetic`, which loopty's targets
(:func:`loopty.lower.target_for`) use for every expression, a guard's
included: loopy's type inference never visits a guard, so a function given to
loopy as a callable is not found there. A floor division or remainder of a
non-negative integer by a positive constant, which C's ``/`` and ``%`` compute
exactly, stays C's, as loopy writes it for an index ``i // 2``.

This module's source, and that of the modules that decide what a lowered
kernel holds, is hashed into the targets' persistent hash
(:data:`CODE_DIGEST`), so loopy's cache of generated code never serves code
generated from another definition or another plan.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pymbolic.primitives as prim
from constantdict import constantdict
from loopy.codegen import SeenFunction
from loopy.expression import dtype_to_type_context
from loopy.kernel.function_interface import ScalarCallable
from loopy.symbolic import TypeCast
from loopy.types import NumpyType
from pymbolic import var
from pymbolic.primitives import Power, expr_dataclass

__all__ = [
    "CODE_DIGEST",
    "OPERATIONS",
    "LooptyIntrinsicCallable",
    "NumpyArithmetic",
    "definition",
    "intrinsic_callables",
    "intrinsic_definition",
    "numpy_arithmetic_preambles",
    "operation_name",
]

#: The operations, by the name of the C functions that compute them.
OPERATIONS = (
    "loopty_floor_div",
    "loopty_mod",
    "loopty_lshift",
    "loopty_rshift",
    "loopty_popcount",
    "loopty_clz",
    "loopty_isfinite",
    "loopty_rint",
    "loopty_exp1",
)

#: Unary math/bitwise intrinsics lowered through LooptyIntrinsicCallable and preambles.
_INTRINSIC_NAMES = frozenset({
    "loopty_popcount",
    "loopty_clz",
    "loopty_isfinite",
    "loopty_rint",
    "loopty_exp1",
})

#: numpy's integer floor division (``floor_div_@TYPE@``): ``0`` for a zero
#: divisor, and the smallest integer for the smallest integer by ``-1``, which
#: is ``0 - n`` in unsigned arithmetic, where C's ``/`` traps.
_SIGNED_FLOOR_DIV = """
{qualifier} {T} {name}({T} n, {T} d)
{{
  if (d == 0)
    return 0;
  if (d == -1)
    return ({T}) (({U}) 0 - ({U}) n);
  {T} q = n / d;
  if (((n > 0) != (d > 0)) && q * d != n)
    q -= 1;
  return q;
}}"""

#: numpy's integer remainder: ``0`` for a zero divisor and for ``-1``, and the
#: sign of the divisor otherwise.
_SIGNED_MOD = """
{qualifier} {T} {name}({T} n, {T} d)
{{
  if (d == 0 || d == -1)
    return 0;
  {T} r = n % d;
  if ((n > 0) == (d > 0) || r == 0)
    return r;
  return r + d;
}}"""

_UNSIGNED_FLOOR_DIV = """
{qualifier} {T} {name}({T} n, {T} d)
{{
  return d == 0 ? 0 : n / d;
}}"""

_UNSIGNED_MOD = """
{qualifier} {T} {name}({T} n, {T} d)
{{
  return d == 0 ? 0 : n % d;
}}"""

#: numpy's floating floor division (``npy_floor_divide``, ``npy_divmod``):
#: ``a / b`` for a zero divisor, and otherwise the quotient of ``a`` less its
#: ``fmod``, moved down by one where the remainder's sign is not the divisor's,
#: and snapped to the nearest integer.
_FLOATING_FLOOR_DIV = """
{qualifier} {T} {name}({T} a, {T} b)
{{
  if (!b)
    return a / b;
  {T} mod = fmod{f}(a, b);
  {T} div = (a - mod) / b;
  if (mod && ((b < 0) != (mod < 0)))
    div -= 1;
  if (div)
  {{
    {T} floordiv = floor{f}(div);
    if (div - floordiv > ({T}) 0.5)
      floordiv += 1;
    return floordiv;
  }}
  return copysign{f}(({T}) 0, a / b);
}}"""

#: numpy's floating remainder (``npy_remainder``): ``fmod``, moved toward the
#: divisor's sign, with a zero carrying the divisor's sign.
_FLOATING_MOD = """
{qualifier} {T} {name}({T} a, {T} b)
{{
  {T} mod = fmod{f}(a, b);
  if (!b)
    return mod;
  if (mod)
  {{
    if ((b < 0) != (mod < 0))
      mod += b;
  }}
  else
    mod = copysign{f}(({T}) 0, b);
  return mod;
}}"""

#: numpy's shifts (``npy_lshift``, ``npy_rshift``): a shift by the width or
#: more, or by a negative amount, which numpy reads as a huge unsigned one, is
#: ``0``, or ``-1`` for a negative value shifted right. A left shift is done in
#: unsigned arithmetic, which C defines for a negative value too.
_SIGNED_LSHIFT = """
{qualifier} {T} {name}({T} a, {T} b)
{{
  if (({U}) b < {bits})
    return ({T}) (({U}) a << b);
  return 0;
}}"""

_SIGNED_RSHIFT = """
{qualifier} {T} {name}({T} a, {T} b)
{{
  if (({U}) b < {bits})
    return a >> b;
  return a < 0 ? -1 : 0;
}}"""

_UNSIGNED_LSHIFT = """
{qualifier} {T} {name}({T} a, {T} b)
{{
  return b < {bits} ? a << b : 0;
}}"""

_UNSIGNED_RSHIFT = """
{qualifier} {T} {name}({T} a, {T} b)
{{
  return b < {bits} ? a >> b : 0;
}}"""

#: The definitions of each operation, by the kind of its type.
_DEFINITIONS: Mapping[str, Mapping[str, str]] = {
    "loopty_floor_div": {
        "i": _SIGNED_FLOOR_DIV,
        "u": _UNSIGNED_FLOOR_DIV,
        "f": _FLOATING_FLOOR_DIV,
    },
    "loopty_mod": {"i": _SIGNED_MOD, "u": _UNSIGNED_MOD, "f": _FLOATING_MOD},
    "loopty_lshift": {"i": _SIGNED_LSHIFT, "u": _UNSIGNED_LSHIFT},
    "loopty_rshift": {"i": _SIGNED_RSHIFT, "u": _UNSIGNED_RSHIFT},
}

#: What each operation is, for a message.
_SPELLED = {
    "loopty_floor_div": "//",
    "loopty_mod": "%",
    "loopty_lshift": "<<",
    "loopty_rshift": ">>",
}

#: Where the definitions sort among loopy's preambles: after the headers it
#: includes (``10_``), since a definition names their types.
_TAG = "11_loopty"

#: The modules whose source decides the code loopty's targets generate: the
#: definitions and the code generator that calls them, here, the plan of
#: conversions (:mod:`loopty.promotion`) and the lowering (:mod:`loopty.lower`).
_SOURCES = ("operations.py", "promotion.py", "lower.py", "isl_reading.py")


def _digest() -> str:
    """A digest of the sources in :data:`_SOURCES`.

    A module's name stands for it if its source cannot be read, and the
    definitions for this one's.
    """
    digest = hashlib.sha256()
    for name in _SOURCES:
        try:
            with open(os.path.join(os.path.dirname(__file__), name), "rb") as source:
                digest.update(source.read())
        except OSError:  # pragma: no cover - a module with no source on disk
            digest.update(name.encode())
            if name == "operations.py":
                digest.update(repr(sorted(_DEFINITIONS.items())).encode())
    return digest.hexdigest()[:16]


#: A digest of every definition, of the code generator that calls them, of
#: the modules that decide what the lowered kernel holds, and of what loopy's
#: isl reader declines in it (:mod:`loopty.isl_reading`), which loopty's
#: targets hash in, so that loopy's persistent cache serves no code another
#: version of them generated. A cache key cannot tell that by the kernel
#: alone: pymbolic's persistent hash reads a numpy scalar as the Python number
#: it equals, so a kernel that writes ``u[i] % 3`` with a ``3`` and one that
#: writes it with an ``np.uint64(3)``, which loopy types and prints otherwise
#: (``3ul``), share an entry (note 20 in ``docs/loopy-notes.md``).
CODE_DIGEST = _digest()


def operation_name(operation: str, dtype: np.dtype) -> str:
    """The name of the C function computing ``operation`` in ``dtype``."""
    return f"{operation}_{np.dtype(dtype).name}"


def definition(operation: str, dtype: np.dtype, target: Any) -> str:
    """The C definition of ``operation`` on operands of ``dtype``, for ``target``.

    An OpenCL target gets ``inline`` functions and its overloaded ``fmod``,
    ``floor`` and ``copysign``; a C one ``static inline`` functions, the
    single-precision forms for a ``float``, and the headers they need.
    """
    from loopy.target.opencl import OpenCLTarget

    dtype = np.dtype(dtype)
    opencl = isinstance(target, OpenCLTarget)
    unsigned = np.dtype(f"u{dtype.itemsize}") if dtype.kind in "iu" else dtype
    code = _DEFINITIONS[operation][dtype.kind].format(
        qualifier="inline" if opencl else "static inline",
        T=target.dtype_to_typename(NumpyType(dtype)),
        U=target.dtype_to_typename(NumpyType(unsigned)),
        name=operation_name(operation, dtype),
        bits=8 * dtype.itemsize,
        f="f" if dtype == np.float32 and not opencl else "",
    )
    if opencl:
        return code
    return "#include <stdint.h>\n#include <math.h>" + code


def _intrinsic_signature(
    name: str, arg_dtype: np.dtype, opencl: bool
) -> tuple[np.dtype, np.dtype, str]:
    """Return ``(arg_dtype, result_dtype, name_in_target)`` for a loopty intrinsic."""
    arg_dtype = np.dtype(arg_dtype)
    if name in ("loopty_popcount", "loopty_clz"):
        if arg_dtype.kind not in "iu":
            raise TypeError(f"{name} requires an integer operand, got {arg_dtype}")
        return arg_dtype, np.dtype(np.int32), operation_name(name, arg_dtype)
    if name == "loopty_isfinite":
        real = arg_dtype if arg_dtype.kind == "f" else np.dtype(np.float64)
        return real, np.dtype(np.bool_), operation_name(name, real)
    if name == "loopty_rint":
        real = arg_dtype if arg_dtype.kind == "f" else np.dtype(np.float64)
        symbol = "rintf" if (not opencl and real == np.float32) else "rint"
        return real, real, symbol
    if name == "loopty_exp1":
        real = arg_dtype if arg_dtype.kind == "f" else np.dtype(np.float64)
        return real, real, operation_name(name, real)
    raise ValueError(f"unknown loopty intrinsic {name!r}")


def intrinsic_definition(operation: str, dtype: np.dtype, target: Any) -> str:
    """The C99 / OpenCL C inline helper definition for a loopty math intrinsic."""
    from loopy.target.opencl import OpenCLTarget

    dtype = np.dtype(dtype)
    opencl = isinstance(target, OpenCLTarget)
    qualifier = "inline" if opencl else "static inline"
    t_name = target.dtype_to_typename(NumpyType(dtype))
    c_name = operation_name(operation, dtype)

    if operation == "loopty_popcount":
        if opencl:
            return (
                f"\ninline int {c_name}({t_name} x)\n"
                "{\n  return (int) popcount(x);\n}"
            )
        if dtype.itemsize == 8:
            body = "return __builtin_popcountll((unsigned long long) (uint64_t) x);"
        elif dtype.itemsize == 4:
            body = "return __builtin_popcount((uint32_t) x);"
        elif dtype.itemsize == 2:
            body = "return __builtin_popcount((unsigned int) (uint16_t) x);"
        else:
            body = "return __builtin_popcount((unsigned int) (uint8_t) x);"
        return (
            f"#include <stdint.h>\nstatic inline int32_t {c_name}({t_name} x)\n"
            f"{{\n  {body}\n}}"
        )

    if operation == "loopty_clz":
        if opencl:
            return f"\ninline int {c_name}({t_name} x)\n{{\n  return (int) clz(x);\n}}"
        if dtype.itemsize == 8:
            body = (
                "uint64_t u = (uint64_t) x;\n"
                "  return u == 0 ? 64 : __builtin_clzll((unsigned long long) u);"
            )
        elif dtype.itemsize == 4:
            body = (
                "uint32_t u = (uint32_t) x;\n"
                "  return u == 0 ? 32 : __builtin_clz(u);"
            )
        elif dtype.itemsize == 2:
            body = (
                "uint16_t u = (uint16_t) x;\n"
                "  return u == 0 ? 16 : __builtin_clz((unsigned int) u) - 16;"
            )
        else:
            body = (
                "uint8_t u = (uint8_t) x;\n"
                "  return u == 0 ? 8 : __builtin_clz((unsigned int) u) - 24;"
            )
        return (
            f"#include <stdint.h>\nstatic inline int32_t {c_name}({t_name} x)\n"
            f"{{\n  {body}\n}}"
        )

    if operation == "loopty_isfinite":
        if opencl:
            return (
                f"\ninline char {c_name}({t_name} x)\n"
                "{\n  return (char) (isfinite(x) != 0);\n}"
            )
        return (
            "#include <stdbool.h>\n#include <math.h>\n"
            f"static inline bool {c_name}({t_name} x)\n"
            "{\n  return isfinite(x) != 0;\n}"
        )

    if operation == "loopty_exp1":
        header = "" if opencl else "#include <math.h>\n"
        if dtype == np.float32:
            f = "" if opencl else "f"
            return (
                f"{header}{qualifier} float {c_name}(float x)\n"
                "{\n"
                "  if (isnan(x) || x < 0.0f)\n"
                "    return (float) NAN;\n"
                "  if (x == 0.0f)\n"
                "    return (float) INFINITY;\n"
                "  if (x <= 1.0f) {\n"
                "    float term = x;\n"
                "    float s = x;\n"
                "    for (int k = 2; k <= 12; ++k) {\n"
                "      float kf = (float) k;\n"
                "      term = -term * x / kf;\n"
                "      s += term / kf;\n"
                "    }\n"
                f"    return -0.57721566f - log{f}(x) + s;\n"
                "  }\n"
                "  if (x > 104.0f)\n"
                "    return 0.0f;\n"
                "  int depth = x <= 2.0f ? 45 : (x <= 4.0f ? 24 :\n"
                "    (x <= 10.0f ? 15 : 10));\n"
                "  float d = x + (float) (2 * depth + 1);\n"
                "  for (int k = depth; k >= 1; --k)\n"
                "    d = x + (float) (2 * k - 1) - (float) (k * k) / d;\n"
                f"  return exp{f}(-x) / d;\n"
                "}"
            )
        return (
            f"{header}{qualifier} double {c_name}(double x)\n"
            "{\n"
            "  if (isnan(x) || x < 0.0)\n"
            "    return (double) NAN;\n"
            "  if (x == 0.0)\n"
            "    return (double) INFINITY;\n"
            "  if (x <= 1.0) {\n"
            "    double term = x;\n"
            "    double s = x;\n"
            "    for (int k = 2; k <= 22; ++k) {\n"
            "      double kd = (double) k;\n"
            "      term = -term * x / kd;\n"
            "      s += term / kd;\n"
            "    }\n"
            "    return -0.57721566490153286061 - log(x) + s;\n"
            "  }\n"
            "  if (x > 746.0)\n"
            "    return 0.0;\n"
            "  int depth = x <= 2.0 ? 90 : (x <= 4.0 ? 52 :\n"
            "    (x <= 10.0 ? 32 : (x <= 40.0 ? 18 : 12)));\n"
            "  double d = x + (double) (2 * depth + 1);\n"
            "  for (int k = depth; k >= 1; --k)\n"
            "    d = x + (double) (2 * k - 1) - (double) (k * k) / d;\n"
            "  return exp(-x) / d;\n"
            "}"
        )

    raise ValueError(f"no preamble definition for intrinsic {operation!r}")


@dataclass(frozen=True, init=False)
class LooptyIntrinsicCallable(ScalarCallable):
    """Loopy scalar callable for Loopty bitwise and special math intrinsics."""

    opencl: bool

    def __init__(
        self,
        name: str,
        opencl: bool = False,
        arg_id_to_dtype: Any = None,
        arg_id_to_descr: Any = None,
        name_in_target: str | None = None,
    ) -> None:
        super().__init__(
            name,
            arg_id_to_dtype=arg_id_to_dtype,
            arg_id_to_descr=arg_id_to_descr,
            name_in_target=name_in_target,
        )
        object.__setattr__(self, "opencl", bool(opencl))

    def with_types(
        self, arg_id_to_dtype: Mapping[Any, Any], clbl_inf_ctx: Any
    ) -> tuple[LooptyIntrinsicCallable, Any]:
        given = {
            key: value
            for key, value in arg_id_to_dtype.items()
            if isinstance(key, int) and key >= 0
        }
        if 0 not in given or given[0] is None:
            return self.copy(arg_id_to_dtype=constantdict(given)), clbl_inf_ctx
        arg_dtype, res_dtype, c_name = _intrinsic_signature(
            self.name, given[0].numpy_dtype, self.opencl
        )
        typed = {0: NumpyType(arg_dtype), -1: NumpyType(res_dtype)}
        return (
            self.copy(name_in_target=c_name, arg_id_to_dtype=constantdict(typed)),
            clbl_inf_ctx,
        )

    def generate_preambles(self, target: Any) -> Iterator[tuple[str, str]]:
        if self.name == "loopty_rint":
            if not self.opencl:
                yield ("50_cmath", "#include <math.h>")
            return
        if self.arg_id_to_dtype is None or self.name_in_target is None:
            return
        arg_dtype = self.arg_id_to_dtype[0].numpy_dtype
        yield (
            f"{_TAG}_{self.name_in_target}",
            intrinsic_definition(self.name, arg_dtype, target),
        )


def intrinsic_callables(*, opencl: bool) -> dict[str, LooptyIntrinsicCallable]:
    """Return the known callable table entries for Loopty's built-in intrinsics."""
    return {
        name: LooptyIntrinsicCallable(name, opencl=opencl)
        for name in sorted(_INTRINSIC_NAMES)
    }


def numpy_arithmetic_preambles(preamble_info: Any) -> Iterator[tuple[str, str]]:
    """The definitions of the operations a kernel's code calls.

    A preamble generator, as loopy's own ``_preamble_generator`` is for its
    floor division: :class:`NumpyArithmetic` records each function it calls
    among the code generator's seen functions.
    """
    target = preamble_info.kernel.target
    for function in sorted(preamble_info.seen_functions, key=lambda f: f.c_name):
        if function.name == "loopty_complex_sqrt":
            dtype = function.result_dtypes[0].numpy_dtype
            part = "float" if dtype == np.dtype(np.complex64) else "double"
            prefix = f"c{part}"
            name = function.c_name
            yield f"{_TAG}_{name}", f"""
inline {prefix}_t {name}({prefix}_t z)
{{
  if (z.imag == 0 && !isnan(z.real)) {{
    {part} magnitude = sqrt(fabs(z.real));
    if (z.real < 0)
      return {prefix}_new(0, copysign(magnitude, z.imag));
    return {prefix}_new(magnitude, z.imag);
  }}
  return {prefix}_sqrt(z);
}}
"""
            continue
        if function.name == "loopty_signed_pow":
            base, exp = function.arg_dtypes
            signed = target.dtype_to_typename(base)
            exponent = target.dtype_to_typename(exp)
            work = "uint" if base.numpy_dtype.itemsize < 8 else "ulong"
            negative = ""
            if exp.numpy_dtype.kind == "i":
                # Preserve loopy's reciprocal-in-the-base-type behavior for
                # negative exponents, without negating the smallest exponent.
                negative = """
  if (power < 0) {
    if (value == 1) return 1;
    if (value == -1) return (power & 1) ? -1 : 1;
    return 0;
  }"""
            yield f"{_TAG}_{function.c_name}", f"""
inline {signed} {function.c_name}({signed} value, {exponent} power)
{{{negative}
  {work} factor = ({work}) value;
  {work} result = 1;
  ulong remaining = (ulong) power;
  while (remaining) {{
    if (remaining & 1) result *= factor;
    remaining >>= 1;
    factor *= factor;
  }}
  return as_{signed}((u{signed}) result);
}}
"""
            continue
        if function.name in _INTRINSIC_NAMES:
            if function.name == "loopty_rint":
                from loopy.target.opencl import OpenCLTarget

                if not isinstance(target, OpenCLTarget):
                    yield ("50_cmath", "#include <math.h>")
                continue
            arg_dtype = function.arg_dtypes[0].numpy_dtype
            yield (
                f"{_TAG}_{function.c_name}",
                intrinsic_definition(function.name, arg_dtype, target),
            )
            continue
        if function.name not in _DEFINITIONS:
            continue
        dtype = function.result_dtypes[0].numpy_dtype
        yield (
            f"{_TAG}_{function.c_name}",
            definition(function.name, dtype, target),
        )


@expr_dataclass(init=False)
class ScalarLiteral(TypeCast):
    """A Loopy constant distinguished by numpy dtype and exact bit pattern.

    The type-cast interface gives ordinary loopy mappers its result type
    and a child with no dependencies. Loopty's target and affine readers
    recover the scalar from its bits.

    loopy's type inference still types the child, and it refuses an integer
    constant outside ``int64`` ("integer constant too large"). So the bits are
    kept as signed 64-bit words: one word for a scalar of up to eight bytes,
    and for a ``complex128`` a sum of its two words, real part first, which
    loopy types as an ``int64`` too. Read unsigned, the bits of a negative
    ``float64`` such as ``-1.0`` are ``0xBFF0000000000000``, which is past
    ``int64``, and a kernel with one stopped in type inference.
    """

    mapper_method = "map_type_cast"

    @classmethod
    def of(cls, value: np.generic) -> ScalarLiteral:
        bits = np.asarray(value, dtype=value.dtype.newbyteorder("<")).tobytes()
        words = [
            int.from_bytes(bits[start:start + 8], "little", signed=True)
            for start in range(0, len(bits), 8)
        ]
        child = words[0] if len(words) == 1 else prim.Sum(tuple(words))
        return cls(value.dtype, child)

    @property
    def value(self) -> Any:
        dtype = self.type.numpy_dtype
        child = self.child
        words = child.children if isinstance(child, prim.Sum) else (child,)
        size = min(dtype.itemsize, 8)
        bits = b"".join(
            int(word).to_bytes(size, "little", signed=True) for word in words
        )
        return np.frombuffer(bits, dtype=dtype.newbyteorder("<"))[0]


class NumpyArithmetic:
    """loopy's C expression code generator, with ``//``, ``%``, ``<<``, ``>>`` numpy's.

    A mixin over ``ExpressionToCExpressionMapper`` or one of its subclasses.
    Each operation is a call of the function :func:`definition` writes, in the
    type loopy infers for the node, which the lowering has made numpy's
    (:mod:`loopty.promotion`); the call is recorded among the seen functions
    for :func:`numpy_arithmetic_preambles`.

    Index arithmetic is left to loopy, as it has always written it: a floor
    division or a remainder by a positive constant, in loopy's 32-bit index
    type, of a numerator that reads no array, which is a loop bound isl
    generates (``(1 + n) / 2``), a subscript ``x[i // 2]`` or a guard on the
    loops. loopy writes C's ``/`` for one it finds non-negative and its own
    floor division otherwise, which is exact there, since a loop variable
    and a size are far from the ends of the range.
    """

    #: Whether the target's signed arithmetic wraps round, as C's does under
    #: ``-fwrapv`` (``lower.WRAP_FLAG``); OpenCL C has no such option.
    wraps = True
    compare_complex_equality_by_parts = False

    def map_sum(self, expr: Any, type_context: Any) -> Any:
        return super().map_sum(expr, self._literal_context(expr, type_context))

    def map_product(self, expr: Any, type_context: Any) -> Any:
        return super().map_product(expr, self._literal_context(expr, type_context))

    def map_bitwise_and(self, expr: Any, type_context: Any) -> Any:
        return super().map_bitwise_and(
            expr, self._literal_context(expr, type_context)
        )

    def map_bitwise_or(self, expr: Any, type_context: Any) -> Any:
        return super().map_bitwise_or(
            expr, self._literal_context(expr, type_context)
        )
    def map_bitwise_xor(self, expr: Any, type_context: Any) -> Any:
        return super().map_bitwise_xor(
            expr, self._literal_context(expr, type_context)
        )

    def map_call(self, expr: Any, type_context: Any) -> Any:
        if (
            isinstance(expr.function, prim.Variable)
            and expr.function.name in _INTRINSIC_NAMES
            and len(expr.parameters) == 1
        ):
            name = expr.function.name
            arg = expr.parameters[0]
            raw_dtype = self.infer_type(arg).numpy_dtype
            table = self.codegen_state.callables_table
            if name in table and table[name].is_ready_for_codegen():
                from loopy.target.opencl import OpenCLTarget

                opencl = isinstance(self.kernel.target, OpenCLTarget)
                expected_arg, _, _ = _intrinsic_signature(name, raw_dtype, opencl)
                if table[name].arg_id_to_dtype[0].numpy_dtype == expected_arg:
                    return super().map_call(expr, type_context)
            from loopy.target.opencl import OpenCLTarget

            opencl = isinstance(self.kernel.target, OpenCLTarget)
            arg_dtype, res_dtype, c_name = _intrinsic_signature(name, raw_dtype, opencl)
            arg_type = NumpyType(arg_dtype)
            res_type = NumpyType(res_dtype)
            self.codegen_state.seen_functions.add(
                SeenFunction(name, c_name, (arg_type,), (res_type,))
            )
            context = dtype_to_type_context(self.kernel.target, arg_type)
            return var(c_name)(self.rec(arg, context, arg_type))
        return super().map_call(expr, type_context)

    def map_comparison(self, expr: Any, type_context: Any) -> Any:
        """A comparison, its literals written as :meth:`_literal_context` says.

        loopy writes the operands of a comparison in the type it infers for
        their difference, which is a double for a ``uint64`` beside a signed
        integer: ``u[i] == 9007199254740993`` was written ``u[i] ==
        9007199254740992.0``, true at ``2**53``, where numpy compares exactly
        and the compiled run compares the integers so too (#122).
        """
        if self.compare_complex_equality_by_parts or expr.operator not in ("==", "!="):
            # Adding has the same promotion as subtracting. Constructing the
            # difference first would negate a literal -2**63 into +2**63.
            common = self.infer_type(expr.left + expr.right)
            if common.is_complex():
                return self._complex_comparison(expr, common)
        context = self._literal_context(
            expr, type_context, (expr.left, expr.right), expr.left - expr.right
        )
        return type(expr)(
            self.rec(expr.left, context), expr.operator, self.rec(expr.right, context)
        )

    def _complex_projection_names(self, common: Any) -> tuple[str, str]:
        suffix = "f" if common.numpy_dtype == np.dtype(np.complex64) else ""
        return f"creal{suffix}", f"cimag{suffix}"

    def _complex_comparison(self, expr: Any, common: Any) -> Any:
        """Compare the scalar real parts first and use the imaginary parts on ties."""
        context = dtype_to_type_context(self.kernel.target, common)
        real = NumpyType(np.dtype(common.numpy_dtype.type(0).real.dtype))
        re_name, im_name = self._complex_projection_names(common)

        def parts(operand: Any) -> tuple[Any, Any]:
            if isinstance(operand, complex | np.complexfloating):
                kind = real.numpy_dtype.type
                return self.rec(kind(operand.real), context), self.rec(
                    kind(operand.imag), context
                )
            if self.infer_type(operand).is_complex():
                value = self.rec(operand, context, common)
                return var(re_name)(value), var(im_name)(value)
            return self.rec(operand, context, real), 0

        a, b = parts(expr.left)
        c, d = parts(expr.right)
        op = expr.operator
        if op in ("==", "!="):
            combine = prim.LogicalAnd if op == "==" else prim.LogicalOr
            return combine((prim.Comparison(a, op, c), prim.Comparison(b, op, d)))
        # NumPy's scalar comparison consults the imaginary parts on real
        # ties alone. A NaN in the compared part makes the relation false.
        return prim.LogicalOr((
            prim.Comparison(a, op[0], c),
            prim.LogicalAnd((prim.Comparison(a, "==", c), prim.Comparison(b, op, d))),
        ))

    def _literal_context(
        self,
        expr: Any,
        type_context: Any,
        children: Any = None,
        whole: Any = None,
    ) -> Any:
        """The type context a sum, product or ``^`` writes its literals in.

        loopy writes a Python number in the type context it is handed, and
        hands an operation's operands the context of the place the operation
        stands in: the assignment's, for its right-hand side. So ``k[i] + 3``
        of an integer ``k`` stored into a real was written ``k[i] + 3.0``,
        which C computes in double, rounding past ``2**53`` and never wrapping
        round where numpy's integer sum does, ``-1 * k[i]`` was ``-1.0 *
        k[i]``, ``k[i] ^ 3`` was ``k[i] ^ 3.0``, which C refuses, and ``-1 *
        x[i]`` of a ``float32`` ``x`` was ``-1.0 * x[i]``, a double. An
        operation whose operands are all integers, literals or not, writes its
        literals as integers, and any other in the type of its operands that
        are no Python number, beside which numpy takes a Python int into their
        type, and a Python float into a real one (note 25 in
        ``docs/loopy-notes.md``). Not in loopy's type
        for the whole operation, which types an integer literal of 32 bits or
        more as an ``int64``, and a ``float32`` beside one as a double: ``2**62
        * x[i]`` of a ``float32`` ``x`` was written with a double
        ``4.611686018427388e+18``, which C multiplied in double, where numpy's
        ``float32`` product is infinite at ``x[i] = 3e38``.
        """
        from loopty.promotion import _loopy_result

        children = expr.children if children is None else children
        whole = expr if whole is None else whole
        if all(
            isinstance(child, int | np.integer)
            or self.infer_type(child).is_integral()
            for child in children
        ):
            return "i"

        def number(child: Any) -> bool:
            return isinstance(child, int | float | complex) and not isinstance(
                child, np.generic
            )

        numbers = [child for child in children if number(child)]
        typed = [
            self.infer_type(child).numpy_dtype
            for child in children
            if not number(child)
        ]
        dtype = typed[0] if typed else None
        for other in typed[1:]:
            dtype = _loopy_result(dtype, other)
        # A Python float or complex makes the operation a real or a complex
        # one, as numpy takes it: 2.5 beside a loop variable is a double, and
        # loopy writes a real in the integer context as its integer part.
        reals = [value for value in numbers if not isinstance(value, int)]
        if reals:
            dtype = np.result_type(*(() if dtype is None else (dtype,)), *reals)
        own = dtype_to_type_context(
            self.kernel.target,
            self.infer_type(whole) if dtype is None else NumpyType(dtype),
        )
        return own if own is not None else type_context

    def map_constant(self, expr: Any, type_context: Any) -> Any:
        """A ``uint32`` literal as C's ``unsigned int``, ``3u``, a narrower one ``3``.

        loopy gives every integer literal of a type wider than 31 bits an
        ``l``, so an ``np.uint32(3)`` was ``3ul``, an ``unsigned long``, and
        ``u[i] + 3ul`` of a ``uint32`` ``u`` was computed in 64 bits, where
        numpy wraps round at ``2**32`` (#122). It gives every unsigned one a
        ``u`` too, so an ``np.uint8(3)`` or an ``np.uint16(3)`` was ``3u``,
        an ``unsigned int``, where C's integer promotion makes an ``int`` of
        a value of either type, as :mod:`loopty.promotion` types it: ``a[i]
        + np.uint16(3)`` of an ``int8`` ``a`` was ``4294967294`` compiled at
        ``a[i] = -5``, and ``a[i] < np.uint8(3)`` false, where numpy computes
        ``-2`` and true. Such a literal is written as that ``int``, ``3``.

        The smallest ``int32`` and ``int64`` have no literal in C: ``-2147483648``
        is the negation of ``2147483648``, a ``long``, so ``k[i] +
        -2147483648`` of an ``int32`` ``k`` was computed in 64 bits, where
        numpy wraps round in ``int32`` (#151), and ``9223372036854775808`` fits
        no signed type at all, which GCC reads in 128 bits with a warning and
        clang as an ``unsigned long``. Each is written as C writes ``INT_MIN``,
        ``(-2147483647 - 1)``, and ``(-9223372036854775807l - 1)``, in the type
        loopy gives it (:func:`_smallest`), where the target wraps round a
        signed sum (:attr:`wraps`). OpenCL expressions compute the sum in
        unsigned arithmetic and reinterpret its bits in the signed dtype.
        """
        from loopy.symbolic import Literal

        if isinstance(expr, np.uint8 | np.uint16 | np.uint32):
            suffix = "u" if isinstance(expr, np.uint32) else ""
            return Literal(f"{int(expr)}{suffix}")
        if isinstance(expr, np.float16):
            val = float(expr)
            if np.isnan(val):
                return Literal("(half)(NAN)")
            if np.isinf(val):
                return Literal("(half)(-INFINITY)" if val < 0 else "(half)(INFINITY)")
            return Literal(f"(half)({val!r}f)")
        if isinstance(expr, float) and type_context is None:
            if np.isnan(expr):
                return Literal("NAN")
            if np.isinf(expr):
                return Literal("-INFINITY" if expr < 0 else "INFINITY")
            return Literal(f"{expr!r}f")
        smallest = _smallest(expr, type_context) if self.wraps else None
        if smallest is not None:
            return Literal(smallest)
        return super().map_constant(expr, type_context)

    def map_type_cast(self, expr: Any, type_context: Any) -> Any:
        """A conversion, written out where loopy would leave it out.

        loopy writes a cast only where the type it infers for the operand is
        not the one cast to. It infers ``int8`` for ``a[i] * a[i]`` of an
        ``int8`` ``a``, which C computes as an ``int`` (its integer
        promotion), so the conversion back into ``int8`` that numpy's
        arithmetic in that type stands for (:mod:`loopty.promotion`, #122) was
        left out. A conversion into an integer narrower than ``int`` is
        always written.
        """
        if isinstance(expr, ScalarLiteral):
            return self.map_constant(expr.value, type_context)
        dtype = expr.type.numpy_dtype
        if dtype.kind in "iu" and dtype.itemsize < 4:
            registry = self.codegen_state.ast_builder.target.get_dtype_registry()
            cast = var(f"({registry.dtype_to_ctype(expr.type)}) ")
            return cast(self.rec(expr.child, type_context))
        return super().map_type_cast(expr, type_context)

    def map_power(self, expr: Any, type_context: Any) -> Any:
        if isinstance(expr.exponent, ScalarLiteral):
            expr = Power(expr.base, expr.exponent.value)
        return super().map_power(expr, type_context)

    def map_floor_div(self, expr: Any, type_context: Any) -> Any:
        return self._numpy_operation(
            "loopty_floor_div", expr, type_context, expr.numerator, expr.denominator
        )

    def map_remainder(self, expr: Any, type_context: Any) -> Any:
        return self._numpy_operation(
            "loopty_mod", expr, type_context, expr.numerator, expr.denominator
        )

    def map_left_shift(self, expr: Any, type_context: Any) -> Any:
        return self._numpy_operation(
            "loopty_lshift", expr, type_context, expr.shiftee, expr.shift
        )

    def map_right_shift(self, expr: Any, type_context: Any) -> Any:
        return self._numpy_operation(
            "loopty_rshift", expr, type_context, expr.shiftee, expr.shift
        )

    def _numpy_operation(
        self, operation: str, expr: Any, type_context: Any, left: Any, right: Any
    ) -> Any:
        dtype = self.infer_type(expr).numpy_dtype
        if dtype.kind == "b":
            # C's integer promotion: a truth value is computed as an int.
            dtype = np.dtype(np.int32)
        if dtype.kind not in _DEFINITIONS[operation]:
            raise TypeError(
                f"{_SPELLED[operation]} of {dtype} operands has no definition "
                "here, and numpy refuses it natively"
            )
        if operation in _LOOPYS and self._index_arithmetic(dtype, left, right):
            return getattr(super(), _LOOPYS[operation])(expr, type_context)
        typ = NumpyType(dtype)
        name = operation_name(operation, dtype)
        self.codegen_state.seen_functions.add(
            SeenFunction(operation, name, (typ, typ), (typ,))
        )
        context = dtype_to_type_context(self.kernel.target, typ)
        return var(name)(self.rec(left, context, typ), self.rec(right, context, typ))

    def _index_arithmetic(
        self, dtype: np.dtype, numerator: Any, denominator: Any
    ) -> bool:
        """Whether a division is index arithmetic, which loopy writes exactly.

        A positive constant divisor, loopy's index type, and a numerator that
        reads no array, a scalar temporary such as a row's length included;
        see the class.
        """
        if dtype != self.kernel.index_dtype.numpy_dtype:
            return False
        if not isinstance(denominator, int | np.integer) or denominator <= 0:
            return False
        from loopy.kernel.array import ArrayBase
        from loopy.symbolic import get_dependencies

        kernel = self.kernel
        arrays = {arg.name for arg in kernel.args if isinstance(arg, ArrayBase)}
        arrays |= {
            name
            for name, temporary in kernel.temporary_variables.items()
            if temporary.shape
        }
        return not (get_dependencies(numerator) & arrays)


def _smallest(expr: Any, type_context: Any) -> str | None:
    """How C writes the smallest ``int32`` or ``int64``, where ``expr`` is one.

    loopy types a Python int by its value, as an ``int32`` where one holds it
    and an ``int64`` otherwise, and writes it as an integer in an integer
    context or none; in a real one it writes a real, which this leaves to it.
    """
    if isinstance(expr, bool | np.bool_) or not isinstance(expr, int | np.integer):
        return None
    if not isinstance(expr, np.integer) and type_context in ("f", "d"):
        return None
    value = int(expr)
    if value == -(2**31) and not isinstance(expr, np.int64):
        return "(-2147483647 - 1)"
    if value == -(2**63):
        return "(-9223372036854775807l - 1)"
    return None


#: The method of loopy's code generator for an operation it writes itself,
#: as index arithmetic; see :class:`NumpyArithmetic`.
_LOOPYS = {"loopty_floor_div": "map_floor_div", "loopty_mod": "map_remainder"}
