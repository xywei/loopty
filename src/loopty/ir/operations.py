"""Operations numpy defines for every input, written in C as numpy computes them."""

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

from loopty.ir.expr import (
    ADD_TYPES,
    VAR_TYPES,
)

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
    "loopty_popcount32",
    "loopty_popcount64",
    "loopty_clz",
    "loopty_clz32",
    "loopty_clz64",
    "loopty_from_bf16",
    "loopty_isfinite",
    "loopty_rint",
    "loopty_exp1",
)

#: Unary math/bitwise intrinsics lowered through LooptyIntrinsicCallable and preambles.
_INTRINSIC_NAMES = frozenset({
    "loopty_popcount",
    "loopty_popcount32",
    "loopty_popcount64",
    "loopty_clz",
    "loopty_clz32",
    "loopty_clz64",
    "loopty_from_bf16",
    "loopty_isfinite",
    "loopty_rint",
    "loopty_exp1",
    "loopty_subgroup_lane_id",
    "loopty_subgroup_ballot",
})

#: Zero-argument intrinsics (no input operand).
_ZERO_ARG_INTRINSICS = frozenset({
    "loopty_subgroup_lane_id",
})

#: The float32 number the bits of a binary16 number mean. clang turns a loop over the
#: first form into VCVTPH2PS, which has no mode that flushes a subnormal (Intel SDM,
#: volume 2, VCVTPH2PS: "MXCSR.DAZ is ignored"). gcc converts one number at a time with
#: it, and vectorizes the second form instead, which is C99: the exponent is moved from
#: a bias of 15 to one of 127, once more for an infinity or a nan, and a subnormal is
#: put behind the leading bit of 2**-14, which is then taken away.
_FROM_FP16 = """#include <stdint.h>
#include <string.h>
typedef uint16_t loopty_fp16_bits;
static inline float {name}(loopty_fp16_bits h)
{{
#if defined(__F16C__) && defined(__clang__) && __clang_major__ >= 15
  _Float16 x;
  memcpy(&x, &h, sizeof x);
  return (float) x;
#else
  uint32_t const m = (uint32_t) (h & 0x7fffu) << 13;
  uint32_t const small = 0u - (uint32_t) (m < 0x00800000u);
  uint32_t const top = 0u - (uint32_t) (m >= 0x0f800000u);
  uint32_t low = m + 0x38800000u, u;
  float f;
  memcpy(&f, &low, sizeof f);
  f -= 6.103515625e-05f;
  memcpy(&low, &f, sizeof f);
  u = (low & small) | ((m + 0x38000000u + (top & 0x38000000u)) & ~small);
  u |= (uint32_t) (h & 0x8000u) << 16;
  memcpy(&f, &u, sizeof f);
  return f;
#endif
}}"""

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
#: conversions (:mod:`loopty.ir.promotion`), the lowering
#: (:mod:`loopty.backends.lower`), the targets that print it
#: (:mod:`loopty.backends.targets`) and the names it may declare
#: (:mod:`loopty.backends.names`).
_SOURCES = (
    "ir/operations.py",
    "ir/library.py",
    "ir/promotion.py",
    "ir/subgroup.py",
    "backends/lower",
    "backends/names.py",
    "backends/targets.py",
    "backends/widths.py",
    "verify/isl_reading.py",
)


def _digest() -> str:
    """A digest of the sources in :data:`_SOURCES`."""
    digest = hashlib.sha256()
    pkg_root = os.path.dirname(os.path.dirname(__file__))
    for name in _SOURCES:
        full_path = os.path.join(pkg_root, name)
        try:
            if os.path.isdir(full_path):
                for entry in sorted(os.listdir(full_path)):
                    if entry.endswith(".py"):
                        with open(os.path.join(full_path, entry), "rb") as source:
                            digest.update(source.read())
            else:
                with open(full_path, "rb") as source:
                    digest.update(source.read())
        except OSError:  # pragma: no cover - a module with no source on disk
            digest.update(name.encode())
            if name == "ir/operations.py":
                digest.update(repr(sorted(_DEFINITIONS.items())).encode())
    return digest.hexdigest()[:16]


#: A digest of every definition, of the code generator that calls them, of
#: the modules that decide what the lowered kernel holds, and of what loopy's
#: isl reader declines in it (:mod:`loopty.verify.isl_reading`), which loopty's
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


def for_device(code: str) -> str:
    """The C text of a helper as CUDA's device code calls it, with ``__device__``."""
    return code.replace("static inline", "static __device__ inline")


def definition(operation: str, dtype: np.dtype, target: Any) -> str:
    """The C definition of ``operation`` on operands of ``dtype``, for ``target``."""
    from loopy.target.cuda import CudaTarget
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
    if isinstance(target, CudaTarget):
        code = for_device(code)
    return "#include <stdint.h>\n#include <math.h>" + code


def _intrinsic_signature(
    name: str, arg_dtype: np.dtype, opencl: bool
) -> tuple[np.dtype, np.dtype, str]:
    """Return ``(arg_dtype, result_dtype, name_in_target)`` for a loopty intrinsic."""
    arg_dtype = np.dtype(arg_dtype)
    if name in _ZERO_ARG_INTRINSICS:
        return np.dtype(np.int32), np.dtype(np.int32), name
    if name == "loopty_subgroup_ballot":
        return np.dtype(np.int32), np.dtype(np.uint32), name
    if name in (
        "loopty_popcount",
        "loopty_popcount32",
        "loopty_popcount64",
        "loopty_clz",
        "loopty_clz32",
        "loopty_clz64",
    ):
        if arg_dtype.kind not in "iu":
            raise TypeError(f"{name} requires an integer operand, got {arg_dtype}")
        return arg_dtype, np.dtype(np.int32), operation_name(name, arg_dtype)
    if name == "loopty_from_bf16":
        if arg_dtype != np.uint16:
            raise TypeError(f"from_bf16 takes the bits as a uint16, not {arg_dtype}")
        return arg_dtype, np.dtype(np.float32), operation_name(name, arg_dtype)
    if name == "loopty_isfinite":
        real = arg_dtype if arg_dtype.kind == "f" else np.dtype(np.float64)
        if real == np.float16:
            # CUDA has no isfinite of a half, and OpenCL no parameter of that type.
            real = np.dtype(np.float32)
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
    """The C99, OpenCL C or CUDA helper that computes a loopty math intrinsic.

    ``__popc`` and ``__clz`` and their ``ll`` forms are in NVIDIA's "CUDA Math API
    Reference", "Integer Intrinsics". It does not say what ``__clz(0)`` is, and as
    for C the helper does not ask.
    """
    from loopy.target.cuda import CudaTarget
    from loopy.target.opencl import OpenCLTarget

    dtype = np.dtype(dtype)
    opencl = isinstance(target, OpenCLTarget)
    cuda = isinstance(target, CudaTarget)
    qualifier = "inline" if opencl else "static inline"
    if cuda:
        qualifier = "static __device__ inline"
    popcount = "__popc" if cuda else "__builtin_popcount"
    clz = "__clz" if cuda else "__builtin_clz"
    t_name = target.dtype_to_typename(NumpyType(dtype))
    c_name = operation_name(operation, dtype)

    if operation == "loopty_popcount":
        if opencl:
            return (
                f"\ninline int {c_name}({t_name} x)\n"
                "{\n  return (int) popcount(x);\n}"
            )
        if dtype.itemsize == 8:
            body = f"return {popcount}ll((unsigned long long) (uint64_t) x);"
        elif dtype.itemsize == 4:
            body = f"return {popcount}((uint32_t) x);"
        elif dtype.itemsize == 2:
            body = f"return {popcount}((unsigned int) (uint16_t) x);"
        else:
            body = f"return {popcount}((unsigned int) (uint8_t) x);"
        return (
            f"#include <stdint.h>\n{qualifier} int32_t {c_name}({t_name} x)\n"
            f"{{\n  {body}\n}}"
        )

    if operation == "loopty_popcount32":
        if opencl:
            return (
                f"\ninline int {c_name}({t_name} x)\n"
                "{\n  return (int) popcount((uint) x);\n}"
            )
        body = f"return {popcount}((unsigned int) (uint32_t) x);"
        return (
            f"#include <stdint.h>\n{qualifier} int32_t {c_name}({t_name} x)\n"
            f"{{\n  {body}\n}}"
        )

    if operation == "loopty_popcount64":
        if opencl:
            return (
                f"\ninline int {c_name}({t_name} x)\n"
                "{\n  return (int) popcount((ulong) x);\n}"
            )
        body = f"return {popcount}ll((unsigned long long) (uint64_t) x);"
        return (
            f"#include <stdint.h>\n{qualifier} int32_t {c_name}({t_name} x)\n"
            f"{{\n  {body}\n}}"
        )

    if operation == "loopty_from_bf16":
        if opencl:
            body = "return as_float(((uint) h) << 16);"
        elif cuda:
            body = "return __uint_as_float(((unsigned int) h) << 16);"
        else:
            body = (
                "uint32_t const u = (uint32_t) h << 16;\n  float f;\n"
                "  memcpy(&f, &u, sizeof f);\n  return f;"
            )
        text = f"{qualifier} float {c_name}({t_name} h)\n{{\n  {body}\n}}"
        plain = not opencl and not cuda
        return ("#include <stdint.h>\n#include <string.h>\n" if plain else "") + text

    if operation == "loopty_clz":
        if opencl:
            return f"\ninline int {c_name}({t_name} x)\n{{\n  return (int) clz(x);\n}}"
        if dtype.itemsize == 8:
            body = (
                "uint64_t u = (uint64_t) x;\n"
                f"  return u == 0 ? 64 : {clz}ll((unsigned long long) u);"
            )
        elif dtype.itemsize == 4:
            body = (
                "uint32_t u = (uint32_t) x;\n"
                f"  return u == 0 ? 32 : {clz}(u);"
            )
        elif dtype.itemsize == 2:
            body = (
                "uint16_t u = (uint16_t) x;\n"
                f"  return u == 0 ? 16 : {clz}((unsigned int) u) - 16;"
            )
        else:
            body = (
                "uint8_t u = (uint8_t) x;\n"
                f"  return u == 0 ? 8 : {clz}((unsigned int) u) - 24;"
            )
        return (
            f"#include <stdint.h>\n{qualifier} int32_t {c_name}({t_name} x)\n"
            f"{{\n  {body}\n}}"
        )

    if operation == "loopty_clz32":
        if opencl:
            return (
                f"\ninline int {c_name}({t_name} x)\n"
                "{\n  return (int) clz((uint) x);\n}"
            )
        if cuda:
            body = (
                "uint32_t u = (uint32_t) x;\n"
                "  return u == 0 ? 32 : __clz((int) u);"
            )
        else:
            body = (
                "uint32_t u = (uint32_t) x;\n"
                "  return u == 0 ? 32 : __builtin_clz(u);"
            )
        return (
            f"#include <stdint.h>\n{qualifier} int32_t {c_name}({t_name} x)\n"
            f"{{\n  {body}\n}}"
        )

    if operation == "loopty_clz64":
        if opencl:
            return (
                f"\ninline int {c_name}({t_name} x)\n"
                "{\n  return (int) clz((ulong) x);\n}"
            )
        if cuda:
            body = (
                "uint64_t u = (uint64_t) x;\n"
                "  return u == 0 ? 64 : __clzll((long long) u);"
            )
        else:
            body = (
                "uint64_t u = (uint64_t) x;\n"
                "  return u == 0 ? 64 : __builtin_clzll((unsigned long long) u);"
            )
        return (
            f"#include <stdint.h>\n{qualifier} int32_t {c_name}({t_name} x)\n"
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
            f"{qualifier} bool {c_name}({t_name} x)\n"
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

    if operation == "loopty_subgroup_lane_id":
        if opencl:
            return (
                "\nstatic inline __attribute__((always_inline)) "
                "int loopty_subgroup_lane_id(void)\n"
                "{\n  return (int) (get_local_id(0) & 31);\n}"
            )
        if cuda:
            return (
                "#include <stdint.h>\n"
                "static __device__ inline int32_t loopty_subgroup_lane_id(void)\n"
                "{\n  return (int32_t) (threadIdx.x & 31);\n}"
            )
        return (
            "#include <stdint.h>\n"
            "static inline int32_t loopty_subgroup_lane_id(void)\n"
            "{\n  return 0;\n}"
        )

    if operation == "loopty_subgroup_ballot":
        if opencl:
            return (
                "\nstatic inline __attribute__((always_inline)) "
                "uint loopty_subgroup_ballot(int pred, __local uint *sg_buf)\n"
                "{\n"
                "  uint mask = 0u;\n"
                "#if defined(cl_khr_subgroup_ballot) && defined(cl_khr_subgroups) "
                "&& !defined(LOOPTY_OPENCL_NO_SUBGROUP_BALLOT)\n"
                "  if (get_sub_group_size() == 32u) {\n"
                "    mask = sub_group_ballot(pred).x;\n"
                "  } else {\n"
                "#endif\n"
                "    uint sg_lid = (uint) get_local_id(0);\n"
                "    uint warp = sg_lid >> 5;\n"
                "    uint lane = sg_lid & 31u;\n"
                "    sg_buf[sg_lid] = (pred != 0) ? (1u << lane) : 0u;\n"
                "    barrier(CLK_LOCAL_MEM_FENCE);\n"
                "    uint base = warp << 5;\n"
                "    uint active = (uint) get_local_size(0) - base;\n"
                "    if (active > 32u) {\n"
                "      active = 32u;\n"
                "    }\n"
                "    for (uint l = 0u; l < active; ++l) {\n"
                "      mask |= sg_buf[base + l];\n"
                "    }\n"
                "    barrier(CLK_LOCAL_MEM_FENCE);\n"
                "#if defined(cl_khr_subgroup_ballot) && defined(cl_khr_subgroups) "
                "&& !defined(LOOPTY_OPENCL_NO_SUBGROUP_BALLOT)\n"
                "  }\n"
                "#endif\n"
                "  return mask;\n"
                "}"
            )
        if cuda:
            return (
                "#include <stdint.h>\n"
                "static __device__ inline uint32_t "
                "loopty_subgroup_ballot(int32_t pred)\n"
                "{\n  return (uint32_t) __ballot_sync(0xFFFFFFFFu, (int) pred);\n}"
            )
        return (
            "#include <stdint.h>\n"
            "static inline uint32_t loopty_subgroup_ballot(int32_t pred)\n"
            "{\n  return pred != 0 ? 1u : 0u;\n}"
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
        if self.name in _ZERO_ARG_INTRINSICS:
            _, res_dtype, c_name = _intrinsic_signature(
                self.name, np.dtype(np.int32), self.opencl
            )
            typed = {-1: NumpyType(res_dtype)}
            return (
                self.copy(name_in_target=c_name, arg_id_to_dtype=constantdict(typed)),
                clbl_inf_ctx,
            )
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
        if self.name in _ZERO_ARG_INTRINSICS:
            yield (
                f"{_TAG}_{self.name_in_target}",
                intrinsic_definition(self.name, np.dtype(np.int32), target),
            )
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
    """The definitions of the operations a kernel's code calls."""
    target = preamble_info.kernel.target
    for function in sorted(preamble_info.seen_functions, key=lambda f: f.c_name):
        if function.name == "loopty_from_fp16":
            yield f"{_TAG}_{function.c_name}", _FROM_FP16.format(name=function.c_name)
            continue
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
            arg_dtype = (
                np.dtype(np.int32)
                if function.name in _ZERO_ARG_INTRINSICS or not function.arg_dtypes
                else function.arg_dtypes[0].numpy_dtype
            )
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
    """A Loopy constant distinguished by numpy dtype and exact bit pattern."""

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
        words = child.children if isinstance(child, ADD_TYPES) else (child,)
        size = min(dtype.itemsize, 8)
        bits = b"".join(
            int(word).to_bytes(size, "little", signed=True) for word in words
        )
        return np.frombuffer(bits, dtype=dtype.newbyteorder("<"))[0]


class NumpyArithmetic:
    """loopy's C expression code generator, with ``//``, ``%``, ``<<``, ``>>`` numpy's.
    """

    #: Whether the target's signed arithmetic wraps round, as C's does under
    #: ``-fwrapv`` (``toolchain.WRAP_FLAG``); OpenCL C has no such option.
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
            isinstance(expr.function, VAR_TYPES)
            and expr.function.name in _ZERO_ARG_INTRINSICS
            and not expr.parameters
        ):
            name = expr.function.name
            res_type = NumpyType(np.dtype(np.int32))
            self.codegen_state.seen_functions.add(
                SeenFunction(name, name, (), (res_type,))
            )
            return var(name)()
        if (
            isinstance(expr.function, VAR_TYPES)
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
        """A comparison, its literals written as :meth:`_literal_context` says."""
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
        """The type context a sum, product or ``^`` writes its literals in."""
        from loopty.ir.promotion import _loopy_result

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
        """A conversion, written out where loopy would leave it out."""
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
        if dtype == np.float16:
            # numpy computes these in float32 too, and rounds the result. The
            # operands are float32 already where a target reads float16.
            dtype = np.dtype(np.float32)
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
        """Whether a division is index arithmetic, which loopy writes exactly."""
        index = self.kernel.index_dtype.numpy_dtype
        # loopy types a size as an int32, also in a kernel whose indices are int64.
        if dtype != index and (dtype, index) != (np.int32, np.int64):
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
    """How C writes the smallest ``int32`` or ``int64``, where ``expr`` is one."""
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
