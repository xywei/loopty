# SPDX-License-Identifier: MIT
"""Scalar, vector, complex, and address-space type system for LIR."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_REGION_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_.+]*$")

_VALID_SCALARS = frozenset(
    {
        "f32",
        "f64",
        "i8",
        "i16",
        "i32",
        "i64",
        "u8",
        "u16",
        "u32",
        "u64",
        "bool",
        "complex64",
        "complex128",
    }
)
_SCALAR_ALIASES: dict[str, str] = {
    "c64": "complex64",
    "c128": "complex128",
}
_FLOAT_SCALARS = frozenset({"f32", "f64"})
_COMPLEX_SCALARS = frozenset({"complex64", "complex128"})
_INT_SCALARS = frozenset({"i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64"})
_SIGNED_INT_SCALARS = frozenset({"i8", "i16", "i32", "i64"})

_SCALAR_TO_C: dict[str, str] = {
    "f32": "float",
    "f64": "double",
    "i8": "int8_t",
    "i16": "int16_t",
    "i32": "int32_t",
    "i64": "int64_t",
    "u8": "uint8_t",
    "u16": "uint16_t",
    "u32": "uint32_t",
    "u64": "uint64_t",
    "bool": "bool",
    "complex64": "float",
    "complex128": "double",
}

_SCALAR_BYTES: dict[str, int] = {
    "f32": 4,
    "f64": 8,
    "i8": 1,
    "i16": 2,
    "i32": 4,
    "i64": 8,
    "u8": 1,
    "u16": 2,
    "u32": 4,
    "u64": 8,
    "bool": 1,
    "complex64": 8,
    "complex128": 16,
}

_VALID_UNARY_OPS = frozenset(
    {"-", "!", "~", "conj", "real", "imag", "cabs", "cexp", "cexp_i"}
)
_ARITH_BINARY_OPS = frozenset({"+", "-", "*", "/", "//", "%", "min", "max", "pow"})
_BITWISE_BINARY_OPS = frozenset({"&", "|", "^", "<<", ">>"})
_COMPLEX_ARITH_BINARY_OPS = frozenset({"+", "-", "*", "/"})
_CMP_BINARY_OPS = frozenset({"==", "!=", "<", "<=", ">", ">="})
_COMPLEX_CMP_BINARY_OPS = frozenset({"==", "!="})
_LOGIC_BINARY_OPS = frozenset({"&&", "||"})
_VALID_BINARY_OPS = (
    _ARITH_BINARY_OPS | _BITWISE_BINARY_OPS | _CMP_BINARY_OPS | _LOGIC_BINARY_OPS
)
_VALID_ATOMIC_OPS = frozenset({"add", "min", "max", "and", "or", "xor", "xchg"})
_VALID_STORE_OPS = frozenset({"+", "-", "*", "/"})


class AddressSpace(Enum):
    """Memory address space for LIR buffers, allocations, and barriers."""

    GLOBAL = "global"
    SHARED = "shared"
    PRIVATE = "private"
    CONSTANT = "constant"


@dataclass(frozen=True)
class LIRType:
    """Scalar or fixed-width vector type in the LIR dialect."""

    scalar: str
    lanes: int = 1

    def __post_init__(self) -> None:
        norm = _SCALAR_ALIASES.get(self.scalar, self.scalar)
        if norm != self.scalar:
            object.__setattr__(self, "scalar", norm)
        if self.scalar not in _VALID_SCALARS:
            raise ValueError(
                f"Unsupported LIR scalar type {self.scalar!r}; "
                f"expected one of {sorted(_VALID_SCALARS)}"
            )
        if (
            not isinstance(self.lanes, int)
            or isinstance(self.lanes, bool)
            or self.lanes < 1
        ):
            raise ValueError(
                f"LIRType lanes must be a positive int, got {self.lanes!r}"
            )

    @property
    def is_float(self) -> bool:
        return self.scalar in _FLOAT_SCALARS

    @property
    def is_complex(self) -> bool:
        return self.scalar in _COMPLEX_SCALARS

    @property
    def component_type(self) -> LIRType:
        """Underlying real scalar type for complex types (or ``self`` otherwise)."""
        if self.scalar == "complex64":
            return LIRType("f32", self.lanes)
        if self.scalar == "complex128":
            return LIRType("f64", self.lanes)
        return self

    @property
    def is_int(self) -> bool:
        return self.scalar in _INT_SCALARS

    @property
    def is_signed(self) -> bool:
        return (
            self.scalar in _SIGNED_INT_SCALARS or self.is_float or self.is_complex
        )

    @property
    def is_bool(self) -> bool:
        return self.scalar == "bool"

    @property
    def is_vector(self) -> bool:
        return self.lanes > 1

    @property
    def c_type(self) -> str:
        return _SCALAR_TO_C[self.scalar]

    @property
    def byte_width(self) -> int:
        return _SCALAR_BYTES[self.scalar] * self.lanes

    def with_lanes(self, lanes: int) -> LIRType:
        return LIRType(self.scalar, lanes)

    @classmethod
    def f32(cls, lanes: int = 1) -> LIRType:
        return cls("f32", lanes)

    @classmethod
    def f64(cls, lanes: int = 1) -> LIRType:
        return cls("f64", lanes)

    @classmethod
    def i8(cls, lanes: int = 1) -> LIRType:
        return cls("i8", lanes)

    @classmethod
    def i16(cls, lanes: int = 1) -> LIRType:
        return cls("i16", lanes)

    @classmethod
    def i32(cls, lanes: int = 1) -> LIRType:
        return cls("i32", lanes)

    @classmethod
    def i64(cls, lanes: int = 1) -> LIRType:
        return cls("i64", lanes)

    @classmethod
    def u8(cls, lanes: int = 1) -> LIRType:
        return cls("u8", lanes)

    @classmethod
    def u16(cls, lanes: int = 1) -> LIRType:
        return cls("u16", lanes)

    @classmethod
    def u32(cls, lanes: int = 1) -> LIRType:
        return cls("u32", lanes)

    @classmethod
    def u64(cls, lanes: int = 1) -> LIRType:
        return cls("u64", lanes)

    @classmethod
    def bool_(cls, lanes: int = 1) -> LIRType:
        return cls("bool", lanes)

    @classmethod
    def complex64(cls, lanes: int = 1) -> LIRType:
        return cls("complex64", lanes)

    @classmethod
    def complex128(cls, lanes: int = 1) -> LIRType:
        return cls("complex128", lanes)

    @classmethod
    def c64(cls, lanes: int = 1) -> LIRType:
        return cls("complex64", lanes)

    @classmethod
    def c128(cls, lanes: int = 1) -> LIRType:
        return cls("complex128", lanes)

    @classmethod
    def from_dtype(cls, dtype: Any) -> LIRType:
        """Convert a Loopty/Lanky sort, NumPy dtype, or string into :class:`LIRType`."""
        if isinstance(dtype, LIRType):
            return dtype
        if isinstance(dtype, str):
            norm = dtype.strip().lower()
            aliases = {
                "float32": "f32",
                "float64": "f64",
                "double": "f64",
                "float": "f32",
                "int8": "i8",
                "int16": "i16",
                "int32": "i32",
                "int64": "i64",
                "uint8": "u8",
                "uint16": "u16",
                "uint32": "u32",
                "uint64": "u64",
                "real": "f64",
                "int": "i64",
                "nat": "i64",
                "bool": "bool",
                "bool_": "bool",
                "complex64": "complex64",
                "c64": "complex64",
                "complex128": "complex128",
                "c128": "complex128",
                "complex": "complex128",
            }
            return cls(aliases.get(norm, norm))
        # NumPy scalar class or dtype object.
        if hasattr(dtype, "name") and isinstance(dtype.name, str):
            name = dtype.name
            if name in ("Real",):
                return F64
            if name in ("Complex",):
                return C128
            if name in ("Int", "Nat"):
                return I64
            if name in ("Bool",):
                return BOOL
            mapping = {
                "float32": F32,
                "float64": F64,
                "int8": I8,
                "int16": I16,
                "int32": I32,
                "int64": I64,
                "uint8": U8,
                "uint16": U16,
                "uint32": U32,
                "uint64": U64,
                "bool": BOOL,
                "complex64": C64,
                "complex128": C128,
            }
            if name in mapping:
                return mapping[name]
        # Unwrap lanky Refined types (T & prop) to their base sort.
        if not isinstance(dtype, type):
            base = getattr(dtype, "base", None)
            if base is not None and base is not dtype:
                return cls.from_dtype(base)
        # Loopty Fin[...], Distinct[...], or Python builtin types.
        cls_name = type(dtype).__name__
        if cls_name in ("Fin", "FinType", "Distinct", "IndexSort"):
            return I32
        if dtype is float:
            return F64
        if dtype is complex:
            return C128
        if dtype is int:
            return I64
        if dtype is bool:
            return BOOL
        if isinstance(dtype, type):
            type_name = getattr(dtype, "__name__", "")
            if type_name:
                try:
                    return cls.from_dtype(type_name)
                except ValueError:
                    pass
        if hasattr(dtype, "dtype"):
            return cls.from_dtype(dtype.dtype)
        raise TypeError(f"Cannot map dtype {dtype!r} to LIRType")


F32 = LIRType("f32")
F64 = LIRType("f64")
I8 = LIRType("i8")
I16 = LIRType("i16")
I32 = LIRType("i32")
I64 = LIRType("i64")
U8 = LIRType("u8")
U16 = LIRType("u16")
U32 = LIRType("u32")
U64 = LIRType("u64")
BOOL = LIRType("bool")
C64 = LIRType("complex64")
C128 = LIRType("complex128")
COMPLEX64 = C64
COMPLEX128 = C128


def _coerce_lir_type(dtype: LIRType | str) -> LIRType:
    """Accept :class:`LIRType` or string dtype alias (e.g. ``'complex128'``)."""
    if isinstance(dtype, LIRType):
        return dtype
    return LIRType.from_dtype(dtype)
