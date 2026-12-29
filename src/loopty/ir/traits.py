"""Declarative algebraic and effect traits for Loopty IR and expression nodes.

Provides MLIR-inspired :class:`OpTrait` bitflags, a type-and-instance trait
registry (:func:`register_op_traits`, :func:`op_traits`, :func:`has_trait`),
and pairwise commutativity queries (:func:`ops_commute`) that distinguish
self-commutativity from cross-operation commutativity (for example, ``+=``
commutes with ``+=`` and ``atomic_max`` commutes with ``atomic_max``, whereas
``+=`` does **not** commute with ``atomic_max``).

This module deliberately performs **zero** eager imports of ``loopy``,
``islpy``, or higher Loopty subpackages. Traits for :mod:`loopty.ir.term` and
:mod:`loopty.ir.reduction` classes are registered lazily by qualified name and
resolved on first lookup.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable
from enum import Flag, auto
from typing import Any

import lanky.terms as lt
import pymbolic.primitives as prim

from loopty.ir.expr import (
    ADD_TYPES,
    BITWISE_AND_TYPES,
    BITWISE_OR_TYPES,
    BITWISE_XOR_TYPES,
    PRODUCT_TYPES,
    VAR_TYPES,
    BitwiseAnd,
    BitwiseNot,
    BitwiseOr,
    Cast,
    Select,
)

__all__ = [
    "OpTrait",
    "commutativity_family",
    "has_trait",
    "op_traits",
    "ops_commute",
    "register_commutativity_family",
    "register_op_traits",
]


class OpTrait(Flag):
    """Declarative algebraic, affine, memory, and control-flow traits for IR ops."""

    NONE = 0
    PURE = auto()
    COMMUTATIVE = auto()
    ASSOCIATIVE = auto()
    IDEMPOTENT = auto()
    DISTRIBUTIVE = auto()
    AFFINE = auto()
    REDUCTION = auto()
    MEMORY_READ = auto()
    MEMORY_WRITE = auto()
    CONTROL_FLOW = auto()
    COLLECTIVE = auto()
    SIDE_EFFECTING = auto()


TraitResolver = Callable[[Any], OpTrait]
_RegistryEntry = tuple[OpTrait, TraitResolver | None]

_CLASS_TRAITS: dict[type[Any], _RegistryEntry] = {}
_QUALNAME_TRAITS: dict[tuple[str, str], _RegistryEntry] = {}

#: Algebraic commutativity families for string operator names.
#: Two operators commute iff they share the same commutative monoid/group family.
_STRING_COMMUTATIVITY_FAMILY: dict[str, str] = {
    # Additive abelian group (addition & subtraction commute with each other)
    "+": "add",
    "+=": "add",
    "-=": "add",
    "add": "add",
    "sum": "add",
    "atomic_add": "add",
    "atomic_sub": "add",
    # Multiplicative monoid
    "*": "mul",
    "*=": "mul",
    "mul": "mul",
    "prod": "mul",
    "atomic_mul": "mul",
    # Max semilattice
    "max": "max",
    "fmax": "max",
    "atomic_max": "max",
    # Min semilattice
    "min": "min",
    "fmin": "min",
    "atomic_min": "min",
    # Bitwise OR semilattice
    "|": "bit_or",
    "|=": "bit_or",
    "or": "bit_or",
    "bit_or": "bit_or",
    "bitwise_or": "bit_or",
    "atomic_or": "bit_or",
    # Bitwise AND semilattice
    "&": "bit_and",
    "&=": "bit_and",
    "and": "bit_and",
    "bit_and": "bit_and",
    "bitwise_and": "bit_and",
    "atomic_and": "bit_and",
    # Bitwise XOR abelian group
    "^": "bit_xor",
    "^=": "bit_xor",
    "xor": "bit_xor",
    "bit_xor": "bit_xor",
    "bitwise_xor": "bit_xor",
    "atomic_xor": "bit_xor",
    # Logical connectives
    "logical_and": "logical_and",
    "logical_or": "logical_or",
}

_CLASS_COMMUTATIVITY_FAMILY: dict[type[Any], str | Callable[[Any], str | None]] = {}
_QUALNAME_COMMUTATIVITY_FAMILY: dict[
    tuple[str, str], str | Callable[[Any], str | None]
] = {}


#: Known pure math / conversion / intrinsic call names.
_PURE_CALL_NAMES: frozenset[str] = frozenset(
    {
        "abs",
        "acos",
        "acosh",
        "asin",
        "asinh",
        "atan",
        "atan2",
        "atanh",
        "bit_and",
        "bit_not",
        "bit_or",
        "bit_xor",
        "cast",
        "cbrt",
        "ceil",
        "clz",
        "clz32",
        "clz64",
        "conj",
        "copysign",
        "cos",
        "cosh",
        "erf",
        "erfc",
        "exp",
        "exp1",
        "exp2",
        "expm1",
        "fabs",
        "floor",
        "fma",
        "fmax",
        "fmin",
        "fmod",
        "frexp",
        "from_bf16",
        "from_fp16",
        "hypot",
        "i0",
        "i1",
        "imag",
        "isfinite",
        "isinf",
        "isnan",
        "j0",
        "j1",
        "k0",
        "k1",
        "ldexp",
        "lgamma",
        "log",
        "log10",
        "log1p",
        "log2",
        "loopty_clz",
        "loopty_clz32",
        "loopty_clz64",
        "loopty_exp1",
        "loopty_floor_div",
        "loopty_from_bf16",
        "loopty_isfinite",
        "loopty_lshift",
        "loopty_mod",
        "loopty_popcount",
        "loopty_popcount32",
        "loopty_popcount64",
        "loopty_rint",
        "loopty_rshift",
        "lshift",
        "max",
        "min",
        "popcount",
        "popcount32",
        "popcount64",
        "pow",
        "real",
        "remainder",
        "rint",
        "round",
        "rshift",
        "rsqrt",
        "signbit",
        "sin",
        "sinh",
        "sqrt",
        "tan",
        "tanh",
        "tgamma",
        "trunc",
        "where",
        "y0",
        "y1",
        # Scalar dtype conversions emitted during tracing/lowering
        "bool",
        "int8",
        "int16",
        "int32",
        "int64",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "float16",
        "float32",
        "float64",
        "complex64",
        "complex128",
    }
)

_IDEMPOTENT_PURE_CALLS: frozenset[str] = frozenset(
    {
        "abs",
        "ceil",
        "fabs",
        "floor",
        "fmax",
        "fmin",
        "max",
        "min",
        "rint",
        "round",
        "trunc",
    }
)

_COMMUTATIVE_REDUCING_CALLS: frozenset[str] = frozenset({"min", "max", "fmin", "fmax"})

_COLLECTIVE_PURE_CALLS: frozenset[str] = frozenset(
    {"subgroup_lane_id", "loopty_subgroup_lane_id", "subgroup_size"}
)

_COLLECTIVE_SYNC_CALLS: frozenset[str] = frozenset(
    {
        "allgather",
        "allreduce",
        "barrier",
        "loopty_subgroup_ballot",
        "reduce_scatter",
        "subgroup_ballot",
        "sync_threads",
        "warp_reduce",
        "warp_shuffle",
    }
)

_ATOMIC_CALL_TRAITS: dict[str, OpTrait] = {
    "atomic_add": (
        OpTrait.MEMORY_READ
        | OpTrait.MEMORY_WRITE
        | OpTrait.SIDE_EFFECTING
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
    ),
    "atomic_sub": (
        OpTrait.MEMORY_READ
        | OpTrait.MEMORY_WRITE
        | OpTrait.SIDE_EFFECTING
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
    ),
    "atomic_mul": (
        OpTrait.MEMORY_READ
        | OpTrait.MEMORY_WRITE
        | OpTrait.SIDE_EFFECTING
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
    ),
    "atomic_max": (
        OpTrait.MEMORY_READ
        | OpTrait.MEMORY_WRITE
        | OpTrait.SIDE_EFFECTING
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT
    ),
    "atomic_min": (
        OpTrait.MEMORY_READ
        | OpTrait.MEMORY_WRITE
        | OpTrait.SIDE_EFFECTING
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT
    ),
    "atomic_or": (
        OpTrait.MEMORY_READ
        | OpTrait.MEMORY_WRITE
        | OpTrait.SIDE_EFFECTING
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT
    ),
    "atomic_and": (
        OpTrait.MEMORY_READ
        | OpTrait.MEMORY_WRITE
        | OpTrait.SIDE_EFFECTING
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT
    ),
    "atomic_xor": (
        OpTrait.MEMORY_READ
        | OpTrait.MEMORY_WRITE
        | OpTrait.SIDE_EFFECTING
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
    ),
    "atomic_cas": OpTrait.MEMORY_READ | OpTrait.MEMORY_WRITE | OpTrait.SIDE_EFFECTING,
    "atomic_xchg": OpTrait.MEMORY_READ | OpTrait.MEMORY_WRITE | OpTrait.SIDE_EFFECTING,
}


def register_op_traits(
    target: type[Any] | tuple[str, str],
    traits: OpTrait | TraitResolver,
    *,
    class_default: OpTrait | None = None,
) -> None:
    """Register static or instance-resolved :class:`OpTrait` flags for ``target``.

    Parameters
    ----------
    target:
        Either a Python class or a ``(module_name, qualname)`` tuple for lazy
        resolution without eagerly importing ``module_name``.
    traits:
        Either an :class:`OpTrait` mask or a callable ``(node) -> OpTrait``.
    class_default:
        Optional class-level fallback returned when :func:`op_traits` is
        queried with the class object itself rather than an instance.
    """
    if isinstance(traits, OpTrait):
        entry: _RegistryEntry = (traits, None)
    elif callable(traits):
        entry = (
            OpTrait.NONE if class_default is None else class_default,
            traits,
        )
    else:
        raise TypeError(
            f"traits must be an OpTrait or callable, got {type(traits).__name__}"
        )

    if isinstance(target, type):
        _CLASS_TRAITS[target] = entry
    elif (
        isinstance(target, tuple)
        and len(target) == 2
        and all(isinstance(part, str) for part in target)
    ):
        _QUALNAME_TRAITS[target] = entry
    else:
        raise TypeError(
            "target must be a class or a (module_name, qualname) tuple, "
            f"got {target!r}"
        )


def register_commutativity_family(
    target: str | type[Any] | tuple[str, str],
    family: str | Callable[[Any], str | None],
) -> None:
    """Associate an operator name, class, or ``(module, qualname)`` with a family.

    Two operators commute under :func:`ops_commute` iff both resolve to the
    same non-``None`` commutativity family.
    """
    if isinstance(target, str):
        if not isinstance(family, str):
            raise TypeError("string operator targets require a string family name")
        _STRING_COMMUTATIVITY_FAMILY[target] = family
    elif isinstance(target, type):
        _CLASS_COMMUTATIVITY_FAMILY[target] = family
    elif (
        isinstance(target, tuple)
        and len(target) == 2
        and all(isinstance(part, str) for part in target)
    ):
        _QUALNAME_COMMUTATIVITY_FAMILY[target] = family
    else:
        raise TypeError(
            "target must be a str, class, or (module_name, qualname) tuple, "
            f"got {target!r}"
        )


def _qualname_candidates(base: type[Any]) -> tuple[tuple[str, str], ...]:
    """Return ``(module, qualname)`` keys for ``base`` and its parent package."""
    mod = base.__module__
    qname = base.__qualname__
    if "." in mod:
        return ((mod, qname), (mod.rsplit(".", 1)[0], qname))
    return ((mod, qname),)


def _lookup_entry(cls: type[Any]) -> _RegistryEntry | None:
    """Resolve a trait registry entry along ``cls.__mro__``."""
    for base in cls.__mro__:
        entry = _CLASS_TRAITS.get(base)
        if entry is not None:
            return entry
        for qkey in _qualname_candidates(base):
            qentry = _QUALNAME_TRAITS.get(qkey)
            if qentry is not None:
                _CLASS_TRAITS[base] = qentry
                return qentry
    return None


def _is_scalar_constant(value: Any) -> bool:
    return isinstance(value, bool | numbers.Number)


def _is_positive_int(value: Any) -> bool:
    return (
        isinstance(value, numbers.Integral)
        and not isinstance(value, bool)
        and int(value) > 0
    )


def _call_target_name(fn: Any) -> str | None:
    if isinstance(fn, VAR_TYPES):
        return fn.name
    if isinstance(fn, str):
        return fn
    # Support Loopy ResolvedFunction without importing loopy.
    inner = getattr(fn, "function", None)
    if isinstance(inner, VAR_TYPES):
        return inner.name
    if isinstance(inner, str):
        return inner
    return None


def op_traits(node: Any) -> OpTrait:
    """Return the :class:`OpTrait` bitmask for an IR/expression node or class.

    Accepts expression/statement instances, node classes, Python/NumPy scalar
    literals, or canonical string operator names (such as ``"+="``,
    ``"atomic_max"``, or ``"assign"``).
    """
    if isinstance(node, str):
        return _string_op_traits(node)

    if isinstance(node, type):
        if issubclass(node, bool | numbers.Integral):
            return OpTrait.PURE | OpTrait.AFFINE
        if issubclass(node, numbers.Number):
            return OpTrait.PURE
        entry = _lookup_entry(node)
        return OpTrait.NONE if entry is None else entry[0]

    if isinstance(node, bool | numbers.Integral):
        return OpTrait.PURE | OpTrait.AFFINE
    if isinstance(node, numbers.Number):
        return OpTrait.PURE

    entry = _lookup_entry(type(node))
    if entry is None:
        return OpTrait.NONE
    default, resolver = entry
    return default if resolver is None else resolver(node)


def has_trait(node: Any, trait: OpTrait) -> bool:
    """Return ``True`` if ``node`` possesses all flags in ``trait``."""
    if not isinstance(trait, OpTrait):
        raise TypeError(f"trait must be an OpTrait, got {type(trait).__name__}")
    flags = op_traits(node)
    if trait is OpTrait.NONE:
        return flags is OpTrait.NONE
    return (flags & trait) == trait


def _string_op_traits(op: str) -> OpTrait:
    """Traits for canonical string operator / update names."""
    if op in _ATOMIC_CALL_TRAITS:
        return _ATOMIC_CALL_TRAITS[op]
    if op in ("+=", "-="):
        return (
            OpTrait.MEMORY_READ
            | OpTrait.MEMORY_WRITE
            | OpTrait.REDUCTION
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
        )
    if op == "*=":
        return (
            OpTrait.MEMORY_READ
            | OpTrait.MEMORY_WRITE
            | OpTrait.REDUCTION
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
            | OpTrait.DISTRIBUTIVE
        )
    if op in ("|=", "&="):
        return (
            OpTrait.MEMORY_READ
            | OpTrait.MEMORY_WRITE
            | OpTrait.REDUCTION
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
            | OpTrait.IDEMPOTENT
            | OpTrait.DISTRIBUTIVE
        )
    if op == "^=":
        return (
            OpTrait.MEMORY_READ
            | OpTrait.MEMORY_WRITE
            | OpTrait.REDUCTION
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
        )
    if op in ("=", "assign", "store"):
        return OpTrait.MEMORY_WRITE
    if op in ("+", "add", "sum"):
        return OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.AFFINE
    if op in ("*", "mul", "prod"):
        return (
            OpTrait.PURE
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
            | OpTrait.DISTRIBUTIVE
        )
    if op in ("min", "max", "fmin", "fmax"):
        return (
            OpTrait.PURE
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
            | OpTrait.IDEMPOTENT
        )
    if op in ("|", "or", "bit_or", "bitwise_or", "&", "and", "bit_and", "bitwise_and"):
        return (
            OpTrait.PURE
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
            | OpTrait.IDEMPOTENT
            | OpTrait.DISTRIBUTIVE
        )
    if op in ("^", "xor", "bit_xor", "bitwise_xor"):
        return OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE
    if op in ("logical_and", "logical_or"):
        return (
            OpTrait.PURE
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
            | OpTrait.IDEMPOTENT
            | OpTrait.DISTRIBUTIVE
        )
    if op in (
        "-",
        "sub",
        "/",
        "/=",
        "div",
        "//",
        "//=",
        "floordiv",
        "%",
        "%=",
        "mod",
        "**",
        "pow",
        "<<",
        ">>",
    ):
        return OpTrait.PURE
    if op in ("argmin", "argmax"):
        return OpTrait.PURE | OpTrait.REDUCTION
    if op in _COLLECTIVE_PURE_CALLS:
        return OpTrait.COLLECTIVE
    if op in _COLLECTIVE_SYNC_CALLS:
        return OpTrait.COLLECTIVE | OpTrait.SIDE_EFFECTING
    return OpTrait.NONE


def _resolve_class_family(cls: type[Any]) -> str | Callable[[Any], str | None] | None:
    for base in cls.__mro__:
        fam = _CLASS_COMMUTATIVITY_FAMILY.get(base)
        if fam is not None:
            return fam
        for qkey in _qualname_candidates(base):
            qfam = _QUALNAME_COMMUTATIVITY_FAMILY.get(qkey)
            if qfam is not None:
                _CLASS_COMMUTATIVITY_FAMILY[base] = qfam
                return qfam
    return None


def commutativity_family(op: Any) -> str | None:
    """Return the algebraic commutativity family of ``op``, or ``None``.

    Operators in the same family commute with each other when applied to a
    shared accumulator/cell (e.g., ``"+="`` and ``"-="`` both map to ``"add"``;
    ``"atomic_max"`` and :class:`pymbolic.primitives.Max` both map to
    ``"max"``). Non-commutative operators (such as ``"="``, ``"/"``,
    ``"argmin"``) return ``None``.
    """
    if isinstance(op, str):
        return _STRING_COMMUTATIVITY_FAMILY.get(op)

    if isinstance(op, type):
        fam = _resolve_class_family(op)
        return fam if isinstance(fam, str) else None

    fam = _resolve_class_family(type(op))
    if fam is None:
        return None
    if callable(fam):
        return fam(op)
    return fam


def ops_commute(op_a: Any, op_b: Any) -> bool:
    """Return ``True`` iff ``op_a`` and ``op_b`` pairwise commute.

    Carefully distinguishes self-commutativity from pairwise commutativity:

    - ``ops_commute("+=", "+=")`` is ``True`` (same additive family)
    - ``ops_commute("+=", "-=")`` is ``True`` (abelian additive group)
    - ``ops_commute("atomic_max", "atomic_max")`` is ``True`` (same max family)
    - ``ops_commute("+=", "atomic_max")`` is ``False`` (different families!)
    - ``ops_commute("=", "=")`` is ``False`` (plain writes do not commute)

    Works uniformly on operator strings, expression/statement classes,
    :class:`~loopty.ir.term.Stmt` instances, :class:`~loopty.ir.term.Reduction`
    instances, and ``lanky.terms`` / ``pymbolic.primitives`` nodes.
    """
    fam_a = commutativity_family(op_a)
    if fam_a is None:
        return False
    fam_b = commutativity_family(op_b)
    if fam_b is None:
        return False
    return fam_a == fam_b


# {{{ Instance-dependent trait & commutativity resolvers


def _product_traits(node: prim.Product) -> OpTrait:
    base = (
        OpTrait.PURE
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.DISTRIBUTIVE
    )
    non_const = sum(1 for child in node.children if not _is_scalar_constant(child))
    if non_const <= 1:
        return base | OpTrait.AFFINE
    return base


def _floordiv_or_rem_traits(node: prim.QuotientBase) -> OpTrait:
    if _is_positive_int(node.denominator):
        return OpTrait.PURE | OpTrait.AFFINE
    return OpTrait.PURE


def _comparison_traits(node: prim.Comparison) -> OpTrait:
    if node.operator in ("==", "!="):
        return OpTrait.PURE | OpTrait.COMMUTATIVE
    return OpTrait.PURE


def _extremum_traits(node: Any) -> OpTrait:
    if getattr(node, "function", None) in ("min", "max"):
        return (
            OpTrait.PURE
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
            | OpTrait.IDEMPOTENT
        )
    return OpTrait.PURE


def _extremum_family(node: Any) -> str | None:
    fn = getattr(node, "function", None)
    if fn in ("min", "max"):
        return str(fn)
    return None


def _expr_call_traits(node: Any) -> OpTrait:
    name = _call_target_name(getattr(node, "function", None))
    if name is None:
        return OpTrait.SIDE_EFFECTING
    if name in _ATOMIC_CALL_TRAITS:
        return _ATOMIC_CALL_TRAITS[name]
    if name in _COLLECTIVE_PURE_CALLS:
        return OpTrait.COLLECTIVE
    if name in _COLLECTIVE_SYNC_CALLS:
        return OpTrait.COLLECTIVE | OpTrait.SIDE_EFFECTING
    if name in _PURE_CALL_NAMES:
        flags = OpTrait.PURE
        if name in _COMMUTATIVE_REDUCING_CALLS:
            flags |= OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.IDEMPOTENT
        elif name == "hypot":
            flags |= OpTrait.COMMUTATIVE
        elif name in _IDEMPOTENT_PURE_CALLS:
            flags |= OpTrait.IDEMPOTENT
        return flags
    return OpTrait.SIDE_EFFECTING


def _expr_call_family(node: Any) -> str | None:
    name = _call_target_name(getattr(node, "function", None))
    if name is None:
        return None
    if name in _ATOMIC_CALL_TRAITS or name in _COMMUTATIVE_REDUCING_CALLS:
        return _STRING_COMMUTATIVITY_FAMILY.get(name)
    return None


def _reduction_traits(node: Any) -> OpTrait:
    op = getattr(node, "op", "")
    flags = OpTrait.PURE | OpTrait.REDUCTION
    if op in ("sum", "add", "prod", "mul", "xor", "bit_xor"):
        flags |= OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE
    elif op in ("min", "max", "or", "and", "bit_or", "bit_and"):
        flags |= OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.IDEMPOTENT
    return flags


def _reduction_family(node: Any) -> str | None:
    op = getattr(node, "op", "")
    return _STRING_COMMUTATIVITY_FAMILY.get(op)


def _stmt_update_family(stmt: Any) -> str | None:
    """Return the commutativity family of a ``Stmt`` if its updates may reorder."""
    if getattr(stmt, "kind", None) != "accumulate":
        return None
    exactness = getattr(stmt, "exactness", None)
    expr = getattr(stmt, "expr", None)
    if exactness is None:
        return None
    if isinstance(expr, lt.Extremum) and expr.function in ("min", "max"):
        return str(expr.function)
    if isinstance(expr, prim.Max):
        return "max"
    if isinstance(expr, prim.Min):
        return "min"
    if isinstance(expr, BITWISE_OR_TYPES):
        return "bit_or"
    if isinstance(expr, BITWISE_AND_TYPES):
        return "bit_and"
    if isinstance(expr, BITWISE_XOR_TYPES):
        return "bit_xor"
    if exactness in ("reassoc", "approx"):
        # Includes Add and Difference (abelian additive update).
        if isinstance(expr, ADD_TYPES):
            return "add"
        if isinstance(expr, PRODUCT_TYPES):
            return "mul"
    return None


def _stmt_traits(stmt: Any) -> OpTrait:
    kind = getattr(stmt, "kind", "assign")
    guard = getattr(stmt, "guard", None)
    if kind == "evaluate":
        return OpTrait.MEMORY_READ | OpTrait.CONTROL_FLOW

    flags = OpTrait.MEMORY_WRITE
    if guard is not None:
        flags |= OpTrait.CONTROL_FLOW

    if kind == "accumulate":
        flags |= OpTrait.MEMORY_READ | OpTrait.REDUCTION
        family = _stmt_update_family(stmt)
        if family in ("min", "max", "bit_or", "bit_and"):
            flags |= OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.IDEMPOTENT
        elif family in ("add", "mul", "bit_xor"):
            flags |= OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE
    return flags


def _kernel_call_traits(call: Any) -> OpTrait:
    args = getattr(call, "arguments", ())
    writes = bool(getattr(call, "returns", False)) or any(
        getattr(arg, "written", False) for arg in args
    )
    if writes:
        return (
            OpTrait.MEMORY_READ
            | OpTrait.MEMORY_WRITE
            | OpTrait.CONTROL_FLOW
            | OpTrait.SIDE_EFFECTING
        )
    return OpTrait.MEMORY_READ | OpTrait.CONTROL_FLOW


# }}}


# {{{ Built-in trait & commutativity table population


def _populate_builtin_traits() -> None:
    # Leaves and variables
    register_op_traits(prim.Variable, OpTrait.PURE | OpTrait.AFFINE)
    register_op_traits(lt.Var, OpTrait.PURE | OpTrait.AFFINE)
    register_op_traits(lt.BuiltinName, OpTrait.PURE | OpTrait.AFFINE)

    # Arithmetic
    register_op_traits(
        prim.Sum,
        OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.AFFINE,
    )
    register_op_traits(
        lt.Add,
        OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE | OpTrait.AFFINE,
    )
    register_op_traits(
        prim.Product,
        _product_traits,
        class_default=(
            OpTrait.PURE
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
            | OpTrait.DISTRIBUTIVE
        ),
    )
    register_op_traits(
        lt.Product,
        _product_traits,
        class_default=(
            OpTrait.PURE
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
            | OpTrait.DISTRIBUTIVE
        ),
    )
    register_op_traits(prim.Quotient, OpTrait.PURE)
    register_op_traits(lt.Quotient, OpTrait.PURE)
    register_op_traits(
        prim.FloorDiv, _floordiv_or_rem_traits, class_default=OpTrait.PURE
    )
    register_op_traits(
        lt.FloorDiv, _floordiv_or_rem_traits, class_default=OpTrait.PURE
    )
    register_op_traits(
        prim.Remainder, _floordiv_or_rem_traits, class_default=OpTrait.PURE
    )
    register_op_traits(
        lt.Remainder, _floordiv_or_rem_traits, class_default=OpTrait.PURE
    )
    register_op_traits(prim.Power, OpTrait.PURE)
    register_op_traits(lt.Power, OpTrait.PURE)

    # Comparisons & logic
    register_op_traits(
        prim.Comparison, _comparison_traits, class_default=OpTrait.PURE
    )
    register_op_traits(
        lt.Comparison, _comparison_traits, class_default=OpTrait.PURE
    )
    _bool_lattice = (
        OpTrait.PURE
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT
        | OpTrait.DISTRIBUTIVE
    )
    register_op_traits(prim.LogicalAnd, _bool_lattice)
    register_op_traits(lt.LogicalAnd, _bool_lattice)
    register_op_traits(prim.LogicalOr, _bool_lattice)
    register_op_traits(lt.LogicalOr, _bool_lattice)
    register_op_traits(prim.LogicalNot, OpTrait.PURE)
    register_op_traits(lt.LogicalNot, OpTrait.PURE)

    # Bitwise & shifts
    register_op_traits(prim.BitwiseAnd, _bool_lattice)
    register_op_traits(BitwiseAnd, _bool_lattice)
    register_op_traits(prim.BitwiseOr, _bool_lattice)
    register_op_traits(BitwiseOr, _bool_lattice)
    register_op_traits(
        prim.BitwiseXor, OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE
    )
    register_op_traits(
        lt.BitwiseXor, OpTrait.PURE | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE
    )
    register_op_traits(prim.BitwiseNot, OpTrait.PURE)
    register_op_traits(BitwiseNot, OpTrait.PURE)
    register_op_traits(prim.LeftShift, OpTrait.PURE)
    register_op_traits(lt.LeftShift, OpTrait.PURE)
    register_op_traits(prim.RightShift, OpTrait.PURE)
    register_op_traits(lt.RightShift, OpTrait.PURE)

    # Extrema, abs, elementary, conditional, cast
    _semilattice = (
        OpTrait.PURE
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT
    )
    register_op_traits(prim.Min, _semilattice)
    register_op_traits(prim.Max, _semilattice)
    register_op_traits(lt.Extremum, _extremum_traits, class_default=_semilattice)
    register_op_traits(lt.Abs, OpTrait.PURE | OpTrait.IDEMPOTENT)
    register_op_traits(lt.Elementary, OpTrait.PURE)
    register_op_traits(prim.If, OpTrait.PURE | OpTrait.CONTROL_FLOW)
    register_op_traits(Select, OpTrait.PURE | OpTrait.CONTROL_FLOW)
    register_op_traits(Cast, OpTrait.PURE)

    # Memory reads & calls
    register_op_traits(prim.Subscript, OpTrait.MEMORY_READ)
    register_op_traits(lt.Subscript, OpTrait.MEMORY_READ)
    register_op_traits(
        prim.Call, _expr_call_traits, class_default=OpTrait.SIDE_EFFECTING
    )
    register_op_traits(
        lt.Call, _expr_call_traits, class_default=OpTrait.SIDE_EFFECTING
    )
    register_op_traits(
        prim.CallWithKwargs, _expr_call_traits, class_default=OpTrait.SIDE_EFFECTING
    )

    # Lanky symbolic sums & quantifiers
    register_op_traits(
        lt.Sum,
        OpTrait.PURE | OpTrait.REDUCTION | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE,
    )
    register_op_traits(lt.Forall, OpTrait.PURE | OpTrait.REDUCTION)
    register_op_traits(lt.Exists, OpTrait.PURE | OpTrait.REDUCTION)

    # Miscellaneous pymbolic nodes
    register_op_traits(prim.CommonSubexpression, OpTrait.PURE)
    register_op_traits(prim.Lookup, OpTrait.PURE)
    register_op_traits(prim.Slice, OpTrait.PURE)
    register_op_traits(prim.NaN, OpTrait.PURE)
    register_op_traits(prim.Substitution, OpTrait.PURE)
    register_op_traits(prim.Derivative, OpTrait.PURE)

    # Deferred Loopty IR nodes (zero eager islpy/loopy import!)
    register_op_traits(("loopty.ir.term", "Difference"), OpTrait.PURE | OpTrait.AFFINE)
    register_op_traits(
        ("loopty.ir.term", "ExplicitProduct"),
        _product_traits,
        class_default=(
            OpTrait.PURE
            | OpTrait.COMMUTATIVE
            | OpTrait.ASSOCIATIVE
            | OpTrait.DISTRIBUTIVE
        ),
    )
    register_op_traits(
        ("loopty.ir.term", "FiberSelector"), OpTrait.PURE | OpTrait.CONTROL_FLOW
    )
    register_op_traits(
        ("loopty.ir.trace.proxies", "Masked"), OpTrait.PURE | OpTrait.CONTROL_FLOW
    )
    register_op_traits(("loopty.ir.term", "Access"), OpTrait.MEMORY_READ)
    register_op_traits(
        ("loopty.ir.term", "Reduction"),
        _reduction_traits,
        class_default=OpTrait.PURE | OpTrait.REDUCTION,
    )
    register_op_traits(
        ("loopty.ir.term", "Stmt"),
        _stmt_traits,
        class_default=OpTrait.MEMORY_WRITE,
    )
    register_op_traits(
        ("loopty.ir.term", "Call"),
        _kernel_call_traits,
        class_default=(
            OpTrait.MEMORY_READ
            | OpTrait.MEMORY_WRITE
            | OpTrait.CONTROL_FLOW
            | OpTrait.SIDE_EFFECTING
        ),
    )
    register_op_traits(
        ("loopty.ir.term", "ScopedTemp"), OpTrait.MEMORY_READ | OpTrait.MEMORY_WRITE
    )
    register_op_traits(
        ("loopty.ir.term", "Term"),
        OpTrait.MEMORY_READ | OpTrait.MEMORY_WRITE | OpTrait.CONTROL_FLOW,
    )

    # Deferred Loopty reduction frontend nodes
    register_op_traits(
        ("loopty.ir.reduction", "TypedSum"),
        OpTrait.PURE | OpTrait.REDUCTION | OpTrait.COMMUTATIVE | OpTrait.ASSOCIATIVE,
    )
    register_op_traits(
        ("loopty.ir.reduction", "Extreme"),
        OpTrait.PURE
        | OpTrait.REDUCTION
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT,
    )
    register_op_traits(
        ("loopty.ir.reduction", "Maximum"),
        OpTrait.PURE
        | OpTrait.REDUCTION
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT,
    )
    register_op_traits(
        ("loopty.ir.reduction", "Minimum"),
        OpTrait.PURE
        | OpTrait.REDUCTION
        | OpTrait.COMMUTATIVE
        | OpTrait.ASSOCIATIVE
        | OpTrait.IDEMPOTENT,
    )
    register_op_traits(
        ("loopty.ir.reduction", "ArgMin"), OpTrait.PURE | OpTrait.REDUCTION
    )
    register_op_traits(
        ("loopty.ir.reduction", "ArgMax"), OpTrait.PURE | OpTrait.REDUCTION
    )

    # Commutativity families for expression & IR classes
    register_commutativity_family(prim.Sum, "add")
    register_commutativity_family(lt.Add, "add")
    register_commutativity_family(("loopty.ir.term", "Difference"), lambda _n: None)
    register_commutativity_family(prim.Product, "mul")
    register_commutativity_family(lt.Product, "mul")
    register_commutativity_family(("loopty.ir.term", "ExplicitProduct"), "mul")
    register_commutativity_family(prim.Max, "max")
    register_commutativity_family(prim.Min, "min")
    register_commutativity_family(lt.Extremum, _extremum_family)
    register_commutativity_family(prim.BitwiseOr, "bit_or")
    register_commutativity_family(BitwiseOr, "bit_or")
    register_commutativity_family(prim.BitwiseAnd, "bit_and")
    register_commutativity_family(BitwiseAnd, "bit_and")
    register_commutativity_family(prim.BitwiseXor, "bit_xor")
    register_commutativity_family(lt.BitwiseXor, "bit_xor")
    register_commutativity_family(prim.LogicalAnd, "logical_and")
    register_commutativity_family(lt.LogicalAnd, "logical_and")
    register_commutativity_family(prim.LogicalOr, "logical_or")
    register_commutativity_family(lt.LogicalOr, "logical_or")
    register_commutativity_family(prim.Call, _expr_call_family)
    register_commutativity_family(lt.Call, _expr_call_family)
    register_commutativity_family(lt.Sum, "add")
    register_commutativity_family(("loopty.ir.reduction", "TypedSum"), "add")
    register_commutativity_family(("loopty.ir.reduction", "Maximum"), "max")
    register_commutativity_family(("loopty.ir.reduction", "Minimum"), "min")
    register_commutativity_family(("loopty.ir.term", "Reduction"), _reduction_family)
    register_commutativity_family(("loopty.ir.term", "Stmt"), _stmt_update_family)


_populate_builtin_traits()

# }}}
