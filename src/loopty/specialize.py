"""Compile-time specialization: ``DType``, ``Const``, and scoped specialization state.

``DType`` declares a type parameter for polymorphic ``@kernel`` and ``@program``
definitions (usable inside ``Arr[..., T]``, as a scalar parameter annotation, or
as a rule's return sort). ``Const[bool]``, ``Const[int]``, and ``Const[str]``
declare compile-time constant parameters that fold statically during tracing.

This module imports neither ``loopy``, ``islpy``, nor ``pyopencl``, preserving
loopty's lazy import hygiene.
"""

from __future__ import annotations

import contextlib
import contextvars
import inspect
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from lanky.prelude import Real

__all__ = [
    "Const",
    "ConstSpec",
    "DType",
    "active_specialization",
    "extract_const_params",
    "extract_type_params",
    "format_specialization",
    "infer_type_bindings",
    "normalize_dtype",
    "push_specialization",
    "resolve_dtype",
    "substitute_annotations",
]

_DTYPE_KINDS = frozenset({"floating", "complex", "inexact", "integer", "signed"})

_CONST_NAME_TO_TYPE: dict[str, type] = {
    "bool": bool,
    "int": int,
    "str": str,
}


def normalize_dtype(value: Any) -> Any:
    """Normalize a concrete dtype binding while keeping lanky sorts intact.

    NumPy dtypes (``np.dtype('float32')``) and dtype strings (``'float32'``)
    normalize to their scalar type (``np.float32``), which every part of loopty
    recognizes uniformly and which hashes/digests deterministically. Lanky sorts
    (``Real``, ``Complex``, ``Int``, ``Nat``, ``Bool``, ``Fin[...]``) stay as
    themselves so proof rules keep their symbolic meaning.
    """
    if isinstance(value, np.dtype):
        return value.type
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value).type
    if isinstance(value, str):
        try:
            return np.dtype(value).type
        except TypeError as exc:
            raise TypeError(f"unknown dtype {value!r}") from exc
    if value is float:
        return np.float64
    if value is complex:
        return np.complex128
    if value is int:
        return np.int64
    if value is bool:
        return np.bool_
    return value


def _check_dtype_kind(dt: np.dtype, kind: str | None, owner: str, value: Any) -> None:
    if kind is None:
        return
    ok = (
        (kind == "floating" and dt.kind == "f")
        or (kind == "complex" and dt.kind == "c")
        or (kind == "inexact" and dt.kind in ("f", "c"))
        or (kind == "integer" and dt.kind in ("i", "u"))
        or (kind == "signed" and dt.kind in ("i", "f", "c"))
    )
    if not ok:
        raise TypeError(
            f"DType({owner!r}, kind={kind!r}) cannot be bound to {value!r} "
            f"(storage dtype {dt})"
        )


@dataclass(frozen=True)
class DType:
    """A type parameter for polymorphic ``@kernel`` and ``@program`` signatures.

    Example::

        T = DType("T", default=Real, kind="inexact")

        @kernel
        def axpy(x: Arr[Fin[n], T], y: Arr[Fin[n], T], a: T):
            for i in y.dom:
                y[i] += a * x[i]

    Tracing ``axpy.term`` directly uses ``T.default`` (``Real`` by default), so
    ``facts_for(axpy.term)`` and ``lanky check`` work out of the box. Calling
    ``axpy.specialize(T=np.complex128)`` or ``axpy[np.complex128]`` returns a
    cached specialized kernel.
    """

    name: str
    default: Any = field(default=Real, kw_only=True)
    kind: str | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError(
                f"DType name must be a valid Python identifier, got {self.name!r}"
            )
        if self.kind is not None and self.kind not in _DTYPE_KINDS:
            allowed = ", ".join(sorted(_DTYPE_KINDS))
            raise ValueError(
                f"DType kind must be one of {allowed} or None, got {self.kind!r}"
            )
        self.check(self.default)

    def check(self, value: Any) -> Any:
        """Validate ``value`` against this type parameter and return it normalized."""
        from loopty.contract import compiled_storage

        normalized = normalize_dtype(value)
        storage = compiled_storage(normalized)
        if storage is None:
            raise TypeError(
                f"DType({self.name!r}) expects a loopty sort or numpy dtype, "
                f"got {value!r}"
            )
        _check_dtype_kind(storage, self.kind, self.name, value)
        return normalized


@dataclass(frozen=True)
class ConstSpec:
    """The written annotation ``Const[bool]``, ``Const[int]``, or ``Const[str]``."""

    value_type: type

    def check(self, value: Any, name: str = "") -> Any:
        """Validate ``value`` as a concrete compile-time constant."""
        if self.value_type is bool:
            if isinstance(value, bool | np.bool_):
                return bool(value)
        elif self.value_type is int:
            if isinstance(value, int | np.integer) and not isinstance(
                value, bool | np.bool_
            ):
                return int(value)
        elif self.value_type is str:
            if isinstance(value, str):
                return value
        at = f" for {name}" if name else ""
        raise TypeError(
            f"Const[{self.value_type.__name__}] expects a {self.value_type.__name__}"
            f"{at}, got {value!r} ({type(value).__name__})"
        )

    def __repr__(self) -> str:
        return f"Const[{self.value_type.__name__}]"


class Const:
    """Compile-time constant annotation: ``Const[bool | int | str]``.

    Parameters annotated with ``Const[...]`` are excluded from the traced
    :attr:`~loopty.term.Term.params` and injected as raw Python values during
    tracing so Python ``if`` / ``for range(...)`` branches fold statically.
    """

    def __class_getitem__(cls, item: Any) -> ConstSpec:
        if item is bool or item is int or item is str:
            return ConstSpec(item)
        # Under `from __future__ import annotations`, lanky's annotation scope
        # evaluates builtins to BuiltinName / Variable objects with `.name`.
        name = getattr(item, "name", None)
        if isinstance(name, str) and name in _CONST_NAME_TO_TYPE:
            return ConstSpec(_CONST_NAME_TO_TYPE[name])
        raise TypeError(
            f"Const[...] supports bool, int, or str, got {item!r}"
        )


# {{{ scoped active specialization for @program and nested @kernel calls


@dataclass(frozen=True)
class _ActiveSpecialization:
    types: Mapping[DType, Any]
    consts: Mapping[str, Any]


_ACTIVE: contextvars.ContextVar[_ActiveSpecialization | None] = contextvars.ContextVar(
    "loopty_active_specialization", default=None
)


def active_specialization() -> tuple[dict[DType, Any], dict[str, Any]]:
    """Active ``(type_bindings, const_values)`` from an enclosing specialization."""
    current = _ACTIVE.get()
    if current is None:
        return {}, {}
    return dict(current.types), dict(current.consts)


@contextlib.contextmanager
def push_specialization(
    type_bindings: Mapping[DType, Any],
    const_values: Mapping[str, Any],
) -> Iterator[None]:
    """Scope ``type_bindings`` and ``const_values`` for nested callees."""
    if not type_bindings and not const_values:
        yield
        return
    prev_types, prev_consts = active_specialization()
    merged_types = {**prev_types, **type_bindings}
    merged_consts = {**prev_consts, **const_values}
    token = _ACTIVE.set(_ActiveSpecialization(merged_types, merged_consts))
    try:
        yield
    finally:
        _ACTIVE.reset(token)


def resolve_dtype(dt: DType, bindings: Mapping[DType, Any] | None = None) -> Any:
    """Resolve ``dt`` through ``bindings``, active specialization, or ``dt.default``."""
    if bindings:
        if dt in bindings:
            return bindings[dt]
        for key, value in bindings.items():
            if isinstance(key, DType) and key.name == dt.name:
                return dt.check(value)
    active_types, _ = active_specialization()
    if dt in active_types:
        return active_types[dt]
    for key, value in active_types.items():
        if key.name == dt.name:
            return dt.check(value)
    return dt.default


# }}}


# {{{ extracting & substituting DType / Const in annotations


def _dtype_in_annotation(annotation: Any) -> DType | None:
    from loopty.arr import ArrSpec

    if isinstance(annotation, DType):
        return annotation
    if isinstance(annotation, ArrSpec) and isinstance(annotation.dtype, DType):
        return annotation.dtype
    return None


def extract_type_params(raw_annotations: Mapping[str, Any]) -> tuple[DType, ...]:
    """Unique ``DType`` parameters in ``raw_annotations``, in order of appearance."""
    found: list[DType] = []
    by_name: dict[str, DType] = {}
    for annotation in raw_annotations.values():
        dt = _dtype_in_annotation(annotation)
        if dt is None:
            continue
        existing = by_name.get(dt.name)
        if existing is not None:
            if existing != dt:
                raise ValueError(
                    f"conflicting DType definitions both named {dt.name!r}: "
                    f"{existing!r} and {dt!r}"
                )
            continue
        by_name[dt.name] = dt
        found.append(dt)
    return tuple(found)


def extract_const_params(
    fn: Any, raw_annotations: Mapping[str, Any]
) -> dict[str, tuple[ConstSpec, Any]]:
    """``{name: (ConstSpec, default)}`` for every ``Const[...]`` parameter of ``fn``."""
    sig = inspect.signature(fn)
    out: dict[str, tuple[ConstSpec, Any]] = {}
    for name, param in sig.parameters.items():
        ann = raw_annotations.get(name)
        if not isinstance(ann, ConstSpec):
            continue
        default = param.default
        if default is not inspect.Parameter.empty:
            default = ann.check(default, name)
        out[name] = (ann, default)
    return out


def _subst_int_expr(expr: Any, int_consts: Mapping[str, int]) -> Any:
    """Substitute ``Const[int]`` names appearing inside axis or postcondition terms."""
    if not int_consts:
        return expr
    import pymbolic.primitives as prim

    from loopty.idx import FinType

    if isinstance(expr, FinType):
        new_bound = _subst_int_expr(expr.bound, int_consts)
        if new_bound is not expr.bound:
            return type(expr)(new_bound)
        return expr
    if isinstance(expr, prim.Variable) and expr.name in int_consts:
        return int_consts[expr.name]
    if isinstance(expr, prim.ExpressionNode):
        from loopty.hypotheses import substitute

        return substitute(expr, dict(int_consts))
    return expr


def substitute_annotations(
    raw_annotations: Mapping[str, Any],
    type_bindings: Mapping[DType, Any],
    const_values: Mapping[str, Any],
) -> dict[str, Any]:
    """Resolve ``DType`` and ``Const`` parameters out of ``raw_annotations``."""
    from loopty.arr import ArrSpec

    int_consts = {
        name: value
        for name, value in const_values.items()
        if isinstance(value, int) and not isinstance(value, bool)
    }
    out: dict[str, Any] = {}
    for name, ann in raw_annotations.items():
        if name != "return" and isinstance(ann, ConstSpec):
            continue
        if isinstance(ann, DType):
            out[name] = type_bindings.get(ann, ann.default)
        elif isinstance(ann, ArrSpec):
            new_dtype = (
                type_bindings.get(ann.dtype, ann.dtype.default)
                if isinstance(ann.dtype, DType)
                else ann.dtype
            )
            new_axes = (
                tuple(_subst_int_expr(axis, int_consts) for axis in ann.axes)
                if int_consts
                else ann.axes
            )
            axes_changed = new_axes is not ann.axes and any(
                a is not b for a, b in zip(new_axes, ann.axes, strict=True)
            )
            if new_dtype is not ann.dtype or axes_changed:
                ann = replace(ann, axes=new_axes, dtype=new_dtype)
            out[name] = ann
        elif name == "return" and int_consts:
            out[name] = _subst_int_expr(ann, int_consts)
        else:
            out[name] = ann
    return out


# }}}


# {{{ specialization naming and runtime dtype inference


def _dtype_label(value: Any) -> str:
    if isinstance(value, type) and issubclass(value, np.generic):
        return np.dtype(value).name
    if isinstance(value, np.dtype):
        return value.name
    name = getattr(value, "name", None)
    if isinstance(name, str):
        return name
    return str(value)


def format_specialization(
    type_bindings: Mapping[DType, Any],
    const_values: Mapping[str, Any],
) -> tuple[str, str]:
    """Return ``(qualname_label, identifier_suffix)`` for a specialization."""
    parts: list[str] = []
    ident_parts: list[str] = []
    for dt, val in type_bindings.items():
        lbl = _dtype_label(val)
        parts.append(f"{dt.name}={lbl}")
        ident_parts.append(f"{dt.name}_{lbl}")
    for key, val in const_values.items():
        parts.append(f"{key}={val!r}")
        if isinstance(val, str):
            safe = "".join(ch if ch.isalnum() else "_" for ch in val) or "empty"
            ident_parts.append(f"{key}_{safe}")
        else:
            safe = str(val).replace("-", "neg")
            ident_parts.append(f"{key}_{safe}")
    return ", ".join(parts), "__".join(ident_parts)


def _runtime_arg_dtype(value: Any) -> tuple[np.dtype | None, bool]:
    """Return ``(dtype, is_array)`` for a runtime argument (host or device)."""
    from loopty.arr import Arr
    from loopty.compiled import Rows, on_a_device

    if isinstance(value, Rows):
        return np.dtype(value.values.dtype), True
    if isinstance(value, Arr):
        return np.dtype(value.numpy().dtype), True
    if isinstance(value, np.ndarray) or on_a_device(value):
        return np.dtype(value.dtype), True
    if isinstance(value, np.generic):
        return np.dtype(value.dtype), False
    if isinstance(value, complex):
        return np.dtype(np.complex128), False
    if isinstance(value, float):
        return np.dtype(np.float64), False
    if isinstance(value, bool):
        return np.dtype(np.bool_), False
    if isinstance(value, int):
        return np.dtype(np.int64), False
    return None, False


def infer_type_bindings(
    type_params: Sequence[DType],
    param_dtypes: Mapping[str, DType],
    supplied: Mapping[str, Any],
    *,
    active_types: Mapping[DType, Any] | None = None,
) -> dict[DType, Any]:
    """Infer concrete bindings for ``type_params`` from runtime ``supplied`` arguments.

    Array arguments are authoritative over weak Python scalars (``int``,
    ``float``); a ``complex`` scalar promotes a real array dtype to complex.
    An all-integer array input for a ``kind="inexact"`` / ``"floating"`` /
    ``"complex"`` parameter promotes to the default storage dtype of ``dt`` so
    read-only integer inputs work seamlessly (written outputs remain checked by
    the contract and are never silently copied).
    """
    from loopty.contract import compiled_storage

    inferred: dict[DType, Any] = {}
    for dt in type_params:
        # First check if an enclosing specialization already bound this DType
        if active_types:
            if dt in active_types:
                inferred[dt] = dt.check(active_types[dt])
                continue
            matched = next(
                (v for k, v in active_types.items() if k.name == dt.name), None
            )
            if matched is not None:
                inferred[dt] = dt.check(matched)
                continue

        array_dtypes: list[np.dtype] = []
        scalar_dtypes: list[np.dtype] = []
        has_complex_scalar = False
        for param_name, param_dt in param_dtypes.items():
            if param_dt != dt or param_name not in supplied:
                continue
            val = supplied[param_name]
            rt_dt, is_arr = _runtime_arg_dtype(val)
            if rt_dt is None:
                continue
            if is_arr:
                array_dtypes.append(rt_dt)
            else:
                scalar_dtypes.append(rt_dt)
                if isinstance(val, complex | np.complexfloating):
                    has_complex_scalar = True

        if array_dtypes:
            chosen = np.result_type(*array_dtypes)
            if has_complex_scalar and chosen.kind != "c":
                chosen = np.dtype(
                    np.complex64 if chosen == np.dtype(np.float32) else np.complex128
                )
        elif scalar_dtypes:
            chosen = np.result_type(*scalar_dtypes)
        else:
            inferred[dt] = dt.default
            continue

        # If all observed inputs are integers but DType requires inexact,
        # promote to default storage (read-only inputs are promoted; written
        # outputs remain strictly checked and refused).
        if chosen.kind in ("i", "u") and dt.kind in ("floating", "inexact", "complex"):
            default_storage = compiled_storage(dt.default)
            if default_storage is not None:
                chosen = default_storage
            elif dt.kind == "complex":
                chosen = np.dtype(np.complex128)
            else:
                chosen = np.dtype(np.float64)

        inferred[dt] = dt.check(chosen)
    return inferred


# }}}
