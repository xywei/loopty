"""Compile-time specialization: ``DType``, ``Const``, and scoped specialization state.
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
    "OptionalArrConstSpec",
    "active_specialization",
    "extract_const_params",
    "extract_optional_array_params",
    "extract_type_params",
    "format_specialization",
    "infer_type_bindings",
    "normalize_dtype",
    "push_specialization",
    "resolve_dtype",
    "substitute_annotations",
]

_DTYPE_KINDS = frozenset(
    {"floating", "complex", "inexact", "real_or_complex", "integer", "signed"}
)

_CONST_NAME_TO_TYPE: dict[str, type] = {
    "bool": bool,
    "int": int,
    "str": str,
}


def normalize_dtype(value: Any) -> Any:
    """Normalize a concrete dtype binding while keeping lanky sorts intact."""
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


_COMPLEX_OF = {np.float32: np.complex64, np.float64: np.complex128}


def is_complex_sort(sort: Any) -> bool:
    """Whether ``sort`` is ``Complex`` or a complex dtype."""
    if getattr(sort, "name", None) == "Complex" or sort is complex:
        return True
    if isinstance(sort, np.dtype):
        return sort.kind == "c"
    return isinstance(sort, type) and issubclass(sort, np.complexfloating)


def in_precision(sort: Any, precision: Any, name: str = "") -> Any:
    """The dtype of ``name`` in ``precision``: two of it where ``sort`` is complex."""
    if not is_complex_sort(sort) or is_complex_sort(precision):
        return precision
    kept = _COMPLEX_OF.get(precision)
    if kept is None:
        raise TypeError(
            f"{name} is complex, and there are no complex numbers of two "
            f"{getattr(precision, '__name__', precision)}: keep it in single "
            f"precision, .precision({{{name!r}: 'fp32', '*': ...}})"
        )
    return kept


def _check_dtype_kind(dt: np.dtype, kind: str | None, owner: str, value: Any) -> None:
    if kind is None:
        return
    ok = (
        (kind == "floating" and dt.kind == "f")
        or (kind == "complex" and dt.kind == "c")
        or (kind in ("inexact", "real_or_complex") and dt.kind in ("f", "c"))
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
    """A type parameter for polymorphic ``@kernel`` and ``@program`` signatures."""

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
        from loopty.ir.contract import compiled_storage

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
        from lanky.terms import Dim

        at = f" for {name}" if name else ""
        # A size named with dims() has no value; the parameter is where it gets one.
        fix = (
            f". Write its value there, as in {name}: Const[int] = 8, and keep "
            f"{value.name} for the annotations"
            if name and isinstance(value, Dim) and self.value_type is int
            else ""
        )
        raise TypeError(
            f"Const[{self.value_type.__name__}] expects a {self.value_type.__name__}"
            f"{at}, got {value!r} ({type(value).__name__}){fix}"
        )

    def __repr__(self) -> str:
        return f"Const[{self.value_type.__name__}]"


@dataclass(frozen=True)
class OptionalArrConstSpec(ConstSpec):
    """Compile-time presence spec for ``Optional[Arr[...]]`` / ``Arr[...] | None``."""

    value_type: type = type(None)

    def check(self, value: Any, name: str = "") -> bool:
        """Normalize presence token: ``None``/``False`` -> False, ``True`` -> True."""
        if value is None or value is False:
            return False
        if value is True:
            return True
        at = f" for {name}" if name else ""
        raise TypeError(
            f"Optional[Arr[...]] specialization{at} expects None, False "
            f"(absent), or True (present), got {value!r} ({type(value).__name__})"
        )

    def __repr__(self) -> str:
        return "Optional[Arr[...]]"


class Const:
    """Compile-time constant parameter annotation: ``Const[bool | int | str]``.

    When to use / Gotchas:
        - Use ``Const[bool]``, ``Const[int]``, or ``Const[str]`` to parameterize
          one mathematical ``@kernel`` across modes (e.g. ``add_bias``,
          ``order``, ``kernel_kind``) instead of cloning separate kernels.
        - Dead branches guarded by a ``Const`` parameter are eliminated at
          trace/lowering time in both polyhedral ``@kernel`` and
          ``@kernel(non_polyhedral=True)`` LIR (zero runtime branch overhead).
        - Do not pass a symbolic ``Dim`` to ``Const[int]``; ``Const`` expects a
          concrete Python value bound via default or ``Schedule.specialize(...)``.

    Example::

        from loopty import Arr, Const, Fin, Real, Schedule, dims, kernel

        (n,) = dims("n")

        @kernel
        def scale(
            x: Arr[Fin[n], Real],
            y: Arr[Fin[n], Real],
            negate: Const[bool] = False,
        ):
            for i in y.dom:
                y[i] = -x[i] if negate else x[i]

        neg_fn = Schedule(scale, target="c").specialize(negate=True).compile_c()

    Evidence:
        ``ISL-decided`` (each specialized branch is checked after constant
        folding and dead-branch elimination; ``readback-checked`` on C99).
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
    from loopty.ir.arr import ArrSpec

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


def extract_optional_array_params(
    fn: Any, raw_annotations: Mapping[str, Any]
) -> dict[str, tuple[Any, Any]]:
    """``{name: (ArrSpec, default)}`` for every ``Optional[Arr[...]]`` parameter."""
    from loopty.ir.arr import ArrSpec

    sig = inspect.signature(fn)
    out: dict[str, tuple[Any, Any]] = {}
    for name, param in sig.parameters.items():
        ann = raw_annotations.get(name)
        if not (isinstance(ann, ArrSpec) and ann.optional):
            continue
        default = param.default
        if default is not inspect.Parameter.empty and default is not None:
            raise TypeError(
                f"Optional array parameter {name!r} default must be None, "
                f"got {default!r}"
            )
        out[name] = (ann, default)
    return out


def _subst_int_expr(expr: Any, int_consts: Mapping[str, int]) -> Any:
    """``expr`` with every ``Const[int]`` name it mentions replaced by its value.

    ``expr`` is an axis, a domain, an element sort or a postcondition.
    """
    if not int_consts:
        return expr
    from lanky.prelude import Refined, SumType
    from lanky.terms import evaluate, free_variables

    from loopty.ir.domain import Polyhedron, Union
    from loopty.ir.expr import (
        EXPR_NODE_TYPES,
        VAR_TYPES,
    )
    from loopty.ir.idx import FinType

    if isinstance(expr, FinType):
        new_bound = _subst_int_expr(expr.bound, int_consts)
        if new_bound is expr.bound:
            return expr
        # Fin[2 * tile_b] is Fin[16], which every check reads as a number.
        if isinstance(new_bound, EXPR_NODE_TYPES) and not free_variables(new_bound):
            new_bound = evaluate(new_bound, {})
        return type(expr)(new_bound)
    if isinstance(expr, Refined):
        parts = _subst_int_expr((expr.base, *expr.props), int_consts)
        return Refined(parts[0], parts[1:])
    if isinstance(expr, tuple):
        return tuple(_subst_int_expr(part, int_consts) for part in expr)
    if isinstance(expr, SumType):
        return SumType(_subst_int_expr(expr.pieces, int_consts))
    if isinstance(expr, Polyhedron | Union):
        return expr.at_sizes(int_consts)
    if isinstance(expr, VAR_TYPES) and expr.name in int_consts:
        return int_consts[expr.name]
    if isinstance(expr, EXPR_NODE_TYPES):
        from loopty.verify.hypotheses import substitute

        return substitute(expr, dict(int_consts))
    return expr


def substitute_annotations(
    raw_annotations: Mapping[str, Any],
    type_bindings: Mapping[DType, Any],
    const_values: Mapping[str, Any],
    *,
    optional_arrays: Mapping[str, bool] | None = None,
) -> dict[str, Any]:
    """Resolve ``DType``, ``Const``, ``MultiFin``, and ``Optional[Arr]`` annotations."""
    from loopty.ir._dim_iter import MultiFin
    from loopty.ir.arr import ArrSpec, _normalize_axis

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
            if name != "return" and ann.optional:
                if optional_arrays is not None and name in optional_arrays:
                    if not optional_arrays[name]:
                        continue
                    ann = replace(ann, optional=False)
                elif name in const_values and const_values[name] is None:
                    continue
            # The element sort may name a constant too: Arr[Fin[n], Fin[tile_b]].
            new_dtype = (
                type_bindings.get(ann.dtype, ann.dtype.default)
                if isinstance(ann.dtype, DType)
                else _subst_int_expr(ann.dtype, int_consts)
            )
            expanded_axes: list[Any] = []
            axes_changed = False
            for axis in ann.axes:
                if isinstance(axis, MultiFin):
                    resolved = axis.resolve(int_consts) if int_consts else axis
                    if not resolved.is_symbolic_dim:
                        expanded_axes.extend(
                            _normalize_axis(e) for e in resolved.extents
                        )
                        axes_changed = True
                    else:
                        expanded_axes.append(resolved)
                        if resolved is not axis:
                            axes_changed = True
                else:
                    new_ax = _subst_int_expr(axis, int_consts) if int_consts else axis
                    expanded_axes.append(new_ax)
                    if new_ax is not axis:
                        axes_changed = True
            new_axes = tuple(expanded_axes) if axes_changed else ann.axes
            if new_dtype is not ann.dtype or axes_changed:
                ann = replace(ann, axes=new_axes, dtype=new_dtype)
            out[name] = ann
        else:
            out[name] = _subst_int_expr(ann, int_consts)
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
    optional_arrays: Mapping[str, bool] | None = None,
) -> tuple[str, str]:
    """Return ``(qualname_label, identifier_suffix)`` for a specialization."""
    parts: list[str] = []
    ident_parts: list[str] = []
    for dt, val in type_bindings.items():
        lbl = _dtype_label(val)
        parts.append(f"{dt.name}={lbl}")
        ident_parts.append(f"{dt.name}_{lbl}")
    for key, val in const_values.items():
        if optional_arrays and key in optional_arrays:
            continue
        parts.append(f"{key}={val!r}")
        if isinstance(val, str):
            safe = "".join(ch if ch.isalnum() else "_" for ch in val) or "empty"
            ident_parts.append(f"{key}_{safe}")
        else:
            safe = str(val).replace("-", "neg")
            ident_parts.append(f"{key}_{safe}")
    if optional_arrays:
        for key, present in optional_arrays.items():
            if present:
                parts.append(f"{key}=present")
                ident_parts.append(f"{key}_present")
            else:
                parts.append(f"{key}=None")
                ident_parts.append(f"{key}_none")
    return ", ".join(parts), "__".join(ident_parts)


def _runtime_arg_dtype(value: Any) -> tuple[np.dtype | None, bool]:
    """Return ``(dtype, is_array)`` for a runtime argument (host or device)."""
    from loopty.backends.compiled import Rows, on_a_device
    from loopty.ir.arr import Arr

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
    """
    from loopty.ir.contract import compiled_storage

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
