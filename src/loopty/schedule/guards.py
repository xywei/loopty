"""Timsort-style checked runtime + ISL specialization guards and dispatchers."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any as TypingAny

__all__ = [
    "Aligned",
    "All",
    "Any",
    "Compare",
    "CompiledDispatch",
    "DispatchBranch",
    "DispatchSchedule",
    "Divisible",
    "Eq",
    "Guard",
    "LinearGuard",
    "Monotone",
    "NativeCDispatch",
    "Not",
    "RangeBound",
    "StrideOne",
    "UnsoundSpecialization",
    "covers_all",
    "covers_all_witness",
    "disjoint",
    "disjoint_witness",
    "fast_path",
    "specialize_when",
]


class UnsoundSpecialization(ValueError):
    """Raised when ISL or Lanky refuses an unsound or overlapping specialization."""

    def __init__(
        self,
        message: str,
        *,
        counterexample: Mapping[str, int] | None = None,
        guard: Guard | None = None,
        branch_label: str | None = None,
        kind: str = "equivalence",
    ) -> None:
        super().__init__(message)
        self.counterexample: dict[str, int] | None = (
            dict(counterexample) if counterexample is not None else None
        )
        self.guard = guard
        self.branch_label = branch_label
        self.kind = kind


def _validate_ident(name: str, *, kind: str = "parameter") -> str:
    if not isinstance(name, str) or not name or not name.isidentifier():
        raise ValueError(f"{kind} name must be a valid identifier, got {name!r}")
    return name


def _validate_int(value: TypingAny, *, kind: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{kind} must be an integer, got {value!r}")
    return int(value)


def _lookup_int_binding(bindings: Mapping[str, TypingAny], param: str) -> int | None:
    if param not in bindings:
        return None
    raw = bindings[param]
    if isinstance(raw, bool):
        return None
    if isinstance(raw, int):
        return raw
    # Support numpy integer scalars without eagerly importing numpy.
    index = getattr(raw, "__index__", None)
    if callable(index):
        try:
            return int(index())
        except (TypeError, ValueError):
            return None
    return None


def _unwrap_array_for_stride(value: TypingAny) -> TypingAny:
    """Unwrap Loopty ``Arr`` / ``Rows`` wrappers to an array exposing ``strides``."""
    if (
        hasattr(value, "strides")
        and hasattr(value, "itemsize")
        and hasattr(value, "ndim")
    ):
        return value
    # Loopty Arr exposes .numpy() returning the underlying ndarray view.
    numpy_fn = getattr(value, "numpy", None)
    if callable(numpy_fn):
        arr = numpy_fn()
        if (
            hasattr(arr, "strides")
            and hasattr(arr, "itemsize")
            and hasattr(arr, "ndim")
        ):
            return arr
    # Fallback for wrappers storing ._values or ._data
    for attr in ("_values", "_data", "data"):
        inner = getattr(value, attr, None)
        if (
            inner is not None
            and hasattr(inner, "strides")
            and hasattr(inner, "itemsize")
            and hasattr(inner, "ndim")
        ):
            return inner
    return None


class Guard(ABC):
    """Base class for typed, composable runtime + ISL specialization guards."""

    @property
    @abstractmethod
    def is_presburger(self) -> bool:
        """Whether this guard is exactly expressible in Presburger arithmetic."""

    @abstractmethod
    def referenced_params(self) -> frozenset[str]:
        """Symbolic scalar parameter names referenced by this guard."""

    @abstractmethod
    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        """Evaluate the guard exactly against concrete runtime ``bindings``."""

    @abstractmethod
    def to_c_expr(self) -> str | None:
        """Return a clean C/OpenCL/CUDA boolean expr, or ``None`` if runtime-only."""

    @abstractmethod
    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> str | None:
        """Return an exact ISL Presburger constraint string, or ``None``."""

    def __and__(self, other: Guard) -> All:
        if not isinstance(other, Guard):
            return NotImplemented
        left = self.guards if isinstance(self, All) else (self,)
        right = other.guards if isinstance(other, All) else (other,)
        return All(*left, *right)

    def __or__(self, other: Guard) -> Any:
        if not isinstance(other, Guard):
            return NotImplemented
        left = self.guards if isinstance(self, Any) else (self,)
        right = other.guards if isinstance(other, Any) else (other,)
        return Any(*left, *right)

    def __invert__(self) -> Not:
        return Not(self)


@dataclass(frozen=True)
class Divisible(Guard):
    """Guard asserting ``param % factor == 0`` (positive integer ``factor``)."""

    param: str
    factor: int

    def __post_init__(self) -> None:
        _validate_ident(self.param, kind="parameter")
        f = _validate_int(self.factor, kind="factor")
        if f <= 0:
            raise ValueError(f"Divisible factor must be positive, got {f}")

    @property
    def is_presburger(self) -> bool:
        return True

    def referenced_params(self) -> frozenset[str]:
        return frozenset({self.param})

    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        val = _lookup_int_binding(bindings, self.param)
        if val is None:
            return False
        return (val % self.factor) == 0

    def to_c_expr(self) -> str:
        if self.factor == 1:
            return "1"
        return f"(({self.param} % {self.factor}) == 0)"

    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> str:
        _check_params_cover(self.referenced_params(), params)
        if self.factor == 1:
            return "0 = 0"
        return f"({self.param} mod {self.factor} = 0)"

    def __str__(self) -> str:
        return f"{self.param} % {self.factor} == 0"


@dataclass(frozen=True)
class RangeBound(Guard):
    """Guard asserting inclusive bounds ``lo <= param <= hi`` (either optional)."""

    param: str
    lo: int | None = None
    hi: int | None = None

    def __post_init__(self) -> None:
        _validate_ident(self.param, kind="parameter")
        if self.lo is not None:
            _validate_int(self.lo, kind="lo")
        if self.hi is not None:
            _validate_int(self.hi, kind="hi")
        if self.lo is not None and self.hi is not None and self.lo > self.hi:
            raise ValueError(
                f"RangeBound for {self.param!r} has lo={self.lo} > hi={self.hi}"
            )

    @property
    def is_presburger(self) -> bool:
        return True

    def referenced_params(self) -> frozenset[str]:
        return frozenset({self.param})

    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        val = _lookup_int_binding(bindings, self.param)
        if val is None:
            return False
        if self.lo is not None and val < self.lo:
            return False
        if self.hi is not None and val > self.hi:
            return False
        return True

    def to_c_expr(self) -> str:
        parts: list[str] = []
        if self.lo is not None:
            parts.append(f"({self.param} >= {self.lo})")
        if self.hi is not None:
            parts.append(f"({self.param} <= {self.hi})")
        if not parts:
            return "1"
        if len(parts) == 1:
            return parts[0]
        return f"({' && '.join(parts)})"

    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> str:
        _check_params_cover(self.referenced_params(), params)
        parts: list[str] = []
        if self.lo is not None:
            parts.append(f"{self.param} >= {self.lo}")
        if self.hi is not None:
            parts.append(f"{self.param} <= {self.hi}")
        if not parts:
            return "0 = 0"
        return f"({' and '.join(parts)})"

    def __str__(self) -> str:
        if self.lo is not None and self.hi is not None:
            return f"{self.lo} <= {self.param} <= {self.hi}"
        if self.lo is not None:
            return f"{self.param} >= {self.lo}"
        if self.hi is not None:
            return f"{self.param} <= {self.hi}"
        return f"any({self.param})"


@dataclass(frozen=True)
class Eq(Guard):
    """Guard asserting exact equality ``param == value``."""

    param: str
    value: int

    def __post_init__(self) -> None:
        _validate_ident(self.param, kind="parameter")
        _validate_int(self.value, kind="value")

    @property
    def is_presburger(self) -> bool:
        return True

    def referenced_params(self) -> frozenset[str]:
        return frozenset({self.param})

    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        val = _lookup_int_binding(bindings, self.param)
        return val is not None and val == self.value

    def to_c_expr(self) -> str:
        return f"({self.param} == {self.value})"

    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> str:
        _check_params_cover(self.referenced_params(), params)
        return f"({self.param} = {self.value})"

    def __str__(self) -> str:
        return f"{self.param} == {self.value}"


@dataclass(frozen=True)
class StrideOne(Guard):
    """Runtime-only guard checking unit element stride along ``axis`` of ``array_n..."""

    array_name: str
    axis: int = -1

    def __post_init__(self) -> None:
        _validate_ident(self.array_name, kind="array_name")
        _validate_int(self.axis, kind="axis")

    @property
    def is_presburger(self) -> bool:
        return False

    def referenced_params(self) -> frozenset[str]:
        return frozenset()

    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        if self.array_name not in bindings:
            return False
        arr = _unwrap_array_for_stride(bindings[self.array_name])
        if arr is None:
            return False
        ndim = int(arr.ndim)
        if ndim == 0:
            return False
        ax = self.axis if self.axis >= 0 else ndim + self.axis
        if ax < 0 or ax >= ndim:
            return False
        return int(arr.strides[ax]) == int(arr.itemsize)

    def to_c_expr(self) -> None:
        return None

    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> None:
        return None

    def __str__(self) -> str:
        return f"stride_one({self.array_name}, axis={self.axis})"


_VALID_COMPARE_OPS = frozenset({"==", "<=", "<", ">=", ">"})


@dataclass(frozen=True)
class Compare(Guard):
    """Presburger-exact comparison ``lhs <op> rhs`` over symbolic params or ints."""

    lhs: str
    op: str
    rhs: str | int

    def __post_init__(self) -> None:
        _validate_ident(self.lhs, kind="lhs")
        if self.op not in _VALID_COMPARE_OPS:
            allowed = ", ".join(sorted(_VALID_COMPARE_OPS))
            raise ValueError(f"Compare op must be one of {allowed}, got {self.op!r}")
        if isinstance(self.rhs, str):
            _validate_ident(self.rhs, kind="rhs")
        else:
            _validate_int(self.rhs, kind="rhs")

    @property
    def is_presburger(self) -> bool:
        return True

    def referenced_params(self) -> frozenset[str]:
        if isinstance(self.rhs, str):
            return frozenset({self.lhs, self.rhs})
        return frozenset({self.lhs})

    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        lv = _lookup_int_binding(bindings, self.lhs)
        if lv is None:
            return False
        rv = (
            _lookup_int_binding(bindings, self.rhs)
            if isinstance(self.rhs, str)
            else self.rhs
        )
        if rv is None:
            return False
        if self.op == "==":
            return lv == rv
        if self.op == "<=":
            return lv <= rv
        if self.op == "<":
            return lv < rv
        if self.op == ">=":
            return lv >= rv
        return lv > rv

    def to_c_expr(self) -> str:
        return f"({self.lhs} {self.op} {self.rhs})"

    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> str:
        _check_params_cover(self.referenced_params(), params)
        isl_op = "=" if self.op == "==" else self.op
        return f"({self.lhs} {isl_op} {self.rhs})"

    def __str__(self) -> str:
        return f"{self.lhs} {self.op} {self.rhs}"


@dataclass(frozen=True, init=False)
class LinearGuard(Guard):
    """Presburger-exact affine relation ``sum(c_i * p_i) <op> rhs``."""

    coeffs: tuple[tuple[str, int], ...]
    rhs: int
    op: str

    def __init__(
        self,
        coeffs: Mapping[str, int] | Sequence[tuple[str, int]],
        rhs: int = 0,
        op: str = "<=",
    ) -> None:
        if op not in _VALID_COMPARE_OPS:
            allowed = ", ".join(sorted(_VALID_COMPARE_OPS))
            raise ValueError(f"LinearGuard op must be one of {allowed}, got {op!r}")
        _validate_int(rhs, kind="rhs")
        items = coeffs.items() if isinstance(coeffs, Mapping) else coeffs
        accum: dict[str, int] = {}
        for name, c in items:
            _validate_ident(str(name), kind="parameter")
            ci = _validate_int(c, kind="coefficient")
            if ci != 0:
                accum[str(name)] = accum.get(str(name), 0) + ci
        norm = tuple(sorted((k, v) for k, v in accum.items() if v != 0))
        if not norm:
            raise ValueError("LinearGuard requires at least one nonzero coefficient")
        object.__setattr__(self, "coeffs", norm)
        object.__setattr__(self, "rhs", int(rhs))
        object.__setattr__(self, "op", op)

    @property
    def is_presburger(self) -> bool:
        return True

    def referenced_params(self) -> frozenset[str]:
        return frozenset(name for name, _ in self.coeffs)

    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        total = 0
        for name, coeff in self.coeffs:
            val = _lookup_int_binding(bindings, name)
            if val is None:
                return False
            total += coeff * val
        if self.op == "==":
            return total == self.rhs
        if self.op == "<=":
            return total <= self.rhs
        if self.op == "<":
            return total < self.rhs
        if self.op == ">=":
            return total >= self.rhs
        return total > self.rhs

    def _format_lhs(self) -> str:
        parts: list[str] = []
        for idx, (name, coeff) in enumerate(self.coeffs):
            if idx == 0:
                if coeff == 1:
                    parts.append(name)
                elif coeff == -1:
                    parts.append(f"-{name}")
                else:
                    parts.append(f"{coeff} * {name}")
            else:
                sign = "+" if coeff > 0 else "-"
                ac = abs(coeff)
                term = name if ac == 1 else f"{ac} * {name}"
                parts.append(f" {sign} {term}")
        return "".join(parts)

    def to_c_expr(self) -> str:
        return f"(({self._format_lhs()}) {self.op} {self.rhs})"

    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> str:
        _check_params_cover(self.referenced_params(), params)
        isl_op = "=" if self.op == "==" else self.op
        return f"({self._format_lhs()} {isl_op} {self.rhs})"

    def __str__(self) -> str:
        return f"{self._format_lhs()} {self.op} {self.rhs}"


@dataclass(frozen=True)
class Aligned(Guard):
    """Runtime-only guard checking byte alignment of ``array_name``'s data buffer."""

    array_name: str
    alignment_bytes: int = 32

    def __post_init__(self) -> None:
        _validate_ident(self.array_name, kind="array_name")
        ab = _validate_int(self.alignment_bytes, kind="alignment_bytes")
        if ab <= 0 or (ab & (ab - 1)) != 0:
            raise ValueError(
                f"alignment_bytes must be a positive power of two, got {ab}"
            )

    @property
    def is_presburger(self) -> bool:
        return False

    def referenced_params(self) -> frozenset[str]:
        return frozenset()

    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        if self.array_name not in bindings:
            return False
        arr = _unwrap_array_for_stride(bindings[self.array_name])
        if arr is None:
            return False
        ctypes_view = getattr(arr, "ctypes", None)
        ptr = getattr(ctypes_view, "data", None)
        if ptr is None:
            return False
        return (int(ptr) % self.alignment_bytes) == 0

    def to_c_expr(self) -> None:
        return None

    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> None:
        return None

    def __str__(self) -> str:
        return f"aligned({self.array_name}, {self.alignment_bytes})"


@dataclass(frozen=True)
class Monotone(Guard):
    """Timsort-style runtime guard checking sorted / monotone order along ``axis``."""

    array_name: str
    strict: bool = False
    descending: bool = False
    axis: int = -1

    def __post_init__(self) -> None:
        _validate_ident(self.array_name, kind="array_name")
        _validate_int(self.axis, kind="axis")

    @property
    def is_presburger(self) -> bool:
        return False

    def referenced_params(self) -> frozenset[str]:
        return frozenset()

    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        if self.array_name not in bindings:
            return False
        arr = _unwrap_array_for_stride(bindings[self.array_name])
        if arr is None:
            return False
        import numpy as np

        np_arr = np.asarray(arr)
        if np_arr.ndim == 0:
            return False
        ax = self.axis if self.axis >= 0 else np_arr.ndim + self.axis
        if ax < 0 or ax >= np_arr.ndim:
            return False
        if np_arr.shape[ax] <= 1:
            return True
        if np.issubdtype(np_arr.dtype, np.floating) and np.isnan(np_arr).any():
            return False
        sl_lo = [slice(None)] * np_arr.ndim
        sl_hi = [slice(None)] * np_arr.ndim
        sl_lo[ax] = slice(None, -1)
        sl_hi[ax] = slice(1, None)
        left = np_arr[tuple(sl_lo)]
        right = np_arr[tuple(sl_hi)]
        if self.descending:
            return bool(np.all(left > right if self.strict else left >= right))
        return bool(np.all(left < right if self.strict else left <= right))

    def to_c_expr(self) -> None:
        return None

    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> None:
        return None

    def __str__(self) -> str:
        order = "desc" if self.descending else "asc"
        if self.strict:
            order = f"strict_{order}"
        return f"monotone({self.array_name}, {order}, axis={self.axis})"


@dataclass(frozen=True, init=False)
class All(Guard):
    """Conjunction of zero or more guards (empty conjunction is tautologically true)."""

    guards: tuple[Guard, ...]

    def __init__(self, *guards: Guard) -> None:
        flat: list[Guard] = []
        for g in guards:
            if not isinstance(g, Guard):
                raise TypeError(
                    f"All() expects Guard instances, got {type(g).__name__}"
                )
            if isinstance(g, All):
                flat.extend(g.guards)
            else:
                flat.append(g)
        object.__setattr__(self, "guards", tuple(flat))

    @property
    def is_presburger(self) -> bool:
        return all(g.is_presburger for g in self.guards)

    def referenced_params(self) -> frozenset[str]:
        out: set[str] = set()
        for g in self.guards:
            out.update(g.referenced_params())
        return frozenset(out)

    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        return all(g.eval_runtime(bindings) for g in self.guards)

    def to_c_expr(self) -> str | None:
        if not self.guards:
            return "1"
        parts: list[str] = []
        for g in self.guards:
            expr = g.to_c_expr()
            if expr is None:
                return None
            parts.append(expr)
        if len(parts) == 1:
            return parts[0]
        return f"({' && '.join(parts)})"

    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> str | None:
        if not self.guards:
            return "0 = 0"
        if not self.is_presburger:
            return None
        parts: list[str] = []
        for g in self.guards:
            c = g.to_isl_constraints(params)
            if c is None:
                return None
            parts.append(c)
        if len(parts) == 1:
            return parts[0]
        return f"({' and '.join(parts)})"

    def __str__(self) -> str:
        if not self.guards:
            return "True"
        return " & ".join(
            f"({g})" if isinstance(g, Any) else str(g) for g in self.guards
        )


@dataclass(frozen=True, init=False)
class Any(Guard):
    """Disjunction of zero or more guards (empty disjunction is always false)."""

    guards: tuple[Guard, ...]

    def __init__(self, *guards: Guard) -> None:
        flat: list[Guard] = []
        for g in guards:
            if not isinstance(g, Guard):
                raise TypeError(
                    f"Any() expects Guard instances, got {type(g).__name__}"
                )
            if isinstance(g, Any):
                flat.extend(g.guards)
            else:
                flat.append(g)
        object.__setattr__(self, "guards", tuple(flat))

    @property
    def is_presburger(self) -> bool:
        return all(g.is_presburger for g in self.guards)

    def referenced_params(self) -> frozenset[str]:
        out: set[str] = set()
        for g in self.guards:
            out.update(g.referenced_params())
        return frozenset(out)

    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        return any(g.eval_runtime(bindings) for g in self.guards)

    def to_c_expr(self) -> str | None:
        if not self.guards:
            return "0"
        parts: list[str] = []
        for g in self.guards:
            expr = g.to_c_expr()
            if expr is None:
                return None
            parts.append(expr)
        if len(parts) == 1:
            return parts[0]
        return f"({' || '.join(parts)})"

    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> str | None:
        if not self.guards:
            return "1 = 0"
        if not self.is_presburger:
            return None
        parts: list[str] = []
        for g in self.guards:
            c = g.to_isl_constraints(params)
            if c is None:
                return None
            parts.append(c)
        if len(parts) == 1:
            return parts[0]
        return f"({' or '.join(parts)})"

    def __str__(self) -> str:
        if not self.guards:
            return "False"
        return " | ".join(
            f"({g})" if isinstance(g, All) else str(g) for g in self.guards
        )


@dataclass(frozen=True)
class Not(Guard):
    """Logical negation of a guard."""

    guard: Guard

    def __post_init__(self) -> None:
        if not isinstance(self.guard, Guard):
            raise TypeError(
                f"Not() expects a Guard instance, got {type(self.guard).__name__}"
            )

    @property
    def is_presburger(self) -> bool:
        return self.guard.is_presburger

    def referenced_params(self) -> frozenset[str]:
        return self.guard.referenced_params()

    def eval_runtime(self, bindings: Mapping[str, TypingAny]) -> bool:
        return not self.guard.eval_runtime(bindings)

    def to_c_expr(self) -> str | None:
        inner = self.guard.to_c_expr()
        if inner is None:
            return None
        return f"(!({inner}))"

    def to_isl_constraints(
        self, params: Sequence[str] | Iterable[str] | None = None
    ) -> str | None:
        if not self.is_presburger:
            return None
        inner = self.guard.to_isl_constraints(params)
        if inner is None:
            return None
        return f"(not {inner})"

    def __str__(self) -> str:
        return f"~({self.guard})"


def _check_params_cover(
    needed: frozenset[str],
    params: Sequence[str] | Iterable[str] | None,
) -> None:
    if params is None:
        return
    available = {str(p) for p in params}
    missing = needed - available
    if missing:
        raise ValueError(
            f"guard references parameter(s) {sorted(missing)!r} not present in "
            f"params={sorted(available)!r}"
        )


def _normalize_param_list(
    params: Sequence[str] | Iterable[str],
    guards: Sequence[Guard],
) -> tuple[str, ...]:
    names: list[str] = []
    seen: set[str] = set()
    for p in params:
        ps = _validate_ident(str(p), kind="parameter")
        if ps not in seen:
            seen.add(ps)
            names.append(ps)
    for g in guards:
        for p in sorted(g.referenced_params()):
            if p not in seen:
                seen.add(p)
                names.append(p)
    return tuple(names)


def _param_universe_set(
    param_names: tuple[str, ...],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
) -> TypingAny:
    import islpy as isl

    hdr = f"[{', '.join(param_names)}] -> " if param_names else ""
    conds: list[str] = []
    if non_negative:
        conds.extend(f"{p} >= 0" for p in param_names)
    if domain_constraints:
        conds.append(f"({domain_constraints})")
    body = " and ".join(conds) if conds else "0 = 0"
    return isl.Set(f"{hdr}{{ : {body} }}").coalesce()


def _guard_to_isl_set(
    guard: Guard,
    param_names: tuple[str, ...],
    universe: TypingAny,
    *,
    mode: str = "exact",
) -> TypingAny:
    """Convert ``guard`` to an ISL parameter set inside ``universe``."""
    import islpy as isl

    hdr = f"[{', '.join(param_names)}] -> " if param_names else ""
    empty = isl.Set.empty(universe.get_space())

    if isinstance(guard, StrideOne | Aligned | Monotone):
        if mode == "under":
            return empty
        if mode == "over":
            return universe
        raise ValueError(
            f"guard {guard!r} is non-Presburger and has no exact ISL representation"
        )

    if isinstance(guard, Divisible | RangeBound | Eq | Compare | LinearGuard):
        c_str = guard.to_isl_constraints(param_names)
        assert c_str is not None
        gset = isl.Set(f"{hdr}{{ : {c_str} }}")
        gset, uni = isl.align_two(gset, universe)
        return gset.intersect(uni).coalesce()

    if isinstance(guard, All):
        acc = universe
        for sub in guard.guards:
            s = _guard_to_isl_set(sub, param_names, universe, mode=mode)
            acc, s = isl.align_two(acc, s)
            acc = acc.intersect(s)
        return acc.coalesce()

    if isinstance(guard, Any):
        acc = empty
        for sub in guard.guards:
            s = _guard_to_isl_set(sub, param_names, universe, mode=mode)
            acc, s = isl.align_two(acc, s)
            acc = acc.union(s)
        return acc.coalesce()

    if isinstance(guard, Not):
        # Complement flips approximation direction:
        # under(~G) = U \ over(G), over(~G) = U \ under(G).
        inner_mode = (
            "over" if mode == "under" else ("under" if mode == "over" else "exact")
        )
        inner = _guard_to_isl_set(guard.guard, param_names, universe, mode=inner_mode)
        uni, inner = isl.align_two(universe, inner)
        return uni.subtract(inner).coalesce()

    raise TypeError(f"unsupported Guard subclass: {type(guard).__name__}")


def _sample_param_point(
    a_set: TypingAny, param_names: Sequence[str]
) -> dict[str, int] | None:
    """Sample one concrete integer parameter valuation from non-empty ``a_set``."""
    import islpy as isl

    if a_set.is_empty():
        return None
    pt = a_set.sample_point()
    out: dict[str, int] = {}
    n_p = a_set.dim(isl.dim_type.param)
    for idx in range(n_p):
        pname = a_set.get_dim_name(isl.dim_type.param, idx) or (
            param_names[idx] if idx < len(param_names) else f"p{idx}"
        )
        out[str(pname)] = int(
            pt.get_coordinate_val(isl.dim_type.param, idx).to_python()
        )
    return out


def covers_all_witness(
    guards: Sequence[Guard] | Iterable[Guard],
    params: Sequence[str] | Iterable[str],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
    max_ops: int | None = None,
) -> tuple[bool, dict[str, int] | None]:
    """Check if ISL proves ``guards`` cover ``params``, returning a gap witness."""
    import islpy as isl

    from loopty.verify.isl_quota import isl_quota

    guard_list = tuple(guards)
    param_names = _normalize_param_list(params, guard_list)
    with isl_quota(max_ops=max_ops, label="guards.covers_all"):
        universe = _param_universe_set(
            param_names,
            non_negative=non_negative,
            domain_constraints=domain_constraints,
        )
        covered = isl.Set.empty(universe.get_space())
        for g in guard_list:
            gset = _guard_to_isl_set(g, param_names, universe, mode="under")
            covered, gset = isl.align_two(covered, gset)
            covered = covered.union(gset)
        uni, cov = isl.align_two(universe, covered)
        missing = uni.subtract(cov)
        if missing.is_empty():
            return True, None
        return False, _sample_param_point(missing, param_names)


def covers_all(
    guards: Sequence[Guard] | Iterable[Guard],
    params: Sequence[str] | Iterable[str],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
    max_ops: int | None = None,
) -> bool:
    """Return ``True`` iff ISL proves ``guards`` exhaustively cover ``params``."""
    ok, _witness = covers_all_witness(
        guards,
        params,
        non_negative=non_negative,
        domain_constraints=domain_constraints,
        max_ops=max_ops,
    )
    return ok


def disjoint_witness(
    g1: Guard,
    g2: Guard,
    params: Sequence[str] | Iterable[str],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
    max_ops: int | None = None,
) -> tuple[bool, dict[str, int] | None]:
    """Check if ``g1`` and ``g2`` are disjoint, returning an overlap witness."""
    import islpy as isl

    from loopty.verify.isl_quota import isl_quota

    param_names = _normalize_param_list(params, (g1, g2))
    with isl_quota(max_ops=max_ops, label="guards.disjoint"):
        universe = _param_universe_set(
            param_names,
            non_negative=non_negative,
            domain_constraints=domain_constraints,
        )
        s1 = _guard_to_isl_set(g1, param_names, universe, mode="over")
        s2 = _guard_to_isl_set(g2, param_names, universe, mode="over")
        s1, s2 = isl.align_two(s1, s2)
        overlap = s1.intersect(s2)
        if overlap.is_empty():
            return True, None
        return False, _sample_param_point(overlap, param_names)


def disjoint(
    g1: Guard,
    g2: Guard,
    params: Sequence[str] | Iterable[str],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
    max_ops: int | None = None,
) -> bool:
    """Return ``True`` iff ISL proves ``g1`` and ``g2`` never simultaneously hold."""
    ok, _witness = disjoint_witness(
        g1,
        g2,
        params,
        non_negative=non_negative,
        domain_constraints=domain_constraints,
        max_ops=max_ops,
    )
    return ok


def _extract_conjunctive_presburger_atoms(guard: Guard) -> list[Guard]:
    """Return conjunctive atomic Presburger guards implied by ``guard``."""
    if isinstance(guard, Divisible | RangeBound | Eq | Compare | LinearGuard):
        return [guard]
    if isinstance(guard, All):
        out: list[Guard] = []
        for sub in guard.guards:
            out.extend(_extract_conjunctive_presburger_atoms(sub))
        return out
    return []


def _apply_guard_assumptions(
    sched: TypingAny,
    guard: Guard,
) -> tuple[TypingAny, list[str]]:
    """Apply conjunctive Presburger atoms of ``guard`` onto ``sched`` via ``assume``."""
    term = sched.term
    known_sizes = set(getattr(term, "sizes", ())) | set(getattr(sched, "_params", ()))
    source_sizes = getattr(getattr(sched, "_source", None), "sizes", None)

    applied_conditions: list[str] = []
    atoms = _extract_conjunctive_presburger_atoms(guard)
    if source_sizes is None:
        return sched, applied_conditions

    def _size_handle(name: str) -> TypingAny:
        if name in known_sizes and hasattr(source_sizes, name):
            return getattr(source_sizes, name)
        return None

    for atom in atoms:
        if isinstance(atom, Divisible):
            sh = _size_handle(atom.param)
            if sh is not None and atom.factor > 1:
                sched = sched.assume((sh % atom.factor) == 0)
                applied_conditions.append(str(atom))
        elif isinstance(atom, Eq):
            sh = _size_handle(atom.param)
            if sh is not None:
                sched = sched.assume(sh == atom.value)
                applied_conditions.append(str(atom))
        elif isinstance(atom, RangeBound):
            sh = _size_handle(atom.param)
            if sh is not None:
                if atom.lo is not None:
                    sched = sched.assume(sh >= atom.lo)
                    applied_conditions.append(f"{atom.param} >= {atom.lo}")
                if atom.hi is not None:
                    sched = sched.assume(sh <= atom.hi)
                    applied_conditions.append(f"{atom.param} <= {atom.hi}")
        elif isinstance(atom, Compare):
            lhs_h = _size_handle(atom.lhs)
            rhs_h = _size_handle(atom.rhs) if isinstance(atom.rhs, str) else atom.rhs
            if lhs_h is not None and rhs_h is not None:
                if atom.op == "==":
                    cond = lhs_h == rhs_h
                elif atom.op == "<=":
                    cond = lhs_h <= rhs_h
                elif atom.op == "<":
                    cond = lhs_h < rhs_h
                elif atom.op == ">=":
                    cond = lhs_h >= rhs_h
                else:
                    cond = lhs_h > rhs_h
                sched = sched.assume(cond)
                applied_conditions.append(str(atom))
        elif isinstance(atom, LinearGuard):
            # Build linear combination using size handles if all params exist.
            handles = [(c, _size_handle(p)) for p, c in atom.coeffs]
            if handles and all(h is not None for _, h in handles):
                expr_h: TypingAny = None
                for c, h in handles:
                    term_h = h if c == 1 else (c * h)
                    expr_h = term_h if expr_h is None else (expr_h + term_h)
                if atom.op == "==":
                    cond = expr_h == atom.rhs
                elif atom.op == "<=":
                    cond = expr_h <= atom.rhs
                elif atom.op == "<":
                    cond = expr_h < atom.rhs
                elif atom.op == ">=":
                    cond = expr_h >= atom.rhs
                else:
                    cond = expr_h > atom.rhs
                try:
                    sched = sched.assume(cond)
                    applied_conditions.append(str(atom))
                except (TypeError, ValueError):
                    pass
    return sched, applied_conditions


def _apply_guard_assumptions_and_gist(
    base_schedule: TypingAny,
    guard: Guard,
) -> tuple[TypingAny, dict[str, TypingAny]]:
    """Narrow ``base_schedule`` using ``guard``'s Presburger bounds and ISL gist."""
    from loopty.verify.isl_quota import isl_quota

    sched, applied_conditions = _apply_guard_assumptions(base_schedule, guard)
    term = sched.term
    known_sizes = set(getattr(term, "sizes", ())) | set(getattr(sched, "_params", ()))

    # Compute ISL gist_params simplification on the schedule's instance domain
    # under the guard's Presburger over-approximation.
    gist_summary: str | None = None
    isl_constraint = guard.to_isl_constraints() if guard.is_presburger else None
    param_names = tuple(sorted(known_sizes | set(guard.referenced_params())))
    if param_names:
        with isl_quota(label="guards.gist_specialize"):
            universe = _param_universe_set(param_names, non_negative=True)
            guard_set = _guard_to_isl_set(guard, param_names, universe, mode="over")
            inst = getattr(sched, "_instances", None)
            if inst is not None and not guard_set.is_empty():
                ctx_params = guard_set.align_params(inst.get_space())
                narrowed = inst.align_params(ctx_params.get_space()).intersect_params(
                    ctx_params
                )
                gisted = narrowed.gist_params(ctx_params)
                gist_summary = str(gisted)

    details = {
        "guard": str(guard),
        "is_presburger": guard.is_presburger,
        "isl_constraint": isl_constraint,
        "c_expr": guard.to_c_expr(),
        "applied_assumptions": tuple(applied_conditions),
        "gist_instances": gist_summary,
    }
    return sched, details


def _apply_specialized_transform(
    base_schedule: TypingAny,
    guard: Guard,
    transform: Callable[[TypingAny], TypingAny],
) -> tuple[TypingAny, dict[str, TypingAny]]:
    """Apply guard assumptions + ``transform``, respecting derivation-order rules."""
    from loopty.schedule.streaming import IllegalStreaming

    narrowed, cert = _apply_guard_assumptions_and_gist(base_schedule, guard)
    try:
        specialized = transform(narrowed)
    except IllegalStreaming as exc:
        if "comes after assume(" not in str(exc):
            raise
        # A mathematical derivation step (e.g. splitting a reduction sum) must
        # precede assume(...). Apply transform on base_schedule first, then add
        # the guard's Presburger assumptions.
        transformed = transform(base_schedule)
        specialized, applied = _apply_guard_assumptions(transformed, guard)
        cert = {**cert, "applied_assumptions": tuple(applied)}
    return specialized, cert


def _schedule_assumptions_isl_set(
    sched: TypingAny,
    param_names: tuple[str, ...],
    universe: TypingAny,
) -> TypingAny:
    """Convert ``sched._assumptions`` into an ISL parameter set inside ``universe``."""
    import islpy as isl

    from loopty.schedule.helpers import _assumption_text

    assumptions = tuple(getattr(sched, "_assumptions", ()) or ())
    if not assumptions:
        return universe

    sizes = (
        set(param_names)
        | set(getattr(sched.term, "sizes", ()))
        | set(getattr(sched, "_params", ()))
    )
    hdr = f"[{', '.join(param_names)}] -> " if param_names else ""
    acc = universe
    for expr in assumptions:
        text = _assumption_text(expr, sizes, str(expr))
        aset = isl.Set(f"{hdr}{{ : {text} }}")
        acc, aset = isl.align_two(acc, aset)
        acc = acc.intersect(aset)
    return acc.coalesce()


def _same_kernel_family(base_sched: TypingAny, branch_sched: TypingAny) -> bool:
    """Verify ``branch_sched`` computes the same kernel as ``base_sched``."""
    base_term = getattr(base_sched, "term", None)
    branch_term = getattr(branch_sched, "term", None)
    if base_term is None or branch_term is None:
        return False
    if branch_term is base_term or branch_term == base_term:
        return True
    # Derived terms (e.g. via split on approx reduction) must come from the same
    # kernel source family and preserve parameter signature & output array names.
    if getattr(base_term, "name", None) != getattr(branch_term, "name", None):
        return False
    base_params = tuple((n, str(t)) for n, t in getattr(base_term, "params", ()))
    branch_params = tuple((n, str(t)) for n, t in getattr(branch_term, "params", ()))
    if base_params != branch_params:
        return False
    base_outs = {s.assignee.array for s in getattr(base_term, "stmts", ())}
    branch_outs = {s.assignee.array for s in getattr(branch_term, "stmts", ())}
    if base_outs != branch_outs:
        return False
    base_src = getattr(base_sched, "_source", None)
    branch_src = getattr(branch_sched, "_source", None)
    base_origin = getattr(base_src, "_origin", base_src)
    branch_origin = getattr(branch_src, "_origin", branch_src)
    branch_parent = getattr(branch_sched, "_parent_source", None)
    return bool(
        branch_src is base_src
        or (base_origin is not None and branch_origin is base_origin)
        or (branch_parent is not None and branch_parent is base_src)
    )


def _verify_branch_equivalence(
    base_schedule: TypingAny,
    branch: DispatchBranch,
    dispatch_name: str,
    branch_idx: int,
) -> TypingAny:
    """Statically prove branch soundness/equivalence on its guarded subdomain.

    Checks:
    1. Semantic term/kernel family identity (refuses unrelated kernel schedules).
    2. Buildability and 0 ``Status.REFUTED`` obligations on the branch schedule.
    3. Exact ISL implication: ``(base_assumptions & guard) => branch_assumptions``
       (refusing unjustified assumptions with a concrete ISL counterexample).
    4. Exact ISL instance-domain preservation on the guarded subdomain when in the
       same iteration space.
    """
    import islpy as isl
    from lanky.ledger import Fact, Status, fact_id

    from loopty.verify.isl_quota import isl_quota

    br_sched = branch.schedule
    guard = branch.guard
    label = branch.label
    owner = getattr(base_schedule.term, "name", dispatch_name)

    # 1. Kernel / Term family identity
    if not _same_kernel_family(base_schedule, br_sched):
        base_name = getattr(getattr(base_schedule, "term", None), "name", "<unknown>")
        br_name = getattr(getattr(br_sched, "term", None), "name", "<unknown>")
        raise UnsoundSpecialization(
            f"unsound specialization for branch {label!r}: specialized schedule "
            f"target kernel {br_name!r} does not match base kernel {base_name!r}",
            guard=guard,
            branch_label=label,
            kind="term-mismatch",
        )

    # 2. Buildability & zero REFUTED obligations
    ok, reason = getattr(br_sched, "buildable", (True, ""))
    if not ok:
        raise UnsoundSpecialization(
            f"unsound specialization for branch {label!r}: schedule is not buildable "
            f"({reason})",
            guard=guard,
            branch_label=label,
            kind="unbuildable",
        )

    facts_fn = getattr(br_sched, "facts", None)
    if callable(facts_fn):
        for f in facts_fn():
            st = getattr(f, "status", None)
            if getattr(st, "value", str(st)) == "refuted":
                raise UnsoundSpecialization(
                    f"unsound specialization for branch {label!r}: refuted obligation "
                    f"({getattr(f, 'statement', f)})",
                    guard=guard,
                    branch_label=label,
                    kind="refuted-obligation",
                )

    # 3. ISL implication: (U & base_assumptions & guard_over) <= branch_assumptions
    base_sizes = set(getattr(base_schedule.term, "sizes", ())) | set(
        getattr(base_schedule, "_params", ())
    )
    br_sizes = set(getattr(br_sched.term, "sizes", ())) | set(
        getattr(br_sched, "_params", ())
    )
    param_names = tuple(sorted(base_sizes | br_sizes | set(guard.referenced_params())))

    assumption_verified = True
    domain_verified = True
    with isl_quota(label="guards.verify_equivalence"):
        universe = _param_universe_set(param_names, non_negative=True)
        base_assumed = _schedule_assumptions_isl_set(
            base_schedule, param_names, universe
        )
        guard_set = _guard_to_isl_set(guard, param_names, universe, mode="over")
        base_assumed, guard_set = isl.align_two(base_assumed, guard_set)
        guarded_domain = base_assumed.intersect(guard_set).coalesce()

        br_assumed = _schedule_assumptions_isl_set(br_sched, param_names, universe)
        gd_al, br_al = isl.align_two(guarded_domain, br_assumed)
        unjustified = gd_al.subtract(br_al)
        if not unjustified.is_empty():
            witness = _sample_param_point(unjustified, param_names)
            raise UnsoundSpecialization(
                f"unsound specialization for branch {label!r}: branch assumptions are "
                f"not implied by guard ({guard}); counterexample: {witness}",
                counterexample=witness,
                guard=guard,
                branch_label=label,
                kind="assumption-unsound",
            )

        # 4. Instance-domain preservation when base & branch share the same space
        base_inst = getattr(base_schedule, "_instances", None)
        br_inst = getattr(br_sched, "_instances", None)
        if (
            base_inst is not None
            and br_inst is not None
            and not guarded_domain.is_empty()
            and base_inst.get_space().has_equal_tuples(br_inst.get_space())
        ):
            ctx_b = guarded_domain.align_params(base_inst.get_space())
            b_sub = base_inst.align_params(ctx_b.get_space()).intersect_params(ctx_b)
            ctx_s = guarded_domain.align_params(br_inst.get_space())
            s_sub = br_inst.align_params(ctx_s.get_space()).intersect_params(ctx_s)
            b_sub, s_sub = isl.align_two(b_sub, s_sub)
            diff = b_sub.subtract(s_sub).union(s_sub.subtract(b_sub))
            if not diff.is_empty():
                witness = _sample_param_point(diff, param_names)
                raise UnsoundSpecialization(
                    f"unsound specialization for branch {label!r}: specialized "
                    f"instance domain disagrees with base kernel on guard ({guard}); "
                    f"counterexample: {witness}",
                    counterexample=witness,
                    guard=guard,
                    branch_label=label,
                    kind="domain-mismatch",
                )

    return Fact(
        id=fact_id(
            "dispatch-equivalence",
            owner,
            detail=f"{dispatch_name}:{branch_idx}:{label}",
        ),
        kind="dispatch-equivalence",
        statement=(
            f"specialized branch {label!r} of {dispatch_name!r} agrees with general "
            f"kernel {owner!r} on guarded subdomain ({guard}): assumptions implied "
            f"by guard and 0 refuted obligations"
        ),
        status=Status.DECIDED,
        decided_by="isl",
        owner=owner,
        provenance={
            "branch_index": branch_idx,
            "label": label,
            "guard": str(guard),
            "params": param_names,
            "assumption_implication_verified": assumption_verified,
            "domain_preservation_verified": domain_verified,
            "zero_refuted": True,
        },
    )


def _build_coverage_certificate(
    branches: tuple[DispatchBranch, ...],
    fallback: TypingAny,
    name: str,
    *,
    require_disjoint: bool = False,
) -> tuple[TypingAny, tuple[TypingAny, ...], TypingAny | None]:
    """Build formal ISL coverage, disjointness, and branch ``Fact`` records."""
    from lanky.ledger import Fact, Status, fact_id

    term = fallback.term
    owner = getattr(term, "name", name)
    params = tuple(
        sorted(
            set(getattr(term, "sizes", ()))
            | {p for b in branches for p in b.guard.referenced_params()}
        )
    )

    branch_guards = tuple(b.guard for b in branches)
    if branch_guards:
        fallback_guard: Guard = Not(Any(*branch_guards))
        all_guards: tuple[Guard, ...] = (*branch_guards, fallback_guard)
    else:
        fallback_guard = All()
        all_guards = (fallback_guard,)

    # When all branch guards are Presburger, ISL verifies exact 100% partition
    presburger_verified = all(g.is_presburger for g in branch_guards) and covers_all(
        all_guards, params, non_negative=True
    )
    if all(g.is_presburger for g in branch_guards) and not presburger_verified:
        raise RuntimeError(
            f"internal error: ISL failed to verify fallback totality for {name!r}"
        )

    disjoint_fact: TypingAny | None = None
    if require_disjoint:
        for i in range(len(branches)):
            for j in range(i + 1, len(branches)):
                bi, bj = branches[i], branches[j]
                is_disj, witness = disjoint_witness(
                    bi.guard, bj.guard, params, non_negative=True
                )
                if not is_disj:
                    raise UnsoundSpecialization(
                        f"overlapping specialization branches {bi.label!r} "
                        f"({bi.guard}) and {bj.label!r} ({bj.guard}); "
                        f"overlap counterexample: {witness}",
                        counterexample=witness,
                        guard=bj.guard,
                        branch_label=bj.label,
                        kind="overlap",
                    )
        disjoint_fact = Fact(
            id=fact_id(
                "dispatch-disjointness",
                owner,
                detail=f"{name}:{','.join(b.label for b in branches) or 'empty'}",
            ),
            kind="dispatch-disjointness",
            statement=(
                f"all {len(branches)} specialized branch guards of {name!r} are "
                f"pairwise disjoint over ({', '.join(params) or 'constant'})"
            ),
            status=Status.DECIDED,
            decided_by="isl",
            owner=owner,
            provenance={
                "dispatch_name": name,
                "branch_count": len(branches),
                "params": params,
            },
        )

    branch_labels = ",".join(b.label for b in branches) or "fallback-only"
    param_desc = ", ".join(params) or "constant"
    branch_guards_str = " | ".join(str(b.guard) for b in branches) or "False"
    cov_stmt = (
        f"dispatch schedule {name!r} with branches [{branch_labels}] and general "
        f"fallback covers 100% of parameter domain ({param_desc}): "
        f"fallback covers ~({branch_guards_str})"
    )
    coverage_fact = Fact(
        id=fact_id("dispatch-coverage", owner, detail=f"{name}:{branch_labels}"),
        kind="dispatch-coverage",
        statement=cov_stmt,
        status=Status.DECIDED,
        decided_by="isl" if presburger_verified else "structural-totality",
        owner=owner,
        provenance={
            "dispatch_name": name,
            "branches": tuple(
                {
                    "label": b.label,
                    "guard": str(b.guard),
                    "presburger": b.guard.is_presburger,
                }
                for b in branches
            ),
            "fallback_guard": str(fallback_guard),
            "isl_verified_coverage": presburger_verified,
            "params": params,
        },
    )

    branch_facts: list[TypingAny] = []
    for idx, b in enumerate(branches):
        cert = b.certificate if isinstance(b.certificate, Mapping) else {}
        bfact = Fact(
            id=fact_id(
                "dispatch-branch",
                owner,
                detail=f"{name}:{idx}:{b.label}",
            ),
            kind="dispatch-branch",
            statement=(
                f"specialized branch {b.label!r} of {name!r} executes only when "
                f"guard ({b.guard}) holds"
            ),
            status=Status.DECIDED,
            decided_by="isl" if b.guard.is_presburger else "runtime-guard",
            owner=owner,
            provenance={
                "branch_index": idx,
                "label": b.label,
                "guard": str(b.guard),
                "isl_constraint": cert.get("isl_constraint"),
                "applied_assumptions": cert.get("applied_assumptions", ()),
                "gist_instances": cert.get("gist_instances"),
            },
        )
        branch_facts.append(bfact)
    return coverage_fact, tuple(branch_facts), disjoint_fact


# {{{ Branch-hoisted C / Wasm / OpenCL codegen and native C dispatcher


def _sanitize_c_ident(label: str) -> str:
    cleaned = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in label)
    while "__" in cleaned:
        cleaned = cleaned.replace("__", "_")
    cleaned = cleaned.strip("_") or "fast"
    if cleaned[0].isdigit():
        cleaned = f"b_{cleaned}"
    return cleaned


def _split_c_kernel_source(
    source: str,
    *,
    is_opencl: bool = False,
) -> tuple[str, str, str, str, str]:
    """Split generated kernel source into ``(preamble, qual, fn_name, sig, body)``."""
    import re

    if is_opencl:
        pat = re.compile(
            r"((?:__kernel|kernel)\s+(?:__attribute__\s*\(\(.*?\)\)\s+)*void"
            r"(?:\s+__attribute__\s*\(\(.*?\)\))*)\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{",
            re.MULTILINE | re.DOTALL,
        )
    else:
        pat = re.compile(
            r"((?:(?:extern|static|inline|__attribute__\s*\(\(.*?\)\))\s+)*void"
            r"(?:\s+__attribute__\s*\(\(.*?\)\))*)\s+"
            r"([A-Za-z_][A-Za-z0-9_]*)\s*\(([^)]*)\)\s*\{",
            re.MULTILINE | re.DOTALL,
        )
    matches = list(pat.finditer(source))
    if not matches:
        raise ValueError("could not locate generated kernel function definition")
    m = matches[-1]
    preamble = source[: m.start()].strip()
    qual = m.group(1).strip()
    fn_name = m.group(2).strip()
    sig = " ".join(m.group(3).split())
    body = source[m.end() - 1 :].strip()
    return preamble, qual, fn_name, sig, body


def _parse_c_param_names(sig: str) -> tuple[tuple[str, str], ...]:
    """Extract ``((c_type, param_name), ...)`` from a C/OpenCL parameter list."""
    import re

    out: list[tuple[str, str]] = []
    if not sig.strip() or sig.strip() == "void":
        return ()
    for raw in sig.split(","):
        part = raw.strip()
        if not part:
            continue
        m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)\s*$", part)
        if m is None:
            raise ValueError(f"cannot parse C parameter declaration: {part!r}")
        name = m.group(1)
        ctype = part[: m.start()].strip()
        out.append((ctype, name))
    return tuple(out)


def _split_preamble_blocks(preamble: str) -> list[str]:
    """Split a C/OpenCL preamble into atomic logical blocks."""
    lines = preamble.splitlines()
    blocks: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        # Keep #if ... #endif block atomic (respecting nesting)
        if stripped.startswith(("#if ", "#ifdef ", "#ifndef ")):
            buf = [line]
            depth = 1
            i += 1
            while i < n and depth > 0:
                cur = lines[i]
                cs = cur.strip()
                if cs.startswith(("#if ", "#ifdef ", "#ifndef ")):
                    depth += 1
                elif cs.startswith("#endif"):
                    depth -= 1
                buf.append(cur)
                i += 1
            blocks.append("\n".join(buf))
            continue
        # Keep backslash-continued #define blocks atomic
        if line.rstrip().endswith("\\"):
            buf = [line]
            i += 1
            while i < n:
                buf.append(lines[i])
                if not lines[i].rstrip().endswith("\\"):
                    i += 1
                    break
                i += 1
            blocks.append("\n".join(buf))
            continue
        blocks.append(line)
        i += 1
    return blocks


def _merge_preambles(preambles: Sequence[str]) -> str:
    """Deduplicate C/Wasm/OpenCL preambles safely across multiple Loopy branches."""
    includes_and_pragmas: list[str] = []
    macro_def_block: str | None = None
    helper_blocks: list[str] = []
    seen_inc: set[str] = set()
    seen_helpers: set[str] = set()
    has_undef_call = False

    for pre in preambles:
        if not pre:
            continue
        blocks = _split_preamble_blocks(pre)
        idx = 0
        while idx < len(blocks):
            blk = blocks[idx]
            s = blk.strip()
            if s.startswith("#define LOOPY_CALL_WITH_INTEGER_TYPES"):
                macro_def_block = blk
                idx += 1
                continue
            if s == "#undef LOOPY_CALL_WITH_INTEGER_TYPES":
                has_undef_call = True
                idx += 1
                continue
            if s.startswith("#define LOOPY_DEFINE_"):
                # Group #define LOOPY_DEFINE_X + call macro + #undef X
                group = [blk]
                j = idx + 1
                while j < len(blocks) and j <= idx + 2:
                    nxt = blocks[j].strip()
                    if nxt.startswith(
                        ("LOOPY_CALL_WITH_INTEGER_TYPES(", "#undef LOOPY_DEFINE_")
                    ):
                        group.append(blocks[j])
                        j += 1
                    else:
                        break
                combined = "\n".join(group)
                if combined not in seen_helpers:
                    seen_helpers.add(combined)
                    helper_blocks.append(combined)
                idx = j
                continue
            if s.startswith(("#include", "#pragma", "#if ", "#ifdef ", "#ifndef ")):
                if blk not in seen_inc:
                    seen_inc.add(blk)
                    includes_and_pragmas.append(blk)
                idx += 1
                continue
            if blk not in seen_helpers:
                seen_helpers.add(blk)
                helper_blocks.append(blk)
            idx += 1

    out: list[str] = []
    out.extend(includes_and_pragmas)
    if macro_def_block is not None:
        out.append(macro_def_block)
    out.extend(helper_blocks)
    if macro_def_block is not None and has_undef_call:
        out.append("#undef LOOPY_CALL_WITH_INTEGER_TYPES")
    return "\n".join(out)


def _emit_dispatch_code(
    dispatch: DispatchSchedule,
    target: str | None = None,
) -> str:
    """Emit branch-hoisted C, Wasm, or OpenCL dispatch code for ``dispatch``."""
    eff_target = (target or dispatch.target or "c").strip().lower()
    is_wasm = eff_target == "wasm"
    is_opencl = eff_target == "opencl" or eff_target.startswith("opencl:")

    def _emit_one(sched: TypingAny) -> str:
        s = sched if sched.target == eff_target else sched.retarget(eff_target)
        if is_wasm:
            from loopty.backends.wasm import emit_wasm_c

            return emit_wasm_c(s)
        from loopty.backends.executor import emit_code

        return emit_code(s, target=eff_target)

    fb_src = _emit_one(dispatch.fallback)
    fb_pre, fb_qual, fn_name, fb_sig, fb_body = _split_c_kernel_source(
        fb_src, is_opencl=is_opencl
    )
    param_pairs = _parse_c_param_names(fb_sig)
    call_args = ", ".join(pname for _, pname in param_pairs)

    preambles: list[str] = [fb_pre]
    helper_defs: list[str] = []
    branch_calls: list[tuple[DispatchBranch, str, str | None]] = []

    helper_qual = "static void" if is_opencl else "static inline void"

    for idx, br in enumerate(dispatch.branches):
        br_src = _emit_one(br.schedule)
        br_pre, _br_qual, _br_fn, br_sig, br_body = _split_c_kernel_source(
            br_src, is_opencl=is_opencl
        )
        preambles.append(br_pre)
        safe_lbl = _sanitize_c_ident(br.label)
        helper_name = f"{fn_name}__fastpath_{idx}_{safe_lbl}"
        c_expr = br.guard.to_c_expr()
        helper_defs.append(
            f"/* Fast path {idx}: {br.label} when ({br.guard}) */\n"
            f"{helper_qual} {helper_name}({br_sig})\n{br_body}"
        )
        branch_calls.append((br, helper_name, c_expr))

    fb_helper = f"{fn_name}__fallback"
    helper_defs.append(
        f"/* General fallback path */\n"
        f"{helper_qual} {fb_helper}({fb_sig})\n{fb_body}"
    )

    merged_preamble = _merge_preambles(preambles)
    all_c_hoistable = all(c_expr is not None for _, _, c_expr in branch_calls)

    dispatch_lines: list[str] = []
    if all_c_hoistable:
        dispatch_lines.append(
            f"/* Verified branch-hoisted dispatcher for {dispatch.name} */"
        )
        dispatch_lines.append(f"{fb_qual} {fn_name}({fb_sig})")
        dispatch_lines.append("{")
        for br, helper_name, c_expr in branch_calls:
            assert c_expr is not None
            dispatch_lines.append(f"  if ({c_expr}) /* {br.label} */")
            dispatch_lines.append("  {")
            dispatch_lines.append(f"    {helper_name}({call_args});")
            dispatch_lines.append("    return;")
            dispatch_lines.append("  }")
        dispatch_lines.append(f"  {fb_helper}({call_args});")
        dispatch_lines.append("}")
    else:
        dispatch_lines.append(
            f"/* Runtime-guarded dispatcher for {dispatch.name}: "
            "non-Presburger guards are evaluated by host CompiledDispatch */"
        )
        for br, helper_name, c_expr in branch_calls:
            kind = f"c_expr={c_expr}" if c_expr is not None else "runtime-guard"
            dispatch_lines.append(
                f"/*   branch {br.label}: {br.guard} ({kind}) -> {helper_name} */"
            )
        dispatch_lines.append(f"{fb_qual} {fn_name}({fb_sig})")
        dispatch_lines.append("{")
        for br, helper_name, c_expr in branch_calls:
            if c_expr is not None:
                dispatch_lines.append(f"  if ({c_expr}) /* {br.label} */")
                dispatch_lines.append("  {")
                dispatch_lines.append(f"    {helper_name}({call_args});")
                dispatch_lines.append("    return;")
                dispatch_lines.append("  }")
        dispatch_lines.append(f"  {fb_helper}({call_args});")
        dispatch_lines.append("}")

    sections = [
        s for s in (merged_preamble, *helper_defs, "\n".join(dispatch_lines)) if s
    ]
    return "\n\n".join(sections) + "\n"


_NATIVE_C_LIB_CACHE: dict[str, TypingAny] = {}
_NATIVE_C_LOCK = threading.Lock()


def _c_type_to_ctypes(ctype: str) -> tuple[TypingAny, bool]:
    """Map a C parameter type string to ``(ctypes_type, is_pointer)``."""
    import ctypes

    norm = " ".join(ctype.replace("__restrict__", "").replace("restrict", "").split())
    if "*" in norm:
        return ctypes.c_void_p, True
    base = norm.replace("const", "").strip()
    mapping = {
        "int8_t": ctypes.c_int8,
        "uint8_t": ctypes.c_uint8,
        "int16_t": ctypes.c_int16,
        "uint16_t": ctypes.c_uint16,
        "int32_t": ctypes.c_int32,
        "uint32_t": ctypes.c_uint32,
        "int64_t": ctypes.c_int64,
        "uint64_t": ctypes.c_uint64,
        "int": ctypes.c_int,
        "long": ctypes.c_long,
        "float": ctypes.c_float,
        "double": ctypes.c_double,
        "bool": ctypes.c_bool,
        "_Bool": ctypes.c_bool,
    }
    if base not in mapping:
        raise TypeError(f"unsupported scalar C type for NativeCDispatch: {ctype!r}")
    return mapping[base], False


def _pointee(ctype: str, param: tuple[TypingAny, str, TypingAny] | None) -> TypingAny:
    """The dtype that C code reads the array argument of type ``ctype`` in."""
    import numpy as np

    from loopty.ir.contract import array_storage

    words = [w for w in ctype.replace("*", " ").split() if "restrict" not in w]
    try:
        return np.dtype(_c_type_to_ctypes(" ".join(words))[0])
    except TypeError:
        stored = None if param is None else array_storage(*param)
        if stored is None:
            raise
        return stored


def _dispatch_schedule_build_options(dispatch: DispatchSchedule) -> tuple[str, ...]:
    """Collect unique host C ``build_options`` from all branches and fallback."""
    seen: list[str] = []
    schedules = [*(br.schedule for br in dispatch.branches), dispatch.fallback]
    for sched in schedules:
        kernel = getattr(sched, "kernel", None)
        entry = getattr(kernel, "default_entrypoint", kernel)
        opts = getattr(getattr(entry, "options", None), "build_options", None) or ()
        for flag in opts:
            s = str(flag)
            if s not in seen:
                seen.append(s)
    return tuple(seen)


def _omp_flags_for_c_source(c_source: str) -> tuple[str, ...]:
    """Return OpenMP compiler flags needed for pragmas present in ``c_source``."""
    if any(
        tok in c_source
        for tok in ("#pragma omp parallel", "#pragma omp for", "#pragma omp atomic")
    ):
        return ("-fopenmp",)
    if "#pragma omp simd" in c_source or "#pragma omp" in c_source:
        return ("-fopenmp-simd",)
    return ()


def _collect_dispatch_c_flags(
    dispatch: DispatchSchedule,
    c_source: str,
    *,
    native: bool | None = None,
    fast_math: bool | None = None,
) -> tuple[str, ...]:
    """Resolve safe C compiler flags for :class:`NativeCDispatch`."""
    from loopty.backends.fast_math import c_compiler_flags, math_policy_for

    base_policy = math_policy_for(dispatch.fallback)
    if fast_math is True:
        policy = math_policy_for(dispatch.fallback, exactness="approx")
    elif fast_math is False:
        target_ex = "exact" if base_policy.exactness == "exact" else "reassoc"
        policy = math_policy_for(dispatch.fallback, exactness=target_ex)
    else:
        policy = base_policy

    sched_opts = _dispatch_schedule_build_options(dispatch)
    want_native = ("-march=native" in sched_opts) if native is None else bool(native)

    flags: list[str] = []
    for flag in _omp_flags_for_c_source(c_source):
        if flag not in flags:
            flags.append(flag)
    if want_native:
        flags += ["-march=native", "-fno-trapping-math"]
    if "-fno-trapping-math" in sched_opts and "-fno-trapping-math" not in flags:
        flags.append("-fno-trapping-math")
    for flag in c_compiler_flags(policy):
        if flag not in flags:
            flags.append(flag)
    return tuple(flags)


class NativeCDispatch:
    """Zero-Python-branching native C dispatcher compiled from branch-hoisted C."""

    def __init__(
        self,
        dispatch: DispatchSchedule,
        *,
        native: bool | None = None,
        fast_math: bool | None = None,
    ) -> None:
        import ctypes
        import subprocess
        import tempfile
        from pathlib import Path

        from loopty.pipeline.arena import _find_c_compiler

        for br in dispatch.branches:
            if br.guard.to_c_expr() is None:
                raise ValueError(
                    f"compile_c() requires C-expressible guards, but branch "
                    f"{br.label!r} uses runtime-only guard ({br.guard}); "
                    f"use .compiled('c') instead"
                )

        self._dispatch = dispatch
        self._term = dispatch.term
        self._param_types = dict(self._term.params)
        self._param_names = tuple(name for name, _ in self._term.params)
        self._written = tuple(
            dict.fromkeys(
                stmt.assignee.array for stmt in getattr(self._term, "stmts", ())
            )
        )

        self._c_source = _emit_dispatch_code(dispatch, target="c")
        _pre, _qual, fn_name, sig, _body = _split_c_kernel_source(
            self._c_source, is_opencl=False
        )
        self._fn_name = fn_name
        self._sig_params = _parse_c_param_names(sig)

        argtypes: list[TypingAny] = []
        param_meta: list[tuple[str, TypingAny, TypingAny]] = []
        for ctype, pname in self._sig_params:
            ct, is_ptr = _c_type_to_ctypes(ctype)
            argtypes.append(ct)
            typ = self._param_types.get(pname)
            sort = getattr(typ, "dtype", None)
            param = None if sort is None else (self._term, pname, sort)
            param_meta.append((pname, ct, _pointee(ctype, param) if is_ptr else None))
        self._param_meta = tuple(param_meta)
        from loopty.backends.device_contract import CallContract
        from loopty.ir.size_conditions import assumed

        self._size_conditions = assumed(self._term, dispatch.fallback.assumptions)
        contract = CallContract(self._param_types, queue=None)
        self._contract = contract.checking_once(
            name
            for name in self._param_types
            if name not in self._written and contract.properties(name)
        )

        # Precompute fast size-parameter extraction from array arguments:
        # map each size parameter name -> (array_param_name, axis_index) when direct.
        size_extractors: dict[str, tuple[str, int]] = {}
        for pname, ptype in self._term.params:
            axes = getattr(ptype, "axes", None)
            if axes is None:
                continue
            for ax_idx, ax in enumerate(axes):
                ax_name = getattr(ax, "name", None)
                if isinstance(ax_name, str) and ax_name not in size_extractors:
                    size_extractors[ax_name] = (pname, ax_idx)
        self._size_extractors = size_extractors

        from loopty.backends.toolchain import build_flags

        cc = _find_c_compiler()
        compile_flags = (
            *build_flags(cc),
            *_collect_dispatch_c_flags(
                dispatch,
                self._c_source,
                native=native,
                fast_math=fast_math,
            ),
        )
        self._compile_flags = compile_flags
        from loopty.backends.disk_cache import (
            cache_root,
            get_native_lib,
            native_lib_key,
            put_native_lib,
        )

        cache_key = native_lib_key(
            cc=cc,
            c_source=self._c_source,
            cflags=("-O3", "-fPIC", "-shared", *compile_flags),
            libraries=("m",),
            fn_name=fn_name,
            kind="native_dispatch_so",
        )
        root = cache_root()
        mem_key = f"{root}:{cache_key}" if root is not None else None
        with _NATIVE_C_LOCK:
            lib = _NATIVE_C_LIB_CACHE.get(mem_key) if mem_key is not None else None
            if lib is None and root is not None:
                cached_so = get_native_lib(cache_key, suffix=".so")
                if cached_so is not None:
                    try:
                        lib = ctypes.CDLL(str(cached_so))
                        meta_path = cached_so.with_suffix(".meta.json")
                        if meta_path.is_file():
                            import json as _json

                            meta = _json.loads(meta_path.read_text(encoding="utf-8"))
                            if isinstance(meta.get("effective_flags"), list):
                                self._compile_flags = tuple(meta["effective_flags"])
                    except OSError:
                        try:
                            cached_so.unlink(missing_ok=True)
                        except OSError:
                            pass
                        lib = None
            if lib is None:
                with tempfile.TemporaryDirectory(
                    prefix="loopty_native_dispatch_"
                ) as build_dir:
                    bdir = Path(build_dir)
                    c_path = bdir / f"{fn_name}.c"
                    so_path = bdir / f"{fn_name}.so"
                    c_path.write_text(self._c_source, encoding="utf-8")
                    cmd = [
                        cc,
                        "-O3",
                        "-fPIC",
                        "-shared",
                        *compile_flags,
                        str(c_path),
                        "-o",
                        str(so_path),
                        "-lm",
                    ]
                    done = subprocess.run(cmd, check=False, capture_output=True)
                    if done.returncode != 0 and "-fopenmp-simd" in compile_flags:
                        # Some C toolchains lack -fopenmp-simd; retry with -fopenmp.
                        fallback_flags = tuple(
                            "-fopenmp" if f == "-fopenmp-simd" else f
                            for f in compile_flags
                        )
                        cmd = [
                            cc,
                            "-O3",
                            "-fPIC",
                            "-shared",
                            *fallback_flags,
                            str(c_path),
                            "-o",
                            str(so_path),
                            "-lm",
                        ]
                        done = subprocess.run(cmd, check=True, capture_output=True)
                        self._compile_flags = fallback_flags
                    elif done.returncode != 0:
                        done.check_returncode()
                    stored = (
                        put_native_lib(
                            cache_key,
                            so_path,
                            suffix=".so",
                            meta={
                                "fn_name": fn_name,
                                "cc": cc,
                                "effective_flags": list(self._compile_flags),
                            },
                        )
                        if root is not None
                        else None
                    )
                    if stored is not None:
                        lib = ctypes.CDLL(str(stored))
                    else:
                        lib = ctypes.CDLL(str(so_path))
            if mem_key is not None:
                _NATIVE_C_LIB_CACHE[mem_key] = lib

        fn = getattr(lib, fn_name)
        fn.argtypes = argtypes
        fn.restype = None
        self._fn = fn

    @property
    def c_source(self) -> str:
        """The compiled branch-hoisted C translation unit."""
        return self._c_source

    @property
    def compile_flags(self) -> tuple[str, ...]:
        """Compiler optimization, ISA, and OpenMP flags used to build this dispatch."""
        return self._compile_flags

    @property
    def dispatch_schedule(self) -> DispatchSchedule:
        return self._dispatch

    def __call__(
        self, *args: TypingAny, **arguments: TypingAny
    ) -> dict[str, TypingAny]:
        import ctypes

        if args:
            merged = dict(zip(self._param_names, args, strict=False))
            merged.update(arguments)
            arguments = merged

        from loopty.ir.contract import (
            argument_array,
            resolve_sizes,
            stored_number,
        )
        from loopty.ir.size_conditions import check_size_conditions

        self._contract.check(self._param_types, arguments, {}, self._written)
        if self._size_conditions:
            sizes = resolve_sizes(self._param_types, arguments)
            check_size_conditions(self._term.name, self._size_conditions, sizes)

        # The arrays the code reads: the caller's, or a converted copy of an input
        raw_arrays: dict[str, TypingAny] = {}
        c_args: list[TypingAny] = []
        resolved_sizes: dict[str, int] | None = None

        for pname, ct, dtype in self._param_meta:
            if dtype is not None:
                np_arr = argument_array(
                    self._term.name, pname, arguments[pname], dtype,
                    written=pname in self._written,
                )
                raw_arrays[pname] = np_arr
                c_args.append(ctypes.c_void_p(int(np_arr.ctypes.data)))
            elif pname in arguments:
                value = arguments[pname]
                kind = getattr(ct, "_type_", "d")
                if kind not in "fd?":
                    value = stored_number(pname, value, ct)
                c_args.append(ct(value))
            elif pname in self._size_extractors:
                arr_name, ax_idx = self._size_extractors[pname]
                np_arr = raw_arrays.get(arr_name)
                if np_arr is None:
                    val = arguments[arr_name]
                    np_arr = val.numpy() if hasattr(val, "numpy") else val
                    raw_arrays[arr_name] = np_arr
                c_args.append(ct(int(np_arr.shape[ax_idx])))
            else:
                if resolved_sizes is None:
                    resolved_sizes = resolve_sizes(self._param_types, arguments)
                c_args.append(ct(int(resolved_sizes[pname])))

        self._fn(*c_args)
        return {name: arguments[name] for name in self._written if name in arguments}


# }}}


@dataclass(frozen=True)
class DispatchBranch:
    """One priority-ordered checked specialization branch."""

    guard: Guard
    schedule: TypingAny
    label: str = ""
    certificate: TypingAny = None

    def __post_init__(self) -> None:
        if not isinstance(self.guard, Guard):
            raise TypeError(
                f"DispatchBranch.guard must be a Guard, got {type(self.guard).__name__}"
            )
        if not self.label:
            object.__setattr__(self, "label", str(self.guard))


class DispatchSchedule:
    """Timsort-style checked multi-branch schedule with guaranteed general fallback."""

    def __init__(
        self,
        branches: Sequence[DispatchBranch],
        fallback: TypingAny,
        *,
        name: str | None = None,
        base_schedule: TypingAny = None,
        verify_equivalence: bool = True,
        require_disjoint: bool = False,
    ) -> None:
        branch_list = tuple(branches)
        seen_labels: dict[str, int] = {}
        normalized: list[DispatchBranch] = []
        for idx, br in enumerate(branch_list):
            if not isinstance(br, DispatchBranch):
                raise TypeError(
                    f"branches[{idx}] must be a DispatchBranch, got {type(br).__name__}"
                )
            lbl = br.label or f"branch_{idx}"
            if lbl == "fallback":
                lbl = f"branch_{idx}"
            count = seen_labels.get(lbl, 0)
            seen_labels[lbl] = count + 1
            if count > 0:
                lbl = f"{lbl}_{count}"
            if lbl != br.label:
                br = DispatchBranch(
                    guard=br.guard,
                    schedule=br.schedule,
                    label=lbl,
                    certificate=br.certificate,
                )
            normalized.append(br)

        self._branches: tuple[DispatchBranch, ...] = tuple(normalized)
        self._fallback = fallback
        self._base_schedule = base_schedule if base_schedule is not None else fallback
        self._name = name or f"{getattr(fallback.term, 'name', 'kernel')}_dispatch"
        self._require_disjoint = bool(require_disjoint)
        self._verify_equivalence = bool(verify_equivalence)

        cov_fact, b_facts, disj_fact = _build_coverage_certificate(
            self._branches,
            self._fallback,
            self._name,
            require_disjoint=self._require_disjoint,
        )
        self._coverage_fact = cov_fact
        self._branch_facts = b_facts
        self._disjoint_fact = disj_fact

        eq_facts: list[TypingAny] = []
        if self._verify_equivalence:
            for idx, br in enumerate(self._branches):
                eq_facts.append(
                    _verify_branch_equivalence(
                        self._base_schedule, br, self._name, idx
                    )
                )
        self._equivalence_facts: tuple[TypingAny, ...] = tuple(eq_facts)

    @property
    def branches(self) -> tuple[DispatchBranch, ...]:
        """Priority-ordered specialized branches."""
        return self._branches

    @property
    def fallback(self) -> TypingAny:
        """Unconditional general fallback schedule."""
        return self._fallback

    @property
    def name(self) -> str:
        """Human-readable name of this dispatch schedule."""
        return self._name

    @property
    def term(self) -> TypingAny:
        """Underlying Loopty term of the fallback schedule."""
        return self._fallback.term

    @property
    def target(self) -> str:
        """Target backend of the fallback schedule."""
        return str(self._fallback.target)

    @property
    def coverage_fact(self) -> TypingAny:
        """ISL/structural totality certificate proving 100% domain coverage."""
        return self._coverage_fact

    @property
    def branch_facts(self) -> tuple[TypingAny, ...]:
        """Per-branch specialization proof certificates."""
        return self._branch_facts

    @property
    def equivalence_facts(self) -> tuple[TypingAny, ...]:
        """Per-branch ISL subdomain equivalence proof certificates."""
        return self._equivalence_facts

    @property
    def disjoint_fact(self) -> TypingAny | None:
        """ISL pairwise disjointness certificate when ``require_disjoint=True``."""
        return self._disjoint_fact

    @property
    def buildable(self) -> tuple[bool, str]:
        """Whether every specialized branch and the fallback schedule are buildable."""
        for br in self._branches:
            ok, msg = br.schedule.buildable
            if not ok:
                return False, f"branch {br.label!r}: {msg}"
        ok, msg = self._fallback.buildable
        if not ok:
            return False, f"fallback: {msg}"
        return True, ""

    def facts(self) -> tuple[TypingAny, ...]:
        """All formal facts: coverage, disjointness, equivalence, and schedule facts."""
        out: list[TypingAny] = [self._coverage_fact]
        if self._disjoint_fact is not None:
            out.append(self._disjoint_fact)
        out.extend(self._branch_facts)
        out.extend(self._equivalence_facts)
        seen_ids: set[str] = {f.id for f in out if hasattr(f, "id")}
        for sched in (*(b.schedule for b in self._branches), self._fallback):
            for fact in sched.facts():
                fid = getattr(fact, "id", None)
                if fid is not None and fid in seen_ids:
                    continue
                if fid is not None:
                    seen_ids.add(fid)
                out.append(fact)
        return tuple(out)

    def specialize_when(
        self,
        guard: Guard,
        transform: Callable[[TypingAny], TypingAny],
        fallback_transform: Callable[[TypingAny], TypingAny] | None = None,
        *,
        label: str | None = None,
        verify_equivalence: bool | None = None,
        require_disjoint: bool | None = None,
    ) -> DispatchSchedule:
        """Chain another checked fast-path specialization branch (Timsort-style)."""
        specialized, cert = _apply_specialized_transform(
            self._base_schedule, guard, transform
        )
        new_branch = DispatchBranch(
            guard=guard,
            schedule=specialized,
            label=label or str(guard),
            certificate=cert,
        )
        new_fallback = (
            fallback_transform(self._fallback)
            if fallback_transform is not None
            else self._fallback
        )
        return DispatchSchedule(
            branches=(*self._branches, new_branch),
            fallback=new_fallback,
            name=self._name,
            base_schedule=self._base_schedule,
            verify_equivalence=(
                self._verify_equivalence
                if verify_equivalence is None
                else verify_equivalence
            ),
            require_disjoint=(
                self._require_disjoint
                if require_disjoint is None
                else require_disjoint
            ),
        )

    def fast_path(
        self,
        guard: Guard,
        transform: Callable[[TypingAny], TypingAny],
        fallback_transform: Callable[[TypingAny], TypingAny] | None = None,
        *,
        label: str | None = None,
        verify_equivalence: bool | None = None,
        require_disjoint: bool | None = None,
    ) -> DispatchSchedule:
        """Ergonomic alias for :meth:`specialize_when`."""
        return self.specialize_when(
            guard,
            transform,
            fallback_transform=fallback_transform,
            label=label,
            verify_equivalence=verify_equivalence,
            require_disjoint=require_disjoint,
        )

    def emit_code(self, target: str | None = None) -> str:
        """Emit branch-hoisted C, Wasm, or OpenCL dispatch source code."""
        return _emit_dispatch_code(self, target=target)

    def compile_c(
        self,
        *,
        native: bool | None = None,
        fast_math: bool | None = None,
    ) -> NativeCDispatch:
        """Compile a zero-Python-overhead branch-hoisted native C dispatcher.

        Parameters
        ----------
        native:
            When ``True``, pass ``-march=native`` (plus ``-fno-math-errno`` and
            ``-fno-trapping-math``). When ``False``, compile for a portable ISA.
            When ``None`` (default), inherit ``-march=native`` automatically if
            any branch or fallback schedule applied :meth:`Schedule.with_host_isa`.
        fast_math:
            Optional exactness override: ``True`` requests ``exactness="approx"``
            (refused on ``"exact"`` kernels), ``False`` disables ``-ffast-math``
            while preserving legal FMA contraction, and ``None`` uses the
            schedule's inferred :class:`~loopty.backends.fast_math.MathPolicy`.
        """
        sched = self if self.target == "c" else self.retarget("c")
        return NativeCDispatch(sched, native=native, fast_math=fast_math)

    def retarget(self, target: str) -> DispatchSchedule:
        """Return a new :class:`DispatchSchedule` targeting ``target``."""
        new_branches = tuple(
            DispatchBranch(
                guard=b.guard,
                schedule=(
                    b.schedule
                    if b.schedule.target == target
                    else b.schedule.retarget(target)
                ),
                label=b.label,
                certificate=b.certificate,
            )
            for b in self._branches
        )
        new_fallback = (
            self._fallback
            if self._fallback.target == target
            else self._fallback.retarget(target)
        )
        new_base = (
            self._base_schedule
            if self._base_schedule.target == target
            else self._base_schedule.retarget(target)
        )
        return DispatchSchedule(
            branches=new_branches,
            fallback=new_fallback,
            name=self._name,
            base_schedule=new_base,
            verify_equivalence=self._verify_equivalence,
            require_disjoint=self._require_disjoint,
        )

    def compiled(
        self,
        queue: TypingAny = None,
        *,
        target: str | None = None,
    ) -> CompiledDispatch:
        """Compile specialized branches and fallback into a runtime dispatcher."""
        # Support disp.compiled("c"), disp.compiled(target="c"), and disp.compiled(q).
        if isinstance(queue, str) and target is None:
            target = queue
            queue = None
        sched = self.retarget(target) if target is not None else self
        return CompiledDispatch(sched, queue=queue)

    def __repr__(self) -> str:
        blist = ", ".join(f"{b.label!r}" for b in self._branches)
        return f"DispatchSchedule({self._name!r}, branches=[{blist}], fallback=general)"


class CompiledDispatch:
    """Compiled runtime dispatcher for a :class:`DispatchSchedule`."""

    def __init__(
        self,
        dispatch: DispatchSchedule,
        *,
        queue: TypingAny = None,
    ) -> None:
        self._dispatch = dispatch
        self._queue = queue
        self._term = dispatch.term
        self._param_types = dict(self._term.params)
        self._param_names = tuple(name for name, _ in self._term.params)
        self._compiled_branches: tuple[tuple[DispatchBranch, TypingAny], ...] = tuple(
            (br, br.schedule.compiled(queue)) for br in dispatch.branches
        )
        self._compiled_fallback = dispatch.fallback.compiled(queue)
        self._lock = threading.Lock()
        self._stats: dict[str, int] = {br.label: 0 for br in dispatch.branches}
        self._stats["fallback"] = 0
        self._last_branch: str | None = None

    @property
    def dispatch_schedule(self) -> DispatchSchedule:
        """The :class:`DispatchSchedule` this dispatcher was compiled from."""
        return self._dispatch

    @property
    def last_branch(self) -> str | None:
        """Label of the branch executed on the most recent call (or ``'fallback'``)."""
        return self._last_branch

    def dispatch_stats(self) -> dict[str, int]:
        """Return a snapshot mapping branch labels and ``'fallback'`` to hit counts."""
        with self._lock:
            return dict(self._stats)

    def reset_stats(self) -> None:
        """Reset all per-branch hit counters to zero."""
        with self._lock:
            for k in self._stats:
                self._stats[k] = 0
            self._last_branch = None

    def _build_bindings(
        self, arguments: Mapping[str, TypingAny]
    ) -> dict[str, TypingAny]:
        from loopty.ir.contract import resolve_sizes

        bindings: dict[str, TypingAny] = dict(arguments)
        sizes = resolve_sizes(self._param_types, arguments)
        for k, v in sizes.items():
            bindings.setdefault(k, int(v))
        return bindings

    def select_branch(
        self, arguments: Mapping[str, TypingAny]
    ) -> tuple[str, TypingAny]:
        """Return ``(label, compiled_fn)`` matching ``arguments`` without running."""
        bindings = self._build_bindings(arguments)
        for br, compiled_fn in self._compiled_branches:
            if br.guard.eval_runtime(bindings):
                return br.label, compiled_fn
        return "fallback", self._compiled_fallback

    def __call__(
        self,
        *args: TypingAny,
        queue: TypingAny = None,
        wait_for: TypingAny = None,
        **arguments: TypingAny,
    ) -> dict[str, TypingAny]:
        if args:
            if len(args) > len(self._param_names):
                raise TypeError(
                    f"{self._dispatch.name} takes at most {len(self._param_names)} "
                    f"positional arguments, got {len(args)}"
                )
            merged = dict(zip(self._param_names, args, strict=False))
            for k, v in arguments.items():
                if k in merged:
                    raise TypeError(
                        f"{self._dispatch.name} got multiple values for argument {k!r}"
                    )
                merged[k] = v
            arguments = merged

        label, compiled_fn = self.select_branch(arguments)
        with self._lock:
            self._stats[label] = self._stats.get(label, 0) + 1
            self._last_branch = label

        call_queue = queue if queue is not None else self._queue
        if call_queue is not None or wait_for is not None:
            return compiled_fn(call_queue, wait_for=wait_for, **arguments)
        return compiled_fn(**arguments)

    def __repr__(self) -> str:
        stats = self.dispatch_stats()
        return f"CompiledDispatch({self._dispatch.name!r}, stats={stats!r})"


def specialize_when(
    schedule: TypingAny,
    guard: Guard,
    transform: Callable[[TypingAny], TypingAny],
    fallback_transform: Callable[[TypingAny], TypingAny] | None = None,
    *,
    label: str | None = None,
    name: str | None = None,
    verify_equivalence: bool = True,
    require_disjoint: bool = False,
) -> DispatchSchedule:
    """Create a Timsort-style verified :class:`DispatchSchedule` from ``schedule``."""
    if isinstance(schedule, DispatchSchedule):
        return schedule.specialize_when(
            guard,
            transform,
            fallback_transform=fallback_transform,
            label=label,
            verify_equivalence=verify_equivalence,
            require_disjoint=require_disjoint,
        )
    if not isinstance(guard, Guard):
        raise TypeError(
            f"specialize_when() expects a Guard instance, got {type(guard).__name__}"
        )
    if not callable(transform):
        raise TypeError(
            "specialize_when() transform must be callable, "
            f"got {type(transform).__name__}"
        )
    specialized, cert = _apply_specialized_transform(schedule, guard, transform)
    fallback = (
        fallback_transform(schedule) if fallback_transform is not None else schedule
    )
    branch = DispatchBranch(
        guard=guard,
        schedule=specialized,
        label=label or str(guard),
        certificate=cert,
    )
    return DispatchSchedule(
        branches=(branch,),
        fallback=fallback,
        name=name,
        base_schedule=schedule,
        verify_equivalence=verify_equivalence,
        require_disjoint=require_disjoint,
    )


def fast_path(
    schedule: TypingAny,
    guard: Guard,
    transform: Callable[[TypingAny], TypingAny],
    fallback_transform: Callable[[TypingAny], TypingAny] | None = None,
    *,
    label: str | None = None,
    name: str | None = None,
    verify_equivalence: bool = True,
    require_disjoint: bool = False,
) -> DispatchSchedule:
    """Ergonomic first-class alias for :func:`specialize_when`."""
    return specialize_when(
        schedule,
        guard,
        transform,
        fallback_transform=fallback_transform,
        label=label,
        name=name,
        verify_equivalence=verify_equivalence,
        require_disjoint=require_disjoint,
    )
