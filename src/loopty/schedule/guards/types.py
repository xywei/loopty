"""Guard predicates, runtime evaluation, and branch records for specialization."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any as TypingAny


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

