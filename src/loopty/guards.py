"""Timsort-style checked runtime + ISL specialization guards and dispatchers.

This module sits in core :mod:`loopty` with **zero heavy top-level imports**
(no ``loopy``, ``islpy``, ``pyopencl``, ``lanky``, or ``numpy`` at import time),
preserving fast lazy ``import loopty``.

Provides:
- Composable typed guard predicates: :class:`Guard`, :class:`Divisible`,
  :class:`RangeBound`, :class:`Eq`, :class:`StrideOne`, :class:`All`,
  :class:`Any`, and :class:`Not`.
- Exact runtime evaluation (:meth:`Guard.eval_runtime`), C/OpenCL/CUDA boolean
  expression lowering (:meth:`Guard.to_c_expr`), and exact Presburger ISL
  constraint lowering (:meth:`Guard.to_isl_constraints`) with explicit
  :attr:`Guard.is_presburger` classification.
- ISL-verified partition checks (:func:`covers_all`, :func:`disjoint`) guarded
  by :func:`~loopty._isl_quota.isl_quota`.
- :class:`DispatchBranch`, :class:`DispatchSchedule`, and
  :class:`CompiledDispatch`: Timsort-style checked multi-branch specialization
  with ISL ``gist`` / parameter assumptions on fast paths, an ISL-verified
  100% total domain coverage certificate (``lanky.ledger.Fact``), guaranteed
  general fallback, and per-branch hit counters
  (:meth:`CompiledDispatch.dispatch_stats`).
"""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any as TypingAny

__all__ = [
    "All",
    "Any",
    "CompiledDispatch",
    "DispatchBranch",
    "DispatchSchedule",
    "Divisible",
    "Eq",
    "Guard",
    "Not",
    "RangeBound",
    "StrideOne",
    "covers_all",
    "disjoint",
    "specialize_when",
]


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
    """Runtime-only guard checking unit element stride along ``axis`` of ``array_name``.

    Non-Presburger (``is_presburger == False``): cannot be lowered to a pure
    parameter Presburger constraint, so :meth:`to_isl_constraints` returns
    ``None`` and :meth:`to_c_expr` returns ``None``.
    """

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


# {{{ ISL partition verification (with isl_quota)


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
    """Convert ``guard`` to an ISL parameter set inside ``universe``.

    Parameters
    ----------
    mode:
        - ``"exact"``: requires ``guard.is_presburger`` (raises ValueError otherwise).
        - ``"under"``: sound under-approximation (non-Presburger atoms map to empty
          set; safe for proving coverage).
        - ``"over"``: sound over-approximation (non-Presburger atoms map to
          ``universe``; safe for proving disjointness).
    """
    import islpy as isl

    hdr = f"[{', '.join(param_names)}] -> " if param_names else ""
    empty = isl.Set.empty(universe.get_space())

    if isinstance(guard, StrideOne):
        if mode == "under":
            return empty
        if mode == "over":
            return universe
        raise ValueError(
            f"guard {guard!r} is non-Presburger and has no exact ISL representation"
        )

    if isinstance(guard, Divisible | RangeBound | Eq):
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


def covers_all(
    guards: Sequence[Guard] | Iterable[Guard],
    params: Sequence[str] | Iterable[str],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
    max_ops: int | None = None,
) -> bool:
    """Return ``True`` iff ISL proves ``guards`` exhaustively cover ``params``.

    Uses a sound under-approximation for non-Presburger runtime predicates
    (such as :class:`StrideOne`) so ``True`` is always mathematically sound,
    and executes under :func:`~loopty._isl_quota.isl_quota`.
    """
    import islpy as isl

    from loopty._isl_quota import isl_quota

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
        return bool(uni.subtract(cov).is_empty())


def disjoint(
    g1: Guard,
    g2: Guard,
    params: Sequence[str] | Iterable[str],
    *,
    non_negative: bool = True,
    domain_constraints: str | None = None,
    max_ops: int | None = None,
) -> bool:
    """Return ``True`` iff ISL proves ``g1`` and ``g2`` never simultaneously hold.

    Uses a sound over-approximation for non-Presburger runtime predicates so
    ``True`` guarantees mutual exclusion across all parameter assignments, and
    executes under :func:`~loopty._isl_quota.isl_quota`.
    """
    import islpy as isl

    from loopty._isl_quota import isl_quota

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
        return bool(s1.intersect(s2).is_empty())


# }}}


# {{{ Narrowing specialized schedules with ISL gist + parameter assumptions


def _extract_conjunctive_presburger_atoms(guard: Guard) -> list[Guard]:
    """Return conjunctive atomic Presburger guards implied by ``guard``."""
    if isinstance(guard, Divisible | RangeBound | Eq):
        return [guard]
    if isinstance(guard, All):
        out: list[Guard] = []
        for sub in guard.guards:
            out.extend(_extract_conjunctive_presburger_atoms(sub))
        return out
    return []


def _apply_guard_assumptions_and_gist(
    base_schedule: TypingAny,
    guard: Guard,
) -> tuple[TypingAny, dict[str, TypingAny]]:
    """Narrow ``base_schedule`` using ``guard``'s Presburger constraints and ISL gist.

    Returns ``(narrowed_schedule, certificate_details)`` where
    ``certificate_details`` captures the applied parameter assumptions and
    ISL ``gist_params`` simplification summary.
    """
    from loopty._isl_quota import isl_quota

    sched = base_schedule
    term = sched.term
    known_sizes = set(getattr(term, "sizes", ())) | set(getattr(sched, "_params", ()))
    source_sizes = getattr(getattr(sched, "_source", None), "sizes", None)

    applied_conditions: list[str] = []
    atoms = _extract_conjunctive_presburger_atoms(guard)
    if source_sizes is not None:
        for atom in atoms:
            if isinstance(atom, Divisible) and atom.param in known_sizes:
                if atom.factor > 1 and hasattr(source_sizes, atom.param):
                    sh = getattr(source_sizes, atom.param)
                    sched = sched.assume((sh % atom.factor) == 0)
                    applied_conditions.append(str(atom))
            elif isinstance(atom, Eq) and atom.param in known_sizes:
                if hasattr(source_sizes, atom.param):
                    sh = getattr(source_sizes, atom.param)
                    sched = sched.assume(sh == atom.value)
                    applied_conditions.append(str(atom))
            elif isinstance(atom, RangeBound) and atom.param in known_sizes:
                if hasattr(source_sizes, atom.param):
                    sh = getattr(source_sizes, atom.param)
                    if atom.lo is not None:
                        sched = sched.assume(sh >= atom.lo)
                        applied_conditions.append(f"{atom.param} >= {atom.lo}")
                    if atom.hi is not None:
                        sched = sched.assume(sh <= atom.hi)
                        applied_conditions.append(f"{atom.param} <= {atom.hi}")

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


def _build_coverage_certificate(
    branches: tuple[DispatchBranch, ...],
    fallback: TypingAny,
    name: str,
) -> tuple[TypingAny, tuple[TypingAny, ...]]:
    """Build formal ISL coverage & branch ``lanky.ledger.Fact`` records."""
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
    # coverage of (g_1 | ... | g_k | ~(g_1 | ... | g_k)) == universe.
    # Even with non-Presburger runtime guards (e.g. StrideOne), the structural
    # catch-all fallback executes whenever every prior guard evaluates False,
    # guaranteeing 100% runtime totality.
    presburger_verified = all(g.is_presburger for g in branch_guards) and covers_all(
        all_guards, params, non_negative=True
    )
    if all(g.is_presburger for g in branch_guards) and not presburger_verified:
        raise RuntimeError(
            f"internal error: ISL failed to verify fallback totality for {name!r}"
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
    return coverage_fact, tuple(branch_facts)


# }}}


# {{{ DispatchBranch, DispatchSchedule, CompiledDispatch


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
    """Timsort-style checked multi-branch schedule with guaranteed general fallback.

    Evaluates branch guards in priority order at runtime, dispatching to the
    first matching specialized compiled kernel or falling back cleanly to the
    general :attr:`fallback` schedule. Carries an ISL-verified 100% total
    coverage certificate (:attr:`coverage_fact`).
    """

    def __init__(
        self,
        branches: Sequence[DispatchBranch],
        fallback: TypingAny,
        *,
        name: str | None = None,
        base_schedule: TypingAny = None,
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
        cov_fact, b_facts = _build_coverage_certificate(
            self._branches, self._fallback, self._name
        )
        self._coverage_fact = cov_fact
        self._branch_facts = b_facts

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
        """All formal facts: coverage proof, branch certificates, and schedule facts."""
        out: list[TypingAny] = [self._coverage_fact, *self._branch_facts]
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
    ) -> DispatchSchedule:
        """Chain another checked fast-path specialization branch (Timsort-style)."""
        narrowed, cert = _apply_guard_assumptions_and_gist(self._base_schedule, guard)
        specialized = transform(narrowed)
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
        )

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
    """Compiled runtime dispatcher for a :class:`DispatchSchedule`.

    Resolves symbolic size parameters from incoming arrays (via
    :func:`~loopty.contract.resolve_sizes`), evaluates guards in priority order,
    dispatches to the first matching specialized compiled kernel or the
    guaranteed general fallback, and tracks per-branch hit counters via
    :meth:`dispatch_stats`.
    """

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
        from loopty.contract import resolve_sizes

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
) -> DispatchSchedule:
    """Create a Timsort-style :class:`DispatchSchedule` from ``schedule``.

    Narrows a copy of ``schedule`` under ``guard`` (applying ISL parameter
    assumptions and ``gist_params`` simplification), applies ``transform`` to
    obtain the checked specialized branch, optionally applies
    ``fallback_transform`` to obtain the general fallback, and emits an
    ISL-verified 100% total domain coverage certificate.
    """
    if isinstance(schedule, DispatchSchedule):
        return schedule.specialize_when(
            guard,
            transform,
            fallback_transform=fallback_transform,
            label=label,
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
    narrowed, cert = _apply_guard_assumptions_and_gist(schedule, guard)
    specialized = transform(narrowed)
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
    )


# }}}
