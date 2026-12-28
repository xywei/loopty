"""Value-based batch splitting with checked exact-once coverage (#714).

Partitions a batch of ``N`` points across multiple kernels according to values
computed per point, verifies that every point is handled **exactly once**
(disjoint and exhaustive coverage, with static ISL verification for Presburger
predicates), optionally groups equal ``group_by`` values into a single call,
and scatters results back in place.

Example
-------
::

    from loopty.schedule.regimes import Field, regimes, when, refuse

    growth, nodes, axis = Field("growth"), Field("nodes"), Field("axis")
    faces = regimes(
        when(growth <= limit, recurrence_faces),
        when(nodes <= cap, gauss_faces, group_by=(axis, nodes)),
        otherwise=refuse("a face needs more than {cap} nodes", cap=cap),
    )
    plan = faces.plan(growth=g, nodes=n, axis=ax, height=h, eta0=e0, eta1=e1)
    out = faces(growth=g, nodes=n, axis=ax, height=h, eta0=e0, eta1=e1)

Zero top-level imports of ``loopy``, ``islpy``, or ``pyopencl``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "Field",
    "RegimeBucket",
    "RegimeClause",
    "RegimeCondition",
    "RegimeCoverageError",
    "RegimeDispatcher",
    "RegimeOverlapError",
    "RegimePlan",
    "RegimeRefusal",
    "RegimeRefusalSpec",
    "refuse",
    "regimes",
    "when",
]


class RegimeCoverageError(ValueError):
    """Raised when a regime partition leaves points uncovered."""

    def __init__(
        self,
        message: str,
        *,
        counterexample: Mapping[str, int] | None = None,
        uncovered_indices: np.ndarray | None = None,
    ) -> None:
        super().__init__(message)
        self.counterexample = (
            dict(counterexample) if counterexample is not None else None
        )
        self.uncovered_indices = uncovered_indices


class RegimeOverlapError(ValueError):
    """Raised when ``strict_disjoint=True`` detects overlapping regime clauses."""

    def __init__(
        self,
        message: str,
        *,
        counterexample: Mapping[str, int] | None = None,
        overlap_indices: np.ndarray | None = None,
    ) -> None:
        super().__init__(message)
        self.counterexample = (
            dict(counterexample) if counterexample is not None else None
        )
        self.overlap_indices = overlap_indices


class RegimeRefusal(ValueError):
    """Raised when batch points fall into an explicit ``refuse(...)`` branch."""

    def __init__(
        self,
        message: str,
        *,
        indices: np.ndarray,
    ) -> None:
        super().__init__(message)
        self.indices = indices


def _is_int_bound(value: Any) -> bool:
    return isinstance(value, int | np.integer) and not isinstance(value, bool)


class RegimeCondition:
    """Composable per-point predicate with optional Presburger/ISL lowering."""

    def eval_mask(self, env: Mapping[str, Any], n: int) -> np.ndarray:
        """Evaluate this predicate over ``n`` points, returning a bool mask."""
        raise NotImplementedError

    def referenced_fields(self) -> frozenset[str]:
        """Field names referenced by this condition."""
        return frozenset()

    @property
    def is_presburger(self) -> bool:
        """Whether this condition is expressible as an exact ISL integer set."""
        return False

    def to_isl_set(self, dims: Sequence[str]) -> Any:
        """Return an ``isl.Set`` over ``dims``, or ``None`` if non-Presburger."""
        return None

    def __and__(self, other: RegimeCondition) -> RegimeCondition:
        if not isinstance(other, RegimeCondition):
            return NotImplemented
        return _AndCondition(self, other)

    def __or__(self, other: RegimeCondition) -> RegimeCondition:
        if not isinstance(other, RegimeCondition):
            return NotImplemented
        return _OrCondition(self, other)

    def __invert__(self) -> RegimeCondition:
        return _NotCondition(self)


@dataclass(frozen=True)
class Field:
    """Symbolic handle for a per-point array or computed column in a batch."""

    name: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.isidentifier():
            raise ValueError(
                f"Field name must be a valid identifier, got {self.name!r}"
            )

    def _cmp(self, op: str, rhs: Any) -> RegimeCondition:
        return _CompareCondition(self.name, op, rhs)

    def __le__(self, other: Any) -> RegimeCondition:
        return self._cmp("<=", other)

    def __lt__(self, other: Any) -> RegimeCondition:
        return self._cmp("<", other)

    def __ge__(self, other: Any) -> RegimeCondition:
        return self._cmp(">=", other)

    def __gt__(self, other: Any) -> RegimeCondition:
        return self._cmp(">", other)

    def __eq__(self, other: Any) -> Any:
        if isinstance(other, Field):
            return self.name == other.name
        return self._cmp("==", other)

    def __ne__(self, other: Any) -> Any:
        if isinstance(other, Field):
            return self.name != other.name
        return self._cmp("!=", other)

    def __hash__(self) -> int:
        return hash(("Field", self.name))


class _CompareCondition(RegimeCondition):
    def __init__(self, field: str, op: str, rhs: Any) -> None:
        self.field = field
        self.op = op
        self.rhs = rhs

    def referenced_fields(self) -> frozenset[str]:
        if isinstance(self.rhs, Field):
            return frozenset({self.field, self.rhs.name})
        return frozenset({self.field})

    @property
    def is_presburger(self) -> bool:
        return _is_int_bound(self.rhs) or isinstance(self.rhs, Field)

    def to_isl_set(self, dims: Sequence[str]) -> Any:
        if not self.is_presburger:
            return None
        import islpy as isl

        dim_s = ", ".join(dims)
        rhs_s = self.rhs.name if isinstance(self.rhs, Field) else str(int(self.rhs))
        if self.op == "!=":
            s_lt = isl.Set(f"{{ [{dim_s}] : {self.field} < {rhs_s} }}")
            s_gt = isl.Set(f"{{ [{dim_s}] : {self.field} > {rhs_s} }}")
            return s_lt.union(s_gt)
        op_isl = "=" if self.op == "==" else self.op
        return isl.Set(f"{{ [{dim_s}] : {self.field} {op_isl} {rhs_s} }}")

    def eval_mask(self, env: Mapping[str, Any], n: int) -> np.ndarray:
        if self.field not in env:
            raise KeyError(
                f"regime predicate references field {self.field!r}, which was not "
                f"supplied (got {sorted(env)})"
            )
        lhs = np.asarray(env[self.field])
        rhs = (
            np.asarray(env[self.rhs.name])
            if isinstance(self.rhs, Field)
            else self.rhs
        )
        if self.op == "<=":
            mask = lhs <= rhs
        elif self.op == "<":
            mask = lhs < rhs
        elif self.op == ">=":
            mask = lhs >= rhs
        elif self.op == ">":
            mask = lhs > rhs
        elif self.op == "==":
            mask = lhs == rhs
        elif self.op == "!=":
            mask = lhs != rhs
        else:  # pragma: no cover
            raise ValueError(f"unknown operator {self.op!r}")
        arr = np.broadcast_to(np.asarray(mask, dtype=bool), (n,))
        return np.array(arr, dtype=bool, copy=True)

    def __repr__(self) -> str:
        rhs_s = self.rhs.name if isinstance(self.rhs, Field) else repr(self.rhs)
        return f"({self.field} {self.op} {rhs_s})"


class _AndCondition(RegimeCondition):
    def __init__(self, left: RegimeCondition, right: RegimeCondition) -> None:
        self.left = left
        self.right = right

    def referenced_fields(self) -> frozenset[str]:
        return self.left.referenced_fields() | self.right.referenced_fields()

    @property
    def is_presburger(self) -> bool:
        return self.left.is_presburger and self.right.is_presburger

    def to_isl_set(self, dims: Sequence[str]) -> Any:
        if not self.is_presburger:
            return None
        return self.left.to_isl_set(dims).intersect(self.right.to_isl_set(dims))

    def eval_mask(self, env: Mapping[str, Any], n: int) -> np.ndarray:
        return self.left.eval_mask(env, n) & self.right.eval_mask(env, n)

    def __repr__(self) -> str:
        return f"({self.left!r} & {self.right!r})"


class _OrCondition(RegimeCondition):
    def __init__(self, left: RegimeCondition, right: RegimeCondition) -> None:
        self.left = left
        self.right = right

    def referenced_fields(self) -> frozenset[str]:
        return self.left.referenced_fields() | self.right.referenced_fields()

    @property
    def is_presburger(self) -> bool:
        return self.left.is_presburger and self.right.is_presburger

    def to_isl_set(self, dims: Sequence[str]) -> Any:
        if not self.is_presburger:
            return None
        return self.left.to_isl_set(dims).union(self.right.to_isl_set(dims))

    def eval_mask(self, env: Mapping[str, Any], n: int) -> np.ndarray:
        return self.left.eval_mask(env, n) | self.right.eval_mask(env, n)

    def __repr__(self) -> str:
        return f"({self.left!r} | {self.right!r})"


class _NotCondition(RegimeCondition):
    def __init__(self, inner: RegimeCondition) -> None:
        self.inner = inner

    def referenced_fields(self) -> frozenset[str]:
        return self.inner.referenced_fields()

    @property
    def is_presburger(self) -> bool:
        return self.inner.is_presburger

    def to_isl_set(self, dims: Sequence[str]) -> Any:
        if not self.is_presburger:
            return None
        import islpy as isl

        univ = isl.Set.universe(isl.Space.set_alloc(isl.DEFAULT_CONTEXT, 0, len(dims)))
        for idx, d in enumerate(dims):
            univ = univ.set_dim_name(isl.dim_type.set, idx, d)
        return univ.subtract(self.inner.to_isl_set(dims))

    def eval_mask(self, env: Mapping[str, Any], n: int) -> np.ndarray:
        return ~self.inner.eval_mask(env, n)

    def __repr__(self) -> str:
        return f"(~{self.inner!r})"


class _CallableCondition(RegimeCondition):
    def __init__(self, fn: Callable[..., Any]) -> None:
        self.fn = fn

    def eval_mask(self, env: Mapping[str, Any], n: int) -> np.ndarray:
        raw = self.fn(env)
        mask = np.asarray(raw, dtype=bool)
        if mask.ndim == 0:
            return np.full(n, bool(mask), dtype=bool)
        if mask.shape != (n,):
            raise ValueError(
                f"regime predicate returned mask of shape {mask.shape}, expected ({n},)"
            )
        return mask

    def __repr__(self) -> str:
        return getattr(self.fn, "__name__", repr(self.fn))


class _ArrayMaskCondition(RegimeCondition):
    """Wraps a precomputed boolean NumPy array passed directly to ``when(...)``."""

    def __init__(self, mask: np.ndarray) -> None:
        self.mask = np.asarray(mask, dtype=bool)

    def eval_mask(self, env: Mapping[str, Any], n: int) -> np.ndarray:
        if self.mask.shape != (n,):
            raise ValueError(
                f"regime boolean mask has shape {self.mask.shape}, expected ({n},)"
            )
        return self.mask.copy()

    def __repr__(self) -> str:
        return f"mask(len={self.mask.size})"


@dataclass(frozen=True)
class RegimeRefusalSpec:
    """Declarative refusal action for ``otherwise=refuse(...)``."""

    message: str
    context: tuple[tuple[str, Any], ...] = ()

    def format_message(
        self,
        indices: np.ndarray,
        env: Mapping[str, Any],
    ) -> str:
        ctx = dict(self.context)
        for k, v in env.items():
            if not isinstance(v, np.ndarray):
                ctx.setdefault(k, v)
        ctx.setdefault("count", int(indices.size))
        ctx.setdefault("first_index", int(indices[0]) if indices.size else -1)
        try:
            rendered = self.message.format(**ctx)
        except Exception:  # noqa: BLE001
            rendered = self.message
        return (
            f"{rendered} ({int(indices.size)} point(s), "
            f"first at index {int(indices[0])})"
        )


def refuse(message: str, **context: Any) -> RegimeRefusalSpec:
    """Create a refusal action for uncovered points in :func:`regimes`."""
    return RegimeRefusalSpec(message=message, context=tuple(sorted(context.items())))


@dataclass(frozen=True)
class RegimeClause:
    """One guarded kernel dispatch clause created by :func:`when`."""

    condition: RegimeCondition
    kernel: Any
    group_by: tuple[str, ...] = ()
    label: str = ""
    output_arg: str | None = None


def _normalize_condition(cond: Any) -> RegimeCondition:
    if isinstance(cond, RegimeCondition):
        return cond
    if callable(cond):
        return _CallableCondition(cond)
    if isinstance(cond, np.ndarray) and cond.dtype == np.bool_:
        return _ArrayMaskCondition(cond)
    raise TypeError(
        "when() condition must be a RegimeCondition (e.g. Field('x') <= 8), "
        f"a callable(env) -> bool mask, or a bool ndarray; got {type(cond).__name__}"
    )


def _normalize_group_by(group_by: Any) -> tuple[str, ...]:
    if group_by is None:
        return ()
    if isinstance(group_by, Field):
        return (group_by.name,)
    if isinstance(group_by, str):
        return (group_by,)
    if isinstance(group_by, Sequence):
        names: list[str] = []
        for item in group_by:
            if isinstance(item, Field):
                names.append(item.name)
            elif isinstance(item, str):
                names.append(item)
            else:
                raise TypeError(
                    f"group_by entries must be Field or str, got {type(item).__name__}"
                )
        return tuple(names)
    raise TypeError(
        "group_by must be None, Field, str, or sequence thereof; "
        f"got {type(group_by).__name__}"
    )


def when(
    condition: Any,
    kernel: Any,
    *,
    group_by: Any = None,
    label: str | None = None,
    output_arg: str | None = None,
) -> RegimeClause:
    """Bind a per-point ``condition`` to a ``kernel`` for :func:`regimes`."""
    norm_cond = _normalize_condition(condition)
    groups = _normalize_group_by(group_by)
    lbl = (
        label
        or getattr(kernel, "name", None)
        or getattr(kernel, "__name__", repr(norm_cond))
    )
    return RegimeClause(
        condition=norm_cond,
        kernel=kernel,
        group_by=groups,
        label=str(lbl),
        output_arg=output_arg,
    )


@dataclass(frozen=True)
class RegimeBucket:
    """One concrete execution bucket inside a :class:`RegimePlan`."""

    clause_index: int
    label: str
    indices: np.ndarray
    group_key: tuple[tuple[str, Any], ...] = ()

    @property
    def count(self) -> int:
        return int(self.indices.size)


@dataclass(frozen=True)
class RegimePlan:
    """Checked exact-once partition plan for a concrete batch of points."""

    total_points: int
    buckets: tuple[RegimeBucket, ...]
    clause_counts: dict[str, int]
    refused_indices: np.ndarray
    isl_verified: bool

    @property
    def covered_points(self) -> int:
        return sum(b.count for b in self.buckets) + int(self.refused_indices.size)

    @property
    def num_calls(self) -> int:
        return len(self.buckets)

    def summary(self) -> str:
        """Human-readable summary of how many points each regime/bucket gets."""
        ver = "ISL-verified" if self.isl_verified else "runtime-verified"
        lines = [
            f"RegimePlan ({self.total_points} points, "
            f"{self.num_calls} call(s), {ver}):",
        ]
        for label, cnt in self.clause_counts.items():
            pct = (100.0 * cnt / self.total_points) if self.total_points else 0.0
            lines.append(f"  - {label}: {cnt} point(s) ({pct:.1f}%)")
        if self.refused_indices.size:
            lines.append(f"  - refused: {int(self.refused_indices.size)} point(s)")
        return "\n".join(lines)


def _sample_isl_point(isl_set: Any, dims: Sequence[str]) -> dict[str, int]:
    pt = isl_set.sample_point()
    import islpy as isl

    return {
        name: int(pt.get_coordinate_val(isl.dim_type.set, i).to_python())
        for i, name in enumerate(dims)
    }


def _check_static_isl(
    clauses: Sequence[RegimeClause],
    *,
    has_otherwise: bool,
    strict_disjoint: bool,
) -> bool:
    """Run static ISL coverage and disjointness checks for Presburger clauses."""
    if not clauses or not all(c.condition.is_presburger for c in clauses):
        return False
    dims = sorted({f for c in clauses for f in c.condition.referenced_fields()})
    if not dims:
        return False
    import islpy as isl

    sets = [c.condition.to_isl_set(dims) for c in clauses]
    if strict_disjoint:
        for i in range(len(sets)):
            for j in range(i + 1, len(sets)):
                overlap = sets[i].intersect(sets[j])
                if not overlap.is_empty():
                    witness = _sample_isl_point(overlap, dims)
                    raise RegimeOverlapError(
                        f"regime clauses {i} ({clauses[i].label!r}) and {j} "
                        f"({clauses[j].label!r}) overlap at {witness}",
                        counterexample=witness,
                    )

    if not has_otherwise:
        univ = isl.Set.universe(
            isl.Space.set_alloc(isl.DEFAULT_CONTEXT, 0, len(dims))
        )
        for idx, d in enumerate(dims):
            univ = univ.set_dim_name(isl.dim_type.set, idx, d)
        union = sets[0]
        for s in sets[1:]:
            union = union.union(s)
        uncovered = univ.subtract(union)
        if not uncovered.is_empty():
            witness = _sample_isl_point(uncovered, dims)
            raise RegimeCoverageError(
                f"regime clauses do not cover all points (witness: {witness}); "
                "add an `otherwise=` kernel or `otherwise=refuse(...)`",
                counterexample=witness,
            )
    return True


def _infer_batch_size(
    env: Mapping[str, Any], batch_fields: Sequence[str] | None
) -> int:
    candidates = batch_fields if batch_fields is not None else tuple(env.keys())
    lengths: list[tuple[str, int]] = []
    for k in candidates:
        if k not in env:
            continue
        v = env[k]
        if isinstance(v, np.ndarray) and v.ndim >= 1:
            lengths.append((k, int(v.shape[0])))
        elif hasattr(v, "numpy") and callable(v.numpy):
            arr = v.numpy()
            if arr.ndim >= 1:
                lengths.append((k, int(arr.shape[0])))
    if not lengths:
        raise ValueError(
            "cannot infer batch size: pass at least one 1D+ array argument"
        )
    first_k, first_n = lengths[0]
    for k, n in lengths[1:]:
        if n != first_n:
            raise ValueError(
                f"batch length mismatch: {first_k!r} has length {first_n}, "
                f"but {k!r} has length {n}"
            )
    return first_n


def _slice_arg(val: Any, idx: np.ndarray, n: int) -> Any:
    if isinstance(val, np.ndarray) and val.ndim >= 1 and val.shape[0] == n:
        return np.ascontiguousarray(val[idx])
    if hasattr(val, "numpy") and callable(val.numpy):
        arr = val.numpy()
        if arr.ndim >= 1 and arr.shape[0] == n:
            return np.ascontiguousarray(arr[idx])
    return val


def _invoke_bucket_kernel(
    kernel: Any,
    sub_kwargs: dict[str, Any],
    *,
    output_arg: str | None,
    group_key: tuple[tuple[str, Any], ...],
    n_sub: int,
    out_template: np.ndarray | None,
) -> np.ndarray:
    """Invoke a Loopty kernel/compiled/callable on one gathered bucket."""
    import inspect

    # Filter kwargs to accepted parameters when callable has explicit signature
    call_kwargs = dict(sub_kwargs)
    for gk, gv in group_key:
        call_kwargs[gk] = gv

    # Handle in-place Loopty compiled/kernel callables vs return-value Python callables
    if output_arg is not None:
        if out_template is not None:
            sub_out = np.zeros(
                (n_sub, *out_template.shape[1:]), dtype=out_template.dtype
            )
        else:
            sub_out = np.zeros(n_sub, dtype=np.float64)
        call_kwargs[output_arg] = sub_out
        accepted = _accepted_param_names(kernel)
        filtered = (
            {k: v for k, v in call_kwargs.items() if k in accepted}
            if accepted is not None
            else call_kwargs
        )
        res = kernel(**filtered)
        return np.asarray(sub_out if res is None else res)

    accepted = _accepted_param_names(kernel)
    if accepted is not None:
        filtered = {k: v for k, v in call_kwargs.items() if k in accepted}
    else:
        filtered = call_kwargs

    # Check if kernel accepts keyword arguments cleanly
    try:
        inspect.signature(kernel)
    except (TypeError, ValueError):
        pass
    res = kernel(**filtered)
    if res is None:
        raise TypeError(
            f"regime kernel {kernel!r} returned None; specify output_arg=... for "
            "in-place kernels"
        )
    return np.asarray(res)


def _accepted_param_names(kernel: Any) -> set[str] | None:
    import inspect

    term = getattr(kernel, "term", None) or getattr(kernel, "_term", None)
    if term is not None and hasattr(term, "param_names"):
        return set(term.param_names)
    tp = getattr(kernel, "_term_param_names", None)
    if tp is not None:
        return set(tp)
    try:
        sig = inspect.signature(kernel)
    except (TypeError, ValueError):
        return None
    for p in sig.parameters.values():
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            return None
    return set(sig.parameters.keys())


class RegimeDispatcher:
    """Checked value-based batch splitter returned by :func:`regimes`."""

    def __init__(
        self,
        clauses: Sequence[RegimeClause],
        *,
        otherwise: Any = None,
        strict_disjoint: bool = False,
        output_arg: str | None = None,
        batch_fields: Sequence[str] | None = None,
    ) -> None:
        if not clauses:
            raise ValueError("regimes() requires at least one when(...) clause")
        self.clauses = tuple(clauses)
        self.otherwise = otherwise
        self.strict_disjoint = bool(strict_disjoint)
        self.output_arg = output_arg
        self.batch_fields = tuple(batch_fields) if batch_fields is not None else None
        self.isl_verified = _check_static_isl(
            self.clauses,
            has_otherwise=otherwise is not None,
            strict_disjoint=self.strict_disjoint,
        )

    def plan(self, **kwargs: Any) -> RegimePlan:
        """Compute and verify the exact-once partition without executing kernels."""
        n = _infer_batch_size(kwargs, self.batch_fields)
        assigned = np.zeros(n, dtype=bool)
        buckets: list[RegimeBucket] = []
        clause_counts: dict[str, int] = {}

        for idx, clause in enumerate(self.clauses):
            raw_mask = clause.condition.eval_mask(kwargs, n)
            if self.strict_disjoint:
                overlap = raw_mask & assigned
                if np.any(overlap):
                    bad = np.flatnonzero(overlap)
                    raise RegimeOverlapError(
                        f"regime clause {idx} ({clause.label!r}) overlaps an earlier "
                        f"clause at {int(bad.size)} point(s), "
                        f"first at index {int(bad[0])}",
                        overlap_indices=bad,
                    )
            active = raw_mask & ~assigned
            assigned |= active
            pts = np.flatnonzero(active)
            clause_counts[clause.label] = int(pts.size)
            if pts.size == 0:
                continue
            if not clause.group_by:
                buckets.append(
                    RegimeBucket(
                        clause_index=idx,
                        label=clause.label,
                        indices=pts,
                    )
                )
            else:
                # Partition matching points so equal group_by values share a call
                cols = [np.asarray(kwargs[g])[pts] for g in clause.group_by]
                groups: dict[tuple[Any, ...], list[int]] = {}
                for pos, pt_idx in enumerate(pts):
                    key_vals = tuple(
                        c[pos].item() if hasattr(c[pos], "item") else c[pos]
                        for c in cols
                    )
                    groups.setdefault(key_vals, []).append(int(pt_idx))
                for key_vals, member_list in groups.items():
                    gkey = tuple(zip(clause.group_by, key_vals, strict=True))
                    gdesc = ", ".join(f"{k}={v}" for k, v in gkey)
                    buckets.append(
                        RegimeBucket(
                            clause_index=idx,
                            label=f"{clause.label}[{gdesc}]",
                            indices=np.asarray(member_list, dtype=np.int64),
                            group_key=gkey,
                        )
                    )

        remaining = np.flatnonzero(~assigned)
        refused_indices = np.empty(0, dtype=np.int64)
        if remaining.size > 0:
            if isinstance(self.otherwise, RegimeRefusalSpec):
                refused_indices = remaining
            elif self.otherwise is not None:
                other_lbl = (
                    getattr(self.otherwise, "name", None)
                    or getattr(self.otherwise, "__name__", None)
                    or "otherwise"
                )
                clause_counts[str(other_lbl)] = int(remaining.size)
                buckets.append(
                    RegimeBucket(
                        clause_index=len(self.clauses),
                        label=str(other_lbl),
                        indices=remaining,
                    )
                )
            else:
                raise RegimeCoverageError(
                    f"regime clauses left {int(remaining.size)} point(s) uncovered "
                    f"(first at index {int(remaining[0])}); add an `otherwise=` clause",
                    uncovered_indices=remaining,
                )

        # Runtime exact-once coverage invariant check across all buckets + refused
        seen = np.zeros(n, dtype=np.int64)
        for b in buckets:
            seen[b.indices] += 1
        if refused_indices.size:
            seen[refused_indices] += 1
        assert bool(np.all(seen == 1)), (
            "internal error: regime partition is not exact-once"
        )

        return RegimePlan(
            total_points=n,
            buckets=tuple(buckets),
            clause_counts=clause_counts,
            refused_indices=refused_indices,
            isl_verified=self.isl_verified,
        )

    def __call__(self, *, out: np.ndarray | None = None, **kwargs: Any) -> np.ndarray:
        """Partition, dispatch each bucket, and scatter outputs back in place."""
        plan = self.plan(**kwargs)
        if plan.refused_indices.size > 0:
            assert isinstance(self.otherwise, RegimeRefusalSpec)
            raise RegimeRefusal(
                self.otherwise.format_message(plan.refused_indices, kwargs),
                indices=plan.refused_indices,
            )

        n = plan.total_points
        result: np.ndarray | None = out
        if n == 0:
            return (
                result
                if result is not None
                else np.empty(0, dtype=np.float64)
            )

        for bucket in plan.buckets:
            if bucket.clause_index < len(self.clauses):
                clause = self.clauses[bucket.clause_index]
                kern = clause.kernel
                out_arg = clause.output_arg or self.output_arg
            else:
                kern = self.otherwise
                out_arg = self.output_arg

            sub_kwargs = {
                k: _slice_arg(v, bucket.indices, n) for k, v in kwargs.items()
            }
            sub_res = _invoke_bucket_kernel(
                kern,
                sub_kwargs,
                output_arg=out_arg,
                group_key=bucket.group_key,
                n_sub=bucket.count,
                out_template=result,
            )
            if result is None:
                result = np.empty((n, *sub_res.shape[1:]), dtype=sub_res.dtype)
            result[bucket.indices] = sub_res

        assert result is not None
        return result


def regimes(
    *clauses: RegimeClause,
    otherwise: Any = None,
    strict_disjoint: bool = False,
    output_arg: str | None = None,
    batch_fields: Sequence[str] | None = None,
) -> RegimeDispatcher:
    """Build a checked value-based batch dispatcher from :func:`when` clauses."""
    return RegimeDispatcher(
        clauses,
        otherwise=otherwise,
        strict_disjoint=strict_disjoint,
        output_arg=output_arg,
        batch_fields=batch_fields,
    )
