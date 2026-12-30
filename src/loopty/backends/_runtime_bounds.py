# SPDX-License-Identifier: MIT
"""Call-time bounds checking for compiled kernels with undecided ``in-bounds`` facts.

When ISL proves every array access in bounds (or the caller explicitly waived an
undecided fact), :func:`build_runtime_bounds_checker` returns ``None`` so the
compiled fast path incurs zero overhead.

When a compiled schedule rests on one or more unwaived undecided ``in-bounds``
facts (for example indirect array indexing ``y[idx[i]] += x[i]`` with
``idx: Arr[Fin[n], Int]``), the returned :class:`RuntimeBoundsChecker` validates
the actual index values before invoking the native C entry point, raising
``IndexError`` without writing out of bounds.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

__all__ = [
    "CheckedBoundCallPlan",
    "FastIndirectCheck",
    "RuntimeBoundsChecker",
    "build_runtime_bounds_checker",
    "has_unproved_in_bounds",
]


@dataclass(frozen=True)
class FastIndirectCheck:
    """Compiled-once descriptor for an unguarded 1D indirect array access."""

    stmt_id: str
    target_array: str
    axis: int
    index_array: str
    offset: int = 0


def has_unproved_in_bounds(basis: Any) -> bool:
    """Return ``True`` if ``basis`` has any unwaived open ``in-bounds`` fact."""
    if basis is None:
        return False
    return any(getattr(f, "kind", None) == "in-bounds" for f in basis.open)


def _unwrap_array(value: Any) -> np.ndarray | None:
    if isinstance(value, np.ndarray):
        return value
    numpy_fn = getattr(value, "numpy", None)
    if callable(numpy_fn):
        arr = numpy_fn()
        if isinstance(arr, np.ndarray):
            return arr
    return None


def _match_indirect_index(
    expr: Any,
    loop_var: str,
    ro_1d_arrays: Mapping[str, Any],
) -> tuple[str, int] | None:
    """Match ``idx[i]`` or ``idx[i] + c`` for a read-only 1D array ``idx``."""
    from loopty.ir.expr import ADD_TYPES, SUBSCRIPT_TYPES, VAR_TYPES

    def _is_sub(node: Any) -> str | None:
        if not isinstance(node, SUBSCRIPT_TYPES):
            return None
        agg = node.aggregate
        idx = node.index
        if not isinstance(agg, VAR_TYPES) or agg.name not in ro_1d_arrays:
            return None
        if isinstance(idx, tuple):
            if len(idx) != 1:
                return None
            idx = idx[0]
        if isinstance(idx, VAR_TYPES) and idx.name == loop_var:
            return agg.name
        return None

    direct = _is_sub(expr)
    if direct is not None:
        return direct, 0

    if isinstance(expr, ADD_TYPES):
        found_arr: str | None = None
        offset = 0
        for ch in expr.children:
            if isinstance(ch, int) and not isinstance(ch, bool):
                offset += int(ch)
                continue
            sub = _is_sub(ch)
            if sub is not None and found_arr is None:
                found_arr = sub
                continue
            return None
        if found_arr is not None:
            return found_arr, offset
    return None


def _domain_matches_1d_extent(stmt_domain: Any, iname: str, extent: Any) -> bool:
    """Return ``True`` iff ``stmt_domain`` is ``{ [iname] : 0 <= iname < extent }``."""
    import islpy as isl

    if isinstance(extent, int) and not isinstance(extent, bool):
        expected = isl.Set(f"{{ [{iname}] : 0 <= {iname} < {int(extent)} }}")
    else:
        ext_name = getattr(extent, "name", None)
        if not isinstance(ext_name, str) or not ext_name.isidentifier():
            return False
        expected = isl.Set(
            f"[{ext_name}] -> {{ [{iname}] : 0 <= {iname} < {ext_name} }}"
        )
    try:
        aligned_stmt = stmt_domain.align_params(expected.get_space())
        aligned_exp = expected.align_params(aligned_stmt.get_space())
        return bool(aligned_stmt.is_equal(aligned_exp))
    except Exception:  # noqa: BLE001
        return False


def _extract_fast_checks(
    term: Any,
    open_in_bounds: tuple[Any, ...],
) -> tuple[FastIndirectCheck, ...] | None:
    """Try to compile every open ``in-bounds`` fact into fast vectorized checks.

    Returns ``None`` if any open fact requires the full concrete-value checker.
    """
    from loopty.ir.expr import SUBSCRIPT_TYPES, VAR_TYPES
    from loopty.ir.term import Access, ArrType
    from loopty.verify.refusal.core import walk

    if (
        getattr(term, "evaluations", ())
        or getattr(term, "calls", ())
        or getattr(term, "checks", ())
    ):
        return None

    written = {stmt.assignee.array for stmt in term.stmts}
    dense_params: dict[str, Any] = {}
    ro_1d_arrays: dict[str, Any] = {}
    for pname, ptyp in term.params:
        if (
            isinstance(ptyp, ArrType)
            and not any(ptyp.ragged)
            and ptyp.domain is None
        ):
            dense_params[pname] = ptyp
            if len(ptyp.axes) == 1 and pname not in written:
                ro_1d_arrays[pname] = ptyp

    stmts_by_id = {stmt.id: stmt for stmt in term.stmts}
    checks: list[FastIndirectCheck] = []
    seen: set[FastIndirectCheck] = set()

    for fact in open_in_bounds:
        # Fact IDs have the canonical form:
        # ``in-bounds:<owner>:<stmt_id>:<role>:<access>``.
        parts = fact.id.split(":", 4)
        if len(parts) < 5:
            return None
        stmt_id = parts[2]
        stmt = stmts_by_id.get(stmt_id)
        if stmt is None or stmt.guard is not None or stmt.path:
            return None
        if len(stmt.inames) != 1:
            return None
        iname = stmt.inames[0]
        target_subject = fact.statement.partition(" is in bounds")[0].strip()

        # Collect candidate accesses in this statement (assignee + RHS).
        matched_this_fact = False
        accesses: list[tuple[str, tuple[Any, ...], str]] = [
            (stmt.assignee.array, tuple(stmt.assignee.indices), str(stmt.assignee))
        ]
        for node in walk(stmt.expr):
            if isinstance(node, Access):
                accesses.append((node.array, tuple(node.indices), str(node)))
            elif isinstance(node, SUBSCRIPT_TYPES) and isinstance(
                node.aggregate, VAR_TYPES
            ):
                idxs = node.index if isinstance(node.index, tuple) else (node.index,)
                accesses.append((node.aggregate.name, tuple(idxs), str(node)))

        for arr_name, idxs, rendered in accesses:
            if arr_name not in dense_params:
                continue
            if rendered != target_subject and not target_subject.startswith(
                f"{arr_name}["
            ):
                continue
            if len(idxs) != 1:
                continue
            matched = _match_indirect_index(idxs[0], iname, ro_1d_arrays)
            if matched is None:
                continue
            idx_name, offset = matched
            idx_extent = ro_1d_arrays[idx_name].axes[0]
            if not _domain_matches_1d_extent(stmt.domain, iname, idx_extent):
                continue
            chk = FastIndirectCheck(
                stmt_id=stmt_id,
                target_array=arr_name,
                axis=0,
                index_array=idx_name,
                offset=offset,
            )
            if chk not in seen:
                seen.add(chk)
                checks.append(chk)
            matched_this_fact = True
            break

        if not matched_this_fact:
            return None

    return tuple(checks) if checks else None


class RuntimeBoundsChecker:
    """Validates undecided array subscript bounds at call time before C execution."""

    __slots__ = ("_fast_checks", "_term", "_term_name", "_written")

    def __init__(
        self,
        term: Any | None,
        fast_checks: tuple[FastIndirectCheck, ...] | None,
        *,
        term_name: str | None = None,
    ) -> None:
        self._term = term
        self._term_name = (
            term_name if term_name is not None else getattr(term, "name", "kernel")
        )
        self._fast_checks = fast_checks
        self._written = (
            frozenset(stmt.assignee.array for stmt in term.stmts)
            if term is not None
            else frozenset()
        )

    def serialize_fast(
        self,
    ) -> tuple[str, tuple[tuple[str, str, int, str, int], ...]] | None:
        """Return a pickle/digest-safe descriptor when fast checks cover all facts."""
        if self._fast_checks is None:
            return None
        return (
            self._term_name,
            tuple(
                (c.stmt_id, c.target_array, c.axis, c.index_array, c.offset)
                for c in self._fast_checks
            ),
        )

    @classmethod
    def from_serialized_fast(
        cls,
        data: tuple[str, tuple[tuple[str, str, int, str, int], ...]],
    ) -> RuntimeBoundsChecker:
        """Reconstruct a fast-only checker from :meth:`serialize_fast`."""
        term_name, rows = data
        return cls(
            None,
            tuple(FastIndirectCheck(*row) for row in rows),
            term_name=term_name,
        )

    def check(
        self,
        supplied: Mapping[str, Any],
        sizes: Mapping[str, int],
    ) -> None:
        """Raise ``IndexError`` if any undecided access would index out of bounds."""
        if self._fast_checks is not None:
            for chk in self._fast_checks:
                idx_raw = supplied.get(chk.index_array)
                tgt_raw = supplied.get(chk.target_array)
                idx_arr = _unwrap_array(idx_raw)
                tgt_arr = _unwrap_array(tgt_raw)
                if idx_arr is None or tgt_arr is None:
                    self._check_concrete(supplied, sizes)
                    return
                if idx_arr.size == 0:
                    continue
                bound = int(tgt_arr.shape[chk.axis])
                off = chk.offset
                mn = int(idx_arr.min()) + off
                mx = int(idx_arr.max()) + off
                if mn < 0 or mx >= bound:
                    flat = idx_arr.reshape(-1)
                    bad_positions = np.flatnonzero(
                        (flat + off < 0) | (flat + off >= bound)
                    )
                    bad_val = int(flat[int(bad_positions[0])]) + off
                    raise IndexError(
                        f"{self._term_name}, {chk.stmt_id}: index {bad_val} is out "
                        f"of bounds for axis {chk.axis} with size {bound}"
                    )
            return
        self._check_concrete(supplied, sizes)

    def _check_concrete(
        self,
        supplied: Mapping[str, Any],
        sizes: Mapping[str, int],
    ) -> None:
        from loopty.backends.compiled.types import Rows
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal.core import _executor_copy
        from loopty.verify.refusal.driver import _check_concrete_values
        from loopty.verify.refusal.spans import _wrapped_guards

        # Pass private copies for written arrays so an IndexError never mutates
        # caller buffers (neither inside nor past slice bounds).
        isolated: dict[str, Any] = {}
        for name, val in supplied.items():
            host_val = val.numpy() if isinstance(val, Rows) else val
            isolated[name] = (
                _executor_copy(host_val) if name in self._written else host_val
            )
        flags = {flag for flag, _msg in getattr(self._term, "checks", ())}
        with declining():
            wrapped = _wrapped_guards(self._term, sizes)
            refusal = _check_concrete_values(self._term, isolated, flags, wrapped)
        if refusal is not None:
            raise refusal


def build_runtime_bounds_checker(
    schedule: Any,
    basis: Any,
) -> RuntimeBoundsChecker | None:
    """Return a :class:`RuntimeBoundsChecker` iff ``basis`` has open in-bounds facts."""
    if not has_unproved_in_bounds(basis):
        return None
    term = getattr(schedule, "_term", None)
    if term is None:
        origin = getattr(schedule, "_origin_schedule", None)
        if origin is not None:
            term = getattr(origin, "_term", None)
    if term is None:
        return None
    open_in_bounds = tuple(
        f for f in basis.open if getattr(f, "kind", None) == "in-bounds"
    )
    fast_checks = _extract_fast_checks(term, open_in_bounds)
    return RuntimeBoundsChecker(term, fast_checks)


class CheckedBoundCallPlan:
    """Wrapper around :class:`BoundCallPlan` enforcing undecided subscript bounds."""

    def __init__(
        self,
        inner: Any,
        bounds_checker: RuntimeBoundsChecker,
        *,
        term_params: Mapping[str, Any],
        bound_supplied: Mapping[str, Any],
        sizes: Mapping[str, int],
    ) -> None:
        self._inner = inner
        self._bounds_checker = bounds_checker
        self._term_params = dict(term_params)
        self._bound_supplied = dict(bound_supplied)
        self._sizes = dict(sizes)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def replace(self, **updates: Any) -> CheckedBoundCallPlan:
        new_inner = self._inner.replace(**updates)
        new_supplied = {**self._bound_supplied, **updates}
        return CheckedBoundCallPlan(
            new_inner,
            self._bounds_checker,
            term_params=self._term_params,
            bound_supplied=new_supplied,
            sizes=self._sizes,
        )

    def __call__(self, **overrides: Any) -> Any:
        supplied = (
            {**self._bound_supplied, **overrides} if overrides else self._bound_supplied
        )
        self._bounds_checker.check(supplied, self._sizes)
        return self._inner(**overrides)
