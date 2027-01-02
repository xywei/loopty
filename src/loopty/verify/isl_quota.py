"""Deterministic C-level operation quota for ``islpy`` queries."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Any

try:
    from lanky import costs as _costs
except ImportError:  # a Lanky before its cost report
    _costs = None

__all__ = [
    "DEFAULT_ISL_MAX_OPS",
    "ENV_ISL_MAX_OPS",
    "QUOTA_FIX_HINT",
    "IslQuotaExceeded",
    "default_isl_max_ops",
    "limit_in_force",
    "isl_quota",
]

#: Environment variable controlling the default ISL operation quota.
#: Set to ``0`` to disable the quota.
ENV_ISL_MAX_OPS = "LOOPTY_ISL_MAX_OPS"

#: Default maximum ISL operations per guarded query.
#: Empirically calibrated so real Loopty schedules have large headroom while
#: doubly-exponential Presburger blowups abort deterministically in ~1–3 s.
DEFAULT_ISL_MAX_OPS = 1_500_000

#: Concrete remediation advice included in every quota-exceeded diagnostic.
QUOTA_FIX_HINT = (
    "flatten high-dimensional scratch arrays, decompose coupled statements, "
    "reduce branch disjuncts, or raise LOOPTY_ISL_MAX_OPS"
)


def _validate_max_ops(value: Any, *, source: str = "max_ops") -> int:
    """Validate a non-negative integer ISL operation quota (``0`` disables)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{source} must be a non-negative integer (0 disables quota), got {value!r}"
        )
    if value < 0:
        raise ValueError(
            f"{source} must be a non-negative integer (0 disables quota), got {value}"
        )
    return value


def default_isl_max_ops() -> int:
    """Return the active default ISL operation quota from ``LOOPTY_ISL_MAX_OPS``."""
    raw = os.environ.get(ENV_ISL_MAX_OPS)
    if raw is None or not raw.strip():
        return DEFAULT_ISL_MAX_OPS
    text = raw.strip()
    try:
        parsed = int(text, 10)
    except ValueError as exc:
        raise ValueError(
            f"{ENV_ISL_MAX_OPS} must be a non-negative integer "
            f"(0 disables quota), got {raw!r}"
        ) from exc
    return _validate_max_ops(parsed, source=ENV_ISL_MAX_OPS)


class IslQuotaExceeded(RuntimeError):
    """Raised when an ISL query exceeds its deterministic C-level op quota."""

    def __init__(
        self,
        max_ops: int,
        *,
        label: str = "isl operation",
        details: str = "",
        hint: str = QUOTA_FIX_HINT,
        cause: BaseException | None = None,
    ) -> None:
        self.max_ops = max_ops
        self.label = label
        self.details = details
        self.hint = hint
        self.cause = cause
        parts = [f"ISL operation quota exceeded during {label} (max_ops={max_ops:,})"]
        if details:
            parts.append(f"objects: {details}")
        if hint:
            parts.append(f"hint: {hint}")
        super().__init__("; ".join(parts))


def _is_quota_error(exc: BaseException) -> bool:
    """Return True if ``exc`` is an ``islpy`` operation-quota ``isl.Error``."""
    import islpy as isl

    if not isinstance(exc, isl.Error):
        return False
    msg = str(exc).lower()
    return (
        "maximal number of operations exceeded" in msg
        or "operations exceeded" in msg
        or "max_operations" in msg
        or "quota" in msg
    )


def _resolve_ctx(ctx: Any, objects: Sequence[Any]) -> Any:
    """Resolve an ``isl.Context`` from ``ctx``, ``objects``, or the default ctx."""
    if ctx is not None:
        return ctx
    for obj in objects:
        get_ctx = getattr(obj, "get_ctx", None)
        if callable(get_ctx):
            found = get_ctx()
            if found is not None:
                return found
    import islpy as isl

    return isl.DEFAULT_CONTEXT


def _reset_ctx(ctx: Any, restore_max_ops: int) -> None:
    """Reset ``ctx`` error/abort/operation state and restore ``restore_max_ops``."""
    ctx.set_max_operations(0)
    ctx.reset_operations()
    reset_error = getattr(ctx, "reset_error", None)
    if callable(reset_error):
        reset_error()
    aborted = getattr(ctx, "aborted", None)
    resume = getattr(ctx, "resume", None)
    if callable(aborted) and callable(resume) and aborted():
        resume()
    if restore_max_ops > 0:
        ctx.set_max_operations(restore_max_ops)
        ctx.reset_operations()


def _describe_isl_objects(objects: Sequence[Any]) -> str:
    """Best-effort O(1) summary of ISL set/map dimensions and disjunct counts."""
    if not objects:
        return ""
    import islpy as isl

    summaries: list[str] = []
    for obj in objects:
        if obj is None:
            continue
        try:
            if isinstance(obj, isl.Set):
                dims = obj.dim(isl.dim_type.set)
                params = obj.dim(isl.dim_type.param)
                disjuncts = obj.n_basic_set()
                summaries.append(
                    f"Set(dims={dims}, params={params}, disjuncts={disjuncts})"
                )
            elif isinstance(obj, isl.BasicSet):
                dims = obj.dim(isl.dim_type.set)
                params = obj.dim(isl.dim_type.param)
                summaries.append(f"BasicSet(dims={dims}, params={params}, disjuncts=1)")
            elif isinstance(obj, isl.Map):
                n_in = obj.dim(isl.dim_type.in_)
                n_out = obj.dim(isl.dim_type.out)
                params = obj.dim(isl.dim_type.param)
                disjuncts = obj.n_basic_map()
                summaries.append(
                    f"Map(in={n_in}, out={n_out}, params={params}, "
                    f"disjuncts={disjuncts})"
                )
            elif isinstance(obj, isl.BasicMap):
                n_in = obj.dim(isl.dim_type.in_)
                n_out = obj.dim(isl.dim_type.out)
                params = obj.dim(isl.dim_type.param)
                summaries.append(
                    f"BasicMap(in={n_in}, out={n_out}, params={params}, disjuncts=1)"
                )
            elif isinstance(obj, isl.UnionSet):
                n_sets = obj.n_set()
                params = obj.dim(isl.dim_type.param)
                summaries.append(f"UnionSet(sets={n_sets}, params={params})")
            elif isinstance(obj, isl.UnionMap):
                n_maps = obj.n_map()
                params = obj.dim(isl.dim_type.param)
                summaries.append(f"UnionMap(maps={n_maps}, params={params})")
        except Exception:  # noqa: BLE001 - diagnostics must never mask quota error
            continue
    return ", ".join(summaries)


@contextmanager
def isl_quota(
    ctx: Any = None,
    max_ops: int | None = None,
    *,
    label: str = "isl operation",
    objects: Sequence[Any] = (),
) -> Iterator[int]:
    """Bound ISL C-level operations on ``ctx`` for the duration of the block."""
    with _ONE_AT_A_TIME:
        with _quota(_resolve_ctx(ctx, objects), max_ops, label, objects) as limit:
            yield limit


#: One thread has a quota at a time. isl counts operations and stops at the limit
#: per context, and all sets of a process share one context, so a second quota would
#: reset the count of the first and put back its limit after the first has ended. No
#: parallel work is lost: islpy keeps Python's interpreter lock in every call.
_ONE_AT_A_TIME = threading.RLock()

if hasattr(os, "register_at_fork"):
    # A child gets the context as it is, so it is made while no quota is set.
    os.register_at_fork(
        before=_ONE_AT_A_TIME.acquire,
        after_in_parent=_ONE_AT_A_TIME.release,
        after_in_child=_ONE_AT_A_TIME.release,
    )


def limit_in_force(ctx: Any) -> int:
    """The limit on ``ctx``, 0 for none, without a quota of another thread."""
    with _ONE_AT_A_TIME:
        return int(ctx.get_max_operations())


@contextmanager
def _quota(
    resolved_ctx: Any, max_ops: int | None, label: str, objects: Sequence[Any]
) -> Iterator[int]:
    prev = int(resolved_ctx.get_max_operations())

    if max_ops is None and prev > 0:
        # Inherit the active outer quota without resetting its operation counter,
        # while still converting a quota abort here with this block's label.
        effective_limit = prev
        modified = False
    else:
        effective_limit = (
            default_isl_max_ops()
            if max_ops is None
            else _validate_max_ops(max_ops)
        )
        if effective_limit == prev == 0:
            yield 0
            return
        resolved_ctx.set_max_operations(effective_limit)
        resolved_ctx.reset_operations()
        modified = True
        if _costs is not None:
            _costs.count("isl", queries=1)

    hit_quota = False
    try:
        yield effective_limit
    except Exception as exc:
        if _is_quota_error(exc):
            hit_quota = True
            if _costs is not None and modified:
                _costs.count("isl", out_of_operations=1)
            _reset_ctx(resolved_ctx, 0)
            details = _describe_isl_objects(objects)
            raise IslQuotaExceeded(
                effective_limit,
                label=label,
                details=details,
                cause=exc,
            ) from exc
        raise
    finally:
        if modified or hit_quota:
            _reset_ctx(resolved_ctx, prev)
