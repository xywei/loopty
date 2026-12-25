"""Verified parallel prefix primitives wrapping :mod:`loopty.stdlib.scan`.

Keeps :mod:`loopty.stdlib.scan` untouched while exposing ``exclusive_scan`` and
``inclusive_scan`` as first-class :class:`~loopty.methods.Method` entries
cross-linked to ``lanky.hpc``.
"""

from __future__ import annotations

from typing import Any

from loopty.methods.catalog import Method, MethodRegistry, MethodSpec

__all__ = [
    "METHODS",
    "exclusive_scan",
    "inclusive_scan",
    "make_exclusive_scan_plan",
    "make_inclusive_scan_plan",
    "register_methods",
]


def make_exclusive_scan_plan(dtype: Any = "float64", *, block_size: int = 64) -> Any:
    """Return a verified Blelloch exclusive :class:`~loopty.stdlib.scan.ScanPlan`."""
    from loopty.stdlib.scan import make_exclusive_scan

    return make_exclusive_scan(dtype, block_size=block_size)


def make_inclusive_scan_plan(dtype: Any = "float64", *, block_size: int = 64) -> Any:
    """Return a verified Blelloch inclusive :class:`~loopty.stdlib.scan.ScanPlan`."""
    from loopty.stdlib.scan import make_inclusive_scan

    return make_inclusive_scan(dtype, block_size=block_size)


def exclusive_scan(
    inp: Any,
    *,
    block_size: int = 64,
    target: str = "c",
    queue: Any = None,
    return_total: bool = False,
) -> Any:
    """Compute the verified Blelloch exclusive prefix sum of 1D array ``inp``."""
    from loopty.stdlib.scan import exclusive_scan as _stdlib_exclusive_scan

    return _stdlib_exclusive_scan(
        inp,
        block_size=block_size,
        target=target,
        queue=queue,
        return_total=return_total,
    )


def inclusive_scan(
    inp: Any,
    *,
    block_size: int = 64,
    target: str = "c",
    queue: Any = None,
    return_total: bool = False,
) -> Any:
    """Compute the verified Blelloch inclusive prefix sum of 1D array ``inp``."""
    from loopty.stdlib.scan import inclusive_scan as _stdlib_inclusive_scan

    return _stdlib_inclusive_scan(
        inp,
        block_size=block_size,
        target=target,
        queue=queue,
        return_total=return_total,
    )


def _schedule_exclusive_scan(
    target: str = "c",
    *,
    dtype: Any = "float64",
    block_size: int = 64,
) -> dict[str, Any]:
    plan = make_exclusive_scan_plan(dtype=dtype, block_size=block_size)
    s_block, s_add = plan.schedules(target=target)
    return {"block_scan": s_block, "add_offsets": s_add}


def _schedule_inclusive_scan(
    target: str = "c",
    *,
    dtype: Any = "float64",
    block_size: int = 64,
) -> dict[str, Any]:
    plan = make_inclusive_scan_plan(dtype=dtype, block_size=block_size)
    s_block, s_add = plan.schedules(target=target)
    return {"block_scan": s_block, "add_offsets": s_add}


def _ref_exclusive_scan(inp: Any, **_kwargs: Any) -> Any:
    import numpy as np

    arr = np.asarray(inp)
    if arr.size == 0:
        return np.empty((0,), dtype=arr.dtype)
    acc = np.cumsum(arr)
    out = np.empty_like(acc)
    out[0] = 0
    out[1:] = acc[:-1]
    return out


def _ref_inclusive_scan(inp: Any, **_kwargs: Any) -> Any:
    import numpy as np

    arr = np.asarray(inp)
    if arr.size == 0:
        return np.empty((0,), dtype=arr.dtype)
    return np.cumsum(arr)


METHODS: dict[str, Method] = {
    "exclusive_scan": Method(
        name="exclusive_scan",
        domain="parallel",
        summary=(
            "Verified multi-block Blelloch exclusive prefix sum "
            "wrapping loopty.stdlib.scan."
        ),
        kernel=make_exclusive_scan_plan,
        spec=MethodSpec(
            lanky_ref="lanky.hpc.exclusive_scan_monotone",
            lanky_fallbacks=("lanky.known.running_sum",),
            preconditions=(
                "inp is a 1D array of supported integer or floating dtype",
                "block_size is a power of two >= 2",
            ),
            invariants=(
                "out[0] == 0 and out[i + 1] == out[i] + inp[i]",
                "for nonnegative inp, out is monotonically nondecreasing",
            ),
        ),
        reference=_ref_exclusive_scan,
        schedule_builder=_schedule_exclusive_scan,
        complexity="O(2 n) work, O(log n) parallel depth",
        runner=exclusive_scan,
    ),
    "inclusive_scan": Method(
        name="inclusive_scan",
        domain="parallel",
        summary=(
            "Verified multi-block Blelloch inclusive prefix sum "
            "wrapping loopty.stdlib.scan."
        ),
        kernel=make_inclusive_scan_plan,
        spec=MethodSpec(
            lanky_ref="lanky.hpc.inclusive_scan_monotone",
            lanky_fallbacks=(
                "lanky.hpc.exclusive_scan_matches_total",
                "lanky.known.running_sum",
            ),
            preconditions=(
                "inp is a 1D array of supported integer or floating dtype",
                "block_size is a power of two >= 2",
            ),
            invariants=(
                "out[0] == inp[0] and out[i + 1] == out[i] + inp[i + 1]",
                "out[n - 1] equals the total sum of inp",
            ),
        ),
        reference=_ref_inclusive_scan,
        schedule_builder=_schedule_inclusive_scan,
        complexity="O(2 n) work, O(log n) parallel depth",
        runner=inclusive_scan,
    ),
}


def register_methods(registry: MethodRegistry) -> None:
    """Register all parallel prefix methods in ``registry``."""
    for method in METHODS.values():
        registry.register_method(method)
