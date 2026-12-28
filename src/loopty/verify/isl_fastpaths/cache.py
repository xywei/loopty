"""Tier 0 structural key, bounded LRU caches, and fast-path telemetry."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

#: Environment variable controlling Timsort fast-path tiers (``0`` disables).
ENV_ISL_FASTPATHS = "LOOPTY_ISL_FASTPATHS"


_TRUE_TOKENS = frozenset({"1", "true", "yes", "on"})


_FALSE_TOKENS = frozenset({"0", "false", "no", "off"})


_CACHE_CAPACITY = 1024


_ISL_DIM_TYPE: Any = None


def _get_dim_type() -> Any:
    """Lazily fetch and cache ``islpy.dim_type`` on first runtime use."""
    global _ISL_DIM_TYPE
    if _ISL_DIM_TYPE is None:
        import islpy as isl

        _ISL_DIM_TYPE = isl.dim_type
    return _ISL_DIM_TYPE


_LOCK = threading.Lock()


_STATS: dict[str, int] = {
    "tier0": 0,
    "tier1": 0,
    "tier2": 0,
    "tier3": 0,
    "tier4_isl": 0,
}


_STRUCT_CACHE: OrderedDict[tuple[Any, ...], Any] = OrderedDict()


_SET_IR_CACHE: OrderedDict[Any, Any] = OrderedDict()


_MAP_IR_CACHE: OrderedDict[Any, Any] = OrderedDict()


_IR_CACHE_CAPACITY = 512


@dataclass(frozen=True)
class FastDecision:
    """Result of a guarded fast-path check."""

    value: bool
    tier: str
    witness: Any = None


def fastpaths_enabled() -> bool:
    """Return ``True`` unless ``LOOPTY_ISL_FASTPATHS`` explicitly disables tiers."""
    raw = os.environ.get(ENV_ISL_FASTPATHS)
    if raw is None or raw == "1" or raw == "":
        return True
    if raw == "0":
        return False
    token = raw.strip().lower()
    if not token or token in _TRUE_TOKENS:
        return True
    if token in _FALSE_TOKENS:
        return False
    raise ValueError(
        f"{ENV_ISL_FASTPATHS} must be a boolean toggle (0/1/false/true), got {raw!r}"
    )


def record_tier_hit(tier: str) -> None:
    """Increment the telemetry counter for ``tier``."""
    with _LOCK:
        _STATS[tier] = _STATS.get(tier, 0) + 1


def oracle_fastpath_stats() -> dict[str, Any]:
    """Return per-tier hit counts, total queries, fast-path hits, and hit rate."""
    with _LOCK:
        t0 = _STATS["tier0"]
        t1 = _STATS["tier1"]
        t2 = _STATS["tier2"]
        t3 = _STATS["tier3"]
        t4 = _STATS["tier4_isl"]
    fast_hits = t0 + t1 + t2 + t3
    total = fast_hits + t4
    return {
        "tier0": t0,
        "tier1": t1,
        "tier2": t2,
        "tier3": t3,
        "tier4_isl": t4,
        "fastpath_hits": fast_hits,
        "total": total,
        "hit_rate": (fast_hits / total) if total else 0.0,
    }


def clear_oracle_fastpath_cache() -> None:
    """Evict all entries from the Tier 0 structural and parsed-IR caches."""
    with _LOCK:
        _STRUCT_CACHE.clear()
        _SET_IR_CACHE.clear()
        _MAP_IR_CACHE.clear()


def reset_oracle_fastpath_stats(*, clear_cache: bool = False) -> None:
    """Reset per-tier telemetry counters to zero (optionally clearing cache)."""
    with _LOCK:
        for key in _STATS:
            _STATS[key] = 0
        if clear_cache:
            _STRUCT_CACHE.clear()
            _SET_IR_CACHE.clear()
            _MAP_IR_CACHE.clear()


class _StructKey:
    """Hashable structural key backed by ``isl`` hash and ``plain_is_equal``."""

    __slots__ = ("_hash", "value")

    def __init__(self, value: Any, *, copy: bool = True) -> None:
        self.value = value.copy() if copy else value
        self._hash = hash(self.value)

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _StructKey):
            return NotImplemented
        a, b = self.value, other.value
        if a is b:
            return True
        return type(a) is type(b) and a.get_ctx() == b.get_ctx() and a.plain_is_equal(b)


def _is_basic_isl_set(obj: Any) -> bool:
    return type(obj).__name__ == "Set"


def _is_basic_isl_map(obj: Any) -> bool:
    return type(obj).__name__ == "Map"


def _cache_get(key: tuple[Any, ...]) -> Any:
    with _LOCK:
        hit = _STRUCT_CACHE.get(key)
        if hit is not None:
            _STRUCT_CACHE.move_to_end(key)
            return hit
    return None


def _cache_put(key: tuple[Any, ...], value: Any) -> None:
    with _LOCK:
        if key in _STRUCT_CACHE:
            _STRUCT_CACHE.move_to_end(key)
            _STRUCT_CACHE[key] = value
            return
        if len(_STRUCT_CACHE) >= _CACHE_CAPACITY:
            _STRUCT_CACHE.popitem(last=False)
        _STRUCT_CACHE[key] = value


def _make_cache_key(
    op: str, *objs: Any, copy: bool = True
) -> tuple[Any, ...] | None:
    for obj in objs:
        if type(obj).__name__ not in ("Set", "Map"):
            return None
    return (op, *(_StructKey(o, copy=copy) for o in objs))


def _tier0_cache_hit(
    op: str, *objs: Any, only_true: bool = True
) -> FastDecision | None:
    if not _STRUCT_CACHE:
        return None
    key = _make_cache_key(op, *objs, copy=False)
    if key is None:
        return None
    cached = _cache_get(key)
    if cached is None:
        return None
    if isinstance(cached, tuple):
        val, witness = cached
        if only_true and not val and witness is None:
            return None
        return FastDecision(bool(val), "tier0", witness=witness)
    if only_true and cached is not True:
        return None
    return FastDecision(bool(cached), "tier0")


def _tier0_is_empty(obj: Any) -> FastDecision | None:
    plain_empty = getattr(obj, "plain_is_empty", None)
    if callable(plain_empty) and plain_empty():
        return FastDecision(True, "tier0")
    if _is_basic_isl_set(obj) or _is_basic_isl_map(obj):
        plain_univ = getattr(obj, "plain_is_universe", None)
        if callable(plain_univ) and plain_univ():
            return FastDecision(False, "tier0")
    return _tier0_cache_hit("empty", obj, only_true=False)


def _tier0_is_subset(small: Any, large: Any) -> FastDecision | None:
    if not (_is_basic_isl_set(small) and _is_basic_isl_set(large)):
        return None
    if small.get_ctx() != large.get_ctx() or not small.has_equal_space(large):
        return None
    if (
        small is large
        or small.plain_is_empty()
        or large.plain_is_universe()
        or small.plain_is_equal(large)
    ):
        return FastDecision(True, "tier0")
    return _tier0_cache_hit("subset", small, large)


def _tier0_is_bijective(a_map: Any) -> FastDecision | None:
    if not _is_basic_isl_map(a_map):
        return None
    if a_map.plain_is_empty() or (
        a_map.plain_is_injective() and a_map.plain_is_single_valued()
    ):
        return FastDecision(True, "tier0")
    return _tier0_cache_hit("bijective", a_map)


def _tier0_is_bijection_on(a_map: Any, domain: Any) -> FastDecision | None:
    if not (_is_basic_isl_map(a_map) and _is_basic_isl_set(domain)):
        return None
    if a_map.get_ctx() != domain.get_ctx():
        return None
    if domain.plain_is_empty():
        return FastDecision(True, "tier0")
    return _tier0_cache_hit("bijection_on", a_map, domain)


def _tier0_is_monotone(schedule: Any, deps: Any) -> FastDecision | None:
    if not (_is_basic_isl_map(schedule) and _is_basic_isl_map(deps)):
        return None
    if schedule.get_ctx() != deps.get_ctx():
        return None
    if deps.plain_is_empty():
        return FastDecision(True, "tier0")
    return _tier0_cache_hit("monotone", schedule, deps)
