"""ABA-safe weakref-evicted array caches and per-OpenCL-context compiled core cache."""

from __future__ import annotations

import itertools
import threading
import weakref
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from loopty.backends.compiled.types import Rows
from loopty.backends.compiled.wg import _device_cache_key
from loopty.backends.hooks import cross_check_asked

# {{{ ABA-safe weakref-evicted array/buffer cache


_CACHE_GEN_IDS = itertools.count(1)


class _LifetimeAnchor:
    """Weakrefable sentinel attached to non-weakrefable C buffer wrappers."""

    __slots__ = ("__weakref__",)


def _weakref_target_for_single(obj: Any) -> Any | None:
    """Return a weakrefable lifetime target bound to ``obj``, or ``None``."""
    try:
        weakref.ref(obj)
        return obj
    except TypeError:
        pass
    anchor = getattr(obj, "_loopty_weak_anchor", None)
    if isinstance(anchor, _LifetimeAnchor):
        return anchor
    anchor = _LifetimeAnchor()
    try:
        setattr(obj, "_loopty_weak_anchor", anchor)
    except (AttributeError, TypeError):
        return None
    return anchor


def _extract_lifetime_targets(owners: Sequence[Any]) -> tuple[Any, ...] | None:
    """Extract weakrefable lifetime targets for ``owners`` (``None`` if unsafe).

    Unwraps ``Rows``, ``Arr``, NumPy views (via ``.base``), and OpenCL device
    arrays (via ``base_data`` / ``associated_memobject``). If any backing object
    supports neither ``weakref`` nor attribute anchoring, returns ``None`` so
    the cache refuses to store an ABA-vulnerable immortal entry.
    """
    from loopty.ir.arr import Arr

    targets: list[Any] = []
    seen_ids: set[int] = set()

    def _add_target(candidate: Any) -> bool:
        tgt = _weakref_target_for_single(candidate)
        if tgt is None:
            return False
        tid = id(tgt)
        if tid not in seen_ids:
            seen_ids.add(tid)
            targets.append(tgt)
        return True

    def _visit(obj: Any) -> bool:
        if obj is None:
            return True
        if isinstance(obj, Rows):
            return _visit(obj.values) and _visit(obj.offsets)
        if isinstance(obj, Arr):
            if not _visit(obj.numpy()):
                return False
            if obj.is_ragged:
                return _visit(obj.offsets)
            return True
        if isinstance(obj, np.ndarray):
            base = obj.base if isinstance(obj.base, np.ndarray) else obj
            return _add_target(base)
        base_data = getattr(obj, "base_data", None)
        if base_data is not None:
            if not _add_target(base_data):
                return False
            parent = getattr(base_data, "associated_memobject", None)
            if parent is not None and not _add_target(parent):
                return False
            return True
        return _add_target(obj)

    for owner in owners:
        if not _visit(owner):
            return None
    if not targets:
        return None
    return tuple(targets)


class _WeakCacheRecord:
    """One generation-tagged entry in :class:`_WeakKeyArrayCache`."""

    __slots__ = ("finalizers", "gen", "refs", "value")

    def __init__(
        self,
        gen: int,
        value: Any,
        refs: tuple[weakref.ref[Any], ...],
        finalizers: tuple[weakref.finalize, ...],
    ) -> None:
        self.gen = gen
        self.value = value
        self.refs = refs
        self.finalizers = finalizers

    def detach(self) -> None:
        for fin in self.finalizers:
            fin.detach()


def _evict_weak_cache_entry(
    cache_ref: weakref.ref[_WeakKeyArrayCache], key: Any, gen: int
) -> None:
    """Finalizer callback that evicts ``key`` only if generation ``gen`` matches."""
    cache = cache_ref()
    if cache is None:
        return
    cache._evict_if_gen(key, gen)


class _WeakKeyArrayCache:
    """Thread-safe, ABA-proof cache evicted automatically via ``weakref.finalize``.

    Entries are keyed by any hashable ``key`` (including raw device buffer
    pointers like ``cl_mem.int_ptr`` or NumPy ``data`` addresses) and tied to
    the lifetimes of their underlying array/buffer ``owners``. When any owner is
    garbage-collected, its ``weakref.finalize`` callback immediately removes the
    entry (guarded by a monotonic generation ID so delayed finalizers can never
    evict a newer entry that reused the same pointer under LIFO recycling).
    """

    def __init__(self, max_entries: int = 256) -> None:
        self._max_entries = max(1, int(max_entries))
        self._entries: OrderedDict[Any, _WeakCacheRecord] = OrderedDict()
        self._lock = threading.RLock()

    def _evict_if_gen(self, key: Any, gen: int) -> None:
        with self._lock:
            rec = self._entries.get(key)
            if rec is not None and rec.gen == gen:
                self._entries.pop(key, None)
                rec.detach()

    def get(self, key: Any, *, owners: Sequence[Any] = ()) -> Any:
        """Return the cached value for ``key`` if all backing owners are still live."""
        with self._lock:
            rec = self._entries.get(key)
            if rec is None:
                return None
            live = tuple(ref() for ref in rec.refs)
            if any(obj is None for obj in live):
                self._entries.pop(key, None)
                rec.detach()
                return None
            if owners:
                cur_targets = _extract_lifetime_targets(owners)
                if (
                    cur_targets is None
                    or len(cur_targets) != len(live)
                    or any(a is not b for a, b in zip(cur_targets, live, strict=True))
                ):
                    self._entries.pop(key, None)
                    rec.detach()
                    return None
            self._entries.move_to_end(key)
            return rec.value

    def set(self, key: Any, value: Any, *, owners: Sequence[Any]) -> bool:
        """Store ``value`` at ``key`` bound to ``owners``; return False if unsafe."""
        targets = _extract_lifetime_targets(owners)
        if targets is None:
            return False
        cache_ref = weakref.ref(self)
        gen = next(_CACHE_GEN_IDS)
        refs = tuple(weakref.ref(t) for t in targets)
        finalizers = tuple(
            weakref.finalize(t, _evict_weak_cache_entry, cache_ref, key, gen)
            for t in targets
        )
        rec = _WeakCacheRecord(gen, value, refs, finalizers)
        with self._lock:
            old = self._entries.pop(key, None)
            if old is not None:
                old.detach()
            self._entries[key] = rec
            self._entries.move_to_end(key)
            while len(self._entries) > self._max_entries:
                _, evicted = self._entries.popitem(last=False)
                evicted.detach()
        return True

    def invalidate(self, owner: Any) -> int:
        """Evict every entry tied to ``owner`` and return how many were removed."""
        targets = _extract_lifetime_targets((owner,))
        if not targets:
            return 0
        target_ids = {id(t) for t in targets}
        removed = 0
        with self._lock:
            for key in list(self._entries):
                rec = self._entries[key]
                if any(
                    (obj := ref()) is None or id(obj) in target_ids
                    for ref in rec.refs
                ):
                    self._entries.pop(key, None)
                    rec.detach()
                    removed += 1
        return removed

    def clear(self) -> None:
        """Evict all entries and detach all finalizers."""
        with self._lock:
            for rec in self._entries.values():
                rec.detach()
            self._entries.clear()

    def __len__(self) -> int:
        with self._lock:
            dead = [
                key
                for key, rec in self._entries.items()
                if any(ref() is None for ref in rec.refs)
            ]
            for key in dead:
                rec = self._entries.pop(key, None)
                if rec is not None:
                    rec.detach()
            return len(self._entries)

    def __contains__(self, key: Any) -> bool:
        return self.get(key) is not None


# }}}


@dataclass
class _CompiledCore:
    """Shareable compiled state cached weakly per OpenCL context."""

    term: Any
    lowering: Any
    target: str
    plan: Any
    offsets_args: dict[str, str]
    kernel: Any
    executor: Any
    device: Any
    build_info: Any = None
    resplit_applied: bool = False
    variants: dict[tuple[Any, ...], Any] = field(default_factory=dict)
    pads: dict[np.dtype, Any] = field(default_factory=dict)
    fixed_device: dict[tuple[Any, ...], dict[str, Any]] = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock)


def _inner_context(context: Any) -> Any:
    """Return a distinct Python wrapper to the same C ``cl_context``."""
    ptr = getattr(context, "int_ptr", None)
    from_ptr = getattr(type(context), "from_int_ptr", None)
    if ptr is not None and callable(from_ptr):
        return from_ptr(ptr, retain=True)
    return context


#: Lock protecting :data:`_CONTEXT_CACHE`.
_CONTEXT_CACHE_LOCK = threading.RLock()

#: Weak per-OpenCL-context cache of compiled cores.
_CONTEXT_CACHE: weakref.WeakKeyDictionary[Any, dict[Any, _CompiledCore]] = (
    weakref.WeakKeyDictionary()
)


def _context_bucket(context: Any) -> dict[Any, _CompiledCore]:
    """Per-context cache bucket keyed weakly on ``context``."""
    with _CONTEXT_CACHE_LOCK:
        bucket = _CONTEXT_CACHE.get(context)
        if bucket is None:
            bucket = {}
            _CONTEXT_CACHE[context] = bucket
        return bucket


def _context_cache_key(
    obj: Any, plan: Any, term: Any, device: Any
) -> tuple[Any, ...] | None:
    """Deterministic per-context cache key for an OpenCL schedule or LaunchPlan."""
    from loopty.backends import build_cache
    from loopty.schedule import Schedule

    dev_id = (
        (_device_cache_key(device) or id(device)) if device is not None else None
    )
    term_digest = build_cache.digest(term)
    if term_digest is None:
        return None
    if plan is not None:
        return (
            "plan",
            term_digest,
            obj.key if isinstance(obj, Schedule) else "",
            tuple(sorted(obj._layouts.items())) if isinstance(obj, Schedule) else (),
            plan.code,
            dev_id,
        )
    if isinstance(obj, Schedule):
        return (
            "schedule",
            term_digest,
            obj.key,
            tuple(sorted(obj._layouts.items())),
            dev_id,
        )
    return ("term", term_digest, dev_id)


def _cross_check(obj: Any, kernel: Any, target: str, device: Any) -> Any:
    """What to run before the first call, if ``LOOPTY_CROSS_CHECK=1`` asks for it."""
    if not cross_check_asked():
        return None
    from loopty.backends.cross_check import InUse, at_first_call
    from loopty.schedule import Schedule

    schedule = obj if isinstance(obj, Schedule) else Schedule(obj, target=target)
    if target == "opencl":
        from loopty.backends.known_faults import device_of

        return at_first_call(schedule, InUse("opencl", device_of(device).title))
    from loopty.backends.toolchain import compiler_workarounds

    options = kernel.default_entrypoint.options.build_options or ()
    flags = ("-std=c99", "-O3", "-fPIC", *compiler_workarounds("gcc"), *options)
    return at_first_call(schedule, InUse("c", "gcc", tuple(dict.fromkeys(flags))))
