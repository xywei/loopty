"""A compiled call: a schedule built once, then called on arrays where they are."""

from __future__ import annotations

from loopty.backends.compiled.adaptive import (
    AdaptiveCompiled,
)
from loopty.backends.compiled.adaptive import (
    _extract_loop_extent as _extract_loop_extent,
)
from loopty.backends.compiled.cache import (
    _CACHE_GEN_IDS as _CACHE_GEN_IDS,
)
from loopty.backends.compiled.cache import (
    _CONTEXT_CACHE as _CONTEXT_CACHE,
)
from loopty.backends.compiled.cache import (
    _CONTEXT_CACHE_LOCK as _CONTEXT_CACHE_LOCK,
)
from loopty.backends.compiled.cache import (
    _CompiledCore as _CompiledCore,
)
from loopty.backends.compiled.cache import (
    _context_bucket as _context_bucket,
)
from loopty.backends.compiled.cache import (
    _context_cache_key as _context_cache_key,
)
from loopty.backends.compiled.cache import (
    _cross_check as _cross_check,
)
from loopty.backends.compiled.cache import (
    _evict_weak_cache_entry as _evict_weak_cache_entry,
)
from loopty.backends.compiled.cache import (
    _extract_lifetime_targets as _extract_lifetime_targets,
)
from loopty.backends.compiled.cache import (
    _inner_context as _inner_context,
)
from loopty.backends.compiled.cache import (
    _LifetimeAnchor as _LifetimeAnchor,
)
from loopty.backends.compiled.cache import (
    _WeakCacheRecord as _WeakCacheRecord,
)
from loopty.backends.compiled.cache import (
    _WeakKeyArrayCache as _WeakKeyArrayCache,
)
from loopty.backends.compiled.cache import (
    _weakref_target_for_single as _weakref_target_for_single,
)
from loopty.backends.compiled.core import Compiled
from loopty.backends.compiled.polymorphic import PolymorphicCompiled
from loopty.backends.compiled.prepared import (
    DirectBinding as DirectBinding,
)
from loopty.backends.compiled.prepared import (
    Prepared,
)
from loopty.backends.compiled.prepared import (
    _bind_host as _bind_host,
)
from loopty.backends.compiled.prepared import (
    _check_buffers as _check_buffers,
)
from loopty.backends.compiled.prepared import (
    _Direct as _Direct,
)
from loopty.backends.compiled.prepared import (
    check_buffers as check_buffers,
)
from loopty.backends.compiled.types import (
    _FLEX_INDEX_DTYPES as _FLEX_INDEX_DTYPES,
)
from loopty.backends.compiled.types import (
    _NEEDS_VALUES as _NEEDS_VALUES,
)
from loopty.backends.compiled.types import (
    _SIZED_KEPT as _SIZED_KEPT,
)
from loopty.backends.compiled.types import (
    Rows,
    SlowCall,
    compiled_only,
    on_a_device,
)
from loopty.backends.compiled.types import (
    _apply_static_inputs as _apply_static_inputs,
)
from loopty.backends.compiled.types import (
    _attach_output_event as _attach_output_event,
)
from loopty.backends.compiled.types import (
    _bind_positional_args as _bind_positional_args,
)
from loopty.backends.compiled.types import (
    _build_compiled_signature as _build_compiled_signature,
)
from loopty.backends.compiled.types import (
    _collect_arg_events as _collect_arg_events,
)
from loopty.backends.compiled.types import (
    _collect_events_from_value as _collect_events_from_value,
)
from loopty.backends.compiled.types import (
    _dedup_events as _dedup_events,
)
from loopty.backends.compiled.types import (
    _Missing as _Missing,
)
from loopty.backends.compiled.types import (
    _normalize_checking_once as _normalize_checking_once,
)
from loopty.backends.compiled.types import (
    _normalize_static_inputs as _normalize_static_inputs,
)
from loopty.backends.compiled.types import (
    _normalize_wait_for as _normalize_wait_for,
)
from loopty.backends.compiled.types import (
    _positional_names as _positional_names,
)
from loopty.backends.compiled.types import (
    _resolve_opencl_binding as _resolve_opencl_binding,
)
from loopty.backends.compiled.types import (
    _where as _where,
)
from loopty.backends.compiled.validation import (
    _all_domains_empty as _all_domains_empty,
)
from loopty.backends.compiled.wg import (
    _DEVICE_PREF_WG_LOCK as _DEVICE_PREF_WG_LOCK,
)
from loopty.backends.compiled.wg import (
    _DEVICE_PREFERRED_WG_MULTIPLE as _DEVICE_PREFERRED_WG_MULTIPLE,
)
from loopty.backends.compiled.wg import (
    _DEVICE_PREFERRED_WG_MULTIPLE_MAX as _DEVICE_PREFERRED_WG_MULTIPLE_MAX,
)
from loopty.backends.compiled.wg import (
    _choose_wg_tile as _choose_wg_tile,
)
from loopty.backends.compiled.wg import (
    _device_cache_key as _device_cache_key,
)
from loopty.backends.compiled.wg import (
    _is_wg_launch_error as _is_wg_launch_error,
)
from loopty.backends.compiled.wg import (
    _next_pow2 as _next_pow2,
)
from loopty.backends.compiled.wg import (
    _preferred_wg_multiple as _preferred_wg_multiple,
)
from loopty.backends.compiled.wg import (
    _prev_pow2 as _prev_pow2,
)
from loopty.backends.compiled.wg import (
    _query_kernel_max_wg as _query_kernel_max_wg,
)
from loopty.backends.compiled.wg import (
    _record_preferred_wg_multiple as _record_preferred_wg_multiple,
)
from loopty.backends.compiled.wg import (
    _resplit_schedule_for_wg as _resplit_schedule_for_wg,
)
from loopty.backends.compiled.wg import (
    _shrink_tile as _shrink_tile,
)
from loopty.backends.compiled.wg import (
    _static_local_wg_size as _static_local_wg_size,
)
from loopty.backends.compiled.wg import (
    _value_deps as _value_deps,
)
from loopty.backends.compiled.wg import (
    _with_auto_offsets as _with_auto_offsets,
)
from loopty.backends.compiled.wg import (
    _with_variant as _with_variant,
)
from loopty.backends.hooks import PerformanceWarning

__all__ = [
    "AdaptiveCompiled",
    "Compiled",
    "PerformanceWarning",
    "PolymorphicCompiled",
    "Prepared",
    "Rows",
    "SlowCall",
    "compiled_only",
    "on_a_device",
]
