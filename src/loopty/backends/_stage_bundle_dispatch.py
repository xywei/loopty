# SPDX-License-Identifier: MIT
"""Target-polymorphic ``StageBundle`` specs, schedule tables, and LRU dispatch.

Eliminates downstream ``@lru_cache`` + ``if target == "opencl": ... else: ...``
boilerplate by providing:

- :class:`StageSpec`: declarative per-stage target schedule / preset spec.
- Multi-target compilation for ``StageBundle.compile(target=...)`` across
  ``"c"``, ``"opencl"``, ``"cuda"`` (including ``"cuda:sm_XX"``), and ``"wasm"``.
- :class:`_StageBundleTargetCache`: thread-safe bounded LRU cache keyed on
  ``(target, dtype, const_args, queue_token, device)`` with per-key compile
  deduplication and **zero strong references to user arrays**.

Design invariants:
- **Zero eager ``loopy`` / ``islpy`` / ``pyopencl`` / ``loopty.schedule`` imports**
  at module load time (preserves both ``test_package_boundary.py`` and
  ``test_import_layering.py``).
"""

from __future__ import annotations

import inspect
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

__all__ = [
    "SUPPORTED_BUNDLE_TARGETS",
    "StageSpec",
    "_StageBundleTargetCache",
    "_apply_target_schedule_to_stage",
    "_compile_non_c_stage_bundle",
    "_normalize_bundle_target",
    "_resolve_for_params_args",
    "_specialize_stage_item",
]

SUPPORTED_BUNDLE_TARGETS: tuple[str, ...] = ("c", "opencl", "cuda", "wasm")


def _normalize_bundle_target(target: str) -> tuple[str, str]:
    """Normalize a target string to ``(canonical_target, raw_target)``."""
    raw = str(target).strip()
    low = raw.lower()
    if low in ("c", "cpu", "host", "native_c", "c99"):
        return "c", "c"
    if low in ("opencl", "cl", "ocl"):
        return "opencl", "opencl"
    if low == "cuda" or low.startswith("cuda:"):
        return "cuda", low
    if low in ("wasm", "wasm32", "webassembly"):
        return "wasm", "wasm"
    raise ValueError(
        f"Unsupported StageBundle target {target!r}; expected one of "
        f"{SUPPORTED_BUNDLE_TARGETS} (or 'cuda:sm_XX')"
    )


def _freeze_value(value: Any) -> Any:
    """Convert ``value`` to a hashable cache-key token (no array retention)."""
    if isinstance(value, (bool, int, float, str, bytes, type(None))):
        return value
    if isinstance(value, tuple):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, list):
        return tuple(_freeze_value(v) for v in value)
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _freeze_value(v)) for k, v in value.items()))
    try:
        hash(value)
        return value
    except TypeError as exc:
        raise TypeError(
            "StageBundle specialization values must be hashable compile-time "
            f"constants, got {type(value).__name__!r}"
        ) from exc


def _dtype_token(dtype: Any) -> str | None:
    if dtype is None:
        return None
    if isinstance(dtype, str):
        return dtype.strip().lower()
    name = getattr(dtype, "name", None)
    if isinstance(name, str) and name:
        return name.strip().lower()
    if isinstance(dtype, type):
        return dtype.__name__.lower()
    return str(dtype).strip().lower()


def _queue_token(queue: Any) -> tuple[Any, ...] | None:
    """Build a non-retaining identity token for an OpenCL queue or context."""
    if queue is None:
        return None
    ctx = getattr(queue, "context", queue)
    dev = getattr(queue, "device", None)
    if dev is None:
        devs = getattr(ctx, "devices", None)
        dev = devs[0] if devs else None
    int_ptr = getattr(ctx, "int_ptr", None)
    if isinstance(int_ptr, int):
        return ("opencl_ctx_ptr", int_ptr, getattr(dev, "name", None))
    return (
        "opencl_dev",
        getattr(dev, "name", type(queue).__name__),
        getattr(dev, "vendor", None),
        getattr(dev, "version", None),
    )


@dataclass(frozen=True)
class StageSpec:
    """Declarative target-polymorphic specification for one ``StageBundle`` stage.

    When to use / Gotchas:
        - Pass :class:`StageSpec` values to :meth:`StageBundle.from_specs` (or
          directly in :class:`StageBundle` stage mappings) when stages need
          per-target schedule factories or checked presets (e.g., ``"cpu_fast"``
          on CPU and ``"gpu_opencl"`` / custom ``Schedule`` transforms on GPU).
        - ``schedules`` maps target names (``"c"``, ``"opencl"``, ``"cuda"``,
          ``"wasm"``) to either a preset name string or a callable transforming
          the ``Schedule``/``Kernel``.
    """

    kernel: Any
    schedules: Mapping[str, Callable[..., Any] | str] = field(default_factory=dict)
    schedule_factory: Callable[..., Any] | None = None
    preset: str | None = None
    static_inputs: Any = ()
    checking_once: Any = ()
    auto_check_once: bool = False
    compile_options: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        norm_scheds: dict[str, Callable[..., Any] | str] = {}
        for k, v in dict(self.schedules).items():
            norm_k, _ = _normalize_bundle_target(str(k))
            norm_scheds[norm_k] = v
        object.__setattr__(self, "schedules", MappingProxyType(norm_scheds))
        object.__setattr__(
            self, "compile_options", MappingProxyType(dict(self.compile_options))
        )

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> StageSpec:
        """Specialize generic ``DType``/``Const`` parameters on this stage's kernel."""
        spec_knl = _specialize_stage_item(self.kernel, mapping, **bindings)
        if spec_knl is self.kernel:
            return self
        return StageSpec(
            kernel=spec_knl,
            schedules=self.schedules,
            schedule_factory=self.schedule_factory,
            preset=self.preset,
            static_inputs=self.static_inputs,
            checking_once=self.checking_once,
            auto_check_once=self.auto_check_once,
            compile_options=self.compile_options,
        )


def _specialize_stage_item(
    item: Any, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
) -> Any:
    """Specialize ``item`` with matching ``DType``/``Const`` bindings, if generic."""
    if isinstance(item, StageSpec):
        return item.specialize(mapping, **bindings)
    if not hasattr(item, "specialize"):
        return item
    merged: dict[Any, Any] = {}
    if mapping is not None:
        merged.update(mapping)
    merged.update(bindings)
    if not merged:
        return item

    # Filter bindings to those accepted by this stage so heterogeneous bundles
    # (mixing specialized, generic, and non-generic stages) specialize cleanly.
    origin = (
        getattr(item, "_first_source", None)
        or getattr(item, "_origin", None)
        or item
    )
    if hasattr(origin, "kernel") and not hasattr(origin, "type_params"):
        origin = getattr(origin.kernel, "_origin", None) or origin.kernel
    type_params = tuple(getattr(origin, "type_params", ()) or ())
    const_params = dict(getattr(origin, "const_params", {}) or {})
    opt_params = dict(getattr(origin, "optional_array_params", {}) or {})
    if not type_params and not const_params and not opt_params:
        return item

    type_by_name = {dt.name: dt for dt in type_params}
    accepted: dict[Any, Any] = {}
    for key, val in merged.items():
        if key in type_params:
            accepted[key] = val
        elif isinstance(key, str) and key in type_by_name:
            accepted[type_by_name[key]] = val
        elif isinstance(key, str) and key in const_params:
            accepted[key] = val
        elif isinstance(key, str) and key in opt_params:
            accepted[key] = val
        elif key == "dtype" and len(type_params) == 1:
            accepted[type_params[0]] = val
    if not accepted:
        return item
    return item.specialize(accepted)


def _bundle_type_param_names(bundle: Any) -> tuple[str, ...]:
    """Collect unique ``DType`` parameter names declared across all stages."""
    names: list[str] = []
    seen: set[str] = set()
    for _explicit_name, raw_item in bundle._raw_items:
        item = raw_item.kernel if isinstance(raw_item, StageSpec) else raw_item
        origin = (
            getattr(item, "_first_source", None)
            or getattr(item, "_origin", None)
            or item
        )
        if hasattr(origin, "kernel") and not hasattr(origin, "type_params"):
            origin = getattr(origin.kernel, "_origin", None) or origin.kernel
        for dt in getattr(origin, "type_params", ()) or ():
            nm = getattr(dt, "name", None)
            if isinstance(nm, str) and nm not in seen:
                seen.add(nm)
                names.append(nm)
    return tuple(names)


def _resolve_for_params_args(
    bundle: Any,
    mapping: Mapping[Any, Any] | None,
    *,
    dtype: Any,
    params: Mapping[str, Any],
) -> tuple[Any, dict[str, Any]]:
    """Split flat ``for_params`` bindings into canonical ``(dtype_arg, const_args)``.

    Canonicalizes single-``DType`` bindings (whether passed via ``dtype=...``
    or by ``DType`` name / object such as ``T=np.float32``) so ``for_params``
    and ``for_target`` share the exact same LRU cache entries with zero user
    array retention.
    """
    from loopty.ir.specialize import DType

    merged: dict[Any, Any] = {}
    if mapping is not None:
        if not hasattr(mapping, "items"):
            raise TypeError(
                "for_params() positional argument must be a mapping, "
                f"got {type(mapping).__name__}"
            )
        merged.update(mapping)
    merged.update(params)

    known_type_names = _bundle_type_param_names(bundle)
    dtype_map: dict[str, Any] = {}
    single_dtype: Any = None
    if dtype is not None:
        if isinstance(dtype, Mapping):
            for k, v in dtype.items():
                k_name = k.name if isinstance(k, DType) else str(k)
                dtype_map[k_name] = v
        else:
            single_dtype = dtype

    const_args: dict[str, Any] = {}
    for key, val in merged.items():
        if isinstance(key, DType):
            dtype_map[key.name] = val
        elif isinstance(key, str) and key in known_type_names:
            dtype_map[key] = val
        else:
            const_args[str(key)] = val

    # Canonicalize single-DType map to scalar dtype so for_params(T=fp32) and
    # for_target(dtype=fp32) hit the same LRU cache slot.
    if dtype_map and single_dtype is None:
        if len(known_type_names) == 1 and set(dtype_map) == {known_type_names[0]}:
            eff_dtype: Any = dtype_map[known_type_names[0]]
        else:
            eff_dtype = dtype_map
    elif dtype_map and single_dtype is not None:
        eff_dtype = dict(dtype_map)
        if len(known_type_names) == 1:
            eff_dtype.setdefault(known_type_names[0], single_dtype)
    else:
        eff_dtype = single_dtype

    return eff_dtype, const_args


def _invoke_schedule_builder(
    builder: Callable[..., Any] | str,
    obj: Any,
    *,
    target: str,
    raw_target: str,
    stage_name: str,
) -> Any:
    """Apply a preset name or callable schedule builder to ``obj``."""
    from loopty.schedule import Schedule

    sched_target = "c" if target == "wasm" else raw_target

    if isinstance(builder, str):
        cls_name = type(obj).__name__
        if cls_name == "Schedule":
            sched = obj if obj.target == sched_target else obj.retarget(sched_target)
        elif cls_name == "Kernel":
            sched = Schedule(obj, target=sched_target)
        else:
            return obj
        return sched.apply_preset(builder)

    sig = inspect.signature(builder)
    params = [
        p
        for p in sig.parameters.values()
        if p.kind
        in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values()
    )
    n_pos = len(params)
    cls_name = type(obj).__name__
    if not has_varargs and n_pos == 1:
        if cls_name == "Kernel" and not getattr(obj, "non_polyhedral", False):
            return builder(Schedule(obj, target=sched_target))
        if cls_name == "Schedule" and obj.target != sched_target:
            return builder(obj.retarget(sched_target))
        return builder(obj)
    if not has_varargs and n_pos == 2:
        return builder(obj, target)
    return builder(obj, target, stage_name)


def _apply_target_schedule_to_stage(
    item: Any,
    *,
    stage_name: str,
    target: str,
    raw_target: str,
    bundle_target_schedules: Mapping[str, Callable[..., Any] | str] = (),
    bundle_schedule_factory: Callable[..., Any] | None = None,
) -> tuple[Any, StageSpec | None]:
    """Resolve ``item`` (or :class:`StageSpec`) for ``target``."""
    spec = item if isinstance(item, StageSpec) else None
    obj = spec.kernel if spec is not None else item

    # Priority: per-stage schedules[target] > per-stage schedule_factory
    # > per-stage preset > bundle target_schedules[target] > bundle schedule_factory.
    builder: Callable[..., Any] | str | None = None
    if spec is not None:
        if target in spec.schedules:
            builder = spec.schedules[target]
        elif spec.schedule_factory is not None:
            builder = spec.schedule_factory
        elif spec.preset is not None:
            builder = spec.preset
    if builder is None:
        if target in bundle_target_schedules:
            builder = bundle_target_schedules[target]
        elif bundle_schedule_factory is not None:
            builder = bundle_schedule_factory

    if builder is not None:
        obj = _invoke_schedule_builder(
            builder,
            obj,
            target=target,
            raw_target=raw_target,
            stage_name=stage_name,
        )
    return obj, spec


def _compile_single_non_c_stage(
    stage_name: str,
    obj: Any,
    *,
    target: str,
    raw_target: str,
    spec: StageSpec | None,
    queue: Any,
    device: int,
    compile_options: Mapping[str, Any],
    diagnostics: Any,
) -> tuple[Any, tuple[str, ...]]:
    """Compile one stage for ``"opencl"``, ``"cuda"``, or ``"wasm"``."""
    cls_name = type(obj).__name__
    if cls_name == "StageKernel":
        obj = obj.kernel
        cls_name = type(obj).__name__

    opts = dict(compile_options)
    if spec is not None and spec.compile_options:
        opts.update(spec.compile_options)
    static_inputs = spec.static_inputs if spec is not None else ()
    checking_once = spec.checking_once if spec is not None else ()
    auto_check_once = spec.auto_check_once if spec is not None else False

    if target == "wasm":
        from loopty.backends.wasm import compile_wasm

        handle = compile_wasm(obj, **opts)
        return handle, ("ISL-decided", "wasm-compiled")

    if target == "cuda":
        from loopty.backends.cuda import compiled as compile_cuda
        from loopty.schedule import Schedule

        if cls_name == "Schedule":
            sched = obj if obj.target == "cuda" else obj.retarget(raw_target)
        elif cls_name == "Kernel":
            sched = Schedule(obj, target=raw_target)
        else:
            raise TypeError(
                f"StageBundle stage {stage_name!r} ({cls_name}) does not support "
                f"target={target!r}"
            )
        handle = compile_cuda(sched, device=device, diagnostics=diagnostics, **opts)
        return handle, ("ISL-decided", "cuda-compiled")

    if target == "opencl":
        if queue is None:
            raise RuntimeError(
                f"StageBundle.compile(target='opencl') for stage {stage_name!r} "
                "requires a pyopencl CommandQueue or Context (pass queue=...)"
            )
        from loopty.schedule import Schedule

        if cls_name == "Schedule":
            sched = obj if obj.target == "opencl" else obj.retarget("opencl")
        elif cls_name == "Kernel":
            sched = Schedule(obj, target="opencl")
        else:
            raise TypeError(
                f"StageBundle stage {stage_name!r} ({cls_name}) does not support "
                f"target={target!r}"
            )
        handle = sched.compile(
            queue,
            static_inputs=static_inputs,
            checking_once=checking_once,
            auto_check_once=auto_check_once,
            diagnostics=diagnostics,
            **opts,
        )
        return handle, ("ISL-decided", "opencl-compiled")

    raise ValueError(f"Unexpected non-C target {target!r}")


def _compile_non_c_stage_bundle(
    bundle: Any,
    *,
    target: str,
    raw_target: str,
    queue: Any,
    device: int,
    target_tol: float | None,
    precision_budget: Any,
    check_cancellation: bool | None,
    diagnostics: Any,
    compile_options: Mapping[str, Any],
) -> Any:
    """Compile a ``StageBundle`` for ``"opencl"``, ``"cuda"``, or ``"wasm"``."""
    from loopty.backends.stage_bundle import CompiledStageBundle
    from loopty.diagnostics import build_kernel_diagnostics, resolve_diagnostics

    t0 = time.perf_counter()
    if bundle._external_modules:
        raise ValueError(
            f"StageBundle {bundle.name!r} contains AOTExternalCModule entries "
            f"and cannot target {target!r} (only target='c')"
        )

    eff_budget = (
        precision_budget if precision_budget is not None else bundle._precision_budget
    )
    eff_tol = target_tol if target_tol is not None else bundle._target_tol
    prec_report: Any = None
    if eff_budget is not None or eff_tol is not None:
        from loopty.verify.precision.budget import propagate_precision_budget

        prec_report = propagate_precision_budget(
            bundle, eff_budget, target_tol=eff_tol, name=bundle.name
        )

    eff_check_cancel = (
        bundle._check_cancellation
        if check_cancellation is None
        else bool(check_cancellation)
    )
    lint_report: Any = None
    if eff_check_cancel:
        from loopty.verify.numeric_lint import lint_numerics as _lint_numerics

        lint_report = _lint_numerics(bundle, strict=True)

    eff_diag = resolve_diagnostics(
        bundle._diagnostics if diagnostics is None else diagnostics
    )

    handles: dict[str, Any] = {}
    evidence_map: dict[str, tuple[str, ...]] = {}
    seen_names: set[str] = set()

    for idx, (explicit_name, raw_item) in enumerate(bundle._raw_items):
        base = raw_item.kernel if isinstance(raw_item, StageSpec) else raw_item
        if type(base).__name__ == "ForeignFunc":
            raise ValueError(
                f"StageBundle {bundle.name!r} contains ForeignFunc "
                f"{getattr(base, 'name', explicit_name)!r} which is only supported "
                "on target='c'"
            )
        if explicit_name is not None:
            ename = explicit_name
        else:
            inferred = (
                getattr(base, "__name__", None)
                or getattr(getattr(base, "kernel", None), "name", None)
                or getattr(getattr(base, "_term", None), "name", None)
                or getattr(getattr(base, "term", None), "name", None)
                or getattr(base, "name", None)
                or f"stage_{idx}"
            )
            ename = str(inferred)
        if ename in seen_names:
            raise ValueError(
                f"Duplicate stage export name {ename!r} in StageBundle "
                f"{bundle.name!r}; pass explicit unique names via a dict"
            )
        seen_names.add(ename)

        resolved_obj, spec = _apply_target_schedule_to_stage(
            raw_item,
            stage_name=ename,
            target=target,
            raw_target=raw_target,
            bundle_target_schedules=bundle._target_schedules,
            bundle_schedule_factory=bundle._schedule_factory,
        )
        handle, ev = _compile_single_non_c_stage(
            ename,
            resolved_obj,
            target=target,
            raw_target=raw_target,
            spec=spec,
            queue=queue,
            device=device,
            compile_options=compile_options,
            diagnostics=eff_diag,
        )
        handles[ename] = handle
        evidence_map[ename] = ev

    primary_name = bundle._primary_override
    if primary_name is None and len(handles) == 1:
        primary_name = next(iter(handles))

    compile_ms = (time.perf_counter() - t0) * 1000.0
    bundle_diag = build_kernel_diagnostics(
        kernel_name=bundle.name,
        backend=f"stage_bundle:{target}",
        compiler=target,
        compile_flags=(),
        compile_time_ms=compile_ms,
        config=eff_diag,
        evidence=evidence_map,
        precision_floor=(
            float(prec_report.worst_error_bound) if prec_report is not None else None
        ),
        numeric_lint_count=(
            len(lint_report.findings) if lint_report is not None else None
        ),
    )
    return CompiledStageBundle(
        name=bundle.name,
        shared=None,
        c_source="",
        handles=handles,
        primary_name=primary_name,
        arena_bytes=None,
        compile_time_ms=compile_ms,
        cc_invocations=0,
        inner_contract_reports={},
        evidence=evidence_map,
        prepared_entries=(),
        precision_report=prec_report,
        numeric_lint_report=lint_report,
        diagnostics=bundle_diag,
        target=target,
    )


class _StageBundleTargetCache:
    """Thread-safe bounded LRU cache for ``StageBundle.for_target(...)``."""

    def __init__(self, max_entries: int = 64) -> None:
        if max_entries < 1:
            raise ValueError(f"max_cache_entries must be >= 1, got {max_entries!r}")
        self._max_entries = int(max_entries)
        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._inflight: dict[tuple[Any, ...], threading.Event] = {}
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get_or_build(
        self,
        key: tuple[Any, ...],
        builder: Callable[[], Any],
    ) -> Any:
        while True:
            with self._lock:
                hit = self._cache.get(key)
                if hit is not None:
                    self._cache.move_to_end(key)
                    self._hits += 1
                    return hit
                wait_ev = self._inflight.get(key)
                if wait_ev is None:
                    wait_ev = threading.Event()
                    self._inflight[key] = wait_ev
                    self._misses += 1
                    break
            wait_ev.wait()

        try:
            built = builder()
            with self._lock:
                self._cache[key] = built
                self._cache.move_to_end(key)
                while len(self._cache) > self._max_entries:
                    self._cache.popitem(last=False)
                    self._evictions += 1
            return built
        finally:
            with self._lock:
                ev = self._inflight.pop(key, None)
                if ev is not None:
                    ev.set()

    def clear(self, *, reset_stats: bool = False) -> int:
        with self._lock:
            n = len(self._cache)
            self._cache.clear()
            if reset_stats:
                self._hits = 0
                self._misses = 0
                self._evictions = 0
            return n

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "cache_size": len(self._cache),
                "max_cache_entries": self._max_entries,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }
