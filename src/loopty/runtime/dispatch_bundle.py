# SPDX-License-Identifier: MIT
"""Unified multi-target ``CallPlan``-backed dispatcher (:class:`DispatchBundle`).

Replaces ad-hoc downstream compile-cache, locking, dtype-specialization, and
wrapper boilerplate with one thread-safe, zero-leak dispatcher across Loopty's
execution targets (``"c"``, ``"opencl"``, ``"cuda"``, ``"wasm"``):

- Lazy specialization on ``(dtype, *const_args)`` with a bounded thread-safe
  LRU cache and per-key compile deduplication (concurrent cold callers compile
  each specialization once).
- **Zero strong references to user arrays** anywhere in the dispatcher or its
  caches (bound arrays live solely on the returned :class:`BoundDispatchCall`
  handle and are garbage-collected as soon as the caller drops that handle).
- Unified :class:`~loopty.backends.call_plan.CallPlan` validation (shapes,
  dtypes, writability, and written-buffer address-overlap detection) across
  every target.
- Optional :meth:`DispatchBundle.bind` reusable handle delegating directly to
  native :class:`~loopty.backends.call_plan.BoundCallPlan` zero-allocation
  fast-paths when available.

Design invariants:
- **Zero eager heavy imports** (``numpy``, ``loopy``, ``islpy``, ``pyopencl``
  are loaded lazily only when needed).
- **Strict downward layering** (``loopty.runtime`` may import ``ir``,
  ``verify``, ``backends``, ``schedule``, ``derive``, ``pipeline``; never
  ``perf``, ``stdlib``, ``cli``, etc.).
"""

from __future__ import annotations

import inspect
import threading
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

from loopty.runtime._dispatch_helpers import (
    SUPPORTED_DISPATCH_TARGETS,
    BoundDispatchCall,
    _CompiledEntry,
    _dtype_cache_token,
    _freeze_const_value,
    _normalize_target,
    _queue_cache_token,
    _UnifiedTargetGuard,
)

__all__ = [
    "BoundDispatchCall",
    "DispatchBundle",
    "SUPPORTED_DISPATCH_TARGETS",
]


class DispatchBundle:
    """Unified multi-target ``CallPlan``-backed lazy specializing dispatcher.

    Supports ``"c"``, ``"opencl"``, ``"cuda"``, and ``"wasm"`` targets with
    configurable ``schedule_factory`` and ``fallback_order``, bounded
    thread-safe LRU specialization caching on ``(dtype, *const_args)``,
    uniform ``CallPlan`` validation, zero strong array retention, and
    reusable :meth:`bind` fast-path handles.
    """

    def __init__(
        self,
        kernel_or_stage: Any,
        *,
        targets: Sequence[str] = ("c", "opencl", "cuda", "wasm"),
        schedule_factory: Callable[..., Any] | None = None,
        fallback_order: Sequence[str] = ("c",),
        max_cache_entries: int = 64,
        compile_options: Mapping[str, Any] | None = None,
        preset: Any = None,
        verify_readback: bool | Literal["strict"] = False,
        static_inputs: Any = (),
        checking_once: Any = (),
        auto_check_once: bool = False,
        stage_name: str | None = None,
        name: str | None = None,
    ) -> None:
        if not targets:
            raise ValueError("DispatchBundle requires at least one target")
        norm_targets = tuple(dict.fromkeys(_normalize_target(t) for t in targets))
        norm_fallback = tuple(
            dict.fromkeys(_normalize_target(t) for t in fallback_order)
        )
        if max_cache_entries < 1:
            raise ValueError(
                f"max_cache_entries must be >= 1, got {max_cache_entries!r}"
            )

        self._source = kernel_or_stage
        self.targets: tuple[str, ...] = norm_targets
        self.fallback_order: tuple[str, ...] = norm_fallback
        self._schedule_factory = schedule_factory
        self._max_cache_entries = int(max_cache_entries)
        self._compile_options: dict[str, Any] = dict(compile_options or {})
        self._preset = preset
        self._verify_readback = verify_readback
        self._static_inputs = static_inputs
        self._checking_once = checking_once
        self._auto_check_once = bool(auto_check_once)
        self._stage_name = stage_name

        self.name: str = (
            name
            or getattr(kernel_or_stage, "__name__", None)
            or getattr(kernel_or_stage, "name", None)
            or getattr(getattr(kernel_or_stage, "_term", None), "name", None)
            or "dispatch_bundle"
        )

        self._lock = threading.RLock()
        self._cache: OrderedDict[tuple[Any, ...], _CompiledEntry] = OrderedDict()
        self._inflight: dict[tuple[Any, ...], threading.Event] = {}

        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._calls = 0
        self._compilations = 0
        self._fallbacks = 0

    def _underlying_kernel(self) -> Any:
        src = self._source
        return src.kernel if type(src).__name__ == "StageKernel" else src

    def _param_info(
        self,
    ) -> tuple[tuple[str, ...], tuple[Any, ...], dict[str, Any], dict[str, Any]]:
        knl = self._underlying_kernel()
        origin = getattr(knl, "_origin", None) or knl
        type_params = tuple(getattr(origin, "type_params", ()) or ())
        const_params = dict(getattr(origin, "const_params", {}) or {})
        fn = getattr(knl, "fn", None)
        if fn is not None:
            param_names = tuple(inspect.signature(fn).parameters.keys())
        elif hasattr(knl, "_term") and knl._term is not None:
            param_names = tuple(knl._term.param_names)
        elif hasattr(knl, "term"):
            try:
                param_names = tuple(knl.term.param_names)
            except Exception:  # noqa: BLE001
                param_names = ()
        else:
            param_names = ()

        param_dtypes: dict[str, Any] = {}
        if type_params and hasattr(origin, "_raw_annotations"):
            from loopty.ir.specialize import _dtype_in_annotation

            for pname, ann in origin._raw_annotations.items():
                if pname == "return":
                    continue
                dt = _dtype_in_annotation(ann)
                if dt is not None:
                    param_dtypes[pname] = dt
        return param_names, type_params, const_params, param_dtypes

    def _extract_specialization(
        self,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
        *,
        explicit_dtype: Any,
        explicit_consts: Sequence[Any] | Mapping[str, Any],
    ) -> tuple[
        dict[str, Any],
        dict[str, Any],
        tuple[tuple[str, str], ...],
        tuple[tuple[str, Any], ...],
        tuple[Any, ...],
        dict[str, Any],
        frozenset[str],
    ]:
        param_names, type_params, const_params, param_dtypes = self._param_info()
        const_names = frozenset(const_params.keys())

        supplied: dict[str, Any] = {
            param_names[idx]: val
            for idx, val in enumerate(args)
            if idx < len(param_names)
        }
        supplied.update(kwargs)

        const_bindings: dict[str, Any] = {}
        if isinstance(explicit_consts, Mapping):
            for k, v in explicit_consts.items():
                const_bindings[str(k)] = _freeze_const_value(v)
        elif explicit_consts:
            ordered_consts = list(const_params.keys())
            for idx, v in enumerate(explicit_consts):
                key = (
                    ordered_consts[idx]
                    if idx < len(ordered_consts)
                    else f"const_{idx}"
                )
                const_bindings[key] = _freeze_const_value(v)

        for cname, (_spec, default) in const_params.items():
            if cname in const_bindings:
                continue
            if cname in supplied:
                const_bindings[cname] = _freeze_const_value(supplied[cname])
            elif default is not inspect.Parameter.empty:
                const_bindings[cname] = _freeze_const_value(default)

        type_bindings: dict[str, Any] = {}
        if type_params:
            if explicit_dtype is not None:
                if isinstance(explicit_dtype, Mapping):
                    for dt in type_params:
                        if dt in explicit_dtype:
                            type_bindings[dt.name] = dt.check(explicit_dtype[dt])
                        elif dt.name in explicit_dtype:
                            type_bindings[dt.name] = dt.check(explicit_dtype[dt.name])
                else:
                    for dt in type_params:
                        type_bindings[dt.name] = dt.check(explicit_dtype)
            missing_types = tuple(
                dt for dt in type_params if dt.name not in type_bindings
            )
            if missing_types:
                from loopty.ir.specialize import infer_type_bindings

                for dt, val in infer_type_bindings(
                    missing_types, param_dtypes, supplied
                ).items():
                    type_bindings[dt.name] = val
        elif explicit_dtype is not None:
            tok = _dtype_cache_token(explicit_dtype)
            if tok is not None:
                type_bindings["dtype"] = tok
        elif (
            callable(self._source)
            and not hasattr(self._source, "term")
            and type(self._source).__name__
            not in ("StageBundle", "StageKernel", "Schedule", "LIRSchedule")
        ):
            for val in (*args, *kwargs.values()):
                if hasattr(val, "dtype") and hasattr(val, "shape"):
                    tok = _dtype_cache_token(val.dtype)
                    if tok is not None:
                        type_bindings["dtype"] = tok
                    break

        dtype_key = tuple(
            sorted(
                (k, _dtype_cache_token(v) or "none")
                for k, v in type_bindings.items()
            )
        )
        const_key = tuple(
            sorted((k, _freeze_const_value(v)) for k, v in const_bindings.items())
        )

        if const_names and param_names:
            rt_args = tuple(
                val
                for idx, val in enumerate(args)
                if not (idx < len(param_names) and param_names[idx] in const_names)
            )
            rt_kwargs = {k: v for k, v in kwargs.items() if k not in const_names}
        else:
            rt_args = args
            rt_kwargs = dict(kwargs)

        return (
            type_bindings,
            const_bindings,
            dtype_key,
            const_key,
            rt_args,
            rt_kwargs,
            const_names,
        )

    def _build_specialized_object(
        self,
        type_bindings: Mapping[str, Any],
        const_bindings: Mapping[str, Any],
    ) -> Any:
        src = self._source
        cls_name = type(src).__name__
        if hasattr(src, "specialize") and (
            getattr(src, "is_generic", False)
            or getattr(getattr(src, "kernel", None), "is_generic", False)
        ):
            combined = {**type_bindings, **const_bindings}
            return src.specialize(**combined) if combined else src

        if (
            callable(src)
            and cls_name
            not in ("Kernel", "Schedule", "LIRSchedule", "StageBundle", "StageKernel")
            and not hasattr(src, "term")
        ):
            dt_val = next(iter(type_bindings.values()), None)
            c_vals = tuple(v for _k, v in sorted(const_bindings.items()))
            return src(dt_val, *c_vals)
        return src

    def _apply_schedule_factory(
        self,
        obj: Any,
        target: str,
        type_bindings: Mapping[str, Any],
        const_bindings: Mapping[str, Any],
    ) -> Any:
        if self._schedule_factory is None:
            return obj
        sig = inspect.signature(self._schedule_factory)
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
        if not has_varargs and n_pos == 1:
            if type(obj).__name__ == "Kernel" and not getattr(
                obj, "non_polyhedral", False
            ):
                from loopty.schedule import Schedule

                sched_target = "c" if target == "wasm" else target
                return self._schedule_factory(Schedule(obj, target=sched_target))
            return self._schedule_factory(obj)
        if not has_varargs and n_pos == 2:
            return self._schedule_factory(obj, target)
        dt_val = next(iter(type_bindings.values()), None)
        if not has_varargs and n_pos == 3:
            return self._schedule_factory(obj, target, dt_val)
        return self._schedule_factory(obj, target, dt_val, dict(const_bindings))

    def _compile_for_target(
        self, obj: Any, *, target: str, queue: Any
    ) -> tuple[Any, Any]:
        cls_name = type(obj).__name__
        opts = dict(self._compile_options)

        if cls_name == "StageBundle":
            if target != "c":
                raise RuntimeError(
                    f"StageBundle {obj.name!r} compiles only for target 'c', "
                    f"not {target!r}"
                )
            compiled_bundle = obj.compile(**opts)
            if self._stage_name is not None:
                return compiled_bundle[self._stage_name], None
            return compiled_bundle, None

        if cls_name == "StageKernel":
            if target == "c":
                return obj.compile(**opts), None
            obj = obj.kernel
            cls_name = type(obj).__name__

        if cls_name == "LIRSchedule":
            if target != "c":
                raise RuntimeError(f"LIRSchedule supports target 'c', not {target!r}")
            return obj.compile(target="c", **opts), None

        term = getattr(obj, "_term", None)
        if term is None and hasattr(obj, "term"):
            try:
                term = obj.term
            except Exception:  # noqa: BLE001
                term = None

        if target == "wasm":
            from loopty.backends.wasm import compile_wasm

            return compile_wasm(obj, **opts), term

        if target == "cuda":
            from loopty.backends.cuda import compiled as compile_cuda
            from loopty.schedule import Schedule

            sched = obj if cls_name == "Schedule" else Schedule(obj, target="cuda")
            if getattr(sched, "_target", "cuda") != "cuda":
                sched = sched.retarget("cuda")
            return compile_cuda(sched, **opts), getattr(sched, "_term", term)

        if target == "opencl":
            if queue is None:
                raise RuntimeError(
                    "OpenCL target requires a pyopencl CommandQueue or Context "
                    "(pass queue=...)"
                )
            from loopty.schedule import Schedule

            sched = obj if cls_name == "Schedule" else Schedule(obj, target="opencl")
            if getattr(sched, "_target", "opencl") != "opencl":
                sched = sched.retarget("opencl")
            return (
                sched.compile(
                    queue,
                    preset=self._preset,
                    static_inputs=self._static_inputs,
                    checking_once=self._checking_once,
                    auto_check_once=self._auto_check_once,
                    **opts,
                ),
                getattr(sched, "_term", term),
            )

        if cls_name == "Schedule":
            return (
                obj.compile(
                    "c",
                    preset=self._preset,
                    verify_readback=self._verify_readback,
                    static_inputs=self._static_inputs,
                    checking_once=self._checking_once,
                    auto_check_once=self._auto_check_once,
                    **opts,
                ),
                getattr(obj, "_term", term),
            )

        if cls_name == "Kernel":
            if getattr(obj, "non_polyhedral", False):
                from loopty.backends.c_cache import compile_lir_c_cached

                return (
                    compile_lir_c_cached(
                        obj,
                        verify_readback=self._verify_readback,
                        static_inputs=self._static_inputs,
                        checking_once=self._checking_once,
                        auto_check_once=self._auto_check_once,
                        **opts,
                    ),
                    term,
                )
            from loopty.schedule import Schedule

            sched = Schedule(obj, target="c")
            return (
                sched.compile(
                    "c",
                    preset=self._preset,
                    verify_readback=self._verify_readback,
                    static_inputs=self._static_inputs,
                    checking_once=self._checking_once,
                    auto_check_once=self._auto_check_once,
                    **opts,
                ),
                getattr(sched, "_term", term),
            )

        if callable(obj):
            return obj, term
        raise TypeError(
            f"DispatchBundle cannot compile {cls_name!r} for target {target!r}"
        )

    def _candidate_targets(
        self,
        explicit_target: str | None,
        *,
        queue: Any,
        allow_fallback: bool,
    ) -> list[str]:
        if explicit_target is not None:
            norm = _normalize_target(explicit_target)
            if norm not in self.targets:
                raise ValueError(
                    f"Target {norm!r} is not enabled on DispatchBundle "
                    f"{self.name!r} (enabled: {self.targets!r})"
                )
            order = [norm]
            if allow_fallback:
                for fb in self.fallback_order:
                    if fb in self.targets and fb not in order:
                        order.append(fb)
            return order

        order: list[str] = []
        if queue is not None and "opencl" in self.targets:
            order.append("opencl")
        for fb in self.fallback_order:
            if fb in self.targets and fb not in order:
                order.append(fb)
        for t in self.targets:
            if t not in order:
                order.append(t)
        return order

    def _get_or_compile(
        self,
        *,
        explicit_target: str | None,
        queue: Any,
        allow_fallback: bool,
        type_bindings: Mapping[str, Any],
        const_bindings: Mapping[str, Any],
        dtype_key: tuple[tuple[str, str], ...],
        const_key: tuple[tuple[str, Any], ...],
        const_names: frozenset[str],
    ) -> _CompiledEntry:
        candidates = self._candidate_targets(
            explicit_target, queue=queue, allow_fallback=allow_fallback
        )
        primary_target = candidates[0]
        q_tok = _queue_cache_token(queue) if primary_target == "opencl" else None
        cache_key = (primary_target, dtype_key, const_key, q_tok)

        while True:
            with self._lock:
                entry = self._cache.get(cache_key)
                if entry is not None:
                    self._cache.move_to_end(cache_key)
                    self._hits += 1
                    return entry
                wait_ev = self._inflight.get(cache_key)
                if wait_ev is None:
                    wait_ev = threading.Event()
                    self._inflight[cache_key] = wait_ev
                    self._misses += 1
                    break
            wait_ev.wait()

        try:
            compiled: Any = None
            term: Any = None
            chosen_target = primary_target
            used_fallback = False

            specialized = self._build_specialized_object(type_bindings, const_bindings)
            for idx, cand in enumerate(candidates):
                try:
                    scheduled = self._apply_schedule_factory(
                        specialized, cand, type_bindings, const_bindings
                    )
                    compiled, term = self._compile_for_target(
                        scheduled,
                        target=cand,
                        queue=queue if cand == "opencl" else None,
                    )
                    chosen_target = cand
                    used_fallback = idx > 0
                    break
                except Exception:  # noqa: BLE001
                    if idx + 1 >= len(candidates):
                        raise

            has_native_cp = getattr(compiled, "_call_plan", None) is not None or type(
                compiled
            ).__name__ in ("Compiled", "CompiledStageBundle")
            guard = (
                None
                if has_native_cp
                else _UnifiedTargetGuard(
                    self.name, term=term, max_layout_entries=self._max_cache_entries
                )
            )
            built_entry = _CompiledEntry(
                target=chosen_target,
                dtype_key=dtype_key,
                const_key=const_key,
                compiled=compiled,
                const_param_names=const_names,
                guard=guard,
                has_native_call_plan=has_native_cp,
                used_fallback=used_fallback,
            )

            with self._lock:
                self._compilations += 1
                if used_fallback:
                    self._fallbacks += 1
                self._cache[cache_key] = built_entry
                self._cache.move_to_end(cache_key)
                while len(self._cache) > self._max_cache_entries:
                    self._cache.popitem(last=False)
                    self._evictions += 1
            return built_entry
        finally:
            with self._lock:
                ev = self._inflight.pop(cache_key, None)
                if ev is not None:
                    ev.set()

    def resolve(
        self,
        *,
        target: str | None = None,
        queue: Any = None,
        dtype: Any = None,
        const_args: Sequence[Any] | Mapping[str, Any] = (),
        allow_fallback: bool | None = None,
    ) -> Any:
        """Compile or fetch cached specialization for ``(target, dtype, consts)``."""
        eff_fb = (target is None) if allow_fallback is None else bool(allow_fallback)
        tb, cb, dk, ck, _ra, _rk, cnames = self._extract_specialization(
            (), {}, explicit_dtype=dtype, explicit_consts=const_args
        )
        return self._get_or_compile(
            explicit_target=target,
            queue=queue,
            allow_fallback=eff_fb,
            type_bindings=tb,
            const_bindings=cb,
            dtype_key=dk,
            const_key=ck,
            const_names=cnames,
        ).compiled

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        target = kwargs.pop("target", None)
        queue = kwargs.pop("queue", None)
        explicit_dtype = kwargs.pop("dtype", None)
        explicit_consts = kwargs.pop("const_args", ())
        allow_fb = kwargs.pop("allow_fallback", None)
        eff_fb = (target is None) if allow_fb is None else bool(allow_fb)

        tb, cb, dk, ck, rt_args, rt_kwargs, cnames = self._extract_specialization(
            args, kwargs, explicit_dtype=explicit_dtype, explicit_consts=explicit_consts
        )
        entry = self._get_or_compile(
            explicit_target=target,
            queue=queue,
            allow_fallback=eff_fb,
            type_bindings=tb,
            const_bindings=cb,
            dtype_key=dk,
            const_key=ck,
            const_names=cnames,
        )
        if entry.guard is not None:
            entry.guard.validate(rt_args, rt_kwargs)
        res = entry.compiled(*rt_args, **rt_kwargs)
        with self._lock:
            self._calls += 1
        return res

    def bind(self, *args: Any, **kwargs: Any) -> BoundDispatchCall:
        """Bind runtime buffers into a reusable zero-allocation fast-path handle."""
        target = kwargs.pop("target", None)
        queue = kwargs.pop("queue", None)
        explicit_dtype = kwargs.pop("dtype", None)
        explicit_consts = kwargs.pop("const_args", ())
        allow_fb = kwargs.pop("allow_fallback", None)
        eff_fb = (target is None) if allow_fb is None else bool(allow_fb)

        tb, cb, dk, ck, rt_args, rt_kwargs, cnames = self._extract_specialization(
            args, kwargs, explicit_dtype=explicit_dtype, explicit_consts=explicit_consts
        )
        entry = self._get_or_compile(
            explicit_target=target,
            queue=queue,
            allow_fallback=eff_fb,
            type_bindings=tb,
            const_bindings=cb,
            dtype_key=dk,
            const_key=ck,
            const_names=cnames,
        )
        param_names, _, _, _ = self._param_info()
        rt_param_names = tuple(p for p in param_names if p not in cnames)

        bind_fn = getattr(entry.compiled, "bind", None)
        if callable(bind_fn):
            return BoundDispatchCall(
                entry,
                native_bound=bind_fn(*rt_args, **rt_kwargs),
                param_names=rt_param_names,
            )

        if entry.guard is not None:
            entry.guard.validate(rt_args, rt_kwargs)
        return BoundDispatchCall(
            entry,
            bound_args=rt_args,
            bound_kwargs=rt_kwargs,
            param_names=rt_param_names,
        )

    def clear_cache(self, *, reset_stats: bool = False) -> int:
        """Clear all cached specialized compilations; return number cleared."""
        with self._lock:
            n = len(self._cache)
            self._cache.clear()
            if reset_stats:
                self._hits = 0
                self._misses = 0
                self._evictions = 0
                self._calls = 0
                self._compilations = 0
                self._fallbacks = 0
            return n

    def stats(self) -> dict[str, Any]:
        """Return thread-safe cache & dispatch statistics (zero array refs)."""
        with self._lock:
            cached_entries = [
                {
                    "target": entry.target,
                    "dtype": dict(entry.dtype_key),
                    "const_args": dict(entry.const_key),
                    "has_native_call_plan": entry.has_native_call_plan,
                    "used_fallback": entry.used_fallback,
                }
                for entry in self._cache.values()
            ]
            return {
                "name": self.name,
                "targets": self.targets,
                "fallback_order": self.fallback_order,
                "cache_size": len(self._cache),
                "max_cache_entries": self._max_cache_entries,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
                "calls": self._calls,
                "compilations": self._compilations,
                "fallbacks": self._fallbacks,
                "cached_entries": cached_entries,
            }

    def __repr__(self) -> str:
        with self._lock:
            sz = len(self._cache)
        return (
            f"DispatchBundle(name={self.name!r}, targets={self.targets!r}, "
            f"cached={sz}/{self._max_cache_entries})"
        )
