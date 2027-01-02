"""Auto-dispatching compiled callable for generic ``DType`` / ``Const`` schedules."""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Mapping
from typing import Any

import numpy as np

from loopty.backends.compiled.adaptive import AdaptiveCompiled
from loopty.backends.compiled.core import Compiled
from loopty.backends.compiled.types import (
    Rows,
    _bind_positional_args,
    _build_compiled_signature,
    _dedup_events,
    _normalize_checking_once,
    _normalize_wait_for,
    _positional_names,
    _resolve_opencl_binding,
    on_a_device,
)


class PolymorphicCompiled:
    """Auto-dispatching compiled callable for generic ``DType`` / ``Const`` schedu..."""

    def __init__(
        self,
        schedule: Any,
        ctx_or_queue: Any = None,
        *,
        _once: tuple[str, ...] = (),
        _once_all: bool = False,
        _static_inputs: tuple[str, ...] = (),
        _auto_once: bool = False,
        _waivers: Mapping[str, str] | None = None,
    ) -> None:
        from loopty.verify.decided import held_waivers

        # A specialization is built when it is first called.
        sched_waivers = getattr(schedule, "_waivers", None) or {}
        self._waivers = (
            {**held_waivers(), **sched_waivers} if _waivers is None else _waivers
        )
        self._schedule = schedule
        self._source = schedule._source
        self._target = schedule.target
        self._ctx_or_queue = ctx_or_queue
        self._once = tuple(_once)
        self._once_all = bool(_once_all)
        self._static_inputs = tuple(_static_inputs)
        self._auto_once = bool(_auto_once)
        self._pos_names = _positional_names(schedule._source)
        self._cache: OrderedDict[tuple[Any, ...], Compiled] = OrderedDict()
        self._cache_max: int = 256
        self._lock = threading.RLock()
        self._tls = threading.local()
        if self._target == "opencl":
            if ctx_or_queue is None:
                raise TypeError(
                    f"{schedule!r} runs on an OpenCL device, and a compiled "
                    "call needs a context or queue: compiled(queue) or "
                    "compiled(context), with a pyopencl.CommandQueue or "
                    "pyopencl.Context"
                )
            bound_queue, context, device = _resolve_opencl_binding(ctx_or_queue)
            self._queue = bound_queue
            self._context = context
            self._device = device
        else:
            if ctx_or_queue is not None:
                raise TypeError(
                    f"{schedule!r} is a C schedule and runs on the host, "
                    "where no queue is needed: compiled(). Retarget it to run on "
                    "the queue's device: schedule.retarget('opencl').compiled(queue)"
                )
            self._queue = None
            self._context = None
            self._device = None

    @property
    def last_event(self) -> Any:
        """The OpenCL event of the calling thread's last launch (``None`` on C)."""
        return getattr(self._tls, "last_event", None)

    @last_event.setter
    def last_event(self, value: Any) -> None:
        self._tls.last_event = value

    @property
    def queue(self) -> Any:
        return self._queue

    @property
    def context(self) -> Any:
        return self._context

    @property
    def target(self) -> str:
        return self._target

    def _representative_compiled(self) -> Compiled | AdaptiveCompiled | None:
        """Return a representative concrete compiled variant if available."""
        import inspect

        with self._lock:
            if self._cache:
                return next(reversed(self._cache.values()))
        type_bindings: dict[Any, Any] = {}
        for dt in self._source.unbound_type_params:
            if dt.default is None:
                return None
            type_bindings[dt] = dt.default
        const_vals: dict[str, Any] = {}
        for cname, (_spec, default) in self._source.unbound_const_params.items():
            if default is inspect.Parameter.empty:
                return None
            const_vals[cname] = default
        return self._get_compiled(type_bindings, const_vals)

    def _require_representative(self, attr: str) -> Compiled | AdaptiveCompiled:
        rep = self._representative_compiled()
        if rep is None:
            raise TypeError(
                f"{self!r} has unbound DType/Const parameters with no default; "
                f"call .specialize(...) or run it once before accessing {attr}"
            )
        return rep

    @property
    def dtypes(self) -> dict[str, np.dtype]:
        """Array parameter dtypes of the active/default specialization."""
        return self._require_representative(".dtypes").dtypes

    @property
    def offsets_dtypes(self) -> dict[str, np.dtype]:
        """Ragged offsets dtypes of the active/default specialization."""
        return self._require_representative(".offsets_dtypes").offsets_dtypes

    @property
    def basis(self) -> Any:
        """What the active/default specialization rests on that is not proved."""
        return self._require_representative(".basis").basis

    @property
    def contract(self) -> tuple[str, ...]:
        """Argument contract lines of the active/default specialization."""
        return self._require_representative(".contract").contract

    def facts(self) -> list[Any]:
        """Argument contract ledger facts of the active/default specialization."""
        return self._require_representative(".facts()").facts()

    def __repr__(self) -> str:
        if self._device is not None:
            where = f"on {self._device.name.strip()}"
        elif self._context is not None:
            where = "on OpenCL"
        else:
            where = "on the host"
        if self._once_all:
            checking = ", checking all once per buffer"
        else:
            once = sorted(self._once)
            checking = f", checking {', '.join(once)} once per buffer" if once else ""
        return f"<compiled {self._schedule!r} {where}{checking}>"

    @property
    def static_inputs(self) -> frozenset[str]:
        """Static / checking-once input names configured on this callable."""
        return frozenset(self._static_inputs) | frozenset(self._once)

    def checking_once(self, *names: str) -> PolymorphicCompiled:
        """Return a copy forwarding ``checking_once(*names)`` to specializations."""
        if not names:
            return PolymorphicCompiled(
                self._schedule,
                self._ctx_or_queue,
                _once=self._once,
                _once_all=True,
                _static_inputs=self._static_inputs,
                _auto_once=self._auto_once,
                _waivers=self._waivers,
            )
        merged = tuple(dict.fromkeys((*self._once, *names)))
        return PolymorphicCompiled(
            self._schedule,
            self._ctx_or_queue,
            _once=merged,
            _once_all=self._once_all,
            _static_inputs=self._static_inputs,
            _auto_once=self._auto_once,
            _waivers=self._waivers,
        )

    def with_static_inputs(self, *names: str) -> PolymorphicCompiled:
        """Return a copy forwarding ``static_inputs`` to specializations."""
        import inspect

        valid = set(inspect.signature(self._source.fn).parameters)
        unknown = [n for n in names if n not in valid]
        if unknown:
            raise ValueError(
                f"{unknown[0]!r} is not a parameter of {self._source.qualname}"
            )
        merged = tuple(dict.fromkeys((*self._static_inputs, *names)))
        return PolymorphicCompiled(
            self._schedule,
            self._ctx_or_queue,
            _once=self._once,
            _once_all=self._once_all,
            _static_inputs=merged,
            _auto_once=self._auto_once,
            _waivers=self._waivers,
        )

    def auto_checking_once(self) -> PolymorphicCompiled:
        """Return a copy auto-memoizing read-only checked inputs per buffer."""
        return PolymorphicCompiled(
            self._schedule,
            self._ctx_or_queue,
            _once=self._once,
            _once_all=self._once_all,
            _static_inputs=self._static_inputs,
            _auto_once=True,
            _waivers=self._waivers,
        )

    def _apply_policies(self, compiled: Any) -> Any:
        if self._once_all:
            compiled = compiled.checking_once()
        elif self._once:
            compiled = compiled.checking_once(*self._once)
        if self._auto_once:
            compiled = compiled.auto_checking_once()
        elif self._static_inputs:
            compiled = compiled.with_static_inputs(*self._static_inputs)
        return compiled

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> Compiled | PolymorphicCompiled:
        """Bind some or all ``DType`` / ``Const`` parameters and compile."""
        from loopty.verify.decided import under_waivers

        spec_sched = self._schedule.specialize(mapping, **bindings)
        with under_waivers(self._waivers):
            return self._apply_policies(spec_sched.compiled(self._ctx_or_queue))

    def _get_compiled(
        self, type_bindings: Mapping[Any, Any], const_values: Mapping[str, Any]
    ) -> Compiled:
        from loopty.verify.decided import under_waivers

        key = (
            tuple(sorted((dt.name, val) for dt, val in type_bindings.items())),
            tuple(sorted(const_values.items())),
        )
        with self._lock:
            found = self._cache.get(key)
            if found is not None:
                self._cache.move_to_end(key)
                return found
            spec_sched = self._schedule.specialize(type_bindings, **const_values)
            with under_waivers(self._waivers):
                compiled = self._apply_policies(
                    spec_sched.compiled(self._ctx_or_queue)
                )
            self._cache[key] = compiled
            self._cache.move_to_end(key)
            while len(self._cache) > self._cache_max:
                self._cache.popitem(last=False)
            return compiled

    def _prepare_dispatch(
        self,
        queue: Any,
        wait_for: Any,
        arguments: Mapping[str, Any],
    ) -> tuple[Compiled, dict[str, Any], list[Any]]:
        import inspect

        from loopty.ir.specialize import infer_type_bindings

        source = self._source
        unbound_consts = source.unbound_const_params
        unbound_types = source.unbound_type_params
        unbound_opt = getattr(source, "unbound_optional_array_params", {}) or {}

        call_args = dict(arguments)
        const_vals: dict[str, Any] = {}
        for cname, (spec, default) in unbound_consts.items():
            if cname in call_args:
                const_vals[cname] = spec.check(call_args.pop(cname), cname)
            elif default is not inspect.Parameter.empty:
                const_vals[cname] = default
            else:
                raise TypeError(
                    f"{source.qualname} requires Const argument {cname}"
                )
        for oname, (_ospec, odef) in unbound_opt.items():
            if oname in call_args:
                val = call_args[oname]
                if val is None:
                    call_args.pop(oname)
                    const_vals[oname] = None
                else:
                    const_vals[oname] = True
            elif odef is None:
                const_vals[oname] = None
            else:
                raise TypeError(
                    f"{source.qualname} requires optional array argument {oname} "
                    "(pass an array or None)"
                )

        param_dtypes = source._param_dtypes
        type_bindings = infer_type_bindings(unbound_types, param_dtypes, call_args)
        spec_compiled = self._get_compiled(type_bindings, const_vals)

        # Promote read-only integer array inputs when bound DType is floating/complex.
        # NEVER silently copy a written output array.
        launch_wait: list[Any] = _normalize_wait_for(wait_for)
        written = set(spec_compiled._lowering.results)
        q = None
        for pname, dt in param_dtypes.items():
            if pname in written or pname not in call_args or dt not in type_bindings:
                continue
            want = spec_compiled._plan.dtypes.get(pname)
            if want is None or want.kind not in ("f", "c"):
                continue
            val = call_args[pname]
            if isinstance(val, Rows):
                if np.dtype(val.values.dtype).kind in ("i", "u"):
                    if val.on_device:
                        if q is None:
                            q = spec_compiled._resolve_call_queue(queue, call_args)
                        promoted = val.values.astype(want, queue=q)
                        launch_wait.extend(getattr(promoted, "events", ()))
                        call_args[pname] = Rows(promoted, offsets=val.offsets)
                    else:
                        call_args[pname] = Rows(
                            np.asarray(val.values, dtype=want), offsets=val.offsets
                        )
            elif on_a_device(val):
                if np.dtype(val.dtype).kind in ("i", "u"):
                    if q is None:
                        q = spec_compiled._resolve_call_queue(queue, call_args)
                    promoted = val.astype(want, queue=q)
                    launch_wait.extend(getattr(promoted, "events", ()))
                    call_args[pname] = promoted
            elif isinstance(val, np.ndarray):
                if val.dtype.kind in ("i", "u"):
                    call_args[pname] = np.asarray(val, dtype=want)

        return spec_compiled, call_args, launch_wait

    @property
    def __signature__(self) -> Any:
        """Signature matching the underlying generic ``@kernel`` parameters."""
        return _build_compiled_signature(
            _positional_names(self._source),
            self._source,
            is_opencl=self._target == "opencl",
        )

    def __call__(
        self, /, *args: Any, queue: Any = None, wait_for: Any = None, **arguments: Any
    ) -> dict[str, Any]:
        if self._target != "opencl":
            names = _positional_names(self._source)
            if queue is not None and "queue" in names:
                if "queue" in arguments:
                    raise TypeError(
                        f"{self._source.qualname} got multiple values for "
                        "argument 'queue'"
                    )
                arguments["queue"] = queue
                queue = None
            if args:
                arguments = _bind_positional_args(
                    names, args, arguments, self._source.qualname
                )
        else:
            if len(args) > 2:
                raise TypeError(
                    f"{self._source.qualname} on OpenCL takes at most 2 positional "
                    f"arguments (queue, wait_for), got {len(args)}"
                )
            if len(args) >= 1:
                if queue is not None:
                    raise TypeError(
                        f"{self._source.qualname} got multiple values for "
                        "argument 'queue'"
                    )
                queue = args[0]
            if len(args) >= 2:
                if wait_for is not None:
                    raise TypeError(
                        f"{self._source.qualname} got multiple values for "
                        "argument 'wait_for'"
                    )
                wait_for = args[1]
        spec_compiled, call_args, launch_wait = self._prepare_dispatch(
            queue, wait_for, arguments
        )
        out = spec_compiled(
            queue=queue, wait_for=_dedup_events(launch_wait), **call_args
        )
        self.last_event = spec_compiled.last_event
        return out

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        checking_once: Any = (),
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Dispatch to the matching specialization and return its ``cl.Event``."""
        once_key = _normalize_checking_once(checking_once)
        if once_key != ():
            with self._lock:
                by_once = self.__dict__.get("_launch_once_cache")
                if by_once is None:
                    by_once = {}
                    self._launch_once_cache = by_once
                target = by_once.get(once_key)
                if target is None:
                    target = (
                        self.checking_once()
                        if once_key is True
                        else self.checking_once(*once_key)
                    )
                    by_once[once_key] = target
            event = target.launch(
                queue, *args, wait_for=wait_for, auto_events=auto_events, **kwargs
            )
            self.last_event = target.last_event
            return event
        arguments = _bind_positional_args(
            self._pos_names, args, kwargs, self._source.qualname
        )
        spec_compiled, call_args, launch_wait = self._prepare_dispatch(
            queue, wait_for, arguments
        )
        event = spec_compiled.launch(
            queue,
            wait_for=_dedup_events(launch_wait),
            auto_events=auto_events,
            **call_args,
        )
        self.last_event = event
        return event
