"""Compiled multi-phase runners for OpenCL, CUDA, and polymorphic LaunchPlans."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from loopty.ir.term import ArrType
from loopty.verify.decided import held_waivers, under_waivers

if TYPE_CHECKING:
    from .plan import LaunchPlan


class _CudaMultiPhaseCompiled:
    """Compiled multi-phase CUDA runner with pooled inter-phase device buffers."""

    def __init__(self, plan: LaunchPlan, device: Any = 0) -> None:
        schedule = plan._checked_schedule()
        if schedule.target != "cuda":
            raise TypeError(
                "CUDA multi-phase compilation requires a target='cuda' LaunchPlan"
            )
        device_ord = device if isinstance(device, int) else 0
        assert plan._phase_schedules is not None
        self._plan_obj = plan
        self._schedule = schedule
        self._term = schedule.term
        self._target = "cuda"
        self._device = device_ord
        self._promoted = plan._promoted_temps
        self._phases = tuple(
            ps.compiled(device_ord) for ps in plan._phase_schedules
        )
        self._pool: dict[tuple[str, tuple[int, ...], str], Any] = {}

    def _alloc_device(
        self,
        sample: Any,
        shape: tuple[int, ...],
        dtype: np.dtype,
        *,
        zero: bool = False,
    ) -> Any:
        mod = type(sample).__module__.split(".", 1)[0]
        if mod == "torch":
            import torch

            t_dtype = getattr(torch, np.dtype(dtype).name)
            fn = torch.zeros if zero else torch.empty
            return fn(shape, dtype=t_dtype, device=sample.device)
        import cupy as cp

        fn = cp.zeros if zero else cp.empty
        return fn(shape, dtype=dtype)

    def __call__(self, *args: Any, stream: Any = None, **kwargs: Any) -> Any:
        if args:
            raise TypeError(
                "CUDA multi-phase LaunchPlan calls require keyword arguments"
            )
        # Resolve sizes from passed array shapes using the phase solvers.
        from lanky.terms import evaluate

        from loopty.backends.cuda.executor import _solve
        from loopty.ir.contract import compiled_storage

        sizes: dict[str, int] = {}
        sample_arr = None
        for phase in self._phases:
            for arg in phase.arguments:
                if not arg.array or arg.name not in kwargs:
                    continue
                val = kwargs[arg.name]
                if sample_arr is None:
                    sample_arr = val
                val_shape = tuple(int(s) for s in val.shape)
                for expr, ext in zip(arg.shape, val_shape, strict=False):
                    solved = _solve(expr, ext)
                    if solved is not None and solved[1] >= 0:
                        sizes.setdefault(solved[0], solved[1])
        for k, v in kwargs.items():
            if not isinstance(v, bool) and isinstance(v, int | np.integer):
                sizes[k] = int(v)

        call_env = dict(kwargs)
        for sname, sval in sizes.items():
            call_env.setdefault(sname, sval)
        for tname, ttype, needs_zero in self._promoted:
            shape = tuple(int(evaluate(ax, sizes)) for ax in ttype.shape_terms)
            dtype = compiled_storage(ttype.dtype)
            assert dtype is not None
            key = (tname, shape, dtype.str)
            buf = self._pool.get(key)
            if buf is None:
                if sample_arr is None:
                    raise RuntimeError(
                        "cannot allocate CUDA inter-phase buffer without a device array"
                    )
                buf = self._alloc_device(sample_arr, shape, dtype, zero=needs_zero)
                self._pool[key] = buf
            elif needs_zero and 0 not in shape:
                if hasattr(buf, "zero_"):
                    buf.zero_()
                else:
                    buf.fill(0)
            call_env[tname] = buf

        for phase in self._phases:
            phase_kwargs = {
                arg.name: call_env[arg.name]
                for arg in phase.arguments
                if arg.name in call_env
            }
            if stream is not None:
                phase(**phase_kwargs, stream=stream)
            else:
                phase(**phase_kwargs)
        return None


class _MultiPhaseCompiled:
    """Compiled multi-phase OpenCL runner with pooled buffers and event chaining."""

    def __init__(
        self,
        plan: LaunchPlan,
        ctx_or_queue: Any,
        *,
        _once: tuple[str, ...] = (),
    ) -> None:
        from loopty.backends.compiled import Compiled, _resolve_opencl_binding
        from loopty.backends.device_contract import CallContract
        from loopty.backends.executor import ArgumentPlan, _entry_offsets

        schedule = plan._checked_schedule()
        if schedule.target != "opencl":
            raise TypeError(
                "multi-phase scheduled LaunchPlan compilation is for OpenCL schedules"
            )
        if ctx_or_queue is None:
            raise TypeError(
                f"{schedule!r} runs on an OpenCL device, and a compiled call "
                "needs a context or queue: compiled(queue) or compiled(context)"
            )
        bound_queue, context, device = _resolve_opencl_binding(ctx_or_queue)
        self._plan_obj = plan
        self._schedule = schedule
        self._term = schedule.term
        self._lowering = schedule.lowering
        self._target = "opencl"
        self._ctx_or_queue = ctx_or_queue
        self._queue = bound_queue
        self._context = context
        self._device = device
        self._arg_plan = ArgumentPlan(self._term, self._lowering)
        self._offsets_args = _entry_offsets(self._term, self._lowering)
        self._promoted = plan._promoted_temps
        self._results = tuple(self._lowering.results)
        self._once = tuple(_once)
        self._contract = CallContract(dict(self._term.params), self._queue, _once)
        assert plan._phase_schedules is not None
        self._phases: tuple[Compiled, ...] = tuple(
            Compiled(ps, ctx_or_queue) for ps in plan._phase_schedules
        )
        self._phase_param_names: tuple[tuple[str, ...], ...] = tuple(
            tuple(p._plan.names) for p in self._phases
        )
        self._tls = threading.local()

    @property
    def last_event(self) -> Any:
        """The OpenCL event of the calling thread's last launch."""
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

    @property
    def dtypes(self) -> dict[str, np.dtype]:
        return {
            name: self._arg_plan.dtypes[name]
            for name, typ in self._arg_plan.types.items()
            if isinstance(typ, ArrType) and name in self._arg_plan.dtypes
        }

    @property
    def offsets_dtypes(self) -> dict[str, np.dtype]:
        return {
            name: self._arg_plan.dtypes[offsets]
            for name, offsets in self._lowering.ragged.items()
            if name in self._arg_plan.types and offsets in self._arg_plan.dtypes
        }

    @property
    def contract(self) -> tuple[str, ...]:
        """The argument contract, a line per argument whose values a call checks."""
        return tuple(
            f"{fact.statement} ({fact.status.value})" for fact in self.facts()
        )

    def facts(self) -> list[Any]:
        """The argument contract as ledger facts, one per argument checked."""
        from lanky.ledger import Fact, Status, fact_id

        from loopty.schedule import Schedule, definition_of

        rows = []
        for name in self._arg_plan.names:
            properties = self._contract.properties(name)
            if not properties:
                continue
            once = name in self._contract.once
            how = (
                "checked on first use of this buffer, assumed unchanged since"
                if once
                else "checked on the device at every call"
            )
            if isinstance(self._schedule, Schedule):
                identifier = self._schedule.fact_id("argument", detail=name)
                at = self._schedule.where
            else:
                identifier = fact_id(
                    "argument",
                    **definition_of(self._schedule, self._term),
                    detail=name,
                )
                at = self._term.where
            rows.append(
                Fact(
                    id=identifier,
                    kind="argument",
                    statement=f"{name}: {', '.join(properties)}, {how}",
                    status=Status.ASSUMED if once else Status.TESTED,
                    decided_by=None if once else "contract",
                    provenance={"target": self._target, "once": once},
                    where=at,
                    owner=self._term.name,
                )
            )
        return rows

    def checking_once(self, *names: str) -> _MultiPhaseCompiled:
        known = [
            name for name in self._arg_plan.names if self._contract.properties(name)
        ]
        selected = names or tuple(known)
        unknown = [name for name in selected if name not in known]
        if unknown:
            raise ValueError(
                f"{unknown[0]} is not an argument of {self._term.name} whose values "
                "a call checks; those are "
                + (", ".join(known) if known else "none")
            )
        other = object.__new__(_MultiPhaseCompiled)
        other.__dict__.update(self.__dict__)
        other._once = tuple(dict.fromkeys((*self._once, *selected)))
        other._contract = self._contract.checking_once(selected)
        other._tls = threading.local()
        return other

    def _resolve_queue(self, queue: Any, arguments: Mapping[str, Any]) -> Any:
        from loopty.backends.compiled import Rows, on_a_device

        if queue is not None:
            q_ctx = getattr(queue, "context", None)
            if q_ctx is None or q_ctx != self._context:
                raise TypeError(
                    "the queue passed to this compiled call belongs to another "
                    "OpenCL context than the one it was compiled for"
                )
            return queue
        if self._queue is not None:
            return self._queue
        for value in arguments.values():
            arr = value.values if isinstance(value, Rows) else value
            if on_a_device(arr):
                q = getattr(arr, "queue", None)
                if q is not None:
                    if q.context != self._context:
                        raise TypeError(
                            "the device array's queue belongs to another OpenCL "
                            "context than the one this call was compiled for"
                        )
                    return q
        raise TypeError(
            f"{self._schedule!r} was compiled with an OpenCL Context and no "
            "default queue: pass queue=... or device arrays with an attached queue"
        )

    def _get_temp_buffer(
        self,
        tname: str,
        shape: tuple[int, ...],
        dtype: np.dtype,
        queue: Any,
        needs_zero: bool,
        wait_for: list[Any],
    ) -> Any:
        import pyopencl.array as cla

        temps: dict[tuple[Any, ...], Any] | None = getattr(self._tls, "temps", None)
        if temps is None:
            temps = {}
            self._tls.temps = temps
        key = (tname, shape, dtype.str)
        buf = temps.get(key)
        if buf is None:
            if 0 in shape:
                buf = cla.empty(queue, shape, dtype)
            else:
                buf = (
                    cla.zeros(queue, shape, dtype)
                    if needs_zero
                    else cla.empty(queue, shape, dtype)
                )
                wait_for.extend(getattr(buf, "events", ()))
            temps[key] = buf
            return buf
        if needs_zero and buf.size > 0:
            fill_wait = list(wait_for)
            if self.last_event is not None:
                fill_wait.append(self.last_event)
            buf.fill(0, queue=queue, wait_for=fill_wait or None)
            wait_for.extend(getattr(buf, "events", ()))
        return buf

    def _invoke(
        self,
        queue: Any,
        wait_for: Any,
        arguments: Mapping[str, Any],
        *,
        auto_events: bool = False,
        return_outputs: bool = True,
        _extra_sizes: Mapping[str, int] | None = None,
    ) -> Any:
        from lanky.terms import evaluate

        from loopty.backends.compiled import (
            Rows,
            _attach_output_event,
            _collect_arg_events,
            _dedup_events,
            _normalize_wait_for,
            on_a_device,
        )
        from loopty.ir.contract import _index_sort, compiled_storage, resolve_sizes

        unknown = [name for name in arguments if name not in self._arg_plan.names]
        if unknown:
            raise TypeError(
                f"{self._term.name} has no parameter {unknown[0]}; its parameters "
                f"are {', '.join(self._arg_plan.names)}"
            )
        missing = [
            name
            for name in self._arg_plan.names
            if name not in arguments and not self._arg_plan.set_aside(name)
        ]
        if missing:
            raise TypeError(
                f"{self._term.name} needs {', '.join(missing)}: a compiled call "
                "takes every argument of the program, by name"
            )
        q = self._resolve_queue(queue, arguments)
        cur_wait: list[Any] = _normalize_wait_for(wait_for)
        if auto_events:
            _collect_arg_events(arguments, cur_wait)
        from loopty.backends.hooks import ACTIVE_LAUNCH_OBSERVER, CONTRACT_SINK

        checked_arrays = getattr(self._term, "checked_arrays", ())
        wide_list: list[str] = []
        for pname, ptyp in self._arg_plan.types.items():
            if (
                pname not in arguments
                or not isinstance(ptyp, ArrType)
                or not _index_sort(ptyp.dtype)
                or pname in checked_arrays
            ):
                continue
            pval = arguments[pname]
            raw = pval.values if isinstance(pval, Rows) else pval
            if (isinstance(raw, np.ndarray) or on_a_device(raw)) and np.dtype(
                raw.dtype
            ) == np.dtype(np.int64):
                wide_list.append(pname)
        wide_indices = frozenset(wide_list)
        call_wait = _dedup_events(cur_wait)
        contract_call = (
            self._contract.for_call(
                queue=q, wait_for=call_wait, wide_indices=wide_indices
            )
            if wide_indices
            else self._contract
        )
        tracer = ACTIVE_LAUNCH_OBSERVER.get()
        mp_contract_info: dict[str, Any] | None = None
        if tracer is not None:
            import time

            sink: dict[str, Any] = {}
            tok = CONTRACT_SINK.set(sink)
            tc0 = time.perf_counter()
            try:
                contract_call.check(
                    dict(self._term.params),
                    arguments,
                    self._offsets_args,
                    self._results,
                    self._term.deferred_counts,
                    queue=q,
                    wait_for=call_wait,
                )
            finally:
                contract_ms = (time.perf_counter() - tc0) * 1e3
                CONTRACT_SINK.reset(tok)
            mp_contract_info = {
                "contract_check_ms": contract_ms,
                "checked_args": sink.get("checked_args", ()),
                "unchecked_args": sink.get("unchecked_args", ()),
            }
        else:
            contract_call.check(
                dict(self._term.params),
                arguments,
                self._offsets_args,
                self._results,
                self._term.deferred_counts,
                queue=q,
                wait_for=call_wait,
            )
        sizes = {
            **(_extra_sizes or {}),
            **resolve_sizes(dict(self._term.params), arguments),
        }
        if self._term.size_conditions:
            from loopty.ir.size_conditions import check_size_conditions

            check_size_conditions(
                self._term.name, self._term.size_conditions, sizes
            )
        all_args = dict(arguments)
        for tname, ttype, needs_zero in self._promoted:
            shape = tuple(int(evaluate(axis, sizes)) for axis in ttype.shape_terms)
            dtype = (
                np.dtype(np.int64)
                if wide_indices and _index_sort(ttype.dtype)
                else compiled_storage(ttype.dtype)
            )
            assert dtype is not None
            all_args[tname] = self._get_temp_buffer(
                tname, shape, dtype, q, needs_zero, cur_wait
            )
        final_event = None
        n_phases = len(self._phases)
        for p_idx, (phase, pnames) in enumerate(
            zip(self._phases, self._phase_param_names, strict=True)
        ):
            phase_args = {
                name: (all_args[name] if name in all_args else sizes[name])
                for name in pnames
                if name in all_args or name in sizes
            }
            phase_ev = phase._invoke(
                q,
                _dedup_events(cur_wait),
                phase_args,
                skip_contract=True,
                auto_events=False,
                return_outputs=False,
                _trace_spec=f"phase {p_idx + 1}/{n_phases}",
                _trace_contract_override=mp_contract_info if p_idx == 0 else None,
                _extra_sizes=sizes,
            )
            if phase_ev is not None:
                cur_wait = [phase_ev]
                final_event = phase_ev
        self.last_event = final_event
        if auto_events and final_event is not None:
            _attach_output_event(arguments, self._results, final_event)
        if return_outputs:
            return {name: arguments[name] for name in self._results}
        return final_event

    def __call__(
        self, /, queue: Any = None, wait_for: Any = None, **arguments: Any
    ) -> dict[str, Any]:
        return self._invoke(
            queue,
            wait_for,
            arguments,
            auto_events=False,
            return_outputs=True,
        )

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        checking_once: Any = (),
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Enqueue all phases on ``queue`` and return the final phase's ``cl.Event``."""
        from loopty.backends.compiled import (
            _bind_positional_args,
            _normalize_checking_once,
        )

        once_key = _normalize_checking_once(checking_once)
        if once_key != ():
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
            self._arg_plan.names, args, kwargs, self._term.name
        )
        return self._invoke(
            queue,
            wait_for,
            arguments,
            auto_events=auto_events,
            return_outputs=False,
        )

    def __repr__(self) -> str:
        dev = self._device.name.strip() if self._device is not None else "OpenCL"
        return (
            f"<compiled multi-phase {self._schedule!r} "
            f"({len(self._phases)} phases) on {dev}>"
        )


class _PolymorphicMultiPhaseCompiled:
    """Auto-dispatching wrapper for a multi-phase ``LaunchPlan`` of a generic source."""

    def __init__(
        self,
        plan: LaunchPlan,
        ctx_or_queue: Any,
        *,
        _once: tuple[str, ...] = (),
        _once_all: bool = False,
        _waivers: Mapping[str, str] | None = None,
    ) -> None:
        from loopty.backends.compiled import _positional_names, _resolve_opencl_binding

        # A specialization is built when it is first called.
        self._waivers = held_waivers() if _waivers is None else _waivers

        if ctx_or_queue is None:
            raise TypeError(
                f"{plan.schedule!r} runs on an OpenCL device, and a compiled "
                "call needs a context or queue: compiled(queue) or compiled(context)"
            )
        bound_queue, context, device = _resolve_opencl_binding(ctx_or_queue)
        self._plan = plan
        self._source = plan.schedule._source
        self._ctx_or_queue = ctx_or_queue
        self._queue = bound_queue
        self._context = context
        self._device = device
        self._target = "opencl"
        self._once = tuple(_once)
        self._once_all = bool(_once_all)
        self._pos_names = _positional_names(plan.schedule._source)
        self._cache: dict[tuple[Any, ...], _MultiPhaseCompiled] = {}
        self._lock = threading.RLock()
        self._tls = threading.local()

    @property
    def last_event(self) -> Any:
        """The OpenCL event of the calling thread's last launch."""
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

    def _representative_compiled(self) -> _MultiPhaseCompiled | None:
        """Return a representative concrete multi-phase runner if available."""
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
        key = (
            tuple(sorted((dt.name, val) for dt, val in type_bindings.items())),
            tuple(sorted(const_vals.items())),
        )
        with self._lock:
            runner = self._cache.get(key)
            if runner is None:
                with under_waivers(self._waivers):
                    spec_plan = self._plan.specialize(type_bindings, **const_vals)
                    runner = _MultiPhaseCompiled(
                        spec_plan, self._ctx_or_queue, _once=self._once
                    )
                if self._once_all:
                    runner = runner.checking_once()
                self._cache[key] = runner
            return runner

    def _require_representative(self, attr: str) -> _MultiPhaseCompiled:
        rep = self._representative_compiled()
        if rep is None:
            raise TypeError(
                f"{self!r} has unbound DType/Const parameters with no default; "
                f"call .specialize(...) or run it once before accessing {attr}"
            )
        return rep

    @property
    def dtypes(self) -> dict[str, np.dtype]:
        return self._require_representative(".dtypes").dtypes

    @property
    def offsets_dtypes(self) -> dict[str, np.dtype]:
        return self._require_representative(".offsets_dtypes").offsets_dtypes

    @property
    def contract(self) -> tuple[str, ...]:
        return self._require_representative(".contract").contract

    def facts(self) -> list[Any]:
        return self._require_representative(".facts()").facts()

    def checking_once(self, *names: str) -> _PolymorphicMultiPhaseCompiled:
        if not names:
            return _PolymorphicMultiPhaseCompiled(
                self._plan,
                self._ctx_or_queue,
                _once=self._once,
                _once_all=True,
                _waivers=self._waivers,
            )
        merged = tuple(dict.fromkeys((*self._once, *names)))
        return _PolymorphicMultiPhaseCompiled(
            self._plan,
            self._ctx_or_queue,
            _once=merged,
            _once_all=self._once_all,
            _waivers=self._waivers,
        )

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> Any:
        with under_waivers(self._waivers):
            spec_plan = self._plan.specialize(mapping, **bindings)
            compiled = spec_plan.compiled(self._ctx_or_queue)
        if self._once_all:
            compiled = compiled.checking_once()
        elif self._once:
            compiled = compiled.checking_once(*self._once)
        return compiled

    def _resolve_runner(
        self, arguments: Mapping[str, Any]
    ) -> tuple[_MultiPhaseCompiled, dict[str, Any]]:
        import inspect

        from loopty.ir.specialize import infer_type_bindings

        source = self._source
        unbound_consts = source.unbound_const_params
        unbound_types = source.unbound_type_params
        call_args = dict(arguments)
        const_vals: dict[str, Any] = {}
        for cname, (spec, default) in unbound_consts.items():
            if cname in call_args:
                const_vals[cname] = spec.check(call_args.pop(cname), cname)
            elif default is not inspect.Parameter.empty:
                const_vals[cname] = default
            else:
                raise TypeError(f"{source.qualname} requires Const argument {cname}")
        type_bindings = infer_type_bindings(
            unbound_types, source._param_dtypes, call_args
        )
        key = (
            tuple(sorted((dt.name, val) for dt, val in type_bindings.items())),
            tuple(sorted(const_vals.items())),
        )
        with self._lock:
            runner = self._cache.get(key)
            if runner is None:
                with under_waivers(self._waivers):
                    spec_plan = self._plan.specialize(type_bindings, **const_vals)
                    runner = _MultiPhaseCompiled(
                        spec_plan, self._ctx_or_queue, _once=self._once
                    )
                if self._once_all:
                    runner = runner.checking_once()
                self._cache[key] = runner
        return runner, call_args

    def __call__(
        self, /, queue: Any = None, wait_for: Any = None, **arguments: Any
    ) -> dict[str, Any]:
        runner, call_args = self._resolve_runner(arguments)
        out = runner(queue=queue, wait_for=wait_for, **call_args)
        self.last_event = runner.last_event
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
        """Dispatch to the matching multi-phase runner and return its ``cl.Event``."""
        from loopty.backends.compiled import (
            _bind_positional_args,
            _normalize_checking_once,
        )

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
        runner, call_args = self._resolve_runner(arguments)
        event = runner.launch(
            queue, wait_for=wait_for, auto_events=auto_events, **call_args
        )
        self.last_event = event
        return event

