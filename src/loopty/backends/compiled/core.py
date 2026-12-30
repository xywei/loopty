"""Core :class:`Compiled` callable for host (C) and OpenCL execution."""

from __future__ import annotations

import threading
import time
from collections.abc import Mapping
from typing import Any

import numpy as np

from loopty.backends.compiled.cache import (
    _CONTEXT_CACHE_LOCK,
    _CompiledCore,
    _context_bucket,
    _context_cache_key,
    _cross_check,
    _inner_context,
    _WeakKeyArrayCache,
)
from loopty.backends.compiled.prepared import Prepared, _bind_host
from loopty.backends.compiled.types import (
    _NEEDS_VALUES,
    Rows,
    _attach_output_event,
    _bind_positional_args,
    _build_compiled_signature,
    _collect_arg_events,
    _dedup_events,
    _normalize_checking_once,
    _normalize_wait_for,
    _pkg,
    _resolve_opencl_binding,
    on_a_device,
)
from loopty.backends.compiled.validation import _CompiledValidationMixin
from loopty.backends.compiled.wg import (
    _query_kernel_max_wg,
    _record_preferred_wg_multiple,
    _resplit_schedule_for_wg,
    _static_local_wg_size,
    _with_auto_offsets,
    _with_variant,
)


class Compiled(_CompiledValidationMixin):
    """A kernel built once, called on arrays where they are."""

    def __init__(self, obj: Any, queue: Any = None) -> None:
        from loopty.backends.device_contract import CallContract
        from loopty.backends.executor import (
            ArgumentPlan,
            _entry_offsets,
            _resolve,
            for_device,
        )
        from loopty.backends.names import executor as safe_executor
        from loopty.pipeline.launches import LaunchPlan
        from loopty.verify.decided import basis_of
        from loopty.verify.isl_reading import declining

        plan = obj if isinstance(obj, LaunchPlan) else None
        if plan is not None:
            obj = plan._checked_schedule()
        with declining():
            term, kernel, lowering, target = _resolve(obj)
            if plan is not None:
                kernel = plan._unit
        names = [name for name, _ in term.params]
        if "wait_for" in names:
            raise TypeError(
                f"{term.name} has a parameter called wait_for, which a compiled "
                "call keeps for the events it waits for. Rename the parameter"
            )
        if target == "opencl" and "queue" in names:
            raise TypeError(
                f"{term.name} has a parameter called queue, which a compiled "
                "OpenCL call keeps for the command queue. Rename the parameter"
            )
        self._source = obj
        #: What the build rests on that is not proved, and what was waived.
        self.basis = basis_of(obj, checked_by_calls=True)
        self._term = term
        self._lowering = lowering
        self._target = target
        self._plan = ArgumentPlan(term, lowering)
        self._offsets_args = _entry_offsets(term, lowering)
        #: What a call at a set of sizes needs beside its arrays, by the sizes
        self._sized: dict[tuple[Any, ...], dict[str, Any]] = {}
        #: A C program's executor with its arrays on the heap, by the arrays
        self._heaps: dict[frozenset[str], Any] = {}
        self._pads: dict[np.dtype, Any] = {}
        self._variants: dict[tuple[Any, ...], Any] = {}
        #: ABA-safe weakref-evicted layout-check cache for host calls.
        self._checked_cache: _WeakKeyArrayCache = _WeakKeyArrayCache(max_entries=64)
        #: Static input parameter names declared via ``static_inputs=...``.
        self._static_inputs: frozenset[str] = frozenset()
        #: Whether :class:`SlowCall` was issued; shared with a copy.
        self._said_slow = [False]
        self._tls = threading.local()
        if target == "opencl":
            if queue is None:
                raise TypeError(
                    f"{self._display()} runs on an OpenCL device, and a compiled "
                    "call needs a context or queue: compiled(queue) or "
                    "compiled(context), with a pyopencl.CommandQueue or "
                    "pyopencl.Context"
                )
            bound_queue, context, device = _resolve_opencl_binding(queue)
            self._queue = bound_queue
            self._context = context
            self._device = device
            cache_key = _context_cache_key(obj, plan, term, device)
            fresh_core = False
            with _CONTEXT_CACHE_LOCK:
                bucket = _context_bucket(context) if cache_key is not None else None
                core = bucket.get(cache_key) if bucket is not None else None
                if core is None:
                    fresh_core = True
                    exec_ctx = _inner_context(context)
                    built_kernel = for_device(
                        _with_auto_offsets(kernel, lowering), lowering, device
                    )
                    built_executor = safe_executor(built_kernel, exec_ctx)
                    info = self._build(built_executor)
                    if info is not None and device is not None:
                        _record_preferred_wg_multiple(info, device)
                    # WORK_GROUP_SIZE safeguard: never crash with
                    # INVALID_WORK_GROUP_SIZE
                    resplit_applied = False
                    if plan is None and device is not None and info is not None:
                        cur_source = obj
                        for _ in range(4):
                            pkg = _pkg()
                            query_wg = getattr(
                                pkg, "_query_kernel_max_wg", _query_kernel_max_wg
                            )
                            max_wg = query_wg(info, device)
                            req_wg = _static_local_wg_size(built_kernel)
                            if max_wg is None or req_wg is None or req_wg <= max_wg:
                                break
                            rebuilt = _resplit_schedule_for_wg(cur_source, max_wg)
                            if rebuilt is None:
                                break
                            resplit_applied = True
                            cur_source = rebuilt
                            with declining():
                                term, kernel, lowering, _t = _resolve(cur_source)
                            built_kernel = for_device(
                                _with_auto_offsets(kernel, lowering), lowering, device
                            )
                            built_executor = safe_executor(built_kernel, exec_ctx)
                            info = self._build(built_executor)
                            self._term = term
                            self._lowering = lowering
                            self._plan = ArgumentPlan(term, lowering)
                            self._offsets_args = _entry_offsets(term, lowering)
                    core = _CompiledCore(
                        term=self._term,
                        lowering=self._lowering,
                        target=target,
                        plan=self._plan,
                        offsets_args=self._offsets_args,
                        kernel=built_kernel,
                        executor=built_executor,
                        device=device,
                        build_info=info,
                        resplit_applied=resplit_applied,
                    )
                    if cache_key is not None and bucket is not None:
                        bucket[cache_key] = core
                else:
                    self._term = core.term
                    self._lowering = core.lowering
                    self._plan = core.plan
                    self._offsets_args = core.offsets_args
            self._core: _CompiledCore | None = core
            self._lock = core.lock
            self._kernel = core.kernel
            self._executor = core.executor
            self._variants = core.variants
            self._pads = core.pads
            self._resplit_applied = core.resplit_applied
            self._build_info = core.build_info
            if fresh_core:
                from loopty.perf.cost_model import emit_perf_warnings_for_kernel

                emit_perf_warnings_for_kernel(
                    core.kernel,
                    target=target,
                    device=device,
                    kernel_name=self._term.name,
                    stacklevel=3,
                )
        else:
            if queue is not None:
                raise TypeError(
                    f"{self._display()} is a C schedule and runs on the host, "
                    "where no queue is needed: compiled(). Retarget it to run on "
                    "the queue's device: schedule.retarget('opencl').compiled(queue)"
                )
            self._queue = None
            self._context = None
            self._device = None
            self._core = None
            self._lock = threading.RLock()
            self._kernel = kernel
            self._executor = None
            self._resplit_applied = False
            self._build_info = None
            if not term.temporaries:
                self._executor = safe_executor(kernel)
                self._build(self._executor)
            else:
                # The arrays a call moves off the stack are all of them unless
                # one is empty at its sizes: that build is made now, once.
                from loopty.backends.lower import movable_temporaries

                self._heap(frozenset(movable_temporaries(kernel, term)), None)
        #: What ``LOOPTY_CROSS_CHECK=1`` runs before the first call.
        self._before_first = _cross_check(obj, self._kernel, target, self._device)
        self._contract = CallContract(dict(self._term.params), self._queue)
        self._find_probes()
        if target == "opencl" and self._core is not None:
            # ``_find_probes()`` queries isl sets on ``self._term``, which can
            post_key = _context_cache_key(obj, plan, self._term, self._device)
            if post_key is not None:
                with _CONTEXT_CACHE_LOCK:
                    _context_bucket(self._context).setdefault(post_key, self._core)

    def _find_probes(self) -> None:
        """Find now what every call asks of its sizes, the same at every size."""
        from loopty.verify.isl_quota import IslQuotaExceeded, isl_quota
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import walk_of

        term = self._term
        with declining():
            try:
                with isl_quota(label="compiled.find_probes"):
                    walk_of(term).find_probes()
            except IslQuotaExceeded:
                pass
            for attr, label in (
                ("access_check_sizes", "compiled.find_probes.access_check_sizes"),
                ("subscript_spans", "compiled.find_probes.subscript_spans"),
                ("condition_spans", "compiled.find_probes.condition_spans"),
            ):
                try:
                    with isl_quota(label=label):
                        getattr(term, attr)
                except Exception:  # noqa: BLE001 - raised again where a call asks it
                    pass

    def _copy(self, **changes: Any) -> Compiled:
        """This call, sharing its build, with ``changes`` to its attributes."""
        other = object.__new__(Compiled)
        other.__dict__.update(self.__dict__)
        other.__dict__.update(changes)
        other._checked_cache = _WeakKeyArrayCache(max_entries=64)
        other._tls = threading.local()
        return other

    def _display(self) -> str:
        from loopty.schedule import Schedule

        if isinstance(self._source, Schedule):
            return repr(self._source)
        return self._term.name

    def _build(self, executor: Any) -> Any:
        """Generate and build the code now, where every argument's dtype is known."""
        from loopty.backends.executor import _quiet_parameter_finder
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import naming_the_fix

        if getattr(executor, "has_runtime_typed_args", True):
            return None
        with declining(), naming_the_fix(self._lowering), _quiet_parameter_finder():
            return executor.translation_unit_info(executor.arg_to_dtype({}))

    def __repr__(self) -> str:
        if self._device is not None:
            where = f"on {self._device.name.strip()}"
        elif self._context is not None:
            where = "on OpenCL"
        else:
            where = "on the host"
        once = sorted(self._contract.once)
        checking = f", checking {', '.join(once)} once per buffer" if once else ""
        return f"<compiled {self._display()} {where}{checking}>"


    @property
    def last_event(self) -> Any:
        """The OpenCL event of the calling thread's last launch (``None`` on C)."""
        return getattr(self._tls, "last_event", None)

    @last_event.setter
    def last_event(self, value: Any) -> None:
        self._tls.last_event = value

    @property
    def queue(self) -> Any:
        """Default queue to enqueue on; ``None`` for C or context-bound calls."""
        return self._queue

    @property
    def context(self) -> Any:
        """The OpenCL context the call was compiled for; ``None`` for a C call."""
        return self._context

    @property
    def target(self) -> str:
        """``"opencl"`` or ``"c"``: where the call runs."""
        return self._target

    @property
    def dtypes(self) -> dict[str, np.dtype]:
        """The dtype the kernel reads each array argument as, by name."""
        from loopty.ir.term import ArrType

        return {
            name: self._plan.dtypes[name]
            for name, typ in self._plan.types.items()
            if isinstance(typ, ArrType) and name in self._plan.dtypes
        }

    @property
    def offsets_dtypes(self) -> dict[str, np.dtype]:
        """The dtype the kernel reads where each ragged argument's rows start in."""
        return {
            name: self._plan.dtypes[offsets]
            for name, offsets in self._lowering.ragged.items()
            if name in self._plan.types and offsets in self._plan.dtypes
        }

    @property
    def static_inputs(self) -> frozenset[str]:
        """Parameter names declared static / checked once per live buffer."""
        return self._static_inputs | self._contract.once

    def checking_once(self, *names: str) -> Compiled:
        """This call, checking ``names`` on first use of each buffer only."""
        known = [
            name for name in self._plan.names if self._contract.properties(name)
        ]
        names = names or tuple(known)
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(
                f"{unknown[0]} is not an argument of {self._term.name} whose values "
                "a call checks; those are "
                + (", ".join(known) if known else "none")
            )
        return self._copy(_contract=self._contract.checking_once(names))

    def with_static_inputs(self, *names: str) -> Compiled:
        """Return a copy treating ``names`` as static (checked once per buffer)."""
        valid = set(self._plan.names)
        unknown = [n for n in names if n not in valid]
        if unknown:
            raise ValueError(
                f"{unknown[0]!r} is not a parameter of {self._term.name}; "
                f"parameters are {', '.join(self._plan.names)}"
            )
        written = set(self._lowering.results)
        bad_written = [
            n for n in names if n in written and self._contract.properties(n)
        ]
        if bad_written:
            raise ValueError(
                f"{bad_written[0]!r} is written by {self._term.name} and cannot "
                "be declared in static_inputs"
            )
        checked = tuple(
            dict.fromkeys(n for n in names if self._contract.properties(n))
        )
        new_contract = (
            self._contract.checking_once(checked) if checked else self._contract
        )
        return self._copy(
            _contract=new_contract,
            _static_inputs=self._static_inputs | frozenset(names),
        )

    def auto_checking_once(self) -> Compiled:
        """Automatically memoize value checks for all read-only checked inputs."""
        written = set(self._lowering.results)
        ro_checked = tuple(
            name
            for name in self._plan.names
            if name not in written and self._contract.properties(name)
        )
        if not ro_checked:
            return self
        return self._copy(
            _contract=self._contract.checking_once(ro_checked),
            _static_inputs=self._static_inputs | frozenset(ro_checked),
        )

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
        where = "on the device" if self._context is not None else "on the host"
        for name in self._plan.names:
            properties = self._contract.properties(name)
            if not properties:
                continue
            once = name in self._contract.once
            how = (
                "checked on first use of this buffer, assumed unchanged since"
                if once
                else f"checked {where} at every call"
            )
            if isinstance(self._source, Schedule):
                identifier = self._source.fact_id("argument", detail=name)
                at = self._source.where
            else:
                identifier = fact_id(
                    "argument", **definition_of(self._source, self._term), detail=name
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


    def _resolve_call_queue(self, queue: Any, supplied: Mapping[str, Any]) -> Any:
        """Resolve the OpenCL ``CommandQueue`` for a call and validate its context."""
        if self._context is None:
            if queue is not None:
                raise TypeError(
                    f"{self._display()} runs on the host and does not accept queue="
                )
            return None
        if queue is not None:
            if not hasattr(queue, "context"):
                raise TypeError(
                    "an OpenCL call expects a pyopencl.CommandQueue for queue=, "
                    f"got {type(queue).__name__}"
                )
            q_ctx = queue.context
            if q_ctx != self._context:
                raise TypeError(
                    "the queue passed to this compiled call belongs to another "
                    "OpenCL context than the one it was compiled for"
                )
            return queue
        if self._queue is not None:
            return self._queue
        for value in supplied.values():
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
            f"{self._display()} was compiled with an OpenCL Context and no "
            "default queue: pass queue=... or device arrays with an attached queue"
        )

    def _variant_executor(
        self,
        strided_ranks: tuple[tuple[str, int], ...],
        offset_dtypes: tuple[tuple[str, np.dtype], ...],
        index_dtypes: tuple[tuple[str, np.dtype], ...],
        base_executor: Any,
        base_kernel: Any,
        *,
        heap_key: frozenset[str] = frozenset(),
    ) -> Any:
        """Return the cached executor for strided, offset, and index dtype variants."""
        from loopty.backends.names import executor as safe_executor

        if not strided_ranks and not offset_dtypes and not index_dtypes:
            return base_executor
        vkey: tuple[Any, ...] = (strided_ranks, offset_dtypes, index_dtypes)
        if heap_key:
            vkey = (*vkey, heap_key)
        with self._lock:
            found = self._variants.get(vkey)
            if found is not None:
                return found
            pkg = _pkg()
            with_variant = getattr(pkg, "_with_variant", _with_variant)
            variant_kernel = with_variant(
                base_kernel, strided_ranks, offset_dtypes, index_dtypes
            )
            if self._context is not None:
                ex = safe_executor(variant_kernel, _inner_context(self._context))
            else:
                ex = safe_executor(variant_kernel)
            self._build(ex)
            self._variants[vkey] = ex
            return ex

    @property
    def __signature__(self) -> Any:
        """Signature matching the underlying ``@kernel`` parameters."""
        return _build_compiled_signature(
            self._plan.names, self._source, is_opencl=self._context is not None
        )

    def __call__(
        self, /, *args: Any, queue: Any = None, wait_for: Any = None, **arguments: Any
    ) -> dict[str, Any]:
        """Invoke the compiled kernel and return the outputs.

        On host targets (``target="c"``), accepts positional arguments matching
        the ``@kernel`` parameter order as well as keyword arguments. On OpenCL
        targets, an optional leading positional ``queue`` (and ``wait_for``) may
        be passed before keyword arguments.
        """
        if self._context is None:
            if queue is not None and "queue" in self._plan.names:
                if "queue" in arguments:
                    raise TypeError(
                        f"{self._term.name} got multiple values for argument 'queue'"
                    )
                arguments["queue"] = queue
                queue = None
            if args:
                arguments = _bind_positional_args(
                    self._plan.names, args, arguments, self._term.name
                )
        else:
            if len(args) > 2:
                raise TypeError(
                    f"{self._term.name} on OpenCL takes at most 2 positional "
                    f"arguments (queue, wait_for), got {len(args)}"
                )
            if len(args) >= 1:
                if queue is not None:
                    raise TypeError(
                        f"{self._term.name} got multiple values for argument 'queue'"
                    )
                queue = args[0]
            if len(args) >= 2:
                if wait_for is not None:
                    raise TypeError(
                        f"{self._term.name} got multiple values for argument 'wait_for'"
                    )
                wait_for = args[1]
        return self._invoke(
            queue,
            wait_for,
            arguments,
            skip_contract=False,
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
        """Enqueue the kernel on ``queue`` and return the ``cl.Event`` directly."""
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
            self._plan.names, args, kwargs, self._term.name
        )
        return self._invoke(
            queue,
            wait_for,
            arguments,
            skip_contract=False,
            auto_events=auto_events,
            return_outputs=False,
        )

    def _invoke(
        self,
        queue: Any,
        wait_for: Any,
        arguments: Mapping[str, Any],
        *,
        skip_contract: bool = False,
        auto_events: bool = False,
        return_outputs: bool = True,
        _trace_spec: str = "",
        _trace_contract_override: Mapping[str, Any] | None = None,
        _extra_sizes: Mapping[str, int] | None = None,
    ) -> Any:
        from loopty.backends.executor import _quiet_parameter_finder
        from loopty.backends.hooks import ACTIVE_LAUNCH_OBSERVER, CONTRACT_SINK
        from loopty.ir.contract import check_arguments, resolve_sizes
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import naming_the_fix

        if self._before_first is not None:
            before, self._before_first = self._before_first, None
            before()
        tracer = ACTIVE_LAUNCH_OBSERVER.get()
        t_start_ns = time.perf_counter_ns() if tracer is not None else 0
        contract_check_ms = 0.0
        checked_args: tuple[str, ...] = ()
        unchecked_args: tuple[str, ...] = ()

        term, lowering = self._term, self._lowering
        q = self._resolve_call_queue(queue, arguments)
        run_q = q
        if tracer is not None and self._context is not None and q is not None:
            run_q = tracer.profiling_queue_for(q)
        launch_wait: list[Any] = _normalize_wait_for(wait_for)
        if auto_events and self._context is not None:
            _collect_arg_events(arguments, launch_wait)
        if run_q is not q and q is not None:
            import pyopencl as cl

            launch_wait.append(cl.enqueue_marker(q))
        supplied = self._supplied(arguments, run_q, launch_wait)
        layout_info = None if skip_contract else self._layout_key(supplied)
        key, key_owners = layout_info if layout_info is not None else (None, ())
        cached = (
            self._checked_cache.get(key, owners=key_owners)
            if key is not None
            else None
        )
        strided_ranks: tuple[tuple[str, int], ...] = ()
        offset_dtypes: tuple[tuple[str, np.dtype], ...] = ()
        index_dtypes: tuple[tuple[str, np.dtype], ...] = ()
        if cached is not None:
            # The checks read nothing but what the key holds, and passed on it.
            sizes, strided_ranks, offset_dtypes, index_dtypes = cached
        else:
            strided_ranks, offset_dtypes, index_dtypes = self._require_layout(supplied)
            if not skip_contract:
                wide_indices = frozenset(
                    name
                    for name, dt in index_dtypes
                    if dt == np.dtype(np.int64)
                )
                call_wait = _dedup_events(launch_wait)
                contract_call = (
                    self._contract.for_call(
                        queue=run_q, wait_for=call_wait, wide_indices=wide_indices
                    )
                    if wide_indices
                    else self._contract.for_call(queue=run_q, wait_for=call_wait)
                )
                if tracer is not None:
                    sink: dict[str, Any] = {}
                    tok = CONTRACT_SINK.set(sink)
                    tc0 = time.perf_counter()
                    try:
                        check_arguments(
                            dict(term.params),
                            supplied,
                            self._offsets_args,
                            written=lowering.results,
                            deferred_counts=term.deferred_counts,
                            checks=contract_call,
                        )
                    finally:
                        contract_check_ms = (time.perf_counter() - tc0) * 1e3
                        CONTRACT_SINK.reset(tok)
                    checked_args = sink.get("checked_args", ())
                    unchecked_args = sink.get("unchecked_args", ())
                else:
                    check_arguments(
                        dict(term.params),
                        supplied,
                        self._offsets_args,
                        written=lowering.results,
                        deferred_counts=term.deferred_counts,
                        checks=contract_call,
                    )
            sizes = resolve_sizes(dict(term.params), supplied)
            if key is not None and key_owners:
                self._checked_cache.set(
                    key,
                    (sizes, strided_ranks, offset_dtypes, index_dtypes),
                    owners=key_owners,
                )
        if _extra_sizes:
            # After the cache, whose key has the shapes: two sizes can share one.
            sizes = {**_extra_sizes, **sizes}
        sized = self._sized_at(sizes, supplied, run_q)
        if sized["refusal"] is _NEEDS_VALUES:
            self._say_slow(sized, sizes)
            self._refuse_on_values(supplied, sized=sized, sizes=sizes)
        if sized.get("empty_launch"):
            effective_wait = _dedup_events(launch_wait)
            if self._context is not None:
                import pyopencl as cl

                event = cl.enqueue_marker(run_q, wait_for=effective_wait)
                if run_q is not q and q is not None and event is not None:
                    cl.enqueue_marker(q, wait_for=[event])
                self.last_event = event
            else:
                event = None
                self.last_event = None
            if auto_events and self._context is not None and event is not None:
                _attach_output_event(supplied, lowering.results, event)
            if tracer is not None:
                t_end_ns = time.perf_counter_ns()
                if _trace_contract_override is not None:
                    contract_check_ms = float(
                        _trace_contract_override.get(
                            "contract_check_ms", contract_check_ms
                        )
                    )
                    checked_args = tuple(
                        _trace_contract_override.get("checked_args", checked_args)
                    )
                    unchecked_args = tuple(
                        _trace_contract_override.get("unchecked_args", unchecked_args)
                    )
                tracer.on_launch(
                    kernel_name=term.name,
                    source=self._source,
                    trace_spec=_trace_spec,
                    supplied=supplied,
                    base_kernel=sized.get("kernel") or self._kernel,
                    sizes=sizes,
                    call={},
                    is_device=self._context is not None,
                    host_start_ns=t_start_ns,
                    host_end_ns=t_end_ns,
                    contract_check_ms=contract_check_ms,
                    checked_args=checked_args,
                    unchecked_args=unchecked_args,
                    event=event,
                )
            if return_outputs:
                return {name: supplied[name] for name in lowering.results}
            return event
        call, flags = self._call(supplied, sized, run_q, launch_wait)
        base_executor = sized.get("executor") or self._executor
        base_kernel = sized.get("kernel") or self._kernel
        if base_kernel is not None:
            entry_args = base_kernel.default_entrypoint.arg_dict
            for sname, sval in sizes.items():
                arg = entry_args.get(sname)
                if arg is not None and not hasattr(arg, "shape") and sname not in call:
                    call[sname] = sval
        heap_key = frozenset(sized.get("heap", ()))
        executor = self._variant_executor(
            strided_ranks,
            offset_dtypes,
            index_dtypes,
            base_executor,
            base_kernel,
            heap_key=heap_key,
        )
        effective_wait = _dedup_events(launch_wait)
        with declining(), naming_the_fix(lowering), _quiet_parameter_finder():
            if self._context is not None:
                from loopty.backends.executor import _adapt_vectorized_opencl_call

                adapted_call, _orig_shapes = _adapt_vectorized_opencl_call(
                    base_kernel, call, sizes=sizes
                )
                event, _out = executor(
                    run_q, wait_for=effective_wait, **adapted_call
                )
                if run_q is not q and q is not None and event is not None:
                    import pyopencl as cl

                    cl.enqueue_marker(q, wait_for=[event])
                self.last_event = event
            else:
                executor(**call)
                event = None
                self.last_event = None
        if lowering.checks:
            if self._context is not None and event is not None:
                event.wait()
            for flag, message in lowering.checks.items():
                held = flags[flag]
                raised = held.get(queue=run_q) if self._context is not None else held
                if np.asarray(raised).reshape(-1)[0]:
                    # A checked point of a program: the statements after it did not
                    # run, as natively.
                    raise ValueError(message)
        if auto_events and self._context is not None and event is not None:
            _attach_output_event(supplied, lowering.results, event)
        if tracer is not None:
            t_end_ns = time.perf_counter_ns()
            if _trace_contract_override is not None:
                contract_check_ms = float(
                    _trace_contract_override.get("contract_check_ms", contract_check_ms)
                )
                checked_args = tuple(
                    _trace_contract_override.get("checked_args", checked_args)
                )
                unchecked_args = tuple(
                    _trace_contract_override.get("unchecked_args", unchecked_args)
                )
            tracer.on_launch(
                kernel_name=term.name,
                source=self._source,
                trace_spec=_trace_spec,
                supplied=supplied,
                base_kernel=base_kernel,
                sizes=sizes,
                call=call,
                is_device=self._context is not None,
                host_start_ns=t_start_ns,
                host_end_ns=t_end_ns,
                contract_check_ms=contract_check_ms,
                checked_args=checked_args,
                unchecked_args=unchecked_args,
                event=event,
            )
        if return_outputs:
            return {name: supplied[name] for name in lowering.results}
        return event

    def prepare(self, **arguments: Any) -> Prepared:
        """Check this call once and reuse it on the same host arrays."""
        if self._context is not None:
            raise ValueError(
                f"{self._display()} runs on a device; prepare() is for a host "
                "build. A device call enqueues on its queue already"
            )
        from loopty.backends.executor import _quiet_parameter_finder
        from loopty.ir.contract import check_arguments, resolve_sizes
        from loopty.verify.isl_reading import declining
        from loopty.verify.refusal import naming_the_fix

        term, lowering = self._term, self._lowering
        supplied = self._supplied(arguments, None, [])
        strided_ranks, offset_dtypes, index_dtypes = self._require_layout(supplied)
        wide_indices = frozenset(
            name for name, dt in index_dtypes if dt == np.dtype(np.int64)
        )
        prepare_contract = (
            self._contract.for_call(wide_indices=wide_indices)
            if wide_indices
            else self._contract
        )
        check_arguments(
            dict(term.params),
            supplied,
            self._offsets_args,
            written=lowering.results,
            deferred_counts=term.deferred_counts,
            checks=prepare_contract,
        )
        sizes = resolve_sizes(dict(term.params), supplied)
        sized = self._sized_at(sizes, supplied, None)
        if sized["refusal"] is _NEEDS_VALUES:
            raise ValueError(
                f"{self._display()}: at these sizes a call's safety rests on its "
                "argument values, which a prepared call would not check again: "
                "make an ordinary call"
            )
        call, flags = self._call(supplied, sized, None, [])
        base_executor = sized.get("executor") or self._executor
        base_kernel = sized.get("kernel") or self._kernel
        heap_key = frozenset(sized.get("heap", ()))
        executor = self._variant_executor(
            strided_ranks,
            offset_dtypes,
            index_dtypes,
            base_executor,
            base_kernel,
            heap_key=heap_key,
        )
        prepared = Prepared(
            self._display(),
            executor,
            call,
            flags,
            dict(lowering.checks),
            tuple(sized.get("heap", {})),
            {name: supplied[name] for name in lowering.results},
            (declining, naming_the_fix, lowering, _quiet_parameter_finder),
        )
        prepared()
        prepared._bound = _bind_host(executor, call)
        prepared._layout_only = self._layout_key(supplied) is not None
        return prepared
