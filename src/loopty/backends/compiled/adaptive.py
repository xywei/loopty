"""Adaptive OpenCL work-group tile selection and runtime fallback callable."""

from __future__ import annotations

import threading
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from loopty.backends.compiled.cache import _inner_context
from loopty.backends.compiled.core import Compiled
from loopty.backends.compiled.types import (
    _SIZED_KEPT,
    Rows,
    _bind_positional_args,
    _normalize_checking_once,
    _resolve_opencl_binding,
    on_a_device,
)
from loopty.backends.compiled.wg import (
    _choose_wg_tile,
    _is_wg_launch_error,
    _shrink_tile,
)


def _extract_loop_extent(
    domains_for_loop: Sequence[tuple[Any, int]],
    sizes: Mapping[str, int],
) -> int | None:
    """Compute the concrete integer extent of a loop given runtime ``sizes``."""
    import islpy as isl

    if not domains_for_loop:
        return None
    best: int | None = None
    for domain, dim_idx in domains_for_loop:
        dom = domain
        ctx = dom.get_ctx()
        nparam = dom.dim(isl.dim_type.param)
        for p_idx in range(nparam):
            pname = dom.get_dim_name(isl.dim_type.param, p_idx)
            if pname in sizes:
                dom = dom.fix_val(
                    isl.dim_type.param,
                    p_idx,
                    isl.Val.int_from_si(ctx, int(sizes[pname])),
                )
        if dom.is_empty():
            extent = 0
        else:
            lo = dom.dim_min_val(dim_idx)
            hi = dom.dim_max_val(dim_idx)
            if not (lo.is_int() and hi.is_int()):
                return None
            extent = int(hi.to_python()) - int(lo.to_python()) + 1
        if best is None or extent > best:
            best = extent
    return best


class AdaptiveCompiled:
    """Adaptive OpenCL compiled callable for multi-axis / auto ``parallel_for``."""

    def __init__(
        self,
        schedule: Any,
        ctx_or_queue: Any = None,
        *,
        _once: tuple[str, ...] = (),
        _once_all: bool = False,
    ) -> None:
        from loopty.backends.device_contract import CallContract
        from loopty.backends.executor import ArgumentPlan, _entry_offsets
        from loopty.schedule import _resolve_device_object
        from loopty.verify.decided import check_basis, held_waivers

        plan = getattr(schedule, "_workgroup_plan", None)
        if plan is None:
            raise TypeError(
                f"{schedule!r} does not carry an adaptive work-group plan"
            )
        if schedule.target != "opencl":
            raise TypeError(
                f"{schedule!r} is a {schedule.target!r} schedule; "
                "AdaptiveCompiled requires target='opencl'"
            )
        schedule.require_buildable()
        #: What the build rests on that is not proved, and what was waived.
        self.basis = check_basis(schedule, checked_by_calls=True)
        self._waivers = {
            **held_waivers(),
            **(getattr(schedule, "_waivers", None) or {}),
        }
        if ctx_or_queue is None:
            raise TypeError(
                f"{schedule!r} runs on an OpenCL device, and a compiled "
                "call needs a context or queue: compiled(queue) or "
                "compiled(context), with a pyopencl.CommandQueue or "
                "pyopencl.Context"
            )
        bound_queue, context, device = _resolve_opencl_binding(ctx_or_queue)

        base = plan.base
        term = base._term
        lowering = base._lowering
        names = [name for name, _ in term.params]
        if "wait_for" in names:
            raise TypeError(
                f"{term.name} has a parameter called wait_for, which a compiled "
                "call keeps for the events it waits for. Rename the parameter"
            )
        if "queue" in names:
            raise TypeError(
                f"{term.name} has a parameter called queue, which a compiled "
                "OpenCL call keeps for the command queue. Rename the parameter"
            )

        self._schedule = schedule
        self._workgroup_plan = plan
        self._base = base
        self._loops = plan.loops
        self._prefer_inner = bool(plan.prefer_inner)
        self._fallback = plan.fallback
        self._plan_device = _resolve_device_object(plan.device)
        self._target_wg = plan.target_wg
        self._source = schedule._source
        self._term = term
        self._lowering = lowering
        self._target = schedule.target
        self._plan = ArgumentPlan(term, lowering)
        self._offsets_args = _entry_offsets(term, lowering)
        self._ctx_or_queue = ctx_or_queue
        self._queue = bound_queue
        self._context = context
        self._device = device
        self._once = tuple(_once)
        self._once_all = bool(_once_all)
        self._static_inputs: frozenset[str] = frozenset()
        self._lock = threading.RLock()
        self._variants: dict[tuple[int, int], Compiled] = {}
        self._once_variants: dict[
            tuple[tuple[int, int], tuple[str, ...], bool], Compiled
        ] = {}
        self._fallback_map: dict[tuple[int, int], tuple[int, int]] = {}
        self._extent_cache: dict[
            tuple[tuple[str, int], ...], tuple[int | None, int | None]
        ] = {}
        self._tls = threading.local()

        # Pre-collect statement domains and size parameters for fast extent queries.
        import islpy as isl

        loop_inames = tuple(
            base._loop(h, "parallel_for") for h in self._loops
        )
        self._loop_domains: tuple[tuple[tuple[Any, int], ...], ...] = tuple(
            tuple(
                (base._domains[sid], coords.index(iname))
                for sid, coords in base._layout.coords.items()
                if iname in coords and sid in base._domains
            )
            for iname in loop_inames
        )
        extent_params: set[str] = set()
        for group in self._loop_domains:
            for dom, _dim in group:
                extent_params.update(dom.get_var_names(isl.dim_type.param))
        self._extent_params: tuple[str, ...] = tuple(sorted(extent_params))

        contract = CallContract(dict(self._term.params), self._queue)
        if self._once_all:
            known = [
                n for n in self._plan.names if contract.properties(n)
            ]
            contract = contract.checking_once(known)
        elif self._once:
            contract = contract.checking_once(self._once)
        self._contract = contract

    def _copy(self, **changes: Any) -> AdaptiveCompiled:
        """Shallow copy sharing compiled tile & fallback caches."""
        other = object.__new__(AdaptiveCompiled)
        other.__dict__.update(self.__dict__)
        other.__dict__.update(changes)
        other._tls = threading.local()
        return other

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
        from loopty.ir.term import ArrType

        return {
            name: self._plan.dtypes[name]
            for name, typ in self._plan.types.items()
            if isinstance(typ, ArrType) and name in self._plan.dtypes
        }

    @property
    def offsets_dtypes(self) -> dict[str, np.dtype]:
        return {
            name: self._plan.dtypes[offsets]
            for name, offsets in self._lowering.ragged.items()
            if name in self._plan.types and offsets in self._plan.dtypes
        }

    @property
    def contract(self) -> tuple[str, ...]:
        return tuple(
            f"{fact.statement} ({fact.status.value})" for fact in self.facts()
        )

    def facts(self) -> list[Any]:
        from lanky.ledger import Fact, Status, fact_id

        from loopty.schedule import Schedule, definition_of

        rows = []
        for name in self._plan.names:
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
                    **definition_of(self._source, self._term),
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

    @property
    def static_inputs(self) -> frozenset[str]:
        """Parameter names declared static / checked once per live buffer."""
        return self._static_inputs | self._contract.once

    def checking_once(self, *names: str) -> AdaptiveCompiled:
        """Return a copy checking ``names`` on first use of each buffer only."""
        known = [
            name for name in self._plan.names if self._contract.properties(name)
        ]
        if not names:
            return self._copy(
                _once=tuple(known),
                _once_all=True,
                _contract=self._contract.checking_once(known),
            )
        unknown = [name for name in names if name not in known]
        if unknown:
            raise ValueError(
                f"{unknown[0]} is not an argument of {self._term.name} whose values "
                "a call checks; those are "
                + (", ".join(known) if known else "none")
            )
        merged = tuple(dict.fromkeys((*self._once, *names)))
        return self._copy(
            _once=merged,
            _contract=self._contract.checking_once(merged),
        )

    def with_static_inputs(self, *names: str) -> AdaptiveCompiled:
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
        merged_once = tuple(dict.fromkeys((*self._once, *checked)))
        new_contract = (
            self._contract.checking_once(merged_once)
            if merged_once
            else self._contract
        )
        return self._copy(
            _once=merged_once,
            _contract=new_contract,
            _static_inputs=self._static_inputs | frozenset(names),
        )

    def auto_checking_once(self) -> AdaptiveCompiled:
        """Automatically memoize value checks for all read-only checked inputs."""
        written = set(self._lowering.results)
        ro_checked = tuple(
            name
            for name in self._plan.names
            if name not in written and self._contract.properties(name)
        )
        if not ro_checked:
            return self
        merged_once = tuple(dict.fromkeys((*self._once, *ro_checked)))
        return self._copy(
            _once=merged_once,
            _contract=self._contract.checking_once(merged_once),
            _static_inputs=self._static_inputs | frozenset(ro_checked),
        )

    def __repr__(self) -> str:
        if self._device is not None:
            where = f"on {self._device.name.strip()}"
        else:
            where = "on OpenCL"
        once = sorted(self._contract.once)
        checking = f", checking {', '.join(once)} once per buffer" if once else ""
        return f"<adaptive compiled {self._schedule!r} {where}{checking}>"

    def _resolve_call_queue(self, queue: Any, supplied: Mapping[str, Any]) -> Any:
        """Resolve the OpenCL ``CommandQueue`` for a call and validate its context."""
        if queue is not None:
            if not hasattr(queue, "context"):
                raise TypeError(
                    "an OpenCL call expects a pyopencl.CommandQueue for queue=, "
                    f"got {type(queue).__name__}"
                )
            if queue.context != self._context:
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
            f"{self._schedule!r} was compiled with an OpenCL Context and no "
            "default queue: pass queue=... or device arrays with an attached queue"
        )

    def _select_device(self, queue: Any) -> Any:
        if self._plan_device is not None:
            return self._plan_device
        if queue is not None and hasattr(queue, "device"):
            return queue.device
        return self._device

    def _extract_extents(
        self, arguments: Mapping[str, Any]
    ) -> tuple[int | None, int | None]:
        """Extract runtime ``(outer_extent, inner_extent)`` cached by size params."""
        from loopty.ir.contract import resolve_sizes

        try:
            sizes = resolve_sizes(dict(self._term.params), arguments)
        except Exception:  # noqa: BLE001
            # Let the variant's full validation raise the standard loopty error.
            return (None, 1 if len(self._loops) == 1 else None)

        key = tuple(
            (p, int(sizes[p])) for p in self._extent_params if p in sizes
        )
        with self._lock:
            cached = self._extent_cache.get(key)
            if cached is not None:
                return cached

        outer_ext = _extract_loop_extent(self._loop_domains[0], sizes)
        inner_ext = (
            1
            if len(self._loop_domains) == 1
            else _extract_loop_extent(self._loop_domains[1], sizes)
        )
        result = (outer_ext, inner_ext)
        with self._lock:
            if len(self._extent_cache) >= _SIZED_KEPT:
                self._extent_cache.clear()
            self._extent_cache[key] = result
        return result

    def _get_variant(self, tile: tuple[int, int]) -> Compiled:
        from loopty.verify.decided import under_waivers

        """Build or fetch the cached :class:`Compiled` variant for ``tile``."""
        from loopty.schedule import _apply_wg_tile

        once_key = (tile, self._once, self._once_all)
        with self._lock:
            found = self._once_variants.get(once_key)
            if found is not None:
                return found
            base_compiled = self._variants.get(tile)
            if base_compiled is None:
                sched = _apply_wg_tile(
                    self._base,
                    self._loops,
                    tile,
                    prefer_inner=self._prefer_inner,
                )
                binding = (
                    self._queue
                    if self._queue is not None
                    else _inner_context(self._context)
                )
                with under_waivers(self._waivers):
                    base_compiled = Compiled(sched, binding)
                self._variants[tile] = base_compiled
            if self._once_all:
                variant = base_compiled.checking_once()
            elif self._once:
                variant = base_compiled.checking_once(*self._once)
            else:
                variant = base_compiled
            self._once_variants[once_key] = variant
            return variant

    def _invoke_adaptive(
        self,
        queue: Any,
        wait_for: Any,
        arguments: Mapping[str, Any],
        *,
        auto_events: bool,
        return_outputs: bool,
    ) -> Any:
        q = self._resolve_call_queue(queue, arguments)
        dev = self._select_device(q)
        outer_ext, inner_ext = self._extract_extents(arguments)
        original_tile = _choose_wg_tile(
            dev,
            outer_ext,
            inner_ext,
            prefer_inner=self._prefer_inner,
            target_wg=self._target_wg,
            force_gpu=(self._workgroup_plan.device == "gpu"),
        )
        with self._lock:
            cur_tile = self._fallback_map.get(original_tile, original_tile)

        while True:
            variant = self._get_variant(cur_tile)
            try:
                out = variant._invoke(
                    q,
                    wait_for,
                    arguments,
                    skip_contract=False,
                    auto_events=auto_events,
                    return_outputs=return_outputs,
                    _trace_spec=f"tile={cur_tile}",
                )
            except Exception as exc:
                if self._fallback == "shrink" and _is_wg_launch_error(exc):
                    nxt = _shrink_tile(cur_tile, prefer_inner=self._prefer_inner)
                    if nxt is not None:
                        cur_tile = nxt
                        continue
                raise
            if cur_tile != original_tile:
                with self._lock:
                    self._fallback_map[original_tile] = cur_tile
            self.last_event = variant.last_event
            return out

    def __call__(
        self, /, queue: Any = None, wait_for: Any = None, **arguments: Any
    ) -> dict[str, Any]:
        return self._invoke_adaptive(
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
        """Select/compile the best tile, enqueue on ``queue``, return ``cl.Event``."""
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
        return self._invoke_adaptive(
            queue,
            wait_for,
            arguments,
            auto_events=auto_events,
            return_outputs=False,
        )
