"""Inspect generated launches, request OpenCL phase boundaries, and schedule phases."""

from __future__ import annotations

import threading
import weakref
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import islpy as isl
import loopy as lp
import numpy as np
import pymbolic.primitives as prim
from loopy.schedule import (
    Barrier,
    CallKernel,
    EnterLoop,
    LeaveLoop,
    ReturnFromKernel,
    RunInstruction,
)
from loopy.target import DummyHostASTBuilder

from loopty.handles import Array, Call, _call_statements
from loopty.isl_reading import declining
from loopty.lower import (
    CheckedOpenCLTarget,
    InKernelOpenCLTarget,
    PyOpenCLPythonASTBuilder,
)
from loopty.schedule import Schedule
from loopty.term import ArrType, Reduction, Term

__all__ = ["Launch", "LaunchEvent", "LaunchPlan", "launch_plan"]


# Loopy's no-conditionals host path visits just the first sibling. Traverse
# all siblings instead and refuse any conditional launch (the event may be
# unbound when the guard is false). Leave ordinary single launches alone.
class _Unconditional:
    can_implement_conditionals = True

    def emit_if(self, *args, **kwargs):
        raise ValueError("a conditional host launch needs an explicit event policy")


class _SourceHost(_Unconditional, DummyHostASTBuilder):
    pass


class _DeviceHost(_Unconditional, PyOpenCLPythonASTBuilder):
    pass


class _SourceTarget(CheckedOpenCLTarget):
    def get_host_ast_builder(self):
        return _SourceHost(self)


class _DeviceTarget(InKernelOpenCLTarget):
    def get_host_ast_builder(self):
        return _DeviceHost(self)


@dataclass(frozen=True)
class LaunchEvent:
    kind: str
    name: str
    memory: str | None = None


@dataclass(frozen=True)
class Launch:
    name: str
    events: tuple[LaunchEvent, ...]

    @property
    def instructions(self) -> tuple[str, ...]:
        return tuple(e.name for e in self.events if e.kind == "instruction")

    @property
    def barriers(self) -> tuple[str, ...]:
        return tuple(e.name for e in self.events if e.kind == "barrier")


#: Weak per-OpenCL-context intermediate device buffer pool for multi-phase plans.
#: Maps ``context -> {(name, shape, dtype_str): cla.Array}``.
_PLAN_LAUNCH_LOCK = threading.RLock()
_PLAN_LAUNCH_CACHE: weakref.WeakKeyDictionary[
    LaunchPlan, weakref.WeakKeyDictionary[Any, dict[Any, Any]]
] = weakref.WeakKeyDictionary()


def _names_in_expr(expr: Any, out: set[str]) -> None:
    """Collect every variable / array name occurring anywhere in ``expr``."""
    from lanky.terms import init_args

    if isinstance(expr, prim.Variable):
        out.add(expr.name)
        return
    if isinstance(expr, Reduction):
        for name in expr.domain.get_var_names(isl.dim_type.param):
            out.add(name)
        _names_in_expr(expr.body, out)
        return
    if isinstance(expr, prim.ExpressionNode):
        for child in init_args(expr):
            _names_in_expr(child, out)
    elif isinstance(expr, tuple | list):
        for item in expr:
            _names_in_expr(item, out)


def _stmt_names(stmt: Any) -> set[str]:
    """Every parameter, array, size, and table name referenced by ``stmt``."""
    out: set[str] = {stmt.assignee.array}
    for idx in stmt.assignee.indices:
        _names_in_expr(idx, out)
    _names_in_expr(stmt.expr, out)
    for name in stmt.domain.get_var_names(isl.dim_type.param):
        out.add(name)
    return out


def _stmt_inames(stmt: Any) -> set[str]:
    """Every loop and reduction binder name occurring in ``stmt``."""
    from loopty.trace import _nodes

    out = set(stmt.inames)
    for node in _nodes(stmt.expr):
        if isinstance(node, Reduction):
            out.update(node.inames)
    return out


def _phase_terms(
    schedule: Schedule,
    cuts: tuple[Any, ...],
) -> tuple[tuple[Term, ...], tuple[tuple[str, ArrType, bool], ...]]:
    """Slice ``schedule.term`` along ``cuts`` into independent per-phase Terms.

    Dense program temporaries (``Arr.zeros`` / ``Arr.zeros_like``) that cross a
    phase boundary or carry a ``.zeros`` statement are promoted to
    runner-managed device buffers (allocated and zeroed on device before the
    first phase that uses them) so every phase can be scheduled with its own
    parallel grid (``on_groups`` / ``on_items`` / ``split``) and independently
    verified by isl.
    """
    from loopty.contract import counts_family
    from loopty.flow import _fin_bound, _names_in

    term = schedule.term
    entry = schedule.kernel.default_entrypoint
    names_map = schedule.lowering.insn_ids
    active = [
        (stmt, names_map[stmt.id])
        for stmt in term.stmts
        if names_map.get(stmt.id) in entry.id_to_insn
    ]
    ends = [0]
    for cut in cuts:
        if isinstance(cut, Call) and type(cut).__name__ != "Kept":
            schedule._own(cut, "after")
            statements = _call_statements(term, cut._labels)
            matches = [i for i, (stmt, _) in enumerate(active) if stmt.id in statements]
        elif isinstance(cut, Array) or (
            hasattr(cut, "name") and type(cut).__name__ == "Kept"
        ):
            arr_name = schedule._array(cut, "after")
            matches = [
                i
                for i, (stmt, _) in enumerate(active)
                if stmt.assignee.array == arr_name
            ]
            split_red = schedule.__dict__.get("_split_reduce")
            is_sr_cut = (
                split_red is not None and arr_name in split_red.partial_names
            )
            if len(matches) > 1 and not is_sr_cut:
                raise ValueError("choose a boundary with a single writer")
            if is_sr_cut and matches:
                # Cut after ALL Stage-1 statements of split_reduce.
                s1_set = set(split_red.stage1_stmts)
                s1_matches = [
                    i for i, (stmt, _) in enumerate(active) if stmt.id in s1_set
                ]
                if s1_matches:
                    matches = s1_matches
        else:
            raise TypeError("after expects a call or a single-writer array handle")
        if not matches or matches[0] < ends[-1] or matches[-1] + 1 >= len(active):
            raise ValueError("cuts must leave nonempty phases in source order")
        ends.append(matches[-1] + 1)
    ends.append(len(active))

    raw_phases = [
        [stmt for stmt, _ in active[a:b]]
        for a, b in zip(ends[:-1], ends[1:], strict=True)
    ]

    # Identify dense program temporaries to promote to runner-managed buffers.
    all_temp_map = dict(term.temporaries)
    zero_stmt_ids = {f"{tname}.zeros": tname for tname in all_temp_map}
    phase_touches: dict[str, set[int]] = {}
    for p_idx, stmts in enumerate(raw_phases):
        for stmt in stmts:
            if stmt.id in zero_stmt_ids:
                continue
            for n in _stmt_names(stmt):
                if n in all_temp_map:
                    phase_touches.setdefault(n, set()).add(p_idx)

    promoted: list[tuple[str, ArrType, bool]] = []
    promoted_names: set[str] = set()
    scoped_names = {st.name for st in term.scoped_temporaries}
    all_stmt_ids = {s.id for s in term.stmts}
    for tname, ttype in term.temporaries:
        if tname in scoped_names:
            continue
        if (
            isinstance(ttype, ArrType)
            and ttype.domain is None
            and not any(ttype.ragged)
            and (
                len(phase_touches.get(tname, ())) > 1
                or f"{tname}.zeros" in all_stmt_ids
            )
        ):
            needs_zero = f"{tname}.zeros" in all_stmt_ids
            promoted.append((tname, ttype, needs_zero))
            promoted_names.add(tname)

    drop_zero_ids = {f"{tname}.zeros" for tname in promoted_names}
    all_params = dict(term.params)
    promoted_types = {tname: ttype for tname, ttype, _ in promoted}
    tables_map = dict(term.tables)
    reflected_map = dict(term.reflected)
    offsets_map = dict(term.offsets)
    size_set = set(term.sizes)

    phase_terms: list[Term] = []
    for p_idx, stmts in enumerate(raw_phases):
        p_stmts = [s for s in stmts if s.id not in drop_zero_ids]
        if not p_stmts:
            raise ValueError(
                f"phase {p_idx} has no computation statements after promoting "
                "intermediate zeroing; place cuts after kernel calls"
            )
        referenced: set[str] = set()
        inames_used: set[str] = set()
        for stmt in p_stmts:
            referenced |= _stmt_names(stmt)
            inames_used |= _stmt_inames(stmt)

        # Pull in companion counts/offsets arrays for any referenced ragged array
        # (and any ragged array whose counts family is referenced).
        changed = True
        while changed:
            changed = False
            for pname, ptype in all_params.items():
                if pname not in referenced or not isinstance(ptype, ArrType):
                    continue
                if any(ptype.ragged):
                    fam = counts_family(ptype)
                    if fam is not None:
                        if fam in all_params and fam not in referenced:
                            referenced.add(fam)
                            changed = True
                        off = term.offsets_of(fam)
                        if (
                            off is not None
                            and off in all_params
                            and off not in referenced
                        ):
                            referenced.add(off)
                            changed = True

        p_params: list[tuple[str, Any]] = []
        for pname, ptype in term.params:
            if pname in referenced:
                p_params.append((pname, ptype))
        for tname, ttype, _ in promoted:
            if tname in referenced:
                p_params.append((tname, ttype))

        p_temps = tuple(
            (tname, ttype)
            for tname, ttype in term.temporaries
            if tname not in promoted_names and tname in referenced
        )
        p_scoped = tuple(
            st for st in term.scoped_temporaries if st.name in referenced
        )

        # Collect sizes mentioned by phase params, temps, or statements
        p_size_names: set[str] = set()
        for _pname, ptype in (*p_params, *p_temps):
            if isinstance(ptype, ArrType):
                p_size_names |= _names_in(ptype.shape_terms)
                p_size_names |= _names_in(_fin_bound(ptype.dtype))
            else:
                p_size_names |= _names_in(_fin_bound(ptype))
        p_size_names |= referenced & size_set
        p_sizes = tuple(s for s in term.sizes if s in p_size_names)

        p_tables = tuple(
            (tname, tval) for tname, tval in term.tables if tname in referenced
        )
        p_reflected = tuple(
            (rname, rval) for rname, rval in term.reflected if rname in referenced
        )
        used_families = {
            counts_family(ptype)
            for _pname, ptype in p_params
            if isinstance(ptype, ArrType) and any(ptype.ragged)
        }
        p_offsets = tuple(
            (fam, off)
            for fam, off in offsets_map.items()
            if fam in used_families
        )
        p_binders = tuple(b for b in term.binders if b.name in inames_used)
        used_scopes = {b.scope for b in p_binders if b.scope}
        p_callsites = tuple(
            cs for cs in term.callsites if cs.labels in used_scopes
        )

        # Keep table/reflected names out of p_params
        _ = (tables_map, reflected_map, promoted_types)
        phase_terms.append(
            Term(
                name=f"{term.name}_phase_{p_idx}",
                params=tuple(p_params),
                temporaries=p_temps,
                scoped_temporaries=p_scoped,
                sizes=p_sizes,
                stmts=tuple(p_stmts),
                post=None,
                reflected=p_reflected,
                tables=p_tables,
                offsets=p_offsets,
                binders=p_binders,
                callsites=p_callsites,
            )
        )

    return tuple(phase_terms), tuple(promoted)


class _MultiPhaseCompiled:
    """Compiled multi-phase OpenCL runner with pooled buffers and event chaining."""

    def __init__(
        self,
        plan: LaunchPlan,
        ctx_or_queue: Any,
        *,
        _once: tuple[str, ...] = (),
    ) -> None:
        from loopty.compiled import Compiled, _resolve_opencl_binding
        from loopty.device_contract import CallContract
        from loopty.executor import ArgumentPlan, _entry_offsets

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
        from loopty.compiled import Rows, on_a_device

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
    ) -> Any:
        from lanky.terms import evaluate

        from loopty.compiled import (
            Rows,
            _attach_output_event,
            _collect_arg_events,
            _dedup_events,
            _normalize_wait_for,
            on_a_device,
        )
        from loopty.contract import _index_sort, compiled_storage, resolve_sizes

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
        from loopty.hooks import ACTIVE_LAUNCH_OBSERVER, CONTRACT_SINK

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
        sizes = resolve_sizes(dict(self._term.params), arguments)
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
            phase_args = {name: all_args[name] for name in pnames if name in all_args}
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
        from loopty.compiled import _bind_positional_args, _normalize_checking_once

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
    ) -> None:
        from loopty.compiled import _positional_names, _resolve_opencl_binding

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
            )
        merged = tuple(dict.fromkeys((*self._once, *names)))
        return _PolymorphicMultiPhaseCompiled(
            self._plan,
            self._ctx_or_queue,
            _once=merged,
            _once_all=self._once_all,
        )

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> Any:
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

        from loopty.specialize import infer_type_bindings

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
        from loopty.compiled import _bind_positional_args, _normalize_checking_once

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


@dataclass(frozen=True)
class LaunchPlan:
    """Static calls in host order, excluding runtime argument validation."""

    schedule: Schedule
    launches: tuple[Launch, ...]
    code: str = field(repr=False)
    _unit: Any = field(repr=False, compare=False)
    _binding: tuple[Any, ...] = field(
        default=(), repr=False, compare=False, kw_only=True
    )
    _cuts: tuple[Any, ...] = field(default=(), repr=False, compare=False, kw_only=True)
    _phase_schedules: tuple[Schedule, ...] | None = field(
        default=None, repr=False, compare=False, kw_only=True
    )
    _phase_fns: tuple[Callable[[Schedule], Schedule] | None, ...] = field(
        default=(), repr=False, compare=False, kw_only=True
    )
    _promoted_temps: tuple[tuple[str, ArrType, bool], ...] = field(
        default=(), repr=False, compare=False, kw_only=True
    )

    def _checked_schedule(self) -> Schedule:
        # A frozen dataclass still permits replace(plan, schedule=...). A
        # cut changes the unit, so comparing only to schedule.kernel would
        # also reject legitimate partitions. Bind both units at inspection.
        current = (
            self.schedule,
            self.schedule.kernel,
            self._unit,
            self.launches,
            self.code,
        )
        if len(current) != len(self._binding) or any(
            actual is not original
            for actual, original in zip(current, self._binding, strict=True)
        ):
            raise ValueError("stale launch plan, rebuild it with launch_plan(schedule)")
        return self.schedule

    @property
    def phase_schedules(self) -> tuple[Schedule, ...]:
        """The independent per-phase :class:`Schedule` objects of this plan."""
        self._checked_schedule()
        if self._phase_schedules is not None:
            return self._phase_schedules
        if not self._cuts:
            return (self.schedule,)
        terms, _promoted = _phase_terms(self.schedule, self._cuts)
        return tuple(
            Schedule(
                pterm,
                target=self.schedule.target,
                sizes=dict(self.schedule._sizes),
                _parent_source=self.schedule._source,
            )
            for pterm in terms
        )

    @declining()
    def schedule_phase(
        self, index: int, fn: Callable[[Schedule], Schedule]
    ) -> LaunchPlan:
        """Apply schedule transformation ``fn`` to phase ``index`` (ISL-verified)."""
        self._checked_schedule()
        n = (
            len(self.launches)
            if self._phase_schedules is None
            else len(self._phase_schedules)
        )
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < n:
            raise IndexError(
                f"phase index {index} out of range for plan with {n} phase(s)"
            )
        if not callable(fn):
            raise TypeError(
                f"schedule_phase expects a callable, got {type(fn).__name__}"
            )
        prev_fns = (
            list(self._phase_fns)
            if self._phase_fns
            else [None] * n
        )
        prev = prev_fns[index]
        if prev is None:
            prev_fns[index] = fn
        else:
            def composed(s: Schedule, f1: Any = prev, f2: Any = fn) -> Schedule:
                return f2(f1(s))

            prev_fns[index] = composed
        return _build_scheduled_plan(self.schedule, self._cuts, tuple(prev_fns))

    def facts(self) -> tuple[Any, ...]:
        """Combined cast facts across all phase schedules."""
        out: list[Any] = []
        for ps in self.phase_schedules:
            out.extend(ps.facts())
        return tuple(out)

    def specialize(
        self, mapping: Mapping[Any, Any] | None = None, /, **bindings: Any
    ) -> LaunchPlan:
        """Specialize the schedule and rebuild this plan with the same cuts/phases."""
        self._checked_schedule()
        spec_sched = self.schedule.specialize(mapping, **bindings)
        if self._phase_schedules is not None:
            return _build_scheduled_plan(spec_sched, self._cuts, self._phase_fns)
        return launch_plan(spec_sched, after=self._cuts)

    def compiled(self, queue: Any = None) -> Any:
        """Bind the contract to this plan and compile for ``queue`` or ``context``."""
        self._checked_schedule()
        if self._phase_schedules is not None:
            if getattr(self.schedule._source, "is_generic", False):
                return _PolymorphicMultiPhaseCompiled(self, queue)
            return _MultiPhaseCompiled(self, queue)
        from loopty.compiled import Compiled

        return Compiled(self, queue)

    def launch(
        self,
        queue: Any,
        *args: Any,
        wait_for: Any = None,
        checking_once: Any = (),
        auto_events: bool = True,
        **kwargs: Any,
    ) -> Any:
        """Compile (cached weakly per OpenCL context) and enqueue all phases.

        Returns the final phase's ``cl.Event`` directly (and attaches it to
        output device arrays when ``auto_events=True``).
        """
        from loopty.compiled import _inner_context, _normalize_checking_once

        self._checked_schedule()
        if not (hasattr(queue, "context") and hasattr(queue, "device")):
            raise TypeError(
                "LaunchPlan.launch() expects a pyopencl.CommandQueue, "
                f"got {type(queue).__name__}"
            )
        once_key = _normalize_checking_once(checking_once)
        ctx = queue.context
        with _PLAN_LAUNCH_LOCK:
            by_ctx = _PLAN_LAUNCH_CACHE.get(self)
            if by_ctx is None:
                by_ctx = weakref.WeakKeyDictionary()
                _PLAN_LAUNCH_CACHE[self] = by_ctx
            by_once = by_ctx.get(ctx)
            if by_once is None:
                by_once = {}
                by_ctx[ctx] = by_once
            compiled = by_once.get(once_key)
            if compiled is None:
                base = by_once.get(())
                if base is None:
                    base = self.compiled(_inner_context(ctx))
                    by_once[()] = base
                if once_key == ():
                    compiled = base
                elif once_key is True:
                    compiled = base.checking_once()
                else:
                    compiled = base.checking_once(*once_key)
                by_once[once_key] = compiled
        return compiled.launch(
            queue, *args, wait_for=wait_for, auto_events=auto_events, **kwargs
        )


def _has_loop_transforms(s: Schedule) -> bool:
    """True if ``s`` has loop/cast steps beyond pure term-level derivations."""
    term_steps = s.__dict__.get("_term_steps", 0)
    return len(s._steps) > term_steps


def _partition(s, unit, cuts):
    if s.target != "opencl" or _has_loop_transforms(s):
        raise ValueError("cut an original OpenCL schedule before loop transforms")
    entry = unit.default_entrypoint
    names = s.lowering.insn_ids
    active = [
        (stmt, names[stmt.id])
        for stmt in s.term.stmts
        if names.get(stmt.id) in entry.id_to_insn
    ]
    ids = [name for _, name in active]
    extra_insns = set(entry.id_to_insn) - set(ids)
    if extra_insns:
        # Assign lowering-generated helper instructions (e.g. extracted
        # reductions like ``<insn>_sum0``) to the same source phase as the
        # instruction that consumes them.
        id_to_pos = {name: pos for pos, name in enumerate(ids)}
        assigned_before: dict[int, list[str]] = {}
        unassigned: set[str] = set()
        for eid in sorted(extra_insns):
            owner_pos: int | None = None
            e_insn = entry.id_to_insn[eid]
            e_written = set(e_insn.assignee_var_names())
            for cand_id, pos in id_to_pos.items():
                c_insn = entry.id_to_insn[cand_id]
                if eid in c_insn.depends_on or (
                    e_written & set(c_insn.read_dependency_names())
                ):
                    owner_pos = pos if owner_pos is None else min(owner_pos, pos)
            if owner_pos is None:
                unassigned.add(eid)
            else:
                assigned_before.setdefault(owner_pos, []).append(eid)
        if unassigned:
            raise ValueError("cannot assign generated instructions to source phases")
        expanded_active: list[tuple[Any, str]] = []
        for pos, (stmt, iname_id) in enumerate(active):
            for eid in assigned_before.get(pos, ()):
                expanded_active.append((stmt, eid))
            expanded_active.append((stmt, iname_id))
        active = expanded_active
        ids = [name for _, name in active]
    if set(ids) != set(entry.id_to_insn):
        raise ValueError("cannot assign generated instructions to source phases")
    ends = [0]
    for cut in cuts:
        if isinstance(cut, Call) and type(cut).__name__ != "Kept":
            s._own(cut, "after")
            statements = _call_statements(s.term, cut._labels)
            matches = [i for i, (stmt, _) in enumerate(active) if stmt.id in statements]
        elif isinstance(cut, Array) or (
            hasattr(cut, "name") and type(cut).__name__ == "Kept"
        ):
            name = s._array(cut, "after")
            matches = [
                i for i, (stmt, _) in enumerate(active) if stmt.assignee.array == name
            ]
            split_red = s.__dict__.get("_split_reduce")
            is_sr_cut = split_red is not None and name in split_red.partial_names
            if len(matches) > 1 and not is_sr_cut:
                raise ValueError("choose a boundary with a single writer")
            if is_sr_cut and matches:
                s1_set = set(split_red.stage1_stmts)
                s1_matches = [
                    i for i, (stmt, _) in enumerate(active) if stmt.id in s1_set
                ]
                if s1_matches:
                    matches = s1_matches
        else:
            raise TypeError("after expects a call or a single-writer array handle")
        if not matches or matches[0] < ends[-1] or matches[-1] + 1 >= len(ids):
            raise ValueError("cuts must leave nonempty phases in source order")
        end = matches[-1] + 1
        before, after = ids[:end], ids[end:]

        def loops(group):
            return {n for key in group for n in entry.id_to_insn[key].within_inames}

        if loops(before) & loops(after):
            raise ValueError("cannot cut inside a shared loop")

        def accessed(group):
            return {
                v for key in group for v in entry.id_to_insn[key].dependency_names()
            }

        for var in accessed(before) & accessed(after):
            temp = entry.temporary_variables.get(var)
            if temp is not None and temp.address_space != lp.AddressSpace.GLOBAL:
                raise ValueError(f"{var} needs global storage across a launch boundary")
        ends.append(end)
    ends.append(len(ids))
    target = (
        _SourceTarget()
        if isinstance(unit.target, CheckedOpenCLTarget)
        else _DeviceTarget()
    )
    unit = unit.with_kernel(entry.copy(target=target)).copy(target=target)
    for end in ends[1:-1]:
        unit = lp.add_barrier(
            unit,
            insn_before=" or ".join("id:" + name for name in ids[:end]),
            insn_after=" or ".join("id:" + name for name in ids[end:]),
        )
    return unit, [set(ids[a:b]) for a, b in zip(ends[:-1], ends[1:], strict=True)]


def _launches(entry):
    current = None
    for step in entry.linearization:
        if isinstance(step, CallKernel):
            current = step.kernel_name
            events = []
        elif isinstance(step, ReturnFromKernel):
            yield Launch(current, tuple(events))
            current = None
        elif current is None:
            if not isinstance(step, Barrier) or step.synchronization_kind != "global":
                raise ValueError("host control flow requires a dynamic launch plan")
        elif isinstance(step, RunInstruction):
            events.append(LaunchEvent("instruction", step.insn_id))
        elif isinstance(step, Barrier):
            events.append(
                LaunchEvent("barrier", step.synchronization_kind, step.mem_kind)
            )
        elif isinstance(step, EnterLoop):
            events.append(LaunchEvent("enter", step.iname))
        elif isinstance(step, LeaveLoop):
            events.append(LaunchEvent("leave", step.iname))
        else:
            raise ValueError(f"unsupported launch step {step!r}")


@declining()
def _build_scheduled_plan(
    schedule: Schedule,
    cuts: tuple[Any, ...],
    phase_fns: tuple[Callable[[Schedule], Schedule] | None, ...],
) -> LaunchPlan:
    """Build a multi-phase ``LaunchPlan`` with ISL-verified phase schedules."""
    from loopty.execution_evidence import _linearized
    from loopty.executor import _resolve
    from loopty.refusal import naming_the_fix

    if schedule.target != "opencl" or _has_loop_transforms(schedule):
        raise ValueError("cut an original OpenCL schedule before loop transforms")
    _term, original, _lowering, _target = _resolve(schedule, running=False)
    # Validate cuts with _partition first
    unit, _expected = _partition(schedule, original, cuts)
    p_terms, promoted = _phase_terms(schedule, cuts)
    if len(phase_fns) != len(p_terms):
        raise ValueError(
            f"expected {len(p_terms)} phase schedule(s), got {len(phase_fns)}"
        )

    phase_schedules: list[Schedule] = []
    all_launches: list[Launch] = []
    codes: list[str] = []
    for p_term, fn in zip(p_terms, phase_fns, strict=True):
        ps = Schedule(
            p_term,
            target=schedule.target,
            sizes=dict(schedule._sizes),
            _parent_source=schedule._source,
        )
        if fn is not None:
            ps = fn(ps)
            if not isinstance(ps, Schedule):
                raise TypeError(
                    "phase schedule callback must return a Schedule, "
                    f"got {type(ps).__name__}"
                )
        phase_schedules.append(ps)
        _pt, punit, plowering, _ptarget = _resolve(ps, running=False)
        with naming_the_fix(plowering):
            linear = _linearized(punit)
            p_launches = tuple(_launches(linear.default_entrypoint))
            generated = lp.generate_code_v2(linear)
        all_launches.extend(p_launches)
        codes.append(generated.device_code())

    launches = tuple(all_launches)
    code = "\n\n".join(codes)
    binding = (schedule, original, unit, launches, code)
    return LaunchPlan(
        schedule,
        launches,
        code,
        unit,
        _binding=binding,
        _cuts=cuts,
        _phase_schedules=tuple(phase_schedules),
        _phase_fns=tuple(phase_fns),
        _promoted_temps=promoted,
    )


@declining()
def launch_plan(
    schedule: Schedule,
    *,
    after: Any = (),
    schedules: Sequence[Callable[[Schedule], Schedule] | None]
    | Mapping[int, Callable[[Schedule], Schedule]]
    | None = None,
) -> LaunchPlan:
    """Inspect a schedule, optionally cutting after a call or array writer.

    Multiple cuts are a tuple in source order. Each cut must separate
    complete loops in an untransformed OpenCL schedule.

    Pass ``schedules=`` (a sequence of per-phase callbacks or a ``{phase_idx: fn}``
    mapping) or call :meth:`LaunchPlan.schedule_phase` to schedule each OpenCL
    phase with its own parallel grid (``on_groups`` / ``on_items`` / ``split`` /
    ``parallel_for``), independently verified by isl.
    """
    from loopty.execution_evidence import _linearized
    from loopty.executor import _off_the_stack, _resolve
    from loopty.refusal import naming_the_fix

    if not isinstance(schedule, Schedule):
        raise TypeError("launch_plan expects a Schedule")
    cuts = after if isinstance(after, tuple) else (after,)
    if not cuts and schedule.target == "opencl" and not _has_loop_transforms(schedule):
        split_red = schedule.__dict__.get("_split_reduce")
        if split_red is not None:
            cuts = (getattr(schedule, split_red.stage1_cut_array),)
    if schedules is not None:
        if not cuts:
            raise ValueError("per-phase schedules require at least one cut via after=")
        n_phases = len(cuts) + 1
        if isinstance(schedules, Mapping):
            fns: list[Callable[[Schedule], Schedule] | None] = [None] * n_phases
            for idx, fn in schedules.items():
                if (
                    not isinstance(idx, int)
                    or isinstance(idx, bool)
                    or not 0 <= idx < n_phases
                ):
                    raise IndexError(
                        f"phase index {idx} out of range for plan with "
                        f"{n_phases} phase(s)"
                    )
                fns[idx] = fn
        else:
            fns = list(schedules)
            if len(fns) != n_phases:
                raise ValueError(
                    f"expected {n_phases} phase schedule(s) for {len(cuts)} cut(s), "
                    f"got {len(fns)}"
                )
        return _build_scheduled_plan(schedule, cuts, tuple(fns))

    term, unit, lowering, target = _resolve(schedule, running=False)
    original = unit
    expected = None
    if cuts:
        unit, expected = _partition(schedule, unit, cuts)
    physical = _off_the_stack(unit, term)[0] if target == "c" else unit
    with naming_the_fix(lowering):
        linear = _linearized(physical)
        launches = tuple(_launches(linear.default_entrypoint))
        generated = lp.generate_code_v2(linear)
    programs = {p.name for p in generated.device_programs}
    if not launches or any(call.name not in programs for call in launches):
        raise ValueError("generated device programs do not cover scheduled launches")
    if expected is not None and (
        len(expected) != len(launches)
        or any(
            not ids.issubset(call.instructions)
            for ids, call in zip(expected, launches, strict=True)
        )
    ):
        raise ValueError("backend instruction groups differ from the requested cuts")
    code = generated.device_code()
    binding = (schedule, original, unit, launches, code)
    return LaunchPlan(schedule, launches, code, unit, _binding=binding, _cuts=cuts)
