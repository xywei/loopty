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
from loopy.schedule import (
    Barrier,
    CallKernel,
    EnterLoop,
    LeaveLoop,
    ReturnFromKernel,
    RunInstruction,
)
from loopy.target import DummyHostASTBuilder

from loopty.backends.lower import (
    CheckedOpenCLTarget,
    InKernelOpenCLTarget,
    LaunchWithoutConditionals,
)
from loopty.backends.protocol import get_target_caps
from loopty.ir.expr import (
    EXPR_NODE_TYPES,
    VAR_TYPES,
)
from loopty.ir.handles import Array, Call, _call_statements
from loopty.ir.term import ArrType, Reduction, Term
from loopty.schedule import Schedule
from loopty.verify.decided import held_waivers, under_waivers
from loopty.verify.isl_reading import declining

__all__ = [
    "DoubleBufferedStream",
    "Launch",
    "LaunchEvent",
    "LaunchPlan",
    "launch_plan",
    "stream_batches",
]


# Loopy's no-conditionals host path visits just the first sibling. Traverse
# all siblings instead and refuse any conditional launch (the event may be
# unbound when the guard is false). Leave ordinary single launches alone.
class _Unconditional:
    can_implement_conditionals = True

    def emit_if(self, *args, **kwargs):
        raise ValueError("a conditional host launch needs an explicit event policy")


class _SourceHost(_Unconditional, DummyHostASTBuilder):
    pass


class _DeviceHost(_Unconditional, LaunchWithoutConditionals):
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

    if isinstance(expr, VAR_TYPES):
        out.add(expr.name)
        return
    if isinstance(expr, Reduction):
        for name in expr.domain.get_var_names(isl.dim_type.param):
            out.add(name)
        _names_in_expr(expr.body, out)
        return
    if isinstance(expr, EXPR_NODE_TYPES):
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
    _names_in_expr(stmt.guard, out)
    for name in stmt.domain.get_var_names(isl.dim_type.param):
        out.add(name)
    return out


def _stmt_inames(stmt: Any) -> set[str]:
    """Every loop and reduction binder name occurring in ``stmt``."""
    from loopty.ir.trace import _nodes

    out = set(stmt.inames)
    for node in (*_nodes(stmt.expr), *_nodes(stmt.guard)):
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
    from loopty.ir.contract import counts_family
    from loopty.ir.flow import _fin_bound, _names_in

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
                size_conditions=term.size_conditions,
            )
        )

    return tuple(phase_terms), tuple(promoted)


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

    def compiled(
        self,
        queue: Any = None,
        *,
        static_inputs: Any = (),
        checking_once: Any = (),
        auto_check_once: bool = False,
    ) -> Any:
        """Bind the contract to this plan and compile for ``queue`` or ``context``."""
        from loopty.backends.compiled import Compiled, _apply_static_inputs

        self._checked_schedule()
        if self._phase_schedules is not None:
            if self.schedule.target == "cuda":
                out: Any = _CudaMultiPhaseCompiled(self, queue)
            elif getattr(self.schedule._source, "is_generic", False):
                out = _PolymorphicMultiPhaseCompiled(self, queue)
            else:
                out = _MultiPhaseCompiled(self, queue)
            return _apply_static_inputs(
                out,
                static_inputs=static_inputs,
                checking_once=checking_once,
                auto_check_once=auto_check_once,
            )
        if self.schedule.target == "cuda":
            return self.schedule.compiled(
                queue,
                static_inputs=static_inputs,
                checking_once=checking_once,
                auto_check_once=auto_check_once,
            )
        return _apply_static_inputs(
            Compiled(self, queue),
            static_inputs=static_inputs,
            checking_once=checking_once,
            auto_check_once=auto_check_once,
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
        """Compile (cached weakly per OpenCL context) and enqueue all phases.

        Returns the final phase's ``cl.Event`` directly (and attaches it to
        output device arrays when ``auto_events=True``).
        """
        from loopty.backends.compiled import _inner_context, _normalize_checking_once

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
    if not get_target_caps(s.target).is_gpu or _has_loop_transforms(s):
        raise ValueError(
            "cut an original OpenCL or CUDA schedule before loop transforms"
        )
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
        if isinstance(unit.target, CheckedOpenCLTarget) or s.target == "cuda"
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
    from loopty.backends.executor import _resolve
    from loopty.verify.execution_evidence import _linearized
    from loopty.verify.refusal import naming_the_fix

    if not get_target_caps(schedule.target).is_gpu or _has_loop_transforms(schedule):
        raise ValueError(
            "cut an original OpenCL or CUDA schedule before loop transforms"
        )
    # The calls of a plan are compiled calls, except on CUDA.
    checked = schedule.target != "cuda"
    _term, original, _lowering, _target = _resolve(
        schedule, running=False, checked_by_calls=checked
    )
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
            target=schedule.__dict__.get("_raw_target", schedule.target),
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
        _pt, punit, plowering, _ptarget = _resolve(
            ps, running=False, checked_by_calls=checked
        )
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
    from loopty.backends.executor import _off_the_stack, _resolve
    from loopty.verify.execution_evidence import _linearized
    from loopty.verify.refusal import naming_the_fix

    if not isinstance(schedule, Schedule):
        raise TypeError("launch_plan expects a Schedule")
    cuts = after if isinstance(after, tuple) else (after,)
    if (
        not cuts
        and get_target_caps(schedule.target).is_gpu
        and not _has_loop_transforms(schedule)
    ):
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

    term, unit, lowering, target = _resolve(
        schedule,
        running=False,
        # The calls of a plan are compiled calls, except on CUDA.
        checked_by_calls=schedule.target != "cuda",
    )
    original = unit
    expected = None
    if cuts:
        unit, expected = _partition(schedule, unit, cuts)
    physical = (
        _off_the_stack(unit, term)[0] if get_target_caps(target).host_callable else unit
    )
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


def _is_gpu_device(device: Any) -> bool:
    """Return True if ``device`` reports ``CL_DEVICE_TYPE_GPU`` (bit 4)."""
    dev_type = getattr(device, "type", 0) if device is not None else 0
    return isinstance(dev_type, int) and not isinstance(dev_type, bool) and bool(
        dev_type & 4
    )


def _host_array_or_none(value: Any) -> np.ndarray | None:
    """Return a C-contiguous NumPy view if ``value`` is a host array, else ``None``."""
    from loopty.ir.arr import Arr

    if isinstance(value, Arr):
        return np.ascontiguousarray(value.numpy())
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    return None


class DoubleBufferedStream:
    """Reusable N-slot double-buffered async H2D streaming OpenCL executor.

    Hides host-to-device copy latency for sequences of large read-only host
    payloads by cycling through ``slots`` (default ``2``) reusable device
    ping-pong buffers per streamed argument on an auxiliary transfer queue
    while overlapping compute on ``queue``.

    Event dependency chaining (for step ``c`` using slot ``s = c % slots``):

    * Step ``c`` H2D copy into slot ``s`` waits on ``compute_ev[c - slots]``
      (preventing overwrite while slot ``s`` is still in flight on ``queue``).
    * Step ``c`` kernel launch on ``queue`` waits on
      ``[h2d_ev[c], compute_ev[c - 1]]`` (preserving in-place accumulation
      order on shared outputs).

    On CPU OpenCL devices (or when ``slots == 1``), reuses ``queue`` directly
    without allocating an auxiliary transfer queue.
    """

    def __init__(
        self,
        sched_or_compiled: Any,
        queue: Any,
        *,
        transfer_queue: Any = None,
        slots: int = 2,
        pinned: bool = False,
        checking_once: Any = (),
    ) -> None:
        import inspect

        from loopty.backends.compiled import _normalize_checking_once

        if not hasattr(sched_or_compiled, "launch") or not callable(
            sched_or_compiled.launch
        ):
            raise TypeError(
                "DoubleBufferedStream expects a Schedule, LaunchPlan, or Compiled "
                "object with a .launch() method, got "
                f"{type(sched_or_compiled).__name__}"
            )
        if not (hasattr(queue, "context") and hasattr(queue, "device")):
            raise TypeError(
                "DoubleBufferedStream expects a pyopencl.CommandQueue, "
                f"got {type(queue).__name__}"
            )
        if type(slots) is not int or slots < 1:
            raise ValueError(f"slots must be a positive integer, got {slots!r}")

        self._runner = sched_or_compiled
        self._queue = queue
        self._context = queue.context
        self._device = queue.device
        self._slots = slots
        self._pinned = bool(pinned)
        self._checking_once = _normalize_checking_once(checking_once)
        self._last_event: Any = None

        if transfer_queue is not None:
            tq_ctx = getattr(transfer_queue, "context", None)
            if tq_ctx is None or tq_ctx != self._context:
                raise TypeError(
                    "transfer_queue must belong to the same OpenCL context as queue"
                )
            self._transfer_queue = transfer_queue
            self._owns_transfer_queue = False
        elif slots > 1 and _is_gpu_device(self._device):
            import pyopencl as cl

            self._transfer_queue = cl.CommandQueue(self._context, device=self._device)
            self._owns_transfer_queue = True
        else:
            self._transfer_queue = queue
            self._owns_transfer_queue = False

        # Detect whether runner.launch accepts checking_once / auto_events.
        try:
            sig = inspect.signature(sched_or_compiled.launch)
            params = sig.parameters
            has_varkw = any(
                p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
            )
            self._supports_checking_once = has_varkw or "checking_once" in params
            self._supports_auto_events = has_varkw or "auto_events" in params
        except (TypeError, ValueError):
            self._supports_checking_once = True
            self._supports_auto_events = True

        # Reusable ping-pong device buffers (cl.Buffer) and optional pinned host maps.
        self._slot_buffers: dict[str, list[Any]] = {}
        self._slot_nbytes: dict[str, int] = {}
        self._pinned_slots: dict[str, list[tuple[Any, np.ndarray]]] = {}
        self._in_flight_host_refs: list[list[Any]] = [[] for _ in range(slots)]

    @property
    def queue(self) -> Any:
        return self._queue

    @property
    def transfer_queue(self) -> Any:
        return self._transfer_queue

    @property
    def slots(self) -> int:
        return self._slots

    @property
    def pinned(self) -> bool:
        return self._pinned

    @property
    def last_event(self) -> Any:
        return self._last_event

    @property
    def allocated_bytes(self) -> dict[str, int]:
        """Per-argument byte capacity of each ping-pong device slot."""
        return dict(self._slot_nbytes)

    def _ensure_slots(self, max_bytes_by_arg: Mapping[str, int]) -> None:
        """Allocate or grow ``slots`` ping-pong buffers for each streamed argument."""
        import pyopencl as cl

        for arg_name, needed in max_bytes_by_arg.items():
            alloc_bytes = max(1, int(needed))
            cur_cap = self._slot_nbytes.get(arg_name, 0)
            if cur_cap >= alloc_bytes and arg_name in self._slot_buffers:
                continue
            self._slot_buffers[arg_name] = [
                cl.Buffer(self._context, cl.mem_flags.READ_ONLY, size=alloc_bytes)
                for _ in range(self._slots)
            ]
            self._slot_nbytes[arg_name] = alloc_bytes
            if self._pinned:
                pinned_list: list[tuple[Any, np.ndarray]] = []
                for _ in range(self._slots):
                    host_buf = cl.Buffer(
                        self._context,
                        cl.mem_flags.READ_ONLY | cl.mem_flags.ALLOC_HOST_PTR,
                        size=alloc_bytes,
                    )
                    mapped, _map_ev = cl.enqueue_map_buffer(
                        self._transfer_queue,
                        host_buf,
                        cl.map_flags.WRITE,
                        0,
                        (alloc_bytes,),
                        np.uint8,
                        is_blocking=True,
                    )
                    pinned_list.append((host_buf, mapped))
                self._pinned_slots[arg_name] = pinned_list

    def _make_device_view(
        self, slot_buf: Any, shape: tuple[int, ...], dtype: np.dtype
    ) -> Any:
        """Wrap ``slot_buf`` as a zero-copy ``pyopencl.array.Array`` view."""
        import pyopencl.array as cla

        return cla.Array(self._queue, shape=shape, dtype=dtype, data=slot_buf)

    def _enqueue_h2d(
        self,
        arg_name: str,
        slot_idx: int,
        host_arr: np.ndarray,
        wait_for: list[Any],
        prev_slot_h2d: list[Any],
    ) -> Any:
        """Enqueue a non-blocking H2D copy into ``(arg_name, slot_idx)``."""
        import pyopencl as cl

        slot_buf = self._slot_buffers[arg_name][slot_idx]
        if self._pinned:
            if prev_slot_h2d:
                cl.wait_for_events(prev_slot_h2d)
            _host_buf, mapped = self._pinned_slots[arg_name][slot_idx]
            nbytes = host_arr.nbytes
            pinned_slice = mapped[:nbytes]
            np.copyto(pinned_slice, host_arr.view(np.uint8).ravel())
            src = pinned_slice
        else:
            src = host_arr.ravel()
        return cl.enqueue_copy(
            self._transfer_queue,
            slot_buf,
            src,
            is_blocking=False,
            wait_for=wait_for or None,
        )

    def _enqueue_marker(self, wait_for: list[Any]) -> Any:
        import pyopencl as cl

        return cl.enqueue_marker(self._queue, wait_for=wait_for or None)

    def run(
        self,
        batches: Sequence[Mapping[str, Any]],
        *,
        fixed_kwargs: Mapping[str, Any] | None = None,
        step_kwargs: Sequence[Mapping[str, Any]]
        | Callable[[int], Mapping[str, Any]]
        | None = None,
        wait_for: Any = (),
        checking_once: Any = None,
        auto_events: bool = True,
    ) -> Any:
        """Stream ``batches`` through the kernel and return the final ``cl.Event``."""
        from loopty.backends.compiled import (
            _collect_arg_events,
            _dedup_events,
            _normalize_checking_once,
            _normalize_wait_for,
        )
        from loopty.backends.device_contract import invalidate_checked

        batch_list = list(batches)
        for idx, batch in enumerate(batch_list):
            if not isinstance(batch, Mapping):
                raise TypeError(
                    f"batches[{idx}] must be a mapping of argument names to arrays, "
                    f"got {type(batch).__name__}"
                )

        step_list: list[Mapping[str, Any]] | None = None
        step_fn: Callable[[int], Mapping[str, Any]] | None = None
        if step_kwargs is not None:
            if callable(step_kwargs):
                step_fn = step_kwargs
            else:
                step_list = list(step_kwargs)
                if len(step_list) != len(batch_list):
                    raise ValueError(
                        f"step_kwargs length ({len(step_list)}) must match "
                        f"batches length ({len(batch_list)})"
                    )

        once_key = (
            self._checking_once
            if checking_once is None
            else _normalize_checking_once(checking_once)
        )
        base_fixed = dict(fixed_kwargs) if fixed_kwargs is not None else {}

        init_wait = _normalize_wait_for(wait_for)
        if auto_events and base_fixed:
            _collect_arg_events(base_fixed, init_wait)
        init_wait = _dedup_events(init_wait)

        n_steps = len(batch_list)
        if n_steps == 0:
            marker = self._enqueue_marker(init_wait)
            self._last_event = marker
            return marker

        # Pre-scan batches to normalize host arrays and compute max byte sizes.
        parsed_steps: list[tuple[dict[str, np.ndarray], dict[str, Any]]] = []
        max_bytes: dict[str, int] = {}
        for batch in batch_list:
            streamed: dict[str, np.ndarray] = {}
            passthrough: dict[str, Any] = {}
            for name, val in batch.items():
                host_arr = _host_array_or_none(val)
                if host_arr is not None:
                    streamed[name] = host_arr
                    prev_max = max_bytes.get(name, 0)
                    if host_arr.nbytes > prev_max:
                        max_bytes[name] = host_arr.nbytes
                else:
                    passthrough[name] = val
            parsed_steps.append((streamed, passthrough))

        if max_bytes:
            self._ensure_slots(max_bytes)

        separate_queues = self._transfer_queue is not self._queue
        compute_evs: list[Any] = [None] * n_steps
        slot_h2d_evs: list[list[Any]] = [[] for _ in range(self._slots)]

        for c, (streamed, passthrough) in enumerate(parsed_steps):
            s = c % self._slots
            extra: Mapping[str, Any] = ()
            if step_fn is not None:
                extra = step_fn(c)
                if not isinstance(extra, Mapping):
                    raise TypeError(
                        f"step_kwargs({c}) must return a mapping, "
                        f"got {type(extra).__name__}"
                    )
            elif step_list is not None:
                extra = step_list[c]
                if not isinstance(extra, Mapping):
                    raise TypeError(
                        f"step_kwargs[{c}] must be a mapping, "
                        f"got {type(extra).__name__}"
                    )
            if extra:
                overlap = set(extra).intersection(streamed) | set(extra).intersection(
                    passthrough
                )
                if overlap:
                    dup = sorted(overlap)[0]
                    raise ValueError(
                        f"step {c}: argument {dup!r} provided in both batches "
                        "and step_kwargs"
                    )

            # H2D copy for slot s waits on compute_evs[c - slots] so we never
            # overwrite a device buffer still in use on the compute queue.
            copy_wait: list[Any] = []
            if c >= self._slots:
                prev_slot_compute = compute_evs[c - self._slots]
                if prev_slot_compute is not None:
                    copy_wait.append(prev_slot_compute)
            elif init_wait:
                copy_wait.extend(init_wait)
            copy_wait = _dedup_events(copy_wait)

            step_h2d: list[Any] = []
            step_host_refs: list[Any] = []
            call_kwargs: dict[str, Any] = dict(base_fixed)
            if extra:
                call_kwargs.update(extra)
            if passthrough:
                call_kwargs.update(passthrough)

            for arg_name, host_arr in streamed.items():
                slot_buf = self._slot_buffers[arg_name][s]
                if host_arr.nbytes > 0:
                    h2d_ev = self._enqueue_h2d(
                        arg_name, s, host_arr, copy_wait, slot_h2d_evs[s]
                    )
                    if h2d_ev is not None:
                        step_h2d.append(h2d_ev)
                    step_host_refs.append(host_arr)
                dev_view = self._make_device_view(
                    slot_buf, host_arr.shape, host_arr.dtype
                )
                if c >= self._slots and once_key != ():
                    invalidate_checked(dev_view)
                call_kwargs[arg_name] = dev_view

            if separate_queues and step_h2d and hasattr(self._transfer_queue, "flush"):
                self._transfer_queue.flush()

            self._in_flight_host_refs[s] = step_host_refs
            slot_h2d_evs[s] = step_h2d

            # Compute for step c waits on [h2d_ev[c], compute_ev[c - 1]]
            # (plus init_wait on c == 0 and any pending step_kwargs events).
            compute_wait: list[Any] = list(step_h2d)
            if c == 0 and init_wait:
                compute_wait.extend(init_wait)
            if c > 0 and compute_evs[c - 1] is not None:
                compute_wait.append(compute_evs[c - 1])
            if auto_events and extra:
                _collect_arg_events(extra, compute_wait)
            if auto_events and passthrough:
                _collect_arg_events(passthrough, compute_wait)
            compute_wait = _dedup_events(compute_wait)

            launch_kw: dict[str, Any] = {"wait_for": compute_wait or None}
            if self._supports_checking_once and once_key != ():
                launch_kw["checking_once"] = once_key
            if self._supports_auto_events:
                # Attach final compute event onto output device arrays on the
                # last step; earlier steps chain explicitly via compute_wait.
                launch_kw["auto_events"] = bool(auto_events and c == n_steps - 1)

            compute_ev = self._runner.launch(self._queue, **launch_kw, **call_kwargs)
            compute_evs[c] = compute_ev

            if separate_queues and hasattr(self._queue, "flush"):
                self._queue.flush()

        self._last_event = compute_evs[-1]
        return compute_evs[-1]


def stream_batches(
    sched_or_compiled: Any,
    queue: Any,
    batches: Sequence[Mapping[str, Any]],
    *,
    transfer_queue: Any = None,
    fixed_kwargs: Mapping[str, Any] | None = None,
    step_kwargs: Sequence[Mapping[str, Any]]
    | Callable[[int], Mapping[str, Any]]
    | None = None,
    checking_once: Any = (),
    wait_for: Any = (),
    slots: int = 2,
    pinned: bool = False,
) -> Any:
    """Execute ``sched_or_compiled`` over ``batches`` with N-slot async H2D streaming.

    Allocates only ``slots`` (default ``2``) reusable ping-pong device buffers
    per streamed host argument (sized to the maximum byte length across
    ``batches``), overlaps non-blocking H2D transfers on ``transfer_queue``
    with compute on ``queue``, chains OpenCL events to prevent slot overwrite
    and preserve in-place accumulation order, and returns the final ``cl.Event``.
    """
    stream = DoubleBufferedStream(
        sched_or_compiled,
        queue,
        transfer_queue=transfer_queue,
        slots=slots,
        pinned=pinned,
        checking_once=checking_once,
    )
    return stream.run(
        batches,
        fixed_kwargs=fixed_kwargs,
        step_kwargs=step_kwargs,
        wait_for=wait_for,
    )
