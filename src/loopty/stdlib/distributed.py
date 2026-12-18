"""Translate equal-shaped dense kernels to overlapping first-axis strips.

Use evaluate(..., workers=(None, session)) for a single evaluation. For
repeated updates of a single field, advance keeps nonlocal strips resident.
The coordinator relays only the boundary rows named by the access maps.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from hashlib import sha256
from math import prod
from threading import Lock

import islpy as isl
import numpy as np
import pymbolic.primitives as p
from lanky.terms import structurally_equal

from loopty import Schedule
from loopty.contract import check_arguments, compiled_storage, resolve_sizes
from loopty.instructions import Group
from loopty.kernel import Kernel
from loopty.lower import expr_children
from loopty.stdlib.placement import _fixed, _slice, strips
from loopty.stdlib.workers import serve
from loopty.term import ArrType, Reduction


def _formula(expr, axes, names, *, projections=None):
    """Accept translated subscripts, never the index or global size as data."""
    if isinstance(expr, p.Subscript):
        if (
            not isinstance(expr.aggregate, p.Variable)
            or expr.aggregate.name not in names
        ):
            raise ValueError("expected a direct input read")
        indices = expr.index_tuple
        if projections is not None:
            if not structurally_equal(indices, projections[expr.aggregate.name]):
                raise ValueError("expected matching axes in the input read")
            return
        if len(indices) != len(axes):
            raise ValueError("expected matching input rank")
        for d, (index, axis) in enumerate(zip(indices, axes, strict=True)):
            if structurally_equal(index, axis):
                continue
            if isinstance(index, p.Sum) and len(index.children) == 2:
                a, b = index.children
                if structurally_equal(a, axis) and type(b) is int:
                    continue
            label = "row" if d == 0 else "column"
            raise ValueError(f"expected {label} index plus a constant offset")
        return
    if isinstance(expr, p.Variable | Reduction | p.Call):
        raise ValueError("cannot translate index or extent values, calls or reductions")
    for child in expr_children(expr):
        _formula(child, axes, names, projections=projections)


def _assignment(kernel):
    if not isinstance(kernel, Kernel):
        raise ValueError("pass a bare @kernel for automatic distribution")
    s = Schedule(kernel)
    t = s.term
    if len(t.stmts) != 1 or t.stmts[0].kind != "assign":
        raise ValueError("expected one direct assignment")
    stmt = t.stmts[0]
    output = stmt.assignee.array
    names = tuple(name for name, _ in t.params if name != output)
    axes = stmt.assignee.indices
    if (
        not names
        or not axes
        or len(axes) != len(stmt.inames)
        or any(
            not isinstance(x, p.Variable) or x.name != i
            for x, i in zip(axes, stmt.inames, strict=True)
        )
    ):
        raise ValueError("write the output in loop index order")
    return s, names, output


def _describe(kernel):
    s, names, output = _assignment(kernel)
    t = s.term
    stmt = t.stmts[0]
    axes = stmt.assignee.indices
    typ = dict(t.params)[output]
    if not isinstance(typ, ArrType) or not isinstance(typ.axes[0], p.Variable):
        raise ValueError("the row count must be a symbolic extent")
    count = typ.axes[0].name
    if any(
        not isinstance(a, ArrType)
        or a.domain is not None
        or a.layout is not None
        or any(a.ragged)
        or not structurally_equal(a.axes, typ.axes)
        for _, a in t.params
    ) or any(
        not (type(x) is int or isinstance(x, p.Variable) and x.name != count)
        for x in typ.axes[1:]
    ):
        raise ValueError("expected equal dense shapes with a separate row extent")
    _formula(stmt.expr, axes, names)
    # Match the mathematical definition even if two scripts expose the same
    # function name. The worker loads trusted code locally, never from this key.
    descriptor = (t.name, t.params, output, str(stmt.domain), str(stmt.expr))
    key = "rows_" + sha256(repr(descriptor).encode()).hexdigest()
    return s, names, output, key, count


def _take(x, bounds):
    start, stop = map(int, bounds)
    if not 0 <= start < stop <= len(x):
        raise ValueError("invalid boundary interval")
    return x[start:stop]


def _update(run, local, where, *halo):
    before = int(where[0])
    rows = (*halo[:before], local, *halo[before:])
    start = sum(map(len, halo[:before]))
    return run(np.concatenate(rows))[start : start + len(local)].copy()


def _native(schedule, names, output):
    call = schedule.compiled()
    lock = Lock()

    def run(*arrays):
        result = np.zeros(arrays[0].shape, dtype=call.dtypes[output])
        with lock:
            call(**dict(zip(names, arrays, strict=True)), **{output: result})
        return result

    return run


def serve_kernel(script, kernel):
    """Use on the --worker branch of a trusted script with a single kernel."""
    s, names, output, key, _ = _describe(kernel)
    run = _native(s, names, output)
    ops = {key: run}
    if len(names) == 1:
        ops[key + "_take"] = _take
        ops[key + "_update"] = lambda *args: _update(run, *args)
    serve(script, ops)


@dataclass(frozen=True)
class _Piece:
    index: int
    owned: slice
    window: slice
    before: int
    halo: tuple[tuple[int, int, int], ...]


def _pieces(s, output, count, cuts, sizes, shape, names, whole_rows):
    k = s.source
    axis = getattr(k, s.term.stmts[0].inames[0])
    group = Group("rows", tuple(f"part{i}" for i in range(len(cuts) - 1)))
    plan = strips(
        s,
        at=axis,
        group=group,
        cuts=cuts,
        sizes=sizes,
        owners={getattr(k, name): 0 for name in names},
    )
    for part in plan.work:
        a, b = part.start, part.stop
        if a == b:
            continue
        # A sender may be more than one worker away for short strips.
        # Transfer whole contiguous rows only. Only widen by explicit request.
        spans = set()
        for move in part.copies:
            first = move.cells.dim_min_val(0).to_python()
            stop = move.cells.dim_max_val(0).to_python() + 1
            if not whole_rows and move.count != (stop - first) * prod(shape[1:]):
                raise ValueError("expected complete contiguous boundary rows")
            spans.add((first, stop, move.source.index))
        rows = sorted(spans | {(a, b, part.worker.index)})
        if any(x[1] != y[0] for x, y in zip(rows, rows[1:])):
            raise ValueError("expected contiguous strips and halos")
        start, end = rows[0][0], rows[-1][1]

        # A guard can change its meaning at an artificial boundary. Prove
        # the exact local write set, translated back and cropped to owned
        # rows, equals the global one. Every write names the loop instance.
        local = _fixed(s, (axis,), {**sizes, count: end - start}).writes[output].range()
        tail = "".join(f", d{i}" for i in range(1, len(shape)))
        shift = isl.Map(f"{{ [d0{tail}] -> [d0+{start}{tail}] }}")
        actual = _slice(local.apply(shift), 0, a, b)
        if not actual.is_equal(part.writes[output]):
            raise ValueError("local bounds change the guarded writes")
        halo = tuple((src, i - cuts[src], j - cuts[src]) for i, j, src in sorted(spans))
        yield _Piece(
            part.worker.index,
            slice(a, b),
            slice(start, end),
            sum(i < a for i, _, _ in spans),
            halo,
        )


def _plan(description, inputs, workers, cuts, *, whole_rows=False):
    s, names, output, key, count = description
    if inputs.keys() != set(names):
        raise TypeError(f"expected inputs {names}")
    arrays = tuple(inputs[name] for name in names)
    if any(not isinstance(a, np.ndarray) or not a.size for a in arrays):
        raise ValueError("expected nonempty numpy arrays")
    types = dict(s.term.params)
    check_arguments({name: types[name] for name in names}, inputs)
    sizes = resolve_sizes(types, inputs)
    n = sizes[count]
    if not workers:
        raise ValueError("supply at least one worker")
    if cuts is None:
        cuts = tuple(
            (i * n + len(workers) - 1) // len(workers) for i in range(len(workers) + 1)
        )
    if len(cuts) != len(workers) + 1 or cuts[0] != 0 or cuts[-1] != n:
        raise ValueError("cuts must partition the first axis, one interval per worker")
    parts = tuple(
        _pieces(s, output, count, cuts, sizes, arrays[0].shape, names, whole_rows)
    )
    run = _native(s, names, output) if None in workers else None
    return arrays, parts, key, run


def _evaluate(kernel, workers, inputs):
    description = _describe(kernel)
    arrays, parts, key, run = _plan(description, inputs, workers, None)
    s, _, output, _, _ = description
    dtype = compiled_storage(dict(s.term.params)[output].dtype)

    def job(part):
        worker = workers[part.index]
        data = [np.ascontiguousarray(a[part.window]) for a in arrays]
        y = run(*data) if worker is None else worker.invoke(key, *data)
        if y.shape != data[0].shape or y.dtype != dtype:
            raise ValueError("unexpected worker result shape or dtype")
        a = part.owned.start - part.window.start
        return y[a : a + part.owned.stop - part.owned.start]

    with ThreadPoolExecutor(len(parts)) as pool:
        return np.concatenate(list(pool.map(job, parts)))


def advance(kernel, initial, *, workers, steps, cuts=None, whole_rows=False):
    """Iterate a single-field kernel, relaying boundary rows via the coordinator.

    Workers are ordered connected sessions. None selects the local CPU.
    Each step starts from a zero-filled output, including untouched cells.
    Cuts are optional nondecreasing row boundaries including 0 and len(initial).
    Set whole_rows=True to allow sending the entire row interval that
    covers each request, including cells the recipient does not read.
    """
    if type(whole_rows) is not bool:
        raise TypeError("whole_rows must be boolean")
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be positive")
    description = _describe(kernel)
    _, names, output, _, _ = description
    if (
        len(names) != 1
        or dict(kernel.term.params)[names[0]].dtype
        != dict(kernel.term.params)[output].dtype
    ):
        raise ValueError("advance needs one same-type input and output")
    _, parts, key, run = _plan(
        description, {names[0]: initial}, workers, cuts, whole_rows=whole_rows
    )
    state = {}
    # Each thread records its own new handle immediately. If a sibling
    # fails, pool.map may never return this handle to the coordinator.
    live = {p.index: set() for p in parts}
    try:
        with ThreadPoolExecutor(len(parts)) as pool:
            for part in parts:
                i = part.index
                w = workers[i]
                data = initial[part.owned]
                state[i] = data.copy() if w is None else w.put(data)
                if w is not None:
                    live[i].add(state[i])

            def take(src, a, b):
                w = workers[src]
                if w is None:
                    return state[src][a:b]
                return w.invoke(
                    key + "_take", state[src], np.array([a, b], dtype=np.int64)
                )

            def update(part):
                i = part.index
                w = workers[i]
                where = np.array([part.before], dtype=np.int64)
                args = (state[i], where, *(take(*entry) for entry in part.halo))
                if w is None:
                    return _update(run, *args)
                handle = w.invoke(key + "_update", *args, keep=True)
                live[i].add(handle)
                if handle.shape != state[i].shape or handle.dtype != state[i].dtype:
                    raise ValueError("unexpected worker result shape or dtype")
                return handle

            for _ in range(steps):
                following = dict(zip(state, pool.map(update, parts), strict=True))
                for i in state:
                    if workers[i] is not None:
                        workers[i].release(state[i])
                        live[i].remove(state[i])
                state.update(following)
            return np.concatenate(
                [
                    value if workers[i] is None else workers[i].get(value)
                    for i, value in state.items()
                ]
            )
    finally:
        for i, handles in live.items():
            for handle in handles:
                # A lost session already invalidated all of its handles.
                with suppress(ConnectionError):
                    workers[i].release(handle)
