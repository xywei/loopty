"""Run pointwise kernel chains and optional trailing sums on dense blocks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice
from threading import Lock

import islpy as isl
import numpy as np
import pymbolic.primitives as p
from lanky.terms import structurally_equal

from loopty import Schedule
from loopty.ir.contract import compiled_storage
from loopty.ir.expr import VAR_TYPES
from loopty.ir.kernel import Kernel
from loopty.ir.term import Reduction
from loopty.schedule.recipes._common import (
    check_bool,
    check_direct_indices,
    check_ints,
    is_dense_arr,
)
from loopty.schedule.recipes.distributed import _formula
from loopty.verify.named import as_isl_set


def blocks(shape, block):
    """Yield disjoint slices in lexicographic order, clipping the last on each axis."""
    if not shape or len(shape) != len(block):
        raise ValueError("supply a positive shape and one positive block size per axis")
    check_ints(
        (*shape, *block),
        "supply a positive shape and one positive block size per axis",
    )
    axes = tuple(zip(shape, block, strict=True))

    def visit(prefix):
        if len(prefix) == len(axes):
            yield prefix
            return
        n, b = axes[len(prefix)]
        for a in range(0, n, b):
            yield from visit((*prefix, slice(a, min(a + b, n))))

    return visit(())


def _full(domain, axes):
    params = ", ".join(f"p{i}" for i in range(len(axes)))
    dims = ", ".join(f"d{i}" for i in range(len(axes)))
    bounds = " and ".join(f"0 <= d{i} < p{i}" for i in range(len(axes)))
    box = isl.Set(f"[{params}] -> {{ [{dims}] : {bounds} }}")
    for i, a in enumerate(axes):
        box = box.set_dim_name(isl.dim_type.param, i, a.name)
    if not as_isl_set(domain).is_equal(box):
        raise ValueError("the kernel must visit the entire dense block")


@dataclass(frozen=True)
class _Input:
    dtype: object
    axes: tuple[int, ...]

    def select(self, values):
        return tuple(values[i] for i in self.axes)


@dataclass(frozen=True)
class _Result:
    dtype: object
    reduction: Reduction | None

    def select(self, axes):
        return axes if self.reduction is None else axes[:-1]


def _check_output(stmt, source, target, inputs):
    if stmt.kind != "assign" or stmt.guard is not None:
        raise ValueError("expected an unguarded assignment")
    indices = check_direct_indices(stmt)
    red = stmt.expr if isinstance(stmt.expr, Reduction) else None
    result = _Result(target.dtype, red)
    if not structurally_equal(target.axes, result.select(source.axes)):
        raise ValueError("expected a pointwise map or trailing reduction")
    _full(stmt.domain, target.axes)
    if red is not None:
        if red.op != "sum" or len(red.inames) != 1 or red.clause is not None:
            raise ValueError("expected an unfiltered sum over the last axis")
        _full(red.domain, source.axes)
        indices = (*indices, p.Variable(red.inames[0]))
    _formula(
        red.body if red is not None else stmt.expr,
        indices,
        inputs,
        projections={name: spec.select(indices) for name, spec in inputs.items()},
    )
    return result


@dataclass(frozen=True)
class _Stage:
    schedule: Schedule
    rank: int
    inputs: dict
    outputs: dict

    def compile(self):
        call, lock = self.schedule.compiled(), Lock()

        def run(*arrays):
            args = dict(zip(self.inputs, arrays, strict=True))
            shape = max(arrays, key=lambda a: a.ndim).shape
            out = {
                name: np.empty(spec.select(shape), dtype=call.dtypes[name])
                for name, spec in self.outputs.items()
            }
            with lock:
                call(**args, **out)
            return out

        return run


def _stage(kernel):
    if not isinstance(kernel, Kernel):
        raise ValueError("pass a bare @kernel for automatic distribution")
    s = Schedule(kernel)
    t = s.term
    params = dict(t.params)
    writes = {stmt.assignee.array for stmt in t.stmts}
    names = tuple(name for name in params if name not in writes)
    if not writes or len(writes) != len(t.stmts) or not writes <= params.keys():
        raise ValueError("expected one assignment per output")
    if not names or any(not is_dense_arr(a) for a in params.values()):
        raise ValueError("expected dense input and output arrays")
    source = max((params[name] for name in names), key=lambda a: a.ndim)
    rank = len(source.axes)
    if (
        not rank
        or any(not isinstance(a, VAR_TYPES) for a in source.axes)
        or len({a.name for a in source.axes}) != rank
    ):
        raise ValueError("use a distinct symbolic extent per axis")
    axes = {a.name: i for i, a in enumerate(source.axes)}
    inputs = {}
    for name in names:
        typ = params[name]
        if not typ.axes or any(
            not isinstance(a, VAR_TYPES) or a.name not in axes for a in typ.axes
        ):
            raise ValueError("all inputs must use axes of a full-shaped input")
        positions = tuple(axes[a.name] for a in typ.axes)
        if positions != tuple(sorted(set(positions))):
            raise ValueError("input axes must follow the full-shaped input")
        inputs[name] = _Input(typ.dtype, positions)
    outputs = {
        stmt.assignee.array: _check_output(
            stmt, source, params[stmt.assignee.array], inputs
        )
        for stmt in t.stmts
    }
    return _Stage(s, rank, inputs, outputs)


class TileProgram:
    """Connect dense pointwise kernels and terminal last-axis sums by name."""

    def __init__(self, *kernels):
        if not kernels:
            raise ValueError("supply at least one kernel")
        self._stages = tuple(map(_stage, kernels))
        self._rank = self._stages[0].rank
        positional = all(
            len(s.inputs) == len(s.outputs) == 1 for s in self._stages
        ) and all(
            next(iter(s.outputs.values())).reduction is None for s in self._stages[:-1]
        )
        inputs, produced, terminal, bindings = {}, {}, {}, []
        for i, stage in enumerate(self._stages):
            sources = (
                tuple(self._stages[i - 1].outputs)
                if positional and i
                else tuple(stage.inputs)
            )
            if stage.rank != self._rank or (
                i and not (set(sources) & (inputs.keys() | produced.keys()))
            ):
                raise ValueError("compose kernels with matching inputs and ranks")
            for name, spec in zip(sources, stage.inputs.values(), strict=True):
                if name in produced:
                    value = produced[name]
                    if (
                        value.reduction is not None
                        or value.dtype != spec.dtype
                        or len(spec.axes) != self._rank
                    ):
                        raise ValueError("expected a matching pointwise intermediate")
                    terminal.pop(name, None)
                elif inputs.setdefault(name, spec) != spec:
                    raise ValueError("conflicting input types")
            if not positional and stage.outputs.keys() & (
                inputs.keys() | produced.keys()
            ):
                raise ValueError(
                    "use distinct names for inputs and each produced array"
                )
            produced.update(stage.outputs)
            terminal.update(stage.outputs)
            bindings.append(sources)
        self._inputs, self._outputs, self._bindings = inputs, terminal, tuple(bindings)
        tags = tuple(
            (
                t.name,
                t.params,
                tuple((stmt.assignee.array, str(stmt.expr)) for stmt in t.stmts),
            )
            for t in (stage.schedule.term for stage in self._stages)
        )
        self._key = "blocks_" + sha256(repr(tags).encode()).hexdigest()

    @property
    def input_names(self):
        return tuple(self._inputs)

    @property
    def output_names(self):
        return tuple(self._outputs)

    def compiled(self):
        """Compile a block function with positional arguments in input_names order."""
        calls = tuple(s.compile() for s in self._stages)

        def run(*arrays):
            values = dict(zip(self._inputs, arrays, strict=True))
            for call, sources in zip(calls, self._bindings, strict=True):
                values.update(call(*(values[n] for n in sources)))
            results = tuple(values[n] for n in self._outputs)
            return results[0] if len(results) == 1 else results

        return run

    def serve(self, script):
        """Register this complete chain from a trusted worker script."""
        from loopty.runtime.workers import serve

        serve(script, {self._key: self.compiled()})

    def run(self, *arrays, block, workers=(None,), reassociate=False, **inputs):
        """Assign blocks round-robin. None selects local execution."""
        if len(self._inputs) == 1 and inputs.keys() == {"data"}:
            arrays, inputs = (*arrays, inputs["data"]), {}
        if inputs:
            if arrays or inputs.keys() != self._inputs.keys():
                raise ValueError(f"expected inputs {self.input_names}")
            arrays = tuple(inputs[n] for n in self._inputs)
        if (
            not workers
            or len(arrays) != len(self._inputs)
            or any(
                not isinstance(x, np.ndarray)
                or x.ndim != len(spec.axes)
                or x.dtype != compiled_storage(spec.dtype)
                for x, spec in zip(arrays, self._inputs.values(), strict=True)
            )
        ):
            raise ValueError(
                "supply workers and arrays matching kernel ranks and dtypes"
            )
        check_bool(reassociate, "reassociate must be a boolean")
        shape = max(arrays, key=lambda a: a.ndim).shape
        operands = tuple(zip(arrays, self._inputs.values(), strict=True))
        if any(x.shape != spec.select(shape) for x, spec in operands):
            raise ValueError("inconsistent named input shapes")
        windows, results = blocks(shape, block), {}
        for name, spec in self._outputs.items():
            dtype = compiled_storage(spec.dtype)
            if spec.reduction is not None and block[-1] < shape[-1]:
                if spec.reduction.exactness == "exact" or not reassociate:
                    raise ValueError(
                        "split sums require a nonexact contract and reassociate=True"
                    )
                if dtype != np.dtype("float64"):
                    raise ValueError("split sums require float64 output")
            results[name] = np.empty(spec.select(shape), dtype=dtype)
        local = self.compiled() if None in workers else None

        def job(worker, window):
            args = tuple(
                np.ascontiguousarray(x[spec.select(window)]) for x, spec in operands
            )
            return local(*args) if worker is None else worker.invoke(self._key, *args)

        with ThreadPoolExecutor(len(workers)) as pool:
            while wave := tuple(islice(windows, len(workers))):
                replies = pool.map(job, workers, wave)
                for window, reply in zip(wave, replies, strict=True):
                    values = reply if isinstance(reply, tuple) else (reply,)
                    if len(values) != len(results):
                        raise ValueError("unexpected block result count")
                    for (name, spec), y in zip(
                        self._outputs.items(), values, strict=True
                    ):
                        dest = results[name][spec.select(window)]
                        if (
                            not isinstance(y, np.ndarray)
                            or y.shape != dest.shape
                            or y.dtype != dest.dtype
                        ):
                            raise ValueError("unexpected block shape or dtype")
                        if spec.reduction is None or window[-1].start == 0:
                            dest[...] = y
                        else:
                            dest += y
        return next(iter(results.values())) if len(results) == 1 else results
