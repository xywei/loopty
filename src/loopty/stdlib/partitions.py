"""Run pointwise kernel chains and optional trailing sums on dense blocks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
from itertools import islice

import islpy as isl
import numpy as np
import pymbolic.primitives as p
from lanky.terms import structurally_equal

from loopty import Schedule
from loopty.contract import compiled_storage
from loopty.named import as_isl_set
from loopty.stdlib.distributed import _assignment, _formula, _native
from loopty.stdlib.workers import serve
from loopty.term import ArrType, Reduction


def blocks(shape, block):
    """Yield disjoint slices in lexicographic order, clipping the last on each axis."""
    if (
        not shape
        or len(shape) != len(block)
        or any(type(n) is not int or n < 1 for n in (*shape, *block))
    ):
        raise ValueError("supply a positive shape and one positive block size per axis")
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
    # Compare against the declared rectangular domain, including axis order.
    params = ", ".join(f"p{i}" for i in range(len(axes)))
    dims = ", ".join(f"d{i}" for i in range(len(axes)))
    bounds = " and ".join(f"0 <= d{i} < p{i}" for i in range(len(axes)))
    box = isl.Set(f"[{params}] -> {{ [{dims}] : {bounds} }}")
    for i, a in enumerate(axes):
        box = box.set_dim_name(isl.dim_type.param, i, a.name)
    if not as_isl_set(domain).is_equal(box):
        raise ValueError("the kernel must visit the entire dense block")


@dataclass(frozen=True)
class _Stage:
    schedule: Schedule
    source: str
    output: str
    rank: int
    input_type: object
    output_type: object
    reduction: Reduction | None

    def compile(self):
        return _native(
            self.schedule,
            (self.source,),
            self.output,
            reduce_last=self.reduction is not None,
        )


def _stage(kernel):
    s, names, output = _assignment(kernel)
    t = s.term
    stmt = t.stmts[0]
    if (
        len(names) != 1
        or stmt.guard is not None
        or any(
            not isinstance(a, ArrType) or a.domain is not None or any(a.ragged)
            for _, a in t.params
        )
    ):
        raise ValueError("expected one dense input and an unguarded assignment")
    source = dict(t.params)[names[0]]
    target = dict(t.params)[output]
    rank = len(source.axes)
    if (
        not rank
        or any(not isinstance(a, p.Variable) for a in source.axes)
        or len({a.name for a in source.axes}) != rank
    ):
        raise ValueError("use a distinct symbolic extent per axis")
    red = stmt.expr if isinstance(stmt.expr, Reduction) else None
    expected = source.axes if red is None else source.axes[:-1]
    if not structurally_equal(target.axes, expected):
        raise ValueError("expected a pointwise map or trailing reduction")
    _full(stmt.domain, target.axes)
    indices = stmt.assignee.indices
    if red is not None:
        if red.op != "sum" or len(red.inames) != 1 or red.clause is not None:
            raise ValueError("expected an unfiltered sum over the last axis")
        _full(red.domain, source.axes)
        indices = (*indices, p.Variable(red.inames[0]))
    _formula(red.body if red is not None else stmt.expr, indices, names, offsets=False)
    return _Stage(s, names[0], output, rank, source.dtype, target.dtype, red)


class TileProgram:
    """Compose unary pointwise kernels and optionally end with a last-axis sum.

    Every worker compiles the same chain. Intermediate arrays stay on that
    worker. The coordinator assembles blocks and adds partials in axis order.
    """

    def __init__(self, *kernels):
        if not kernels:
            raise ValueError("supply at least one kernel")
        self._stages = tuple(map(_stage, kernels))
        for a, b in zip(self._stages, self._stages[1:]):
            if (
                a.reduction is not None
                or a.rank != b.rank
                or a.output_type != b.input_type
            ):
                raise ValueError("compose matching maps before any reduction")
        tags = tuple(
            (t.name, t.params, str(t.stmts[0].expr))
            for t in (stage.schedule.term for stage in self._stages)
        )
        self._key = "blocks_" + sha256(repr(tags).encode()).hexdigest()

    def compiled(self):
        """Build the same single-block implementation on any local worker."""
        calls = tuple(s.compile() for s in self._stages)

        def run(x):
            for call in calls:
                x = call(x)
            return x

        return run

    def serve(self, script):
        """Register this complete chain from a trusted worker script."""
        serve(script, {self._key: self.compiled()})

    def run(self, data, *, block, workers=(None,), reassociate=False):
        """Assign successive blocks round-robin. None denotes local execution.

        Splitting the sum changes parentheses and needs explicit permission.
        Exact reductions always stay whole. At most one wave is in flight.
        """
        first, last = self._stages[0], self._stages[-1]
        if (
            not workers
            or not isinstance(data, np.ndarray)
            or data.ndim != first.rank
            or data.dtype != compiled_storage(first.input_type)
        ):
            raise ValueError(
                "supply workers and a dense array matching the kernel rank and dtype"
            )
        if type(reassociate) is not bool:
            raise TypeError("reassociate must be a boolean")
        windows = blocks(data.shape, block)
        red = last.reduction
        if red is not None and block[-1] < data.shape[-1]:
            if red.exactness == "exact" or not reassociate:
                raise ValueError(
                    "split sums require a nonexact contract and reassociate=True"
                )
            if compiled_storage(last.output_type) != np.dtype("float64"):
                raise ValueError("split sums require float64 output")
        shape = data.shape if red is None else data.shape[:-1]
        result = np.empty(shape, dtype=compiled_storage(last.output_type))
        local = self.compiled() if None in workers else None

        def job(worker, window):
            x = np.ascontiguousarray(data[window])
            return local(x) if worker is None else worker.invoke(self._key, x)

        with ThreadPoolExecutor(len(workers)) as pool:
            while wave := tuple(islice(windows, len(workers))):
                replies = pool.map(job, workers, wave)
                for window, y in zip(wave, replies, strict=True):
                    dest = result[window if red is None else window[:-1]]
                    if (
                        not isinstance(y, np.ndarray)
                        or y.shape != dest.shape
                        or y.dtype != dest.dtype
                    ):
                        raise ValueError("unexpected block shape or dtype")
                    if red is None or window[-1].start == 0:
                        dest[...] = y
                    else:
                        dest += y
        return result
