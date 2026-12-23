"""Loopty OpenCL stages for A @ (U @ B.T) on resident C-order FP64 matrices.

The rewrite evidence covers the retained mathematical intermediate. Each
manual stage is a separate kernel. Its hardware mapping is checked by Loopty,
while agreement of the composed launches needs an independent numerical test.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from lanky.check import import_path
from lanky.prelude import Real

from loopty import Arr, Fin, Schedule, kernel, reduce_sum
from loopty.backends.executor import emit_code


@kernel
def right(
    U: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    B: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    V: Arr[Fin[n], Fin[n], Real],  # noqa: F821
):
    for i, j in V.dom:
        V[i, j] = reduce_sum(B[j, k] * U[i, k] for k in U.dom[i])


@kernel
def left(
    A: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    V: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    Y: Arr[Fin[n], Fin[n], Real],  # noqa: F821
):
    for i, j in Y.dom:
        Y[i, j] = reduce_sum(A[i, k] * V[k, j] for k in A.dom[i])


# Work-group shape, reduction split, cooperative prefetch, private tile side.
_plans = {
    "tile16": ((16, 16), 1, False, 1),
    "wide32": ((32, 8), 1, False, 1),
    "unroll8": ((16, 16), 8, False, 1),
    "local16": ((16, 16), 16, True, 1),
    "reg32": ((8, 8), 8, True, 4),
    "reg64": ((16, 16), 16, True, 4),
}
variants = tuple(_plans)


def eligible(n):
    """List schedules that can cover this n without partial shared tiles."""
    if n < 1 or int(n) ** 2 > np.iinfo(np.int32).max:
        return ()
    return tuple(
        name
        for name, (_, lanes, shared, side) in _plans.items()
        if not shared or n % (lanes * side) == 0
    )


def _schedule(fn, variant):
    (width, height), unroll, _, side = _plans[variant]
    i, j = fn.i, fn.j
    result = Schedule(fn, target="opencl").tile(i, j, height * side, width * side)
    tags = {j.outer: "g.0", i.outer: "g.1"}
    for axis, size, lane in ((j, width, "l.0"), (i, height, "l.1")):
        if side > 1:
            result = result.split(axis.inner, size)
            tags[axis.inner.outer] = "unr"
            tags[axis.inner.inner] = lane
        else:
            tags[axis.inner] = lane
    result = result.tag(tags)
    if unroll > 1:
        result = result.split(fn.k, unroll).tag(fn.k.inner, "unr")
    result.require_buildable()
    return result


def _registers(unit):
    """Give each lane a private accumulator per output and share k across them."""
    import loopy as lp

    axes = ["i_inner_outer", "j_inner_outer"]
    unit = lp.privatize_temporaries_with_inames(unit, ",".join(axes))
    # Init and store each traverse the fragment once, outside the k loop.
    # Distinct inames let the scheduler put only updates inside the loop.
    for instruction, suffix in (("id:*_init", "_init"), ("id:S0", "_store")):
        unit = lp.duplicate_inames(unit, axes, within=instruction, suffix=suffix)
        unit = lp.tag_inames(unit, {axis + suffix: "unr" for axis in axes})
    return lp.prioritize_loops(unit, "k_outer,k_inner,i_inner_outer,j_inner_outer")


def _cooperative(schedule, n, variant):
    """Specialize complete square tiles, then prefetch both operands in Loopy.

    This manual backend transform follows the Loopty schedule checks and
    carries no additional proof status. Dropping tail work items would make
    barriers divergent, so only use full tiles here.
    """
    import loopy as lp

    from loopty.verify.isl_reading import declining

    _, lanes, _, side = _plans[variant]
    tile = lanes * side
    if n % tile:
        raise ValueError(f"{variant} requires a multiple of {tile}")
    with declining():
        unit = lp.realize_reduction(lp.fix_parameters(schedule.kernel, n=n))
        if side > 1:
            unit = _registers(unit)
        entry = unit.default_entrypoint
        # Prefetch sweeps both output and reduction axes. They are separate,
        # nonempty, independent rectangular domains in these two kernels.
        domain = entry.get_inames_domain(entry.all_inames())
        unit = unit.with_kernel(entry.copy(domains=[domain]))
        names = ("U", "B") if schedule.source is right else ("A", "V")
        for name, axis in zip(names, ("i_inner", "j_inner"), strict=True):
            y, x = name + "y", name + "x"
            sweep = [axis] if side == 1 else [axis + "_inner", axis + "_outer"]
            unit = lp.add_prefetch(
                unit,
                name,
                [*sweep, "k_inner"],
                dim_arg_names=[y, x],
                temporary_address_space=lp.AddressSpace.LOCAL,
                default_tag=None,
            )
            # V[k,j] is the only operand whose long tile axis is contiguous.
            tags = {y: "l.1", x: "l.0"}
            if side > 1:
                long_axis = x if name == "V" else y
                unit = lp.split_iname(
                    unit,
                    long_axis,
                    lanes,
                    outer_tag="unr",
                    inner_tag=tags.pop(long_axis),
                )
            unit = lp.tag_inames(unit, tags)
        unit = lp.add_inames_for_unused_hw_axes(unit)
        return lp.generate_code_v2(unit).device_code()


def _source(fn, variant, n):
    schedule = _schedule(fn, variant)
    if _plans[variant][2]:
        return _cooperative(schedule, n, variant)
    return emit_code(schedule)


def evidence():
    """Check the algebraic proposal and the individual launch schedules."""
    from benchmarks.experiments.egraphs import ContractionSearch, propose
    from loopty.verify.proof_gate import proof_gate

    bench = import_path(str(Path(__file__).with_name("sum_factorization.py")))
    base = Schedule(bench.dense, target="c")
    retained = propose(base, ContractionSearch(bench.dense.Y))
    if retained is None:
        raise ValueError("no replay of the retained contraction")
    args = bench.fixture()
    reason, strength, _ = proof_gate(
        retained.example(**args), base.example(**args).facts(), minimum="tested"
    )
    if reason:
        raise ValueError(reason)
    for variant in variants:
        for fn in (right, left):
            mapping = _schedule(fn, variant)
            facts = mapping.facts()
            if not facts or any(f.status.value != "decided" for f in facts):
                raise ValueError(f"undecided mapping for {variant} {fn.__name__}")
    return {
        "retained_rewrite": strength,
        "stage_mapping_facts": "decided",
        "scope": (
            "Separate Loopty stages. Manual prefetch, register tiling and device "
            "composition require numerical validation."
        ),
    }


def build(queue, data, variant):
    """Bind two launches once on a single in-order, resident-buffer queue.

    The caller owns queue synchronization and buffer lifetimes. Both the
    Python callable and native enqueue_specs use work-item counts.
    """
    import pyopencl as cl

    if queue.properties & cl.command_queue_properties.OUT_OF_ORDER_EXEC_MODE_ENABLE:
        raise ValueError("the two launches need an in-order queue")
    local, _, prefetch, side = _plans[variant]
    n = int(data["Y"].shape[0])
    if n < 1 or n * n > np.iinfo(np.int32).max:
        raise ValueError("expected positive matrices with int32 indexing")
    buffers = {}
    for name in "AUBVY":
        array = data[name]
        if (
            array.shape != (n, n)
            or array.dtype != np.float64
            or not array.flags.c_contiguous
            or array.offset
        ):
            raise ValueError(
                f"{name} must be a C-order square FP64 array at offset zero"
            )
        buffers[name] = array.data
    if len({buf.int_ptr for buf in buffers.values()}) != len(buffers):
        raise ValueError("expected independent allocations")
    extent = n // side
    grid = tuple((extent + size - 1) // size * size for size in local)
    specs = []
    for fn, names in ((right, "UBV"), (left, "AVY")):
        program = cl.Program(queue.context, _source(fn, variant, n)).build()
        bound = cl.Kernel(program, fn.__name__)
        args = [] if prefetch else [np.int32(n)]
        bound.set_args(*args, *(buffers[name] for name in names))
        specs.append((bound, grid, local))

    def enqueue():
        first = cl.enqueue_nd_range_kernel(queue, *specs[0])
        last = cl.enqueue_nd_range_kernel(queue, *specs[1])
        return first, last

    enqueue.enqueue_specs = tuple(specs)
    return enqueue
