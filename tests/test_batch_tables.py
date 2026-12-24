"""``batch`` over kernels with tables, rows of different lengths and scratch.

Each result is compared with one call for each right-hand side: a batch runs
every call's operations in the order the call runs them. The bits are the same
where the compiler fuses no product and sum, which holds for ``Real.exact``
arrays on the C target and on OpenCL. OpenCL may fuse for the others.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    reduce_sum,
    scratch,
)
from loopty.schedule import IllegalCast

pytest.importorskip("loopy")

box, mode, shift = dims("box mode shift")


@kernel
def translate(
    near: Arr[box, Ragged("list"), Fin[box]],
    by: Arr[box, Ragged("list"), Fin[shift]],
    T: Arr[shift, mode, mode, np.float64],
    src: Arr[box, mode, np.float64],
    dst: Arr[box, mode, np.float64],
):
    for b, i in dst.dom:
        dst[b, i] = reduce_sum(
            T[by[b, e], i, j] * src[near[b, e], j]
            for e in near.dom[b]
            for j in dst.dom[b]
        )


@kernel
def exact_translate(
    near: Arr[box, Ragged("list"), Fin[box]],
    by: Arr[box, Ragged("list"), Fin[shift]],
    T: Arr[shift, mode, mode, Real.exact],
    src: Arr[box, mode, Real.exact],
    dst: Arr[box, mode, Real.exact],
):
    for b, i in dst.dom:
        dst[b, i] = reduce_sum(
            T[by[b, e], i, j] * src[near[b, e], j]
            for e in near.dom[b]
            for j in dst.dom[b]
        )


@kernel
def with_scratch(
    near: Arr[box, Ragged("list"), Fin[box]],
    by: Arr[box, Ragged("list"), Fin[shift]],
    T: Arr[shift, 3, 3, np.float64],
    src: Arr[box, 3, np.float64],
    dst: Arr[box, 3, np.float64],
):
    for b in Fin[box]:
        total = scratch((3,), dtype=np.float64)
        for i in Fin[3]:
            total[i] = 0.0
        for e in near.dom[b]:
            for i in Fin[3]:
                total[i] += reduce_sum(
                    T[by[b, e], i, j] * src[near[b, e], j] for j in Fin[3]
                )
        for i in Fin[3]:
            dst[b, i] = total[i]


def tables(lengths=(2, 0, 3, 1, 3)):
    rng = np.random.default_rng(len(lengths))
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(int)
    count = offsets[-1]
    return {
        "near": Rows(rng.integers(0, max(len(lengths), 1), count), offsets=offsets),
        "by": Rows(rng.integers(0, 4, count), offsets=offsets),
        "T": rng.standard_normal((4, 3, 3)),
    }


def one_by_one(knl, given, src):
    """A call for each right-hand side, on the last axis of ``src``."""
    call, out = Schedule(knl, target="c").compiled(), np.full(src.shape, np.nan)
    for r in range(src.shape[-1]):
        dst = np.full(src.shape[:-1], np.nan)
        call(**given, src=src[..., r].copy(), dst=dst)
        out[..., r] = dst
    return out


def agrees(schedule, knl, count, *, lengths=(2, 0, 3, 1, 3), leading=False, call=None):
    given = tables(lengths)
    src = np.random.default_rng(1).standard_normal((len(lengths), 3, count))
    x = np.moveaxis(src, -1, 0).copy() if leading else src
    dst = np.full(x.shape, np.nan)
    (call or schedule.compiled())(**given, src=x, dst=dst)
    dst = dst if not leading else np.moveaxis(dst, 0, -1)
    np.testing.assert_array_equal(dst, one_by_one(knl, given, src))


def test_tables_and_index_arrays_are_shared_without_being_named():
    lifted = translate.batch("rhs", 8)
    assert lifted.shared_arrays == {"near", "by", "T"}
    assert lifted.batched_arrays == {"src", "dst"}


@pytest.mark.parametrize("knl", [translate, with_scratch])
@pytest.mark.parametrize("layout", ["trailing", "leading"])
def test_plain_batch_is_one_call_for_each_side(knl, layout):
    lifted = Schedule(knl.batch("rhs", "K", layout=layout), target="c")
    for count in (0, 1, 5):
        agrees(lifted, knl, count, leading=layout == "leading")
    agrees(lifted, knl, 3, lengths=(), leading=layout == "leading")


@pytest.mark.parametrize("knl", [translate, with_scratch])
def test_lanes_over_a_trailing_axis(knl):
    lifted = knl.batch("rhs", 8)
    lanes = Schedule(lifted, target="c").parallel(lifted.b).simd(lifted.rhs)
    agrees(lanes, knl, 8)

    lifted = knl.batch("rhs", "K")
    strips = Schedule(lifted, target="c").vectorize(lifted.rhs, 4)
    for count in (0, 3, 8, 9):
        agrees(strips, knl, count)


def test_the_axis_may_run_inside_the_sum():
    lifted = translate.batch("rhs", 8)
    inside = (
        Schedule(lifted, target="c")
        .interchange(lifted.e, lifted.rhs, accumulate=True)
        .simd(lifted.rhs)
    )
    agrees(inside, translate, 8)


def test_the_handle_of_the_axis_is_every_nest_of_it():
    lifted = with_scratch.batch("rhs", 8)
    assert len(lifted.rhs) > 1
    lanes = Schedule(lifted, target="c").simd(lifted.rhs)
    tagged = {name for name, tag in lanes.tags.items() if tag == "lanes"}
    assert tagged == {name for name in lanes.order if name.startswith("rhs")}
    with pytest.raises(ValueError, match="name one"):
        Schedule(lifted, target="c").interchange(lifted.rhs, lifted.e)


def test_native_run_agrees():
    given = tables()
    src = np.random.default_rng(1).standard_normal((5, 3, 4))
    dst = np.full(src.shape, np.nan)
    native = {**given, "near": given["near"].numpy(), "by": given["by"].numpy()}
    translate.batch("rhs", "K")(**native, src=src, dst=dst)
    np.testing.assert_allclose(dst, one_by_one(translate, given, src), rtol=1e-14)


@pytest.mark.parametrize("target", ["opencl", "cuda"])
@pytest.mark.parametrize("layout", ["trailing", "leading"])
@pytest.mark.parametrize("knl", [translate, with_scratch])
def test_device_code_keeps_the_tables_shared(knl, layout, target):
    from loopty.backends.executor import emit_code

    lifted = knl.batch("rhs", 8, layout=layout)
    text = emit_code(Schedule(lifted, target=target).on_groups(lifted.b))
    reads = re.findall(r"\bT\[(.*?)\] \*", text)
    assert reads and not any("rhs" in where for where in reads)


def on_a_device(schedule, given, src):
    """What a launch on the first OpenCL device writes."""
    cl = pytest.importorskip("pyopencl")
    pytest.importorskip("pyopencl.array")
    try:
        queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    except cl.Error as error:
        pytest.skip(f"no OpenCL device: {error}")

    def there(value):
        if isinstance(value, Rows):
            return Rows(there(value.values), offsets=there(value.offsets))
        return cl.array.to_device(queue, value)

    dst = there(np.zeros(src.shape))
    sent = {name: there(value) for name, value in given.items()}
    schedule.launch(queue, **sent, src=there(src), dst=dst)
    return dst.get()


def device_runs(knl):
    """The batch on a device, a launch for each side, and a C call for each side."""
    given = tables()
    src = np.random.default_rng(1).standard_normal((5, 3, 8))
    lifted = knl.batch("rhs", 8)
    plan = Schedule(lifted, target="opencl").on_groups(lifted.b).on_items(lifted.rhs)
    one = Schedule(knl, target="opencl").on_groups(knl.b)
    launches = [on_a_device(one, given, src[..., r].copy()) for r in range(8)]
    batch = on_a_device(plan, given, src)
    return batch, np.stack(launches, axis=-1), one_by_one(knl, given, src)


def test_a_device_gives_the_bits_of_each_call_for_exact_arrays():
    batch, launches, calls = device_runs(exact_translate)
    np.testing.assert_array_equal(batch, launches)
    np.testing.assert_array_equal(batch, calls)


def test_a_device_may_round_otherwise_for_the_other_arrays():
    """OpenCL may fuse ``acc + T * src`` and round once, in each build as it likes."""
    batch, launches, calls = device_runs(translate)
    np.testing.assert_allclose(batch, launches, rtol=0, atol=1e-14)
    np.testing.assert_allclose(batch, calls, rtol=0, atol=1e-14)


def test_the_host_isa_gives_the_bits_of_each_call_for_exact_arrays():
    lifted = exact_translate.batch("rhs", 8)
    lanes = Schedule(lifted, target="c").parallel(lifted.b).simd(lifted.rhs)
    agrees(lanes.with_host_isa(), exact_translate, 8)
    agrees(lanes, exact_translate, 8, call=lanes.compile_c())


def test_refusals_say_what_to_write():
    with pytest.raises(IllegalCast, match=r"shared_arrays=\('near', 'by', 'T'\)"):
        translate.batch("rhs", 8, shared_arrays=(translate.T,))

    @kernel
    def rows(val: Arr[box, Ragged("list"), np.float64]):
        for b in Fin[box]:
            for e in val.dom[b]:
                val[b, e] = 1.0

    with pytest.raises(IllegalCast, match="rows of different lengths"):
        rows.batch("rhs", 8)


def test_a_sum_with_a_condition():
    @kernel
    def rest(x: Arr[box, np.int64], y: Arr[box, np.int64]):
        for b in Fin[box]:
            y[b] += reduce_sum(x[p] for p in y.dom if p != 0)

    x, y = np.arange(12).reshape(4, 3), np.ones((4, 3), dtype=np.int64)
    Schedule(rest, target="c").batch("copy", 3).compiled()(x=x, y=y)
    np.testing.assert_array_equal(y, np.tile(1 + x[1:].sum(axis=0), (4, 1)))


def test_a_loop_between_two_statements_ends_the_loop_of_the_axis():
    @kernel
    def last(a: Arr[box, mode, np.float64], y: Arr[box, np.float64]):
        for b in Fin[box]:
            w = scratch((1,), dtype=np.float64)
            w[0] = 1.0
            for j in Fin[mode]:
                w[0] = a[b, j]
            y[b] = w[0]

    a = np.random.default_rng(0).standard_normal((4, 5, 3))
    y = np.zeros((4, 3))
    Schedule(last, target="c").batch(
        "copy", 3, shared_arrays=()
    ).compiled()(a=a, y=y)
    np.testing.assert_array_equal(y, a[:, -1])
