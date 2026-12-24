"""Leaving out the stage that only copies a buffer into another layout."""

from __future__ import annotations

import shutil

import numpy as np
import pytest

from loopty import (
    Arr,
    BufferSpec,
    Fin,
    IllegalCast,
    LoopStage,
    Pipeline,
    Schedule,
    Stage,
    compile_pipeline,
    dims,
    kernel,
    reduce_sum,
)

needs_cc = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

n, m = dims("n m")
f32 = np.float32
Plain = Arr[Fin[n], Fin[3], f32]
Tiled = Arr[Fin[(n + 3) // 4], Fin[3], Fin[4], f32]


# {{{ kernels: ``x`` to ``u``, ``u`` to its tiles ``v``, ``v`` to ``y``


@kernel
def expand(x: Arr[Fin[n], f32], u: Plain):
    for i, c in u.dom:
        u[i, c] = 0.0
        u[i, c] += (c + 1) * x[i]


@kernel
def expand_m(x: Arr[Fin[m], f32], w: Arr[Fin[m], Fin[3], f32]):
    for i, c in w.dom:
        w[i, c] = (c + 1) * x[i]


@kernel
def transpose(u: Plain, v: Tiled):
    for i, c in u.dom:
        v[i // 4, c, i % 4] = u[i, c]


@kernel
def transpose_tiles(u: Plain, v: Tiled):
    for g, c, t in v.dom:
        if 4 * g + t < n:
            v[g, c, t] = u[4 * g + t, c]


@kernel
def transpose_and_pad(u: Plain, v: Tiled):
    for g, c, t in v.dom:
        v[g, c, t] = u[4 * g + t, c] if 4 * g + t < n else 0.0


@kernel
def total(v: Tiled, y: Arr[Fin[(n + 3) // 4], f32]):
    for g in y.dom:
        y[g] = reduce_sum(v[g, c, t] * v[g, c, t] for c in Fin[3] for t in Fin[4])


@kernel
def back(v: Tiled, y: Plain):
    for i, c in y.dom:
        y[i, c] = v[i // 4, c, i % 4] + 1.0


# }}}


def pipeline(*stages, **given):
    return Pipeline("tiles", stages, inputs=("x",), outputs=("y",), **given)


def names(pipe):
    return [flat.stage.name or flat.term.name for flat in pipe._flat_stages]


def compiled(pipe, x, shape):
    y = np.zeros(shape, f32)
    compile_pipeline(pipe, target="c")(x=x.copy(), y=y)
    return y


COPIES = {k.__name__: k for k in (transpose, transpose_tiles, transpose_and_pad)}
SIZES = (0, 1, 4, 7)


@needs_cc
@pytest.mark.parametrize("copy", COPIES)
def test_the_producer_writes_the_layout_of_the_consumer(copy) -> None:
    pipe = pipeline(expand, COPIES[copy], back)
    out = pipe.propagate_layouts()
    assert names(out) == ["expand", "back"]
    assert "u" not in out.internal_buffers
    first = out._flat_stages[0].term
    assert [fact.status.value for fact in Schedule(expand).facts()
            if fact.status.value == "refuted"] == []
    assert str(first.stmts[0].assignee.indices[0]) == "i // 4"
    for size in SIZES:
        x = np.arange(size, dtype=f32) + 1
        want = x[:, None] * np.arange(1, 4, dtype=f32) + 1
        np.testing.assert_array_equal(compiled(out, x, (size, 3)), want)
        np.testing.assert_array_equal(compiled(pipe, x, (size, 3)), want)


@needs_cc
def test_other_names_for_the_buffer_and_the_size() -> None:
    pipe = pipeline(Stage(expand_m, args={"w": "u"}), transpose, back)
    out = pipe.propagate_layouts()
    assert names(out) == ["expand_m", "back"]
    x = np.arange(5, dtype=f32)
    np.testing.assert_array_equal(
        compiled(out, x, (5, 3)), compiled(pipe, x, (5, 3))
    )


@needs_cc
def test_the_zeros_of_a_partial_tile_stay() -> None:
    pipe = pipeline(expand, transpose_and_pad, total)
    out = pipe.propagate_layouts()
    assert names(out) == ["expand", "total"]
    assert out.buffer_specs["v"].zero_init
    for size in SIZES:
        x = np.arange(size, dtype=f32) + 1
        tiles = (size + 3) // 4
        padded = np.zeros(4 * tiles, f32)
        padded[:size] = x
        want = 14 * (padded.reshape(tiles, 4) ** 2).sum(axis=1)
        np.testing.assert_array_equal(compiled(out, x, tiles), want)


def test_zeros_that_nobody_reads_cost_nothing() -> None:
    out = pipeline(expand, transpose_and_pad, back).propagate_layouts()
    assert not out.buffer_specs["v"].zero_init


@needs_cc
def test_a_chain_of_copies_in_a_loop_and_a_schedule() -> None:
    @kernel
    def flip(v: Tiled, w: Arr[Fin[3], Fin[(n + 3) // 4], Fin[4], f32]):
        for g, c, t in v.dom:
            w[c, g, t] = v[g, c, t]

    @kernel
    def add(w: Arr[Fin[3], Fin[(n + 3) // 4], Fin[4], f32], y: Plain):
        for i, c in y.dom:
            y[i, c] += w[c, i // 4, i % 4]

    first = Schedule(expand).interchange(expand.i, expand.c)
    pipe = pipeline(LoopStage("r", 3, [*map(Stage, (first, transpose, flip, add))]))
    out = pipe.propagate_layouts()
    assert names(out) == ["expand", "add"]
    x = np.arange(6, dtype=f32)
    want = 3 * x[:, None] * np.arange(1, 4, dtype=f32)
    np.testing.assert_array_equal(compiled(out, x, (6, 3)), want)


def test_nothing_to_leave_out() -> None:
    @kernel
    def copy(x: Plain, v: Tiled):
        for i, c in x.dom:
            v[i // 4, c, i % 4] = x[i, c]

    pipe = pipeline(copy, back)  # x is given in this layout
    assert pipe.propagate_layouts() is pipe
    with pytest.raises(IllegalCast, match="x is an input"):
        pipe.propagate_layouts(stages=["copy"])
    with pytest.raises(ValueError, match="no stage 'back' that only copies"):
        pipe.propagate_layouts(stages=["back"])


# {{{ what is refused


def refused(pipe, says):
    with pytest.raises(IllegalCast, match=says):
        pipe.propagate_layouts()


def test_a_reader_of_the_old_layout_is_named() -> None:
    @kernel
    def norm(u: Plain, z: Arr[Fin[n], f32]):
        for i in z.dom:
            z[i] = u[i, 0]

    pipe = Pipeline(
        "both", [expand, transpose, back, norm], inputs=("x",), outputs=("y", "z")
    )
    refused(pipe, "cannot leave out transpose: norm reads u in the old layout")


def test_buffers_that_the_caller_sees() -> None:
    pipe = Pipeline("p", [expand, transpose], inputs=("x",), outputs=("u", "v"))
    refused(pipe, "u is an output")
    pipe = Pipeline("p", [expand, transpose_and_pad], inputs=("x",), outputs=("v",))
    refused(pipe, "to zero, and v is an output")
    pipe = Pipeline("p", [expand, transpose], inputs=("x",), outputs=("v",))
    assert names(pipe.propagate_layouts()) == ["expand"]


def test_an_output_that_is_not_written_everywhere() -> None:
    @kernel
    def some(x: Arr[Fin[n], f32], u: Plain):
        for i, c in u.dom:
            if i > 0:
                u[i, c] = x[i]

    @kernel
    def positive(x: Arr[Fin[n], f32], u: Plain):
        for i, c in u.dom:
            if x[i] > 0:
                u[i, c] = x[i]

    for first in (some, positive):
        pipe = Pipeline(
            "p", [first, transpose], inputs=("x",), outputs=("v",), buffers=("u",)
        )
        refused(pipe, "no stage surely writes")
    pipe = Pipeline(
        "p", [expand, transpose], inputs=("x",), outputs=("v",),
        buffers={"u": BufferSpec("u", zero_init=True)},
    )
    refused(pipe, "u starts as zeros, and v is an output")


def test_copies_that_are_not_one_for_one() -> None:
    @kernel
    def spread(u: Plain, v: Tiled):
        for g, c, t in v.dom:
            if g < n:
                v[g, c, t] = u[g, c]

    @kernel
    def part(u: Plain, v: Tiled):
        for i, c in u.dom:
            if i > 0:
                v[i // 4, c, i % 4] = u[i, c]

    refused(pipeline(expand, spread, back), "more than one of v")
    refused(pipeline(expand, part, back), r"expand uses u\[0, .\], which it does not")


def test_a_copy_of_some_values_only() -> None:
    @kernel
    def positive(u: Plain, v: Tiled):
        for i, c in u.dom:
            if u[i, c] > 0:
                v[i // 4, c, i % 4] = u[i, c]

    refused(pipeline(expand, positive, back), "copies a cell only where")


def test_a_reader_that_wants_the_last_round() -> None:
    """In a loop, ``late`` reads ``v`` as the round before left it."""

    @kernel
    def late(v: Tiled, y: Plain):
        for i, c in y.dom:
            y[i, c] += v[i // 4, c, i % 4]

    pipe = pipeline(
        LoopStage("r", 2, [Stage(k) for k in (expand, late, transpose)]),
        buffers={"v": BufferSpec("v", zero_init=True)},
    )
    refused(pipe, "late reads v before the copy")


def test_the_check_catches_a_wrong_map() -> None:
    from loopty.pipeline import layouts

    pipe = pipeline(expand, transpose, back)
    copy = layouts._copy_of(pipe._flat_stages[1], "u", "v")
    old, sizes = expand.term, {"n": "n"}
    right = layouts._index_functions(copy)
    new = layouts._rewritten(copy, old, {"u"}, sizes, right)
    layouts._check(copy, old, new, {"u"}, sizes)
    wrong = [right[0], right[1], 3 - right[2]]
    new = layouts._rewritten(copy, old, {"u"}, sizes, wrong)
    with pytest.raises(layouts._Needed, match="other cells"):
        layouts._check(copy, old, new, {"u"}, sizes)


# }}}
