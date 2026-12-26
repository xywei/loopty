"""``Schedule.tile_sums``: sums of a loop side by side, in registers (#859).

Each kernel is compared bit for bit with the same Python code, on lengths that are
zero, shorter than a tile, a whole number of tiles, and neither.
"""

from __future__ import annotations

import re

import numpy as np
import pytest

from loopty import (
    Arr,
    Fin,
    Ragged,
    Rows,
    Schedule,
    dims,
    emit_code,
    kernel,
    reduce_sum,
)
from loopty.schedule import IllegalCast

pytest.importorskip("loopy")

b, m, n = dims("b, m, n")
f64 = np.float64


@kernel
def translate(
    near: Arr[b, Ragged("near"), Fin[b]], by: Arr[b, Ragged("near"), Fin[n]],
    T: Arr[n, m, m, f64], src: Arr[b, m, f64], dst: Arr[b, m, f64],
):
    """Each box gathers from the boxes near it, by one of ``n`` matrices."""
    for t in Fin[b]:
        for i in Fin[m]:
            dst[t, i] = reduce_sum(
                T[by[t, e], j, i] * src[near[t, e], j]
                for e in near.dom[t] for j in Fin[m]
            )


@kernel
def two_sums(
    x: Arr[n, f64], q: Arr[m, f64], p: Arr[n, f64], g: Arr[n, f64],
):
    """A sum added to what is there, and two in one expression."""
    for i in Fin[n]:
        p[i] += reduce_sum(q[j] * x[i] for j in Fin[m])
        g[i] = p[i] - 0.5 * reduce_sum(q[j] for j in Fin[m]) * reduce_sum(
            q[j] * q[j] + x[i] for j in Fin[m]
        )


@kernel
def multiply(A: Arr[n, b, f64], B: Arr[b, m, f64], u: Arr[n, m, f64],
             v: Arr[n, m, f64]):
    """A matrix product with a statement on each side of it."""
    for i in Fin[n]:
        for j in Fin[m]:
            u[i, j] = 1.0
            v[i, j] = reduce_sum(A[i, p] * B[p, j] for p in Fin[b])
            u[i, j] += v[i, j]


def _boxes(boxes: int, modes: int) -> dict:
    rng = np.random.default_rng(boxes + 10 * modes)
    offsets = np.concatenate([[0], np.cumsum(rng.integers(0, 4, size=boxes))])
    count = int(offsets[-1])
    return {
        "near": Rows(rng.integers(0, max(boxes, 1), count), offsets=offsets),
        "by": Rows(rng.integers(0, 3, count), offsets=offsets),
        "T": rng.normal(size=(3, modes, modes)),
        "src": rng.normal(size=(boxes, modes)), "dst": np.full((boxes, modes), np.nan),
    }


def _same_as_plain(k, schedule: Schedule, given: dict) -> None:
    """The tiled loop returns the bits of the plain one."""
    def run(call) -> dict:
        mine = {
            name: value.copy() if isinstance(value, np.ndarray) else value
            for name, value in given.items()
        }
        call(**mine)
        return mine

    want, got = run(Schedule(k, target="c").compiled()), run(schedule.compiled())
    for name, value in want.items():
        if isinstance(value, np.ndarray):
            np.testing.assert_array_equal(got[name], value, err_msg=name)


LENGTHS = (0, 1, 3, 4, 5, 8, 11)


@pytest.mark.parametrize("threads", [False, True])
def test_a_box_kernel_with_rows_of_neighbours(threads: bool) -> None:
    tiled = Schedule(translate, target="c").tile_sums(translate.i, 4)
    if threads:
        tiled = tiled.parallel(translate.t)
    for modes in LENGTHS:
        _same_as_plain(translate, tiled, _boxes(5, modes))
    _same_as_plain(translate, tiled, _boxes(0, 4))


def test_the_box_kernel_agrees_with_numpy() -> None:
    given = _boxes(4, 6)
    want = dict(given, near=given["near"].numpy(), by=given["by"].numpy())
    T, src, dst = want["T"], want["src"], np.zeros((4, 6))
    for t in range(4):
        for e, j in np.ndindex(len(want["near"][t]), 6):
            dst[t] += T[want["by"][t][e], j] * src[want["near"][t][e], j]
    tiled = Schedule(translate, target="c").tile_sums(translate.i, 4)
    tiled.compiled()(**given)
    np.testing.assert_allclose(given["dst"], dst, rtol=1e-13)


def test_the_code_adds_in_registers_and_never_across_them() -> None:
    k = translate
    code = emit_code(Schedule(k, target="c").tile_sums(k.i, 8).parallel(k.t))
    assert "double dst_sum_window[8];" in code
    full, last = code.split("/* final slab")
    lane = r"for \(int64_t i_acc_inner = 0; i_acc_inner <= (.*); \+\+i_acc_inner\)"
    # full tiles have a fixed number of lanes, and the last tile has what is left
    assert re.search(lane, full)[1] == "7"
    assert re.search(lane, last)[1] == "-1 + m + -8 * i_zero_outer"
    # the lanes are inside the neighbours and the modes
    assert full.index("for (int64_t e") < full.index("for (int64_t j") < full.index(
        "for (int64_t i_acc_inner"
    )
    assert "reduction(" not in code


def test_a_whole_number_of_tiles_has_no_last_tile() -> None:
    @kernel
    def fixed(A: Arr[Fin[16], n, f64], x: Arr[n, f64], y: Arr[Fin[16], f64]):
        for i in y.dom:
            y[i] = reduce_sum(A[i, j] * x[j] for j in Fin[n])

    code = emit_code(Schedule(fixed, target="c").tile_sums(fixed.i, 8))
    assert "slab" not in code and "i_acc_inner <= 7" in code


@pytest.mark.parametrize("terms", [0, 1, 6])
def test_several_sums_and_one_added_to_what_is_there(terms: int) -> None:
    k = two_sums
    tiled = Schedule(k, target="c").tile_sums(k.i, 4).parallel(k.i.outer)
    rng = np.random.default_rng(terms)
    for length in LENGTHS:
        _same_as_plain(k, tiled, {
            "x": rng.normal(size=length), "q": rng.normal(size=terms),
            "p": rng.normal(size=length), "g": np.zeros(length),
        })


@pytest.mark.parametrize("loop", ["i", "j"])
def test_a_loop_with_another_inside_it(loop: str) -> None:
    k = multiply
    tiled = Schedule(k, target="c").tile_sums(getattr(k, loop), 4)
    rng = np.random.default_rng(3)
    for rows, cols in ((0, 3), (3, 0), (4, 5), (7, 8), (9, 2)):
        _same_as_plain(k, tiled, {
            "A": rng.normal(size=(rows, 3)), "B": rng.normal(size=(3, cols)),
            "u": np.zeros((rows, cols)), "v": np.zeros((rows, cols)),
        })


def test_the_facts_hold_and_each_step_is_recorded() -> None:
    k = translate
    tiled = Schedule(k, target="c").tile_sums(k.i, 8)
    assert not [fact for fact in tiled.facts() if fact.status.value == "refuted"]
    assert [step[0] for step in tiled._steps] == [
        "expand_reduction", "split", "split", "split", "interchange", "fuse",
        "contract", "simd", "simd", "simd", "_last_tile_apart",
    ]


def test_the_report_names_the_step_without_a_rule(monkeypatch) -> None:
    monkeypatch.setenv("LANKY_LEAN_DISABLE", "1")

    @kernel
    def matvec(A: Arr[n, m, f64], x: Arr[m, f64], y: Arr[n, f64]):
        for i in Fin[n]:
            y[i] = reduce_sum(A[i, j] * x[j] for j in Fin[m])

    said = Schedule(matvec, target="c").tile_sums(matvec.i, 4).certify().steps
    # the sum in an array (no rule yet), its loops, the tiles, the contraction,
    # and the SIMD lanes on the contracted storage
    assert [each.verdict for each in said] == [
        "not certified", "not checked", "not checked", "not checked", "not checked"
    ]
    assert said[0].step.startswith("expand_reduction(matvec.y.writes[0]")
    assert said[3].step.startswith("contract(matvec.y_sum")


def test_a_sum_kept_by_name() -> None:
    k = two_sums
    schedule = Schedule(k, target="c").expand_reduction(k.g, into="first")
    assert "first" in emit_code(schedule)
    _same_as_plain(k, schedule, {
        "x": np.arange(3.0), "q": np.arange(4.0), "p": np.ones(3), "g": np.zeros(3),
    })
    with pytest.raises(ValueError, match="something of that name already"):
        Schedule(k, target="c").expand_reduction(k.g, into="q")


# {{{ refusals


def _refused(k, step, says: str, error: type[Exception] = ValueError) -> None:
    with pytest.raises(error, match=says):
        step(Schedule(k, target="c"))


def test_rows_of_their_own_are_refused() -> None:
    k = translate
    _refused(k, lambda s: s.tile_sums(k.t, 8), "has other terms for each")


def test_the_loop_of_a_sum_is_refused() -> None:
    k = translate
    _refused(k, lambda s: s.tile_sums(k.j, 8), "Name the loop of the statement")


def test_a_loop_without_a_sum_is_refused() -> None:
    @kernel
    def copy(x: Arr[n, f64], y: Arr[n, f64]):
        for i in Fin[n]:
            y[i] = x[i]

    _refused(copy, lambda s: s.tile_sums(copy.i, 8), r"use|write vectorize")


def test_statements_with_other_loops_inside_are_refused() -> None:
    @kernel
    def both(A: Arr[n, n, m, f64], Y: Arr[n, n, f64], d: Arr[n, f64]):
        for i in Fin[n]:
            for j in Fin[n]:
                Y[i, j] = reduce_sum(A[i, j, r] for r in Fin[m])
            d[i] = 1.0

    @kernel
    def apart(A: Arr[n, n, m, f64], Y: Arr[n, n, f64], d: Arr[n, f64]):
        for i in Fin[n]:
            for j in Fin[n]:
                Y[i, j] = reduce_sum(A[i, j, r] for r in Fin[m])
        for i in Fin[n]:
            d[i] = 1.0

    _refused(
        both, lambda s: s.tile_sums(both.i, 4),
        r"d\[i\] = 1.0 .* and Y\[i, j\] = .* in a loop of its own",
    )
    fast = Schedule(apart, target="c").tile_sums(apart.i[0], 4)
    _same_as_plain(apart, fast, {
        "A": np.arange(50.0).reshape(5, 5, 2), "Y": np.zeros((5, 5)), "d": np.zeros(5),
    })


def test_a_sum_of_an_earlier_iteration_is_refused() -> None:
    @kernel
    def carried(A: Arr[n, n, f64], y: Arr[n, f64]):
        for i in Fin[n]:
            if i > 0:
                y[i] = y[i - 1] + reduce_sum(A[i, j] for j in Fin[n])

    _refused(
        carried, lambda s: s.tile_sums(carried.i, 4), "illegal", IllegalCast
    )


def test_other_targets_and_widths_are_refused() -> None:
    k = translate
    _refused(k, lambda s: s.tile_sums(k.i, 1), "2 or more")
    with pytest.raises(ValueError, match="target='c'"):
        Schedule(k, target="opencl").tile_sums(k.i, 8)


# }}}


# {{{ a loop renamed where it leaves its statement (#779)


def test_a_sum_inside_a_moved_loop_follows_it() -> None:
    @kernel
    def nested(x: Arr[n, m, f64], y: Arr[n, f64], z: Arr[n, f64]):
        for i in Fin[n]:
            z[i] = 1.0
            y[i] = reduce_sum(
                x[i, j] * reduce_sum(x[i, p] for p in Fin[m]) for j in Fin[m]
            )
            z[i] += y[i]

    schedule = Schedule(nested, target="c").expand_reduction(nested.y, over=nested.i)
    x = np.arange(12.0).reshape(3, 4)
    _same_as_plain(nested, schedule, {"x": x, "y": np.zeros(3), "z": np.zeros(3)})


# }}}


def test_no_compiler_warning_about_the_last_tile(capfd) -> None:
    k = translate
    schedule = Schedule(k, target="c").tile_sums(k.i, 8).parallel(k.t)
    _same_as_plain(k, schedule, _boxes(3, 11))
    assert "warning" not in capfd.readouterr().err
