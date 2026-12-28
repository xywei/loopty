"""Handles: a schedule names its loops and arrays by scope (loopty 0.4.0).

A handle is a path from what is scheduled, ``l2p.reconstruct.i``, made from
the traced kernel or program (:mod:`loopty.ir.handles`). It is resolved through
what each step before it did to the loops, every step takes handles and
refuses strings with the handle to write, and everything a schedule prints
names loops and arrays by these paths.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pytest
from lanky.prelude import Real

from lines import where
from loopty import Arr, Fin, Schedule, kernel, reduce_sum, scope
from loopty.backends.executor import LoopyExecutor
from loopty.ir.handles import Array, Call, Condition, Loop, ShadowedName, Size
from loopty.schedule import IllegalCast

# {{{ the kernels and programs


@kernel
def flux(u: Arr[Fin[n], Real], f: Arr[Fin[n], Real]):  # noqa: F821
    """The pointwise Burgers flux."""
    for j in u.dom:
        f[j] = 0.5 * u[j] * u[j]


@kernel
def divergence(f: Arr[Fin[n], Real], rhs: Arr[Fin[n], Real]):  # noqa: F821
    """The centred divergence of the flux, at the interior points."""
    for i in rhs.dom:
        if (i > 0) & (i + 1 < rhs.dom.size):
            rhs[i] = -(f[i + 1] - f[i - 1]) / 2


@kernel
def scale(f: Arr[Fin[n], Real], g: Arr[Fin[n], Real]):  # noqa: F821
    """Twice every cell."""
    for k in f.dom:
        g[k] = 2.0 * f[k]


@kernel
def burgers(u, rhs):
    """The flux into an array the program makes, and its divergence."""
    f = Arr.zeros_like(u)
    flux(u, f)
    divergence(f, rhs)


@kernel
def three(u, rhs, h):
    """The flux, its divergence and the flux doubled: three calls."""
    f = Arr.zeros_like(u)
    flux(u, f)
    divergence(f, rhs)
    scale(f, h)


@kernel
def from_zeros(u, rhs):
    """The divergence before the flux: its read sees the zeros ``f`` is made with."""
    f = Arr.zeros_like(u)
    divergence(f, rhs)
    flux(u, f)


@kernel
def twice(u, g, h):
    """``scale`` called twice: two calls of one kernel."""
    f = Arr.zeros_like(u)
    flux(u, f)
    scale(f, g)
    scale(g, h)


@kernel
def rows(a: Arr[Fin[m], Fin[n], Real], s: Arr[Fin[m], Real]):  # noqa: F821
    """Each row summed, then halved."""
    for r in s.dom:
        s[r] = reduce_sum(a[r, c] for c in a.dom[r])
    for r in s.dom:
        s[r] = s[r] / 2


@kernel
def doubled(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
    """Each cell doubled."""
    for i in x.dom:
        y[i] = 2.0 * x[i]


@kernel
def doubled_rows(a: Arr[Fin[m], Fin[n], Real], b: Arr[Fin[m], Fin[n], Real]):  # noqa: F821
    """Each row doubled, a call per row."""
    for r in a.dom:
        doubled(a[r], b[r])


@kernel
def stencil(u: Arr[Fin[nt], Fin[nx], Real]):  # noqa: F821
    """A Jacobi sweep."""
    steps = u.dom
    for t in steps:
        row = u.dom[t]
        for i in row:
            if (t + 1 < steps.size) & (i > 0) & (i + 1 < row.size):
                u[t + 1, i] = (u[t, i - 1] + u[t, i + 1]) / 2


def velocity(size: int) -> np.ndarray:
    x = np.linspace(0.0, 2.0 * np.pi, size, endpoint=False)
    return np.sin(x) + 0.2 * np.sin(3.0 * x)


# }}}


# {{{ what a handle is


def test_a_handle_is_a_path_from_the_kernel_with_the_line_it_names() -> None:
    loop = burgers.divergence.i
    assert isinstance(loop, Loop) and repr(loop) == "burgers.divergence.i"
    assert loop.where == where(divergence, "for i in rhs.dom")
    array = burgers.f
    assert isinstance(array, Array) and repr(array) == "burgers.f"
    assert array.name == "f"
    call = burgers.divergence
    assert isinstance(call, Call) and repr(call) == "burgers.divergence"
    assert call.where == where(burgers, "divergence(f, rhs)")
    # a call's array is the array the call was passed
    assert burgers.divergence.f.name == "f"
    assert repr(burgers.divergence.rhs) == "burgers.divergence.rhs"
    # a kernel's own loops, arrays and sizes
    assert repr(stencil.t) == "stencil.t"
    assert repr(stencil.u) == "stencil.u"
    assert isinstance(stencil.nt, Size) and repr(stencil.nt) == "stencil.nt"


def test_the_long_forms_say_what_kind_of_name_they_are() -> None:
    assert burgers.calls.divergence.loops.i == burgers.divergence.i
    assert burgers.arrays.f == burgers.f
    assert stencil.loops.t == stencil.t
    # a size's == builds a condition, so it is compared by its path
    assert repr(stencil.sizes.nx) == repr(stencil.nx) == "stencil.nx"


def test_a_kernel_called_inside_a_kernels_loop_is_a_scope_of_it() -> None:
    inner = doubled_rows.doubled.i
    assert repr(inner) == "doubled_rows.doubled.i"
    split = Schedule(doubled_rows).split(inner, 2)
    assert split.nest == (
        "doubled_rows.r",
        "doubled_rows.doubled.i.outer",
        "doubled_rows.doubled.i.inner",
    )
    a = np.arange(12.0).reshape(3, 4)
    fact = LoopyExecutor().differential(
        doubled_rows, split, {"a": Arr.from_numpy(a), "b": Arr.zeros((3, 4))}
    )
    assert fact.status.value == "tested"


def test_a_name_a_scope_does_not_have_is_refused_with_what_it_has() -> None:
    with pytest.raises(AttributeError) as caught:
        burgers.divergence.k  # noqa: B018
    assert str(caught.value) == (
        "burgers.divergence has no loop, array, call or size named k; its loops "
        "are i; its arrays f and rhs"
    )
    # a program has no loops of its own: its calls' are named
    with pytest.raises(AttributeError) as caught:
        burgers.j  # noqa: B018
    assert str(caught.value).endswith(
        "Its calls' loops of that name are burgers.flux.j"
    )


def test_a_name_after_a_loop_or_an_array_says_what_it_has() -> None:
    with pytest.raises(AttributeError) as caught:
        burgers.flux.j.outr  # noqa: B018
    assert str(caught.value) == (
        "burgers.flux.j has no outr: the loops a loop's handle reaches are the two "
        "a split of it makes, burgers.flux.j.outer and burgers.flux.j.inner"
    )
    # Schedule.nest prints the loops a program zeroes an array in by the
    # array, where a read sees the zeros, and says so where they are asked
    # for; burgers runs without its zeros, which no read sees (#290)
    assert Schedule(from_zeros).nest[0] == "from_zeros.f.zeros"
    assert "burgers.f.zeros" not in Schedule(burgers).nest
    with pytest.raises(
        AttributeError, match="no step names them: a schedule runs without them"
    ):
        burgers.f.zeros  # noqa: B018
    with pytest.raises(
        AttributeError, match="burgers.f is an array, which has no loop or sum named j"
    ):
        burgers.f.j  # noqa: B018


def test_the_names_of_a_scope_complete() -> None:
    assert {"flux", "divergence", "f", "u", "rhs"} <= set(dir(burgers))
    assert {"i", "f", "rhs"} <= set(dir(burgers.divergence))
    assert {"t", "i", "u", "nt", "nx"} <= set(dir(stencil))
    assert list(burgers.loops) == []
    assert list(burgers.divergence.loops) == ["i"]


# }}}


# {{{ one name for several


def test_a_kernel_called_twice_is_two_calls_named_by_their_order() -> None:
    with pytest.raises(AttributeError) as caught:
        twice.scale.k  # noqa: B018
    first, second = twice.scale
    assert str(caught.value) == (
        f"twice.scale names 2 calls, twice.scale[0] at {first.where} and "
        f"twice.scale[1] at {second.where}; name one"
    )
    assert repr(twice.scale[0].k) == "twice.scale[0].k"
    assert repr(twice.scale[1].g) == "twice.scale[1].g"
    assert twice.scale[1].f.name == "g"  # what the second call was passed
    fused = Schedule(twice).fuse(twice.flux.j, twice.scale[0].k, twice.scale[1].k)
    assert fused.nest[-1] == "twice.flux.j"
    # the ambiguous name is refused where a step is given it too
    with pytest.raises(ValueError, match="twice.scale names 2 calls"):
        Schedule(twice).substitute(twice.scale)


def test_two_loops_of_one_binder_are_named_by_their_order() -> None:
    first, second = rows.r
    assert (repr(first), repr(second)) == ("rows.r[0]", "rows.r[1]")
    with pytest.raises(ValueError, match=r"rows.r names 2 loops, rows.r\[0\] at"):
        Schedule(rows).split(rows.r, 2)
    split = Schedule(rows).split(second, 2)
    assert split.nest[-2:] == ("rows.r[1].outer", "rows.r[1].inner")


# }}}


# {{{ names that clash


def test_a_loop_named_like_the_api_is_reached_by_its_long_form() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")

        @kernel
        def clash(x: Arr[Fin[n], Real], term: Arr[Fin[n], Real]):  # noqa: F821
            for facts in x.dom:
                term[facts] = x[facts]

    said = [str(w.message) for w in caught if issubclass(w.category, ShadowedName)]
    assert said == [
        f"the array term of clash ({clash.where}) has the name of Kernel.term, so "
        "clash.term is not the array; a schedule names it clash.arrays.term",
        f"the loop facts of clash ({clash.where}) has the name of Kernel.facts, so "
        "clash.facts is not the loop; a schedule names it clash.loops.facts",
    ]
    loop = clash.loops.facts
    assert repr(loop) == "clash.loops.facts"
    split = Schedule(clash).split(loop, 2)
    assert split.history == ("split(clash.loops.facts, 2)",)
    assert split.nest == ("clash.loops.facts.outer", "clash.loops.facts.inner")
    # the short form is the API's, and a step given it says what to write
    with pytest.raises(TypeError, match="split\\(\\) takes a loop handle such as"):
        Schedule(clash).split(clash.facts, 2)


def test_a_loop_and_an_array_of_one_name_are_refused_for_the_short_form() -> None:
    with pytest.raises(AttributeError) as caught:
        _loop_and_array().i  # noqa: B018
    assert str(caught.value) == (
        "loop_and_array.i names a loop and an array; write "
        "loop_and_array.loops.i or loop_and_array.arrays.i"
    )
    assert repr(_loop_and_array().loops.i) == "loop_and_array.loops.i"


def _loop_and_array():
    """A term whose loop and whose array are both called ``i``."""
    from lanky.terms import evaluate_annotations

    from loopty.ir.trace import trace

    def loop_and_array(
        i: Arr[Fin[n], Real],  # noqa: F821
        y: Arr[Fin[n], Real],  # noqa: F821
    ):
        for k in y.dom:
            y[k] = i[k]

    term = trace(loop_and_array, evaluate_annotations(loop_and_array))
    # rename the loop to the array's name, as a term written by hand may
    import dataclasses


    (binder,) = term.binders
    renamed = dataclasses.replace(binder, binder="i")
    return scope(dataclasses.replace(term, binders=(renamed,)))


# }}}


# {{{ every step takes handles, and refuses strings


@pytest.mark.parametrize(
    ("step", "message"),
    [
        (
            lambda s: s.split("j", 2),
            "split() takes a loop handle such as burgers.flux.j, not the string 'j'",
        ),
        (
            lambda s: s.tag("j", "g.0"),
            "tag() takes a loop handle such as burgers.flux.j, not the string 'j'",
        ),
        (
            lambda s: s.on_groups("i"),
            "on_groups() takes a loop handle such as burgers.divergence.i, not the "
            "string 'i'",
        ),
        (
            lambda s: s.fuse("flux", "divergence"),
            "fuse() takes a loop handle of each call, the loop it fuses down to, "
            "not the string 'flux': write fuse(burgers.flux.j, burgers.divergence.i)",
        ),
        (
            lambda s: s.interchange("j"),
            "interchange() takes a loop handle such as burgers.flux.j, not the "
            "string 'j'",
        ),
        (
            lambda s: s.contract("f"),
            "contract() takes an array handle such as burgers.f, not the string 'f'",
        ),
        (
            lambda s: s.substitute("f"),
            "substitute() takes an array handle such as burgers.f, not the string "
            "'f'",
        ),
        (
            lambda s: s.contract(burgers.flux.j),
            "contract() takes an array handle such as burgers.f, not the loop "
            "burgers.flux.j",
        ),
        (
            lambda s: s.split(burgers.f, 2),
            "split() takes a loop handle such as burgers.flux.j, not the array "
            "burgers.f",
        ),
        (
            lambda s: s.assume("n > 2"),
            "assume() takes a condition of the sizes, written with their handles, "
            "such as burgers.n > 2, not the string 'n > 2'",
        ),
    ],
)
def test_a_string_is_refused_with_the_handle_to_write(step, message: str) -> None:
    with pytest.raises(TypeError) as caught:
        step(Schedule(burgers))
    assert str(caught.value) == message


@pytest.mark.parametrize(
    ("step", "message"),
    [
        (
            lambda s: s.tag(j="g.0"),
            "tag() takes a loop handle and its tag, not the keyword j='g.0': write "
            "tag(burgers.flux.j, 'g.0')",
        ),
        (
            lambda s: s.tag("i:l.0"),
            "tag() takes a loop handle and its tag, not the string 'i:l.0': write "
            "tag(burgers.divergence.i, 'l.0')",
        ),
        (
            lambda s: s.tag(j="g.0", i="l.0"),
            "tag() takes a loop handle and its tag, not the keywords j='g.0', "
            "i='l.0': write tag({burgers.flux.j: 'g.0', burgers.divergence.i: 'l.0'})",
        ),
        (
            lambda s: s.tag(q="g.0"),
            "tag() takes a loop handle and its tag, such as tag(burgers.flux.j, "
            "'g.0'), not the keyword q='g.0'",
        ),
        (
            lambda s: s.fuse("flux", "divergence", loops=1),
            "fuse() takes a loop handle of each call, the loop it fuses down to, "
            "not the string 'flux': write fuse(burgers.flux.j, burgers.divergence.i)",
        ),
        (
            lambda s: s.fuse(burgers.flux.j, burgers.divergence.i, loops=1),
            "fuse() takes no loops=: it fuses each call's loops down to the loop "
            "named of it: write fuse(burgers.flux.j, burgers.divergence.i)",
        ),
        (
            lambda s: s.fuse(burgers.flux, burgers.divergence),
            "fuse() takes a loop handle of each call, the loop it fuses down to, "
            "not the call burgers.flux: write fuse(burgers.flux.j, "
            "burgers.divergence.i)",
        ),
        (
            lambda s: s.split(burgers.flux.j, 4, inner="j_in"),
            "split() takes no inner=: the loops a split makes are the handle's, "
            "burgers.flux.j.outer and burgers.flux.j.inner",
        ),
    ],
)
def test_the_spellings_of_0_3_are_refused_with_the_step_to_write(step, message):
    # loopty 0.3 wrote tag(i="g.0"), fuse("flux", "divergence", loops=1) and
    # split("j", 32, inner="j_in"); loopy writes tag_inames("i:g.0")
    with pytest.raises(TypeError) as caught:
        step(Schedule(burgers))
    assert str(caught.value) == message


def test_a_string_is_refused_with_each_loop_it_names_once() -> None:
    # two calls' loops of one name are two loops, and one after a fusion,
    # which is written as it is printed, by the first handle that reaches it
    with pytest.raises(TypeError) as caught:
        Schedule(twice).split("k", 2)
    assert str(caught.value) == (
        "split() takes a loop handle such as twice.scale[0].k or twice.scale[1].k, "
        "not the string 'k'"
    )
    fused = Schedule(twice).fuse(twice.flux.j, twice.scale[0].k, twice.scale[1].k)
    with pytest.raises(TypeError) as caught:
        fused.split("k", 2)
    assert str(caught.value) == (
        "split() takes a loop handle such as twice.flux.j, not the string 'k'"
    )


def test_a_handle_of_another_kernel_is_refused_with_the_path_to_write() -> None:
    with pytest.raises(ValueError) as caught:
        Schedule(burgers).split(divergence.i, 2)
    assert str(caught.value) == (
        "split(divergence.i, 2): divergence.i names something of divergence, and "
        "this schedule is of burgers: a handle is a path from what is scheduled; "
        "write burgers.divergence.i"
    )


def test_a_handle_of_a_namesake_says_which_kernel_is_which() -> None:
    # two kernels of one name, as a factory makes them or a file loaded twice
    def make() -> object:
        @kernel
        def twin(x: Arr[Fin[n], Real], y: Arr[Fin[n], Real]):  # noqa: F821
            for i in x.dom:
                y[i] = x[i]

        return twin

    first, second = make(), make()
    with pytest.raises(ValueError) as caught:
        Schedule(first).split(second.i, 2)
    defined = f"defined at {first.where}"
    assert (
        f"twin.i names something of another twin ({defined}), and this schedule "
        f"is of the twin ({defined})"
    ) in str(caught.value)


def test_a_fusion_of_three_calls_is_one_step_and_names_them_after() -> None:
    fused = Schedule(three, sizes={"n": 16}).fuse(
        three.flux.j, three.divergence.i, three.scale.k, shift=1
    )
    assert fused.history == (
        "fuse(three.flux.j, three.divergence.i, three.scale.k, shift=1)",
    )
    # the program's f, which no read sees zeroed (#290), and the fusion's two
    assert [fact.status.value for fact in fused.facts()] == ["decided"] * 3
    # one loop now, by any of the three
    for loop in (three.flux.j, three.divergence.i, three.scale.k):
        assert fused.split(loop, 4).nest[-2:] == (
            "three.flux.j.outer",
            "three.flux.j.inner",
        )
    inputs = {
        "u": Arr.from_numpy(velocity(16)),
        "rhs": Arr.zeros(16),
        "h": Arr.zeros(16),
    }
    fact = LoopyExecutor().differential(three, fused, inputs)
    assert fact.status.value == "tested"


def test_tag_and_on_groups_and_on_items_are_one_step() -> None:
    split = Schedule(doubled, target="opencl").split(doubled.i, 4)
    tagged = split.tag({doubled.i.outer: "g.0", doubled.i.inner: "l.0"})
    by_words = split.on_groups(doubled.i.outer).on_items(doubled.i.inner)
    assert tagged.tags == by_words.tags == {"i_outer": "g.0", "i_inner": "l.0"}
    # each is printed as it was written, as every step is
    assert by_words.history[-2:] == (
        "on_groups(doubled.i.outer)",
        "on_items(doubled.i.inner)",
    )
    second = split.on_groups(doubled.i.outer, axis=1)
    assert second.tags == split.tag(doubled.i.outer, "g.1").tags
    assert second.history[-1] == "on_groups(doubled.i.outer, axis=1)"
    # and replayed as written
    assert by_words.retarget("c").history == by_words.history
    with pytest.raises(ValueError, match="an axis is a whole number from 0"):
        split.on_items(doubled.i.inner, axis=-1)
    # each step's facts are at the line that asked for it, through on_groups too
    line = f"test_handles.py:{sys._getframe().f_lineno + 1}"
    grouped = split.on_groups(doubled.i.outer)
    assert {fact.where for fact in grouped.facts()[-2:]} == {line}


def test_two_handles_of_one_fused_loop_take_one_tag() -> None:
    # after the fusion the two handles are one loop, which a dict of tags
    # cannot give two
    fused = Schedule(burgers, target="opencl").fuse(
        burgers.flux.j, burgers.divergence.i, shift=1
    )
    with pytest.raises(ValueError) as caught:
        fused.tag({burgers.flux.j: "g.0", burgers.divergence.i: "l.0"})
    assert str(caught.value) == (
        "tag({burgers.flux.j: 'g.0', burgers.divergence.i: 'l.0'}): burgers.flux.j "
        "and burgers.divergence.i are one loop, burgers.flux.j, which takes one "
        "tag, not 'g.0' and 'l.0'"
    )


def test_a_condition_of_sizes_is_written_with_their_handles() -> None:
    condition = (stencil.nx % 4 == 0) & (stencil.nt >= 2)
    assert isinstance(condition, Condition)
    assert repr(condition) == "(stencil.nx % 4 == 0) & (stencil.nt >= 2)"
    assert condition.text == "nx % 4 == 0 and nt >= 2"
    assumed = Schedule(stencil).assume(condition).split(stencil.i, 4)
    (assumption, *_casts) = assumed.facts()
    assert assumption.statement == (
        "(stencil.nx % 4 == 0) & (stencil.nt >= 2), which stencil is scheduled "
        "assuming"
    )
    with pytest.raises(TypeError, match="has no truth value"):
        bool(stencil.nt >= 2)
    with pytest.raises(ValueError, match="this schedule is of burgers"):
        Schedule(burgers).assume(stencil.nt >= 2)


# }}}


# {{{ a handle through the steps


def test_a_handle_to_a_loop_a_step_replaced_is_refused_with_the_step() -> None:
    split = Schedule(stencil).split(stencil.i, 4)
    with pytest.raises(ValueError) as caught:
        split.split(stencil.i, 2)
    assert str(caught.value) == (
        "split(stencil.i, 2): split(stencil.i, 4) replaced stencil.i by "
        "stencil.i.outer and stencil.i.inner"
    )
    tiled = Schedule(stencil).skew(stencil.i, by=stencil.t).tile(
        stencil.t, stencil.i, 4, 4
    )
    assert tiled.nest == (
        "stencil.t.outer",
        "stencil.i.outer",
        "stencil.t.inner",
        "stencil.i.inner",
    )
    with pytest.raises(
        ValueError, match="tile\\(stencil.t, stencil.i, 4, 4\\) replaced"
    ):
        tiled.tag(stencil.t, "unr")


def test_a_handle_to_a_loop_a_substitution_took_out_is_refused_with_it() -> None:
    computed = Schedule(burgers).substitute(burgers.f)
    with pytest.raises(ValueError) as caught:
        computed.tag(burgers.flux.j, "g.0")
    assert str(caught.value) == (
        "tag(burgers.flux.j, 'g.0'): burgers.flux.j is no loop after "
        "substitute(burgers.f): no statement that still runs runs in it"
    )


def test_a_map_names_the_loops_it_makes_and_replaces_the_ones_it_takes() -> None:
    diamond = Schedule(stencil).affine("{ [t, i] -> [a, b] : a = t + i and b = t - i }")
    assert diamond.nest == ("stencil.loops.a", "stencil.loops.b")
    assert diamond.loops.a == stencil.loops.a
    with pytest.raises(ValueError) as caught:
        diamond.tag(stencil.t, "unr")
    assert str(caught.value) == (
        "tag(stencil.t, 'unr'): affine({ [t, i] -> [a = t + i, b = t - i] }) "
        "replaced stencil.t by stencil.loops.a and stencil.loops.b"
    )
    with pytest.raises(AttributeError, match="has no loop c a map of affine"):
        diamond.loops.c  # noqa: B018
    with pytest.raises(ValueError, match="no map of affine\\(...\\) in"):
        Schedule(stencil).tag(stencil.loops.a, "unr")


def test_a_handle_of_a_fused_loop_is_the_loop_by_any_of_its_handles() -> None:
    fused = Schedule(burgers).fuse(burgers.flux.j, burgers.divergence.i, shift=1)
    assert fused.nest[-1] == "burgers.flux.j"
    by_flux = fused.split(burgers.flux.j, 2)
    by_divergence = fused.split(burgers.divergence.i, 2)
    assert by_flux.order == by_divergence.order
    assert by_divergence.history[-1] == "split(burgers.divergence.i, 2)"
    assert by_divergence.nest[-2:] == ("burgers.flux.j.outer", "burgers.flux.j.inner")


# }}}


# {{{ what is printed


def test_a_refusal_names_loops_by_their_paths_and_no_loopy_names() -> None:
    with pytest.raises(IllegalCast) as caught:
        Schedule(three, sizes={"n": 16}).fuse(three.flux.j, three.divergence.i)
    message = str(caught.value)
    assert message.startswith("fuse(three.flux.j, three.divergence.i) illegal: ")
    assert message.splitlines()[0].endswith(
        "fuse(three.flux.j, three.divergence.i, shift=1) runs every dependence "
        "between them forward"
    )
    assert "_0" not in message and "_1" not in message
    fused = Schedule(three).fuse(three.flux.j, three.divergence.i, shift=1)
    with pytest.raises(IllegalCast) as caught:
        fused.tag(three.flux.j, "g.0")
    assert "the loop three.flux.j on g.0" in str(caught.value)
    assert "_0" not in str(caught.value)


def test_the_steps_and_the_facts_name_loops_and_arrays_by_their_paths() -> None:
    schedule = (
        Schedule(burgers, sizes={"n": 16})
        .fuse(burgers.flux.j, burgers.divergence.i, shift=1)
        .contract(burgers.f)
    )
    assert repr(schedule) == (
        "Schedule(burgers, target='c')"
        ".fuse(burgers.flux.j, burgers.divergence.i, shift=1)"
        ".contract(burgers.f, lambda j: j % 3)"
    )
    statements = [fact.statement for fact in schedule.facts()]
    assert statements[-1] == (
        "no read of burgers.f sees its slot overwritten after contract(burgers.f, "
        "lambda j: j % 3): burgers.f kept in 3 cells, f[j] in slot j % 3"
    )
    # the window rests on the fact the schedule was made with (#290)
    assert statements[0] == (
        "every cell of burgers.f that burgers reads, burgers.flux has stored by "
        "the time it is read, so burgers runs without the zeros burgers.f is "
        "made with"
    )
    assert schedule.key == (
        "burgers[c].fuse(burgers.flux.j, burgers.divergence.i, shift=1)"
        ".contract(burgers.f)"
    )


def test_schedule_loop_and_loop_names_reach_expand_reduction_loops() -> None:
    """Public Schedule.loop(name) and loop_names() reach transform-created loops."""

    @kernel
    def matmul(
        a: Arr[Fin[m], Fin[k], Real],  # noqa: F821
        b: Arr[Fin[k], Fin[n], Real],  # noqa: F821
        c: Arr[Fin[m], Fin[n], Real],  # noqa: F821
    ):
        for i, j in c.dom:
            c[i, j] = reduce_sum(a[i, r] * b[r, j] for r in a.dom[i])

    expanded = Schedule(matmul).expand_reduction(matmul.c)
    names = expanded.loop_names()
    assert "i" in names and "j" in names and "r" in names
    assert any(n.endswith("_zero") for n in names)
    zero_loop = next(n for n in names if n.endswith("_zero"))
    assert isinstance(expanded.loop(zero_loop), Loop)

    # Split and unroll using public Schedule.loop(...) without touching _handle_of.
    tiled = (
        expanded.split(expanded.loop("i"), 2)
        .split(expanded.loop("j"), 2)
        .unroll(expanded.loop("r"), 2)
    )
    assert "i_outer" in tiled.loop_names()
    assert "r_inner" in tiled.loop_names()
    assert isinstance(tiled.loop("i_outer"), Loop)

    fn = tiled.compile("c")
    rng = np.random.default_rng(0)
    a_np = rng.standard_normal((6, 4))
    b_np = rng.standard_normal((4, 6))
    c_np = np.zeros((6, 6))
    fn(a=a_np, b=b_np, c=c_np)
    np.testing.assert_allclose(c_np, a_np @ b_np, rtol=1e-12, atol=1e-12)

    with pytest.raises(
        ValueError, match="unknown loop 'no_such_loop'.*available loops"
    ):
        expanded.loop("no_such_loop")


def test_schedule_loop_reaches_expand_reduction_zero_and_acc_splits() -> None:
    """Schedule.loop() and loop_names() reach r_zero, r_acc, and lane_acc splits."""

    @kernel
    def two_stmt_folded(
        a: Arr[Fin[n_lanes], Fin[m], Fin[k], Real],  # noqa: F821
        b: Arr[Fin[k], Fin[n], Real],  # noqa: F821
        scale: Arr[Fin[n_lanes], Fin[m], Real],  # noqa: F821
        c: Arr[Fin[n_lanes], Fin[m], Fin[n], Real],  # noqa: F821
        out: Arr[Fin[n_lanes], Fin[m], Real],  # noqa: F821
    ):
        for lane, r in out.dom:
            out[lane, r] = scale[lane, r]
            for j in c.dom[lane, r]:
                c[lane, r, j] = reduce_sum(
                    a[lane, r, t] * b[t, j] for t in a.dom[lane, r]
                )

    expanded = Schedule(two_stmt_folded).expand_reduction(
        two_stmt_folded.c, over=(two_stmt_folded.lane, two_stmt_folded.r)
    )
    names = expanded.loop_names()
    for split_name in ("r_zero", "r_acc", "lane_acc"):
        assert split_name in names
        handle = expanded.loop(split_name)
        assert isinstance(handle, Loop)

    scheduled = expanded.tile(
        expanded.loop("lane_acc"), expanded.loop("r_acc"), 2, 2
    ).unroll(expanded.loop("r_zero"), 2)
    assert "r_acc_outer" in scheduled.loop_names()
    assert "lane_acc_inner" in scheduled.loop_names()
    assert isinstance(scheduled.loop("r_acc_outer"), Loop)
    assert isinstance(scheduled.loop("lane_acc_inner"), Loop)

    fn = scheduled.compile("c")
    rng = np.random.default_rng(7)
    a_np = rng.standard_normal((4, 6, 5))
    b_np = rng.standard_normal((5, 3))
    sc_np = rng.standard_normal((4, 6))
    c_np = np.zeros((4, 6, 3))
    out_np = np.zeros((4, 6))
    fn(a=a_np, b=b_np, scale=sc_np, c=c_np, out=out_np)
    np.testing.assert_allclose(
        c_np, np.einsum("lrt,tj->lrj", a_np, b_np), rtol=1e-12, atol=1e-12
    )
    np.testing.assert_allclose(out_np, sc_np, rtol=1e-12, atol=1e-12)


# }}}
