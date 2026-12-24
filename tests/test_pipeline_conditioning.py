"""Scale cliffs between the stages of a pipeline, found and removed."""

from __future__ import annotations

import math
import shutil
from dataclasses import replace

import numpy as np
import pymbolic.primitives as prim
import pytest

from loopty import (
    Arr,
    Fin,
    IllegalCast,
    LoopStage,
    Pipeline,
    Schedule,
    Stage,
    compile_pipeline,
    dims,
    kernel,
    let,
    reduce_sum,
    table,
)
from loopty.ir.interpret import interpret
from loopty.pipeline import edge_scales
from loopty.pipeline.conditioning import _worse
from loopty.pipeline.value_ranges import Leaves, Ranges

needs_cc = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

n, m = dims("n m")
P = 6
TERMS = 24


def stages(dtype, small, large, seed=0):
    """``u = A x`` and ``y = B u``, whose tables have the scales given per index."""
    rng = np.random.default_rng(seed)
    a = (rng.uniform(0.5, 1, (P, P)) * np.broadcast_to(small, P)[:, None]).astype(dtype)
    b = (rng.uniform(0.5, 1, (P, P)) * np.broadcast_to(large, P)[None, :]).astype(dtype)
    A, B = table(a), table(b)

    @kernel
    def analyse(x: Arr[n, P, dtype], u: Arr[n, P, dtype]):
        for s, j in u.dom:
            u[s, j] = reduce_sum(A[j, i] * x[s, i] for i in Fin.loop(P))

    @kernel
    def evaluate(u: Arr[n, P, dtype], y: Arr[n, P, dtype]):
        for s, i in y.dom:
            y[s, i] = reduce_sum(B[i, j] * u[s, j] for j in Fin.loop(P))

    return analyse, evaluate, a, b


def pipeline(*stages_, **given):
    return Pipeline("transform", stages_, inputs=("x",), outputs=("y",), **given)


def exact(x, a, b):
    wide = [np.asarray(t, dtype=np.longdouble) for t in (x, a, b)]
    return wide[0] @ wide[1].T @ wide[2].T


def compiled(pipe, x):
    y = np.zeros_like(x)
    compile_pipeline(pipe, target="c")(x=x.copy(), y=y)
    return y


def native(pipe, x):
    """The kernels run as Python, one after the other."""
    held = {"x": x.copy(), "y": np.zeros_like(x), "u": np.zeros_like(x)}
    for flat in pipe._flat_stages:
        kernel_ = flat.stage.schedule
        kernel_ = getattr(kernel_, "_source", kernel_)
        kernel_(**{p: held[b] for p, b in flat.resolved_args.items()})
    return held["y"]


def signal(dtype, size=3, scale=1.0):
    return (np.random.default_rng(1).standard_normal((size, P)) * scale).astype(dtype)


# {{{ the audit


def test_the_audit_names_both_tables_and_the_index() -> None:
    analyse, evaluate, _a, _b = stages(np.float64, 1e-22, 1e22)
    report = pipeline(analyse, evaluate).audit_conditioning()
    assert not report.ok
    (cliff,) = report.cliffs
    assert (cliff.buffer, cliff.axis) == ("u", 1)
    assert (cliff.producers, cliff.consumers) == (("analyse",), ("evaluate",))
    assert cliff.apart == pytest.approx(math.log2(1e44), abs=2)
    assert "u, from analyse to evaluate" in str(report)
    assert "equilibrate_edges()" in str(report)


def test_tables_of_one_scale_are_no_cliff() -> None:
    analyse, evaluate, _a, _b = stages(np.float64, 1.0, 1.0)
    pipe = pipeline(analyse, evaluate)
    report = pipe.audit_conditioning()
    assert report.ok, str(report)
    assert str(report).startswith("transform: no scale cliffs")
    assert pipe.equilibrate_edges() is pipe


def test_magnitudes_show_the_subnormal_results() -> None:
    analyse, evaluate, _a, _b = stages(np.float32, 1e-22, 1e22)
    pipe = pipeline(analyse, evaluate, size_hints={"n": 3})
    fine = pipe.audit_conditioning(magnitudes={"x": (1e-3, 10.0)})
    assert [leaf for leaf in fine.leaves if leaf.large] == []
    small = pipe.audit_conditioning(magnitudes={"x": (1e-20, 1e-17)})
    assert any("analyse" in str(leaf) and "as small as" in str(leaf)
               for leaf in small.leaves)
    with pytest.raises(ValueError, match="smallest and the largest"):
        pipe.audit_conditioning(magnitudes={"x": (0.0, 1.0)})
    with pytest.raises(ValueError, match="has the inputs x"):
        pipe.audit_conditioning(magnitudes={"q": (1.0, 1.0)})


# }}}


# {{{ the rescaling


CASES = {
    "one scale": (1e-22, 1e22),
    "the reverse": (1e22, 1e-22),
    "by index": (10.0 ** -np.arange(0, 24, 4), 10.0 ** np.arange(0, 24, 4)),
}


@needs_cc
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("size", [0, 1, 5])
def test_the_scaled_pipeline_gives_the_same_bits(dtype, case, size) -> None:
    analyse, evaluate, _a, _b = stages(dtype, *CASES[case])
    pipe = pipeline(analyse, evaluate)
    out = pipe.equilibrate_edges(radix2=True)
    assert not out.audit_conditioning().cliffs
    x = signal(dtype, size)
    before = compiled(pipe, x)
    np.testing.assert_array_equal(compiled(out, x), before)
    np.testing.assert_array_equal(native(out, x), native(pipe, x))
    assert "assumed: no product or sum overflows" in str(out.conditioning_report())


@needs_cc
def test_float32_gets_back_the_digits_that_subnormals_lost() -> None:
    analyse, evaluate, a, b = stages(np.float32, 1e-22, 1e22)
    pipe = pipeline(analyse, evaluate)
    out = pipe.equilibrate_edges()
    x = signal(np.float32, 40, 1e-20)
    want = exact(x, a, b)

    def error(y):
        return float(np.max(np.abs(y - want)) / np.max(np.abs(want)))

    assert error(compiled(pipe, x)) > 1e-4
    assert error(compiled(out, x)) < 1e-6


def test_same_bits_are_claimed_only_where_nothing_leaves_the_range() -> None:
    analyse, evaluate, _a, _b = stages(np.float64, 1e-22, 1e22)
    pipe = pipeline(analyse, evaluate, size_hints={"n": 3})
    fine = pipe.equilibrate_edges(magnitudes={"x": (1e-3, 10.0)}).conditioning_report()
    assert fine.same_bits and not fine.unknown
    assert "the same bits as before" in str(fine)
    analyse, evaluate, _a, _b = stages(np.float32, 1e-22, 1e22)
    pipe = pipeline(analyse, evaluate, size_hints={"n": 3})
    lost = pipe.equilibrate_edges(magnitudes={"x": (1e-20, 1e-17)})
    assert not lost.conditioning_report().same_bits


def test_a_result_pushed_out_of_range_is_refused() -> None:
    """The buffer is of ordinary size here only because the input is tiny."""
    analyse, evaluate, _a, _b = stages(np.float32, 1e30, 1e-30)
    pipe = pipeline(analyse, evaluate, size_hints={"n": 3})
    with pytest.raises(IllegalCast, match="out of range"):
        pipe.equilibrate_edges(magnitudes={"x": (1e-30, 1e-28)})


def test_a_schedule_is_taken_again() -> None:
    analyse, evaluate, _a, _b = stages(np.float64, 1e-22, 1e22)
    pipe = pipeline(
        Schedule(analyse).split(analyse.s, 2), Stage(evaluate, name="second")
    )
    out = pipe.equilibrate_edges()
    first = out._flat_stages[0].stage.schedule
    assert len(first._steps) == 1
    assert out._flat_stages[1].stage.name == "second"


@needs_cc
def test_factorials_against_powers() -> None:
    """The expansion of order 24: ``c / k!`` times ``(1/h)**k``."""
    F = table(np.array([1 / math.factorial(k) for k in range(TERMS)], dtype=np.float32))
    H = table(np.array([6.0**k for k in range(TERMS)], dtype=np.float32))
    f32 = np.float32

    @kernel
    def shift(x: Arr[n, TERMS, f32], u: Arr[n, TERMS, f32]):
        for i, k in u.dom:
            u[i, k] = F[k] * x[i, k]

    @kernel
    def total(u: Arr[n, TERMS, f32], y: Arr[n, f32]):
        for i in y.dom:
            y[i] = reduce_sum(H[k] * u[i, k] for k in Fin.loop(TERMS))

    pipe = pipeline(shift, total)
    (cliff,) = pipe.audit_conditioning().cliffs
    assert cliff.index == TERMS - 1
    out = pipe.equilibrate_edges()
    x = np.random.default_rng(2).uniform(1, 2, (4, TERMS)).astype(f32)
    results = []
    for each in (pipe, out):
        y = np.zeros(4, f32)
        compile_pipeline(each, target="c")(x=x, y=y)
        results.append(y)
    np.testing.assert_array_equal(*results)


@needs_cc
def test_two_readers_and_a_loop() -> None:
    analyse, evaluate, _a, _b = stages(np.float64, 1e-22, 1e22)

    B2 = table(np.full((P, P), 1e21))

    @kernel
    def more(y: Arr[n, P, np.float64], u: Arr[n, P, np.float64]):
        for s, i in y.dom:
            y[s, i] += reduce_sum(B2[i, j] * u[s, j] for j in Fin.loop(P))

    pipe = Pipeline(
        "twice", [analyse, evaluate, LoopStage("r", 2, [Stage(more)])],
        inputs=("x",), outputs=("y",),
    )
    out = pipe.equilibrate_edges()
    x = signal(np.float64)
    np.testing.assert_array_equal(compiled(out, x), compiled(pipe, x))
    ((_key, powers),) = out.conditioning_report().powers.items()
    assert powers.min() > 60


# }}}


# {{{ named values, and conditions on the table that takes the powers


T = table(np.array([1.0, 3.0, 5.0, 7.0, 9.0, 11.0]) * 1e22)
SMALL = table(np.array([3.0, 1.0, 7.0, 5.0, 9.0, 2.0]) * 1e-22)


@kernel
def tiny(x: Arr[n, P, np.float64], u: Arr[n, P, np.float64]):
    for s, j in u.dom:
        u[s, j] = SMALL[j] * x[s, j]


@kernel
def named(x: Arr[n, P, np.float64], u: Arr[n, P, np.float64],
          y: Arr[n, P, np.float64]):
    for s, j in y.dom:
        a = let(T[j] * x[s, j])
        y[s, j] = a * u[s, j] + a * u[s, j] * 3


@kernel
def named_and_used_again(x: Arr[n, P, np.float64], u: Arr[n, P, np.float64],
                         y: Arr[n, P, np.float64], z: Arr[n, P, np.float64]):
    for s, j in y.dom:
        a = let(T[j] * x[s, j])
        y[s, j] = a * u[s, j]
        if a > 2e22:
            z[s, j] = a + a / 3


@kernel
def named_in_a_sum(u: Arr[n, P, np.float64], y: Arr[n, P, np.float64]):
    for s, j in y.dom:
        a = let(reduce_sum(T[i] * u[s, i] for i in Fin.loop(P)))
        y[s, j] = a * a + a if j < 0 else a + 2 * a


@kernel
def chosen(x: Arr[n, P, np.float64], u: Arr[n, P, np.float64],
           y: Arr[n, P, np.float64]):
    for s, j in y.dom:
        if T[j] > 8e22:
            y[s, j] = T[j] * u[s, j]
        elif T[j] > 4e22:
            y[s, j] = 2 * (T[j] * u[s, j])
        else:
            y[s, j] = x[s, j] + T[j] * u[s, j]


def three_ways(pipe, x):
    """The outputs of generated C on numpy, of native C, and of the terms by hand."""
    found = []
    for native_ in (False, True):
        out = {name: np.zeros_like(x) for name in pipe.outputs}
        compile_pipeline(pipe, target="c", native=native_)(x=x.copy(), **out)
        found.append(out)
    held = {name: np.zeros_like(x) for name in pipe.buffer_specs} | {"x": x.copy()}
    for flat in pipe._flat_stages:
        interpret(flat.term, {p: held[b] for p, b in flat.resolved_args.items()})
    return [*found, {name: held[name] for name in pipe.outputs}]


READERS = [named, named_and_used_again, named_in_a_sum, chosen]


@needs_cc
@pytest.mark.parametrize("reader", READERS, ids=lambda k: k.__name__)
def test_a_table_in_a_named_value_or_a_condition(reader) -> None:
    outputs = [p for p in reader.term.param_names if p in "yz"]
    pipe = Pipeline("p", [tiny, reader], inputs=("x",), outputs=tuple(outputs))
    out = pipe.equilibrate_edges()
    assert out is not pipe
    x = signal(np.float64, size=4)
    want = three_ways(pipe, x)
    for old, new in zip(want, three_ways(out, x), strict=True):
        for name in outputs:
            assert np.any(old[name])
            np.testing.assert_array_equal(new[name], old[name])
            np.testing.assert_array_equal(new[name], want[0][name])
    # A value that had a name of its own in the C code still has one.
    codes = [p.compile_c(native=False).c_source for p in (pipe, out)]
    counts = [code.count("let_") for code in codes]
    assert counts[1] >= counts[0], codes[1]


@needs_cc
def test_two_stages_with_one_name_are_judged_each_on_its_own() -> None:
    def twin(scale):
        A = table(np.full(P, scale))

        @kernel
        def twin(u: Arr[n, P, np.float64], y: Arr[n, P, np.float64]):
            for s, j in y.dom:
                y[s, j] += A[j] * u[s, j]

        return twin

    pipe = Pipeline(
        "p", [tiny, twin(1e22), twin(1e23)], inputs=("x",), outputs=("y",),
        size_hints={"n": 2},
    )
    found = pipe.audit_conditioning(magnitudes={"x": (1e-310, 1e-305)})
    assert {leaf.index for leaf in found.leaves if leaf.stage == "twin"} == {1, 2}

    def leaf(index, exponent):
        return Leaves("twin", "s", "a", "f:1", "float64", exponent, True, index)

    before = Ranges((leaf(1, 2000.0),), ())
    moved = Ranges((leaf(2, 1500.0),), ())
    assert _worse(before, moved, {1, 2}) is moved.leaves[0]
    assert _worse(before, before, {1, 2}) is None
    assert _worse(before, moved, {1}) is None
    more = Ranges((leaf(1, 2000.0), leaf(1, 1500.0)), ())
    assert _worse(before, more, {1, 2}) is more.leaves[1]


# }}}


# {{{ what is refused


def test_a_stage_that_is_not_linear_is_refused() -> None:
    analyse, evaluate, _a, b = stages(np.float64, 1e-22, 1e22)
    B = table(b)

    @kernel
    def squares(u: Arr[n, P, np.float64], y: Arr[n, P, np.float64]):
        for s, i in y.dom:
            y[s, i] = reduce_sum(B[i, j] * u[s, j] * u[s, j] for j in Fin.loop(P))

    pipe = pipeline(analyse, squares)
    assert "not linear" in str(pipe.audit_conditioning())
    with pytest.raises(IllegalCast, match="in squares, .*not linear"):
        pipe.equilibrate_edges()


def test_a_read_without_a_table_is_refused() -> None:
    analyse, evaluate, _a, _b = stages(np.float64, 1e-22, 1e22)

    @kernel
    def norm(u: Arr[n, P, np.float64], z: Arr[n, np.float64]):
        for s in z.dom:
            z[s] = reduce_sum(u[s, j] for j in Fin.loop(P))

    pipe = Pipeline(
        "both", [analyse, evaluate, norm], inputs=("x",), outputs=("y", "z")
    )
    with pytest.raises(IllegalCast, match="in norm, .*no factor from a table"):
        pipe.equilibrate_edges()


def test_a_buffer_that_the_caller_sees_is_refused() -> None:
    analyse, evaluate, _a, _b = stages(np.float64, 1e-22, 1e22)
    pipe = Pipeline("shown", [analyse, evaluate], inputs=("x",), outputs=("u", "y"))
    with pytest.raises(IllegalCast, match="u is an output"):
        pipe.equilibrate_edges()


def test_the_arguments_are_checked() -> None:
    analyse, evaluate, _a, _b = stages(np.float64, 1e-22, 1e22)
    pipe = pipeline(analyse, evaluate)
    with pytest.raises(ValueError, match="powers of two only"):
        pipe.equilibrate_edges(radix2=False)
    with pytest.raises(ValueError, match="no table .* at 'x'; they do at u"):
        pipe.equilibrate_edges(buffers=["x"])
    with pytest.raises(ValueError, match="threshold"):
        pipe.audit_conditioning(threshold=0)


# }}}


# {{{ the check


def scaled_consumer():
    _first, evaluate, _a, _b = stages(np.float64, 1e-22, 1e22)
    powers = np.arange(P) + 70
    new, claims = edge_scales.rewrite(evaluate.term, {"u"}, "u", 1, powers)
    return evaluate.term, new, powers, claims


def test_the_check_accepts_the_rewrite() -> None:
    old, new, powers, claims = scaled_consumer()
    edge_scales.check(old, new, {"u"}, 1, powers, claims)


@pytest.mark.parametrize("bug", ["one entry", "no change", "digits lost", "claim"])
def test_the_check_catches_a_wrong_table(bug) -> None:
    old, new, powers, claims = scaled_consumer()
    ((name, held),) = new.tables
    if bug == "one entry":
        values = held.values.copy()
        values[2, 3] *= 2
        new = replace(new, tables=((name, table(values)),))
    elif bug == "no change":
        new = replace(new, tables=((name, table(old.tables[0][1].values)),))
    elif bug == "digits lost":
        powers = np.full(P, 1140)  # 1e22 / 2**1140 is subnormal
        new, claims = edge_scales.rewrite(old, {"u"}, "u", 1, powers)
    else:
        claims = {name: edge_scales.Absorber(claims[name].table, ((1, 1),))}
    with pytest.raises(edge_scales.Unscalable):
        edge_scales.check(old, new, {"u"}, 1, powers, claims)


@pytest.mark.parametrize("field", ["lets", "path", "claim"])
def test_the_check_reads_named_values_conditions_and_claims(field) -> None:
    """A table scaled under its old name, where something else still reads it."""
    term = (chosen if field == "path" else named).term
    powers = np.full(P, 70)
    new, claims = edge_scales.rewrite(term, {"u"}, "u", 1, powers)
    edge_scales.check(term, new, {"u"}, 1, powers, claims)
    (scaled_name,) = claims
    first, *rest = new.stmts
    old = term
    if field == "path":
        ((condition, on),) = first.path
        wrong = type(condition)(
            type(condition.left)(prim.Variable(scaled_name), condition.left.index),
            condition.operator, condition.right,
        )
        new = replace(new, stmts=(replace(first, path=((wrong, on),)), *rest))
    elif field == "lets":
        (value,) = first.lets
        new = replace(new, stmts=(replace(first, lets=(value * 2,)), *rest))
        lost = replace(new, stmts=(replace(first, lets=()), *rest))
        with pytest.raises(edge_scales.Unscalable, match="lost its name"):
            edge_scales.check(old, lost, {"u"}, 1, powers, claims)
    else:
        event = replace(term.stmts[0], expr=first.lets[0], lets=())
        old = replace(old, evaluations=(event,))
        assert dict(edge_scales.rewrite(old, {"u"}, "u", 1, powers)[1]).keys() == {
            "T_2"
        }
        new = replace(new, evaluations=(event,))
    with pytest.raises(edge_scales.Unscalable):
        edge_scales.check(old, new, {"u"}, 1, powers, claims)


def test_a_named_value_outside_the_expression_keeps_its_table() -> None:
    first = named.term.stmts[0]
    term = replace(named.term, stmts=(
        replace(first, lets=(*first.lets, prim.Subscript(
            prim.Variable("T"), (first.assignee.indices[1],)
        ) + 1)),
    ))
    powers = np.full(P, 70)
    new, claims = edge_scales.rewrite(term, {"u"}, "u", 1, powers)
    assert set(claims) == {"T_2"} and new.stmts[0].lets[-1] is not None
    np.testing.assert_array_equal(dict(new.tables)["T"].values, T.values)
    edge_scales.check(term, new, {"u"}, 1, powers, claims)


# }}}
