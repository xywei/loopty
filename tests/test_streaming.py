"""Streaming, derived: ``split`` on an array's sums, ``running`` and ``offset``.

A kernel states the sum; the schedule derives the walk. Each step is general
(a sum over a long axis, a scan, a softmax-weighted mean with or without a
start, a log-sum-exp) and carries its own reason: a split regroups a sum by
blocks, a running sum holds its start plus every block, and a running sum
kept at any scale is the running sum times that scale, which cancels in a
ratio of the states and comes out of their log. isl decides where each
applies, and a step that cannot show what it owes is refused with words a
reader can act on.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky.prelude import Int, Real

from loopty import (
    Arr,
    Fin,
    IllegalStreaming,
    Schedule,
    Where,
    kernel,
    reduce_sum,
    running_max,
)
from loopty.math import exp, log

pytest.importorskip("loopy")


@kernel
def weighted_mean(
    s: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
    v: Arr[Fin[nk], Fin[d], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
    o: Arr[Fin[n], Fin[d], Real],  # noqa: F821
):
    """A softmax-weighted mean of the rows of v, with one more logit z[i] that
    carries no value."""
    for i, e in o.dom:
        o[i, e] = reduce_sum(exp(s[i, j]) * v[j, e] for j in s.dom[i]) / (
            exp(z[i]) + reduce_sum(exp(s[i, j]) for j in s.dom[i])
        )


@kernel
def plus_row_sums(
    x: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
    c: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """y = c + the sum of each row of x: the start of a running sum is c."""
    for i in y.dom:
        y[i] = c[i] + reduce_sum(x[i, j] for j in x.dom[i])


@kernel
def integer_sums(
    x: Arr[Fin[n], Fin[nk], Int],  # noqa: F821
    y: Arr[Fin[n], Int],  # noqa: F821
):
    """An integral sum is compared exact, bit for bit."""
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in x.dom[i])


@kernel
def every_other_four(
    x: Arr[Where[i : Fin[n], j : Fin[nk], j % 8 < 4], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """A row of four keys, four left out, four keys, ...: blocks of four have gaps."""
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in x.dom[i])


@kernel
def plain_log_sum(
    s: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """The normalizer alone: no ratio for an offset to cancel in."""
    for i in y.dom:
        y[i] = exp(z[i]) + reduce_sum(exp(s[i, j]) for j in s.dom[i])


@kernel
def shifted_terms(
    s: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
    o: Arr[Fin[n], Real],  # noqa: F821
):
    """The numerator reads s outside an exponential."""
    for i in o.dom:
        o[i] = reduce_sum(exp(s[i, j]) * s[i, j] for j in s.dom[i]) / (
            exp(z[i]) + reduce_sum(exp(s[i, j]) for j in s.dom[i])
        )


@kernel
def softmax_mean(
    s: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
    v: Arr[Fin[nk], Fin[d], Real],  # noqa: F821
    o: Arr[Fin[n], Fin[d], Real],  # noqa: F821
):
    """A softmax-weighted mean with nothing beside the sums: FlashAttention
    without a sink."""
    for i, e in o.dom:
        o[i, e] = reduce_sum(exp(s[i, j]) * v[j, e] for j in s.dom[i]) / reduce_sum(
            exp(s[i, j]) for j in s.dom[i]
        )


@kernel
def prior_per_column(
    s: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
    v: Arr[Fin[nk], Fin[d], Real],  # noqa: F821
    z: Arr[Fin[d], Real],  # noqa: F821
    o: Arr[Fin[n], Fin[d], Real],  # noqa: F821
):
    """The numerator starts from exp(z[e]), which varies along the column e that
    the running maximum is kept once for."""
    for i, e in o.dom:
        o[i, e] = (
            exp(z[e]) + reduce_sum(exp(s[i, j]) * v[j, e] for j in s.dom[i])
        ) / reduce_sum(exp(s[i, j]) for j in s.dom[i])


@kernel
def two_priors(
    s: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
    v: Arr[Fin[nk], Fin[d], Real],  # noqa: F821
    a: Arr[Fin[n], Real],  # noqa: F821
    w: Arr[Fin[n], Fin[d], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
    o: Arr[Fin[n], Fin[d], Real],  # noqa: F821
):
    """The numerator and the normalizer start from exp of different logits."""
    for i, e in o.dom:
        o[i, e] = (
            exp(a[i]) * w[i, e] + reduce_sum(exp(s[i, j]) * v[j, e] for j in s.dom[i])
        ) / (exp(z[i]) + reduce_sum(exp(s[i, j]) for j in s.dom[i]))


@kernel
def log_sum_exp(
    s: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """The log of the normalizer, with one more logit z[i]."""
    for i in y.dom:
        y[i] = log(exp(z[i]) + reduce_sum(exp(s[i, j]) for j in s.dom[i]))


@kernel
def plain_log_sum_exp(
    s: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    """The log of a sum of exponentials, nothing beside the sum."""
    for i in y.dom:
        y[i] = log(reduce_sum(exp(s[i, j]) for j in s.dom[i]))


def _inputs(rng, n=5, m=11, d=3):
    return {
        "s": Arr.from_numpy(rng.normal(size=(n, m))),
        "v": Arr.from_numpy(rng.normal(size=(m, d))),
        "z": Arr.from_numpy(rng.normal(size=n)),
        "o": Arr.zeros((n, d), np.float64),
    }


def _data(kernel_, rng, n=5, m=11, d=3):
    """Drawn inputs for every argument of ``kernel_``, the outputs zero."""
    shapes = {
        "s": (n, m),
        "v": (m, d),
        "a": (n,),
        "w": (n, d),
        "z": (d,) if kernel_ is prior_per_column else (n,),
    }
    data = {name: Arr.from_numpy(rng.normal(size=shapes[name])) for name in shapes}
    data["o"] = Arr.zeros((n, d), np.float64)
    data["y"] = Arr.zeros(n, np.float64)
    return {name: data[name] for name in kernel_.arg_types}


def _derived(kernel_, out, keep, block=4):
    """The three steps on ``kernel_``'s output ``out``."""
    sums = getattr(kernel_, out).j
    return (
        Schedule(kernel_)
        .split(sums, block)
        .running(sums.outer, keep=keep)
        .offset(kernel_.s, by=running_max, keep="m")
    )


def _differential(kernel_, schedule, data):
    from loopty.backends.executor import LoopyExecutor

    fact = LoopyExecutor().differential(kernel_, schedule, data)
    assert fact.status.value == "tested", fact.provenance


# {{{ handles: a statement's loops and sums, through its array


def test_an_arrays_sums_and_loops_have_handles():
    assert repr(weighted_mean.o.j) == "weighted_mean.o.j"
    assert repr(weighted_mean.o.j.outer) == "weighted_mean.o.j.outer"
    assert weighted_mean.o.j.sums
    assert repr(weighted_mean.o.i) == "weighted_mean.o.i"
    assert weighted_mean.o.i == weighted_mean.i
    assert not weighted_mean.o.i.sums
    assert repr(weighted_mean.o.sums.j) == "weighted_mean.o.j"


def test_an_array_has_no_loop_it_does_not_run_in():
    with pytest.raises(AttributeError) as caught:
        weighted_mean.o.k
    message = str(caught.value)
    assert "weighted_mean.o is an array, which has no loop or sum named k" in message
    assert "i, e and j" in message


@kernel
def loop_and_sum_named_j(
    x: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
    y: Arr[Fin[n], Fin[nk], Real],  # noqa: F821
):
    """One statement of y runs in a loop j, another sums over a j."""
    for i, j in y.dom:
        y[i, j] = x[i, j]
    for i, k in y.dom:
        y[i, k] = y[i, k] + reduce_sum(x[i, j] for j in x.dom[i])


def test_a_loop_and_a_sum_of_one_name_are_refused_naming_both():
    with pytest.raises(AttributeError) as caught:
        loop_and_sum_named_j.y.j
    message = str(caught.value)
    assert "loop_and_sum_named_j.y.loops.j" in message
    assert "loop_and_sum_named_j.y.sums.j" in message


# }}}


# {{{ split: the sum, a block at a time


def test_split_on_a_sum_splits_it_in_the_math():
    split = (
        Schedule(weighted_mean)
        .split(weighted_mean.o.j, 4)
        .example(**_inputs(np.random.default_rng(6)))
    )
    listing = split.listing()
    # each sum over j is a sum over the blocks t of a sum over the j of block t
    assert listing.count("reduce_sum(reduce_sum(") == 2
    assert "for t if t >= 0" in listing and "j <= 3 + 4t" in listing
    _differential(weighted_mean, split, _inputs(np.random.default_rng(0)))
    rows = {fact.kind: fact for fact in split.facts()}
    row = rows["derivation"]
    assert row.status.value == "tested"
    assert row.statement.startswith(
        "split(weighted_mean.o.j, 4): over the reals, each of weighted_mean.o's sums "
        "over j is the sum over its blocks t of the sum over the j of block t"
    )
    assert rows["derivation-decided"].status.value == "decided"
    assert rows["derivation-decided"].decided_by == "isl"


def test_split_on_an_exact_output_is_refused_saying_why():
    with pytest.raises(IllegalStreaming) as caught:
        Schedule(integer_sums).split(integer_sums.y.j, 4)
    message = str(caught.value)
    assert message.startswith("split(integer_sums.y.j, 4): integer_sums.y is compared")
    assert (
        "exact, bit for bit, and splitting its sums into block sums adds them in"
        in (message)
    )


def test_split_on_a_sum_after_a_cast_is_refused_saying_where_to_put_it():
    with pytest.raises(IllegalStreaming) as caught:
        Schedule(weighted_mean).parallel(weighted_mean.i).split(weighted_mean.o.j, 4)
    message = str(caught.value)
    assert "comes after parallel(weighted_mean.i)" in message
    assert "put split(weighted_mean.o.j, 4) before parallel(weighted_mean.i)" in (
        message
    )


def test_a_block_of_no_terms_is_refused():
    with pytest.raises(IllegalStreaming, match="at least one"):
        Schedule(weighted_mean).split(weighted_mean.o.j, 0)


# }}}


# {{{ running: a sum over blocks, kept as it runs


def test_running_keeps_a_sum_with_its_start_in_the_cell_before_the_first_block():
    streamed = (
        Schedule(plus_row_sums)
        .split(plus_row_sums.y.j, 3)
        .running(plus_row_sums.y.j.outer, keep="acc")
    )
    listing = streamed.listing()
    # the walk's nest keeps the last block's bound; the start says it is t = 0
    assert "for i, t in {0 <= i < n and t >= 0 and 3t < nk}:" in listing
    assert "# if t = 0: the cell before the row's first block; running" in listing
    assert "acc[i, t] = c[i]" in listing
    assert "acc[i, t + 1] = acc[i, t] + reduce_sum(x[i, j] for j if" in listing
    assert "y[i] = acc[i, t + 1]" in listing
    rng = np.random.default_rng(1)
    data = {
        "x": Arr.from_numpy(rng.normal(size=(4, 10))),
        "c": Arr.from_numpy(rng.normal(size=4)),
        "y": Arr.zeros(4, np.float64),
    }
    _differential(plus_row_sums, streamed, data)
    facts = streamed.example(**data).facts()
    kinds = [fact.kind for fact in facts]
    assert kinds.count("derivation") == 2
    assert all(fact.status.value in ("decided", "tested") for fact in facts), [
        (fact.statement, fact.status.value) for fact in facts
    ]
    running = [fact for fact in facts if fact.kind == "derivation"][-1]
    assert "acc from c[i]" in running.statement
    assert "(running_sum_between)" in running.statement


def test_running_keeps_the_sums_over_the_keys_one_cell_per_key():
    streamed = Schedule(plus_row_sums).running(plus_row_sums.y.j, keep="acc")
    assert "acc[i, j + 1] = acc[i, j] + x[i, j]" in streamed.listing()
    rng = np.random.default_rng(2)
    data = {
        "x": Arr.from_numpy(rng.normal(size=(3, 7))),
        "c": Arr.from_numpy(rng.normal(size=3)),
        "y": Arr.zeros(3, np.float64),
    }
    _differential(plus_row_sums, streamed, data)


def test_blocks_with_a_gap_are_refused_with_isls_witness():
    split = Schedule(every_other_four).split(every_other_four.y.j, 4)
    with pytest.raises(IllegalStreaming) as caught:
        split.running(every_other_four.y.j.outer, keep="acc")
    message = str(caught.value)
    assert message.startswith("running(every_other_four.y.j.outer, keep='acc'): at i=")
    assert "the blocks of y's sums start twice, at t = " in message
    assert "(isl's witness)" in message
    assert message.endswith("split by a block that leaves no gap")


def test_running_names_one_array_per_sum():
    split = Schedule(weighted_mean).split(weighted_mean.o.j, 4)
    with pytest.raises(IllegalStreaming) as caught:
        split.running(weighted_mean.o.j.outer, keep="O")
    assert "keep= names one array per running sum" in str(caught.value)
    assert "has 2; name 2" in str(caught.value)


def test_running_takes_an_arrays_sums_and_not_a_loop():
    with pytest.raises(IllegalStreaming) as caught:
        Schedule(weighted_mean).running(weighted_mean.i, keep="acc")
    assert "weighted_mean.i is no array's sums" in str(caught.value)


def test_running_on_the_blocks_of_an_unsplit_sum_says_to_split_it_first():
    with pytest.raises(IllegalStreaming) as caught:
        Schedule(weighted_mean).running(weighted_mean.o.j.outer, keep=("O", "l"))
    assert "j is not split; split it first, split(weighted_mean.o.j, ...)" in str(
        caught.value
    )


def test_running_on_an_exact_output_is_refused_saying_why():
    """A running sum adds its terms in another order than the sum it replaces, as
    a split does: an output compared bit for bit is refused, not weakened."""
    with pytest.raises(IllegalStreaming) as caught:
        Schedule(integer_sums).running(integer_sums.y.j, keep="acc")
    message = str(caught.value)
    assert message.startswith(
        "running(integer_sums.y.j, keep='acc'): integer_sums.y is compared exact, "
        "bit for bit, and a running sum adds its start and its terms in another order"
    )


def test_running_names_new_arrays():
    split = Schedule(weighted_mean).split(weighted_mean.o.j, 4)
    with pytest.raises(IllegalStreaming, match="has a v already"):
        split.running(weighted_mean.o.j.outer, keep=("O", "v"))


# }}}


# {{{ offset: the running maximum, out of the exponentials


def _streamed(block=4):
    return (
        Schedule(weighted_mean)
        .split(weighted_mean.o.j, block)
        .running(weighted_mean.o.j.outer, keep=("O", "l"))
        .offset(weighted_mean.s, by=running_max, keep="m")
    )


def test_offset_by_the_running_max_rescales_each_state_when_the_max_moves():
    streamed = _streamed()
    listing = streamed.listing()
    assert "m[i, t] = z[i]" in listing
    assert "l[i, t] = 1.0" in listing
    assert "m[i, t + 1] = fmax(m[i, t], reduce_max(s[i, j] for j if" in listing
    assert "l[i, t + 1] = exp(m[i, t] - m[i, t + 1])*l[i, t]" in listing
    assert "reduce_sum(exp(s[i, j] - m[i, t + 1])*v[j, e] for j if" in listing
    assert "o[i, e] = O[i, t + 1, e] / l[i, t + 1]" in listing
    # m and l do not vary along e: stored once per block, at e = 0, and said so
    assert "# if t = 0 and e = 0: the cell before the row's first block; offset" in (
        listing
    )
    assert (
        "# if e = 0: each block of the row, after the one before; running, offset"
        in (listing)
    )
    assert "for i, t, e in {0 <= i < n and t >= 0 and 4t < nk and 0 <= e < d}:" in (
        listing
    )
    for block in (1, 3, 4, 16):
        _differential(
            weighted_mean, _streamed(block), _inputs(np.random.default_rng(block))
        )


def test_offset_keeps_large_scores_in_range():
    """With scores near float64's exponent limit the plain sum overflows; the
    offset keeps every weight at most one."""
    from loopty.backends.executor import LoopyExecutor

    data = _inputs(np.random.default_rng(3))
    data["s"] = Arr.from_numpy(data["s"].numpy() + 800.0)
    data["z"] = Arr.from_numpy(data["z"].numpy() + 800.0)
    out = np.asarray(LoopyExecutor().run(_streamed(), **data)["o"])
    assert np.isfinite(out).all()


def test_offset_reads_the_ledger_rows_of_each_step():
    facts = _streamed().example(**_inputs(np.random.default_rng(5))).facts()
    words = [fact.statement for fact in facts if fact.kind == "derivation"]
    assert [word.split(":")[0] for word in words] == [
        "split(weighted_mean.o.j, 4)",
        "running(weighted_mean.o.j.outer, keep=('O', 'l'))",
        "offset(weighted_mean.s, by=running_max, keep='m')",
    ]
    assert words[2].endswith(
        "over the reals, weighted_mean.o after the last block is unchanged when O "
        "and l are kept scaled by exp(-m[t]), whatever m holds "
        "(rescaled_running_sum_between, exp_of_a_sum, distribute)"
    )
    assert not [fact for fact in facts if fact.status.value in ("refuted", "assumed")]


def test_offset_of_a_term_outside_an_exponential_is_refused():
    split = (
        Schedule(shifted_terms)
        .split(shifted_terms.o.j, 4)
        .running(shifted_terms.o.j.outer, keep=("O", "l"))
    )
    with pytest.raises(IllegalStreaming) as caught:
        split.offset(shifted_terms.s, by=running_max, keep="m")
    message = str(caught.value)
    assert "O's block reads s outside one exponential, s[i, j]" in message
    assert message.endswith("only exp(s) has an offset to take out")


def test_offset_before_running_is_refused_saying_what_to_take_first():
    with pytest.raises(IllegalStreaming) as caught:
        Schedule(weighted_mean).offset(weighted_mean.s, by=running_max, keep="m")
    assert "no running sum holds exp(weighted_mean.s) yet" in str(caught.value)
    assert "running(...)" in str(caught.value)


def test_offset_of_states_read_otherwise_than_as_a_ratio_is_refused():
    streamed = (
        Schedule(plain_log_sum)
        .split(plain_log_sum.y.j, 4)
        .running(plain_log_sum.y.j.outer, keep="l")
    )
    with pytest.raises(IllegalStreaming) as caught:
        streamed.offset(plain_log_sum.s, by=running_max, keep="m")
    message = str(caught.value)
    assert (
        "reads the running states otherwise than as a ratio of them or through "
        "their log" in message
    )
    assert message.endswith(
        "offset a ratio, as a softmax's output is, or a log, as a log-sum-exp is"
    )


def test_offset_takes_the_running_max_and_says_so():
    split = (
        Schedule(weighted_mean)
        .split(weighted_mean.o.j, 4)
        .running(weighted_mean.o.j.outer, keep=("O", "l"))
    )
    with pytest.raises(IllegalStreaming, match="by=running_max"):
        split.offset(weighted_mean.s, by="max", keep="m")


def test_a_softmax_with_nothing_beside_its_sums_derives_unchanged():
    """No sink: the math is not changed to suit the step. The running maximum
    starts at the largest score of the row's first block, the states at 0."""
    streamed = _derived(softmax_mean, "o", ("O", "l"))
    listing = streamed.listing()
    assert "m[i, t] = reduce_max(s[i, j] for j if 0 <= j <= 3 and j < nk)" in listing
    assert "O[i, t, e] = 0.0" in listing and "l[i, t] = 0.0" in listing
    for block in (1, 4, 16):
        _differential(
            softmax_mean,
            _derived(softmax_mean, "o", ("O", "l"), block),
            _data(softmax_mean, np.random.default_rng(block)),
        )
    facts = streamed.example(**_data(softmax_mean, np.random.default_rng(7))).facts()
    assert not [fact for fact in facts if fact.status.value in ("refuted", "assumed")]


def test_a_start_that_varies_where_the_maximum_does_not_is_scaled_by_it():
    """exp(z[e]) starts O along e, and m is kept once per row: the start is
    scaled by exp(z[e] - m), and every column computes its own numbers."""
    streamed = _derived(prior_per_column, "o", ("O", "l"))
    listing = streamed.listing()
    assert "m[i, t] = reduce_max(s[i, j] for j if" in listing
    assert "O[i, t, e] = exp(z[e] - m[i, t])" in listing
    data = _data(prior_per_column, np.random.default_rng(8))
    _differential(prior_per_column, streamed, data)
    facts = streamed.example(**data).facts()
    assert not [fact for fact in facts if fact.status.value in ("refuted", "assumed")]


def test_starts_from_exp_of_different_logits_start_the_maximum_at_the_larger():
    streamed = _derived(two_priors, "o", ("O", "l"))
    listing = streamed.listing()
    assert "m[i, t] = fmax(a[i], z[i])" in listing
    assert "O[i, t, e] = exp(a[i] - m[i, t])*w[i, e]" in listing
    assert "l[i, t] = exp(z[i] - m[i, t])" in listing
    _differential(two_priors, streamed, _data(two_priors, np.random.default_rng(9)))


@pytest.mark.parametrize("kernel_", [log_sum_exp, plain_log_sum_exp])
def test_a_log_sum_exp_reads_its_offset_back_out_of_the_log(kernel_):
    """log(exp(m) * l) is m + log(l): the offset comes back out of the log."""
    streamed = _derived(kernel_, "y", "l")
    assert "y[i] = m[i, t + 1] + log(l[i, t + 1])" in streamed.listing()
    for block in (1, 4, 16):
        _differential(
            kernel_,
            _derived(kernel_, "y", "l", block),
            _data(kernel_, np.random.default_rng(block)),
        )
    facts = streamed.example(**_data(kernel_, np.random.default_rng(10))).facts()
    assert not [fact for fact in facts if fact.status.value in ("refuted", "assumed")]
    words = [fact.statement for fact in facts if fact.kind == "derivation"][-1]
    assert words.endswith(
        "and log(l) is read as m + log(l) (rescaled_running_sum_between, exp_of_a_sum, "
        "distribute, log_of_a_product)"
    )
    decided = [fact for fact in facts if fact.kind == "derivation-decided"][-1]
    assert decided.statement.endswith(
        "reads l through log(l), so the factor exp(-m) comes out of the log as + m"
    )


@pytest.mark.parametrize(
    "kernel_, out, keep",
    [
        (softmax_mean, "o", ("O", "l")),
        (log_sum_exp, "y", "l"),
        (plain_log_sum_exp, "y", "l"),
    ],
)
def test_the_offset_keeps_large_scores_in_range_with_or_without_a_start(
    kernel_, out, keep
):
    from loopty.backends.executor import LoopyExecutor

    data = _data(kernel_, np.random.default_rng(11))
    for name in ("s", "z"):
        if name in data:
            data[name] = Arr.from_numpy(data[name].numpy() + 800.0)
    got = np.asarray(LoopyExecutor().run(_derived(kernel_, out, keep), **data)[out])
    assert np.isfinite(got).all()


# }}}


# {{{ casts on the derived walk


def test_the_derived_states_take_contract_and_the_walk_takes_casts():
    streamed = _streamed()
    two = (
        streamed.contract(streamed.m, lambda i, t: (i, t % 2))
        .contract(streamed.l, lambda i, t: (i, t % 2))
        .contract(streamed.O, lambda i, t, e: (i, t % 2, e))
    )
    data = _inputs(np.random.default_rng(4))
    _differential(weighted_mean, two, data)
    tiled = streamed.split(weighted_mean.o.i, 2).interchange(
        weighted_mean.o.j.outer, weighted_mean.o.i.inner
    )
    _differential(weighted_mean, tiled, data)


# }}}


@kernel
def filled_then_added(y: Arr[Fin[n], Real]):  # noqa: F821
    t: Arr[Fin[1], Real]
    u: Arr[Fin[n], Fin[n], Real]  # noqa: F821
    for i in Fin[n]:  # noqa: F821
        t[0] = 1.0  # noqa: F821
        for r in Fin[n]:  # noqa: F821
            u[i, r] = 2.0  # noqa: F821
        y[i] = reduce_sum(u[i, j] for j in Fin[n])  # noqa: F821


@kernel
def filled_row_then_added(y: Arr[Fin[n], Real]):  # noqa: F821
    t: Arr[Fin[n], Real]  # noqa: F821
    u: Arr[Fin[n], Fin[n], Real]  # noqa: F821
    for i in Fin[n]:  # noqa: F821
        t[i] = 1.0  # noqa: F821
        for r in Fin[n]:  # noqa: F821
            u[i, r] = 2.0  # noqa: F821
        y[i] = reduce_sum(u[i, j] for j in Fin[n])  # noqa: F821


@kernel
def overwritten_after(
    W: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(W[i, j] * x[j] for j in W.dom[i])
        x[i] = 0.5


@kernel
def read_after(
    W: Arr[Fin[n], Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
    z: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(W[i, j] for j in W.dom[i])
        z[i] = 2 * y[i]


def _running(kern):
    return Schedule(kern, target="c").running(kern.y.j, keep="R")


def _split_running(kern):
    return (
        Schedule(kern, target="c")
        .split(kern.y.j, 2)
        .running(kern.y.j.outer, keep="R")
        .split_reduce(kern.y.j.outer, parts=2)
    )


@pytest.mark.parametrize("n", [0, 1, 2, 5])
@pytest.mark.parametrize(
    "kern, step",
    [
        (filled_then_added, _running),
        (filled_row_then_added, _running),
        (filled_row_then_added, _split_running),
        (overwritten_after, _running),
        (overwritten_after, _split_running),
        (read_after, _running),
    ],
)
def test_a_running_sum_stays_between_the_statements_around_it(kern, step, n) -> None:
    """After the loop that fills what it adds, before a later overwrite (#808, #778)."""
    from loopty.ir.interpret import interpret

    plan = step(kern)

    def made():
        square = 1.0 + np.arange(n * n, dtype=float).reshape(n, n)
        every = {"W": square, "x": np.full(n, 3.0), "z": np.zeros(n), "y": np.zeros(n)}
        return {name: every[name] for name, _type in kern.term.params}

    native, interpreted, compiled = made(), made(), made()
    kern(**native)
    interpret(plan.term, interpreted)
    plan.compiled()(**compiled)
    for name, value in native.items():
        np.testing.assert_array_equal(interpreted[name], value, name)
        np.testing.assert_array_equal(compiled[name], value, name)


# }}}
