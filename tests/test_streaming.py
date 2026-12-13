"""Streaming, derived: ``split`` on an array's sums, ``running`` and ``offset``.

A kernel states the sum; the schedule derives the walk. Each step is general
(a sum over a long axis, a scan, a log-sum-exp shift) and carries its own
reason: a split regroups a sum by blocks, a running sum holds its start plus
every block, and a running sum rescaled by any factor that is never zero
keeps every ratio of the states. isl decides where each applies, and a step
that cannot show what it owes is refused with words a reader can act on.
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
from loopty.math import exp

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


def _inputs(rng, n=5, m=11, d=3):
    return {
        "s": Arr.from_numpy(rng.normal(size=(n, m))),
        "v": Arr.from_numpy(rng.normal(size=(m, d))),
        "z": Arr.from_numpy(rng.normal(size=n)),
        "o": Arr.zeros((n, d), np.float64),
    }


def _differential(kernel_, schedule, data):
    from loopty.executor import LoopyExecutor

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
    assert "(running_sum)" in running.statement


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
    for block in (1, 3, 4, 16):
        _differential(
            weighted_mean, _streamed(block), _inputs(np.random.default_rng(block))
        )


def test_offset_keeps_large_scores_in_range():
    """With scores near float64's exponent limit the plain sum overflows; the
    offset keeps every weight at most one."""
    from loopty.executor import LoopyExecutor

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
        "(rescaled_running_sum, exp_of_a_sum, distribute)"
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
    assert "reads the running states otherwise than as a ratio of them" in message
    assert message.endswith("offset a ratio, as a softmax's output is")


def test_offset_takes_the_running_max_and_says_so():
    split = (
        Schedule(weighted_mean)
        .split(weighted_mean.o.j, 4)
        .running(weighted_mean.o.j.outer, keep=("O", "l"))
    )
    with pytest.raises(IllegalStreaming, match="by=running_max"):
        split.offset(weighted_mean.s, by="max", keep="m")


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
