"""``examples/attention.py``: attention with sinks, its derived loop, its ledger.

The kernels compute in single precision and are compared with attention in
float64 (``reference``), within ``tolerance``: a first-order count of the
roundings of one output, in units of float32's unit roundoff ``u = 2**-24``.
Each output is a weighted mean of the values, ``sum_j p_j v[j]`` with the
weights ``p_j`` positive and summing to at most one (the sink takes the rest),
so its error is at most the weights' relative error times the largest value:

* a score is a sum of ``d`` products, scaled: off by ``(d + 1) u S`` to first order,
  ``S`` the largest ``scale * sum(|q| |k|)``;
* its weight ``exp(s - m)`` is off relatively by the error of ``s`` and of
  ``m`` (twice the above), the subtraction's ``u`` and the exponential's few
  ``u``; the rescale ``exp(m_old - m_new)`` of each block of the derived loop
  adds the same;
* the sums ``l`` and ``O`` over at most ``n`` keys and ``n`` blocks add
  ``2 n u``, and the division one more.

``tolerance`` is twice that count: between ten and a thousand roundoffs of
the largest value on these inputs, and the runs land within a few roundoffs
of the reference. A tolerance of float64's size would fail every run, and
one loose enough to let a missed rescale through would be of the size of the
values; ``test_the_tolerance_is_a_few_dozen_roundoffs`` checks it is neither.
"""

from __future__ import annotations

import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("loopy")

from conftest import close_lean  # noqa: E402
from loopty import Arr, Fin, Scratch, Where, kernel, reduce_sum  # noqa: E402
from loopty.math import exp  # noqa: E402

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"

#: Query heads per key and value head, as in the example.
GROUP = 2


@kernel
def causal_softmax(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    scale: np.float32,
    s: Scratch[
        Where[
            b : Fin[nb],  # noqa: F821
            h : Fin[GROUP * nkv],  # noqa: F821
            i : Fin[n],  # noqa: F821
            j : Fin[n],  # noqa: F821
            j <= i,  # noqa: F821
        ],
        np.float32,
    ],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
):
    """Causal attention with no sink: the softmax as most models have it."""
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])


@kernel
def every_fifth_key(
    x: Arr[Where[i : Fin[n], j : Fin[nk], j % 5 == 0], np.float32],  # noqa: F821
    y: Arr[Fin[n], np.float32],  # noqa: F821
):
    """Every fifth key, in blocks of four: isl states the blocks with a key with an
    existential, a key of the block that is a multiple of five."""
    for i in y.dom:
        y[i] = reduce_sum(x[i, j] for j in x.dom[i])


@pytest.fixture(scope="module")
def attention():
    from lanky.check import import_path

    return import_path(str(EXAMPLES / "attention.py"))


U = 2.0**-24


# {{{ native runs against the float64 reference


@pytest.mark.parametrize("sinks", [True, False], ids=["sinks", "no-sinks"])
@pytest.mark.parametrize("mask", ["dense", "causal", "sliding_window"])
def test_each_mask_natively_is_attention_in_single_precision(attention, mask, sinks):
    data = attention.make_inputs(mask, sinks=sinks)
    getattr(attention, mask)(**data)
    out = data["o"].numpy()
    assert out.dtype == np.float32
    worst = np.abs(out - attention.reference(data, mask)).max()
    assert worst <= attention.tolerance(data), (worst, attention.tolerance(data))


def test_the_tolerance_is_a_few_dozen_roundoffs(attention):
    data = attention.make_inputs()
    largest = np.abs(data["v"].numpy()).max()
    allowed = attention.tolerance(data) / (U * largest)
    assert 10 < allowed < 1000, allowed
    # far below a value: a step that skipped the rescale is off by O(1)
    assert attention.tolerance(data) < 1e-3 * largest


def test_the_reference_without_sinks_is_softmax(attention):
    data = attention.make_inputs("causal", sinks=False)
    q, k, v = (data[name].numpy().astype(np.float64) for name in "qkv")
    G = attention.GROUP
    h = 3
    scores = float(data["scale"]) * q[0, h] @ k[0, h // G].T
    scores[np.triu_indices_from(scores, 1)] = -np.inf
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    expected = (weights / weights.sum(axis=1, keepdims=True)) @ v[0, h // G]
    got = attention.reference(data, "causal")[0, h]
    np.testing.assert_allclose(got, expected, rtol=1e-13)


def test_a_sink_takes_weight_from_every_key(attention):
    with_sink = attention.make_inputs("causal")
    without = attention.make_inputs("causal", sinks=False)
    # the same queries, keys and values; the sink only adds to the normalizer
    for name in "qkv":
        assert np.array_equal(with_sink[name].numpy(), without[name].numpy())
    q, k, v = (with_sink[name].numpy().astype(np.float64)[0] for name in "qkv")
    sink = with_sink["sink"].numpy().astype(np.float64)
    heads = np.arange(q.shape[0])
    kv = heads // attention.GROUP
    # row 0 sees key 0 alone: its output is v[0] times exp(s) / (exp(sink) + exp(s))
    s = float(with_sink["scale"]) * np.einsum("he,he->h", q[:, 0], k[kv, 0])
    expected = v[kv, 0] * (np.exp(s) / (np.exp(sink) + np.exp(s)))[:, None]
    np.testing.assert_allclose(
        attention.reference(with_sink, "causal")[0, :, 0], expected, rtol=1e-12
    )
    # without the sink, row 0 is v[0] exactly
    np.testing.assert_allclose(
        attention.reference(without, "causal")[0, :, 0], v[kv, 0], rtol=1e-15
    )


# }}}


# {{{ compiled runs: C and OpenCL, single precision


def _compiled(schedule, data):
    from loopty.executor import LoopyExecutor

    return np.asarray(LoopyExecutor().run(schedule, **data)["o"])


@pytest.mark.parametrize("name", ["streamed", "two_slots", "cpu"])
def test_each_schedule_on_c_is_attention_within_single_precision(attention, name):
    data = attention.make_inputs(n=17, seed=5)
    out = _compiled(getattr(attention, name), data)
    assert out.dtype == np.float32
    worst = np.abs(out - attention.reference(data, "sliding_window")).max()
    assert worst <= attention.tolerance(data), (name, worst)


@pytest.mark.parametrize("mask", ["dense", "causal", "sliding_window"])
def test_every_mask_derives_its_streaming_loop_by_the_same_three_steps(attention, mask):
    schedule = attention.streaming(getattr(attention, mask))
    assert [step.split("(")[0] for step in schedule.history] == [
        "split",
        "running",
        "offset",
    ]
    data = attention.make_inputs(mask, n=13, seed=11)
    out = _compiled(schedule, data)
    worst = np.abs(out - attention.reference(data, mask)).max()
    assert worst <= attention.tolerance(data), (mask, worst)
    for sinks in (True, False):
        data = attention.make_inputs(mask, n=9, seed=12, sinks=sinks)
        out = _compiled(schedule, data)
        worst = np.abs(out - attention.reference(data, mask)).max()
        assert worst <= attention.tolerance(data), (mask, sinks, worst)


def test_attention_without_a_sink_derives_by_the_same_three_steps(attention):
    """A kernel with no sink states no start for the running maximum, and its math
    is not changed to give it one: the maximum starts at the row's first block."""
    assert attention.GROUP == GROUP
    schedule = attention.streaming(causal_softmax)
    listing = schedule.listing()
    assert "m[b, h, i, t] = reduce_max(s[b, h, i, j] for j if" in listing
    assert "l[b, h, i, t] = 0.0" in listing
    for n, seed in ((9, 12), (13, 11)):
        data = attention.make_inputs("causal", n=n, seed=seed, sinks=False)
        expected = attention.reference(data, "causal")
        del data["sink"]
        out = _compiled(schedule, data)
        worst = np.abs(out - expected).max()
        assert worst <= attention.tolerance(data), (n, worst)


def test_the_cpu_schedule_is_threads_and_the_host_isa(attention):
    """The heads on threads, built for the host; the score loop takes no lanes, since
    loopy will not privatize the row of scores the walk reads after it."""
    from loopty.executor import emit_code

    code = emit_code(attention.cpu)
    # the heads on threads: each row's scores and its walk are one loop nest,
    # the scores kept one row per head
    assert code.count("#pragma omp parallel for") == 1
    assert "#pragma omp simd" not in code
    flags = attention.cpu.kernel.default_entrypoint.options.build_options
    assert "-march=native" in flags and "-fopenmp" in flags
    # single precision throughout: the exponential and the maximum are float's
    assert "expf(" in code and "fmaxf(" in code
    assert "double" not in code.split("{", 1)[1]


def _opencl() -> None:
    cl = pytest.importorskip("pyopencl")
    try:
        if not any(platform.get_devices() for platform in cl.get_platforms()):
            pytest.skip("no OpenCL device")
    except cl.LogicError:
        pytest.skip("no OpenCL device")


@pytest.mark.parametrize("name", ["streamed", "two_slots"])
def test_each_schedule_on_opencl_is_attention_within_single_precision(attention, name):
    _opencl()
    data = attention.make_inputs(n=17, seed=7)
    out = _compiled(getattr(attention, name).retarget("opencl"), data)
    assert out.dtype == np.float32
    worst = np.abs(out - attention.reference(data, "sliding_window")).max()
    assert worst <= attention.tolerance(data), (name, worst)


# {{{ online softmax's hard cases, against the dense float64 reference (#512)


def _on(target: str, schedule):
    if target == "opencl":
        _opencl()
        return schedule.retarget("opencl")
    return schedule


def _scored(attention, mask, *, n, rising, sinks=True, seed=3):
    """Inputs whose scores ``scale * q . k`` are ``rising * j / n`` for key ``j``: all
    queries are ones, and key ``j`` is ``rising * j / (n * scale * d)`` throughout."""
    data = attention.make_inputs(mask, n=n, seed=seed, sinks=sinks)
    q, k = data["q"].numpy(), data["k"].numpy()
    d = q.shape[-1]
    scale = float(data["scale"])
    q[...] = 1
    keys = np.arange(n, dtype=np.float64)
    k[...] = (rising(keys) / (scale * d))[None, None, :, None].astype(k.dtype)
    data["q"], data["k"] = Arr.from_numpy(q), Arr.from_numpy(k)
    return data


@pytest.mark.parametrize("target", ["c", "opencl"])
@pytest.mark.parametrize("mask", ["dense", "causal", "sliding_window"])
def test_a_late_maximum_rescales_every_block_before_it(attention, mask, target):
    """Scores rising along the keys put each row's largest in its last block, so
    every block before it is rescaled once more by exp(m_old - m_new)."""
    n = 13
    data = _scored(attention, mask, n=n, rising=lambda j: 40.0 * j / n)
    expected = attention.reference(data, mask)
    out = _compiled(_on(target, attention.streaming(getattr(attention, mask))), data)
    worst = np.abs(out - expected).max()
    assert worst <= attention.tolerance(data), (mask, worst)
    # the row's largest score is its last key's, far above the first block's
    scores = 40.0 * np.arange(n) / n
    assert scores[-1] - scores[3] > 20


@pytest.mark.parametrize("target", ["c", "opencl"])
@pytest.mark.parametrize("mask", ["dense", "causal", "sliding_window"])
def test_valid_scores_all_negative_start_the_maximum_at_the_first_block_not_at_zero(
    attention, mask, target
):
    """Every score of every row is below -200, where exp underflows to 0 in single
    precision: a maximum started at 0 would leave l at 0 and o at nan."""
    n = 13
    data = _scored(
        attention, mask, n=n, rising=lambda j: -300.0 + 100.0 * j / n, sinks=False
    )
    assert np.exp(np.float32(-200.0)) == 0
    expected = attention.reference(data, mask)
    out = _compiled(_on(target, attention.streaming(getattr(attention, mask))), data)
    assert np.isfinite(out).all()
    worst = np.abs(out - expected).max()
    assert worst <= attention.tolerance(data), (mask, worst)
    if mask == "causal":
        # and with no sink term at all, the maximum starts at the first block's largest
        del data["sink"]
        out = _compiled(_on(target, attention.streaming(causal_softmax)), data)
        worst = np.abs(out - expected).max()
        assert worst <= attention.tolerance(data), worst


@pytest.mark.parametrize("target", ["c", "opencl"])
@pytest.mark.parametrize("name", ["streamed", "two_slots"])
def test_partial_first_and_last_blocks_match_the_dense_reference(
    attention, name, target
):
    """n = 13 keys in blocks of 4 and a window of 6: a window row starts and ends
    inside a block, and the last block of the keys has one key."""
    assert (attention.BLOCK, attention.WINDOW) == (4, 6)
    data = attention.make_inputs(n=13, seed=17)
    out = _compiled(_on(target, getattr(attention, name)), data)
    worst = np.abs(out - attention.reference(data, "sliding_window")).max()
    assert worst <= attention.tolerance(data), (name, worst)


@pytest.mark.parametrize("target", ["c", "opencl"])
def test_a_kernel_with_no_sink_starts_from_its_first_block(attention, target):
    """With no sink term the running maximum starts at the largest score of the
    row's first block, and the start is not computed again by the block's step."""
    schedule = attention.streaming(causal_softmax)
    assert "m[b, h, i, t] = reduce_max(s[b, h, i, j] for j if" in schedule.listing()
    for n, seed in ((9, 12), (13, 11)):
        data = attention.make_inputs("causal", n=n, seed=seed, sinks=False)
        expected = attention.reference(data, "causal")
        del data["sink"]
        out = _compiled(_on(target, schedule), data)
        worst = np.abs(out - expected).max()
        assert worst <= attention.tolerance(data), (n, worst)


# }}}


# {{{ decode: one query row per head, its keys in blocks of 64, walked in order


@kernel
def decode(
    q: Arr[Fin[GROUP * nkv], Fin[d], np.float32],  # noqa: F821
    k: Arr[Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    v: Arr[Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    sink: Arr[Fin[GROUP * nkv], np.float32],  # noqa: F821
    scale: np.float32,
    s: Scratch[Fin[GROUP * nkv], Fin[n], np.float32],  # noqa: F821
    o: Arr[Fin[GROUP * nkv], Fin[d], np.float32],  # noqa: F821
):
    """One new query row per head against every cached key: a decode step."""
    for h, j in s.dom:
        s[h, j] = scale * reduce_sum(q[h, e] * k[h // GROUP, j, e] for e in q.dom[h])
    for h, e in o.dom:
        o[h, e] = reduce_sum(exp(s[h, j]) * v[h // GROUP, j, e] for j in s.dom[h]) / (
            exp(sink[h]) + reduce_sum(exp(s[h, j]) for j in s.dom[h])
        )


#: Keys per block of the decode walk.
BLOCK = 64


def _decode_in_blocks():
    from loopty import Schedule, running_max

    return (
        Schedule(decode, target="c")
        .split(decode.o.j, BLOCK)
        .running(decode.o.j.outer, keep=("O", "l"))
        .offset(decode.s, by=running_max, keep="m")
    )


def _decode_inputs(n=1000, nkv=1, d=8, seed=0, sinks=True, scores=None):
    """A query row per head, n cached keys and values; ``scores(j)`` sets every
    head's score of key j (queries of ones), or the keys are drawn."""
    rng = np.random.default_rng(seed)
    nh = GROUP * nkv
    q = rng.normal(size=(nh, d))
    k = rng.normal(size=(nkv, n, d))
    scale = 1 / np.sqrt(d)
    if scores is not None:
        q[...] = 1
        k[...] = (scores(np.arange(n, dtype=np.float64)) / (scale * d))[None, :, None]
    sink = rng.normal(size=nh) if sinks else np.full(nh, -np.inf)
    return {
        "q": Arr.from_numpy(q.astype(np.float32)),
        "k": Arr.from_numpy(k.astype(np.float32)),
        "v": Arr.from_numpy(rng.normal(size=(nkv, n, d)).astype(np.float32)),
        "sink": Arr.from_numpy(sink.astype(np.float32)),
        "scale": np.float32(scale),
        "o": Arr.zeros((nh, d), np.float32),
    }


def _decode_reference(data) -> np.ndarray:
    q, k, v = (np.asarray(data[name].numpy(), dtype=np.float64) for name in "qkv")
    sink = np.asarray(data["sink"].numpy(), dtype=np.float64)
    k, v = np.repeat(k, GROUP, axis=0), np.repeat(v, GROUP, axis=0)
    scores = float(data["scale"]) * np.einsum("he,hje->hj", q, k)
    top = np.maximum(scores.max(axis=-1), sink)
    weights = np.exp(scores - top[:, None])
    total = np.exp(sink - top) + weights.sum(axis=-1)
    return np.einsum("hj,hje->he", weights, v) / total[:, None]


def _decode_tolerance(data) -> float:
    q, k, v = (np.asarray(data[name].numpy(), dtype=np.float64) for name in "qkv")
    n, d = k.shape[1], q.shape[1]
    largest = (
        float(data["scale"])
        * np.einsum("he,hje->hj", np.abs(q), np.repeat(np.abs(k), GROUP, axis=0)).max()
    )
    return 2 * (2 * (d + 1) * largest + 2 * n + 8) * U * np.abs(v).max()


@pytest.mark.parametrize("target", ["c", "opencl"])
@pytest.mark.parametrize("sinks", [True, False], ids=["sinks", "no-sinks"])
def test_decode_in_blocks_of_64_matches_the_dense_reference(target, sinks):
    """A thousand keys in blocks of 64, the last block 40, walked in order by one
    running state kept at the running maximum. Partial states kept apart and
    merged by a tree (split-K proper) are not derived here: that step is not
    written yet."""
    schedule = _decode_in_blocks()
    assert [step.split("(")[0] for step in schedule.history] == [
        "split",
        "running",
        "offset",
    ]
    data = _decode_inputs(sinks=sinks)
    out = _compiled(_on(target, schedule), data)
    worst = np.abs(out - _decode_reference(data)).max()
    assert worst <= _decode_tolerance(data), worst


@pytest.mark.parametrize("target", ["c", "opencl"])
def test_decode_with_a_late_maximum_in_the_last_block_matches_the_dense_reference(
    target,
):
    n = 1000
    data = _decode_inputs(n=n, scores=lambda j: 40.0 * j / n)
    out = _compiled(_on(target, _decode_in_blocks()), data)
    worst = np.abs(out - _decode_reference(data)).max()
    assert worst <= _decode_tolerance(data), worst


@pytest.mark.parametrize("target", ["c", "opencl"])
def test_decode_with_every_score_negative_and_no_sink_matches_the_dense_reference(
    target,
):
    """Every score below -200 and no sink: a maximum started at 0 would leave l
    at 0."""
    n = 1000
    data = _decode_inputs(n=n, sinks=False, scores=lambda j: -300.0 + 50.0 * j / n)
    out = _compiled(_on(target, _decode_in_blocks()), data)
    assert np.isfinite(out).all()
    worst = np.abs(out - _decode_reference(data)).max()
    assert worst <= _decode_tolerance(data), worst


def test_the_merge_of_two_partial_states_is_a_library_fact():
    """The merge of two partial states, with its laws, as loopty states it: usable
    on its own, with no search provider. No step of loopty cites it yet; the
    decode tests above walk one running state in order."""
    try:
        import loopty.stdlib.attention as attention_stdlib
    except ImportError:
        pytest.skip("this lanky lacks one_more_block needed by loopty.stdlib.attention")
    for name in (
        "merged_state",
        "merge_is_associative",
        "merge_is_commutative",
        "merge_with_nothing",
        "merged_parts",
        "sink_merge",
    ):
        fact = getattr(attention_stdlib, name)
        assert fact.fact_id.startswith(f"claim:loopty.stdlib.attention.{name}@")
        assert fact.report(n=40, seed=2).ok, name


# }}}


# {{{ the derivation's rows, stated for Lean


def _lanky_takes_scripts() -> bool:
    from lanky.obligations import Hints

    return "script" in getattr(Hints, "__dataclass_fields__", {})


def _derivation_rows(schedule):
    return [fact for fact in schedule.facts() if fact.kind == "derivation"]


def test_each_derivation_row_is_stated_for_lean(attention):
    """Each step's row is a claim Lean is asked: its parts apply one library fact
    with the program's own store equations as premises, by a script the step wrote."""
    rows = _derivation_rows(attention.streamed)
    assert [row.id.rsplit(":", 1)[1] for row in rows] == ["split", "running", "offset"]
    if not _lanky_takes_scripts():
        for row in rows:
            assert row.term.lean_obligation().declined == (
                "this lanky takes no script on a part; a newer lanky does"
            )
        return
    import lanky.known

    for row in rows:
        obligation = row.term.lean_obligation()
        assert not obligation.declined, obligation.declined
        assert obligation.parts, row.id
        assert all(part.mathlib and part.hints.script for part in obligation.parts)
        assert "lean" not in row.provenance, row.provenance
    assert rows[0].rests_on == ()
    assert rows[1].rests_on[0] == lanky.known.running_sum_between.fact_id
    assert rows[2].rests_on[0] == lanky.known.rescaled_running_sum_between.fact_id
    # nothing unfolds a recurrence: the fact is applied once per state
    (running,) = rows[1].term.lean_obligation().parts
    assert running.hints.script.count("have k") == 2
    assert "induction" not in running.hints.script


def test_a_row_whose_blocks_isl_bounds_in_pieces_stays_tested_saying_why():
    """Every fifth key in blocks of four: the last block with a key is one of two
    numbers, by the remainder of nk, so isl gives the blocks no one bound and the
    sum over them no range: the row stays tested, and says which sum."""
    from loopty import Schedule

    schedule = Schedule(every_fifth_key).split(every_fifth_key.y.j, 4)
    (row,) = _derivation_rows(schedule)
    assert row.status.value == "tested"
    if not _lanky_takes_scripts():
        pytest.skip("this lanky takes no script on a part; a newer lanky does")
    declined = row.term.lean_obligation().declined
    assert (
        declined == "the sum over t is not over 0 <= t < n as loopty wrote its domain"
    )


def _misread_ties(read):
    """A reader of isl's text that drops each constraint naming two dimensions."""
    import re

    def misread(basic):
        import islpy as isl

        dims = set(basic.get_var_names(isl.dim_type.set))
        return [
            text
            for text in read(basic)
            if len(dims & set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text))) < 2
        ]

    return misread


def test_a_set_isl_built_is_stated_only_as_loopty_reads_it_back(monkeypatch):
    """loopty states a set isl built from isl's own text, and checks its reading: the
    text it read, given back to isl, is the same set, or the set is not stated, and
    the reason names the set."""
    import islpy as isl

    import loopty.description as description

    triangle = isl.Set("[n] -> { [i, j] : 0 <= i < n and 0 <= j <= i }")
    assert description.described_by_isl(triangle).dims == ("i", "j")
    monkeypatch.setattr(
        description, "_isl_constraints", _misread_ties(description._isl_constraints)
    )
    with pytest.raises(description.Unstatable) as caught:
        description.described_by_isl(triangle)
    message = str(caught.value)
    assert message.startswith("loopty reads isl's text of [n] -> { [i, j] : ")
    assert " as a set isl does not find equal to it: " in message


def test_a_row_over_a_set_loopty_misreads_stays_tested_saying_which_set(monkeypatch):
    """With a misreading of isl's text, the split row is not stated for Lean: it
    stays tested, and says which set it could not state."""
    import loopty.description as description
    from loopty import Schedule

    if not _lanky_takes_scripts():
        pytest.skip("this lanky takes no script on a part; a newer lanky does")
    monkeypatch.setattr(
        description, "_isl_constraints", _misread_ties(description._isl_constraints)
    )
    schedule = Schedule(causal_softmax).split(causal_softmax.o.j, 4)
    (row,) = _derivation_rows(schedule)
    assert row.status.value == "tested"
    declined = row.term.lean_obligation().declined
    assert "loopty reads isl's text of " in declined, declined
    assert " as a set isl does not find equal to it" in declined


def test_each_instance_has_one_cell_before_its_rows_first_block(attention):
    """The running and offset rows name, for each instance of o, the cell before its
    row's first block: isl decides there is exactly one, in a row of its own, and the
    rows stated for Lean rest on it."""
    facts = {fact.id: fact for fact in attention.streamed.facts()}
    rows = [fact for fact in facts.values() if fact.kind == "derivation"]
    words = (
        "every instance of sliding_window.o's statement has exactly one cell before "
        "its row's first block"
    )
    for row in rows[1:]:
        (needed,) = [
            facts[i]
            for i in row.rests_on
            if i in facts and facts[i].kind == "derivation-decided"
        ]
        assert needed.statement.endswith(words), needed.statement
        assert needed.status.value == "decided"
        assert needed.decided_by == "isl"
        assert row.provenance["needs"] == needed.statement


def test_a_row_with_two_first_blocks_or_none_is_found_by_isl():
    """The check behind that row: an instance whose row has two first blocks, or
    none, is a point of the set it returns."""
    import islpy as isl

    from loopty.streaming import first_cells_refuting

    instances = isl.Set("[n] -> { [i] : 0 <= i < n }")
    one = isl.Set("[n] -> { [i, t] : 0 <= i < n and t = 0 }")
    assert first_cells_refuting(one, instances, "t").is_empty()
    gap = isl.Set("[n] -> { [i, t] : 0 <= i < n and (t = 0 or t = 2) }")
    assert not first_cells_refuting(gap, instances, "t").is_empty()
    short = isl.Set("[n] -> { [i, t] : 0 <= i < n - 1 and t = 0 }")
    missing = first_cells_refuting(short, instances, "t")
    assert missing.is_equal(
        isl.Set("[n] -> { [i] : i = n - 1 and n >= 1 }").align_params(
            missing.get_space()
        )
    )


def _without_lean(reason: str) -> None:
    if os.environ.get("LANKY_LEAN_TEST_REQUIRED"):
        pytest.fail(f"LANKY_LEAN_TEST_REQUIRED is set, but {reason}", pytrace=False)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def lean(tmp_path_factory: pytest.TempPathFactory):
    """A Lean oracle with an open session and a proof cache of its own."""
    from lanky.oracles.lean import LeanOracle, ProofCache

    if os.environ.get("LANKY_LEAN_DISABLE"):
        _without_lean("the Lean oracle is disabled by LANKY_LEAN_DISABLE")
    oracle = LeanOracle(timeout=float(os.environ.get("LANKY_LEAN_TEST_TIMEOUT", "300")))
    available, reason = oracle.availability()
    if not available:
        _without_lean(f"no Lean oracle here: {reason}")
    if not oracle.session.start():
        _without_lean(f"the Lean REPL could not be built: {oracle.session.error}")
    oracle.proofs = ProofCache(str(tmp_path_factory.mktemp("proofs")))
    yield oracle
    close_lean(oracle)


@pytest.mark.lean
def test_the_derivation_rows_are_proved_with_mathlib(attention, lean):
    from lanky.ledger import Status

    if not lean._mathlib():
        _without_lean("Mathlib is not imported here (LANKY_LEAN_MATHLIB)")
    if not _lanky_takes_scripts():
        pytest.skip("this lanky takes no script on a part; a newer lanky does")
    for row in _derivation_rows(attention.streamed):
        proved = lean.establish(row)
        assert proved.status is Status.PROVED, (
            row.id,
            proved.provenance.get("lean_reason"),
        )
        assert proved.decided_by == "lean"


# }}}


# {{{ FlashAttention's memory: the scores the kernel's own, one row at a time


@kernel
def stale(
    x: Arr[Fin[n], np.float32],  # noqa: F821
    t: Scratch[Fin[n], np.float32],  # noqa: F821
    y: Arr[Fin[n], np.float32],  # noqa: F821
):
    """t read before it is written: a scratch holds nothing when the kernel starts."""
    for i in y.dom:
        y[i] = t[i] + x[i]
    for i in t.dom:
        t[i] = x[i]


def test_a_kernels_scratch_is_no_argument(attention):
    """The scores are the kernel's own: no caller passes them, the term keeps them
    with the arrays the kernel makes, and the run compares the output alone."""
    term = attention.sliding_window.term
    assert "s" not in dict(term.params) and "s" in dict(term.temporaries)
    assert term.scratch == ("s",)
    data = attention.make_inputs(n=13, seed=3)
    assert "s" not in data
    attention.sliding_window(**data)
    worst = np.abs(
        data["o"].numpy() - attention.reference(data, "sliding_window")
    ).max()
    assert worst <= attention.tolerance(data)
    from loopty.executor import LoopyExecutor, differences

    fact = LoopyExecutor().differential(
        attention.sliding_window,
        attention.streamed,
        attention.make_inputs(n=13, seed=3),
    )
    assert [line.split(":")[0] for line in differences(fact)] == ["o"]


def test_a_scratch_read_before_it_is_written_is_refuted_naming_the_read():
    from loopty.oracle import IslOracle

    (fact,) = [fact for fact in stale.facts() if fact.kind == "definedness"]
    assert "every cell of t that y[i] = t[i] + x[i]" in " ".join(fact.statement.split())
    settled = IslOracle().establish(fact)
    assert settled.status.value == "refuted", settled.provenance
    assert re.fullmatch(
        r"t\[0\] is read by y\[i\] = t\[i\] \+ x\[i\] \(test_attention\.py:\d+\) "
        r"at i=0 before any statement writes it \(at n=1\)",
        settled.provenance["reason"],
    ), settled.provenance["reason"]


def test_the_scores_are_kept_one_row_per_head(attention):
    """FlashAttention never holds the score matrix: each row's scores are computed
    beside its walk and kept in WINDOW cells per head, not nb * nh * n * n."""
    from loopty.executor import emit_code

    code = emit_code(attention.two_slots)
    assert f"float s_window[2 * nkv * {attention.WINDOW}];" in code
    assert "s[" not in code.replace("s_window[", "")
    data = attention.make_inputs(n=17, seed=5)
    out = _compiled(attention.two_slots, data)
    worst = np.abs(out - attention.reference(data, "sliding_window")).max()
    assert worst <= attention.tolerance(data)


def test_the_first_block_names_the_maximum_by_the_name_offset_keeps(attention):
    """offset(..., keep="peak") keeps the running maximum as peak: the listing says
    the first block's largest is peak's start, and names no m."""
    from loopty import Schedule, running_max

    schedule = (
        Schedule(causal_softmax, target="c")
        .split(causal_softmax.o.j, 4)
        .running(causal_softmax.o.j.outer, keep=("O", "l"))
        .offset(causal_softmax.s, by=running_max, keep="peak")
    )
    listing = schedule.listing()
    assert "    peak[b, h, i, t + 1] = peak[b, h, i, t]\n" in listing
    assert "the row's first block, whose largest is peak's start; offset" in listing
    assert "m's start" not in listing


def test_the_first_blocks_maximum_is_computed_once(attention):
    """With no sink term m starts at the largest score of the row's first block, and
    that block's step copies it rather than taking the maximum again."""
    listing = attention.streaming(causal_softmax).listing()
    assert "    m[b, h, i, t + 1] = m[b, h, i, t]\n" in listing
    assert "the row's first block, whose largest is m's start; offset" in listing
    assert listing.count("reduce_max(") == 2
    assert (
        "# if e = 0 and t > 0: each block of the row, after the one before" in listing
    )


# }}}


# {{{ the derived loop, printed


def test_the_derived_loop_is_flashattentions(attention):
    listing = attention.streamed.listing()
    # nothing in the file writes these lines: the three steps derived them
    for line in (
        "m[b, h, i, t] = sink[h]",
        "O[b, h, i, t, e] = 0.0",
        "l[b, h, i, t] = 1.0",
        "m[b, h, i, t + 1] = fmax(m[b, h, i, t], reduce_max(s[b, h, i, j] for j if ",
        "O[b, h, i, t + 1, e] = exp(m[b, h, i, t] - m[b, h, i, t + 1])*O[b, h, i, t, e]"
        " + reduce_sum(exp(s[b, h, i, j] - m[b, h, i, t + 1])*v[b, h // 2, j, e] for j",
        "l[b, h, i, t + 1] = exp(m[b, h, i, t] - m[b, h, i, t + 1])*l[b, h, i, t]"
        " + reduce_sum(exp(s[b, h, i, j] - m[b, h, i, t + 1]) for j",
        "o[b, h, i, e] = O[b, h, i, t + 1, e] / l[b, h, i, t + 1]",
        # m and l do not vary along the output column e: stored at e = 0, and the
        # row's first block of the window is t = 0 or the one 4t <= i - 5 starts
        "# if (e = 0 and t > 0 and 4t <= -5 + i) or (t = 0 and e = 0): the cell "
        "before the row's first block; offset",
        "# if (t > 0 and 4t <= -5 + i) or (t = 0): the cell before the row's first "
        "block; running, offset",
        "# if e = 0: each block of the row, after the one before; running, offset",
        "# if 4t >= -3 + i: after the row's last block; split, running",
    ):
        assert line in listing, line
    # the blocks of a row of the window: from max(0, (i - 5) // 4) to i // 4
    assert "-8 + i <= 4t <= i" in listing
    assert listing.count("4t <= j <= 3 + 4t") == 3


def test_the_example_writes_no_streaming_kernel():
    source = (EXAMPLES / "attention.py").read_text()
    assert source.count("@kernel") == 3
    assert "@program" not in source
    for name in ("fmax", "reduce_max", "window_stream", "window_blocks"):
        assert name not in source, name


# }}}


# {{{ the state in two slots, and one refused


def test_one_slot_is_refused_with_the_read_that_sees_it_overwritten(attention):
    from loopty import IllegalCast

    with pytest.raises(IllegalCast) as caught:
        attention.one_slot()
    message = str(caught.value)
    refused = "contract(streamed.m, lambda b, h, i, t: h) illegal: "
    assert message.startswith(refused)
    # the witness: the rescale of block t reads the offset before block t,
    # which the offset after block t has already overwritten in the one slot
    assert (
        "O[b, h, i, t + 1, e] = exp(...) * O[b, h, i, t, e] + reduce_sum(...) "
        "(attention.py:"
    ) in message
    stored = "m[b, h, i, t + 1] = fmax(m[b, h, i, t], reduce_max(...)) (attention.py:"
    assert stored in message
    assert "isl's choice" in message
    assert message.splitlines()[0].endswith("lambda b, h, i, t: t % 2")


def test_two_slots_keep_every_read(attention):
    facts = [fact for fact in attention.two_slots.facts() if fact.kind == "no-clobber"]
    assert [fact.status.value for fact in facts] == ["decided"] * 4
    assert {fact.statement.split(" sees")[0] for fact in facts} == {
        "no read of sliding_window.s",
        "no read of streamed.m",
        "no read of streamed.l",
        "no read of streamed.O",
    }


def test_the_one_slot_refusal_names_no_internal_statement(attention):
    """The start of m is two statements a step made on one line: the refusal names
    it by where it runs, not by an id no line of the file has."""
    from loopty import IllegalCast

    with pytest.raises(IllegalCast) as caught:
        attention.one_slot()
    message = str(caught.value)
    assert "_start" not in message and "sliding_window.m" not in message
    assert ("m[b, h, i, t] = sink[h] (attention.py:") in message
    assert ", the cell before the row's first block) at b=" in message


def test_an_array_a_step_made_prints_as_the_file_names_its_schedule(attention):
    """streamed.m is the array the file writes: not sliding_window.m, an array the
    kernel does not have."""
    assert repr(attention.streamed.m) == "streamed.m"
    rows = [fact.statement for fact in attention.two_slots.facts()]
    assert any(
        "contract(streamed.m, lambda b, h, i, t: (h, t % 2))" in row for row in rows
    )
    assert not any(
        "sliding_window.m" in row or "sliding_window.O" in row for row in rows
    )


# }}}


# {{{ what loopty knows


def test_identities_import_where_lanky_has_no_one_more_block(monkeypatch):
    """``exp_as_exp2`` is there with the lanky release that lacks the library fact the
    online softmax rests on, and the online softmax says what it needs."""
    import lanky.known

    import loopty.stdlib

    monkeypatch.delattr(lanky.known, "one_more_block", raising=False)
    monkeypatch.delitem(sys.modules, "loopty.stdlib.attention", raising=False)
    monkeypatch.delattr(loopty.stdlib, "attention", raising=False)
    from loopty.stdlib import identities

    assert identities.exp_as_exp2.__name__ == "exp_as_exp2"
    with pytest.raises(ImportError, match="one_more_block"):
        import loopty.stdlib.attention  # noqa: F401
    assert not hasattr(identities, "online_softmax")


# }}}


# {{{ the ledger, pinned


def _check() -> tuple[list[dict], str]:
    """The ledger of ``lanky check examples/attention.py`` without Lean, and what
    it printed."""
    with tempfile.TemporaryDirectory() as directory:
        ledger = Path(directory) / "ledger.json"
        env = {**os.environ, "LANKY_LEAN_DISABLE": "1"}
        command = [sys.executable, "-m", "lanky.cli", "check"]
        command += [str(EXAMPLES / "attention.py"), "--json", str(ledger)]
        result = subprocess.run(
            command, capture_output=True, text=True, timeout=600, env=env
        )
        assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
        return json.loads(ledger.read_text()), result.stdout


#: The rows that tell the story, as ``lanky check examples/attention.py``
#: prints them without Lean: status, decider, where and statement.
STORY = [
    (
        "tested",
        "interpreter",
        "attention.py",
        "split(sliding_window.o.j, 4): over the reals, each of sliding_window.o's "
        "sums over j is the sum over its blocks t of the sum over the j of block t, "
        "j // 4 == t; each j is in one block (fiber_exchange)",
    ),
    (
        "decided",
        "isl",
        "attention.py",
        "split(sliding_window.o.j, 4): every block t of sliding_window.o's sums over "
        "j has a key, j // 4 == t",
    ),
    (
        "tested",
        "interpreter",
        "attention.py",
        "running(sliding_window.o.j.outer, keep=('O', 'l')): over the reals, after a "
        "row's last block each state holds its start and the sum over the row's "
        "blocks, O from 0, l from exp(sink[h]), as sliding_window.o's statement adds "
        "them (running_sum_between)",
    ),
    (
        "decided",
        "isl",
        "attention.py",
        "running(sliding_window.o.j.outer, keep=('O', 'l')): the blocks of each row "
        "(b, h, i) are one after another, so every cell but the first is stored by "
        "the block before it",
    ),
    (
        "decided",
        "isl",
        "attention.py",
        "running(sliding_window.o.j.outer, keep=('O', 'l')): every instance of "
        "sliding_window.o's statement has exactly one cell before its row's first "
        "block",
    ),
    (
        "tested",
        "interpreter",
        "attention.py",
        "offset(sliding_window.s, by=running_max, keep='m'): over the reals, "
        "sliding_window.o after the last block is unchanged when O and l are kept "
        "scaled by exp(-m[t]), whatever m holds (rescaled_running_sum_between, "
        "exp_of_a_sum, "
        "distribute)",
    ),
    (
        "decided",
        "structure",
        "attention.py",
        "offset(sliding_window.s, by=running_max, keep='m'): sliding_window.o reads O "
        "and l as a ratio, so the factor exp(-m) cancels",
    ),
    (
        "decided",
        "isl",
        "attention.py",
        "no read of streamed.m sees its slot overwritten after "
        "contract(streamed.m, lambda b, h, i, t: (h, t % 2)): "
        "streamed.m kept in 2*nkv*2 cells, m[b, h, i, t] in slot (h, t % 2)",
    ),
    (
        "decided",
        "isl",
        "attention.py",
        "the order after parallel(sliding_window.o.h) runs every dependence of "
        "sliding_window forward",
    ),
]

#: How many rows the ledger has of each status, without Lean: every row
#: decided or tested, none assumed, nothing cited beside a program.
COUNTS = {"decided": 90, "tested": 13}


def test_the_ledger_tells_the_story_and_nothing_is_refuted(attention):
    facts, printed = _check()
    rows = {
        (
            fact["status"],
            fact["decided_by"],
            fact["where"].split(":")[0],
            " ".join(fact["statement"].split()),
        )
        for fact in facts
    }
    for row in STORY:
        assert row in rows, row
    statuses = Counter(fact["status"] for fact in facts)
    import lanky.known

    if hasattr(lanky.known, "running_sum_between"):
        assert statuses == COUNTS, statuses
        assert "103 facts: 90 decided, 13 tested" in printed
    else:
        # a lanky without the facts the rows apply (0.6.0): no row cites them
        assert statuses == {"decided": 90, "tested": 9}, statuses
        assert "99 facts: 90 decided, 9 tested" in printed
    # nothing rests on a fact of another file that this ledger does not hold
    assert "UNRESOLVED" not in printed
    assert "online_softmax" not in printed and "window_stream" not in printed


# }}}


# {{{ the search over query tiles


def _search(attention):
    pytest.importorskip("mpmath")
    from benchmarks.experiments.platform import synthetic

    ticks = itertools.count(0, 1000)
    return attention.search_tiles(
        platform=synthetic(),
        within=1e-5,
        timing={"warmup": 1, "rounds": 1, "repeat": 2},
        clock=ticks.__next__,
    )


def _without_the_machine(frontier) -> dict:
    data = frontier.to_json()
    data.pop("state", None)
    for point in data["points"]:
        point.pop("first_call_s", None)
    return data


def test_the_search_frontier_is_reproducible(attention):
    first, second = _search(attention), _search(attention)
    assert _without_the_machine(first) == _without_the_machine(second)
    recipes = [point.recipe for point in first.points]
    assert len(recipes) == 1 + len(attention.TILES) + 1, (recipes, first.dropped)


def test_every_candidate_of_the_search_keeps_its_facts(attention):
    frontier = _search(attention)
    # the gate drops a candidate with a refuted fact, a rewrite resting on less
    # than a tested claim, or an assumption the kernel as written does not make
    assert list(frontier.dropped) == []
    for point in frontier.points:
        # the weakest of its own rows: each derivation step, tested on drawn inputs
        assert point.weakest == "tested", (point.recipe, point.weakest)
        assert point.artifact == "decided", (point.recipe, point.artifact)
        assert point.error["max"] <= 1e-5, point.error


# }}}


def test_lanes_over_the_output_columns_are_refused_or_keep_the_state_right(attention):
    from loopty import IllegalCast

    k = attention.sliding_window
    heads = attention.two_slots.parallel(k.o.h)
    with pytest.raises(IllegalCast, match="writes .*read by") as error:
        heads.simd(k.o.e)
    assert error.value.fact.kind == "host-independence"
    assert len(error.value.instances) == 2
