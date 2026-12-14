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
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("loopy")

from loopty import Arr, Fin, Where, kernel, reduce_sum  # noqa: E402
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
    s: Arr[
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


def test_the_cpu_schedule_is_threads_lanes_and_the_host_isa(attention):
    from loopty.executor import emit_code

    code = emit_code(attention.cpu)
    assert code.count("#pragma omp parallel for") == 2
    assert "#pragma omp simd" in code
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
    refused = "contract(sliding_window.m, lambda b, h, i, t: h) illegal: "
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
    assert message.endswith("lambda b, h, i, t: t % 2")


def test_two_slots_keep_every_read(attention):
    facts = [fact for fact in attention.two_slots.facts() if fact.kind == "no-clobber"]
    assert [fact.status.value for fact in facts] == ["decided"] * 3
    assert {fact.statement.split(" sees")[0] for fact in facts} == {
        "no read of sliding_window.m",
        "no read of sliding_window.l",
        "no read of sliding_window.O",
    }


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
        "tested", "interpreter", "attention.py",
        "split(sliding_window.o.j, 4): over the reals, each of sliding_window.o's "
        "sums over j is the sum over its blocks t of the sum over the j of block t, "
        "j // 4 == t; each j is in one block (fiber_exchange)",
    ),
    (
        "decided", "isl", "attention.py",
        "split(sliding_window.o.j, 4): every block t of sliding_window.o's sums over "
        "j has a key, j // 4 == t",
    ),
    (
        "tested", "interpreter", "attention.py",
        "running(sliding_window.o.j.outer, keep=('O', 'l')): over the reals, after a "
        "row's last block each state holds its start and the sum over the row's "
        "blocks, O from 0, l from exp(sink[h]), as sliding_window.o's statement adds "
        "them (running_sum)",
    ),
    (
        "decided", "isl", "attention.py",
        "running(sliding_window.o.j.outer, keep=('O', 'l')): the blocks of each row "
        "(b, h, i) are one after another, so every cell but the first is stored by "
        "the block before it",
    ),
    (
        "tested", "interpreter", "attention.py",
        "offset(sliding_window.s, by=running_max, keep='m'): over the reals, "
        "sliding_window.o after the last block is unchanged when O and l are kept "
        "scaled by exp(-m[t]), whatever m holds (rescaled_running_sum, exp_of_a_sum, "
        "distribute)",
    ),
    (
        "decided", "structure", "attention.py",
        "offset(sliding_window.s, by=running_max, keep='m'): sliding_window.o reads O "
        "and l as a ratio, so the factor exp(-m) cancels",
    ),
    (
        "decided", "isl", "attention.py",
        "no read of sliding_window.m sees its slot overwritten after "
        "contract(sliding_window.m, lambda b, h, i, t: (h, t % 2)): "
        "sliding_window.m kept in 2*nkv*2 cells, m[b, h, i, t] in slot (h, t % 2)",
    ),
    (
        "decided", "isl", "attention.py",
        "the order after parallel(sliding_window.o.h) runs every dependence of "
        "sliding_window forward",
    ),
    (
        "decided", "isl", "attention.py",
        "the order after simd(sliding_window.s.j) runs every dependence of "
        "sliding_window forward",
    ),
]

#: How many rows the ledger has of each status, without Lean: every row
#: decided or tested, none assumed, nothing cited beside a program.
COUNTS = {"decided": 88, "tested": 9}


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
    assert statuses == COUNTS, statuses
    # nothing rests on a fact of another file that this ledger does not hold
    assert "UNRESOLVED" not in printed
    assert "97 facts: 88 decided, 9 tested" in printed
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
