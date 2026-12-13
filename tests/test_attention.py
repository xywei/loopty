"""``examples/attention.py``: attention with sinks, its streaming loop, its ledger.

The kernels compute in single precision and are compared with attention in
float64 (``reference``), within ``tolerance``: a first-order count of the
roundings of one output, in units of float32's unit roundoff ``u = 2**-24``.
Each output is a weighted mean of the values, ``sum_j p_j v[j]`` with the
weights ``p_j`` positive and summing to at most one (the sink takes the rest),
so its error is at most the weights' relative error times the largest value:

* a score is a sum of ``d`` products, scaled: off by at most ``(d + 1) u S``,
  ``S`` the largest ``scale * sum(|q| |k|)``;
* its weight ``exp(s - m)`` is off relatively by the error of ``s`` and of
  ``m`` (twice the above), the subtraction's ``u`` and the exponential's few
  ``u``; the rescale ``exp(m_old - m_new)`` of each block adds the same;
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

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"


def _needs_one_more_block() -> None:
    """Skip where lanky has no ``one_more_block``, which the online softmax cites."""
    known = pytest.importorskip("lanky.known")
    if not hasattr(known, "one_more_block"):
        pytest.skip("this lanky has no lanky.known.one_more_block for loopty.known")


@pytest.fixture(scope="module")
def attention():
    _needs_one_more_block()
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


@pytest.mark.parametrize("sinks", [True, False], ids=["sinks", "no-sinks"])
def test_the_streaming_program_natively_is_the_window(attention, sinks):
    data = attention.make_inputs(sinks=sinks, n=19, seed=3)
    attention.window_stream(**data)
    expected = attention.reference(data, "sliding_window")
    worst = np.abs(data["o"].numpy() - expected).max()
    assert worst <= attention.tolerance(data)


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


# {{{ the state in two slots, and one refused


def test_one_slot_is_refused_with_the_read_that_sees_it_overwritten(attention):
    from loopty import IllegalCast

    with pytest.raises(IllegalCast) as caught:
        attention.one_slot()
    message = str(caught.value)
    refused = "contract(window_stream.m, lambda b, h, i, t: h) illegal: "
    assert message.startswith(refused)
    # the witness: the rescale of block t reads the offset of block t - 1,
    # which the offset of block t has already overwritten in the one slot
    assert "l[b, h, i, t] = ... (attention.py:" in message
    assert "m[b, h, i, t] = fmax(...) (attention.py:" in message
    assert "isl's choice" in message
    assert message.endswith("lambda b, h, i, t: t % 2")


def test_two_slots_keep_every_read(attention):
    facts = [fact for fact in attention.two_slots.facts() if fact.kind == "no-clobber"]
    assert [fact.status.value for fact in facts] == ["decided"] * 3
    assert {fact.statement.split(" sees")[0] for fact in facts} == {
        "no read of window_stream.m",
        "no read of window_stream.l",
        "no read of window_stream.O",
    }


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
        "rewrite(o, by=online_softmax, into=window_stream): over the reals, "
        "window_stream leaves in o what sliding_window's statement says, unfolded "
        "through its calls; it rests on online_softmax, which is cited and "
        "rewrites no term of o",
    ),
    (
        "tested", "property-test", "loopty.known",
        "under online_loop (start_with_the_sink, rescale_l, rescale_O): "
        "O[T] / l[T] == sum(exp(s[j])*v[j] for j in Fin(B*T)) / "
        "(exp(z) + sum(exp(s[j]) for j in Fin(B*T)))",
    ),
    (
        "tested", "python", "loopty.known",
        "the term computes what the annotations compute",
    ),
    (
        "decided", "type", "attention.py",
        "the maximum stored in m[b, h, i, t] over j is exact",
    ),
    (
        "decided", "isl", "attention.py",
        "the maximum stored in m[b, h, i, t] over j has a term at every instance, "
        "so it has a value",
    ),
    (
        "decided", "isl", "attention.py",
        "no read of window_stream.m sees its slot overwritten after "
        "contract(window_stream.m, lambda b, h, i, t: (h, t % 2)): "
        "window_stream.m kept in 2*nkv*2 cells, m[b, h, i, t] in slot (h, t % 2)",
    ),
    (
        "decided", "isl", "attention.py",
        "no read of window_stream.O sees its slot overwritten after "
        "contract(window_stream.O, lambda b, h, i, t, e: (h, t % 2, e)): "
        "window_stream.O kept in 2*nkv*2*d cells, "
        "O[b, h, i, t, e] in slot (h, t % 2, e)",
    ),
    (
        "decided", "isl", "attention.py",
        "the order after parallel(window_stream.window_blocks.h) runs every "
        "dependence of window_stream forward",
    ),
    (
        "decided", "isl", "attention.py",
        "the order after simd(window_stream.window_scores.j) runs every "
        "dependence of window_stream forward",
    ),
]

#: How many rows the ledger has of each status, without Lean: every row
#: decided or tested, none assumed, and the claim the rewrite rests on
#: brought in from ``loopty.known``. Lean proves the claim in that file.
COUNTS = {"decided": 105, "tested": 10}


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
    assert "115 facts: 105 decided, 10 tested" in printed


# }}}


# {{{ the search over query tiles


def _search(attention):
    pytest.importorskip("mpmath")
    from loopty.platform import synthetic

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
        # the weakest of its own rows: the rewrite, tested on drawn inputs,
        # resting on online_softmax, tested here and proved by Lean in its file
        assert point.weakest == "tested", (point.recipe, point.weakest)
        assert point.artifact == "decided", (point.recipe, point.artifact)
        assert point.error["max"] <= 1e-5, point.error


# }}}
