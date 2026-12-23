"""Tests for general-purpose ``Schedule.split_reduce(...)`` and Split-K FlashDecoding.

Covers Phase P3B:
- Generalized ``cited_fact((module, name))`` verification via ``lanky``'s
  ``AttentionLemmaLibrary`` entry-point plugin (``merged_parts``, ``sink_merge``).
- ``Schedule.split_reduce(walk_loop, *, parts, keep=...)`` verification ledger
  (0 ``REFUTED`` facts, loop-disjoint Stage 1 / Stage 2, ISL exact block cover).
- Refusal of invalid arguments (non-positive ``parts``, missing walk, double
  ``split_reduce``, wrong loop handle, colliding ``keep=`` names).
- Automatic 2-kernel ``LaunchPlan`` lowering with zero user glue code.
- OpenCL differential execution vs float64 NumPy reference across:
  ``decode`` (``nq=1, nk=64, parts=4``), ``dense``, ``causal``,
  ``sliding_window``, GQA, finite ``sink[h]``, ``sink[h] = -inf``,
  no-sink attention, and a general non-offset associative running sum.
"""

from __future__ import annotations

import numpy as np
import pytest
from lanky import Status

from loopty import (
    Arr,
    Fin,
    IllegalStreaming,
    Schedule,
    Scratch,
    Where,
    kernel,
    launch_plan,
    reduce_sum,
    running_max,
)
from loopty.math import exp
from loopty.schedule.streaming import cited_fact

GROUP = 2
WINDOW = 6
BLOCK = 4


def _opencl_queue():
    """Return a PyOpenCL CommandQueue (preferring PoCL CPU for determinism)."""
    pyopencl = pytest.importorskip("pyopencl")
    try:
        platforms = pyopencl.get_platforms()
    except pyopencl.LogicError:
        pytest.skip("no OpenCL platforms available")
    if not platforms:
        pytest.skip("no OpenCL platforms available")
    pocl = [p for p in platforms if "portable" in p.name.lower()]
    dev = (pocl[0] if pocl else platforms[0]).get_devices()[0]
    ctx = pyopencl.Context([dev])
    return pyopencl.CommandQueue(ctx)


def _to_device(queue, data: dict) -> dict:
    import pyopencl.array as cl_array

    return {
        k: (cl_array.to_device(queue, v.numpy()) if isinstance(v, Arr) else v)
        for k, v in data.items()
    }


# {{{ Kernels


@kernel
def dense_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    sink: Arr[Fin[GROUP * nkv], np.float32],  # noqa: F821
    scale: np.float32,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[n], np.float32],  # noqa: F821
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (
            exp(sink[h])
            + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])
        )


@kernel
def causal_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    sink: Arr[Fin[GROUP * nkv], np.float32],  # noqa: F821
    scale: np.float32,
    s: Scratch[
        Where[
            b: Fin[nb],  # noqa: F821
            h: Fin[GROUP * nkv],  # noqa: F821
            i: Fin[n],  # noqa: F821
            j: Fin[n],  # noqa: F821
            j <= i,  # noqa: F821
        ],
        np.float32,
    ],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (
            exp(sink[h])
            + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])
        )


@kernel
def sliding_window_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    sink: Arr[Fin[GROUP * nkv], np.float32],  # noqa: F821
    scale: np.float32,
    s: Scratch[
        Where[
            b: Fin[nb],  # noqa: F821
            h: Fin[GROUP * nkv],  # noqa: F821
            i: Fin[n],  # noqa: F821
            j: Fin[n],  # noqa: F821
            i - WINDOW < j,  # noqa: F821
            j <= i,  # noqa: F821
        ],
        np.float32,
    ],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (
            exp(sink[h])
            + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])
        )


@kernel
def decode_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[d], np.float32],  # noqa: F821
    k: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],  # noqa: F821
    v: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],  # noqa: F821
    sink: Arr[Fin[GROUP * nkv], np.float32],  # noqa: F821
    scale: np.float32,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[nk], np.float32],  # noqa: F821
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[d], np.float32],  # noqa: F821
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (
            exp(sink[h])
            + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])
        )


@kernel
def dense_no_sink(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
    scale: np.float32,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[n], np.float32],  # noqa: F821
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],  # noqa: F821
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i])


@kernel
def row_sums(
    a: Arr[Fin[m], Fin[n], np.float32],  # noqa: F821
    y: Arr[Fin[m], np.float32],  # noqa: F821
):
    for i in y.dom:
        y[i] = reduce_sum(a[i, j] for j in a.dom[i])


# }}}


# {{{ Helpers


def _make_inputs(
    nb=1, nkv=2, nq=12, nk=12, d=4, seed=0, sinks: bool | None = True
) -> dict:
    rng = np.random.default_rng(seed)
    nh = GROUP * nkv
    data: dict = {
        "q": Arr.from_numpy(rng.normal(size=(nb, nh, nq, d)).astype(np.float32)),
        "k": Arr.from_numpy(rng.normal(size=(nb, nkv, nk, d)).astype(np.float32)),
        "v": Arr.from_numpy(rng.normal(size=(nb, nkv, nk, d)).astype(np.float32)),
        "scale": np.float32(1.0 / np.sqrt(d)),
        "o": Arr.zeros((nb, nh, nq, d), np.float32),
    }
    if sinks is not None:
        sink = rng.normal(size=nh) if sinks else np.full(nh, -np.inf)
        data["sink"] = Arr.from_numpy(sink.astype(np.float32))
    return data


def _reference(data: dict, mask: str) -> np.ndarray:
    q, k, v = (np.asarray(data[name].numpy(), dtype=np.float64) for name in "qkv")
    scale = float(data["scale"])
    nq, nk = q.shape[2], k.shape[2]
    i, j = np.indices((nq, nk))
    seen = {
        "dense": j >= 0,
        "decode": j >= 0,
        "causal": j <= i,
        "sliding_window": (j <= i) & (i - WINDOW < j),
    }[mask]
    k_rep, v_rep = np.repeat(k, GROUP, axis=1), np.repeat(v, GROUP, axis=1)
    scores = np.where(seen, scale * np.einsum("bhie,bhje->bhij", q, k_rep), -np.inf)
    if "sink" in data:
        sink = np.asarray(data["sink"].numpy(), dtype=np.float64)
        top = np.maximum(scores.max(axis=-1), sink[None, :, None])
        weights = np.exp(scores - top[..., None])
        total = np.exp(sink[None, :, None] - top) + weights.sum(axis=-1)
    else:
        top = scores.max(axis=-1)
        weights = np.exp(scores - top[..., None])
        total = weights.sum(axis=-1)
    return np.einsum("bhij,bhje->bhie", weights, v_rep) / total[..., None]


# }}}


# {{{ Verification, citations, and refusal tests


def test_cited_fact_resolves_attention_lemma_library_via_lanky():
    """Generalized ``cited_fact((module, name))`` resolves via AttentionLemmaLibrary."""
    from lanky.oracles.known import is_library_fact, proof_of

    for name in ("merged_parts", "sink_merge"):
        claim = cited_fact(("loopty.stdlib.attention", name))
        assert claim is not None
        fact = claim.fact()
        assert fact.id.startswith(f"claim:loopty.stdlib.attention.{name}@")
        assert is_library_fact(fact), f"{name} not recognized by lanky plugin"
        script = proof_of(fact)
        assert isinstance(script, str) and script.strip()


def test_split_reduce_verification_ledger_and_citations():
    """``split_reduce`` emits 0 refuted facts and cites AttentionLemmaLibrary claims."""
    sr_sink = (
        Schedule(dense_attn, target="opencl")
        .split(dense_attn.o.j, BLOCK)
        .running(dense_attn.o.j.outer, keep=("O", "l"))
        .offset(dense_attn.s, by=running_max, keep="m", weights="P", rescale="alpha")
        .split_reduce(dense_attn.o.j.outer, parts=2)
    )
    facts_sink = sr_sink.facts()
    assert not any(f.status is Status.REFUTED for f in facts_sink)
    derivation = [f for f in facts_sink if any("merged_parts" in r for r in f.rests_on)]
    assert derivation
    rests = derivation[-1].rests_on
    assert any("loopty.stdlib.attention.merged_parts" in r for r in rests)
    assert any("loopty.stdlib.attention.sink_merge" in r for r in rests)

    # Without sink: cites merged_parts alone (no sink_merge)
    sr_nosink = (
        Schedule(dense_no_sink, target="opencl")
        .split(dense_no_sink.o.j, BLOCK)
        .running(dense_no_sink.o.j.outer, keep=("O", "l"))
        .offset(dense_no_sink.s, by=running_max, keep="m")
        .split_reduce(dense_no_sink.o.j.outer, parts=2)
    )
    facts_nosink = sr_nosink.facts()
    assert not any(f.status is Status.REFUTED for f in facts_nosink)
    deriv_ns = [f for f in facts_nosink if any("merged_parts" in r for r in f.rests_on)]
    assert deriv_ns
    assert any("merged_parts" in r for r in deriv_ns[-1].rests_on)
    assert not any("sink_merge" in r for r in deriv_ns[-1].rests_on)


def test_split_reduce_invalid_arguments_refused():
    """Invalid ``split_reduce`` calls raise ``IllegalStreaming``."""
    base = Schedule(dense_attn, target="c").split(dense_attn.o.j, BLOCK)
    with pytest.raises(IllegalStreaming, match="no streaming walk"):
        base.split_reduce(dense_attn.o.j.outer, parts=2)

    streamed = base.running(dense_attn.o.j.outer, keep=("O", "l")).offset(
        dense_attn.s, by=running_max, keep="m"
    )
    with pytest.raises(IllegalStreaming, match="positive integer"):
        streamed.split_reduce(dense_attn.o.j.outer, parts=0)
    with pytest.raises(IllegalStreaming, match="positive integer"):
        streamed.split_reduce(dense_attn.o.j.outer, parts=True)
    with pytest.raises(IllegalStreaming, match="not the streaming walk loop"):
        streamed.split_reduce(dense_attn.o.i, parts=2)
    with pytest.raises(IllegalStreaming, match="already"):
        streamed.split_reduce(
            dense_attn.o.j.outer, parts=2, keep=("O_part", "O_part", "m_part")
        )

    once = streamed.split_reduce(dense_attn.o.j.outer, parts=2)
    with pytest.raises(IllegalStreaming, match="already been split"):
        once.split_reduce(dense_attn.o.j.outer, parts=2)


# }}}


# {{{ Execution tests: C and OpenCL 2-kernel LaunchPlan


@pytest.mark.parametrize(
    ("mask", "fn"),
    [
        ("dense", dense_attn),
        ("causal", causal_attn),
        ("sliding_window", sliding_window_attn),
    ],
)
def test_split_reduce_c_differential(mask: str, fn):
    """Split-K streaming attention matches float64 reference on C."""
    sr = (
        Schedule(fn, target="c")
        .split(fn.o.j, BLOCK)
        .running(fn.o.j.outer, keep=("O", "l"))
        .offset(fn.s, by=running_max, keep="m", weights="P", rescale="alpha")
        .split_reduce(fn.o.j.outer, parts=2)
    )
    compiled = sr.compiled()
    for sinks in (True, False):
        data = _make_inputs(nq=12, nk=12, sinks=sinks)
        compiled(**data)
        err = float(np.max(np.abs(data["o"].numpy() - _reference(data, mask))))
        assert err < 1e-4, f"{mask} sinks={sinks} err={err}"


def test_split_reduce_decode_flashdecoding_opencl_2kernel():
    """Split-K FlashDecoding (nq=1, nk=64, parts=4, GQA, sink/-inf) on OpenCL."""
    queue = _opencl_queue()
    sr = (
        Schedule(decode_attn, target="opencl")
        .split(decode_attn.o.j, BLOCK)
        .running(decode_attn.o.j.outer, keep=("O", "l"))
        .offset(
            decode_attn.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
        .split_reduce(decode_attn.o.j.outer, parts=4)
    )

    def sched_stage1(ps: Schedule) -> Schedule:
        return (
            ps.assume(decode_attn.d == 4)
            .fuse(decode_attn.s.i, ps.m_part.i)
            .split(decode_attn.s.j, BLOCK)
            .split(decode_attn.s.j.outer, 4)
            .interchange(
                decode_attn.s.j.outer.inner, decode_attn.s.j.outer.outer
            )
            .fuse(decode_attn.s.j.outer.inner, ps.m_part.p)
            .fuse(decode_attn.s.j.outer.outer, ps.m_part.q)
            .contract(decode_attn.s, lambda b, h, i, j: j % BLOCK, memory="private")
            .contract(ps.P, lambda b, h, i, j: j % BLOCK, memory="private")
            .contract(ps.alpha, memory="private")
            .contract(ps.m, memory="private")
            .contract(ps.l, memory="private")
            .contract(ps.O, memory="private")
            .tag({ps.m_part.p: "g.0", ps.m_part.h: "g.1", ps.m_part.b: "g.2"})
        )

    def sched_stage2(ps: Schedule) -> Schedule:
        return ps.tag({ps.o.h: "g.0", ps.o.b: "g.1"})

    plan = launch_plan(sr, schedules=(sched_stage1, sched_stage2))
    assert len(plan.launches) == 2
    assert " s," not in plan.code.split("__kernel void")[1].split("{")[0]
    compiled = plan.compiled(queue)

    for sinks in (True, False):
        data = _make_inputs(nb=1, nkv=2, nq=1, nk=64, d=4, seed=7, sinks=sinks)
        dev = _to_device(queue, data)
        compiled(**dev)
        err = float(np.max(np.abs(dev["o"].get() - _reference(data, "decode"))))
        assert err < 1e-4, f"decode sinks={sinks} err={err}"


@pytest.mark.parametrize(
    ("mask", "fn"),
    [
        ("dense", dense_attn),
        ("causal", causal_attn),
        ("sliding_window", sliding_window_attn),
    ],
)
def test_split_reduce_masked_opencl_2kernel_parallel(mask: str, fn):
    """Zero-global-s parallel 2-kernel Split-K across dense/causal/sliding_window."""
    queue = _opencl_queue()
    parts = 2
    sr = (
        Schedule(fn, target="opencl")
        .split(fn.o.j, BLOCK)
        .running(fn.o.j.outer, keep=("O", "l"))
        .offset(fn.s, by=running_max, keep="m", weights="P", rescale="alpha")
        .split_reduce(fn.o.j.outer, parts=parts)
    )

    def sched_stage1(ps: Schedule) -> Schedule:
        return (
            ps.assume(fn.d == 4)
            .fuse(fn.s.i, ps.m_part.i)
            .split(fn.s.j, BLOCK)
            .split(fn.s.j.outer, parts)
            .interchange(fn.s.j.outer.inner, fn.s.j.outer.outer)
            .fuse(fn.s.j.outer.inner, ps.m_part.p)
            .fuse(fn.s.j.outer.outer, ps.m_part.q)
            .contract(fn.s, lambda b, h, i, j: j % BLOCK, memory="private")
            .contract(ps.P, lambda b, h, i, j: j % BLOCK, memory="private")
            .contract(ps.alpha, memory="private")
            .contract(ps.m, memory="private")
            .contract(ps.l, memory="private")
            .contract(ps.O, memory="private")
            .tag({ps.m_part.p: "g.0", ps.m_part.i: "g.1", ps.m_part.h: "g.2"})
        )

    def sched_stage2(ps: Schedule) -> Schedule:
        return ps.tag({ps.o.i: "g.0", ps.o.h: "g.1", ps.o.b: "g.2"})

    plan = launch_plan(sr, schedules=(sched_stage1, sched_stage2))
    assert len(plan.launches) == 2
    compiled = plan.compiled(queue)

    for sinks in (True, False):
        data = _make_inputs(nb=1, nkv=2, nq=12, nk=12, d=4, sinks=sinks)
        dev = _to_device(queue, data)
        compiled(**dev)
        err = float(np.max(np.abs(dev["o"].get() - _reference(data, mask))))
        assert err < 1e-4, f"{mask} sinks={sinks} err={err}"


def test_split_reduce_no_sink_and_plain_running_sum_opencl():
    """``split_reduce`` works without ``sink`` and on plain associative sums."""
    queue = _opencl_queue()

    # 1. Attention with no sink term at all
    sr_ns = (
        Schedule(dense_no_sink, target="opencl")
        .split(dense_no_sink.o.j, BLOCK)
        .running(dense_no_sink.o.j.outer, keep=("O", "l"))
        .offset(dense_no_sink.s, by=running_max, keep="m")
        .split_reduce(dense_no_sink.o.j.outer, parts=2)
    )
    plan_ns = launch_plan(sr_ns)
    assert len(plan_ns.launches) == 2
    data_ns = _make_inputs(nq=8, nk=8, d=4, sinks=None)
    dev_ns = _to_device(queue, data_ns)
    plan_ns.compiled(queue)(**dev_ns)
    err_ns = float(np.max(np.abs(dev_ns["o"].get() - _reference(data_ns, "dense"))))
    assert err_ns < 1e-4

    # 2. General non-offset associative running sum (row_sums, parts=3)
    sr_sum = (
        Schedule(row_sums, target="opencl")
        .split(row_sums.y.j, 4)
        .running(row_sums.y.j.outer, keep="acc")
        .split_reduce(row_sums.y.j.outer, parts=3, keep="acc_part")
    )
    assert not any(f.status is Status.REFUTED for f in sr_sum.facts())
    plan_sum = launch_plan(sr_sum)
    assert len(plan_sum.launches) == 2
    rng = np.random.default_rng(11)
    a_np = rng.normal(size=(5, 24)).astype(np.float32)
    dev_sum = _to_device(
        queue, {"a": Arr.from_numpy(a_np), "y": Arr.zeros((5,), np.float32)}
    )
    plan_sum.compiled(queue)(**dev_sum)
    ref_sum = a_np.astype(np.float64).sum(axis=-1)
    assert float(np.max(np.abs(dev_sum["y"].get() - ref_sum))) < 1e-4


# }}}
