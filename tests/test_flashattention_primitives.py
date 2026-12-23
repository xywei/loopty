"""Tests for general-purpose compiler primitives enabling FlashAttention-2.

Covers Phases P1 & P2:
- P1.1: Materialized ``weights=`` and ``rescale=`` temporaries in ``offset()``
  (including ``Kept`` handles, ``exp_as_exp2`` rewriting, C numerical accuracy
  against float64, and Lean proof script hypothesis emission).
- P1.2: Explicit accumulator ``dtype=`` on ``running()`` / ``offset()`` and
  OpenCL ``float16`` (``half`` + ``#pragma OPENCL EXTENSION cl_khr_fp16``).
- P1.3: Fast-math ``native_exp2`` lowering on OpenCL ``float32`` via
  ``Schedule.realize(..., exactness="approx")`` and ``lower(..., fast_math=True)``.
- P2.1: Sibling-loop ``Schedule.fuse(a, b)`` sharing an already-fused outer prefix.
- P2.2: Bank-conflict stride padding ``pad=`` on ``Placement``, ``contract()``,
  ``cache_local()``, and ``StoragePlan.stage()``.
- P2.3: End-to-end derived FlashAttention-2 on ``dense``, ``causal``, and
  ``sliding_window`` (C accuracy vs float64 + 2D cooperative OpenCL C codegen,
  in-place ``alias_scratchpads(s, P)``, and verified ``local-barriers``).
"""

from __future__ import annotations

import time

import lanky
import loopy as lp
import numpy as np
import pytest
from lanky import Status

from loopty import (
    Arr,
    Fin,
    IllegalCast,
    IllegalStreaming,
    Real,
    Schedule,
    Scratch,
    Where,
    kernel,
    reduce_sum,
    running_max,
)
from loopty.backends.executor import emit_code
from loopty.backends.lower import lower
from loopty.math import exp, exp2
from loopty.schedule.streaming import _offset_parts
from loopty.stdlib.identities import exp_as_exp2
from loopty.verify.isl_reading import declining
from loopty.verify.window import WindowError, normalize_pad, placement_of

GROUP = 2
WINDOW = 6
BLOCK = 4


# {{{ self-contained attention kernels matching examples/attention.py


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
def dense_attn_fp16(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float16],  # noqa: F821
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float16],  # noqa: F821
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float16],  # noqa: F821
    sink: Arr[Fin[GROUP * nkv], np.float32],  # noqa: F821
    scale: np.float32,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[n], np.float32],  # noqa: F821
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float16],  # noqa: F821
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


def _reference_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    sink: np.ndarray,
    scale: float,
    mask: str,
) -> np.ndarray:
    q64 = q.astype(np.float64)
    k64 = k.astype(np.float64)
    v64 = v.astype(np.float64)
    sink64 = sink.astype(np.float64)
    nb, nh, n, d = q64.shape
    out = np.empty((nb, nh, n, d), dtype=np.float64)
    rows = np.arange(n)[:, None]
    cols = np.arange(n)[None, :]
    if mask == "dense":
        allowed = np.ones((n, n), dtype=bool)
    elif mask == "causal":
        allowed = cols <= rows
    elif mask == "sliding_window":
        allowed = (cols <= rows) & (rows - WINDOW < cols)
    else:
        raise ValueError(mask)
    for b in range(nb):
        for h in range(nh):
            kv = h // GROUP
            scores = float(scale) * (q64[b, h] @ k64[b, kv].T)
            scores = np.where(allowed, scores, -np.inf)
            m = np.maximum(scores.max(axis=1), sink64[h])
            w = np.where(allowed, np.exp(scores - m[:, None]), 0.0)
            denom = np.exp(sink64[h] - m) + w.sum(axis=1)
            out[b, h] = (w @ v64[b, kv]) / denom[:, None]
    return out


# }}}


# {{{ P1.1: Materialized weights & rescale in offset()


@pytest.mark.parametrize(
    ("prog", "mask"),
    [
        (dense_attn, "dense"),
        (causal_attn, "causal"),
        (sliding_window_attn, "sliding_window"),
    ],
)
def test_offset_weights_rescale_c_accuracy_and_single_exp2(prog, mask):
    """weights='P' + rescale='alpha' + sibling fuse + pad=(0,1) matches float64."""
    B_r, B_c = 4, BLOCK
    base = (
        Schedule(prog, target="c")
        .split(prog.o.j, B_c)
        .running(prog.o.j.outer, keep=("O", "l"))
        .offset(
            prog.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
    )
    # First-class Kept handles for P and alpha
    assert hasattr(base, "P")
    assert hasattr(base, "alpha")
    assert "P" in base.listing()
    assert "alpha" in base.listing()

    sched = (
        base.rewrite(base.P, by=exp_as_exp2)
        .rewrite(base.alpha, by=exp_as_exp2)
        .fuse(prog.s.i, prog.o.i)
        .split(prog.s.j, B_c)
        .fuse(prog.s.j.outer, prog.o.j.outer)
        .split(prog.o.i, B_r)
        .interchange(prog.o.i.inner, prog.o.j.outer)
        .contract(prog.s, lambda b, h, i, j: (i % B_r, j % B_c), pad=(0, 1))
        .contract(base.P, lambda b, h, i, j: (i % B_r, j % B_c), pad=(0, 1))
        .contract(base.m)
        .contract(base.l)
        .contract(base.alpha)
        .contract(base.O)
    )

    assert not any(f.status is Status.REFUTED for f in sched.facts())
    assert sched.windows["s"].extents == (B_r, B_c)
    assert sched.windows["s"].padded_extents == (B_r, B_c + 1)
    assert sched.windows["P"].extents == (B_r, B_c)
    assert sched.windows["P"].padded_extents == (B_r, B_c + 1)

    code = emit_code(sched)
    # Padded 4 x 5 scratchpads, zero O(N^2) buffer, 1 exp2f for P + 1 for alpha
    assert "s_window[4 * 5]" in code or "s_window[20]" in code
    assert "P_window[4 * 5]" in code or "P_window[20]" in code
    assert code.count("exp2f(") == 2
    assert code.count("expf(") == 0

    rng = np.random.default_rng(17)
    nb, nkv, n, d = 1, 1, 16, 8
    q = rng.standard_normal((nb, GROUP * nkv, n, d)).astype(np.float32)
    k = rng.standard_normal((nb, nkv, n, d)).astype(np.float32)
    v = rng.standard_normal((nb, nkv, n, d)).astype(np.float32)
    sink = rng.standard_normal((GROUP * nkv,)).astype(np.float32)
    scale = np.float32(1.0 / np.sqrt(d))
    o = np.zeros_like(q)

    sched.compiled()(q=q, k=k, v=v, sink=sink, scale=scale, o=o)
    expected = _reference_attention(q, k, v, sink, float(scale), mask)
    np.testing.assert_allclose(o, expected, rtol=1e-5, atol=1e-5)


def test_offset_weights_rescale_validation_errors():
    """Invalid weights/rescale names or dtypes are refused with IllegalStreaming."""
    base = (
        Schedule(dense_attn, target="c")
        .split(dense_attn.o.j, BLOCK)
        .running(dense_attn.o.j.outer, keep=("O", "l"))
    )
    with pytest.raises(IllegalStreaming, match="already"):
        base.offset(dense_attn.s, by=running_max, keep="m", weights="P", rescale="P")
    with pytest.raises(IllegalStreaming, match="already"):
        base.offset(dense_attn.s, by=running_max, keep="m", weights="m")
    with pytest.raises(IllegalStreaming, match="dtype"):
        base.offset(dense_attn.s, by=running_max, keep="m", dtype=str)


def test_offset_parts_emits_weights_and_rescale_hypotheses(monkeypatch):
    """_offset_parts binds h_P and h_alpha and simplifies with them in Lean script."""
    from types import SimpleNamespace

    from loopty.schedule import streaming as streaming_mod

    before = (
        Schedule(dense_attn, target="c")
        .split(dense_attn.o.j, BLOCK)
        .running(dense_attn.o.j.outer, keep=("O", "l"))
    )
    after = before.offset(
        dense_attn.s,
        by=running_max,
        keep="m",
        weights="P",
        rescale="alpha",
    )
    offset_facts = [
        f
        for f in after.facts()
        if getattr(getattr(f, "term", None), "step", None) is not None
        and getattr(f.term.step, "kind", None) == "offset"
    ]
    assert offset_facts
    derived = offset_facts[-1].term
    if streaming_mod.cited_fact("offset") is None:
        monkeypatch.setattr(
            streaming_mod,
            "cited_fact",
            lambda _kind: SimpleNamespace(
                term=lanky.terms.Comparison(0, "==", 0),
                fact_id="rescaled_running_sum_between",
            ),
        )
    mock_lanky = SimpleNamespace(
        Part=lambda name, desc, closed, hints, **kw: SimpleNamespace(
            name=name, closed=closed, hints=hints
        ),
        Hints=lambda **kw: SimpleNamespace(**kw),
    )
    parts, _cited = _offset_parts(
        derived.rewritten, derived.step, "dense_attn", mock_lanky
    )
    assert parts
    script = parts[0].hints.script
    # Both rescale_eq and weights_eq store equations are instantiated in the script
    assert "Finset.mem_filter, Finset.mem_Ico" in script
    assert "j' hj'" in script
    # Hypothesis guard includes both P_step and alpha_step store equations
    guard_text = repr(parts[0].closed.guard)
    assert "'P'" in guard_text
    assert "'alpha'" in guard_text


# }}}


# {{{ P1.2: Accumulator dtype= and OpenCL float16


def test_running_and_offset_fp32_accumulators_with_fp16_io_opencl():
    """FP16 I/O with FP32 accumulators emits cl_khr_fp16 + half args + float temps."""
    B_r, B_c = 4, BLOCK
    base = (
        Schedule(dense_attn_fp16, target="opencl")
        .split(dense_attn_fp16.o.j, B_c)
        .running(dense_attn_fp16.o.j.outer, keep=("O", "l"), dtype=np.float32)
        .offset(
            dense_attn_fp16.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
    )
    for name in ("O", "l", "m", "P", "alpha"):
        assert base._term.array_types[name].dtype == np.float32

    sched = (
        base.rewrite(base.P, by=exp_as_exp2)
        .rewrite(base.alpha, by=exp_as_exp2)
        .assume(dense_attn_fp16.n % B_r == 0)
        .assume(dense_attn_fp16.n % B_c == 0)
        .assume(dense_attn_fp16.d == 4)
        .fuse(dense_attn_fp16.s.i, dense_attn_fp16.o.i)
        .split(dense_attn_fp16.s.j, B_c)
        .fuse(dense_attn_fp16.s.j.outer, dense_attn_fp16.o.j.outer)
        .split(dense_attn_fp16.o.i, B_r)
        .interchange(dense_attn_fp16.o.i.inner, dense_attn_fp16.o.j.outer)
        .contract(
            dense_attn_fp16.s,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .contract(
            base.P,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .alias_scratchpads(dense_attn_fp16.s, base.P)
        .contract(base.m, memory="private")
        .contract(base.l, memory="private")
        .contract(base.alpha, memory="private")
        .contract(base.O, memory="private")
        .realize(dense_attn_fp16.o, exactness="approx")
    )

    assert not any(f.status is Status.REFUTED for f in sched.facts())
    code = emit_code(sched)
    assert "#pragma OPENCL EXTENSION cl_khr_fp16 : enable" in code
    sig = code.split("__kernel void")[1].split("{")[0]
    assert "__global half const *__restrict__ q" in sig
    assert "__global half *__restrict__ o" in sig
    assert "__local float s_shared[20];" in code
    assert "float O_window[4];" in code
    assert code.count("native_exp2(") == 2
    assert code.count("exp2(") - code.count("native_exp2(") == 0


# }}}


# {{{ P1.3: Fast-math native_exp2 lowering


@kernel
def exp2_f32(
    x: Arr[Fin[n], np.float32],  # noqa: F821
    y: Arr[Fin[n], np.float32],  # noqa: F821
):
    for i in y.dom:
        y[i] = exp2(x[i])


@kernel
def exp2_f64(
    x: Arr[Fin[n], Real],  # noqa: F821
    y: Arr[Fin[n], Real],  # noqa: F821
):
    for i in y.dom:
        y[i] = exp2(x[i])


@kernel
def exact_copy_i32(
    x: Arr[Fin[n], np.int32],  # noqa: F821
    y: Arr[Fin[n], np.int32],  # noqa: F821
):
    for i in y.dom:
        y[i] = x[i]


def test_native_exp2_fast_math_opencl_and_ledger_facts():
    """exactness='approx' emits native_exp2 on OpenCL float32 and records a fact."""
    default_sched = Schedule(exp2_f32, target="opencl")
    default_code = emit_code(default_sched)
    assert "exp2(" in default_code
    assert "native_exp2(" not in default_code

    approx_sched = default_sched.realize(exp2_f32.y, exactness="approx")
    approx_code = emit_code(approx_sched)
    assert "native_exp2(" in approx_code
    exactness_facts = [f for f in approx_sched.facts() if f.kind == "exactness"]
    assert any(
        f.status is Status.DECIDED and "native_exp2" in f.statement
        for f in exactness_facts
    )

    # float64 remains exact exp2 (OpenCL native_exp2 is float32-only)
    f64_code = emit_code(
        Schedule(exp2_f64, target="opencl").realize(exp2_f64.y, exactness="approx")
    )
    assert "exp2(" in f64_code
    assert "native_exp2(" not in f64_code

    # Direct lower(..., fast_math=True) also emits native_exp2 on OpenCL float32
    lowered = lower(exp2_f32.term, target="opencl", fast_math=True)
    with declining():
        lowered_code = lp.generate_code_v2(lowered).device_code()
    assert "native_exp2(" in lowered_code

    # Refused on exact-compared output
    with pytest.raises(IllegalCast, match="exact"):
        Schedule(exact_copy_i32, target="opencl").realize(
            exact_copy_i32.y, exactness="approx"
        )

    # Invalid exactness value refused
    with pytest.raises(ValueError, match="exactness"):
        default_sched.realize(exp2_f32.y, exactness="bogus")


# }}}


# {{{ P2.1: Sibling-loop Schedule.fuse(a, b)


@kernel
def two_stage_tiled(
    a: Arr[Fin[n], Fin[m], np.float32],  # noqa: F821
    b: Scratch[Fin[n], Fin[m], np.float32],  # noqa: F821
    c: Arr[Fin[n], Fin[m], np.float32],  # noqa: F821
):
    for i, j in b.dom:
        b[i, j] = a[i, j] + 1.0
    for i, j in c.dom:
        c[i, j] = b[i, j] * 2.0


def test_sibling_loop_fuse_and_contraction():
    """Sibling loops inside an already-fused outer loop fuse and contract cleanly."""
    fused_outer = Schedule(two_stage_tiled, target="c").fuse(
        two_stage_tiled.b.i, two_stage_tiled.c.i
    )
    split_both = fused_outer.split(two_stage_tiled.b.j, 4).split(
        two_stage_tiled.c.j, 4
    )
    sibling_fused = split_both.fuse(
        two_stage_tiled.b.j.outer, two_stage_tiled.c.j.outer
    ).contract(two_stage_tiled.b)

    assert not any(f.status is Status.REFUTED for f in sibling_fused.facts())
    assert sibling_fused.windows["b"].extents == (4,)

    a = np.arange(32, dtype=np.float32).reshape(4, 8)
    c = np.zeros_like(a)
    sibling_fused.compiled()(a=a, c=c)
    np.testing.assert_allclose(c, (a + 1.0) * 2.0)

    # Re-fusing already-fused sibling loops is still refused
    with pytest.raises(ValueError, match="one loop already"):
        sibling_fused.fuse(two_stage_tiled.b.j.outer, two_stage_tiled.c.j.outer)


# }}}


# {{{ P2.2: Bank-conflict stride padding pad=


def test_normalize_pad_and_placement_validation():
    """normalize_pad handles ints, tuples, zeros, and rejects invalid shapes/signs."""
    assert normalize_pad(0, 2, "test") == (0, 0)
    assert normalize_pad(1, 2, "test") == (0, 1)
    assert normalize_pad((0, 1), 2, "test") == (0, 1)
    assert normalize_pad((2, 1), 2, "test") == (2, 1)

    p = placement_of(lambda i, j: (i % 4, j % 4), 2, "s", "test", pad=(0, 1))
    assert p.normalized_pad == (0, 1)

    with pytest.raises(WindowError, match="non-negative"):
        normalize_pad(-1, 2, "test")
    with pytest.raises(WindowError, match="entries"):
        normalize_pad((0, 1, 2), 2, "test")
    with pytest.raises(WindowError, match="0-dimensional"):
        normalize_pad(1, 0, "test")


@kernel
def mat_mul_small(
    A: Arr[Fin[4], Fin[4], np.float32],
    x: Arr[Fin[nb], Fin[4], Fin[4], np.float32],  # noqa: F821
    y: Arr[Fin[nb], Fin[4], Fin[4], np.float32],  # noqa: F821
):
    for b, i, k in y.dom:
        y[b, i, k] = reduce_sum(A[i, j] * x[b, j, k] for j in A.dom[i])


def test_cache_local_with_bank_conflict_pad_opencl():
    """cache_local(..., pad=(0, 1)) pads __local physical stride while keeping logic."""
    staged = Schedule(mat_mul_small, target="opencl").cache_local(
        mat_mul_small.A, at=mat_mul_small.b, name="A_loc", pad=(0, 1)
    )
    mapped = (
        staged.on_groups(mat_mul_small.b)
        .on_items(staged.A_loc.j, mat_mul_small.k, axis=0)
        .on_items(staged.A_loc.i, mat_mul_small.i, axis=1)
    )
    assert staged.windows["A_loc"].extents == (4, 4)
    assert staged.windows["A_loc"].padded_extents == (4, 5)
    assert not any(f.status is Status.REFUTED for f in mapped.facts())
    code = emit_code(mapped)
    assert "__local float A_loc_window[20];" in code
    assert "barrier(CLK_LOCAL_MEM_FENCE)" in code


# }}}


# {{{ P2.3: End-to-end 2D cooperative GPU FlashAttention-2 verification


def test_2d_cooperative_gpu_flashattention2_opencl_verified():
    """Full derived 2D cooperative FA2 OpenCL kernel with zero refuted facts."""
    B_r, B_c = 4, BLOCK
    base = (
        Schedule(dense_attn, target="opencl")
        .split(dense_attn.o.j, B_c)
        .running(dense_attn.o.j.outer, keep=("O", "l"))
        .offset(
            dense_attn.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
    )
    sched = (
        base.rewrite(base.P, by=exp_as_exp2)
        .rewrite(base.alpha, by=exp_as_exp2)
        .assume(dense_attn.n % B_r == 0)
        .assume(dense_attn.n % B_c == 0)
        .assume(dense_attn.d == 4)
        .fuse(dense_attn.s.i, dense_attn.o.i)
        .split(dense_attn.s.j, B_c)
        .fuse(dense_attn.s.j.outer, dense_attn.o.j.outer)
        .split(dense_attn.o.i, B_r)
        .interchange(dense_attn.o.i.inner, dense_attn.o.j.outer)
        .split(base.P.j, B_c)
        .contract(
            dense_attn.s,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .contract(
            base.P,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .alias_scratchpads(dense_attn.s, base.P)
        .contract(base.m, memory="private")
        .contract(base.l, memory="private")
        .contract(base.alpha, memory="private")
        .contract(base.O, memory="private")
        .realize(dense_attn.o, exactness="approx")
        .tag(
            {
                dense_attn.o.b: "g.2",
                dense_attn.o.h: "g.1",
                dense_attn.o.i.outer: "g.0",
                dense_attn.o.i.inner: "l.0",
                dense_attn.s.j.inner: "l.1",
                base.P.j.inner: "l.1",
                dense_attn.o.e: "l.1",
            }
        )
    )

    assert sched.buildable == (True, "")
    facts = sched.facts()
    assert not any(f.status is Status.REFUTED for f in facts)
    barrier_facts = [f for f in facts if f.kind == "local-barriers"]
    assert barrier_facts
    assert all(f.status is Status.DECIDED for f in barrier_facts)
    assert "P" in barrier_facts[-1].statement and "s" in barrier_facts[-1].statement

    code = emit_code(sched)
    assert "reqd_work_group_size(4, 4, 1)" in code
    # Single aliased bank-conflict-padded __local SRAM tile for s and P (4 x 5)
    assert "__local float s_shared[20];" in code
    assert "P_window = (__local float *const ) (s_shared + 0)" in code
    assert "s_window = (__local float *const ) (s_shared + 0)" in code
    # Zero O(N^2) global buffer in kernel signature
    sig = code.split("__kernel void")[1].split("{")[0]
    assert " s," not in sig and " P," not in sig
    # Exactly 1 native_exp2 per (i, j) pair (P_step) + 1 per row (alpha_step)
    assert code.count("native_exp2(") == 2
    assert code.count("exp2(") - code.count("native_exp2(") == 0
    assert code.count("exp(") == 2  # only compile-time log2(exp(1.0)) constants
    assert code.count("barrier(CLK_LOCAL_MEM_FENCE)") >= 2


# }}}


# {{{ P4A: Compiler polish (cache_local, reduce_sum dtype, fast realize, sliding_window)


def _opencl_pocl_queue():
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


def _to_ocl(queue, data: dict) -> dict:
    import pyopencl.array as cl_array

    return {
        k: (cl_array.to_device(queue, v.numpy()) if isinstance(v, Arr) else v)
        for k, v in data.items()
    }


def test_p4a1_post_split_cache_local_kv_gqa_opencl():
    """Post-split ``cache_local(k/v, at=o.j.outer, pad=(0, 1))`` with GQA on OpenCL."""
    queue = _opencl_pocl_queue()
    B_r, B_c = 4, BLOCK
    base = (
        Schedule(dense_attn, target="opencl")
        .split(dense_attn.o.j, B_c)
        .running(dense_attn.o.j.outer, keep=("O", "l"))
        .offset(
            dense_attn.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
    )
    staged = (
        base.rewrite(base.P, by=exp_as_exp2)
        .rewrite(base.alpha, by=exp_as_exp2)
        .assume(dense_attn.n % B_r == 0)
        .assume(dense_attn.n % B_c == 0)
        .assume(dense_attn.d == 4)
        .fuse(dense_attn.s.i, dense_attn.o.i)
        .split(dense_attn.s.j, B_c)
        .fuse(dense_attn.s.j.outer, dense_attn.o.j.outer)
        .split(dense_attn.o.i, B_r)
        .interchange(dense_attn.o.j.outer, dense_attn.o.i.inner)
        .split(base.P.j, B_c)
        .cache_local(dense_attn.k, at=dense_attn.o.j.outer, name="k_loc", pad=(0, 1))
        .cache_local(dense_attn.v, at=dense_attn.o.j.outer, name="v_loc", pad=(0, 1))
    )
    assert staged.windows["k_loc"].padded_extents == (4, 5)
    assert staged.windows["v_loc"].padded_extents == (4, 5)

    sched = (
        staged.contract(
            dense_attn.s,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .contract(
            base.P,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .alias_scratchpads(dense_attn.s, base.P)
        .contract(base.m, memory="private")
        .contract(base.l, memory="private")
        .contract(base.alpha, memory="private")
        .contract(base.O, memory="private")
        .tag(
            {
                dense_attn.o.b: "g.2",
                dense_attn.o.h: "g.1",
                dense_attn.o.i.outer: "g.0",
                dense_attn.o.i.inner: "l.0",
                dense_attn.s.j.inner: "l.1",
                base.P.j.inner: "l.1",
                dense_attn.o.e: "l.1",
                staged.k_loc.j: "l.0",
                staged.k_loc.e: "l.1",
                staged.v_loc.j: "l.0",
                staged.v_loc.e: "l.1",
            }
        )
    )

    # P4A.3: fast realize(..., exactness="approx") commit path after 2D tag
    t0 = time.perf_counter()
    approx = sched.realize(dense_attn.o, exactness="approx")
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"fast realize(approx) took {elapsed:.2f}s (expected < 2s)"
    assert not any(f.status is Status.REFUTED for f in approx.facts())

    code = emit_code(approx)
    assert "__local float k_loc_window[20];" in code
    assert "__local float v_loc_window[20];" in code
    assert code.count("native_exp2(") == 2

    rng = np.random.default_rng(3)
    nh = GROUP * 2
    data = {
        "q": Arr.from_numpy(rng.normal(size=(1, nh, 12, 4)).astype(np.float32)),
        "k": Arr.from_numpy(rng.normal(size=(1, 2, 12, 4)).astype(np.float32)),
        "v": Arr.from_numpy(rng.normal(size=(1, 2, 12, 4)).astype(np.float32)),
        "sink": Arr.from_numpy(rng.normal(size=nh).astype(np.float32)),
        "scale": np.float32(0.5),
        "o": Arr.zeros((1, nh, 12, 4), np.float32),
    }
    dev = _to_ocl(queue, data)
    approx.compiled(queue)(**dev)
    out = dev["o"].get()
    q64 = data["q"].numpy().astype(np.float64)
    k64 = np.repeat(data["k"].numpy().astype(np.float64), GROUP, axis=1)
    v64 = np.repeat(data["v"].numpy().astype(np.float64), GROUP, axis=1)
    sink64 = data["sink"].numpy().astype(np.float64)
    sc = 0.5 * np.einsum("bhie,bhje->bhij", q64, k64)
    top = np.maximum(sc.max(axis=-1), sink64[None, :, None])
    w = np.exp(sc - top[..., None])
    ref = np.einsum("bhij,bhje->bhie", w, v64) / (
        np.exp(sink64[None, :, None] - top) + w.sum(axis=-1)
    )[..., None]
    assert float(np.max(np.abs(out - ref))) < 1e-4


def test_p4a2_reduce_sum_explicit_fp32_accumulator_on_fp16():
    """``reduce_sum(..., dtype=np.float32)`` accumulates FP16 products in FP32."""
    queue = _opencl_pocl_queue()

    @kernel
    def fp16_dot(
        a: Arr[Fin[m], Fin[k], np.float16],  # noqa: F821
        b: Arr[Fin[m], Fin[k], np.float16],  # noqa: F821
        out: Arr[Fin[m], np.float32],  # noqa: F821
    ):
        for i in out.dom:
            out[i] = reduce_sum(
                (a[i, j] * b[i, j] for j in a.dom[i]), dtype=np.float32
            )

    # 4 * 200 * 200 = 160000 overflows float16 (max 65504), requires float32 acc.
    a_np = np.full((2, 4), 200.0, dtype=np.float16)
    b_np = np.full((2, 4), 200.0, dtype=np.float16)
    out_native = Arr.zeros((2,), np.float32)
    fp16_dot(a=Arr.from_numpy(a_np), b=Arr.from_numpy(b_np), out=out_native)
    np.testing.assert_allclose(out_native.numpy(), [160000.0, 160000.0], rtol=1e-5)

    sched = Schedule(fp16_dot, target="opencl").tag({fp16_dot.out.i: "g.0"})
    code = emit_code(sched)
    assert "cl_khr_fp16" in code
    assert "float acc_j;" in code
    dev = _to_ocl(
        queue,
        {
            "a": Arr.from_numpy(a_np),
            "b": Arr.from_numpy(b_np),
            "out": Arr.zeros((2,), np.float32),
        },
    )
    sched.compiled(queue)(**dev)
    np.testing.assert_allclose(dev["out"].get(), [160000.0, 160000.0], rtol=1e-5)


@pytest.mark.parametrize(
    ("mask", "fn"),
    [("sliding_window", sliding_window_attn), ("causal", causal_attn)],
)
def test_p4a4_uniform_barriers_gpu_masked_fa2_opencl(mask: str, fn):
    """2D cooperative GPU FA2 on ``sliding_window``/``causal`` has uniform barriers."""
    queue = _opencl_pocl_queue()
    B_r, B_c = 4, BLOCK
    base = (
        Schedule(fn, target="opencl")
        .split(fn.o.j, B_c)
        .running(fn.o.j.outer, keep=("O", "l"))
        .offset(
            fn.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
    )
    sched = (
        base.rewrite(base.P, by=exp_as_exp2)
        .rewrite(base.alpha, by=exp_as_exp2)
        .assume(fn.n % B_r == 0)
        .assume(fn.n % B_c == 0)
        .assume(fn.d == 4)
        .fuse(fn.s.i, fn.o.i)
        .split(fn.s.j, B_c)
        .fuse(fn.s.j.outer, fn.o.j.outer)
        .split(fn.o.i, B_r)
        .interchange(fn.o.j.outer, fn.o.i.inner)
        .split(base.P.j, B_c)
        .contract(
            fn.s,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .contract(
            base.P,
            lambda b, h, i, j: (i % B_r, j % B_c),
            memory="local",
            pad=(0, 1),
        )
        .alias_scratchpads(fn.s, base.P)
        .contract(base.m, memory="private")
        .contract(base.l, memory="private")
        .contract(base.alpha, memory="private")
        .contract(base.O, memory="private")
        .tag(
            {
                fn.o.b: "g.2",
                fn.o.h: "g.1",
                fn.o.i.outer: "g.0",
                fn.o.i.inner: "l.0",
                fn.s.j.inner: "l.1",
                base.P.j.inner: "l.1",
                fn.o.e: "l.1",
            }
        )
        .realize(fn.o, exactness="approx")
    )
    facts = sched.facts()
    assert not any(f.status is Status.REFUTED for f in facts)
    bar_facts = [f for f in facts if f.kind == "local-barriers"]
    assert bar_facts and all(f.status is Status.DECIDED for f in bar_facts)

    rng = np.random.default_rng(5)
    nh = GROUP * 2
    n = 12
    data = {
        "q": Arr.from_numpy(rng.normal(size=(1, nh, n, 4)).astype(np.float32)),
        "k": Arr.from_numpy(rng.normal(size=(1, 2, n, 4)).astype(np.float32)),
        "v": Arr.from_numpy(rng.normal(size=(1, 2, n, 4)).astype(np.float32)),
        "sink": Arr.from_numpy(rng.normal(size=nh).astype(np.float32)),
        "scale": np.float32(0.5),
        "o": Arr.zeros((1, nh, n, 4), np.float32),
    }
    dev = _to_ocl(queue, data)
    sched.compiled(queue)(**dev)
    out = dev["o"].get()

    i_idx, j_idx = np.indices((n, n))
    seen = (
        j_idx <= i_idx
        if mask == "causal"
        else (j_idx <= i_idx) & (i_idx - WINDOW < j_idx)
    )
    q64 = data["q"].numpy().astype(np.float64)
    k64 = np.repeat(data["k"].numpy().astype(np.float64), GROUP, axis=1)
    v64 = np.repeat(data["v"].numpy().astype(np.float64), GROUP, axis=1)
    sink64 = data["sink"].numpy().astype(np.float64)
    sc = np.where(seen, 0.5 * np.einsum("bhie,bhje->bhij", q64, k64), -np.inf)
    top = np.maximum(sc.max(axis=-1), sink64[None, :, None])
    w = np.exp(sc - top[..., None])
    ref = np.einsum("bhij,bhje->bhie", w, v64) / (
        np.exp(sink64[None, :, None] - top) + w.sum(axis=-1)
    )[..., None]
    assert float(np.max(np.abs(out - ref))) < 1e-4


# }}}
