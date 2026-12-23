"""Attention with sinks, as the math says it, and FlashAttention-2 / Split-K derived.

Five-act flagship showcase:

* **Act 1 — The math (8 lines).** ``dense``, ``causal``, ``sliding_window``, and
  ``decode`` with grouped-query attention (``h // GROUP``) and per-head attention
  sinks (``sink[h]``), verified in float32 against a float64 NumPy reference::

      s[b, h, i, j] = scale * sum(q[b, h, i, e] * k[b, h // GROUP, j, e] for e ...)
      o[b, h, i, e] = sum(exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in mask)
                      / (exp(sink[h]) + sum(exp(s[b, h, i, j]) for j in mask))

* **Act 2 — Zero-C scheduled derivation.** The same 8-line specification derives:
  - 2D cooperative GPU FlashAttention-2 (``split`` + ``running`` + ``offset`` +
    ``exp_as_exp2`` + ``cache_local(..., pad=(0, 1))`` + ``contract(..., pad=(0, 1))``
    + ``realize(..., exactness="approx")`` -> ``native_exp2``);
  - 2-kernel Split-K FlashDecoding via ``Schedule.split_reduce(..., parts=P)``
    lowered automatically into a 2-launch ``LaunchPlan``;
  - CPU threaded streaming (``two_slots``, ``cpu``).
* **Act 3 — Live proof ledger & bug catching before launch.** Every derivation
  step carries a verified ``lanky`` obligation (including ``AttentionLemmaLibrary``
  lemmas ``merged_parts`` and ``sink_merge``), and the intentionally buggy
  ``one_slot()`` schedule is refused statically with a concrete read/write
  witness before any kernel compiles or launches.
* **Act 4 — Static cost-model inspection.** ``loopty.perf.tools.inspect`` reports
  occupancy, register pressure, ``__local`` SRAM with bank-conflict padding,
  coalescing, barriers, and verifies zero high-severity ``PerformanceWarning``s
  on the flagship GPU schedule.
* **Act 5 — Cost-model-guided verified autotuning.** ``loopty.perf.tools.tune``
  (with ``use_cost_model=True``) ranks, verifies, and benchmarks candidate tile
  schedules with no dependency on legacy benchmark helpers.

Run this file::

    python examples/attention.py                  # full 5-act showcase (CPU/OpenCL)
    python examples/attention.py --device gpu     # prefer GPU OpenCL device
    python examples/attention.py --quick          # fast smoke run
    lanky check examples/attention.py             # live proof ledger
    loopty run examples/attention.py              # compile & compare every kernel
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from loopty import (
    Arr,
    Fin,
    IllegalCast,
    Schedule,
    Scratch,
    Where,
    kernel,
    launch_plan,
    reduce_sum,
    running_max,
)
from loopty.math import exp

#: What the kernels compute in: single precision, as attention runs in practice.
#: Write ``Real`` here for double precision.
Number = np.float32

#: Query heads per key and value head: head h reads the keys and values of h // GROUP.
GROUP = 2

#: How many keys a row of the sliding window sees: i - WINDOW < j <= i.
WINDOW = 6

#: Keys per block of the streaming loop.
BLOCK = 4


# {{{ Act 1: attention, as the math says it (8 lines per kernel)


@kernel
def dense(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    sink: Arr[Fin[GROUP * nkv], Number],
    scale: Number,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[n], Number],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
):
    """Every query sees every key."""
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def causal(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    sink: Arr[Fin[GROUP * nkv], Number],
    scale: Number,
    s: Scratch[
        Where[b : Fin[nb], h : Fin[GROUP * nkv], i : Fin[n], j : Fin[n], j <= i],
        Number,
    ],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
):
    """A query sees the keys up to its own position."""
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def sliding_window(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], Number],
    sink: Arr[Fin[GROUP * nkv], Number],
    scale: Number,
    s: Scratch[
        Where[
            b : Fin[nb],
            h : Fin[GROUP * nkv],
            i : Fin[n],
            j : Fin[n],
            i - WINDOW < j,
            j <= i,
        ],
        Number,
    ],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], Number],
):
    """A query sees the last WINDOW keys up to its own position, as gpt-oss's
    window layers do."""
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def decode(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[d], Number],
    k: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], Number],
    v: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], Number],
    sink: Arr[Fin[GROUP * nkv], Number],
    scale: Number,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[nk], Number],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[d], Number],
):
    """Autoregressive decode attention: ``nq`` queries against ``nk`` KV tokens."""
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


# }}}


# {{{ Act 2: FlashAttention's loop, 2D GPU FA2, and Split-K FlashDecoding derived


def streaming(attention) -> Schedule:
    """The keys a block at a time, from the sink: FlashAttention's loop, derived."""
    return (
        Schedule(attention, target="c")
        .split(attention.o.j, BLOCK)
        .running(attention.o.j.outer, keep=("O", "l"))
        .offset(attention.s, by=running_max, keep="m")
    )


#: The sliding window, computed by the streaming loop.
streamed = streaming(sliding_window)


def in_two_slots(schedule: Schedule) -> Schedule:
    """Each row's scores beside its walk, one row per head, and each head's state in
    two slots: the block before, and the block being added."""
    return (
        schedule.fuse(sliding_window.s.i, sliding_window.o.i)
        .contract(sliding_window.s, lambda b, h, i, j: (h, j % WINDOW))
        .contract(streamed.m, lambda b, h, i, t: (h, t % 2))
        .contract(streamed.l, lambda b, h, i, t: (h, t % 2))
        .contract(streamed.O, lambda b, h, i, t, e: (h, t % 2, e))
    )


two_slots = in_two_slots(streamed)


def one_slot() -> Schedule:
    """Each head's offset in one slot: refused, with the read that sees it
    overwritten."""
    return streamed.contract(streamed.m, lambda b, h, i, t: h)


#: The heads on the host's threads, built for the host's instruction set.
#: (No vector lanes on the score loop: loopy refuses simd(sliding_window.s.j),
#: since the row of scores it would copy per lane is read after the loop.)
cpu = two_slots.parallel(sliding_window.o.h).with_host_isa()

#: Query rows per tile, the sizes the tuner tries.
TILES = (2, 4, 8)


def tiles_of(rows: int):
    """FlashAttention's tile: ``rows`` query rows walk the key blocks together.

    For each tile of rows, each block of keys, each row of the tile: a block
    is read once per tile, not once per row. Each row of a tile keeps its
    state in two slots of its own, ``(h, i % rows, t % 2)``.
    """

    def recipe(schedule: Schedule) -> Schedule:
        return (
            schedule.split(sliding_window.o.i, rows)
            .interchange(sliding_window.o.j.outer, sliding_window.o.i.inner)
            .contract(streamed.m, lambda b, h, i, t: (h, i % rows, t % 2))
            .contract(streamed.l, lambda b, h, i, t: (h, i % rows, t % 2))
            .contract(streamed.O, lambda b, h, i, t, e: (h, i % rows, t % 2, e))
        )

    return recipe


def _has_row_dependent_j(attention) -> bool:
    """Return True if ``attention``'s score domain couples ``j`` bounds to ``i``."""
    import re

    term = attention.term
    for stmt in term.stmts:
        if stmt.assignee.array == "s":
            dom = str(stmt.domain)
            if ":" not in dom:
                continue
            body = dom.split(":", 1)[1].rstrip("} ")
            # Banded/causal masks mention both `i` and `j` in a single constraint.
            for part in body.split(" and "):
                if re.search(r"\bi\b", part) and re.search(r"\bj\b", part):
                    return True
    return False


def cpu_fast_schedule(
    attention=dense,
    *,
    B_r: int = 4,
    B_c: int = 32,
    unroll_r: bool = False,
    parallel_rows: bool = True,
    exactness: str = "reassoc",
) -> Schedule:
    """Derive a fused L1-contracted, OpenMP + SIMD CPU attention schedule.

    Works uniformly for both ``dense`` and ``sliding_window`` (``gpt-oss``):
    expands the ``P * v`` reduction over ``e`` so ``j`` is outer and ``e`` is
    unit-stride SIMD, fuses ``s.j.outer`` with ``o.j.outer`` so ``s`` and ``P``
    stay inside L1 cache, and emits ``#pragma omp simd`` (plus
    ``reduction(+:...)``) on all four inner ``e`` loops with native host ISA
    flags.

    For rectangular (dense) attention with ``B_r > 1``, applies multi-row
    blocking (``split(o.i, B_r)`` + ``interchange(o.j.outer, o.i.inner)``) so
    streamed ``K``/``V`` tiles are reused ``B_r`` times across query rows;
    when ``parallel_rows=True`` it parallelizes across ``o.i.outer`` with
    thread-private scratchpads so high-core CPUs scale beyond ``n_heads``.
    """
    use_br = B_r > 1 and not _has_row_dependent_j(attention)
    st = (
        Schedule(attention, target="c")
        .split(attention.o.j, B_c)
        .running(attention.o.j.outer, keep=("O", "l"))
        .offset(
            attention.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
    )
    st = st.expand_reduction(st.O, over=attention.o.e)
    st = (
        st.fuse(attention.s.i, attention.o.i)
        .split(attention.s.j, B_c)
        .fuse(attention.s.j.outer, attention.o.j.outer)
        .split(st.P.j, B_c)
    )
    if use_br:
        st = st.split(attention.o.i, B_r).interchange(
            attention.o.j.outer, attention.o.i.inner
        )
        if parallel_rows:
            st = (
                st.contract(
                    attention.s,
                    lambda b, h, i, j: (i % B_r, j % B_c),
                    memory="private",
                )
                .contract(
                    st.P,
                    lambda b, h, i, j: (i % B_r, j % B_c),
                    memory="private",
                )
                .contract(st.alpha, lambda b, h, i, t: i % B_r, memory="private")
                .contract(
                    st.m, lambda b, h, i, t: (i % B_r, t % 2), memory="private"
                )
                .contract(
                    st.l, lambda b, h, i, t: (i % B_r, t % 2), memory="private"
                )
                .contract(
                    st.O,
                    lambda b, h, i, t, e: (i % B_r, t % 2, e),
                    memory="private",
                )
                .parallel(attention.o.i.outer)
            )
        else:
            st = (
                st.contract(
                    attention.s, lambda b, h, i, j: (h, i % B_r, j % B_c)
                )
                .contract(st.P, lambda b, h, i, j: (h, i % B_r, j % B_c))
                .contract(st.alpha, lambda b, h, i, t: (h, i % B_r))
                .contract(st.m, lambda b, h, i, t: (h, i % B_r, t % 2))
                .contract(st.l, lambda b, h, i, t: (h, i % B_r, t % 2))
                .contract(st.O, lambda b, h, i, t, e: (h, i % B_r, t % 2, e))
                .parallel(attention.o.h)
            )
    else:
        st = (
            st.contract(attention.s, lambda b, h, i, j: (h, j % B_c))
            .contract(st.P, lambda b, h, i, j: (h, j % B_c))
            .contract(st.alpha, lambda b, h, i, t: h)
            .contract(st.m, lambda b, h, i, t: (h, t % 2))
            .contract(st.l, lambda b, h, i, t: (h, t % 2))
            .contract(st.O, lambda b, h, i, t, e: (h, t % 2, e))
            .parallel(attention.o.h)
        )
    st = (
        st.simd(attention.s.e)
        .simd(st.loops.e_acc)
        .simd(st.loops.e_zero)
        .simd(attention.o.e)
        .with_host_isa()
    )
    if use_br and unroll_r and B_r <= 8:
        st = st.tag({attention.o.i.inner: "unr"})
    if exactness == "approx":
        st = st.realize(attention.o, exactness="approx")
    return st


def flash_attention_2_gpu(
    attention=dense,
    *,
    B_r: int = 6,
    B_c: int = 6,
    d: int = 6,
    R_r: int = 1,
    R_d: int = 1,
    unroll: bool = False,
    cache_k: bool = True,
    cache_v: bool = False,
    alias_sp: bool = False,
    pad: tuple[int, int] = (0, 1),
    target: str = "opencl",
    exactness: str = "approx",
) -> Schedule:
    """Derive a 2D cooperative GPU FlashAttention-2 OpenCL/CUDA kernel from 8-line math.

    Maps the unit-stride inner dimension (``e``, ``j.inner``, ``k_loc.e``) onto
    ``l.0`` for 100% coalesced global memory transactions and query rows
    (``i.inner``, ``k_loc.j``) onto ``l.1``. Supports 2D per-thread register
    tiling via ``(R_r, R_d)`` (keeping ``e.inner`` on ``l.0`` and ``e.outer``
    unrolled for 100% warp coalescing and automatic private-memory shrinking)
    on both dense and banded ``sliding_window`` (``gpt-oss``) masks, optional
    inner-loop unrolling (``unroll=True``), bank-conflict-padded
    ``__local``/``__shared__`` SRAM for ``k``/``v``/``s``/``P``, and
    ``exp_as_exp2`` -> ``native_exp2``/``__exp2f``.
    """
    from loopty.stdlib.identities import exp_as_exp2

    if R_r < 1 or B_r % R_r != 0:
        raise ValueError(f"B_r={B_r} must be divisible by R_r={R_r}")
    if R_d < 1 or d % R_d != 0:
        raise ValueError(f"d={d} must be divisible by R_d={R_d}")
    wg_x = d // R_d
    wg_y = B_r // R_r

    base = (
        Schedule(attention, target=target)
        .split(attention.o.j, B_c)
        .running(attention.o.j.outer, keep=("O", "l"))
        .offset(
            attention.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
    )
    s1 = (
        base.rewrite(base.P, by=exp_as_exp2)
        .rewrite(base.alpha, by=exp_as_exp2)
        .assume(attention.n % B_r == 0)
        .assume(attention.n % B_c == 0)
        .assume(attention.d == d)
        .fuse(attention.s.i, attention.o.i)
        .split(attention.s.j, B_c)
        .fuse(attention.s.j.outer, attention.o.j.outer)
        .split(attention.o.i, B_r)
        .interchange(attention.o.j.outer, attention.o.i.inner)
        .split(base.P.j, B_c)
    )
    if cache_k:
        s1 = s1.cache_local(
            attention.k, at=attention.o.j.outer, name="k_loc", pad=pad
        )
    if cache_v:
        s1 = s1.cache_local(
            attention.v, at=attention.o.j.outer, name="v_loc", pad=pad
        )

    tag_map: dict[Any, str] = {
        attention.o.b: "g.2",
        attention.o.h: "g.1",
        attention.o.i.outer: "g.0",
    }
    if R_r > 1:
        s1 = s1.split(attention.o.i.inner, R_r).interchange(
            attention.o.j.outer, attention.o.i.inner.inner
        )
        tag_map[attention.o.i.inner.outer] = "l.1"
    else:
        tag_map[attention.o.i.inner] = "l.1"

    if R_d > 1:
        s1 = s1.split(attention.o.e, wg_x)
        tag_map[attention.o.e.inner] = "l.0"
        tag_map[attention.o.e.outer] = "unr"
    else:
        tag_map[attention.o.e] = "l.0"

    if B_c > wg_x and B_c % wg_x == 0:
        s1 = s1.split(attention.s.j.inner, wg_x).split(base.P.j.inner, wg_x)
        tag_map[attention.s.j.inner.inner] = "l.0"
        tag_map[attention.s.j.inner.outer] = "unr"
        tag_map[base.P.j.inner.inner] = "l.0"
        tag_map[base.P.j.inner.outer] = "unr"
    else:
        tag_map[attention.s.j.inner] = "l.0"
        tag_map[base.P.j.inner] = "l.0"

    if cache_k:
        if B_c > wg_y and B_c % wg_y == 0:
            s1 = s1.split(s1.k_loc.j, wg_y)
            tag_map[s1.k_loc.j.inner] = "l.1"
        else:
            tag_map[s1.k_loc.j] = "l.1"
        if R_d > 1:
            s1 = s1.split(s1.k_loc.e, wg_x)
            tag_map[s1.k_loc.e.inner] = "l.0"
        else:
            tag_map[s1.k_loc.e] = "l.0"
    if cache_v:
        if B_c > wg_y and B_c % wg_y == 0:
            s1 = s1.split(s1.v_loc.j, wg_y)
            tag_map[s1.v_loc.j.inner] = "l.1"
        else:
            tag_map[s1.v_loc.j] = "l.1"
        if R_d > 1:
            s1 = s1.split(s1.v_loc.e, wg_x)
            tag_map[s1.v_loc.e.inner] = "l.0"
        else:
            tag_map[s1.v_loc.e] = "l.0"

    if unroll:
        tag_map[attention.o.j.inner] = "unr"

    s2 = s1.contract(
        attention.s,
        lambda b, h, i, j: (i % B_r, j % B_c),
        memory="local",
        pad=pad,
    ).contract(
        base.P,
        lambda b, h, i, j: (i % B_r, j % B_c),
        memory="local",
        pad=pad,
    )
    if alias_sp:
        s2 = s2.alias_scratchpads(attention.s, base.P)
    s3 = (
        s2.contract(base.m, memory="private")
        .contract(base.l, memory="private")
        .contract(base.alpha, memory="private")
        .contract(base.O, memory="private")
        .tag(tag_map)
    )
    if exactness == "approx":
        s3 = s3.realize(attention.o, exactness="approx")
    return s3


def flash_decoding_splitk(
    attention=decode,
    *,
    B_c: int = 4,
    parts: int = 4,
    d: int = 4,
    warp_coalesced: bool = True,
    gqa_share: bool = True,
    par_j: bool = True,
    group: int = GROUP,
    max_wg: int = 512,
    target: str = "opencl",
    exactness: str = "approx",
):
    """Derive a verified 2-kernel Split-K FlashDecoding ``LaunchPlan``.

    Stage 1 partitions the KV cache into ``parts`` disjoint slices executed in
    parallel across work-groups/blocks (zero global ``s`` or ``P``), writing
    partial ``(O_part, l_part, m_part)``.

    When ``warp_coalesced=True`` and ``d`` is a power of two:
    - Stage 1 maps ``e`` onto ``l.0`` with cooperative
      ``parallel_reduce(s.e, axis=0, width=d)`` (lowering to native CUDA
      ``__shfl_xor_sync`` on ``target="cuda"`` and ``__local`` tree reduction
      on OpenCL) for stride-1 coalesced ``K``/``V`` reads and register ``O``
      accumulators.
    - When ``gqa_share=True`` and ``d * group <= max_wg``, maps all ``group``
      query heads sharing a KV head onto ``l.1`` so ``K``/``V`` are loaded from
      HBM once per KV head group instead of ``group`` times redundantly.
    - When ``par_j=True`` and ``B_c >= 2`` fits within ``max_wg``, maps
      ``s.j.inner`` onto ``l.2`` (or ``l.1`` without GQA sharing) so all
      ``B_c`` tokens in a tile reduce concurrently with one barrier set per
      tile instead of per token.
    - Stage 2 maps ``o.e`` onto ``l.0`` with private ``m_merge`` (100%
      coalesced ``O_part`` reads and ``o`` writes, zero barriers) and merges
      all slices with ``sink[h]`` via ``AttentionLemmaLibrary``.
    """
    use_warp = warp_coalesced and d >= 2 and (d & (d - 1)) == 0
    use_gqa = use_warp and gqa_share and group >= 2 and (d * group <= max_wg)
    gqa_mult = group if use_gqa else 1
    use_par_j = use_warp and par_j and B_c >= 2 and (d * gqa_mult * B_c <= max_wg)
    sr = (
        Schedule(attention, target=target)
        .split(attention.o.j, B_c)
        .running(attention.o.j.outer, keep=("O", "l"))
        .offset(
            attention.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
        .split_reduce(attention.o.j.outer, parts=parts)
    )

    def sched_stage1(ps: Schedule) -> Schedule:
        s1 = (
            ps.assume(attention.d == d)
            .fuse(attention.s.i, ps.m_part.i)
            .split(attention.s.j, B_c)
            .split(attention.s.j.outer, parts)
            .interchange(
                attention.s.j.outer.inner, attention.s.j.outer.outer
            )
            .fuse(attention.s.j.outer.inner, ps.m_part.p)
            .fuse(attention.s.j.outer.outer, ps.m_part.q)
        )
        if use_gqa:
            s1 = s1.split(ps.m_part.h, group).contract(
                attention.s,
                lambda b, h, i, j: (h % group, j % B_c),
                memory="local",
            )
        else:
            s1 = s1.contract(
                attention.s,
                lambda b, h, i, j: j % B_c,
                memory="local" if use_warp else "private",
            )
        s1 = (
            s1.contract(ps.P, lambda b, h, i, j: j % B_c, memory="private")
            .contract(ps.alpha, memory="private")
            .contract(ps.m, memory="private")
            .contract(ps.l, memory="private")
            .contract(ps.O, memory="private")
        )
        if use_warp:
            tags: dict[Any, str] = {
                ps.m_part.p: "g.0",
                ps.m_part.b: "g.2",
                ps.O_part.e: "l.0",
            }
            if use_gqa:
                tags[ps.m_part.h.outer] = "g.1"
                tags[ps.m_part.h.inner] = "l.1"
                if use_par_j:
                    tags[attention.s.j.inner] = "l.2"
            else:
                tags[ps.m_part.h] = "g.1"
                if use_par_j:
                    tags[attention.s.j.inner] = "l.1"
            s1 = s1.parallel_reduce(attention.s.e, axis=0, width=d).tag(tags)
        else:
            s1 = s1.tag(
                {ps.m_part.p: "g.0", ps.m_part.h: "g.1", ps.m_part.b: "g.2"}
            )
        return s1

    def sched_stage2(ps: Schedule) -> Schedule:
        if use_warp:
            s2 = (
                ps.assume(attention.d == d)
                .contract(ps.m_merge, memory="private")
                .tag({ps.o.h: "g.0", ps.o.b: "g.1", ps.o.e: "l.0"})
            )
        else:
            s2 = ps.tag({ps.o.h: "g.0", ps.o.b: "g.1"})
        if exactness == "approx":
            s2 = s2.realize(ps.o, exactness="approx")
        return s2

    plan = launch_plan(sr, schedules=(sched_stage1, sched_stage2))
    return sr, plan


def recommended_splitk_parts(
    *,
    batch: int,
    n_kv_heads: int,
    group: int = 1,
    gqa_tile: int = 1,
    n_kv: int = 65536,
    B_c: int = 8,
    target_ctas: int = 16384,
    max_parts: int = 256,
) -> int:
    """Return a power-of-two Split-K ``parts`` count that keeps Hopper saturated.

    Accounts for GQA head-group packing (``gqa_tile`` query heads per CTA):
    fewer head blocks per batch/KV-head automatically scale ``parts`` up so
    total CTAs stay near ``target_ctas`` while keeping >= 4 ``B_c`` tiles per
    partition.
    """
    if gqa_tile < 1 or group % gqa_tile != 0:
        raise ValueError(
            f"gqa_tile={gqa_tile} must be a positive divisor of group={group}"
        )
    head_blocks = max(1, batch * n_kv_heads * (group // gqa_tile))
    needed = max(4, (target_ctas + head_blocks - 1) // head_blocks)
    # Round up to a power of two for balanced Split-K reductions.
    parts = 1 << (needed - 1).bit_length()
    max_by_nk = max(1, n_kv // max(1, B_c * 4))
    cap = min(max_parts, max_by_nk)
    if cap < 1:
        return 1
    cap_pow2 = 1 << (cap.bit_length() - 1)
    return min(parts, cap_pow2)


def _select_gqa_tile(group: int, d: int, max_wg: int, gqa_tile: int | None) -> int:
    """Select a legal divisor of ``group`` keeping ``d * gqa_tile <= max_wg``."""
    if group < 1:
        raise ValueError(f"group must be >= 1, got {group}")
    if gqa_tile is not None:
        if gqa_tile < 1 or group % gqa_tile != 0:
            raise ValueError(
                f"gqa_tile={gqa_tile} must be a positive divisor of group={group}"
            )
        if d * gqa_tile > max_wg:
            raise ValueError(
                f"d * gqa_tile = {d * gqa_tile} exceeds max_wg={max_wg}"
            )
        return gqa_tile
    best = 1
    for cand in range(2, group + 1):
        if group % cand == 0 and d * cand <= max_wg:
            best = cand
    return best


def flash_decoding_splitk_gen8(
    attention=decode,
    *,
    B_c: int = 8,
    parts: int | None = None,
    d: int = 64,
    vec_width: int = 4,
    k_unroll: int = 4,
    group: int = GROUP,
    gqa_tile: int | None = None,
    max_wg: int = 256,
    batch: int | None = None,
    n_kv_heads: int | None = None,
    n_kv: int | None = None,
    target: str = "cuda",
    exactness: str = "approx",
):
    """Gen-8 Split-K FlashDecoding with 128-bit vector loads & K_UNROLL register tiling.

    Combines CUDA warp-shuffle ``parallel_reduce(s.e, axis=0, width=d)``
    (``__shfl_xor_sync``), bounded GQA head-group KV sharing (``h.inner -> l.1``
    with ``gqa_tile`` dividing ``group`` and ``d * gqa_tile <= max_wg``,
    defaulting ``max_wg=256`` to avoid 512-thread register/barrier cliffs on
    Hopper), multi-token KV register unrolling (``s.j.inner`` split by
    ``k_unroll`` and unrolled), 128-bit ``float4``/``vload4`` vectorized load
    lowering, and vector-unrolled Phase 2 merge (``o.e`` split by ``vec_width``).

    When ``parts`` is ``None``, automatically scales ``parts`` up for GQA
    using :func:`recommended_splitk_parts` (if ``batch``/``n_kv_heads``/``n_kv``
    are supplied) or ``4 * gqa_tile`` otherwise so Hopper stays saturated.
    """
    from loopty.backends.backend import (
        lower_cuda_cp_async,
        lower_vectorized_global_loads,
    )

    if vec_width not in (4, 8) or d % vec_width != 0:
        raise ValueError(f"d={d} must be divisible by vec_width={vec_width}")
    if d < 2 or (d & (d - 1)) != 0:
        raise ValueError(f"d={d} must be a power of two >= 2 for warp reduction")
    eff_gqa_tile = _select_gqa_tile(group, d, max_wg, gqa_tile)
    use_gqa = eff_gqa_tile >= 2
    if parts is None:
        if batch is not None and n_kv_heads is not None and n_kv is not None:
            eff_parts = recommended_splitk_parts(
                batch=batch,
                n_kv_heads=n_kv_heads,
                group=group,
                gqa_tile=eff_gqa_tile,
                n_kv=n_kv,
                B_c=B_c,
            )
        else:
            eff_parts = max(4, 4 * eff_gqa_tile)
    else:
        eff_parts = parts
    unr_j = k_unroll >= 2 and B_c % k_unroll == 0 and B_c >= k_unroll

    sr = (
        Schedule(attention, target=target)
        .split(attention.o.j, B_c)
        .running(attention.o.j.outer, keep=("O", "l"))
        .offset(
            attention.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
        .split_reduce(attention.o.j.outer, parts=eff_parts)
    )

    def sched_stage1(ps: Schedule) -> Schedule:
        s1 = (
            ps.assume(attention.d == d)
            .fuse(attention.s.i, ps.m_part.i)
            .split(attention.s.j, B_c)
            .split(attention.s.j.outer, eff_parts)
            .interchange(
                attention.s.j.outer.inner, attention.s.j.outer.outer
            )
            .fuse(attention.s.j.outer.inner, ps.m_part.p)
            .fuse(attention.s.j.outer.outer, ps.m_part.q)
        )
        if use_gqa:
            s1 = s1.split(ps.m_part.h, eff_gqa_tile).contract(
                attention.s,
                lambda b, h, i, j: (h % eff_gqa_tile, j % B_c),
                memory="local",
            )
        else:
            s1 = s1.contract(
                attention.s,
                lambda b, h, i, j: j % B_c,
                memory="local",
            )
        s1 = (
            s1.contract(ps.P, lambda b, h, i, j: j % B_c, memory="private")
            .contract(ps.alpha, memory="private")
            .contract(ps.m, memory="private")
            .contract(ps.l, memory="private")
            .contract(ps.O, memory="private")
        )
        tags: dict[Any, str] = {
            ps.m_part.p: "g.0",
            ps.m_part.b: "g.2",
            ps.O_part.e: "l.0",
        }
        if use_gqa:
            tags[ps.m_part.h.outer] = "g.1"
            tags[ps.m_part.h.inner] = "l.1"
        else:
            tags[ps.m_part.h] = "g.1"
        if unr_j:
            s1 = s1.split(attention.s.j.inner, k_unroll)
            tags[attention.s.j.inner.inner] = "unr"
        s1 = s1.parallel_reduce(attention.s.e, axis=0, width=d).tag(tags)
        s1 = lower_vectorized_global_loads(s1, width=vec_width, target=target)
        if target == "cuda" or target.startswith("cuda:"):
            s1 = lower_cuda_cp_async(s1, stages=2)
        return s1

    def sched_stage2(ps: Schedule) -> Schedule:
        s2 = (
            ps.assume(attention.d == d)
            .split(ps.o.e, vec_width)
            .contract(ps.m_merge, memory="private")
            .tag(
                {
                    ps.o.h: "g.0",
                    ps.o.b: "g.1",
                    ps.o.e.outer: "l.0",
                    ps.o.e.inner: "unr",
                }
            )
        )
        if exactness == "approx":
            s2 = s2.realize(ps.o, exactness="approx")
        return lower_vectorized_global_loads(s2, width=vec_width, target=target)

    plan = launch_plan(sr, schedules=(sched_stage1, sched_stage2))
    return sr, plan


def flash_attention_2_wmma_cuda(
    attention=dense,
    *,
    B_r: int = 16,
    B_c: int = 16,
    d: int = 64,
    group: int | None = None,
    dtype: str = "float16",
    use_cp_async: bool = True,
    arch: str = "sm_90a",
) -> Schedule:
    """Gen-8 single-kernel fused WMMA FlashAttention-2 CUDA prefill schedule.

    Verifies the streaming + online-softmax derivation obligations on
    ``Schedule(attention, target=f"cuda:{arch}")`` (0 ``REFUTED`` facts), then
    inspects the kernel's ISL score domain (default-deny: ``dense``,
    ``causal: j <= i``, or ``sliding_window: i - W < j <= i``; any other
    ``Where`` predicate raises ``ValueError``) and lowers ``Q @ K^T``
    (16x16x16 WMMA) -> masked online softmax (``exp2f``) -> ``P @ V``
    (16x16x16 WMMA) into one fused CUDA kernel with KV tile skipping, 128-bit
    ``float4`` loads, and guarded ``sm_80+`` ``cp.async.cg.shared.global``
    double-buffered KV staging.
    """
    from loopty.backends.backend import (
        _classify_fused_attention_domain,
        lower_cuda_fused_wmma_stages,
    )

    if B_r != 16 or B_c != 16:
        raise ValueError("WMMA fused attention tile currently requires B_r=16, B_c=16")
    base = Schedule(attention, target=f"cuda:{arch}")
    # Fail fast on unsupported Where masks or GQA group mismatches before
    # running the streaming/online-softmax ISL derivation.
    _classify_fused_attention_domain(base._code.default_entrypoint, group=group)
    verified = (
        base.split(attention.o.j, B_c)
        .running(attention.o.j.outer, keep=("O", "l"))
        .offset(
            attention.s,
            by=running_max,
            keep="m",
            weights="P",
            rescale="alpha",
            dtype=np.float32,
        )
        .assume(attention.n % B_r == 0)
        .assume(attention.n % B_c == 0)
        .assume(attention.d == d)
    )
    return lower_cuda_fused_wmma_stages(
        verified,
        head_dim=d,
        group=group,
        dtype=dtype,
        use_cp_async=use_cp_async,
    )


def flash_attention_gen9_fa2_cuda(
    attention_kernel=dense,
    *,
    b_r: int = 64,
    b_c: int = 64,
    n_warps: int = 4,
    stages: int = 2,
    head_dim: int = 64,
    dtype: str = "float16",
    out_dtype: str = "float32",
    mask: str | None = None,
    window: int | None = None,
    arch: str = "sm_90a",
    compile_now: bool = False,
):
    """Gen-9 multi-warp PTX ``mma.sync`` + ``ldmatrix`` FlashAttention-2 launcher.

    Unconditionally verifies the kernel's ISL domain contract through Loopty's
    TCB gate (supporting ``dense``, ``causal``, and ``sliding_window``; refusing
    unsupported ``Where`` predicates loudly), checks the XOR swizzle layout,
    and returns a :class:`~loopty.backends.cuda.launcher.CompiledCudaKernel`.
    """
    from loopty.backends.cuda.launcher import CompiledCudaKernel
    from loopty.backends.cuda.mma_ptx import emit_fa2_mma_sync_cuda

    emitted = emit_fa2_mma_sync_cuda(
        attention_kernel,
        dtype=dtype,
        out_dtype=out_dtype,
        head_dim=head_dim,
        block_r=b_r,
        block_c=b_c,
        n_warps=n_warps,
        stages=stages,
        mask=mask,
        window=window,
        arch=arch,
    )
    return CompiledCudaKernel(emitted, compile_now=compile_now)


def flash_attention_gen10_fa3_wgmma_cuda(
    attention_kernel=dense,
    *,
    n_consumer_wg: int = 1,
    stages: int = 2,
    head_dim: int = 64,
    dtype: str = "float16",
    out_dtype: str = "float32",
    mask: str | None = None,
    window: int | None = None,
    arch: str = "sm_90a",
    compile_now: bool = False,
):
    """Gen-10 Hopper ``sm_90a`` warp-specialized ``WGMMA`` + ``mbarrier`` FA3 launcher.

    Verifies the circular ``mbarrier`` producer-consumer ring protocol and TCB
    domain contract, emits a ``sm_90a`` ``wgmma.mma_async.m64n64k16`` kernel
    (automatically falling back to Gen-9 FA2 ``mma.sync`` on non-``sm_90a``
    targets), and returns a :class:`~loopty.backends.cuda.launcher.CompiledCudaKernel`.
    """
    from loopty.backends.cuda.launcher import CompiledCudaKernel
    from loopty.backends.cuda.tma_wgmma import emit_fa3_wgmma_cuda

    emitted = emit_fa3_wgmma_cuda(
        attention_kernel,
        dtype=dtype,
        out_dtype=out_dtype,
        head_dim=head_dim,
        n_consumer_wg=n_consumer_wg,
        stages=stages,
        mask=mask,
        window=window,
        arch=arch,
    )
    return CompiledCudaKernel(emitted, compile_now=compile_now)


def flash_decoding_gen9_fp16_gqa_cuda(
    decode_kernel=decode,
    *,
    group_size: int = 4,
    parts: int = 64,
    head_dim: int = 64,
    n_warps: int = 4,
    dtype: str = "float16",
    out_dtype: str = "float32",
    mask: str | None = None,
    window: int | None = None,
    arch: str = "sm_90a",
    compile_now: bool = False,
):
    """Gen-9 FP16/BF16 ``half8`` (128-bit) Split-K + Register-Broadcast GQA launcher.

    Streams each ``K`` and ``V`` token once per KV head group across all
    ``group_size`` query heads held in registers, combines ``parts`` Split-K
    partitions with NaN-safe ``sink[h]`` LogSumExp, and returns a
    :class:`~loopty.backends.cuda.launcher.CompiledCudaKernel`.
    """
    from loopty.backends.cuda.decode_fp16 import emit_decode_fp16_gqa_cuda
    from loopty.backends.cuda.launcher import CompiledCudaKernel

    emitted = emit_decode_fp16_gqa_cuda(
        decode_kernel,
        dtype=dtype,
        out_dtype=out_dtype,
        head_dim=head_dim,
        group_size=group_size,
        n_warps=n_warps,
        mask=mask,
        window=window,
        arch=arch,
    )
    return CompiledCudaKernel(
        emitted, default_n_splits=parts, compile_now=compile_now
    )


def dmma_gen9_multiwarp_cuda(
    gemm_kernel,
    *,
    cta_m: int = 128,
    cta_n: int = 64,
    cta_k: int = 16,
    n_warps: int = 4,
    stages: int = 2,
    trans_b: bool = False,
    batched: bool = False,
    arch: str = "sm_90a",
    compile_now: bool = False,
):
    """Gen-9 multi-warp FP64 ``dmma.sync.m8n8k4`` Tensor-Core GEMM launcher.

    Verifies the dense domain contract via Loopty's TCB gate, emits a
    ``cp.async`` multi-stage ``+2``-padded multi-warp FP64 DMMA kernel, and
    returns a :class:`~loopty.backends.cuda.launcher.CompiledCudaKernel`.
    """
    from loopty.backends.cuda.launcher import CompiledCudaKernel
    from loopty.backends.cuda.mma_ptx import emit_dmma_multiwarp_cuda

    emitted = emit_dmma_multiwarp_cuda(
        gemm_kernel,
        block_m=cta_m,
        block_n=cta_n,
        block_k=cta_k,
        n_warps=n_warps,
        stages=stages,
        trans_b=trans_b,
        batched=batched,
        arch=arch,
    )
    return CompiledCudaKernel(emitted, compile_now=compile_now)


def tune_tiles(
    inputs: Mapping[str, Any] | None = None,
    *,
    tile_sizes: Sequence[int] = TILES,
    warmup: int = 1,
    repeat: int = 3,
    use_cost_model: bool = True,
    use_cache: bool = False,
):
    """Act 5: Cost-model-guided verified autotuning via ``loopty.perf.tools.tune``.

    Ranks candidate tile schedules statically with ``use_cost_model=True``,
    checks every candidate's numerical outputs against the baseline, and
    returns a :class:`~loopty.perf.tools.TuneResult`.
    """
    from loopty.perf.tools import tune

    data = make_inputs() if inputs is None else inputs
    candidates: list[tuple[str, Schedule]] = [
        ("streamed", streamed),
        ("two slots", two_slots),
        *(
            (f"tiles of {rows} rows", tiles_of(rows)(streamed))
            for rows in tile_sizes
        ),
    ]
    return tune(
        None,
        data,
        candidates=candidates,
        warmup=warmup,
        repeat=repeat,
        verify=True,
        rtol=1e-4,
        atol=1e-5,
        use_cost_model=use_cost_model,
        use_cache=use_cache,
    )


# }}}


# {{{ inputs and a float64 reference


def make_inputs(
    mask="sliding_window", nb=1, nkv=2, n=11, d=4, seed=0, dtype=Number, sinks=True
):
    """Random queries, keys and values, a sink per head (or none: -inf), and an
    array for o; the scores s are the kernel's own scratch."""
    del mask  # every mask takes the same inputs
    rng = np.random.default_rng(seed)
    nh = GROUP * nkv
    # drawn either way, so that with and without sinks the queries, keys and
    # values are the same
    sink = rng.normal(size=nh)
    if not sinks:
        sink = np.full(nh, -np.inf)
    return {
        "q": Arr.from_numpy(rng.normal(size=(nb, nh, n, d)).astype(dtype)),
        "k": Arr.from_numpy(rng.normal(size=(nb, nkv, n, d)).astype(dtype)),
        "v": Arr.from_numpy(rng.normal(size=(nb, nkv, n, d)).astype(dtype)),
        "sink": Arr.from_numpy(sink.astype(dtype)),
        "scale": dtype(1 / np.sqrt(d)),
        "o": Arr.zeros((nb, nh, n, d), dtype),
    }


def make_decode_inputs(
    nb=1, nkv=2, nq=1, nk=64, d=4, seed=7, dtype=Number, sinks=True
):
    """Random inputs for autoregressive decode attention (``nq`` queries, ``nk`` KV)."""
    rng = np.random.default_rng(seed)
    nh = GROUP * nkv
    sink = rng.normal(size=nh) if sinks else np.full(nh, -np.inf)
    return {
        "q": Arr.from_numpy(rng.normal(size=(nb, nh, nq, d)).astype(dtype)),
        "k": Arr.from_numpy(rng.normal(size=(nb, nkv, nk, d)).astype(dtype)),
        "v": Arr.from_numpy(rng.normal(size=(nb, nkv, nk, d)).astype(dtype)),
        "sink": Arr.from_numpy(sink.astype(dtype)),
        "scale": dtype(1 / np.sqrt(d)),
        "o": Arr.zeros((nb, nh, nq, d), dtype),
    }


def example_inputs() -> dict:
    """The inputs ``loopty run`` gives each kernel of the file."""
    return {
        **{mask: make_inputs(mask) for mask in ("dense", "causal", "sliding_window")},
        "decode": make_decode_inputs(nk=16),
    }


def reference(data: dict, mask: str) -> np.ndarray:
    """Attention in float64 with numpy, the mask as a boolean matrix, the sink a
    column."""
    q, k, v = (np.asarray(data[name].numpy(), dtype=np.float64) for name in "qkv")
    sink = np.asarray(data["sink"].numpy(), dtype=np.float64)
    scale = float(data["scale"])
    nq, nk = q.shape[2], k.shape[2]
    i, j = np.indices((nq, nk))
    seen = {
        "dense": j >= 0,
        "decode": j >= 0,
        "causal": j <= i,
        "sliding_window": (j <= i) & (i - WINDOW < j),
    }[mask]
    k, v = np.repeat(k, GROUP, axis=1), np.repeat(v, GROUP, axis=1)
    scores = np.where(seen, scale * np.einsum("bhie,bhje->bhij", q, k), -np.inf)
    top = np.maximum(scores.max(axis=-1), sink[None, :, None])
    weights = np.exp(scores - top[..., None])
    total = np.exp(sink[None, :, None] - top) + weights.sum(axis=-1)
    return np.einsum("bhij,bhje->bhie", weights, v) / total[..., None]


def tolerance(data: dict) -> float:
    """How far a single-precision run may be from the float64 reference: a count."""
    q, k, v = (np.asarray(data[name].numpy(), dtype=np.float64) for name in "qkv")
    nk, d = k.shape[2], q.shape[3]
    k = np.repeat(k, GROUP, axis=1)
    products = np.einsum("bhie,bhje->bhij", np.abs(q), np.abs(k))
    largest_score = float(data["scale"]) * products.max()
    u = 2.0**-24
    return 2 * (2 * (d + 1) * largest_score + 2 * nk + 8) * u * np.abs(v).max()


# }}}


# {{{ 5-act CLI showcase


def _select_opencl_queue(prefer: str = "cpu"):
    """Pick an OpenCL CommandQueue (preferring GPU or PoCL CPU), or ``None``."""
    try:
        import pyopencl as cl
    except ImportError:
        return None
    try:
        platforms = cl.get_platforms()
    except cl.LogicError:
        return None
    devices = [dev for plat in platforms for dev in plat.get_devices()]
    if not devices:
        return None
    if prefer == "gpu":
        gpus = [d for d in devices if d.type & cl.device_type.GPU]
        chosen = gpus[0] if gpus else devices[0]
    else:
        cpus = [d for d in devices if d.type & cl.device_type.CPU]
        chosen = cpus[0] if cpus else devices[0]
    return cl.CommandQueue(cl.Context([chosen]))


def _to_device(queue, data: dict) -> dict:
    import pyopencl.array as cl_array

    return {
        name: (cl_array.to_device(queue, val.numpy()) if isinstance(val, Arr) else val)
        for name, val in data.items()
    }


def _ledger_summary(schedule: Schedule) -> tuple[Counter[str], list[str], int]:
    facts = schedule.facts()
    counts = Counter(f.status.value for f in facts)
    cited = sorted(
        {dep for f in facts for dep in f.rests_on if "loopty.stdlib.attention" in dep}
    )
    refuted = counts.get("refuted", 0)
    return counts, cited, refuted


def main(argv: Sequence[str] | None = None) -> int:
    """Run the 5-act FlashAttention-2 & Split-K FlashDecoding showcase."""
    from loopty.backends.executor import LoopyExecutor, differences
    from loopty.perf.tools import inspect

    parser = argparse.ArgumentParser(
        description="Loopty 5-act FlashAttention-2 & Split-K FlashDecoding showcase."
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Preferred OpenCL device class for GPU verification (default: cpu).",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use compact shapes and fewer timing repeats for fast smoke runs.",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    ok = True

    # ---- Act 1: The Math (8 lines of textbook attention) --------------------
    print("=" * 72)
    print("ACT 1 — 8 Lines of Textbook Attention (dense/causal/window/decode)")
    print("=" * 72)
    print(f"float32 unit roundoff: {2.0**-24:.1e} (GQA GROUP={GROUP}, WIN={WINDOW})")
    for mask in ("dense", "causal", "sliding_window"):
        for sinks in (True, False):
            data = make_inputs(mask, n=8 if args.quick else 11, sinks=sinks)
            globals()[mask](**data)
            worst = float(np.abs(data["o"].numpy() - reference(data, mask)).max())
            which = "with" if sinks else "no"
            print(f"  {mask:14} {which:4} sinks: max abs err vs float64 = {worst:.1e}")
            ok = ok and worst <= tolerance(data)
    dec_data = make_decode_inputs(nk=16 if args.quick else 32, d=4)
    decode(**dec_data)
    dec_err = float(np.abs(dec_data["o"].numpy() - reference(dec_data, "decode")).max())
    print(f"  {'decode':14} with sinks: max abs err vs float64 = {dec_err:.1e}")
    ok = ok and dec_err <= tolerance(dec_data)
    print()

    # ---- Act 2: Zero-C Scheduled Derivation ---------------------------------
    print("=" * 72)
    print("ACT 2 — Purely Scheduled Derivation (Zero Hand-Written OpenCL/CUDA C)")
    print("=" * 72)
    print("Derived streaming loop (sliding_window):")
    print(streamed.listing())
    print()

    queue = _select_opencl_queue(args.device)
    fa2_gpu = flash_attention_2_gpu(dense, B_r=8, B_c=4, d=4, cache_k=True)
    sr_dec, splitk_plan = flash_decoding_splitk(decode, B_c=4, parts=4, d=4)
    print(
        f"Derived 2D GPU FlashAttention-2: {len(fa2_gpu.history)} schedule steps, "
        f"buildable={fa2_gpu.buildable[0]}"
    )
    print(
        f"Derived Split-K FlashDecoding:   {len(splitk_plan.launches)} kernel launches "
        f"({', '.join(lp.name for lp in splitk_plan.launches)})"
    )
    if queue is not None:
        dev_kind = "GPU" if args.device == "gpu" else "OpenCL"
        print(f"Executing derived GPU kernels on {dev_kind} device...")
        fa2_data = make_inputs("dense", nb=1, nkv=2, n=16, d=4, seed=3)
        fa2_dev = _to_device(queue, fa2_data)
        fa2_gpu.compiled(queue)(**fa2_dev)
        fa2_err = float(
            np.abs(fa2_dev["o"].get() - reference(fa2_data, "dense")).max()
        )
        print(f"  2D GPU FA2 (k_loc padded + native_exp2): max abs err = {fa2_err:.2e}")
        ok = ok and fa2_err < 1e-4

        sk_data = make_decode_inputs(nb=1, nkv=2, nq=1, nk=64, d=4, seed=7)
        sk_dev = _to_device(queue, sk_data)
        splitk_plan.compiled(queue)(**sk_dev)
        sk_err = float(
            np.abs(sk_dev["o"].get() - reference(sk_data, "decode")).max()
        )
        print(f"  Split-K FlashDecoding (2 kernels, P=4):  max abs err = {sk_err:.2e}")
        ok = ok and sk_err < 1e-4
    else:
        print("  (No OpenCL runtime available; verified codegen & C execution.)")
        for schedule in (streamed, two_slots, cpu):
            fact = LoopyExecutor().differential(sliding_window, schedule, make_inputs())
            for line in differences(fact):
                print(f"  {line}")
            ok = ok and fact.status.value == "tested"
    print()

    # ---- Act 3: Live Proof Ledger & Bug Catching Before Launch --------------
    print("=" * 72)
    print("ACT 3 — Live lanky Proof Ledger & Static Bug Witness Before Launch")
    print("=" * 72)
    fa2_counts, _, fa2_refuted = _ledger_summary(fa2_gpu)
    sk_counts, sk_cited, sk_refuted = _ledger_summary(sr_dec)
    print(f"  2D GPU FA2 ledger:       {dict(fa2_counts)} (refuted={fa2_refuted})")
    print(f"  Split-K Decode ledger:   {dict(sk_counts)} (refuted={sk_refuted})")
    print(f"  AttentionLemmaLibrary:   {sk_cited}")
    ok = ok and fa2_refuted == 0 and sk_refuted == 0 and bool(sk_cited)

    print("  Testing intentionally buggy one_slot() schedule...")
    try:
        one_slot()
    except IllegalCast as exc:
        first_line = str(exc).splitlines()[0]
        print(f"  CAUGHT BEFORE LAUNCH: {first_line}")
    else:
        print("  ERROR: buggy one_slot() was not refused!")
        ok = False
    print()

    # ---- Act 4: Static Cost-Model Inspection --------------------------------
    print("=" * 72)
    print("ACT 4 — loopty.perf.tools.inspect Static Cost-Model Summary")
    print("=" * 72)
    report = inspect(fa2_gpu)
    cm = report.cost_model
    print(
        f"  Static memory: __local={report.local_mem_bytes} B (bank-conflict padded), "
        f"__private={report.private_mem_bytes} B, barriers={report.barrier_count}"
    )
    if cm is not None:
        high_warnings = [w for w in cm.warnings if w.severity == "high"]
        occ_str = (
            f"{cm.estimated_occupancy_pct:.1f}%"
            if cm.estimated_occupancy_pct is not None
            else "n/a"
        )
        print(
            f"  Cost model ({cm.device.name}): wg={cm.wg_size}, "
            f"occupancy={occ_str}, "
            f"est_regs={cm.estimated_registers_per_item}/item, score={cm.score:.1f}"
        )
        print(
            f"  Coalescing: reads={cm.coalesced_global_reads} coalesced / "
            f"{cm.strided_global_reads} strided, "
            f"writes={cm.coalesced_global_writes} coalesced / "
            f"{cm.strided_global_writes} strided"
        )
        print(f"  High-severity PerformanceWarnings: {len(high_warnings)}")
        ok = ok and len(high_warnings) == 0
    print()

    # ---- Act 5: Cost-Model-Guided Verified Autotuning -----------------------
    print("=" * 72)
    print(
        "ACT 5 — loopty.perf.tools.tune(..., use_cost_model=True) "
        "Verified Autotuning"
    )
    print("=" * 72)
    tile_choices = (2, 4) if args.quick else TILES
    tune_res = tune_tiles(
        make_inputs(n=12 if args.quick else 16),
        tile_sizes=tile_choices,
        warmup=1,
        repeat=1 if args.quick else 3,
        use_cost_model=True,
    )
    best_name = tune_res.best_params.get("label", str(tune_res.best_params))
    best_ms = f"{tune_res.best_ms:.3f} ms" if tune_res.best_ms is not None else "n/a"
    print(f"  Best verified schedule: {best_name} ({best_ms})")
    for cand in tune_res.entries:
        lbl = str(cand.params.get("label", cand.params))
        ms = f"{cand.median_ms:.3f} ms" if cand.median_ms is not None else "n/a"
        print(f"    - {lbl:18}: status={cand.status:8} median={ms}")
    ok = ok and tune_res.best_schedule is not None

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
