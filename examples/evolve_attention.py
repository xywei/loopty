"""Verified evolutionary schedule optimizer for Loopty FlashAttention-2 & Split-K.

Explores candidate schedules across ``Gen 0 -> Gen N`` for four attention
regimes:

* ``fp32_prefill``  — 2D cooperative GPU FlashAttention-2 on dense FP32 prefill
* ``gpt_oss_fused`` — Fused sliding-window GQA + per-head ``sink[h]`` FA2
* ``splitk_decode`` — 2-kernel Split-K FlashDecoding (``Schedule.split_reduce``)
* ``cpu_streaming`` — Host C threaded tiled streaming attention

Every candidate MUST pass four strict gates before timing:
1. ``isl`` + ``lanky`` static verification (buildable, 0 ``REFUTED`` facts).
2. ``loopty.perf.tools.rank_schedules`` cost-model pre-filtering.
3. ``loopty.perf.tools.check_against_native`` numerical parity check.
4. Warm median wall-clock timing on the target device.

Saves the best verified schedule per regime (genes, cost-model summary, proof
ledger counts, parity error, timing, and generation trace) to JSON.

Usage::

    python examples/evolve_attention.py --device cpu --quick --out-json evolved.json
    python examples/evolve_attention.py --device gpu --generations 5 --out-json out.json
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import statistics
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from loopty import (
    Arr,
    Fin,
    IllegalCast,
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
from loopty.perf.tools import (
    PerformanceWarning,
    check_against_native,
    inspect,
    rank_schedules,
)
from loopty.stdlib.identities import exp_as_exp2

GROUP = 2
WINDOW = 6
ALL_REGIMES = ("fp32_prefill", "gpt_oss_fused", "splitk_decode", "cpu_streaming")


# {{{ Textbook attention specifications (8 lines each)


@kernel
def dense_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    sink: Arr[Fin[GROUP * nkv], np.float32],
    scale: np.float32,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[n], np.float32],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def gpt_oss_window_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[n], Fin[d], np.float32],
    sink: Arr[Fin[GROUP * nkv], np.float32],
    scale: np.float32,
    s: Scratch[
        Where[
            b : Fin[nb],
            h : Fin[GROUP * nkv],
            i : Fin[n],
            j : Fin[n],
            i - WINDOW < j,
            j <= i,
        ],
        np.float32,
    ],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[n], Fin[d], np.float32],
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


@kernel
def decode_attn(
    q: Arr[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[d], np.float32],
    k: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],
    v: Arr[Fin[nb], Fin[nkv], Fin[nk], Fin[d], np.float32],
    sink: Arr[Fin[GROUP * nkv], np.float32],
    scale: np.float32,
    s: Scratch[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[nk], np.float32],
    o: Arr[Fin[nb], Fin[GROUP * nkv], Fin[nq], Fin[d], np.float32],
):
    for b, h, i, j in s.dom:
        s[b, h, i, j] = scale * reduce_sum(
            q[b, h, i, e] * k[b, h // GROUP, j, e] for e in q.dom[b, h, i]
        )
    for b, h, i, e in o.dom:
        o[b, h, i, e] = reduce_sum(
            exp(s[b, h, i, j]) * v[b, h // GROUP, j, e] for j in s.dom[b, h, i]
        ) / (exp(sink[h]) + reduce_sum(exp(s[b, h, i, j]) for j in s.dom[b, h, i]))


# }}}


# {{{ Genome definition and schedule builders


@dataclass(frozen=True)
class ScheduleGenome:
    """Discrete schedule configuration explored by the evolutionary optimizer."""

    regime: str
    B_r: int
    B_c: int
    split_k: int = 1
    pad: tuple[int, int] = (0, 1)
    vectorize: bool = False
    unroll: bool = False
    exactness: str = "approx"
    cache_local: str = "none"  # "none", "k", "kv"
    alias_sp: bool = False
    R_r: int = 1
    R_d: int = 1
    warp_coalesced: bool = True
    gqa_share: bool = True
    par_j: bool = True

    def key(self) -> tuple[Any, ...]:
        return (
            self.regime,
            self.B_r,
            self.B_c,
            self.split_k,
            self.pad,
            self.vectorize,
            self.unroll,
            self.exactness,
            self.cache_local,
            self.alias_sp,
            self.R_r,
            self.R_d,
            self.warp_coalesced,
            self.gqa_share,
            self.par_j,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "regime": self.regime,
            "B_r": self.B_r,
            "B_c": self.B_c,
            "split_k": self.split_k,
            "pad": list(self.pad),
            "vectorize": self.vectorize,
            "unroll": self.unroll,
            "exactness": self.exactness,
            "cache_local": self.cache_local,
            "alias_sp": self.alias_sp,
            "R_r": self.R_r,
            "R_d": self.R_d,
            "warp_coalesced": self.warp_coalesced,
            "gqa_share": self.gqa_share,
            "par_j": self.par_j,
        }


def _opencl_queue(prefer: str = "cpu"):
    try:
        import pyopencl as cl
    except ImportError:
        return None
    try:
        platforms = cl.get_platforms()
    except cl.LogicError:
        return None
    devices = [d for p in platforms for d in p.get_devices()]
    if not devices:
        return None
    if prefer == "gpu":
        gpus = [d for d in devices if d.type & cl.device_type.GPU]
        chosen = gpus[0] if gpus else devices[0]
    else:
        cpus = [d for d in devices if d.type & cl.device_type.CPU]
        chosen = cpus[0] if cpus else devices[0]
    return cl.CommandQueue(cl.Context([chosen]))


def _neutral_device_label(queue: Any, requested: str) -> str:
    """Return a neutral, hostname-free device class label."""
    if queue is None:
        return "host-c-cpu"
    try:
        import pyopencl as cl

        dtype = queue.device.type
        if dtype & cl.device_type.GPU:
            return "opencl-gpu"
        if dtype & cl.device_type.CPU:
            return "opencl-cpu"
    except Exception:  # noqa: BLE001
        pass
    return f"opencl-{requested}"


def _make_regime_inputs(regime: str, *, quick: bool, d: int = 4) -> dict[str, Any]:
    rng = np.random.default_rng(42)
    nb = 1
    nkv = 2
    nh = GROUP * nkv
    if regime == "splitk_decode":
        nq = 1
        nk = 32 if quick else 128
        return {
            "q": Arr.from_numpy(rng.normal(size=(nb, nh, nq, d)).astype(np.float32)),
            "k": Arr.from_numpy(rng.normal(size=(nb, nkv, nk, d)).astype(np.float32)),
            "v": Arr.from_numpy(rng.normal(size=(nb, nkv, nk, d)).astype(np.float32)),
            "sink": Arr.from_numpy(rng.normal(size=nh).astype(np.float32)),
            "scale": np.float32(1.0 / np.sqrt(d)),
            "o": Arr.zeros((nb, nh, nq, d), np.float32),
        }
    n = 12 if quick else 24
    return {
        "q": Arr.from_numpy(rng.normal(size=(nb, nh, n, d)).astype(np.float32)),
        "k": Arr.from_numpy(rng.normal(size=(nb, nkv, n, d)).astype(np.float32)),
        "v": Arr.from_numpy(rng.normal(size=(nb, nkv, n, d)).astype(np.float32)),
        "sink": Arr.from_numpy(rng.normal(size=nh).astype(np.float32)),
        "scale": np.float32(1.0 / np.sqrt(d)),
        "o": Arr.zeros((nb, nh, n, d), np.float32),
    }


def build_schedule(
    genome: ScheduleGenome, *, d: int = 4, target: str = "opencl"
) -> tuple[Schedule, Any | None]:
    """Build ``(schedule, launch_plan_or_None)`` from ``genome``.

    Raises ``IllegalCast`` / ``IllegalStreaming`` / ``ValueError`` when a
    genome represents an invalid or unsupported schedule so the verifier rejects
    it cleanly before compilation.
    """
    if genome.regime == "cpu_streaming":
        fn = gpt_oss_window_attn
        if genome.vectorize:
            base = (
                Schedule(fn, target="c")
                .split(fn.o.j, genome.B_c)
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
            base = base.expand_reduction(base.O, over=fn.o.e)
            sched = (
                base.fuse(fn.s.i, fn.o.i)
                .split(fn.s.j, genome.B_c)
                .fuse(fn.s.j.outer, fn.o.j.outer)
                .split(base.P.j, genome.B_c)
                .contract(fn.s, lambda b, h, i, j: (h, j % genome.B_c))
                .contract(base.P, lambda b, h, i, j: (h, j % genome.B_c))
                .contract(base.alpha, lambda b, h, i, t: h)
                .contract(base.m, lambda b, h, i, t: (h, t % 2))
                .contract(base.l, lambda b, h, i, t: (h, t % 2))
                .contract(base.O, lambda b, h, i, t, e: (h, t % 2, e))
                .parallel(fn.o.h)
                .simd(fn.s.e)
                .simd(base.loops.e_acc)
                .simd(base.loops.e_zero)
                .simd(fn.o.e)
                .with_host_isa()
            )
        else:
            base = (
                Schedule(fn, target="c")
                .split(fn.o.j, genome.B_c)
                .running(fn.o.j.outer, keep=("O", "l"))
                .offset(fn.s, by=running_max, keep="m")
            )
            if genome.B_r <= 1:
                sched = (
                    base.fuse(fn.s.i, fn.o.i)
                    .contract(fn.s, lambda b, h, i, j: (h, j % WINDOW))
                    .contract(base.m, lambda b, h, i, t: (h, t % 2))
                    .contract(base.l, lambda b, h, i, t: (h, t % 2))
                    .contract(base.O, lambda b, h, i, t, e: (h, t % 2, e))
                )
            else:
                rows = genome.B_r
                sched = (
                    base.split(fn.o.i, rows)
                    .interchange(fn.o.j.outer, fn.o.i.inner)
                    .contract(base.m, lambda b, h, i, t: (h, i % rows, t % 2))
                    .contract(base.l, lambda b, h, i, t: (h, i % rows, t % 2))
                    .contract(base.O, lambda b, h, i, t, e: (h, i % rows, t % 2, e))
                )
            sched = sched.parallel(fn.o.h).with_host_isa()
            if genome.unroll:
                sched = sched.tag({fn.o.e: "unr"})
        if genome.exactness == "approx":
            sched = sched.realize(fn.o, exactness="approx")
        return sched, None

    if genome.regime == "splitk_decode":
        fn = decode_attn
        parts = max(1, genome.split_k)
        is_gpu_target = (
            target == "opencl" or target == "cuda" or target.startswith("cuda:")
        )
        use_warp = genome.warp_coalesced and d >= 2 and (d & (d - 1)) == 0
        use_gqa = use_warp and genome.gqa_share and GROUP >= 2 and (d * GROUP <= 512)
        gqa_mult = GROUP if use_gqa else 1
        use_par_j = (
            use_warp
            and genome.par_j
            and genome.B_c >= 2
            and (d * gqa_mult * genome.B_c <= 512)
        )
        sr = (
            Schedule(fn, target=target)
            .split(fn.o.j, genome.B_c)
            .running(fn.o.j.outer, keep=("O", "l"))
            .offset(
                fn.s,
                by=running_max,
                keep="m",
                weights="P",
                rescale="alpha",
                dtype=np.float32,
            )
            .split_reduce(fn.o.j.outer, parts=parts)
        )
        if not is_gpu_target:
            return sr, None

        def sched_s1(ps: Schedule) -> Schedule:
            s1 = (
                ps.assume(fn.d == d)
                .fuse(fn.s.i, ps.m_part.i)
                .split(fn.s.j, genome.B_c)
                .split(fn.s.j.outer, parts)
                .interchange(fn.s.j.outer.inner, fn.s.j.outer.outer)
                .fuse(fn.s.j.outer.inner, ps.m_part.p)
                .fuse(fn.s.j.outer.outer, ps.m_part.q)
            )
            if use_gqa:
                s1 = s1.split(ps.m_part.h, GROUP).contract(
                    fn.s,
                    lambda b, h, i, j: (h % GROUP, j % genome.B_c),
                    memory="local",
                )
            else:
                s1 = s1.contract(
                    fn.s,
                    lambda b, h, i, j: j % genome.B_c,
                    memory="local" if use_warp else "private",
                )
            s1 = (
                s1.contract(
                    ps.P, lambda b, h, i, j: j % genome.B_c, memory="private"
                )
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
                        tags[fn.s.j.inner] = "l.2"
                else:
                    tags[ps.m_part.h] = "g.1"
                    if use_par_j:
                        tags[fn.s.j.inner] = "l.1"
                s1 = s1.parallel_reduce(fn.s.e, axis=0, width=d).tag(tags)
            else:
                s1 = s1.tag(
                    {ps.m_part.p: "g.0", ps.m_part.h: "g.1", ps.m_part.b: "g.2"}
                )
            if genome.unroll and not use_par_j:
                s1 = s1.tag({fn.s.j.inner: "unr"})
            return s1

        def sched_s2(ps: Schedule) -> Schedule:
            if use_warp:
                s2 = (
                    ps.assume(fn.d == d)
                    .contract(ps.m_merge, memory="private")
                    .tag({ps.o.h: "g.0", ps.o.b: "g.1", ps.o.e: "l.0"})
                )
            else:
                s2 = ps.tag({ps.o.h: "g.0", ps.o.b: "g.1"})
            if genome.exactness == "approx":
                s2 = s2.realize(ps.o, exactness="approx")
            return s2

        plan = launch_plan(sr, schedules=(sched_s1, sched_s2))
        return sr, plan

    # GPU 2D cooperative FlashAttention-2 (fp32_prefill or gpt_oss_fused)
    is_gpu_target = target == "opencl" or target == "cuda" or target.startswith("cuda:")
    fn = dense_attn if genome.regime == "fp32_prefill" else gpt_oss_window_attn
    B_r, B_c = genome.B_r, genome.B_c
    R_r, R_d = max(1, genome.R_r), max(1, genome.R_d)
    if B_r % R_r != 0 or d % R_d != 0:
        raise ValueError(
            f"register tile ({R_r}, {R_d}) must divide (B_r={B_r}, d={d})"
        )
    wg_x, wg_y = d // R_d, B_r // R_r
    base = (
        Schedule(fn, target=target)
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
    s1 = (
        base.rewrite(base.P, by=exp_as_exp2)
        .rewrite(base.alpha, by=exp_as_exp2)
        .assume(fn.n % B_r == 0)
        .assume(fn.n % B_c == 0)
        .assume(fn.d == d)
        .fuse(fn.s.i, fn.o.i)
        .split(fn.s.j, B_c)
        .fuse(fn.s.j.outer, fn.o.j.outer)
        .split(fn.o.i, B_r)
        .interchange(fn.o.j.outer, fn.o.i.inner)
        .split(base.P.j, B_c)
    )
    use_k = genome.cache_local in ("k", "kv")
    use_v = genome.cache_local == "kv"
    if use_k and (B_c == B_r or (B_c % wg_y == 0 and d % wg_x == 0)):
        s1 = s1.cache_local(fn.k, at=fn.o.j.outer, name="k_loc", pad=genome.pad)
    else:
        use_k = False
    if use_v and (B_c == B_r or (B_c % wg_y == 0 and d % wg_x == 0)):
        s1 = s1.cache_local(fn.v, at=fn.o.j.outer, name="v_loc", pad=genome.pad)
    else:
        use_v = False

    tag_map: dict[Any, str] = {
        fn.o.b: "g.2",
        fn.o.h: "g.1",
        fn.o.i.outer: "g.0",
    }
    if R_r > 1:
        s1 = s1.split(fn.o.i.inner, R_r).interchange(
            fn.o.j.outer, fn.o.i.inner.inner
        )
        tag_map[fn.o.i.inner.outer] = "l.1"
    else:
        tag_map[fn.o.i.inner] = "l.1"

    if R_d > 1:
        s1 = s1.split(fn.o.e, wg_x)
        tag_map[fn.o.e.inner] = "l.0"
        tag_map[fn.o.e.outer] = "unr"
    else:
        tag_map[fn.o.e] = "l.0"

    if B_c > wg_x and B_c % wg_x == 0:
        s1 = s1.split(fn.s.j.inner, wg_x).split(base.P.j.inner, wg_x)
        tag_map[fn.s.j.inner.inner] = "l.0"
        tag_map[fn.s.j.inner.outer] = "unr"
        tag_map[base.P.j.inner.inner] = "l.0"
        tag_map[base.P.j.inner.outer] = "unr"
    else:
        tag_map[fn.s.j.inner] = "l.0"
        tag_map[base.P.j.inner] = "l.0"

    if use_k:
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
    if use_v:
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

    if genome.unroll:
        tag_map[fn.o.j.inner] = "unr"

    s2 = s1.contract(
        fn.s,
        lambda b, h, i, j: (i % B_r, j % B_c),
        memory="local",
        pad=genome.pad,
    ).contract(
        base.P,
        lambda b, h, i, j: (i % B_r, j % B_c),
        memory="local",
        pad=genome.pad,
    )
    if genome.alias_sp:
        s2 = s2.alias_scratchpads(fn.s, base.P)
    s3 = (
        s2.contract(base.m, memory="private")
        .contract(base.l, memory="private")
        .contract(base.alpha, memory="private")
        .contract(base.O, memory="private")
    )
    if is_gpu_target:
        s3 = s3.tag(tag_map)
    if genome.exactness == "approx":
        s3 = s3.realize(fn.o, exactness="approx")
    return s3, None


# }}}


# {{{ Evolutionary search engine


def _seed_population(regime: str, *, d: int, quick: bool) -> list[ScheduleGenome]:
    if regime == "cpu_streaming":
        seeds = [
            ScheduleGenome(
                regime, B_r=1, B_c=4, vectorize=True, exactness="approx"
            ),
            ScheduleGenome(regime, B_r=1, B_c=4, exactness="strict"),
            ScheduleGenome(regime, B_r=2, B_c=4, exactness="approx"),
            ScheduleGenome(
                regime, B_r=1, B_c=6, vectorize=True, exactness="approx"
            ),
        ]
    elif regime == "splitk_decode":
        seeds = [
            ScheduleGenome(
                regime,
                B_r=1,
                B_c=4,
                split_k=4,
                warp_coalesced=True,
                gqa_share=True,
                par_j=True,
                exactness="approx",
            ),
            ScheduleGenome(
                regime,
                B_r=1,
                B_c=4,
                split_k=2,
                warp_coalesced=True,
                gqa_share=True,
                par_j=False,
                exactness="strict",
            ),
            ScheduleGenome(
                regime,
                B_r=1,
                B_c=8,
                split_k=2,
                warp_coalesced=True,
                gqa_share=False,
                par_j=True,
                exactness="approx",
            ),
            ScheduleGenome(
                regime,
                B_r=1,
                B_c=4,
                split_k=4,
                warp_coalesced=False,
                gqa_share=False,
                par_j=False,
                unroll=True,
                exactness="approx",
            ),
        ]
    elif regime == "gpt_oss_fused":
        seeds = [
            ScheduleGenome(
                regime,
                B_r=4,
                B_c=d,
                R_r=2 if d % 2 == 0 and d >= 4 else 1,
                R_d=2 if d % 2 == 0 and d >= 4 else 1,
                pad=(0, 1),
                cache_local="kv",
                alias_sp=True,
                exactness="approx",
            ),
            ScheduleGenome(
                regime,
                B_r=4,
                B_c=d,
                pad=(0, 1),
                cache_local="k",
                alias_sp=True,
                exactness="approx",
            ),
            ScheduleGenome(
                regime, B_r=4, B_c=d, pad=(0, 0), alias_sp=False, exactness="strict"
            ),
        ]
    else:  # fp32_prefill
        seeds = [
            ScheduleGenome(
                regime,
                B_r=d,
                B_c=d,
                pad=(0, 1),
                cache_local="k",
                alias_sp=False,
                exactness="approx",
            ),
            ScheduleGenome(
                regime,
                B_r=d,
                B_c=d,
                pad=(0, 1),
                cache_local="kv",
                alias_sp=True,
                unroll=True,
                exactness="approx",
            ),
            ScheduleGenome(
                regime,
                B_r=d,
                B_c=d,
                R_r=2 if d % 2 == 0 and d >= 4 else 1,
                R_d=2 if d % 2 == 0 and d >= 4 else 1,
                pad=(0, 1),
                cache_local="kv",
                alias_sp=True,
                exactness="approx",
            ),
            ScheduleGenome(
                regime,
                B_r=d,
                B_c=d,
                pad=(0, 0),
                cache_local="k",
                alias_sp=False,
                exactness="strict",
            ),
        ]
    return seeds[:3] if quick else seeds


def _mutate(genome: ScheduleGenome, rng: random.Random, *, d: int) -> ScheduleGenome:
    g = dataclasses.asdict(genome)
    field = rng.choice(
        [
            "B_r",
            "B_c",
            "split_k",
            "pad",
            "vectorize",
            "unroll",
            "exactness",
            "cache_local",
            "alias_sp",
            "R_r",
            "R_d",
            "warp_coalesced",
            "gqa_share",
            "par_j",
        ]
    )
    if genome.regime == "cpu_streaming":
        if field == "B_r":
            g["B_r"] = rng.choice([1, 2, 4, 6])
        elif field == "B_c":
            g["B_c"] = rng.choice([4, 6])
        elif field == "vectorize":
            g["vectorize"] = not g["vectorize"]
        elif field == "unroll":
            g["unroll"] = not g["unroll"]
        else:
            g["exactness"] = "strict" if g["exactness"] == "approx" else "approx"
    elif genome.regime == "splitk_decode":
        if field == "split_k":
            g["split_k"] = rng.choice([2, 4])
        elif field == "B_c":
            g["B_c"] = rng.choice([4, 8])
        elif field == "warp_coalesced":
            g["warp_coalesced"] = not g["warp_coalesced"]
        elif field == "gqa_share":
            g["gqa_share"] = not g["gqa_share"]
        elif field == "par_j":
            g["par_j"] = not g["par_j"]
        elif field == "unroll":
            g["unroll"] = not g["unroll"]
        else:
            g["exactness"] = "strict" if g["exactness"] == "approx" else "approx"
    else:
        if field == "pad":
            g["pad"] = (0, 0) if tuple(g["pad"]) == (0, 1) else (0, 1)
        elif field == "alias_sp":
            g["alias_sp"] = not g["alias_sp"]
        elif field == "cache_local":
            g["cache_local"] = rng.choice(["none", "k", "kv"])
        elif field == "unroll":
            g["unroll"] = not g["unroll"]
        elif field in ("R_r", "R_d"):
            choices = [r for r in (1, 2, 4) if d % r == 0 and g["B_r"] % r == 0]
            g[field] = rng.choice(choices or [1])
        elif field == "exactness":
            g["exactness"] = "strict" if g["exactness"] == "approx" else "approx"
        elif field == "B_r" and genome.regime == "gpt_oss_fused":
            g["B_r"] = rng.choice([4, 6])
        else:
            g["alias_sp"] = not g["alias_sp"]
    g["pad"] = tuple(g["pad"])
    return ScheduleGenome(**g)


def _crossover(
    a: ScheduleGenome, b: ScheduleGenome, rng: random.Random
) -> ScheduleGenome:
    da, db = dataclasses.asdict(a), dataclasses.asdict(b)
    child = {
        k: (da[k] if rng.random() < 0.5 else db[k]) for k in da
    }
    child["regime"] = a.regime
    child["pad"] = tuple(child["pad"])
    return ScheduleGenome(**child)


def _to_device(queue: Any, data: dict[str, Any]) -> dict[str, Any]:
    import pyopencl.array as cl_array

    return {
        name: (cl_array.to_device(queue, val.numpy()) if isinstance(val, Arr) else val)
        for name, val in data.items()
    }


def _copy_host_inputs(data: dict[str, Any]) -> dict[str, Any]:
    return {
        name: (Arr.from_numpy(val.numpy().copy()) if isinstance(val, Arr) else val)
        for name, val in data.items()
    }


def _time_candidate(
    sched: Schedule,
    plan: Any | None,
    data: dict[str, Any],
    *,
    queue: Any,
    warmup: int,
    repeat: int,
) -> tuple[float, float]:
    """Verify numerical parity (``check_against_native``) then time median ms."""
    runnable = plan if plan is not None else sched
    is_ocl = sched.target == "opencl"

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", PerformanceWarning)
        if plan is None:
            parity_inputs = (
                _to_device(queue, data) if is_ocl else _copy_host_inputs(data)
            )
            parity = check_against_native(
                sched,
                queue=queue if is_ocl else None,
                rtol=1e-3,
                atol=1e-4,
                **parity_inputs,
            )
            if not parity.ok:
                raise AssertionError(f"check_against_native failed: {parity}")
            max_abs = max(p.max_abs_err for p in parity.outputs.values())
            compiled = sched.compiled(queue) if is_ocl else sched.compiled()
        else:
            compiled = runnable.compiled(queue) if is_ocl else runnable.compiled()
            # Compare against native Python kernel execution
            native_data = _copy_host_inputs(data)
            decode_attn(**native_data)
            check_data = (
                _to_device(queue, data) if is_ocl else _copy_host_inputs(data)
            )
            compiled(**check_data)
            got = check_data["o"].get() if is_ocl else check_data["o"].numpy()
            want = native_data["o"].numpy()
            max_abs = float(np.max(np.abs(got - want)))
            if not np.isfinite(max_abs) or max_abs > 1e-3:
                raise AssertionError(f"LaunchPlan parity failed: max_abs={max_abs}")

    run_inputs = _to_device(queue, data) if is_ocl else _copy_host_inputs(data)
    for _ in range(warmup):
        compiled(**run_inputs)
    if is_ocl and queue is not None:
        queue.finish()

    samples_ms: list[float] = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        compiled(**run_inputs)
        if is_ocl and queue is not None:
            queue.finish()
        samples_ms.append((time.perf_counter() - t0) * 1e3)
    return float(statistics.median(samples_ms)), max_abs


def evolve_regime(
    regime: str,
    *,
    queue: Any,
    generations: int,
    population: int,
    top_k: int,
    quick: bool,
    seed: int,
) -> dict[str, Any]:
    """Run verified evolutionary search for one attention regime."""
    rng = random.Random(seed)
    target = "c" if (regime == "cpu_streaming" or queue is None) else "opencl"
    d = 4 if (quick or regime in ("splitk_decode", "cpu_streaming")) else 6
    if regime == "gpt_oss_fused":
        d = 4
    data = _make_regime_inputs(regime, quick=quick, d=d)
    warmup = 1
    repeat = 2 if quick else 5

    print(f"\n--- Regime: {regime} (target={target}, d={d}) ---")
    evaluated: dict[tuple[Any, ...], dict[str, Any]] = {}
    pop = _seed_population(regime, d=d, quick=quick)
    gen_trace: list[dict[str, Any]] = []

    for gen in range(generations + 1):
        # Deduplicate and build new genomes for this generation.
        fresh_built: list[tuple[ScheduleGenome, Schedule, Any | None]] = []
        rejected = 0
        for g in pop:
            if g.key() in evaluated:
                continue
            try:
                sched, plan = build_schedule(g, d=d, target=target)
                ok_build, _reason = sched.buildable
                if not ok_build:
                    rejected += 1
                    evaluated[g.key()] = {
                        "status": "unbuildable",
                        "genome": g.to_dict(),
                    }
                    continue
                facts = sched.facts()
                refuted = sum(1 for f in facts if f.status.value == "refuted")
                if refuted > 0:
                    rejected += 1
                    evaluated[g.key()] = {
                        "status": "refuted",
                        "refuted": refuted,
                        "genome": g.to_dict(),
                    }
                    continue
                fresh_built.append((g, sched, plan))
            except (IllegalCast, IllegalStreaming, ValueError, TypeError) as exc:
                rejected += 1
                evaluated[g.key()] = {
                    "status": "rejected",
                    "error": str(exc).splitlines()[0],
                    "genome": g.to_dict(),
                }

        # Cost-model pre-filtering via loopty.perf.tools.rank_schedules
        if fresh_built:
            by_label = {
                f"cand_{idx}": (g, sched, plan)
                for idx, (g, sched, plan) in enumerate(fresh_built)
            }
            ranked_pairs = rank_schedules(
                {label: item[1] for label, item in by_label.items()},
                device=(
                    queue.device
                    if (target == "opencl" and queue is not None)
                    else None
                ),
            )
            ordered = [(by_label[label], cm_rep) for label, cm_rep in ranked_pairs]
            to_time = ordered[:top_k]
            pruned = ordered[top_k:]
            for (g, _sched, _plan), cm_rep in pruned:
                evaluated[g.key()] = {
                    "status": "pruned_by_cost_model",
                    "cost_score": cm_rep.score,
                    "genome": g.to_dict(),
                }

            for (g, sched, plan), cm_rep in to_time:
                try:
                    median_ms, max_abs = _time_candidate(
                        sched, plan, data, queue=queue, warmup=warmup, repeat=repeat
                    )
                    rep = inspect(sched)
                    high_w = (
                        sum(1 for w in rep.cost_model.warnings if w.severity == "high")
                        if rep.cost_model is not None
                        else 0
                    )
                    facts = sched.facts()
                    evaluated[g.key()] = {
                        "status": "verified",
                        "genome": g.to_dict(),
                        "median_ms": round(median_ms, 4),
                        "max_abs_err": float(max_abs),
                        "cost_score": round(cm_rep.score, 2),
                        "high_warnings": high_w,
                        "local_mem_bytes": rep.local_mem_bytes,
                        "private_mem_bytes": rep.private_mem_bytes,
                        "barriers": rep.barrier_count,
                        "facts_total": len(facts),
                        "facts_refuted": 0,
                        "launches": len(plan.launches) if plan is not None else 1,
                    }
                except Exception as exc:  # noqa: BLE001
                    evaluated[g.key()] = {
                        "status": "runtime_failed",
                        "error": str(exc).splitlines()[0],
                        "genome": g.to_dict(),
                    }

        verified = sorted(
            [e for e in evaluated.values() if e["status"] == "verified"],
            key=lambda e: e["median_ms"],
        )
        best = verified[0] if verified else None
        gen_trace.append(
            {
                "generation": gen,
                "evaluated_total": len(evaluated),
                "verified_count": len(verified),
                "rejected_this_gen": rejected,
                "best_ms": best["median_ms"] if best else None,
                "best_genome": best["genome"] if best else None,
            }
        )
        best_str = (
            f"{best['median_ms']:.3f} ms (score={best['cost_score']}, "
            f"err={best['max_abs_err']:.2e}, warn={best['high_warnings']})"
            if best
            else "none"
        )
        print(f"  Gen {gen}: verified={len(verified)}/{len(evaluated)} best={best_str}")

        # Breed next generation from verified elites.
        if gen < generations and verified:
            elites = [
                ScheduleGenome(
                    **{**e["genome"], "pad": tuple(e["genome"]["pad"])}
                )
                for e in verified[: max(2, min(3, len(verified)))]
            ]
            next_pop: list[ScheduleGenome] = list(elites)
            attempts = 0
            while len(next_pop) < population and attempts < population * 4:
                attempts += 1
                if len(elites) >= 2 and rng.random() < 0.4:
                    child = _crossover(elites[0], rng.choice(elites[1:]), rng)
                else:
                    child = _mutate(rng.choice(elites), rng, d=d)
                if all(child.key() != x.key() for x in next_pop):
                    next_pop.append(child)
            pop = next_pop

    verified = sorted(
        [e for e in evaluated.values() if e["status"] == "verified"],
        key=lambda e: e["median_ms"],
    )
    return {
        "regime": regime,
        "target": target,
        "head_dim": d,
        "best": verified[0] if verified else None,
        "top_candidates": verified[:5],
        "generations": gen_trace,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verified evolutionary schedule optimizer for Loopty attention."
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "gpu"),
        default="cpu",
        help="Target device class (default: cpu).",
    )
    parser.add_argument(
        "--generations",
        type=int,
        default=5,
        help="Evolutionary generations (Gen 0..N, default: 5).",
    )
    parser.add_argument(
        "--population",
        type=int,
        default=6,
        help="Population size per generation (default: 6).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Max candidates timed per generation after rank_schedules pre-filter.",
    )
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=ALL_REGIMES,
        default=list(ALL_REGIMES),
        help="Attention regimes to evolve.",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Path to write best verified schedules as JSON.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="PRNG seed for evolutionary search.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Fast smoke configuration (compact shapes, 1 generation, small pop).",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    gens = min(args.generations, 1) if args.quick else args.generations
    pop = min(args.population, 3) if args.quick else args.population
    top_k = min(args.top_k, 2) if args.quick else args.top_k

    queue = _opencl_queue(args.device)
    device_label = _neutral_device_label(queue, args.device)
    print(
        f"Loopty Verified Evolutionary Optimizer | device_class={device_label} "
        f"| generations=0..{gens} | quick={args.quick}"
    )

    results: dict[str, Any] = {
        "device_class": device_label,
        "generations": gens,
        "quick": args.quick,
        "regimes": {},
    }
    ok = True
    for idx, regime in enumerate(args.regimes):
        if queue is None and regime in ("fp32_prefill", "gpt_oss_fused"):
            print(f"\n--- Regime: {regime} (skipped: requires OpenCL) ---")
            results["regimes"][regime] = {
                "regime": regime,
                "status": "skipped: requires OpenCL",
                "best": None,
            }
            continue
        res = evolve_regime(
            regime,
            queue=queue,
            generations=gens,
            population=pop,
            top_k=top_k,
            quick=args.quick,
            seed=args.seed + idx,
        )
        results["regimes"][regime] = res
        ok = ok and res["best"] is not None

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(results, indent=2) + "\n")
        print(f"\nSaved evolved verified schedules to {args.out_json}")

    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
